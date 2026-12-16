// live_session.cpp: the viewer-side shared-memory transport (a caliper_live::
// Source) and session discovery (caliper_live_list_sessions).
//
// THE SOURCE maps another process's live session (caliper/live.h) and hands
// live_core.cpp completed snapshots as a mapping and byte offsets. The viewer
// never creates or unlinks a name. It maps the control segment and each view
// segment read-write (it writes only the words that belong to it: the two
// claims, viewer_seq, skipped_viewer, the heartbeat) and wraps each view
// segment once as an MTLBuffer on the RENDERER's device, so the embed core's
// import (which refuses a buffer from another device) takes it as is.
// On Apple the MTLBuffer retains the mapping in its deallocator, so a
// view removed while a GPU pass still reads it stays mapped until that command
// buffer retires.
//
// Discovery reads <root>/live/*.json. Linux checks locks on a matching
// control or the record itself. macOS uses the PID and process start time.
// Cleanup checks the identity of each object before it removes a name.
#include "audio/audio_gate.h"
#include "caliper/live.h"
#include "caliper/live_net.h"
#include "live/live_metal.h"
#include "live/live_shm.h"
#include "live/live_source.h"
#include "net/json.h"
#ifdef __linux__
#include "live/live_cuda.h"
#include "renderer/cuda_driver.h"
#endif

#include <caliper/tensor.h>

#include <algorithm>
#include <cerrno>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

#include <dirent.h>
#include <fcntl.h>
#include <signal.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace caliper_live {
namespace {

// Discovery and cleanup open names that another program can replace. On Linux
// a FIFO under such a name must not stop the open.
#ifdef __linux__
constexpr int kPeekFlags = O_RDONLY | O_NONBLOCK;
#else
constexpr int kPeekFlags = O_RDONLY;
#endif

// An open descriptor remains tied to the original object even if the name
// is removed or replaced. Writers do not resize an initialized segment.
bool shm_size_ok(const struct stat& st, uint64_t len) {
    if (!mapping_length_ok(len) || st.st_size < (off_t)len) return false;
#ifdef __linux__
    // A sized but unreserved tmpfs object is not a live writable segment.
    if (st.st_size != (off_t)len || st.st_blocks < 0 ||
        (uint64_t)st.st_blocks < len / 512) return false;
#endif
    return true;
}

std::shared_ptr<void> map_view_segment(const char* name, uint64_t len) {
    const int fd = shm_open(name, O_RDWR, 0);
    if (fd < 0) return {};
    struct stat st{};
    bool backed = fstat(fd, &st) == 0 && shm_size_ok(st, len);
#ifdef __linux__
    // The block count detects ordinary sparse files. An allocation on this
    // descriptor checks the actual extent before the reader uses its pages.
    if (backed) backed = posix_fallocate(fd, 0, (off_t)len) == 0;
#endif
    void* base = backed ? mmap(nullptr, (size_t)len, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0)
                       : MAP_FAILED;
    close(fd);
    return base == MAP_FAILED ? std::shared_ptr<void>{} : own_mapping(base, (size_t)len);
}

std::string cstr(const char* p, size_t cap) { return std::string(p, strnlen(p, cap)); }

#ifdef __linux__
// The admission of one Linux reader: the reader lock and the control mapping.
// The source shares it with the claim of each pending CUDA read. The lock thus
// closes only after the source and the last such claim have gone, and each
// claim clears its word before it drops its reference. A second reader clears
// all claims when it first maps a view, so it must not be admitted while a
// kernel still reads a claimed slot. A fork child has the object but not the
// lock (LockFd), and then neither the child nor its claims write a reader word.
struct Admission {
    explicit Admission(std::shared_ptr<void> mapping) : control(std::move(mapping)) {}
    ~Admission() {
        // The PID reports the holder of the lock, so it goes just before the lock.
        auto* ctl = static_cast<CaliperLiveControl*>(control.get());
        if (held() && load_acquire(&ctl->viewer_pid) == (int32_t)getpid())
            store_release(&ctl->viewer_pid, (int32_t)0);
    }
    bool held() const { return lock.get() >= 0; }

    std::shared_ptr<void> control;
    LockFd lock;
};

// The claim of one pending CUDA read, on the view mapping that it reads. The
// reader moves a claim only forward, from the reading word to the previous
// word, so the claim clears the word that still holds its slot.
struct Claim {
    std::shared_ptr<Admission> admission;
    std::shared_ptr<void> mapping;
    uint32_t slot;

    ~Claim() {
        if (!admission->held()) return;
        auto* h = static_cast<CaliperLiveSegmentHeader*>(mapping.get());
        if (load_seqcst(&h->viewer_reading_slot) == slot)
            store_seqcst(&h->viewer_reading_slot, CALIPER_LIVE_SLOT_NONE);
        else if (load_seqcst(&h->viewer_prev_slot) == slot)
            store_seqcst(&h->viewer_prev_slot, CALIPER_LIVE_SLOT_NONE);
    }
};

// The POSIX objects also ship in the SDK-free Python wheel.
struct Events {
    void* driver = dlopen("libcuda.so.1", RTLD_LAZY | RTLD_LOCAL);
    template<class T> T symbol(const char* name) {
        return driver ? reinterpret_cast<T>(dlsym(driver, name)) : nullptr;
    }
    using Unary = int (*)(void*);
    int (*current)(void**) = symbol<decltype(current)>("cuCtxGetCurrent");
    int (*device)(int*) = symbol<decltype(device)>("cuCtxGetDevice");
    int (*context)(void*, void**) = symbol<decltype(context)>("cuStreamGetCtx");
    int (*capturing)(void*, int*) = symbol<decltype(capturing)>("cuStreamIsCapturing");
    int (*create)(void**, unsigned) = symbol<decltype(create)>("cuEventCreate");
    int (*record)(void*, void*) = symbol<decltype(record)>("cuEventRecord");
    Unary query = symbol<Unary>("cuEventQuery");
    Unary wait = symbol<Unary>("cuEventSynchronize");
    Unary destroy = symbol<Unary>("cuEventDestroy_v2");
    Unary drain = symbol<Unary>("cuStreamSynchronize");

    bool supports(void* stream, void** ctx, int* ordinal) const {
        void* active = nullptr;
        int capture = 0;
        return stream && current && device && context && capturing && create && record &&
               query && wait && destroy && drain && !current(&active) && active &&
               !context(stream, ctx) && *ctx == active && !capturing(stream, &capture) && !capture &&
               !device(ordinal) && caliper_host::cudadrv::query_device(*ordinal).ats_access;
    }
};

struct PendingRead final : CudaRead {
    explicit PendingRead(const Events& api) : cu(api) {}
    const Events& cu;
    void* context = nullptr;
    void* stream = nullptr;
    void* event = nullptr;
    std::unique_ptr<Claim> claim;
    bool recorded = false;
    ReadStatus status = ReadStatus::Pending;

    bool current() const {
        void* active = nullptr;
        return claim->admission->held() && !cu.current(&active) && active == context;
    }

    ReadStatus poll() override {
        if (status != ReadStatus::Pending) return status;
        if (!current()) return ReadStatus::Failed;
        constexpr int not_ready = 600;  // CUDA_ERROR_NOT_READY in cuda.h
        const int result = cu.query(event);
        if (result != not_ready) status = result ? ReadStatus::Failed : ReadStatus::Complete;
        return status;
    }

    bool wait() override {
        if (status == ReadStatus::Pending && recorded && current())
            status = cu.wait(event) ? ReadStatus::Failed : ReadStatus::Complete;
        return status == ReadStatus::Complete;
    }

    ~PendingRead() override {
        if (!event) return;
        // A failed submission can already have queued reads. An event error
        // gives no completion proof either. Keep the claim, and with it the
        // mappings and the reader lock, if the drain fails.
        if (!wait() && (!current() || cu.drain(stream))) {
            claim.release();
            return;
        }
        cu.destroy(event);
    }
};
#endif

class ShmSource final : public Source {
public:
    ShmSource(std::string session, std::shared_ptr<void> control, std::shared_ptr<void> device)
        : session_(std::move(session)), control_(std::move(control)),
          ctl_(static_cast<CaliperLiveControl*>(control_.get())), device_(std::move(device)) {
        pid_ = ctl_->client_pid;
        script_ = cstr(ctl_->script, sizeof ctl_->script);
        start_ms_ = ctl_->start_unix_ms;
    }

#ifdef __linux__
    // Take the reader lock on the control from the open call.
    void adopt(LockFd& reader) {
        admission_ = std::make_shared<Admission>(control_);
        admission_->lock.take(reader);
        // A reader that died can leave a heartbeat and PID in the control.
        store_release(&ctl_->viewer_heartbeat_ns, (uint64_t)0);
        store_release(&ctl_->viewer_pid, (int32_t)0);
    }
#endif

    ~ShmSource() override {
#ifdef __linux__
        // A fork child has no reader lock. The claims belong to its parent.
        // The lock goes with the last reference to admission_, after the claims.
        if (!admitted()) return;
        // The claims of a CUDA source belong to its pending reads (claim_cuda).
        const bool own_claims = !cuda_;
#else
        const bool own_claims = true;
#endif
        // Give the producer every slot back and stop the heartbeat at once: its
        // attached() turns false now, not a window later.
        if (own_claims) {
            for (auto& m : maps_) {
                store_seqcst(&m.hdr->viewer_prev_slot, CALIPER_LIVE_SLOT_NONE);
                store_seqcst(&m.hdr->viewer_reading_slot, CALIPER_LIVE_SLOT_NONE);
            }
        }
        if (load_acquire(&ctl_->viewer_pid) == (int32_t)getpid()) {
            store_release(&ctl_->viewer_heartbeat_ns, (uint64_t)0);
#ifndef __linux__
            // On Linux the admission clears the PID when the reader lock goes.
            store_release(&ctl_->viewer_pid, (int32_t)0);
#endif
        }
    }

    std::string label() const override { return session_; }
    std::string script() const override { return script_; }
    uint64_t start_unix_ms() const override { return start_ms_; }
    int32_t producer_pid() const override { return pid_; }

    bool producer_alive() override {
        if (load_acquire(&ctl_->state) == CALIPER_LIVE_SESSION_CLOSED) return false;
#ifdef __linux__
        // The producer lock is valid in every PID namespace. A PID is not.
        return admitted() && producer_lock_held(admission_->lock.get());
#else
        return pid_alive(pid_);
#endif
    }

    void heartbeat() override {
        if (!admitted()) return;
        store_release(&ctl_->viewer_pid, (int32_t)getpid());
        store_release(&ctl_->viewer_heartbeat_ns, now_ns());
    }

#ifdef __linux__
    // The session file must name the producer of this control. The test
    // compares stored values, as the session list does, and makes no process
    // lookup. Call it before the first sync, while the source has no claim.
    bool enable_cuda(const SessionFile& file) {
        cuda_ = file.session == session_ && file.pid == pid_ &&
                file.protocol == (int32_t)CALIPER_LIVE_PROTOCOL_VERSION && file.start_unix_ms &&
                file.start_unix_ms == start_ms_ && !file.boot.empty() && file.boot == boot_id() &&
                producer_alive();
        if (cuda_ && file.control_ino) {
            struct stat dir{}, ctl{};
            cuda_ = stat("/dev/shm", &dir) == 0 && file.shm_dev == (uint64_t)dir.st_dev &&
                    file.shm_dir_ino == (uint64_t)dir.st_ino &&
                    fstat(admission_->lock.get(), &ctl) == 0 && file.control_ino == (uint64_t)ctl.st_ino &&
                    ctl.st_dev == dir.st_dev;
        }
        return cuda_;
    }

    std::unique_ptr<Claim> claim_cuda(uint64_t key, uint64_t after_seq, CudaSlot* out, std::string* error) {
        auto fail = [&](const char* reason) -> std::unique_ptr<Claim> {
            if (error) *error = reason;
            return {};
        };
        Mapped* m = find(key);
        if (!cuda_ || !m || m->layout.slot_count == 1) return fail("This view cannot supply a CUDA slot.");
        if (!admitted()) return fail("The CUDA source lost its reader lock.");
        auto* h = m->hdr;
        const uint32_t s = load_seqcst(&h->published_slot);
        const uint32_t old = load_seqcst(&h->viewer_reading_slot);
        const uint32_t prev = load_seqcst(&h->viewer_prev_slot);
        if (s == CALIPER_LIVE_SLOT_NONE) return {};
        if (s >= m->layout.slot_count) return fail("Invalid published CUDA slot.");
        // A held slot has stable metadata. A poll of the current frame needs
        // no new claim, even while its predecessor is still on display.
        const bool held = s == old || s == prev;
        if (held && h->slot[s].seq <= after_seq) return {};
        if (old != CALIPER_LIVE_SLOT_NONE && prev != CALIPER_LIVE_SLOT_NONE)
            return fail("Both CUDA slot claims are in use.");
        if (held) return fail("The published CUDA slot already has a reader claim.");

        std::unique_ptr<Claim> claim(new Claim{admission_, m->mapping, s});
        // Writers load reading before previous. Never reverse this transfer,
        // even when a concurrent publish invalidates the provisional claim.
        if (old != CALIPER_LIVE_SLOT_NONE) store_seqcst(&h->viewer_prev_slot, old);
        store_seqcst(&h->viewer_reading_slot, s);
        if (load_seqcst(&h->published_slot) != s) return {};  // Lost the publication race. Retry next poll.
        const CaliperLiveSlotMeta meta = h->slot[s];
        if (m->kind == CALIPER_LIVE_KIND_POINTS &&
            ((meta.points_dims != 2 && meta.points_dims != 3) || meta.label_count < 0 ||
             (meta.label_count && !m->aux_count))) return fail("Invalid CUDA point metadata.");
        if (meta.stats_count < 0 || (uint64_t)meta.stats_count > m->layout.stats_bytes / sizeof(float))
            return fail("Invalid CUDA slot statistics.");
        if (meta.seq <= after_seq) return {};

        // header_ok checked all regions together against the backed mapping.
        // Only the claimed metadata can narrow the meaningful stats extent.
        out->key = key;
        fill(*m, s, meta, &out->snapshot);
        const auto& snap = out->snapshot;
        const auto* base = static_cast<const uint8_t*>(snap.host_base);
        out->segment_bytes = m->layout.segment_bytes;
        out->payload = {base + snap.byte_offset, m->layout.payload_bytes};
        if (snap.aux_count) out->aux = {base + snap.aux_offset, (size_t)snap.aux_count * sizeof(float)};
        out->stats = {snap.stats, (size_t)snap.stats_count * sizeof(float)};
        return claim;
    }
#endif

    bool sync(std::vector<SourceView>* views) override {
        // Seqlock read of the table: equal, even generations around the copy.
        if (!admitted()) return false;
        const uint64_t g1 = load_acquire(&ctl_->generation);
        if (g1 == gen_seen_ || (g1 & 1)) return false;
        std::vector<CaliperLiveViewEntry> table(CALIPER_LIVE_MAX_VIEWS);
        std::memcpy(table.data(), ctl_->views, sizeof(CaliperLiveViewEntry) * CALIPER_LIVE_MAX_VIEWS);
        __atomic_thread_fence(__ATOMIC_ACQUIRE);
        const uint64_t g2 = __atomic_load_n(&ctl_->generation, __ATOMIC_RELAXED);
        if (g1 != g2) return false;   // torn; retry next frame
        gen_seen_ = g1;
        // A closing client clears its table AFTER storing state = CLOSED: a
        // viewer keeps what it received, so a closed session's table is ignored.
        if (load_acquire(&ctl_->state) == CALIPER_LIVE_SESSION_CLOSED) return false;

        std::vector<Mapped> next;
        for (auto& e : table) {
            if (e.state != CALIPER_LIVE_ENTRY_ACTIVE) continue;
            e.name[CALIPER_LIVE_NAME_MAX - 1] = '\0';
            e.segment[CALIPER_LIVE_SEGNAME_MAX - 1] = '\0';
            Mapped* have = find(e.view_id);
            if (have) {
                if (have->mapping) next.push_back(std::move(*have));
                continue;
            }
            Mapped m;
            if (map_view(e, &m)) next.push_back(std::move(m));
        }
        maps_ = std::move(next);   // dropped entries release their mapping and buffer

        views->clear();
        for (const auto& m : maps_) views->push_back({m.key, m.name, m.kind});
        return true;
    }

    bool take(uint64_t key, uint64_t after_seq, Snapshot* out) override {
        Mapped* m = find(key);
        if (!m || !admitted()) return false;
#ifdef __linux__
        // A CUDA source claims a snapshot slot only for a read (read_cuda).
        if (cuda_ && m->layout.slot_count != 1) return false;
#endif
        CaliperLiveSegmentHeader* h = m->hdr;
        uint64_t seq = load_acquire(&h->seq);
        if (seq == 0 || seq == after_seq) return false;

        if (m->layout.slot_count == 1) {
            // SERIES: one never-claimed slot. Read its meta between two equal
            // seq loads (the client rewrites it on every publish).
            CaliperLiveSlotMeta meta{};
            bool ok = false;
            for (int tries = 0; tries < 4 && !ok; ++tries) {
                meta = h->slot[0];
                __atomic_thread_fence(__ATOMIC_ACQUIRE);
                const uint64_t again = load_acquire(&h->seq);
                ok = again == seq && meta.seq == seq;
                seq = again;
            }
            if (!ok || meta.seq <= after_seq) return false;
            fill(*m, 0, meta, out);
            return true;
        }

        // Keep protecting what the view shows (a points view draws its payload
        // every frame) while claiming the newest: prev first, then the claim
        // (the viewer half of the Dekker pair in live.h).
        const uint32_t old = m->cur;
        store_seqcst(&h->viewer_prev_slot, old);
        m->prev = old;
        uint32_t s = CALIPER_LIVE_SLOT_NONE;
        for (int tries = 0; tries < 8; ++tries) {
            const uint32_t p = load_seqcst(&h->published_slot);
            if (p >= m->layout.slot_count) break;
            store_seqcst(&h->viewer_reading_slot, p);
            if (load_seqcst(&h->published_slot) == p) { s = p; break; }
        }
        if (s == CALIPER_LIVE_SLOT_NONE) {   // client is publishing fast; next frame
            restore(*m);
            return false;
        }
        const CaliperLiveSlotMeta meta = h->slot[s];
        if (meta.seq <= after_seq) {
            restore(*m);
            return false;
        }
        if (m->kind == CALIPER_LIVE_KIND_AUDIO &&
            (meta.sample_rate < CALIPER_NET_AUDIO_MIN_RATE_HZ ||
             meta.sample_rate > CALIPER_NET_AUDIO_MAX_RATE_HZ)) {
            restore(*m);
            return false;
        }
        m->cur = s;
        fill(*m, s, meta, out);
        return true;
    }

    void release_prev(uint64_t key) override {
        Mapped* m = find(key);
        if (!m || m->prev == CALIPER_LIVE_SLOT_NONE || !admitted()) return;
        store_seqcst(&m->hdr->viewer_prev_slot, CALIPER_LIVE_SLOT_NONE);
        m->prev = CALIPER_LIVE_SLOT_NONE;
    }

    void unclaim(uint64_t key) override {
#ifdef __linux__
        if (cuda_) return;   // each pending read releases its own claim
#endif
        Mapped* m = find(key);
        if (!m || m->layout.slot_count == 1 || !admitted()) return;
        restore(*m);
    }

    void drew(uint64_t key, uint64_t seq, uint64_t skipped) override {
        Mapped* m = find(key);
        if (!m || !admitted()) return;
        store_release(&m->hdr->viewer_seq, seq);
        if (skipped) fetch_add(&m->hdr->skipped_viewer, skipped);
    }

    uint64_t producer_dropped(uint64_t key) override {
        Mapped* m = find(key);
        return m ? load_acquire(&m->hdr->dropped_client) : 0;
    }

private:
    // The reader words of the session belong to the source that holds the
    // reader lock. A fork child has the object but not the lock.
    bool admitted() const {
#ifdef __linux__
        return admission_ && admission_->held();
#else
        return true;
#endif
    }

#ifdef __linux__
    // True while the control name is still the control of this source. A
    // producer links views only while its control has the name, and an
    // unlinked control does not get the name back. A view that the source
    // opened before a true result thus belongs to this control's producer.
    bool control_has_name() const {
        struct stat mine{}, named{};
        return admitted() && fstat(admission_->lock.get(), &mine) == 0 &&
               lstat(("/dev/shm" + ctl_name(session_)).c_str(), &named) == 0 && same_file(mine, named);
    }
#endif

    struct Mapped {
        uint64_t    key = 0;
        std::string name;
        uint32_t    kind = 0;
        int32_t     dtype = 0;
        int32_t     ndim = 0;
        int64_t     shape[4] = {};
        int64_t     aux_count = 0;
        uint32_t    cur = CALIPER_LIVE_SLOT_NONE;    // our viewer_reading_slot
        uint32_t    prev = CALIPER_LIVE_SLOT_NONE;   // our viewer_prev_slot
        Layout      layout;
        std::shared_ptr<void> mapping;
        CaliperLiveSegmentHeader* hdr = nullptr;
        std::shared_ptr<void> buffer;
    };

    // Back to the claim before the last take(): the old current claim is what the view still shows.
    // The client reads viewer_reading_slot before viewer_prev_slot (live_client.cpp). Thus the slot
    // goes back to viewer_reading_slot while viewer_prev_slot still holds it, and the client finds
    // it in one of the two words at each moment. The next take() stores the same slot there again,
    // and release_prev() clears it.
    void restore(Mapped& m) {
        store_seqcst(&m.hdr->viewer_reading_slot, m.prev);
        m.cur = m.prev;
    }

    void fill(const Mapped& m, uint32_t s, const CaliperLiveSlotMeta& meta, Snapshot* out) {
        out->mtl_buffer = m.buffer.get();
        out->host_base = m.mapping.get();
        out->byte_offset = m.layout.slot_offset[s];
        out->aux_offset = m.aux_count ? m.layout.aux_offset[s] : 0;
        out->aux_count = m.aux_count;
        out->kind = m.kind;
        out->dtype = m.dtype;
        out->ndim = m.ndim;
        for (int i = 0; i < 4; ++i) out->shape[i] = m.shape[i];
        out->colormap = meta.colormap;
        out->flags = meta.flags;
        out->vmin = meta.vmin;
        out->vmax = meta.vmax;
        // Written by the client's GPU work (aminmax, bbox, histogram range);
        // complete because the client publishes only after its event completed.
        out->stats = (const float*)((const uint8_t*)m.mapping.get() + m.layout.stats_offset[s]);
        const int32_t cap = (int32_t)(m.layout.stats_bytes / sizeof(float));
        out->stats_count = std::max(0, std::min(meta.stats_count > 0 ? meta.stats_count : 2, cap));
        out->series_total = meta.series_total;
        out->points_dims = meta.points_dims;
        out->label_count = meta.label_count;
        out->slot = s;
        out->seq = meta.seq;
        out->stamp_ns = meta.stamp_ns;
        out->sample_rate = (m.kind == CALIPER_LIVE_KIND_AUDIO) ? meta.sample_rate : 0u;
    }

    Mapped* find(uint64_t key) {
        for (auto& m : maps_)
            if (m.key == key) return &m;
        return nullptr;
    }

    bool map_view(const CaliperLiveViewEntry& e, Mapped* m) {
        // Check the table before mapping and the immutable layout before use.
        if (e.struct_size < sizeof(CaliperLiveViewEntry) || !e.view_id || e.view_id > kMaxViewId ||
            e.segment != seg_name(session_, e.view_id))
            return false;
        const bool valid_kind =
            (e.kind >= CALIPER_LIVE_KIND_HEATMAP && e.kind <= CALIPER_LIVE_KIND_HISTOGRAM) ||
            (e.kind == CALIPER_LIVE_KIND_AUDIO && caliper_audio::enabled());
        if (!valid_kind || e.ndim < 1 || e.ndim > 4 || e.slot_count != kind_slots(e.kind))
            return false;
        switch (e.kind) {
            case CALIPER_LIVE_KIND_HEATMAP:
                if (e.dtype != CALIPER_DT_F32 || e.ndim != 2) return false;
                break;
            case CALIPER_LIVE_KIND_IMAGE:
                if (e.dtype != CALIPER_DT_U8 || e.ndim != 3 || e.shape[2] != 4) return false;
                break;
            case CALIPER_LIVE_KIND_POINTS:
                if (e.dtype != CALIPER_DT_F32 || e.ndim != 2 || e.shape[1] != 3 ||
                    (e.aux_count && e.aux_count != e.shape[0]))
                    return false;
                break;
            case CALIPER_LIVE_KIND_AUDIO:
                if (e.dtype != CALIPER_DT_F32 || e.ndim != 2 ||
                    e.shape[0] < 1 || e.shape[0] > (int64_t)CALIPER_NET_AUDIO_MAX_FRAMES ||
                    e.shape[1] < 1 || e.shape[1] > (int64_t)CALIPER_NET_AUDIO_MAX_CHANNELS ||
                    (uint64_t)e.shape[0] > CALIPER_NET_RESOURCE_MAX_BYTES / ((uint64_t)e.shape[1] * sizeof(float)))
                    return false;
                break;
            default:  // Series and histogram.
                if (e.dtype != CALIPER_DT_F32 || e.ndim != 1) return false;
                break;
        }
        if (e.kind != CALIPER_LIVE_KIND_POINTS && (e.aux_count || e.aux_bytes)) return false;
        uint64_t want = dtype_bytes(e.dtype);
        for (uint32_t i = 0; i < e.ndim; ++i) {
            if (e.shape[i] < 1 || __builtin_mul_overflow(want, (uint64_t)e.shape[i], &want))
                return false;
        }
        if (want == 0 || want != e.slot_bytes || e.aux_count < 0 ||
            (uint64_t)e.aux_count > e.aux_bytes / sizeof(float) ||
            e.segment_bytes < sizeof(CaliperLiveSegmentHeader) || e.segment_bytes % page_size())
            return false;

        m->mapping = map_view_segment(e.segment, e.segment_bytes);
        if (!m->mapping) return false;   // removed before we got here
#ifdef __linux__
        // A new producer of the same token can link the same view name.
        if (!control_has_name()) return false;
#endif
        auto* h = static_cast<CaliperLiveSegmentHeader*>(m->mapping.get());
        CaliperLiveSegmentHeader layout{};
        layout.magic = h->magic;
        layout.version = h->version;
        layout.struct_size = h->struct_size;
        layout.slot_count = h->slot_count;
        layout.kind = h->kind;
        layout.view_id = h->view_id;
        layout.payload_bytes = h->payload_bytes;
        layout.aux_bytes = h->aux_bytes;
        layout.stats_bytes = h->stats_bytes;
        layout.segment_bytes = h->segment_bytes;
        std::copy_n(h->slot_offset, CALIPER_LIVE_SLOTS, layout.slot_offset);
        std::copy_n(h->aux_offset, CALIPER_LIVE_SLOTS, layout.aux_offset);
        std::copy_n(h->stats_offset, CALIPER_LIVE_SLOTS, layout.stats_offset);
        if (h->writer_pid != pid_ || layout.view_id != e.view_id || layout.kind != e.kind ||
            layout.slot_count != e.slot_count || layout.payload_bytes != e.slot_bytes ||
            layout.segment_bytes != e.segment_bytes || layout.stats_bytes != e.stats_bytes ||
            layout.aux_bytes != e.aux_bytes || !header_ok(&layout, e.segment_bytes, nullptr))
            return false;
#ifdef __APPLE__
        m->buffer = wrap_metal_mapping(device_.get(), m->mapping, (size_t)e.segment_bytes);
        if (!m->buffer) return false;
#endif
        // A fresh mapping: claims a previous (dead or detached) viewer left are
        // ours to clear; nothing of ours reads this segment yet.
        store_seqcst(&h->viewer_prev_slot, CALIPER_LIVE_SLOT_NONE);
        store_seqcst(&h->viewer_reading_slot, CALIPER_LIVE_SLOT_NONE);
        m->key = e.view_id;
        m->name = e.name;
        m->kind = e.kind;
        m->dtype = e.dtype;
        m->ndim = (int32_t)e.ndim;
        for (int i = 0; i < 4; ++i) m->shape[i] = e.shape[i];
        m->aux_count = e.aux_count;
        m->layout.slot_count = layout.slot_count;
        m->layout.segment_bytes = layout.segment_bytes;
        m->layout.payload_bytes = layout.payload_bytes;
        m->layout.stats_bytes = layout.stats_bytes;
        std::copy_n(layout.slot_offset, CALIPER_LIVE_SLOTS, m->layout.slot_offset);
        std::copy_n(layout.aux_offset, CALIPER_LIVE_SLOTS, m->layout.aux_offset);
        std::copy_n(layout.stats_offset, CALIPER_LIVE_SLOTS, m->layout.stats_offset);
        m->hdr = h;
        return true;
    }

    std::string         session_;
    std::string         script_;
    uint64_t            start_ms_ = 0;
    std::shared_ptr<void> control_;
    CaliperLiveControl* ctl_ = nullptr;
    std::shared_ptr<void> device_;
    int32_t             pid_ = 0;
#ifdef __linux__
    std::shared_ptr<Admission> admission_;   // the reader lock, shared with pending CUDA reads
    bool                cuda_ = false;
#endif
    uint64_t            gen_seen_ = UINT64_MAX;
    std::vector<Mapped> maps_;
};

// --- discovery -------------------------------------------------------------------

// Read-only look at a session's control segment.
struct CtlPeek {
    bool     inspected = false;
    bool     ok = false;
    uint64_t magic = 0;
    int32_t  client_pid = 0;
    int32_t  any_version_pid = 0;   // identity for any version with the same table shape
    uint32_t version = 0;
    uint64_t start_ms = 0;
    uint32_t state = 0;
    int32_t  views = 0;
    int32_t  viewer_pid = 0;
    uint64_t heartbeat_age_ns = UINT64_MAX;
#ifdef __linux__
    bool     missing = false;
    bool     reader = false;
    uint64_t inode = 0;
    LockState producer = LockState::Unknown;
#endif
    std::vector<std::string> segments;
};

CtlPeek peek_ctl(int fd, const struct stat& st, const std::string& session) {
    CtlPeek r;
    const uint64_t len = ctl_bytes();
    const bool full = shm_size_ok(st, len);
#ifdef __linux__
    if (!full) return r;
#else
    if (st.st_size < (off_t)sizeof(r.magic)) return r;
#endif
    const size_t map_len = full ? (size_t)len : sizeof(r.magic);
    void* p = mmap(nullptr, map_len, PROT_READ, MAP_SHARED, fd, 0);
    if (p == MAP_FAILED) return r;
    const auto* c = static_cast<const CaliperLiveControl*>(p);
    r.inspected = true;
    r.magic = load_acquire(&c->magic);
    // Shared structs are append-only, so a control of another protocol version
    // with the same table shape has its PID and its rows in the same positions.
    if (full && r.magic == CALIPER_LIVE_CTL_MAGIC &&
        c->struct_size >= sizeof(CaliperLiveControl) && c->struct_size <= len &&
        c->entry_size == sizeof(CaliperLiveViewEntry) &&
        c->max_views == CALIPER_LIVE_MAX_VIEWS && c->client_pid > 0 &&
        cstr(c->session, sizeof c->session) == session) {
        r.any_version_pid = c->client_pid;
        r.version = c->version;
        r.ok = c->version == CALIPER_LIVE_PROTOCOL_VERSION;
        r.client_pid = r.ok ? c->client_pid : 0;
        r.start_ms = c->start_unix_ms;
        r.state = load_acquire(&c->state);
        r.viewer_pid = load_acquire(&c->viewer_pid);
        const uint64_t hb = load_acquire(&c->viewer_heartbeat_ns);
        const uint64_t now = now_ns();
        r.heartbeat_age_ns = hb == 0 ? UINT64_MAX : (now > hb ? now - hb : 0);
        // An interrupted add can leave the name in a free row under an odd
        // generation. Include it for cleanup, never in the live view count.
        const bool editing = load_acquire(&c->generation) & 1;
        for (const auto& e : c->views) {
            if (e.state != CALIPER_LIVE_ENTRY_ACTIVE && !editing) continue;
            const std::string name = cstr(e.segment, sizeof e.segment);
            if (e.view_id > 0 && e.view_id <= kMaxViewId && name == seg_name(session, e.view_id)) {
                r.segments.push_back(name);
                if (e.state == CALIPER_LIVE_ENTRY_ACTIVE) ++r.views;
            }
        }
    }
    munmap(p, map_len);
    return r;
}

CtlPeek peek_ctl(const std::string& session) {
    const int fd = shm_open(ctl_name(session).c_str(), kPeekFlags, 0);
    CtlPeek result;
    if (fd < 0) {
#ifdef __linux__
        result.missing = errno == ENOENT;
#endif
        return result;
    }
    struct stat st{};
    if (fstat(fd, &st) == 0 && st.st_uid == getuid()) {
        result = peek_ctl(fd, st, session);
#ifdef __linux__
        result.inode = (uint64_t)st.st_ino;
        if (result.any_version_pid > 0) result.producer = probe_owner_lock(fd);
        result.reader = result.ok && reader_lock_held(fd);
#endif
    }
    close(fd);
    return result;
}

#ifdef __APPLE__
bool same_process(const SessionFile& f) {
    if (!pid_alive(f.pid)) return false;
    if (!f.proc_start_us) return true;
    const uint64_t now = proc_start_us(f.pid);
    return now == 0 || now == f.proc_start_us;
}
#endif

void reclaim(const std::string& path, const SessionFile& f, const struct stat& identity) {
    const SessionDirectoryLock lock(path, /*wait=*/false);
    if (!lock || !session_file_matches(path, identity)) return;
    if (reclaim_shm_session(f.session, &f) && session_file_matches(path, identity))
        unlink(path.c_str());
}

void remove_stale_temp(const std::string& path, const std::string& name, size_t suffix) {
    const char* first = name.data() + suffix;
    const char* last = name.data() + name.size();
    int32_t writer = 0;
    const auto parsed = std::from_chars(first, last, writer);
    if (parsed.ec != std::errc{} || writer <= 0) return;
#ifdef __linux__
    if (parsed.ptr != last) {
        if (*parsed.ptr != '-') return;
        uint64_t attempt = 0;
        const auto extra = std::from_chars(parsed.ptr + 1, last, attempt);
        if (extra.ec != std::errc{} || extra.ptr != last || attempt == 0) return;
    }
#else
    if (parsed.ptr != last) return;
#endif
    const SessionDirectoryLock lock(path, /*wait=*/false);
    struct stat st{};
#ifdef __linux__
    // Each Linux writer holds the directory lock from open to rename. A
    // temporary file that exists while this lock is held has no writer.
    const bool abandoned = true;
#else
    const bool abandoned = !pid_alive(writer);
#endif
    if (lock && lstat(path.c_str(), &st) == 0 && S_ISREG(st.st_mode) && st.st_uid == getuid() &&
        abandoned && session_file_matches(path, st))
        unlink(path.c_str());
}

// An old record can outlive its control or name a view that another writer owns.
// Check the view itself before unlink, including when a previous cleanup stopped.
//
// With a control (ctl), the caller has proof that the control's producer is
// dead. On Linux a producer links only complete objects, and the control
// outlives its views. An object that is not a complete view of that producer is
// thus not its property: it stays, and it does not hold the cleanup back.
// On Apple a name exists before its content, so an unproven object stops the
// cleanup and the control stays for a later attempt.
bool reclaim_view(const std::string& session, const std::string& name, int32_t pid,
                  const CtlPeek* ctl) {
#ifdef __linux__
    const bool foreign = ctl != nullptr;   // the result for an object that is not the producer's
#else
    const bool foreign = false;
#endif
    const std::string prefix = seg_prefix(session) + "v";
    if (name.compare(0, prefix.size(), prefix) != 0) return true;
    uint64_t id = 0;
    const char* end = name.data() + name.size();
    const auto parsed = std::from_chars(name.data() + prefix.size(), end, id);
    if (parsed.ec != std::errc{} || parsed.ptr != end || !id || id > kMaxViewId ||
        name != seg_name(session, id)) return true;

    const int fd = shm_open(name.c_str(), kPeekFlags, 0);
    // A link, a FIFO without a writer or an object of another mode is not a view.
    if (fd < 0)
        return errno == ENOENT || (foreign && (errno == EACCES || errno == ELOOP || errno == ENXIO));
    struct stat st{};
    if (fstat(fd, &st) != 0) { close(fd); return false; }
    if (st.st_uid != getuid() || st.st_size < (off_t)sizeof(CaliperLiveSegmentHeader) ||
        !shm_size_ok(st, st.st_size)) {
        close(fd);
        return foreign;
    }
    void* p = mmap(nullptr, sizeof(CaliperLiveSegmentHeader), PROT_READ, MAP_SHARED, fd, 0);
    close(fd);
    if (p == MAP_FAILED) return false;
    const auto* h = static_cast<const CaliperLiveSegmentHeader*>(p);
    // The comparison of two stored PIDs needs no process lookup. Only Apple
    // passes pid 0, and Apple has one PID namespace.
#ifdef __APPLE__
    // A dead Apple session of another protocol version stays reclaimable. Its
    // views carry that version, and the caller gives the PID of their writer.
    const bool version_ok = ctl && ctl->any_version_pid > 0 ? h->version == ctl->version :
                            h->version == CALIPER_LIVE_PROTOCOL_VERSION || pid != 0;
    const bool writer_ok = pid ? h->writer_pid == pid : !pid_alive(h->writer_pid);
#else
    const bool version_ok = h->version == CALIPER_LIVE_PROTOCOL_VERSION;
    const bool writer_ok = h->writer_pid == pid;
#endif
    const bool owned = h->magic == CALIPER_LIVE_SEG_MAGIC && version_ok && writer_ok &&
                       h->struct_size >= sizeof(*h) && h->segment_bytes == (uint64_t)st.st_size &&
                       h->view_id == id && h->writer_pid > 0
#ifdef __linux__
                       // A complete view passes the same layout checks as for a reader.
                       && header_ok(h, (uint64_t)st.st_size, nullptr)
#endif
                       ;
    // A legacy Darwin record can pair an empty control with an empty view.
    const bool empty = ctl && !ctl->magic && !h->magic && !h->writer_pid && !h->view_id;
    auto mapping = own_mapping(p, sizeof(*h));
    if (!owned && !empty) return foreign;

    if (!ctl) {
        const int current = shm_open(ctl_name(session).c_str(), kPeekFlags, 0);
        if (current >= 0) { close(current); return false; }
        if (errno != ENOENT) return false;
    }
#ifdef __linux__
    return unlink_owned_shm(name, st);
#else
    return shm_unlink(name.c_str()) == 0 || errno == ENOENT;
#endif
}

bool control_is_current(const std::string& session, const struct stat& identity,
                        const CtlPeek& before) {
    const int fd = shm_open(ctl_name(session).c_str(), kPeekFlags, 0);
    if (fd < 0) return false;
    struct stat current{};
    bool matches = fstat(fd, &current) == 0 && same_file(identity, current);
#ifdef __APPLE__
    // Darwin returns inode zero for POSIX shm. Check the control owner again.
    if (matches) {
        const CtlPeek now = peek_ctl(fd, current, session);
        matches = current.st_size == identity.st_size && now.inspected == before.inspected &&
                  now.magic == before.magic && now.version == before.version &&
                  now.any_version_pid == before.any_version_pid && now.start_ms == before.start_ms;
    }
#else
    (void)before;
#endif
    close(fd);
    return matches;
}

}  // namespace

#ifdef __APPLE__
bool reclaim_orphan_view(const std::string& session, const std::string& name) {
    // A new client owns the control, but a collision alone does not prove
    // that the previous view writer died. Check the writer in the header.
    const CtlPeek ctl = peek_ctl(session);
    return ctl.ok && ctl.client_pid == getpid() && reclaim_view(session, name, 0, &ctl);
}
#endif

#ifdef __linux__
// The Linux rule has two parts. The object must be a complete control of this
// session, and its producer lock must be free. No PID takes part: a PID from
// another namespace can be absent here while its process runs.
bool reclaim_shm_session(const std::string& session, const SessionFile* stale) {
    const std::string name = ctl_name(session);
    const LockFd control([&] { return shm_open(name.c_str(), O_RDWR, 0); });
    const int open_error = errno;
    const int fd = control.get();
    if (fd < 0) {
        if (open_error != ENOENT) return false;
        // The control went without its views only if another program removed
        // it. Finish the views that still identify the writer of this record.
        if (stale) {
            for (const auto& segment : stale->segments)
                if (!reclaim_view(session, segment, stale->pid, nullptr)) return false;
        }
        return true;
    }
    struct stat st{};
    if (fstat(fd, &st) != 0 || st.st_uid != getuid()) return false;
    // One process reclaims at a time, including two threads of one process.
    if (!ofd_try_lock(fd, kReclaimLockByte)) return false;
    // The locks are on fd, so no mapping can come from it: a fork child keeps
    // mappings. Read the control through a second description of the inode.
    auto peek = [&] {
        CtlPeek result;
        const int view = shm_open(name.c_str(), kPeekFlags, 0);
        if (view < 0) return result;
        struct stat same{};
        if (fstat(view, &same) == 0 && same_file(st, same)) result = peek_ctl(view, same, session);
        close(view);
        return result;
    };
    // The producer writes these identity fields once, before the name exists.
    const CtlPeek identity = peek();
    if (stale && identity.ok &&
        (identity.client_pid != stale->pid || identity.start_ms != stale->start_unix_ms ||
         (stale->control_ino && stale->control_ino != (uint64_t)st.st_ino)))
        return true;   // Only the obsolete record belongs to this cleanup.
    // A name without a complete control has no proof of ownership.
    if (!identity.ok) return false;
    // The lock is the proof of life. It stays with this descriptor until the
    // name has gone, so the table below cannot change.
    if (flock(fd, LOCK_EX | LOCK_NB) != 0) return false;
    const CtlPeek ctl = peek();
    if (!ctl.ok || !control_is_current(session, st, ctl)) return false;

    bool complete = true;
    std::vector<std::string> names = ctl.segments;
    if (stale) names.insert(names.end(), stale->segments.begin(), stale->segments.end());
    std::sort(names.begin(), names.end());
    names.erase(std::unique(names.begin(), names.end()), names.end());
    for (const auto& segment : names)
        if (!reclaim_view(session, segment, ctl.client_pid, &ctl)) complete = false;
    // Keep the control and record for a later attempt on any incomplete step.
    return complete && unlink_owned_shm(name, st);
}
#else
// Darwin has one PID namespace and no file locks on POSIX shared memory, so
// the PID in the control is the proof of life there.
bool reclaim_shm_session(const std::string& session, const SessionFile* stale) {
    const std::string name = ctl_name(session);
    const int fd = shm_open(name.c_str(), kPeekFlags, 0);
    if (fd < 0) {
        if (errno != ENOENT) return false;
        // Older Darwin listers removed the control first. Finish only the
        // views that still identify the dead writer from this record.
        if (stale) {
            for (const auto& segment : stale->segments)
                if (!reclaim_view(session, segment, stale->pid, nullptr)) return false;
        }
        return true;
    }
    struct stat st{};
    if (fstat(fd, &st) != 0 || st.st_uid != getuid()) { close(fd); return false; }
    const CtlPeek ctl = peek_ctl(fd, st, session);
    if (stale && ctl.any_version_pid > 0 &&
        (ctl.any_version_pid != stale->pid || ctl.start_ms != stale->start_unix_ms ||
         ctl.version != (uint32_t)stale->protocol)) {
        close(fd);
        return true;   // Only the obsolete record belongs to this cleanup.
    }
    // A control of another version needs the same table shape to identify its
    // producer and views. An initialized control of unknown layout stays.
    const bool dead = ctl.any_version_pid > 0 && (stale || !pid_alive(ctl.any_version_pid));
    const bool reclaimable = dead || (ctl.inspected && ctl.magic == 0) || st.st_size == 0;
    if (!reclaimable || !control_is_current(session, st, ctl)) { close(fd); return false; }

    bool complete = true;
    std::vector<std::string> names = ctl.segments;
    if (stale) names.insert(names.end(), stale->segments.begin(), stale->segments.end());
    std::sort(names.begin(), names.end());
    names.erase(std::unique(names.begin(), names.end()), names.end());
    for (const auto& segment : names)
        if (!reclaim_view(session, segment, stale ? stale->pid : ctl.any_version_pid, &ctl)) complete = false;
    // Keep the control and record for a later listing on any incomplete step.
    complete = complete && control_is_current(session, st, ctl) &&
               (shm_unlink(name.c_str()) == 0 || errno == ENOENT);
    close(fd);
    return complete;
}
#endif

std::unique_ptr<Source> open_shm_source(const std::string& session, void* mtl_device,
                                        std::string* err, OpenFail* fail) {
    OpenFail dummy;
    OpenFail& f = fail ? *fail : dummy;
    f = OpenFail::Refused;
    if (!valid_session(session.c_str())) {
        *err = "session must be 1..20 chars of [A-Za-z0-9._-]";
        return nullptr;
    }
    std::shared_ptr<void> device;
#ifdef __APPLE__
    if (!mtl_device) {
        *err = "no Metal device";
        return nullptr;
    }
    device = retain_metal_device(mtl_device);
#else
    (void)mtl_device;
#endif
    const std::string name = ctl_name(session);
    int fd = shm_open(name.c_str(), O_RDWR, 0);
    if (fd < 0) {
        if (errno == ENOENT) f = OpenFail::Missing;
        *err = "no live session '" + session + "' (shm_open('" + name + "'): " +
               std::strerror(errno) + ")";
        return nullptr;
    }
    struct stat st{};
    const uint64_t len = ctl_bytes();
    const bool stat_ok = fstat(fd, &st) == 0;
    if (!stat_ok || !shm_size_ok(st, len)) {
        close(fd);
        if (stat_ok && st.st_size == 0) f = OpenFail::Starting;
        *err = "session '" + session + "': control segment size or backing is invalid";
        return nullptr;
    }
#ifdef __linux__
    const int reserve_error = posix_fallocate(fd, 0, (off_t)len);
    if (reserve_error) {
        close(fd);
        *err = std::string("control backing: ") + std::strerror(reserve_error);
        return nullptr;
    }
#endif
    void* p = mmap(nullptr, (size_t)len, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    const int map_error = errno;
    close(fd);
#ifdef __linux__
    // The reader lock has an open file description of its own, which no
    // mapping comes from. A fork child inherits mappings and their references.
    LockFd reader([&] { return shm_open(name.c_str(), O_RDWR, 0); });
    struct stat locked{};
    if (reader.get() < 0 || fstat(reader.get(), &locked) != 0 || !same_file(st, locked)) {
        if (p != MAP_FAILED) munmap(p, (size_t)len);
        *err = "session '" + session + "': control changed during open";
        return nullptr;
    }
#endif
    if (p == MAP_FAILED) {
        *err = std::string("mmap(control): ") + std::strerror(map_error);
        return nullptr;
    }
    auto control = own_mapping(p, (size_t)len);
    auto* ctl = static_cast<CaliperLiveControl*>(control.get());
    std::string why;
    const uint64_t magic = load_acquire(&ctl->magic);
    if (magic == 0) {
        f = OpenFail::Starting;
        why = "session is still starting";
    } else if (magic != CALIPER_LIVE_CTL_MAGIC) {
        why = "bad control magic";
    } else if (ctl->version != CALIPER_LIVE_PROTOCOL_VERSION) {
        why = "protocol version mismatch (session v" + std::to_string(ctl->version) + ", viewer v" +
              std::to_string(CALIPER_LIVE_PROTOCOL_VERSION) + ")";
    } else if (ctl->struct_size < sizeof(CaliperLiveControl) ||
               ctl->entry_size != sizeof(CaliperLiveViewEntry) ||
               ctl->max_views != CALIPER_LIVE_MAX_VIEWS || ctl->client_pid <= 0 ||
               cstr(ctl->session, sizeof ctl->session) != session) {
        why = "control layout mismatch";
    } else {
        // One viewer per session: the claims are single-reader words.
#ifdef __linux__
        // The reader lock admits one reader, and the kernel releases it when
        // that reader dies. The heartbeat reports demand only.
        if (!ofd_try_lock(reader.get(), kReaderLockByte))
            why = "session has a reader (one viewer per session)";
#else
        const int32_t vp = load_acquire(&ctl->viewer_pid);
        const uint64_t hb = load_acquire(&ctl->viewer_heartbeat_ns);
        const uint64_t now = now_ns();
        if (vp > 0 && vp != (int32_t)getpid() && pid_alive(vp) && hb &&
            (now < hb || now - hb < CALIPER_LIVE_ATTACH_WINDOW_NS))
            why = "session is being viewed by pid " + std::to_string(vp) + " (one viewer per session)";
#endif
    }
    if (!why.empty()) {
        *err = "session '" + session + "': " + why;
        return nullptr;
    }
    f = OpenFail::None;
    auto source = std::make_unique<ShmSource>(session, std::move(control), std::move(device));
#ifdef __linux__
    source->adopt(reader);
#endif
    return source;
}

#ifdef __linux__
std::unique_ptr<Source> open_cuda_source(const std::string& session, const std::string& file,
                                         std::string* error, OpenFail* why) {
    if (why) *why = OpenFail::Refused;
    SessionFile owner;
    if (!read_session_file(file, &owner)) {
        *error = "CUDA reads require the live session file";
        return {};
    }
    auto source = open_shm_source(session, nullptr, error, why);
    if (!source) return {};
    if (!static_cast<ShmSource&>(*source).enable_cuda(owner)) {
        if (why) *why = OpenFail::Refused;
        *error = "session file does not identify the live producer";
        return {};
    }
    return source;
}

std::unique_ptr<CudaRead> read_cuda(Source& source, uint64_t key, uint64_t after_seq,
                                    void* stream, const CudaSubmit& submit, std::string* error) {
    if (error) error->clear();
    auto fail = [&](const char* reason) -> std::unique_ptr<CudaRead> {
        if (error) *error = reason;
        return {};
    };
    if (!stream || !submit) return fail("A CUDA read needs a stream and a callback.");
    auto* shm = dynamic_cast<ShmSource*>(&source);
    static const Events cu;
    auto read = std::make_unique<PendingRead>(cu);
    CudaSlot slot;
    if (!shm) return fail("A CUDA read needs a shared memory source.");
    if (!cu.supports(stream, &read->context, &slot.device))
        return fail("The CUDA stream, context or device cannot read shared slots.");
    slot.context = read->context;
    read->claim = shm->claim_cuda(key, after_seq, &slot, error);
    if (!read->claim) return {};
    if (cu.create(&read->event, 0)) return fail("CUDA could not create a completion event.");
    read->stream = stream;
    if (!submit(slot, stream)) return fail("The CUDA read callback failed.");
    if (!read->current() || cu.record(read->event, stream))
        return fail("CUDA could not record completion for the claimed live slot.");
    read->recorded = true;
    return read;
}
#endif

bool list_sessions(const std::string& root, std::vector<SessionEntry>* out, std::string* err) {
    out->clear();
    const std::string dir = sessions_dir(root);
    DIR* d = opendir(dir.c_str());
    if (!d) {
        if (errno == ENOENT) return true;   // nobody ever opened a session here
        if (err) *err = "opendir('" + dir + "'): " + std::strerror(errno);
        return false;
    }
    std::vector<std::string> names;
    while (dirent* de = readdir(d)) names.emplace_back(de->d_name);
    closedir(d);
#ifdef __linux__
    struct stat shm{};
    const bool have_shm = stat("/dev/shm", &shm) == 0;
#endif
    for (const auto& n : names) {
        const std::string path = dir + "/" + n;
        if (n.size() < 6 || n.compare(n.size() - 5, 5, ".json") != 0) {
            const size_t tmp = n.rfind(".json.tmp.");
            if (tmp != std::string::npos) remove_stale_temp(path, n, tmp + 10);
            continue;
        }
        SessionFile f;
        struct stat identity{};
        if (!read_session_file(path, &f, &identity)) continue;
#ifdef __linux__
        // A lister with another /dev/shm cannot reclaim this record's views.
        // Legacy records can prove ownership only through a matching control.
        if (f.control_ino &&
            (!have_shm || f.shm_dev != (uint64_t)shm.st_dev || f.shm_dir_ino != (uint64_t)shm.st_ino ||
             (!f.boot.empty() && f.boot != boot_id()))) continue;
        const CtlPeek c = peek_ctl(f.session);
        const bool owned = c.any_version_pid == f.pid && c.start_ms == f.start_unix_ms &&
                           c.version == (uint32_t)f.protocol && (!f.control_ino || c.inode == f.control_ino);
        const LockState owner = owned ? c.producer :
                                f.control_ino ? session_record_lock(path, identity) : LockState::Unknown;
        if (owner == LockState::Free) reclaim(path, f, identity);
        if (owner != LockState::Held || (!owned && !c.missing) ||
            !session_file_matches(path, identity)) continue;
#else
        const bool live = same_process(f);
        if (!live) {
            reclaim(path, f, identity);
            continue;
        }
#endif
        SessionEntry e;
        e.path = path;
        e.session = f.session;
        e.script = f.script;
        e.pid = f.pid;
        e.protocol = f.protocol;
        e.start_unix_ms = f.start_unix_ms;
        e.view_count = (int32_t)f.views.size();
        e.views = f.views;
#ifdef __linux__
        e.alive = owned && c.state == CALIPER_LIVE_SESSION_OPEN;
        e.starting = c.missing;
        if (owned && c.ok) {
            e.view_count = c.views;
            e.viewed = c.reader;
            if (e.viewed && c.viewer_pid > 0) e.viewer_pid = c.viewer_pid;
        }
#else
        if (f.protocol == (int32_t)CALIPER_LIVE_PROTOCOL_VERSION) {
            const CtlPeek c = peek_ctl(f.session);
            const bool owned = c.ok && c.client_pid == f.pid &&
                               (!f.start_unix_ms || c.start_ms == f.start_unix_ms);
            e.alive = owned && c.state == CALIPER_LIVE_SESSION_OPEN;
            e.starting = !c.ok;   // absent or not initialised yet
            if (owned) e.view_count = c.views;
            if (owned && c.viewer_pid > 0 && c.heartbeat_age_ns < CALIPER_LIVE_ATTACH_WINDOW_NS &&
                pid_alive(c.viewer_pid))
                e.viewer_pid = c.viewer_pid;
        } else {
            e.alive = true;   // its process runs; this viewer cannot attach (compatible = 0)
        }
#endif
        out->push_back(std::move(e));
    }
    std::sort(out->begin(), out->end(), [](const SessionEntry& a, const SessionEntry& b) {
        return a.start_unix_ms != b.start_unix_ms ? a.start_unix_ms > b.start_unix_ms : a.pid > b.pid;
    });
    return true;
}

namespace {

struct StreamHost {
    std::string name;
#ifdef __linux__
    uint64_t net_ns = 0;
#endif
};

// Read an owner-only regular file. The open descriptor stays tied to the
// record across replacement and until any cleanup finishes.
bool read_stream_file(int directory, const std::string& name, const std::string& path,
                      const StreamHost& host, bool temporary, SessionEntry* e) {
    auto private_record = [](const struct stat& st) {
        constexpr off_t kMaxBytes = 64 * 1024;
        return S_ISREG(st.st_mode) && st.st_uid == getuid() && (st.st_mode & 077) == 0 &&
               st.st_size > 0 && st.st_size <= kMaxBytes;
    };
    struct stat ls{};
    if (fstatat(directory, name.c_str(), &ls, AT_SYMLINK_NOFOLLOW) != 0 || !private_record(ls))
        return false;
    const int flags = O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC;
#ifdef __linux__
    const LockFd record([&] {
        // Exclusive flock needs write access on some file systems.
        const int fd = openat(directory, name.c_str(), O_RDWR | flags);
        if (fd < 0 && (errno == EACCES || errno == EROFS))
            return openat(directory, name.c_str(), O_RDONLY | flags);
        return fd;
    });
    const int fd = record.get();
#else
    (void)temporary;
    const int fd = openat(directory, name.c_str(), O_RDONLY | flags);
#endif
    if (fd < 0) return false;
    struct stat st{};
    const bool valid = fstat(fd, &st) == 0 && same_file(ls, st) && private_record(st);
    std::string text(valid ? (size_t)st.st_size : 0, '\0');
    size_t offset = 0;
    while (offset < text.size()) {
        const ssize_t n = read(fd, text.data() + offset, text.size() - offset);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) break;
        offset += (size_t)n;
    }
#ifndef __linux__
    close(fd);
#endif
    if (!valid || offset != text.size()) return false;
    caliper_net::Json j;
    std::string err;
    if (!caliper_net::Json::parse(text.data(), text.size(), &j, &err) || !j.is_object()) return false;
    auto str = [&](const char* k) -> std::string {
        const caliper_net::Json* v = j.find(k);
        return v && v->is_string() ? v->as_string() : std::string();
    };
    auto u64 = [&](const char* k) -> uint64_t {
        const caliper_net::Json* v = j.find(k);
        uint64_t x = 0;
        return v && v->get_u64(&x) ? x : 0;
    };
#ifdef __linux__
    // Version 1 has no owner lock. Keep those files because there is no proof
    // that their producer has exited, and omit them from discovery.
    if (u64("version") != 2) return false;
#else
    if (u64("version") != 1) return false;
#endif
    const uint64_t pid = u64("pid"), port = u64("port");
    const std::string url = str("stream_url");
    const std::string session = str("session");
    if (pid == 0 || pid > INT32_MAX || port == 0 || port > 65535 || session.empty() || session.size() > 128) return false;
    // Written on this machine: a data folder shared with another machine
    // holds its files too, whose pids and ports mean nothing here.
    if (str("host") != host.name) return false;
#ifdef __linux__
    // The hostname alone cannot identify the kernel or its loopback network.
    // Skip records from a different boot or network before any cleanup.
    if (boot_id().empty() || str("boot_id") != boot_id() || !host.net_ns || u64("net_ns") != host.net_ns)
        return false;
#endif
    // A stream on loopback at its own port, nothing else: the token is only
    // ever sent to 127.0.0.1.
    const std::string want = "ws://127.0.0.1:" + std::to_string(port) + "/v3/stream?token=";
    if (url.compare(0, want.size(), want) != 0 || url.size() == want.size() ||
        url.find_first_of("&#/ ", want.size()) != std::string::npos)
        return false;
    const uint64_t start_ms = u64("start_unix_ms");
    struct stat current{};
#ifdef __linux__
    // The writer locks each inode before it writes the record. Hold a cleanup
    // lock until unlink and recheck the name against the opened inode. A
    // writer can replace only its own, still-locked publication.
    int rc;
    do { rc = flock(fd, LOCK_EX | LOCK_NB); } while (rc < 0 && errno == EINTR);
    const bool live = rc < 0 && errno == EWOULDBLOCK;
    if (rc < 0 && !live) return false;
    if (fstatat(directory, name.c_str(), &current, AT_SYMLINK_NOFOLLOW) != 0 || !same_file(st, current))
        return false;
    if (rc == 0) unlinkat(directory, name.c_str(), 0);
    if (!live || temporary) return false;
#else
    // A process on this host must have started before it wrote the record.
    const uint64_t proc_us = proc_start_us((int32_t)pid);
    if (!pid_alive((int32_t)pid) || (proc_us && start_ms && proc_us > start_ms * 1000ull + 1000000ull)) {
        if (fstatat(directory, name.c_str(), &current, AT_SYMLINK_NOFOLLOW) == 0 && same_file(st, current))
            unlinkat(directory, name.c_str(), 0);
        return false;
    }
#endif
    e->path = path;
    e->session = session;
    e->script = str("script");
    e->pid = (int32_t)pid;
    e->protocol = (int32_t)CALIPER_LIVE_PROTOCOL_VERSION;
    e->start_unix_ms = start_ms;
    e->alive = true;
    e->stream_url = url;
    const caliper_net::Json* c = j.find("control");
    e->control = c && c->is_bool() && c->as_bool();
    if (const caliper_net::Json* v = j.find("views"); v && v->is_array())
        for (const caliper_net::Json& x : v->items())
            if (x.is_string() && e->views.size() < 256) e->views.push_back(x.as_string());
    e->view_count = (int32_t)e->views.size();
    return true;
}

}  // namespace

bool list_streams(const std::string& root, std::vector<SessionEntry>* out, std::string* err) {
    out->clear();
    const std::string dir = streams_dir(root);
    DIR* d = opendir(dir.c_str());
    if (!d) {
        if (errno == ENOENT) return true;   // no script has served here
        if (err) *err = "opendir('" + dir + "'): " + std::strerror(errno);
        return false;
    }
    std::vector<std::string> names;
    while (dirent* de = readdir(d)) names.emplace_back(de->d_name);
    const int directory = dirfd(d);
    char host_buf[256] = {0};
    gethostname(host_buf, sizeof host_buf - 1);
    StreamHost host{host_buf};
#ifdef __linux__
    struct stat net{};
    if (stat("/proc/thread-self/ns/net", &net) == 0) host.net_ns = net.st_ino;
#endif
    for (const auto& n : names) {
#ifdef __linux__
        constexpr std::string_view kTempMarker = ".tmp.v2.";
        const size_t tmp = n.rfind(kTempMarker);
        const bool temporary = tmp != std::string::npos && tmp + kTempMarker.size() + 16 == n.size() &&
            n.find_first_not_of("0123456789abcdef", tmp + kTempMarker.size()) == std::string::npos;
#else
        constexpr bool temporary = false;
        const size_t tmp = n.find(".json.tmp.");
        if (tmp != std::string::npos) {
            const int32_t writer = (int32_t)std::atoi(n.c_str() + tmp + 10);
            struct stat st{};
            if (!pid_alive(writer) && fstatat(directory, n.c_str(), &st, AT_SYMLINK_NOFOLLOW) == 0 && st.st_uid == getuid())
                unlinkat(directory, n.c_str(), 0);
            continue;
        }
#endif
        if (!temporary && (n.size() < 6 || n.compare(n.size() - 5, 5, ".json") != 0)) continue;
        SessionEntry e;
        if (read_stream_file(directory, n, dir + "/" + n, host, temporary, &e)) out->push_back(std::move(e));
    }
    closedir(d);
    std::sort(out->begin(), out->end(), [](const SessionEntry& a, const SessionEntry& b) {
        return a.start_unix_ms != b.start_unix_ms ? a.start_unix_ms > b.start_unix_ms : a.pid > b.pid;
    });
    return true;
}

}  // namespace caliper_live

// ---------------------------------------------------------------------------
// C ABI: discovery
// ---------------------------------------------------------------------------
extern "C" const char* caliper_live_data_root(void) {
    static thread_local std::string s;
    s = caliper_live::data_root(nullptr);
    return s.c_str();
}

extern "C" int caliper_live_list_sessions_in(const char* root, CaliperLiveSessionInfo* out, int cap) {
    using namespace caliper_live;
    if (cap < 0 || (cap > 0 && !out)) {
        live_err() = "live_list_sessions: null out with cap > 0";
        return -1;
    }
    for (int i = 0; i < cap; ++i)
        if (out[i].struct_size < sizeof(CaliperLiveSessionInfo)) {
            live_err() = "live_list_sessions: short CaliperLiveSessionInfo";
            return -1;
        }
    std::vector<SessionEntry> v;
    std::string err;
    if (!list_sessions(caliper_live::data_root(root), &v, &err)) {
        live_err() = "live_list_sessions: " + err;
        return -1;
    }
    for (int i = 0; i < cap && i < (int)v.size(); ++i) {
        const SessionEntry& e = v[(size_t)i];
        CaliperLiveSessionInfo& o = out[i];
        const size_t sz = o.struct_size;
        o = CaliperLiveSessionInfo{};
        o.struct_size = sz;
        o.pid = e.pid;
        o.alive = e.alive ? 1 : 0;
        o.view_count = e.view_count;
        o.protocol = e.protocol;
        o.start_unix_ms = e.start_unix_ms;
        o.viewer_pid = e.viewer_pid;
        o.compatible = e.protocol == (int32_t)CALIPER_LIVE_PROTOCOL_VERSION ? 1 : 0;
        std::snprintf(o.session, sizeof o.session, "%s", e.session.c_str());
        std::snprintf(o.script, sizeof o.script, "%s", e.script.c_str());
        std::snprintf(o.path, sizeof o.path, "%s", e.path.c_str());
    }
    live_err().clear();
    return (int)v.size();
}

extern "C" int caliper_live_list_sessions(CaliperLiveSessionInfo* out, int cap) {
    return caliper_live_list_sessions_in(nullptr, out, cap);
}
