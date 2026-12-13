// local_shm.cpp: pure C++17 POSIX shared-memory client implementing
// include/caliper/live.h without Metal, Foundation, or Objective-C.
#include "local_shm.h"

#include <stdexcept>

#if defined(__APPLE__)
#include "caliper/live.h"
#include "live/live_shm.h"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <map>
#include <mutex>
#include <set>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

namespace caliper::detail {

using namespace caliper_live;

namespace {

void* create_shm(const std::string& name, uint64_t len, int* err_no) {
    int fd = shm_open(name.c_str(), O_CREAT | O_EXCL | O_RDWR, 0600);
    if (fd < 0) {
        *err_no = errno;
        return nullptr;
    }
    if (ftruncate(fd, static_cast<off_t>(len)) != 0) {
        *err_no = errno;
        ::close(fd);
        shm_unlink(name.c_str());
        return nullptr;
    }
    void* p = mmap(nullptr, static_cast<size_t>(len), PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    ::close(fd);
    if (p == MAP_FAILED) {
        *err_no = errno;
        shm_unlink(name.c_str());
        return nullptr;
    }
    return p;
}

std::mutex& open_files_mu() {
    static std::mutex m;
    return m;
}
std::set<std::string>& open_files_set() {
    static std::set<std::string> s;
    return s;
}

std::string default_token() {
    char b[24];
    std::snprintf(b, sizeof b, "clp-%d-%06x", static_cast<int>(getpid()), arc4random_uniform(0x1000000u));
    return b;
}

struct SegmentKey {
    uint32_t kind = 0;
    int32_t dtype = 0;
    std::vector<int64_t> shape;
    int64_t aux_count = 0;
    bool operator==(const SegmentKey& o) const {
        return kind == o.kind && dtype == o.dtype && shape == o.shape && aux_count == o.aux_count;
    }
    bool operator!=(const SegmentKey& o) const { return !(*this == o); }
};

struct Segment {
    std::string shm_name;
    std::string view_name;
    void* base = nullptr;
    uint64_t len = 0;
    CaliperLiveSegmentHeader* hdr = nullptr;
    Layout layout;
    SegmentKey key;
    int table_index = -1;
    uint64_t series_total = 0;

    ~Segment() {
        if (base) munmap(base, static_cast<size_t>(len));
    }
};

}  // namespace

struct LocalShmClient::Impl {
    mutable std::mutex mu;
    bool open = false;
    std::string session;
    std::string ctl_shm;
    std::string file;
    SessionFile meta;
    CaliperLiveControl* ctl = nullptr;
    uint64_t ctl_len = 0;
    std::vector<std::unique_ptr<Segment>> rows;
    std::map<std::string, int> by_name;
    uint64_t next_view_id = 1;

    Impl() : rows(CALIPER_LIVE_MAX_VIEWS) {}

    void table_begin() {
        const uint64_t g = __atomic_load_n(&ctl->generation, __ATOMIC_RELAXED);
        __atomic_store_n(&ctl->generation, g + 1, __ATOMIC_RELAXED);
        __atomic_thread_fence(__ATOMIC_RELEASE);
    }

    void table_end() {
        const uint64_t g = __atomic_load_n(&ctl->generation, __ATOMIC_RELAXED);
        __atomic_store_n(&ctl->generation, g + 1, __ATOMIC_RELEASE);
    }

    void write_file() {
        if (file.empty()) return;
        meta.views.clear();
        meta.segments.assign(1, ctl_shm);
        for (const auto& s : rows) {
            if (!s) continue;
            meta.views.push_back(s->view_name);
            meta.segments.push_back(s->shm_name);
        }
        write_session_file(file, meta, nullptr);
    }

    void unlink_row_locked(int row) {
        if (row < 0 || row >= CALIPER_LIVE_MAX_VIEWS || !rows[row]) return;
        Segment& s = *rows[row];
        shm_unlink(s.shm_name.c_str());
        by_name.erase(s.view_name);
        rows[row].reset();
    }

    Segment* get_or_create_locked(const std::string& name, const SegmentKey& key) {
        if (name.empty() || name.size() >= CALIPER_LIVE_NAME_MAX) return nullptr;
        auto it = by_name.find(name);
        if (it != by_name.end()) {
            Segment* existing = rows[it->second].get();
            if (existing && existing->key == key) return existing;
            // Re-create view with new shape/kind.
            const int old_row = it->second;
            table_begin();
            std::memset(&ctl->views[old_row], 0, sizeof(CaliperLiveViewEntry));
            table_end();
            unlink_row_locked(old_row);
        }

        int row = -1;
        for (int i = 0; i < CALIPER_LIVE_MAX_VIEWS; ++i) {
            if (!rows[i]) {
                row = i;
                break;
            }
        }
        if (row < 0 || next_view_id > kMaxViewId) return nullptr;

        const uint32_t slots = kind_slots(key.kind);
        uint64_t payload = dtype_bytes(key.dtype);
        if (payload == 0) return nullptr;
        for (int64_t d : key.shape) {
            if (d <= 0) return nullptr;
            payload *= static_cast<uint64_t>(d);
        }
        const uint64_t aux = static_cast<uint64_t>(key.aux_count) * sizeof(float);
        const Layout L = make_layout(payload, aux, slots);
        const uint64_t id = next_view_id++;
        const std::string shm = seg_name(session, id);

        int err_no = 0;
        void* base = create_shm(shm, L.segment_bytes, &err_no);
        if (!base && err_no == EEXIST) {
            shm_unlink(shm.c_str());
            base = create_shm(shm, L.segment_bytes, &err_no);
        }
        if (!base) return nullptr;

        auto seg = std::make_unique<Segment>();
        seg->shm_name = shm;
        seg->view_name = name;
        seg->base = base;
        seg->len = L.segment_bytes;
        seg->layout = L;
        seg->key = key;
        seg->hdr = static_cast<CaliperLiveSegmentHeader*>(base);
        std::memset(base, 0, static_cast<size_t>(L.header_bytes));

        CaliperLiveSegmentHeader* h = seg->hdr;
        h->magic = CALIPER_LIVE_SEG_MAGIC;
        h->version = CALIPER_LIVE_PROTOCOL_VERSION;
        h->struct_size = sizeof(CaliperLiveSegmentHeader);
        h->writer_pid = static_cast<int32_t>(getpid());
        h->slot_count = slots;
        h->kind = key.kind;
        h->view_id = id;
        h->payload_bytes = L.payload_bytes;
        h->aux_bytes = L.aux_bytes;
        h->stats_bytes = L.stats_bytes;
        h->segment_bytes = L.segment_bytes;
        for (uint32_t i = 0; i < slots; ++i) {
            h->slot_offset[i] = L.slot_offset[i];
            h->aux_offset[i] = L.aux_offset[i];
            h->stats_offset[i] = L.stats_offset[i];
        }
        h->published_slot = CALIPER_LIVE_SLOT_NONE;
        h->viewer_prev_slot = CALIPER_LIVE_SLOT_NONE;
        store_release(&h->viewer_reading_slot, CALIPER_LIVE_SLOT_NONE);

        table_begin();
        CaliperLiveViewEntry& e = ctl->views[row];
        std::memset(&e, 0, sizeof e);
        e.struct_size = sizeof(CaliperLiveViewEntry);
        e.kind = key.kind;
        e.dtype = key.dtype;
        e.ndim = static_cast<uint32_t>(key.shape.size());
        e.slot_count = slots;
        for (size_t i = 0; i < 4; ++i) e.shape[i] = i < key.shape.size() ? key.shape[i] : 0;
        e.view_id = id;
        e.slot_bytes = L.payload_bytes;
        e.stats_bytes = L.stats_bytes;
        e.segment_bytes = L.segment_bytes;
        e.aux_bytes = L.aux_bytes;
        e.aux_count = key.aux_count;
        std::snprintf(e.name, sizeof e.name, "%s", name.c_str());
        std::snprintf(e.segment, sizeof e.segment, "%s", shm.c_str());
        e.state = CALIPER_LIVE_ENTRY_ACTIVE;
        table_end();

        seg->table_index = row;
        Segment* ptr = seg.get();
        rows[row] = std::move(seg);
        by_name[name] = row;
        write_file();
        return ptr;
    }

    int acquire_slot(Segment* s) {
        if (s->layout.slot_count == 1) return 0;
        CaliperLiveSegmentHeader* h = s->hdr;
        const uint32_t P = load_seqcst(&h->published_slot);
        const uint32_t R = load_seqcst(&h->viewer_reading_slot);
        const uint32_t R2 = load_seqcst(&h->viewer_prev_slot);
        for (int i = 0; i < CALIPER_LIVE_SLOTS; ++i) {
            const uint32_t u = static_cast<uint32_t>(i);
            if (u == P || u == R || u == R2) continue;
            return i;
        }
        fetch_add(&h->dropped_client, static_cast<uint64_t>(1));
        return -1;
    }

    void close_locked() {
        if (!open) return;
        open = false;
        if (!file.empty()) {
            unlink(file.c_str());
            std::lock_guard<std::mutex> lk(open_files_mu());
            open_files_set().erase(file);
            file.clear();
        }
        if (ctl) {
            store_release(&ctl->state, static_cast<uint32_t>(CALIPER_LIVE_SESSION_CLOSED));
            table_begin();
            for (int i = 0; i < CALIPER_LIVE_MAX_VIEWS; ++i)
                if (rows[i]) ctl->views[i].state = CALIPER_LIVE_ENTRY_FREE;
            table_end();
        }
        for (int i = 0; i < CALIPER_LIVE_MAX_VIEWS; ++i) unlink_row_locked(i);
        by_name.clear();
        if (!ctl_shm.empty()) {
            shm_unlink(ctl_shm.c_str());
            ctl_shm.clear();
        }
        if (ctl) {
            munmap(ctl, static_cast<size_t>(ctl_len));
            ctl = nullptr;
            ctl_len = 0;
        }
        session.clear();
    }
};

LocalShmClient::LocalShmClient() : impl_(std::make_unique<Impl>()) {}
LocalShmClient::~LocalShmClient() { close(); }

void LocalShmClient::open(const LocalOptions& opts) {
    std::lock_guard<std::mutex> lk(impl_->mu);
    if (impl_->open) impl_->close_locked();

    const std::string sess = opts.session.empty() ? default_token() : opts.session;
    if (!valid_session(sess.c_str()))
        throw std::invalid_argument("local session name must be 1..20 chars of [A-Za-z0-9._-]: " + sess);

    const std::string ctl_name_s = ctl_name(sess);
    const uint64_t len = ctl_bytes();
    int err_no = 0;
    void* p = create_shm(ctl_name_s, len, &err_no);
    if (!p && err_no == EEXIST) {
        int fd = shm_open(ctl_name_s.c_str(), O_RDONLY, 0);
        int32_t owner = 0;
        uint32_t state = 0;
        std::vector<std::string> stale;
        if (fd >= 0) {
            struct stat st {};
            const bool big = fstat(fd, &st) == 0 && static_cast<uint64_t>(st.st_size) >= len;
            void* q = big ? mmap(nullptr, static_cast<size_t>(len), PROT_READ, MAP_SHARED, fd, 0) : MAP_FAILED;
            ::close(fd);
            if (q != MAP_FAILED) {
                const auto* old = static_cast<const CaliperLiveControl*>(q);
                if (old->magic == CALIPER_LIVE_CTL_MAGIC && old->struct_size >= sizeof(CaliperLiveControl)) {
                    owner = old->client_pid;
                    state = load_acquire(&old->state);
                    const std::string prefix = "/" + sess + "-v";
                    for (const auto& e : old->views) {
                        if (e.state != CALIPER_LIVE_ENTRY_ACTIVE) continue;
                        std::string n(e.segment, strnlen(e.segment, sizeof e.segment));
                        if (n.compare(0, prefix.size(), prefix) == 0) stale.push_back(n);
                    }
                }
                munmap(q, static_cast<size_t>(len));
            }
        }
        if (pid_alive(owner) && state != CALIPER_LIVE_SESSION_CLOSED)
            throw std::runtime_error("local session '" + sess + "' is already in use by pid " +
                                     std::to_string(owner));
        for (const auto& n : stale) shm_unlink(n.c_str());
        shm_unlink(ctl_name_s.c_str());
        p = create_shm(ctl_name_s, len, &err_no);
    }
    if (!p) throw std::runtime_error("shm_open('" + ctl_name_s + "') failed: " + std::strerror(err_no));

    impl_->session = sess;
    impl_->ctl_shm = ctl_name_s;
    impl_->ctl = static_cast<CaliperLiveControl*>(p);
    impl_->ctl_len = len;
    impl_->open = true;
    impl_->next_view_id = 1;
    std::memset(p, 0, static_cast<size_t>(len));

    CaliperLiveControl* ctl = impl_->ctl;
    ctl->version = CALIPER_LIVE_PROTOCOL_VERSION;
    ctl->struct_size = sizeof(CaliperLiveControl);
    ctl->entry_size = sizeof(CaliperLiveViewEntry);
    ctl->max_views = CALIPER_LIVE_MAX_VIEWS;
    ctl->client_pid = static_cast<int32_t>(getpid());
    ctl->start_unix_ms = unix_ms();
    std::snprintf(ctl->session, sizeof ctl->session, "%s", sess.c_str());
    const char* prog = opts.script.empty() ? getprogname() : opts.script.c_str();
    std::snprintf(ctl->script, sizeof ctl->script, "%s", prog ? prog : "caliper");
    store_release(&ctl->state, static_cast<uint32_t>(CALIPER_LIVE_SESSION_OPEN));
    store_release(&ctl->magic, static_cast<uint64_t>(CALIPER_LIVE_CTL_MAGIC));

    if (opts.write_session_file) {
        const std::string dir = sessions_dir(data_root(opts.data_dir.empty() ? nullptr : opts.data_dir.c_str()));
        if (!ensure_dir(dir)) {
            const std::string why = "cannot create '" + dir + "': " + std::strerror(errno);
            impl_->close_locked();
            throw std::runtime_error(why);
        }
        const std::string pid = std::to_string(static_cast<int>(getpid()));
        {
            std::lock_guard<std::mutex> flk(open_files_mu());
            std::string path = dir + "/" + pid + ".json";
            if (open_files_set().count(path)) path = dir + "/" + pid + "-" + sess + ".json";
            open_files_set().insert(path);
            impl_->file = path;
        }
        SessionFile& f = impl_->meta;
        f = SessionFile{};
        f.protocol = static_cast<int32_t>(CALIPER_LIVE_PROTOCOL_VERSION);
        f.pid = ctl->client_pid;
        f.proc_start_us = proc_start_us(f.pid);
        f.session = sess;
        f.script = ctl->script;
        f.start_unix_ms = ctl->start_unix_ms;
        f.segments.assign(1, ctl_name_s);
        std::string why;
        if (!write_session_file(impl_->file, f, &why)) {
            impl_->close_locked();
            throw std::runtime_error("write_session_file failed: " + why);
        }
    }
}

void LocalShmClient::close() {
    std::lock_guard<std::mutex> lk(impl_->mu);
    impl_->close_locked();
}

bool LocalShmClient::is_open() const {
    std::lock_guard<std::mutex> lk(impl_->mu);
    return impl_->open;
}

std::string LocalShmClient::session() const {
    std::lock_guard<std::mutex> lk(impl_->mu);
    return impl_->session;
}

std::string LocalShmClient::session_file() const {
    std::lock_guard<std::mutex> lk(impl_->mu);
    return impl_->file;
}

bool LocalShmClient::attached() const {
    std::lock_guard<std::mutex> lk(impl_->mu);
    if (!impl_->open || !impl_->ctl) return false;
    const uint64_t hb = load_acquire(&impl_->ctl->viewer_heartbeat_ns);
    if (hb == 0) return false;
    const uint64_t now = now_ns();
    return (now < hb || now - hb < CALIPER_LIVE_ATTACH_WINDOW_NS);
}

bool LocalShmClient::publish_snapshot(const std::string& name, const PreparedSnapshot& snap,
                                      uint64_t stamp_ns) {
    std::lock_guard<std::mutex> lk(impl_->mu);
    if (!impl_->open) return false;

    SegmentKey key;
    key.kind = static_cast<uint32_t>(snap.kind);
    key.dtype = (snap.dtype == CALIPER_NET_DTYPE_U8) ? CALIPER_DT_U8 : CALIPER_DT_F32;
    key.shape = snap.shape;
    // live.h points require (N, 3) f32.
    std::vector<uint8_t> padded_points;
    const uint8_t* payload_ptr = snap.data.data();
    size_t payload_bytes = snap.data.size();
    if (key.kind == CALIPER_LIVE_KIND_POINTS && key.shape.size() == 2 && key.shape[1] == 2) {
        const int64_t n = key.shape[0];
        key.shape[1] = 3;
        padded_points.assign(static_cast<size_t>(n * 3 * 4), 0);
        const auto* src_f = reinterpret_cast<const float*>(snap.data.data());
        auto* dst_f = reinterpret_cast<float*>(padded_points.data());
        for (int64_t i = 0; i < n; ++i) {
            dst_f[i * 3 + 0] = src_f[i * 2 + 0];
            dst_f[i * 3 + 1] = src_f[i * 2 + 1];
            dst_f[i * 3 + 2] = 0.0f;
        }
        payload_ptr = padded_points.data();
        payload_bytes = padded_points.size();
    }
    key.aux_count = (key.kind == CALIPER_LIVE_KIND_POINTS && snap.has_aux)
                        ? static_cast<int64_t>(snap.aux.size() / sizeof(float))
                        : 0;

    Segment* s = impl_->get_or_create_locked(name, key);
    if (!s) return false;
    const int slot = impl_->acquire_slot(s);
    if (slot < 0) return false;

    auto* base = static_cast<uint8_t*>(s->base);
    if (payload_bytes > 0 && payload_bytes <= s->layout.payload_bytes)
        std::memcpy(base + s->layout.slot_offset[slot], payload_ptr, payload_bytes);
    if (snap.has_aux && !snap.aux.empty() && s->layout.aux_bytes >= snap.aux.size())
        std::memcpy(base + s->layout.aux_offset[slot], snap.aux.data(), snap.aux.size());

    auto* stats_out = reinterpret_cast<float*>(base + s->layout.stats_offset[slot]);
    const size_t max_stats = s->layout.stats_bytes / sizeof(float);
    std::memset(stats_out, 0, static_cast<size_t>(s->layout.stats_bytes));
    const size_t nstats = std::min(snap.stats.size(), max_stats);
    for (size_t i = 0; i < nstats; ++i) stats_out[i] = static_cast<float>(snap.stats[i]);

    CaliperLiveSegmentHeader* h = s->hdr;
    const uint64_t seq = h->seq + 1;
    CaliperLiveSlotMeta& meta = h->slot[slot];
    meta.seq = seq;
    meta.stamp_ns = stamp_ns;
    meta.colormap = static_cast<int32_t>(snap.colormap);
    meta.flags = static_cast<uint32_t>(snap.flags);
    meta.vmin = static_cast<float>(snap.vmin);
    meta.vmax = static_cast<float>(snap.vmax);
    meta.series_total = 0;
    meta.points_dims = snap.points_dims.has_value() ? static_cast<int32_t>(*snap.points_dims) : 0;
    meta.label_count = snap.label_count.has_value() ? static_cast<int32_t>(*snap.label_count) : 0;
    meta.stats_count = static_cast<int32_t>(nstats > 0 ? nstats : 2);
    store_seqcst(&h->published_slot, static_cast<uint32_t>(slot));
    store_release(&h->stamp_ns, stamp_ns);
    store_release(&h->seq, seq);
    return true;
}

bool LocalShmClient::append_series(const std::string& name, const float* values, size_t count,
                                   uint64_t stamp_ns, bool publish) {
    if (!values || count == 0) return false;
    std::lock_guard<std::mutex> lk(impl_->mu);
    if (!impl_->open) return false;

    SegmentKey key;
    key.kind = CALIPER_LIVE_KIND_SERIES;
    key.dtype = CALIPER_DT_F32;
    key.shape = {static_cast<int64_t>(kSeriesLocalCapacity)};
    key.aux_count = 0;

    Segment* s = impl_->get_or_create_locked(name, key);
    if (!s) return false;

    auto* ring = reinterpret_cast<float*>(static_cast<uint8_t*>(s->base) + s->layout.slot_offset[0]);
    const size_t cap = kSeriesLocalCapacity;
    if (count > cap) {
        values += count - cap;
        s->series_total += count - cap;
        count = cap;
    }
    const size_t idx = static_cast<size_t>(s->series_total % cap);
    const size_t first = std::min(count, cap - idx);
    std::memcpy(ring + idx, values, first * sizeof(float));
    if (first < count) std::memcpy(ring, values + first, (count - first) * sizeof(float));
    s->series_total += count;

    if (!publish) return false;

    CaliperLiveSegmentHeader* h = s->hdr;
    const uint64_t seq = h->seq + 1;
    CaliperLiveSlotMeta& meta = h->slot[0];
    meta.seq = seq;
    meta.stamp_ns = stamp_ns;
    meta.colormap = 0;
    meta.flags = 0;
    meta.vmin = 0.0f;
    meta.vmax = 1.0f;
    meta.series_total = s->series_total;
    meta.points_dims = 0;
    meta.label_count = 0;
    meta.stats_count = 2;
    store_seqcst(&h->published_slot, 0u);
    store_release(&h->stamp_ns, stamp_ns);
    store_release(&h->seq, seq);
    return true;
}

void LocalShmClient::remove_view(const std::string& name) {
    std::lock_guard<std::mutex> lk(impl_->mu);
    if (!impl_->open) return;
    auto it = impl_->by_name.find(name);
    if (it == impl_->by_name.end()) return;
    const int row = it->second;
    impl_->table_begin();
    std::memset(&impl_->ctl->views[row], 0, sizeof(CaliperLiveViewEntry));
    impl_->table_end();
    impl_->unlink_row_locked(row);
    impl_->write_file();
}

}  // namespace caliper::detail

#elif defined(__linux__)

#include "live/live_shm.h"
#include "renderer/cuda_driver.h"

#include <algorithm>
#include <condition_variable>
#include <deque>
#include <thread>
#include <cstring>
#include <map>
#include <mutex>

namespace caliper::detail {

namespace {

struct View {
    CaliperLiveSegment* segment = nullptr;  // Borrowed from the client.
    CaliperLiveSegmentInfo info{};
    int ordinal = -1;
    std::vector<int64_t> shape;
    uint64_t total = 0;
};

CaliperLivePublish metadata(const PreparedSnapshot& snap, uint64_t stamp_ns) {
    CaliperLivePublish m{};
    m.struct_size = sizeof m;
    m.stamp_ns = stamp_ns;
    m.colormap = static_cast<int32_t>(snap.colormap);
    m.flags = static_cast<uint32_t>(snap.flags);
    m.vmin = static_cast<float>(snap.vmin);
    m.vmax = static_cast<float>(snap.vmax);
    m.points_dims = static_cast<int32_t>(snap.points_dims.value_or(0));
    m.label_count = static_cast<int32_t>(snap.label_count.value_or(0));
    m.stats_count = static_cast<int32_t>(snap.stats.size());
    return m;
}

}  // namespace

struct LocalShmClient::Impl {
    mutable std::mutex mu;
    CaliperLiveClient* client = nullptr;
    std::map<std::string, View> views;

    struct Pending {
        std::unique_ptr<CudaWrite> work;
        std::shared_ptr<CaliperLiveSegment> segment;
        CaliperLivePublish meta{};
        int slot = -1;
    };
    std::condition_variable wake;
    std::deque<std::unique_ptr<Pending>> queue;
    std::thread worker;
    bool stopping = false;

    ~Impl() {
        if (!worker.joinable()) return;
        {
            std::lock_guard<std::mutex> lock(mu);
            stopping = true;
        }
        wake.notify_one();
        worker.join();
    }

    // Keep submission order even when consecutive frames use different
    // streams. No session lock is held during the event wait or tensor release.
    void complete() {
        for (;;) {
            std::unique_ptr<Pending> p;
            {
                std::unique_lock<std::mutex> lock(mu);
                wake.wait(lock, [&] { return stopping || !queue.empty(); });
                if (queue.empty()) return;
                p = std::move(queue.front());
                queue.pop_front();
            }
            const auto status = p->work->wait();
            if (status == Completion::Unknown) {
                // No completion proof. Never recycle this acquisition or unmap
                // memory that the device can still access, even at shutdown.
                p.release();
                continue;
            }
            if (p->slot < 0) continue;
            std::lock_guard<std::mutex> lock(mu);
            // A2 rejects publication on a removed segment. A retained pointer
            // identifies the exact generation, even after name or row reuse.
            if (status != Completion::Ready ||
                !caliper_live_segment_publish(p->segment.get(), p->slot, &p->meta))
                caliper_live_segment_abandon(p->segment.get(), p->slot);
        }
    }

    void clear() {
        views.clear();
        caliper_live_client_close(client);
        client = nullptr;
    }

    bool cuda_ready(int ordinal) const {
        return client && *caliper_live_client_session_file(client) &&
               caliper_host::cudadrv::query_device(ordinal).ats_access;
    }

    View* view(const std::string& name, const PreparedSnapshot& snap, int ordinal = -1) {
        if (!client || snap.shape.empty() || snap.shape.size() > 4 ||
            name.find('\0') != std::string::npos) return nullptr;
        CaliperLiveViewDesc d{};
        d.struct_size = sizeof d;
        d.name = name.c_str();
        d.kind = static_cast<uint32_t>(snap.kind);
        d.dtype = snap.dtype == CALIPER_NET_DTYPE_U8 ? CALIPER_DT_U8 : CALIPER_DT_F32;
        d.ndim = static_cast<int32_t>(snap.shape.size());
        std::copy(snap.shape.begin(), snap.shape.end(), d.shape);
        if (d.kind == CALIPER_LIVE_KIND_POINTS) {
            d.shape[1] = 3;
            if (snap.has_aux) d.aux_count = d.shape[0];
        }
        auto it = views.find(name);
        if (it != views.end()) {
            const auto& v = it->second;
            if (v.ordinal == ordinal && v.info.kind == d.kind && v.shape == snap.shape &&
                (v.info.aux_bytes != 0) == snap.has_aux)
                return &it->second;
            caliper_live_client_remove_view(client, v.segment);
            views.erase(it);
        }

        View v;
        v.shape = snap.shape;
        v.segment = caliper_live_client_add_view(client, &d);
        if (!v.segment) return nullptr;
        v.info.struct_size = sizeof v.info;
        if (!caliper_live_segment_info(v.segment, &v.info) ||
            !caliper_live::header_ok(static_cast<CaliperLiveSegmentHeader*>(v.info.host_ptr),
                                     v.info.segment_bytes, nullptr)) {
            caliper_live_client_remove_view(client, v.segment);
            return nullptr;
        }
        v.ordinal = ordinal;
        if (ordinal >= 0) {
            // A2 reserves the complete backing before mmap. Fault in only the
            // data pages, once per generation, before the first CUDA write.
            auto* base = static_cast<volatile uint8_t*>(v.info.host_ptr);
            for (auto off = v.info.slot_offset[0]; off < v.info.segment_bytes; off += caliper_live::page_size())
                base[off] = 0;
        }
        return &views.emplace(name, std::move(v)).first->second;
    }
};

bool LocalShmClient::cuda_ready(int ordinal) const {
    std::lock_guard<std::mutex> lock(impl_->mu);
    return impl_->cuda_ready(ordinal);
}

void LocalShmClient::submit(const std::string& name, const CudaPlan& plan, std::unique_ptr<CudaWrite> work,
                            TensorView& cached, TensorView* aux, uint64_t stamp_ns) {
    auto op = std::make_unique<Impl::Pending>();
    op->work = std::move(work);
    std::lock_guard<std::mutex> lock(impl_->mu);
    if (!impl_->worker.joinable()) impl_->worker = std::thread([this] { impl_->complete(); });
    // Allocate the queue entry before acquiring or launching any work.
    impl_->queue.push_back(std::move(op));
    auto& p = *impl_->queue.back();
    try {
        CudaSlot dst;
        const int ordinal = cached.device.index;
        if (impl_->cuda_ready(ordinal)) {
            if (auto* v = impl_->view(name, plan.meta, ordinal)) {
                const auto& i = v->info;
                caliper_live_segment_retain(v->segment);
                p.segment.reset(v->segment, caliper_live_segment_release);
                p.meta = metadata(plan.meta, stamp_ns);
                p.slot = caliper_live_segment_acquire(v->segment, nullptr);
                if (p.slot >= 0) {
                    // SegmentInfo comes from the checked, private A2 layout.
                    // Only the meaningful stats prefix becomes an alias.
                    if (plan.meta.stats.size() > i.stats_bytes / sizeof(float))
                        throw std::runtime_error("CUDA stats exceed the live slot");
                    const auto s = p.slot;
                    auto* base = static_cast<uint8_t*>(i.host_ptr);
                    dst = plan.slot;
                    dst.mapping = p.segment;
                    dst.payload = reinterpret_cast<float*>(base + i.slot_offset[s]);
                    dst.values = static_cast<int64_t>(i.payload_bytes / sizeof(float));
                    if (i.aux_bytes) dst.aux = reinterpret_cast<float*>(base + i.aux_offset[s]);
                    dst.labels = static_cast<int64_t>(i.aux_bytes / sizeof(float));
                    dst.stats = reinterpret_cast<float*>(base + i.stats_offset[s]);
                    dst.ranges = p.meta.stats_count;
                }
            }
        }
        p.work->enqueue(p.slot >= 0 ? &dst : nullptr, cached, aux);
    } catch (...) {
        // Submission can throw after the first kernel but before event record.
        auto failed = std::move(impl_->queue.back());
        impl_->queue.pop_back();
        if (failed->work->wait() == Completion::Unknown)
            failed.release();
        else if (failed->slot >= 0)
            caliper_live_segment_abandon(failed->segment.get(), failed->slot);
        throw;
    }
    impl_->wake.notify_one();
}

LocalShmClient::LocalShmClient() : impl_(std::make_unique<Impl>()) {}
LocalShmClient::~LocalShmClient() { close(); }

void LocalShmClient::open(const LocalOptions& opts) {
    std::lock_guard<std::mutex> lk(impl_->mu);
    impl_->clear();
    if (opts.session.find('\0') != std::string::npos) throw std::invalid_argument("invalid session token");
    CaliperLiveClientDesc d{};
    d.struct_size = sizeof d;
    d.session = opts.session.c_str();
    d.script = opts.script.empty() ? nullptr : opts.script.c_str();
    d.data_dir = opts.data_dir.empty() ? nullptr : opts.data_dir.c_str();
    if (!opts.write_session_file) d.flags = CALIPER_LIVE_CLIENT_NO_SESSION_FILE;
    impl_->client = caliper_live_client_open(&d);
    if (!impl_->client) throw std::runtime_error(caliper_live_last_error());
}

void LocalShmClient::close() {
    std::lock_guard<std::mutex> lk(impl_->mu);
    impl_->clear();
}

bool LocalShmClient::is_open() const {
    std::lock_guard<std::mutex> lk(impl_->mu);
    return impl_->client != nullptr;
}

std::string LocalShmClient::session() const {
    std::lock_guard<std::mutex> lk(impl_->mu);
    return caliper_live_client_session(impl_->client);
}

std::string LocalShmClient::session_file() const {
    std::lock_guard<std::mutex> lk(impl_->mu);
    return caliper_live_client_session_file(impl_->client);
}

bool LocalShmClient::attached() const {
    std::lock_guard<std::mutex> lk(impl_->mu);
    return caliper_live_client_attached(impl_->client) != 0;
}

void LocalShmClient::remove_view(const std::string& name) {
    std::lock_guard<std::mutex> lk(impl_->mu);
    auto it = impl_->views.find(name);
    if (it == impl_->views.end()) return;
    caliper_live_client_remove_view(impl_->client, it->second.segment);
    impl_->views.erase(it);
}

bool LocalShmClient::publish_snapshot(const std::string& name, const PreparedSnapshot& snap,
                                      uint64_t stamp_ns) {
    std::lock_guard<std::mutex> lk(impl_->mu);
    auto* v = impl_->view(name, snap);
    if (!v) return false;
    const auto& i = v->info;
    const bool pad = i.kind == CALIPER_LIVE_KIND_POINTS && snap.shape[1] == 2;
    if (snap.data.size() != (pad ? i.payload_bytes / 3 * 2 : i.payload_bytes) ||
        snap.aux.size() != i.aux_bytes || snap.stats.size() > i.stats_bytes / sizeof(float)) return false;
    const int slot = caliper_live_segment_acquire(v->segment, nullptr);
    if (slot < 0) return false;

    auto* base = static_cast<uint8_t*>(i.host_ptr);
    auto* dst = base + i.slot_offset[slot];
    if (pad) {
        std::memset(dst, 0, i.payload_bytes);
        for (int64_t row = 0; row < snap.shape[0]; ++row)
            std::memcpy(dst + row * 3 * sizeof(float), snap.data.data() + row * 2 * sizeof(float),
                        2 * sizeof(float));
    } else {
        std::memcpy(dst, snap.data.data(), i.payload_bytes);
    }
    if (i.aux_bytes) std::memcpy(base + i.aux_offset[slot], snap.aux.data(), i.aux_bytes);
    auto* stats = reinterpret_cast<float*>(base + i.stats_offset[slot]);
    std::memset(stats, 0, i.stats_bytes);
    std::copy(snap.stats.begin(), snap.stats.end(), stats);
    const auto m = metadata(snap, stamp_ns);
    if (caliper_live_segment_publish(v->segment, slot, &m)) return true;
    caliper_live_segment_abandon(v->segment, slot);
    return false;
}

bool LocalShmClient::append_series(const std::string& name, const float* values, size_t count,
                                   uint64_t stamp_ns, bool publish) {
    if (!values || !count) return false;
    std::lock_guard<std::mutex> lk(impl_->mu);
    PreparedSnapshot desc;
    desc.kind = CALIPER_LIVE_KIND_SERIES;
    desc.shape = {static_cast<int64_t>(kSeriesLocalCapacity)};
    auto* v = impl_->view(name, desc);
    if (!v) return false;
    auto* ring = reinterpret_cast<float*>(static_cast<uint8_t*>(v->info.host_ptr) + v->info.slot_offset[0]);
    const size_t n = std::min(count, kSeriesLocalCapacity);
    v->total += count;
    const size_t start = (v->total - n) % kSeriesLocalCapacity;
    const size_t first = std::min(n, kSeriesLocalCapacity - start);
    std::copy_n(values + (count - n), first, ring + start);
    std::copy_n(values + (count - n) + first, n - first, ring);
    if (!publish) return false;
    auto m = metadata(desc, stamp_ns);
    m.series_total = v->total;
    return caliper_live_segment_publish(v->segment, 0, &m) != 0;
}

}  // namespace caliper::detail

#else

namespace caliper::detail {

struct LocalShmClient::Impl {};

LocalShmClient::LocalShmClient() : impl_(std::make_unique<Impl>()) {}
LocalShmClient::~LocalShmClient() = default;

void LocalShmClient::open(const LocalOptions&) {
    throw std::runtime_error("local shared-memory transport is supported on macOS and Linux");
}
void LocalShmClient::close() {}
bool LocalShmClient::is_open() const { return false; }
std::string LocalShmClient::session() const { return {}; }
std::string LocalShmClient::session_file() const { return {}; }
bool LocalShmClient::attached() const { return false; }
bool LocalShmClient::publish_snapshot(const std::string&, const PreparedSnapshot&, uint64_t) { return false; }
bool LocalShmClient::append_series(const std::string&, const float*, size_t, uint64_t, bool) { return false; }
void LocalShmClient::remove_view(const std::string&) {}

}  // namespace caliper::detail

#endif
