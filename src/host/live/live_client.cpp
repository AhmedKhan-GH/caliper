// live_client.cpp: the CLIENT half of the live protocol (caliper/live.h), used
// by the training process through python/src/_live.mm.
//
// A client owns one session: the control segment "/<session>-ctl", one segment
// per view and a JSON record in <data_root>/live/ that lets a viewer
// find it. It creates and unlinks every name; a viewer only maps. Each segment
// mapping is also wrapped as an MTLBuffer on the producer's device
// (newBufferWithBytesNoCopy, shared storage), which the Python glue hands to
// torch as kDLMetal DLPack tensors (one per slot payload / aux / stats region),
// so torch's own copy_/aminmax kernels write the shared pages directly.
//
// Lifetime: a segment is reference counted. The client's table row holds one
// reference; every DLPack capsule (and so every torch tensor aliasing a slot)
// holds another. remove_view/close unlink the NAME at once (a viewer that
// already mapped it keeps its own mapping), and the pages go away when the last
// reference drops. The MTLBuffer's deallocator does the munmap, so pages that a
// still-running GPU command buffer references outlive the segment object.
#include "caliper/live.h"
#include "caliper/live_net.h"
#include "live/live_metal.h"
#include "live/live_shm.h"

static_assert(sizeof(CaliperLiveSlotMeta) == 72, "CaliperLiveSlotMeta size must match protocol v2");
static_assert(offsetof(CaliperLiveSlotMeta, sample_rate) == 68, "CaliperLiveSlotMeta::sample_rate offset");
static_assert(sizeof(CaliperLiveViewEntry) == 200, "CaliperLiveViewEntry size must match protocol v2");
static_assert(sizeof(CaliperLiveSegmentHeader) == 440, "CaliperLiveSegmentHeader size must match protocol v2");
static_assert(sizeof(CaliperLivePublish) == 56, "CaliperLivePublish size must match protocol v2");

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <set>
#include <string>
#include <vector>

#include <fcntl.h>
#include <signal.h>
#include <sys/mman.h>
#include <unistd.h>

using namespace caliper_live;

namespace {

template <typename R> R fail(R r, std::string why) {
    live_err() = std::move(why);
    return r;
}

// On Linux, allocate in the POSIX shm directory without a name. linkat
// publishes a complete object exclusively. Death before that point leaves
// no name, even before the first allocation or with an inherited descriptor.
struct NewShm {
    int fd = -1;
    NewShm() = default;
    NewShm(const NewShm&) = delete;
    NewShm& operator=(const NewShm&) = delete;
    ~NewShm() { if (fd >= 0) close(fd); }

#ifdef __linux__
    std::string proc_path() const { return "/proc/self/fd/" + std::to_string(fd); }

    int publish(const std::string& name) const {
        // Follow our own descriptor so an unprivileged writer can link O_TMPFILE.
        return linkat(AT_FDCWD, proc_path().c_str(), AT_FDCWD, ("/dev/shm" + name).c_str(),
                      AT_SYMLINK_FOLLOW) == 0 ? 0 : errno;
    }

    // A second open file description of the same object, for the producer
    // lock. The mapping comes from the first, and a fork child keeps mappings.
    // A lock needs no access mode, and a umask can leave the owner write access alone.
    int lock_description() const { return open(proc_path().c_str(), O_WRONLY | O_CLOEXEC); }
#endif

    std::shared_ptr<void> create(const std::string& name, uint64_t len, int* error) {
        if (!mapping_length_ok(len)) { *error = EOVERFLOW; return {}; }
#ifdef __linux__
        (void)name;
        fd = open("/dev/shm", O_TMPFILE | O_RDWR | O_CLOEXEC, 0600);
#else
        fd = shm_open(name.c_str(), O_CREAT | O_EXCL | O_RDWR, 0600);
#endif
        if (fd < 0) { *error = errno; return {}; }
#ifdef __linux__
        // ftruncate alone can leave writes subject to SIGBUS at capacity.
        *error = posix_fallocate(fd, 0, (off_t)len);
#else
        *error = ftruncate(fd, (off_t)len) == 0 ? 0 : errno;
#endif
        if (!*error) {
            void* base = mmap(nullptr, (size_t)len, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
            if (base != MAP_FAILED) return own_mapping(base, (size_t)len);
            *error = errno;
        }
#ifdef __APPLE__
        shm_unlink(name.c_str());
#endif
        return {};
    }
};

#ifdef __APPLE__
// A second client in the same process uses "<pid>-<token>.json".
std::mutex& files_mu() { static std::mutex m; return m; }
std::set<std::string>& files_open() { static std::set<std::string> s; return s; }
#endif

std::string default_token() {
#ifdef __APPLE__
    const uint32_t random = arc4random_uniform(0x1000000u);
#else
    uint32_t random = 0;
    if (getentropy(&random, sizeof random) != 0) return {};
    random &= 0xffffffu;
#endif
    char b[24];
    std::snprintf(b, sizeof b, "clp-%d-%06x", (int)getpid(), random);
    return b;
}

const char* program_name() {
#ifdef __APPLE__
    const char* name = getprogname();
#else
    const char* name = program_invocation_short_name;
#endif
    return name ? name : "caliper";
}

}  // namespace

struct CaliperLiveSegment {
    std::atomic<int> refs{1};
    std::string      name;               // shm name, "/<session>-v<id>"
    std::string      view_name;
    std::shared_ptr<void> mapping;       // this process's mapping
    CaliperLiveSegmentHeader* hdr = nullptr;
    std::shared_ptr<void> buffer;        // the Apple buffer also retains the mapping
    Layout           layout;
    uint32_t         kind = 0;
    int              table_index = -1;   // control-table row, -1 once removed
    uint32_t         inflight = 0;       // client-local: acquired, unpublished slots
    bool             removed = false;
#ifdef __linux__
    struct stat      identity{};         // the mapping keeps this inode alive
#endif
};

struct CaliperLiveClient {
    std::string          session;
    std::string          ctl_shm;
    std::string          file;               // session file path, "" without one
    SessionFile          meta;               // what the file says (views/segments refreshed)
    CaliperLiveControl*  ctl = nullptr;
    std::shared_ptr<void> control;
    std::shared_ptr<void> device;
#ifdef __linux__
    LockFd                ctl_lock;         // producer lock, held until unlink
    LockFd                file_lock;        // lock on the last published record
    struct stat           pid_namespace{};
    pid_t                 owner_pid = 0;
#else
    int                   file_fd = -1;      // last published record
#endif
    CaliperLiveSegment*  rows[CALIPER_LIVE_MAX_VIEWS] = {};
    uint64_t             next_view_id = 1;

    // A fork child keeps this object. The fork handler closes its locks.
    // A raw clone skips that handler and can give its child the same PID in
    // another namespace, so compare the namespace when the PID matches.
    bool owner() const {
#ifdef __linux__
        struct stat current{};
        return ctl_lock.get() >= 0 && owner_pid == getpid() &&
               stat("/proc/self/ns/pid", &current) == 0 && same_file(pid_namespace, current);
#else
        return ctl->client_pid == getpid();
#endif
    }

    // Seqlock writer over ctl->views[] (the viewer retries a torn read).
    void table_begin() {
        const uint64_t g = __atomic_load_n(&ctl->generation, __ATOMIC_RELAXED);
        __atomic_store_n(&ctl->generation, g + 1, __ATOMIC_RELAXED);   // odd
        __atomic_thread_fence(__ATOMIC_RELEASE);
    }
    void table_end() {
        const uint64_t g = __atomic_load_n(&ctl->generation, __ATOMIC_RELAXED);
        __atomic_store_n(&ctl->generation, g + 1, __ATOMIC_RELEASE);   // even
    }

    // Rewrite the session file with the current views (best effort: a failed
    // rewrite leaves the previous, still valid, file).
    void write_file() {
        if (file.empty()) return;
        meta.views.clear();
        meta.segments.assign(1, ctl_shm);
        for (auto* s : rows) {
            if (!s) continue;
            meta.views.push_back(s->view_name);
            meta.segments.push_back(s->name);
        }
#ifdef __linux__
        write_owned_session_file(file, {}, meta, nullptr, file_lock);
#else
        write_session_file(file, meta, nullptr, &file_fd);
#endif
    }
};

extern "C" {

const char* caliper_live_last_error(void) { return live_err().c_str(); }
uint64_t caliper_live_now_ns(void) { return now_ns(); }

CaliperLiveClient* caliper_live_client_open(const CaliperLiveClientDesc* desc) {
    using D = CaliperLiveClientDesc;
    if (!desc || desc->struct_size < sizeof(D))
        return fail<CaliperLiveClient*>(nullptr, "live_client_open: null/short CaliperLiveClientDesc");
    const char* script = desc->script;
    const char* droot = desc->data_dir;
    const uint32_t cflags = desc->flags;

    std::string session = desc->session && desc->session[0] ? std::string(desc->session) : default_token();
    if (session.empty())
        return fail<CaliperLiveClient*>(nullptr, "live_client_open: cannot generate a session token");
    if (!valid_session(session.c_str()))
        return fail<CaliperLiveClient*>(nullptr,
            "live_client_open: session must be 1..20 chars of [A-Za-z0-9._-]; got '" + session + "'");

    const std::string ctl_shm = ctl_name(session);
    const uint64_t len = ctl_bytes();
    int err_no = 0;
    auto owner = std::make_unique<CaliperLiveClient>();
    owner->session = session;
    owner->ctl_shm = ctl_shm;
#ifdef __linux__
    owner->owner_pid = getpid();
    if (stat("/proc/self/ns/pid", &owner->pid_namespace) != 0)
        return fail<CaliperLiveClient*>(nullptr, std::string("live_client_open: PID namespace: ") +
                                                     std::strerror(errno));
    // Remove a dead session of this token before the new control reserves
    // pages. On a full volume the dead session can hold the only free pages.
    if (!reclaim_shm_session(session))
        return fail<CaliperLiveClient*>(nullptr, "live_client_open: session '" + session + "' is in use");
#endif
    NewShm control;
    owner->control = control.create(ctl_shm, len, &err_no);
#ifdef __APPLE__
    if (!owner->control && err_no == EEXIST && reclaim_shm_session(session))
        owner->control = control.create(ctl_shm, len, &err_no);
    if (!owner->control && err_no == EEXIST)
        return fail<CaliperLiveClient*>(nullptr, "live_client_open: session '" + session + "' is in use");
#endif
    if (!owner->control)
        return fail<CaliperLiveClient*>(nullptr, "live_client_open: cannot allocate shm '" + ctl_shm +
                                                     "': " + std::strerror(err_no));

    auto* c = owner.get();
    c->ctl = static_cast<CaliperLiveControl*>(c->control.get());
    std::memset(c->ctl, 0, (size_t)len);
    CaliperLiveControl* ctl = c->ctl;
    ctl->version = CALIPER_LIVE_PROTOCOL_VERSION;
    ctl->struct_size = sizeof(CaliperLiveControl);
    ctl->entry_size = sizeof(CaliperLiveViewEntry);
    ctl->max_views = CALIPER_LIVE_MAX_VIEWS;
    ctl->client_pid = (int32_t)getpid();
    ctl->start_unix_ms = unix_ms();
    std::snprintf(ctl->session, sizeof ctl->session, "%s", session.c_str());
    std::snprintf(ctl->script, sizeof ctl->script, "%s", script && script[0] ? script : program_name());
    store_release(&ctl->state, (uint32_t)CALIPER_LIVE_SESSION_OPEN);
    store_release(&ctl->magic, (uint64_t)CALIPER_LIVE_CTL_MAGIC);   // last: "initialised"

#ifdef __linux__
    // Install the producer lock before any process can open the name.
    c->ctl_lock.open([&] { return control.lock_description(); });
    if (c->ctl_lock.get() < 0 || flock(c->ctl_lock.get(), LOCK_EX | LOCK_NB) != 0)
        return fail<CaliperLiveClient*>(nullptr, std::string("live_client_open: producer lock: ") +
                                                     std::strerror(errno));
    err_no = control.publish(ctl_shm);
    if (err_no == EEXIST && reclaim_shm_session(session)) err_no = control.publish(ctl_shm);
    if (err_no == EEXIST)
        return fail<CaliperLiveClient*>(nullptr, "live_client_open: session '" + session + "' is in use");
    if (err_no)
        return fail<CaliperLiveClient*>(nullptr, "live_client_open: cannot publish shm '" + ctl_shm +
                                                     "': " + std::strerror(err_no));
#else
    c->device = retain_metal_device(desc->mtl_device);
#endif
    owner.release();

    if (!(cflags & CALIPER_LIVE_CLIENT_NO_SESSION_FILE)) {
        const std::string dir = sessions_dir(data_root(droot));
        if (!ensure_dir(dir)) {
            const std::string why = "live_client_open: cannot create '" + dir + "': " + std::strerror(errno);
            caliper_live_client_close(c);
            return fail<CaliperLiveClient*>(nullptr, why);
        }
        const std::string pid = std::to_string((int)getpid());
#ifdef __APPLE__
        {
            std::lock_guard<std::mutex> lk(files_mu());
            std::string path = dir + "/" + pid + ".json";
            if (files_open().count(path)) path = dir + "/" + pid + "-" + session + ".json";
            files_open().insert(path);
            c->file = path;
        }
#endif
        SessionFile& f = c->meta;
        f.protocol = (int32_t)CALIPER_LIVE_PROTOCOL_VERSION;
        f.pid = ctl->client_pid;
        f.proc_start_us = proc_start_us(f.pid);
#ifdef __linux__
        f.boot = boot_id();
        struct stat shm{}, ctl_identity{};
        if (stat("/dev/shm", &shm) != 0 || fstat(c->ctl_lock.get(), &ctl_identity) != 0 ||
            shm.st_dev != ctl_identity.st_dev) {
            caliper_live_client_close(c);
            return fail<CaliperLiveClient*>(nullptr, "live_client_open: cannot identify shared memory");
        }
        f.shm_dev = (uint64_t)shm.st_dev;
        f.shm_dir_ino = (uint64_t)shm.st_ino;
        f.control_ino = (uint64_t)ctl_identity.st_ino;
#endif
        f.session = session;
        f.script = ctl->script;
        f.start_unix_ms = ctl->start_unix_ms;
        f.segments.assign(1, ctl_shm);
        std::string why;
#ifdef __linux__
        const std::string stem = dir + "/session-" + pid + "-" + session;
        const bool written = write_owned_session_file(c->file, stem, f, &why, c->file_lock);
#else
        const bool written = write_session_file(c->file, f, &why, &c->file_fd);
#endif
        if (!written) {
            caliper_live_client_close(c);
            return fail<CaliperLiveClient*>(nullptr, "live_client_open: " + why);
        }
    }
    live_err().clear();
    return c;
}

const char* caliper_live_client_session(const CaliperLiveClient* c) {
    return c ? c->session.c_str() : "";
}

const char* caliper_live_client_session_file(const CaliperLiveClient* c) {
    return c ? c->file.c_str() : "";
}

int caliper_live_client_attached(const CaliperLiveClient* c) {
    if (!c) return 0;
    const uint64_t hb = load_acquire(&c->ctl->viewer_heartbeat_ns);
    if (hb == 0) return 0;
    const uint64_t now = now_ns();
    return (now < hb || now - hb < CALIPER_LIVE_ATTACH_WINDOW_NS) ? 1 : 0;
}

int caliper_live_client_viewer(const CaliperLiveClient* c, int32_t* viewer_pid, uint64_t* age_ns) {
    if (!c) return fail(0, "live_client_viewer: null client");
    const int32_t pid = load_acquire(&c->ctl->viewer_pid);
    const uint64_t hb = load_acquire(&c->ctl->viewer_heartbeat_ns);
    if (viewer_pid) *viewer_pid = pid;
    if (age_ns) {
        const uint64_t now = now_ns();
        *age_ns = hb == 0 ? UINT64_MAX : (now > hb ? now - hb : 0);
    }
    return 1;
}

CaliperLiveSegment* caliper_live_client_add_view(CaliperLiveClient* c,
                                                 const CaliperLiveViewDesc* d) {
    using R = CaliperLiveSegment*;
    using D = CaliperLiveViewDesc;
    if (!c) return fail<R>(nullptr, "live_add_view: null client");
    if (!c->owner()) return fail<R>(nullptr, "live_add_view: inherited client");
    if (!d || d->struct_size < sizeof(D))
        return fail<R>(nullptr, "live_add_view: null/short CaliperLiveViewDesc");
    if (!d->name || !d->name[0] || std::strlen(d->name) >= CALIPER_LIVE_NAME_MAX)
        return fail<R>(nullptr, "live_add_view: name must be 1..63 bytes");
    const std::string name = d->name;
    auto vfail = [&](const std::string& why) { return fail<R>(nullptr, "live_add_view('" + name + "'): " + why); };
    const uint32_t want_slots = d->slots;
    const int64_t aux_count = d->aux_count;

    auto dims_ok = [&](int64_t lo, int64_t hi) {
        for (int i = 0; i < d->ndim; ++i)
            if (d->shape[i] < lo || d->shape[i] > hi) return false;
        return true;
    };
    switch (d->kind) {
        case CALIPER_LIVE_KIND_HEATMAP:
            if (d->dtype != CALIPER_DT_F32 || d->ndim != 2) return vfail("a heatmap is a 2-D f32 (H,W)");
            if (!dims_ok(1, 16384)) return vfail("dims must be in 1..16384");
            break;
        case CALIPER_LIVE_KIND_IMAGE:
            if (d->dtype != CALIPER_DT_U8 || d->ndim != 3 || d->shape[2] != 4)
                return vfail("an image is a 3-D u8 (H,W,4) RGBA");
            if (!dims_ok(1, 16384)) return vfail("dims must be in 1..16384");
            break;
        case CALIPER_LIVE_KIND_POINTS:
            if (d->dtype != CALIPER_DT_F32 || d->ndim != 2 || d->shape[1] != 3)
                return vfail("points are a 2-D f32 (N,3) (2-D callers pad z)");
            if (d->shape[0] < 1 || d->shape[0] > (1 << 24)) return vfail("N must be in 1..16777216");
            if (aux_count != 0 && aux_count != d->shape[0]) return vfail("aux_count must be 0 or N");
            break;
        case CALIPER_LIVE_KIND_SERIES:
        case CALIPER_LIVE_KIND_HISTOGRAM:
            if (d->dtype != CALIPER_DT_F32 || d->ndim != 1)
                return vfail(d->kind == CALIPER_LIVE_KIND_SERIES ? "a series is a 1-D f32 (M,) ring"
                                                                 : "a histogram is a 1-D f32 (B,) of bin counts");
            if (d->shape[0] < 1 || d->shape[0] > (1 << 24)) return vfail("length must be in 1..16777216");
            break;
        case CALIPER_LIVE_KIND_AUDIO:
            if (d->dtype != CALIPER_DT_F32 || d->ndim != 2 ||
                d->shape[0] < 1 || d->shape[0] > (int64_t)CALIPER_NET_AUDIO_MAX_FRAMES ||
                d->shape[1] < 1 || d->shape[1] > (int64_t)CALIPER_NET_AUDIO_MAX_CHANNELS)
                return vfail("audio is a 2-D f32 (F,C) with F >= 1 and C in {1, 2}");
            if ((uint64_t)d->shape[0] > CALIPER_NET_RESOURCE_MAX_BYTES / ((uint64_t)d->shape[1] * sizeof(float)))
                return vfail("audio payload exceeds maximum byte limit");
            break;
        default:
            return vfail("unknown view kind " + std::to_string(d->kind));
    }
    if (aux_count && d->kind != CALIPER_LIVE_KIND_POINTS) return vfail("only points carry an aux region");
    const uint32_t slots = kind_slots(d->kind);
    if (want_slots && want_slots != slots)
        return vfail("a view of this kind has " + std::to_string(slots) + " slot(s), not " +
                     std::to_string(want_slots));

    int row = -1;
    for (int i = 0; i < CALIPER_LIVE_MAX_VIEWS; ++i) {
        if (c->rows[i] && c->rows[i]->view_name == name)
            return vfail("a view with this name exists (remove it first)");
        if (!c->rows[i] && row < 0) row = i;
    }
    if (row < 0) return vfail("the session already has 64 views");

    uint64_t payload = dtype_bytes(d->dtype);
    for (int i = 0; i < d->ndim; ++i) payload *= (uint64_t)d->shape[i];
    const uint64_t aux = (uint64_t)aux_count * sizeof(float);
    const Layout L = make_layout(payload, aux, slots);
    if (!L.segment_bytes) return vfail("view layout is too large");
    // A name collision gives no right to the object under that name. When the
    // client cannot prove that the object is a dead view of this session, the
    // object stays and the view takes the next id. The table carries the name.
    uint64_t id = 0;
    std::string shm;
    auto next_name = [&] {
        if (c->next_view_id > kMaxViewId) return false;
        id = c->next_view_id++;
        shm = seg_name(c->session, id);
        return true;
    };
    const char* const exhausted = "view id space exhausted for this session";

    auto s = std::make_unique<CaliperLiveSegment>();
    s->view_name = name;
    int err_no = 0;
    NewShm view;
#ifdef __APPLE__
    do {
        if (!next_name()) return vfail(exhausted);
        s->mapping = view.create(shm, L.segment_bytes, &err_no);
        if (!s->mapping && err_no == EEXIST && reclaim_orphan_view(c->session, shm))
            s->mapping = view.create(shm, L.segment_bytes, &err_no);
    } while (!s->mapping && err_no == EEXIST);
#else
    if (c->next_view_id > kMaxViewId) return vfail(exhausted);
    s->mapping = view.create(shm, L.segment_bytes, &err_no);
    if (s->mapping && fstat(view.fd, &s->identity) != 0)
        return vfail(std::string("fstat(view): ") + std::strerror(errno));
#endif
    if (!s->mapping) return vfail(std::string("cannot allocate shm: ") + std::strerror(err_no));

    s->layout = L;
    s->kind = d->kind;
    s->hdr = static_cast<CaliperLiveSegmentHeader*>(s->mapping.get());
    std::memset(s->hdr, 0, (size_t)L.header_bytes);   // new backing is zero-filled
    CaliperLiveSegmentHeader* h = s->hdr;
    h->magic = CALIPER_LIVE_SEG_MAGIC;
    h->version = CALIPER_LIVE_PROTOCOL_VERSION;
    h->struct_size = sizeof(CaliperLiveSegmentHeader);
    h->writer_pid = (int32_t)getpid();
    h->slot_count = slots;
    h->kind = d->kind;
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

#ifdef __APPLE__
    if (c->device) {
        s->buffer = wrap_metal_mapping(c->device.get(), s->mapping, (size_t)L.segment_bytes);
        if (!s->buffer) {
            shm_unlink(shm.c_str());
            return vfail("newBufferWithBytesNoCopy over the shm mapping failed");
        }
    }
#endif

    c->table_begin();
    CaliperLiveViewEntry& e = c->ctl->views[row];
    std::memset(&e, 0, sizeof e);
    e.struct_size = sizeof(CaliperLiveViewEntry);
    e.kind = d->kind;
    e.dtype = d->dtype;
    e.ndim = (uint32_t)d->ndim;
    e.slot_count = slots;
    for (int i = 0; i < 4; ++i) e.shape[i] = i < d->ndim ? d->shape[i] : 0;
#ifdef __APPLE__
    e.view_id = id;
    std::snprintf(e.segment, sizeof e.segment, "%s", shm.c_str());
#endif
    e.slot_bytes = L.payload_bytes;
    e.stats_bytes = L.stats_bytes;
    e.segment_bytes = L.segment_bytes;
    e.aux_bytes = L.aux_bytes;
    e.aux_count = aux_count;
    std::snprintf(e.name, sizeof e.name, "%s", d->name);
#ifdef __linux__
    // A dead writer can leave an odd generation. Put the identity in the
    // header and the row before the name exists. Readers see the row only
    // after table_end.
    do {
        if (!next_name()) {
            e = {};
            c->table_end();
            return vfail(exhausted);
        }
        h->view_id = id;
        e.view_id = id;
        std::snprintf(e.segment, sizeof e.segment, "%s", shm.c_str());
        err_no = view.publish(shm);
    } while (err_no == EEXIST);
    if (err_no) {
        e = {};
        c->table_end();
        return vfail("cannot publish shm '" + shm + "': " + std::strerror(err_no));
    }
#endif
    e.state = CALIPER_LIVE_ENTRY_ACTIVE;
    c->table_end();

    s->name = shm;
    s->table_index = row;
    c->rows[row] = s.release();
    c->write_file();
    live_err().clear();
    return c->rows[row];
}

static bool unlink_view(CaliperLiveSegment* s) {
#ifdef __linux__
    return unlink_owned_shm(s->name, s->identity);
#else
    return shm_unlink(s->name.c_str()) == 0 || errno == ENOENT;
#endif
}

static void release_row(CaliperLiveClient* c, int row) {
    CaliperLiveSegment* s = c->rows[row];
    if (!s) return;
    s->removed = true;
    s->table_index = -1;
    c->rows[row] = nullptr;
    caliper_live_segment_release(s);
}

int caliper_live_client_remove_view(CaliperLiveClient* c, CaliperLiveSegment* s) {
    if (!c || !s) return fail(0, "live_remove_view: null client/segment");
    if (!c->owner()) return fail(0, "live_remove_view: inherited client");
    const int row = s->table_index;
    if (row < 0 || row >= CALIPER_LIVE_MAX_VIEWS || c->rows[row] != s)
        return fail(0, "live_remove_view: segment is not in this session");
    c->table_begin();
    const bool removed = unlink_view(s);
    if (removed) c->ctl->views[row] = {};
    c->table_end();
    if (!removed) return fail(0, "live_remove_view: cannot unlink view");
    release_row(c, row);
    c->write_file();
    live_err().clear();
    return 1;
}

void caliper_live_client_close(CaliperLiveClient* c) {
    if (!c) return;
    // A fork worker owns only its local references. Its parent or a
    // replacement can still use the names when the worker exits.
    if (c->owner()) {
        store_release(&c->ctl->state, (uint32_t)CALIPER_LIVE_SESSION_CLOSED);
        bool complete = true;
        c->table_begin();
        for (int i = 0; i < CALIPER_LIVE_MAX_VIEWS; ++i) {
            if (!c->rows[i]) continue;
            if (unlink_view(c->rows[i])) c->ctl->views[i] = {};
            else complete = false;
        }
        c->table_end();
#ifdef __linux__
        struct stat identity{};
        complete = complete && fstat(c->ctl_lock.get(), &identity) == 0 && unlink_owned_shm(c->ctl_shm, identity);
#else
        complete = complete && (shm_unlink(c->ctl_shm.c_str()) == 0 || errno == ENOENT);
#endif
        if (!c->file.empty()) {
#ifdef __linux__
            if (complete) remove_session_file(c->file, c->meta, c->file_lock.get());
#else
            if (complete && c->file_fd >= 0) remove_session_file(c->file, c->meta, c->file_fd);
            std::lock_guard<std::mutex> lk(files_mu());
            files_open().erase(c->file);
#endif
        }
    }
    for (int i = 0; i < CALIPER_LIVE_MAX_VIEWS; ++i) release_row(c, i);
#ifdef __APPLE__
    if (c->file_fd >= 0) close(c->file_fd);
#endif
    delete c;
}

void caliper_live_segment_retain(CaliperLiveSegment* s) {
    if (s) s->refs.fetch_add(1, std::memory_order_relaxed);
}

void caliper_live_segment_release(CaliperLiveSegment* s) {
    if (s && s->refs.fetch_sub(1, std::memory_order_acq_rel) == 1) delete s;
}

int caliper_live_segment_info(CaliperLiveSegment* s, CaliperLiveSegmentInfo* o) {
    using I = CaliperLiveSegmentInfo;
    if (!s || !o || o->struct_size < sizeof(I))
        return fail(0, "live_segment_info: null segment or null/short CaliperLiveSegmentInfo");
    const CaliperLiveSegmentHeader* h = s->hdr;
    o->mtl_buffer = s->buffer.get();
    o->host_ptr = s->mapping.get();
    o->segment_bytes = s->layout.segment_bytes;
    o->payload_bytes = s->layout.payload_bytes;
    o->stats_bytes = s->layout.stats_bytes;
    for (int i = 0; i < CALIPER_LIVE_SLOTS; ++i) {
        o->slot_offset[i] = s->layout.slot_offset[i];
        o->stats_offset[i] = s->layout.stats_offset[i];
    }
    o->slot_count = s->layout.slot_count;
    o->table_index = s->table_index;
    o->segment_name = s->name.c_str();
    o->seq = load_acquire(&h->seq);
    o->published_slot = load_acquire(&h->published_slot);
    o->viewer_reading_slot = load_acquire(&h->viewer_reading_slot);
    o->dropped_client = load_acquire(&h->dropped_client);
    o->viewer_seq = load_acquire(&h->viewer_seq);
    o->skipped_viewer = load_acquire(&h->skipped_viewer);
    {
        o->kind = s->kind;
        o->viewer_prev_slot = load_acquire(&h->viewer_prev_slot);
        o->aux_bytes = s->layout.aux_bytes;
        for (int i = 0; i < CALIPER_LIVE_SLOTS; ++i) o->aux_offset[i] = s->layout.aux_offset[i];
    }
    return 1;
}

int caliper_live_segment_claims(CaliperLiveSegment* s, uint32_t* reading, uint32_t* prev) {
    if (!s) return fail(0, "live_claims: null segment");
    // seq_cst: pairs with the viewer's seq_cst claim (see live.h).
    if (reading) *reading = load_seqcst(&s->hdr->viewer_reading_slot);
    if (prev) *prev = load_seqcst(&s->hdr->viewer_prev_slot);
    return 1;
}

void caliper_live_segment_count_drop(CaliperLiveSegment* s) {
    if (s) fetch_add(&s->hdr->dropped_client, (uint64_t)1);
}

int caliper_live_segment_acquire(CaliperLiveSegment* s, int* busy) {
    if (busy) *busy = 0;
    if (!s || s->removed) return fail(-1, "live_acquire: segment removed");
    if (s->layout.slot_count == 1) return 0;   // SERIES: one append-only slot, never claimed
    CaliperLiveSegmentHeader* h = s->hdr;
    // seq_cst loads: pair with the viewer's seq_cst claims (see live.h). The
    // claim words are read after published_slot: the viewer moves prev before
    // reading, so a slot is never missed between the two loads.
    const uint32_t P = load_seqcst(&h->published_slot);
    const uint32_t R = load_seqcst(&h->viewer_reading_slot);
    const uint32_t R2 = load_seqcst(&h->viewer_prev_slot);
    for (int i = 0; i < CALIPER_LIVE_SLOTS; ++i) {
        const uint32_t u = (uint32_t)i;
        if (u == P || u == R || u == R2 || (s->inflight & (1u << i))) continue;
        s->inflight |= 1u << i;
        return i;
    }
    // Every candidate holds an unpublished snapshot of ours or a claim: drop
    // this one. (Overwriting an in-flight slot would be memory-safe on torch's
    // in-order stream, but under a sustained GPU backlog it starves publishing.)
    if (busy) *busy = 1;
    fetch_add(&h->dropped_client, (uint64_t)1);
    live_err() = "live_acquire: every free slot holds an unpublished snapshot or a viewer claim (busy)";
    return -1;
}

static int publish_impl(CaliperLiveSegment* s, int slot, const CaliperLivePublish* m, bool need_acquired) {
    using P = CaliperLivePublish;
    if (!s || s->removed) return fail(0, "live_publish: segment removed");
    if (!m || m->struct_size < sizeof(P))
        return fail(0, "live_publish: null/short CaliperLivePublish");
    if (slot < 0 || slot >= (int)s->layout.slot_count)
        return fail(0, "live_publish: slot " + std::to_string(slot) + " out of range");
    if (need_acquired && s->layout.slot_count > 1 && !(s->inflight & (1u << slot)))
        return fail(0, "live_publish: slot " + std::to_string(slot) + " was not acquired");
    CaliperLiveSegmentHeader* h = s->hdr;
    const uint64_t seq = h->seq + 1;   // the client is the only writer of seq
    CaliperLiveSlotMeta& meta = h->slot[slot];
    meta.seq = seq;
    meta.stamp_ns = m->stamp_ns;
    meta.colormap = m->colormap;
    meta.flags = m->flags;
    meta.vmin = m->vmin;
    meta.vmax = m->vmax;
    meta.series_total = m->series_total;
    meta.points_dims = m->points_dims;
    meta.label_count = m->label_count;
    meta.stats_count = m->stats_count > 0
                           ? std::min<int32_t>(m->stats_count, (int32_t)(h->stats_bytes / sizeof(float)))
                           : 2;
    if (s->kind != CALIPER_LIVE_KIND_AUDIO) {
        meta.sample_rate = 0;
    } else if (meta.sample_rate < CALIPER_NET_AUDIO_MIN_RATE_HZ ||
               meta.sample_rate > CALIPER_NET_AUDIO_MAX_RATE_HZ) {
        return fail(0, "live_publish: audio slot sample_rate must be in 8000..192000");
    }
    store_seqcst(&h->published_slot, (uint32_t)slot);   // releases the meta above
    store_release(&h->stamp_ns, m->stamp_ns);
    store_release(&h->seq, seq);
    s->inflight &= ~(1u << slot);
    return 1;
}

int caliper_live_segment_publish(CaliperLiveSegment* s, int slot, const CaliperLivePublish* m) {
    return publish_impl(s, slot, m, /*need_acquired=*/true);
}

int caliper_live_segment_publish_slot(CaliperLiveSegment* s, int slot, const CaliperLivePublish* m) {
    return publish_impl(s, slot, m, /*need_acquired=*/false);
}

void caliper_live_segment_abandon(CaliperLiveSegment* s, int slot) {
    if (s && slot >= 0 && slot < (int)s->layout.slot_count) s->inflight &= ~(1u << slot);
}

int caliper_live_segment_set_audio_rate(CaliperLiveSegment* s, int slot, uint32_t sample_rate) {
    if (!s || s->removed) return fail(0, "live_set_audio_rate: segment removed");
    if (s->kind != CALIPER_LIVE_KIND_AUDIO) return fail(0, "live_set_audio_rate: view is not audio");
    if (slot < 0 || slot >= (int)s->layout.slot_count)
        return fail(0, "live_set_audio_rate: slot " + std::to_string(slot) + " out of range");
    if (sample_rate < CALIPER_NET_AUDIO_MIN_RATE_HZ || sample_rate > CALIPER_NET_AUDIO_MAX_RATE_HZ)
        return fail(0, "live_set_audio_rate: sample_rate must be in 8000..192000");
    s->hdr->slot[slot].sample_rate = sample_rate;
    return 1;
}

}  // extern "C"
