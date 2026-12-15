// live_shm.h: host-internal helpers shared by the live client (live_client.cpp),
// the viewer-side shm source + session lister (live_session.cpp) and the core
// glue (live_core.cpp): segment layout, shm names, the atomic accessors for the
// shared sync words, header validation, process identity, the session files
// (<data_root>/live/<pid>.json) and the small JSON reader/writer they need.
// Plain C++ (no ObjC), header-only; nothing here crosses the C seam.
#pragma once

#include "caliper/live.h"

#include <caliper/tensor.h>

#include "app_paths.h"   // caliper::app_data_dir (honours the embed data_dir override)
#include "../env_gen.h"

#include <algorithm>
#include <array>
#include <cerrno>
#include <charconv>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <limits>
#include <mutex>
#include <string_view>
#include <string>
#include <utility>
#include <vector>

#include <fcntl.h>
#ifdef __APPLE__
#include <libproc.h>
#elif defined(__linux__)
#include <pthread.h>
#include <sys/file.h>
#endif
#include <signal.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

namespace caliper_live {

// caliper_live_last_error()'s thread-local string (one instance for every TU).
inline std::string& live_err() {
    static thread_local std::string e;
    return e;
}

// --- atomics on the shared mapping ------------------------------------------
// Both processes see the same physical pages; ARM64 atomics on coherent memory
// work across processes. The __atomic builtins accept plain fields, which keeps
// the protocol structs C (live.h) instead of std::atomic members.
static_assert(__atomic_always_lock_free(sizeof(uint32_t), nullptr));
static_assert(__atomic_always_lock_free(sizeof(uint64_t), nullptr));

template <typename T> inline T load_acquire(const T* p) { return __atomic_load_n(p, __ATOMIC_ACQUIRE); }
template <typename T> inline T load_seqcst(const T* p)  { return __atomic_load_n(p, __ATOMIC_SEQ_CST); }
template <typename T> inline void store_release(T* p, T v) { __atomic_store_n(p, v, __ATOMIC_RELEASE); }
template <typename T> inline void store_seqcst(T* p, T v)  { __atomic_store_n(p, v, __ATOMIC_SEQ_CST); }
template <typename T> inline T fetch_add(T* p, T v) { return __atomic_fetch_add(p, v, __ATOMIC_ACQ_REL); }

// CLOCK_UPTIME_RAW == mach_absolute_time in ns == Python's time.monotonic_ns()
// on macOS (verified by `python/bench/bench_live.py clock`).
inline uint64_t now_ns() {
#ifdef __APPLE__
    return clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
#else
    timespec ts{};
    if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0) return 0;
    return (uint64_t)ts.tv_sec * 1000000000ull + (uint64_t)ts.tv_nsec;
#endif
}
inline uint64_t unix_ms() {
    struct timespec ts{};
    clock_gettime(CLOCK_REALTIME, &ts);
    return (uint64_t)ts.tv_sec * 1000ull + (uint64_t)ts.tv_nsec / 1000000ull;
}

inline uint64_t page_size() {
    static const uint64_t p = (uint64_t)getpagesize();   // 16 KB on Apple silicon
    return p;
}
inline bool round_up(uint64_t value, uint64_t alignment, uint64_t* out) {
    return !__builtin_add_overflow(value, (alignment - value % alignment) % alignment, out);
}

inline bool mapping_length_ok(uint64_t len) {
    return len > 0 && len <= SIZE_MAX && len <= (uint64_t)std::numeric_limits<off_t>::max();
}

inline std::shared_ptr<void> own_mapping(void* base, size_t len) {
    return {base, [len](void* p) { munmap(p, len); }};
}

inline bool same_file(const struct stat& a, const struct stat& b) {
    return a.st_dev == b.st_dev && a.st_ino == b.st_ino;
}

// --- process identity ---------------------------------------------------------
inline bool pid_alive(int32_t pid) {
    if (pid <= 0) return false;
    return kill((pid_t)pid, 0) == 0 || errno != ESRCH;
}

#if defined(__linux__)
// Field 2 can contain spaces, closing parentheses and newlines. Fields 3
// through 22 begin after the last closing parenthesis.
inline uint64_t proc_stat_start_ticks(std::string_view stat) {
    const size_t end = stat.rfind(')');
    if (end == std::string_view::npos || stat.substr(end + 1, 1) != " ") return 0;
    stat.remove_prefix(end + 2);
    for (int field = 3; field < 22; ++field) {
        const size_t sep = stat.find(' ');
        if (sep == std::string_view::npos) return 0;
        stat.remove_prefix(sep + 1);
    }
    const auto start = stat.substr(0, stat.find(' '));
    uint64_t ticks = 0;
    const auto parsed = std::from_chars(start.data(), start.data() + start.size(), ticks);
    return parsed.ec == std::errc{} && parsed.ptr == start.data() + start.size() ? ticks : 0;
}

inline std::string read_proc_file(const std::string& path) {
    FILE* fp = std::fopen(path.c_str(), "rb");
    if (!fp) return {};
    std::string value;
    char buffer[4096];
    while (const size_t n = std::fread(buffer, 1, sizeof buffer, fp)) value.append(buffer, n);
    const bool ok = !std::ferror(fp);
    std::fclose(fp);
    return ok ? value : std::string{};
}

// Linux stores a boot-relative start time in the local session identity.
inline uint64_t proc_start_us(int32_t pid) {
    if (pid <= 0) return 0;
    static const long hz = sysconf(_SC_CLK_TCK);
    if (hz <= 0) return 0;
    // A proc mount can use a parent PID namespace. The self link still
    // identifies the caller when its local PID differs from the procfs PID.
    const std::string path = pid == getpid() ? "/proc/self/stat" : "/proc/" + std::to_string(pid) + "/stat";
    const uint64_t ticks = proc_stat_start_ticks(read_proc_file(path));
    return ticks / hz * 1000000ull + ticks % hz * 1000000ull / hz;
}

inline const std::string& boot_id() {
    static const std::string id = [] {
        std::string value = read_proc_file("/proc/sys/kernel/random/boot_id");
        if (!value.empty() && value.back() == '\n') value.pop_back();
        return value;
    }();
    return id;
}

// Stream records contain Unix time. The boot-relative identity above does not.
inline uint64_t proc_start_unix_us(int32_t pid) {
    const uint64_t start = proc_start_us(pid);
    timespec boot{}, wall{};
    if (!start || clock_gettime(CLOCK_BOOTTIME, &boot) || clock_gettime(CLOCK_REALTIME, &wall)) return 0;
    const int64_t boot_us = (int64_t)boot.tv_sec * 1000000 + boot.tv_nsec / 1000;
    const int64_t wall_us = (int64_t)wall.tv_sec * 1000000 + wall.tv_nsec / 1000;
    return wall_us > boot_us ? (uint64_t)(wall_us - boot_us) + start : 0;
}
#else
// Darwin discovery records use the original epoch-based process start time.
inline uint64_t proc_start_us(int32_t pid) {
    struct proc_bsdinfo bi{};
    if (pid <= 0 || proc_pidinfo((pid_t)pid, PROC_PIDTBSDINFO, 0, &bi, (int)sizeof bi) != (int)sizeof bi)
        return 0;
    return (uint64_t)bi.pbi_start_tvsec * 1000000ull + (uint64_t)bi.pbi_start_tvusec;
}

inline uint64_t proc_start_unix_us(int32_t pid) { return proc_start_us(pid); }
#endif

// --- names ------------------------------------------------------------------
// macOS caps POSIX shm names at 31 chars (PSHMNAMLEN). Session tokens are at
// most 20 chars, so "/<session>-ctl" and "/<session>-v<id>" (id < 100000) fit.
inline bool valid_session(const char* s) {
    if (!s) return false;
    const size_t n = std::strlen(s);
    if (n < 1 || n > CALIPER_LIVE_SESSION_MAX) return false;
    for (size_t i = 0; i < n; ++i) {
        const char c = s[i];
        const bool ok = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
                        (c >= '0' && c <= '9') || c == '.' || c == '_' || c == '-';
        if (!ok) return false;
    }
    return true;
}
inline std::string ctl_name(const std::string& session) { return "/" + session + "-ctl"; }
inline std::string seg_name(const std::string& session, uint64_t id) {
    return "/" + session + "-v" + std::to_string(id);
}
inline std::string seg_prefix(const std::string& session) { return "/" + session + "-"; }
constexpr uint64_t kMaxViewId = 99999;

// --- layout -----------------------------------------------------------------
// [header pages][slot 0: payload (page-aligned) | aux (256-aligned) | stats
// (256-aligned)][slot 1 ...][slot 2 ...]. Each slot is rounded up to whole pages
// so the next payload is page-aligned too. Offsets are relative to the start of
// the mapping, i.e. they are the byte_offset into either process's MTLBuffer.
struct Layout {
    uint32_t slot_count = CALIPER_LIVE_SLOTS;
    uint64_t header_bytes = 0;
    uint64_t payload_bytes = 0;
    uint64_t aux_bytes = 0;
    uint64_t stats_bytes = CALIPER_LIVE_STATS_BYTES;
    uint64_t slot_stride = 0;
    uint64_t segment_bytes = 0;
    uint64_t slot_offset[CALIPER_LIVE_SLOTS] = {};
    uint64_t aux_offset[CALIPER_LIVE_SLOTS] = {};
    uint64_t stats_offset[CALIPER_LIVE_SLOTS] = {};
};

inline size_t dtype_bytes(int32_t dt) {
    switch (dt) {
        case CALIPER_DT_F32: return 4;
        case CALIPER_DT_U8:  return 1;
        default:             return 0;   // other dtypes are not live payloads
    }
}

inline Layout make_layout(uint64_t payload_bytes, uint64_t aux_bytes = 0,
                          uint32_t slot_count = CALIPER_LIVE_SLOTS) {
    Layout L;
    const uint64_t pg = page_size();
    L.slot_count = slot_count;
    L.payload_bytes = payload_bytes;
    L.aux_bytes = aux_bytes;
    uint64_t pay, aux, slot_bytes, slots_bytes;
    if (slot_count == 0 || slot_count > CALIPER_LIVE_SLOTS ||
        !round_up(sizeof(CaliperLiveSegmentHeader), pg, &L.header_bytes) ||
        !round_up(payload_bytes, 256, &pay) || !round_up(aux_bytes, 256, &aux) ||
        __builtin_add_overflow(pay, aux, &slot_bytes) ||
        __builtin_add_overflow(slot_bytes, L.stats_bytes, &slot_bytes) ||
        !round_up(slot_bytes, pg, &L.slot_stride) ||
        __builtin_mul_overflow(slot_count, L.slot_stride, &slots_bytes) ||
        __builtin_add_overflow(L.header_bytes, slots_bytes, &L.segment_bytes) ||
        !mapping_length_ok(L.segment_bytes))
        return {};
    for (uint32_t i = 0; i < slot_count; ++i) {
        L.slot_offset[i] = L.header_bytes + (uint64_t)i * L.slot_stride;
        L.aux_offset[i] = aux_bytes ? L.slot_offset[i] + pay : 0;
        L.stats_offset[i] = L.slot_offset[i] + pay + aux;
    }
    return L;
}

inline uint64_t ctl_bytes() {
    const uint64_t pg = page_size();
    return ((sizeof(CaliperLiveControl) + pg - 1) / pg) * pg;
}

inline uint32_t kind_slots(uint32_t kind) {
    return kind == CALIPER_LIVE_KIND_SERIES ? 1u : (uint32_t)CALIPER_LIVE_SLOTS;
}

// --- validation ---------------------------------------------------------------
// The viewer maps what another process wrote: every field it uses to address
// memory is checked against the mapping length before use.
inline bool header_ok(const CaliperLiveSegmentHeader* h, uint64_t map_len, std::string* why) {
    auto bad = [&](const char* w) { if (why) *why = w; return false; };
    if (map_len < sizeof(*h)) return bad("mapping smaller than its header");
    if (h->magic != CALIPER_LIVE_SEG_MAGIC) return bad("bad segment magic");
    if (h->version != CALIPER_LIVE_PROTOCOL_VERSION) return bad("segment protocol version mismatch");
    if (h->struct_size < sizeof(CaliperLiveSegmentHeader)) return bad("short segment header");
    if (h->slot_count != kind_slots(h->kind)) return bad("unexpected slot_count for the kind");
    if (h->segment_bytes > map_len) return bad("segment larger than its mapping");
    if (h->stats_bytes < 2 * sizeof(float) || h->stats_bytes > CALIPER_LIVE_STATS_BYTES ||
        h->stats_bytes % sizeof(float))
        return bad("bad stats region size");
    uint64_t header_bytes;
    if (!round_up(h->struct_size, page_size(), &header_bytes) || header_bytes > h->segment_bytes)
        return bad("segment smaller than its header");
    struct Span { uint64_t start, end; };
    std::array<Span, CALIPER_LIVE_SLOTS * 3> spans;
    size_t used = 0;
    auto add_span = [&](uint64_t offset, uint64_t size, uint64_t alignment) {
        if (!size || offset % alignment || offset < header_bytes || offset > h->segment_bytes ||
            size > h->segment_bytes - offset)
            return false;
        const uint64_t end = offset + size;
        for (size_t i = 0; i < used; ++i)
            if (offset < spans[i].end && spans[i].start < end) return false;
        spans[used++] = {offset, end};
        return true;
    };
    for (uint32_t i = 0; i < h->slot_count; ++i) {
        if (!add_span(h->slot_offset[i], h->payload_bytes, page_size()))
            return bad("invalid slot payload range");
        // The writer pads both float arrays to 256 bytes. V2 requires only float alignment.
        if (h->aux_bytes && !add_span(h->aux_offset[i], h->aux_bytes, alignof(float)))
            return bad("invalid slot aux range");
        if (!add_span(h->stats_offset[i], h->stats_bytes, alignof(float)))
            return bad("invalid slot stats range");
    }
    return true;
}

// --- data root / session files -------------------------------------------------
// <root>/live/<pid>.json. root: explicit, else $CALIPER_DATA_DIR, else the app
// data dir (caliper::app_data_dir, which an embed core's data_dir overrides).
inline std::string data_root(const char* explicit_root) {
    if (explicit_root && explicit_root[0]) return explicit_root;
    const char* env = std::getenv(caliper_env::kDataDir);
    if (env && env[0]) return env;
    return caliper::app_data_dir();
}
inline std::string sessions_dir(const std::string& root) { return root + "/live"; }

struct SessionFile {
    int32_t                  protocol = 0;
    int32_t                  pid = 0;
    uint64_t                 proc_start_us = 0;
    uint64_t                 start_unix_ms = 0;
    std::string              session;
    std::string              boot;       // Linux boot ID for the process identity
#ifdef __linux__
    uint64_t                 shm_dev = 0;
    uint64_t                 shm_dir_ino = 0;
    uint64_t                 control_ino = 0;
#endif
    std::string              script;
    std::vector<std::string> views;
    std::vector<std::string> segments;   // shm names, the control segment first
};

inline void json_str(std::string& o, const std::string& s) {
    o += '"';
    for (unsigned char c : s) {
        switch (c) {
            case '"':  o += "\\\""; break;
            case '\\': o += "\\\\"; break;
            case '\n': o += "\\n"; break;
            case '\r': o += "\\r"; break;
            case '\t': o += "\\t"; break;
            default:
                if (c < 0x20) { char b[8]; std::snprintf(b, sizeof b, "\\u%04x", c); o += b; }
                else o += (char)c;
        }
    }
    o += '"';
}

inline std::string session_json(const SessionFile& f) {
    std::string o = "{\n";
    o += "  \"protocol\": " + std::to_string(f.protocol) + ",\n";
    o += "  \"pid\": " + std::to_string(f.pid) + ",\n";
    o += "  \"proc_start_us\": " + std::to_string(f.proc_start_us) + ",\n";
    if (!f.boot.empty()) { o += "  \"boot_id\": "; json_str(o, f.boot); o += ",\n"; }
#ifdef __linux__
    if (f.control_ino) {
        o += "  \"shm_dev\": " + std::to_string(f.shm_dev) + ",\n";
        o += "  \"shm_dir_ino\": " + std::to_string(f.shm_dir_ino) + ",\n";
        o += "  \"control_ino\": " + std::to_string(f.control_ino) + ",\n";
    }
#endif
    o += "  \"session\": "; json_str(o, f.session); o += ",\n";
    o += "  \"script\": "; json_str(o, f.script); o += ",\n";
    o += "  \"start_unix_ms\": " + std::to_string(f.start_unix_ms) + ",\n";
    auto arr = [&](const char* key, const std::vector<std::string>& v) {
        o += std::string("  \"") + key + "\": [";
        for (size_t i = 0; i < v.size(); ++i) { if (i) o += ", "; json_str(o, v[i]); }
        o += "]";
    };
    arr("views", f.views);
    o += ",\n";
    arr("segments", f.segments);
    o += "\n}\n";
    return o;
}

// A small reader for exactly what session_json writes (a flat object of
// numbers, strings and string arrays). Anything else: false.
class JsonReader {
public:
    explicit JsonReader(const std::string& s) : s_(s) {}
    bool parse(SessionFile* f) {
        ws();
        if (!eat('{')) return false;
        ws();
        if (eat('}')) return true;
        for (;;) {
            std::string key;
            ws();
            if (!str(&key)) return false;
            ws();
            if (!eat(':')) return false;
            ws();
            if (peek() == '"') {
                std::string v;
                if (!str(&v)) return false;
                if (key == "session") f->session = v;
                else if (key == "script") f->script = v;
                else if (key == "boot_id") f->boot = v;
            } else if (peek() == '[') {
                std::vector<std::string> v;
                if (!strs(&v)) return false;
                if (key == "views") f->views = std::move(v);
                else if (key == "segments") f->segments = std::move(v);
            } else {
                uint64_t n = 0;
                if (!num(&n)) return false;
                if (key == "protocol") f->protocol = (int32_t)n;
                else if (key == "pid" && n <= INT32_MAX) f->pid = (int32_t)n;
                else if (key == "proc_start_us") f->proc_start_us = n;
                else if (key == "start_unix_ms") f->start_unix_ms = n;
#ifdef __linux__
                else if (key == "shm_dev") f->shm_dev = n;
                else if (key == "shm_dir_ino") f->shm_dir_ino = n;
                else if (key == "control_ino") f->control_ino = n;
#endif
            }
            ws();
            if (eat(',')) continue;
            if (eat('}')) return true;
            return false;
        }
    }

private:
    char peek() const { return i_ < s_.size() ? s_[i_] : '\0'; }
    bool eat(char c) { if (peek() == c) { ++i_; return true; } return false; }
    void ws() { while (i_ < s_.size() && (s_[i_] == ' ' || s_[i_] == '\n' || s_[i_] == '\r' || s_[i_] == '\t')) ++i_; }
    bool num(uint64_t* out) {
        size_t start = i_;
        while (i_ < s_.size() && s_[i_] >= '0' && s_[i_] <= '9') ++i_;
        const auto parsed = std::from_chars(s_.data() + start, s_.data() + i_, *out);
        return parsed.ec == std::errc{};
    }
    bool str(std::string* out) {
        if (!eat('"')) return false;
        out->clear();
        while (i_ < s_.size()) {
            char c = s_[i_++];
            if (c == '"') return true;
            if (c != '\\') { *out += c; continue; }
            if (i_ >= s_.size()) return false;
            char e = s_[i_++];
            switch (e) {
                case '"': *out += '"'; break;
                case '\\': *out += '\\'; break;
                case '/': *out += '/'; break;
                case 'n': *out += '\n'; break;
                case 'r': *out += '\r'; break;
                case 't': *out += '\t'; break;
                case 'u': {
                    if (i_ + 4 > s_.size()) return false;
                    unsigned v = (unsigned)std::strtoul(s_.substr(i_, 4).c_str(), nullptr, 16);
                    i_ += 4;
                    *out += v < 0x80 ? (char)v : '?';
                    break;
                }
                default: return false;
            }
        }
        return false;
    }
    bool strs(std::vector<std::string>* out) {
        if (!eat('[')) return false;
        ws();
        if (eat(']')) return true;
        for (;;) {
            ws();
            std::string v;
            if (!str(&v)) return false;
            out->push_back(std::move(v));
            ws();
            if (eat(',')) continue;
            return eat(']');
        }
    }
    const std::string& s_;
    size_t i_ = 0;
};

inline bool read_session_file(const std::string& path, SessionFile* f, struct stat* identity = nullptr) {
    const int fd = open(path.c_str(), O_RDONLY | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC);
    if (fd < 0) return false;
    struct stat st{};
    if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_uid != getuid()) {
        close(fd);
        return false;
    }
    FILE* fp = fdopen(fd, "rb");
    if (!fp) { close(fd); return false; }
    std::string s;
    char buf[4096];
    size_t n;
    while ((n = std::fread(buf, 1, sizeof buf, fp)) > 0 && s.size() < (1u << 20)) s.append(buf, n);
    const bool ok = !std::ferror(fp) && n == 0;
    std::fclose(fp);
    if (identity) *identity = st;
    *f = SessionFile{};
    return ok && JsonReader(s).parse(f) && f->pid > 0 && valid_session(f->session.c_str());
}

#ifdef __linux__
// --- Linux ownership locks ------------------------------------------------------
// A Linux producer proves that it is alive with a lock, never with its PID. A
// PID has no meaning in another PID namespace, but a lock belongs to the inode
// and every process that can open the name sees it. See
// docs/development/platform-and-memory.md, "Session Ownership on Linux".
//
//   flock(LOCK_EX) on the control    the producer, from before the name exists
//                                    until after it unlinks the name
//   F_OFD_SETLK on control byte 0    one process that reclaims a dead session
//   F_OFD_SETLK on control byte 1    the one reader of the session
//
// All three belong to an open file description. The kernel releases them when
// the last reference to that description goes, which includes process death.
// A shared mapping is also a reference, and a fork child inherits mappings.
// Each lock thus uses a description of its own that no mapping comes from.
constexpr off_t kReclaimLockByte = 0;
constexpr off_t kReaderLockByte = 1;

inline bool ofd_try_lock(int fd, off_t byte) {
    struct flock lock{};
    lock.l_type = F_WRLCK;
    lock.l_whence = SEEK_SET;
    lock.l_start = byte;
    lock.l_len = 1;
    return fcntl(fd, F_OFD_SETLK, &lock) == 0;
}

// True when another open file description holds the reader lock. F_OFD_GETLK
// takes no lock, so the session list never refuses a reader that it probes.
inline bool reader_lock_held(int fd) {
    struct flock lock{};
    lock.l_type = F_WRLCK;
    lock.l_whence = SEEK_SET;
    lock.l_start = kReaderLockByte;
    lock.l_len = 1;
    return fcntl(fd, F_OFD_GETLK, &lock) == 0 && lock.l_type != F_UNLCK;
}

enum class LockState { Unknown, Free, Held };

// The probe takes a shared lock for an instant when the producer has gone.
inline LockState probe_owner_lock(int fd) {
    int rc;
    do { rc = flock(fd, LOCK_SH | LOCK_NB); } while (rc != 0 && errno == EINTR);
    if (rc == 0) {
        flock(fd, LOCK_UN);
        return LockState::Free;
    }
    return errno == EWOULDBLOCK ? LockState::Held : LockState::Unknown;
}

inline bool producer_lock_held(int fd) { return probe_owner_lock(fd) == LockState::Held; }

// A fork child shares the parent's open file descriptions, and thus its locks.
// O_CLOEXEC releases them on exec. For a child that does not exec, a fork
// handler closes each lock descriptor in the child. The parent's description,
// and thus its lock, stays in place.
//
// LockFd is the only holder of a lock descriptor. Its registry has one mutex,
// and the fork prepare handler holds that mutex across the fork. Each open,
// transfer and close changes the descriptor and the registry inside one hold
// of the mutex. A fork in another thread thus sees each lock descriptor either
// registered or closed, and the child handler closes all that it sees.
class LockFd {
public:
    LockFd() {
        static std::once_flag once;
        std::call_once(once, [] { pthread_atfork(prepare, parent, child); });
        std::lock_guard<std::mutex> lk(mu());
        all().push_back(this);
    }
    template <typename Opener> explicit LockFd(Opener&& opener) : LockFd() { open(opener); }
    LockFd(const LockFd&) = delete;
    LockFd& operator=(const LockFd&) = delete;
    ~LockFd() {
        std::lock_guard<std::mutex> lk(mu());
        shut();
        auto& v = all();
        for (size_t i = 0; i < v.size(); ++i)
            if (v[i] == this) { v[i] = v.back(); v.pop_back(); break; }
    }

    int get() const { return fd_; }
    // Hold the result of opener(). errno is that of opener().
    template <typename Opener> void open(Opener&& opener) {
        int error;
        {
            std::lock_guard<std::mutex> lk(mu());
            shut();
            enroll();
            const int fd = opener();
            error = errno;
            if (window()) window()();
            fd_ = fd;
        }
        errno = error;
    }
    void take(LockFd& from) {
        std::lock_guard<std::mutex> lk(mu());
        shut();
        enroll();
        fd_ = std::exchange(from.fd_, -1);
    }
    void close() {
        std::lock_guard<std::mutex> lk(mu());
        shut();
    }

    // For the test only: a function that runs inside the open interval and
    // inside the close interval, while the registry mutex is held.
    static void (*&window())() { static void (*hook)() = nullptr; return hook; }

private:
    void shut() {
        if (fd_ < 0) return;
        if (window()) window()();
        ::close(fd_);
        fd_ = -1;
    }
    void enroll() {
        auto& v = all();
        if (std::find(v.begin(), v.end(), this) == v.end()) v.push_back(this);
    }
    static std::mutex& mu() { static std::mutex m; return m; }
    static std::vector<LockFd*>& all() { static std::vector<LockFd*> v; return v; }
    static void prepare() { mu().lock(); }
    static void parent() { mu().unlock(); }
    static void child() {
        for (LockFd* lock : all())
            if (lock->fd_ >= 0) { ::close(lock->fd_); lock->fd_ = -1; }
        // An object on the stack of another thread has no owner in the child,
        // so no entry stays. An object that opens again enrolls again.
        all().clear();
        mu().unlock();
    }
    int fd_ = -1;
};
#endif

// Serialize Linux session file replacement with cleanup of a stale record. The
// lock is on <dir>/.lock, which needs only the write and search permission that
// the session file itself needs. A writer waits for the lock. The lister does
// not wait, because it runs on the viewer's frame thread and can try again.
class SessionDirectoryLock {
public:
    explicit SessionDirectoryLock(const std::string& path, bool wait = true) {
#ifdef __linux__
        const size_t slash = path.rfind('/');
        const std::string dir = slash == std::string::npos ? "." : path.substr(0, slash ? slash : 1);
        // A lock needs no access mode. Write access lets NFS emulate the lock,
        // and read access is the alternative when a umask removed write access.
        const std::string file = dir + "/.lock";
        // O_NONBLOCK: a FIFO under this name must not stop the open.
        lock_.open([&] {
            const int flags = O_NOFOLLOW | O_CLOEXEC | O_NONBLOCK;
            const int fd = open(file.c_str(), O_WRONLY | O_CREAT | flags, 0600);
            return fd < 0 && errno == EACCES ? open(file.c_str(), O_RDONLY | flags) : fd;
        });
        if (lock_.get() < 0) return;
        struct stat st{};
        if (fstat(lock_.get(), &st) != 0 || !S_ISREG(st.st_mode)) {
            lock_.close();
            errno = EINVAL;
            return;
        }
        int rc;
        do { rc = flock(lock_.get(), wait ? LOCK_EX : LOCK_EX | LOCK_NB); } while (rc < 0 && errno == EINTR);
        if (rc < 0) { const int error = errno; lock_.close(); errno = error; }
#else
        (void)path;
        (void)wait;
#endif
    }
    SessionDirectoryLock(const SessionDirectoryLock&) = delete;
    SessionDirectoryLock& operator=(const SessionDirectoryLock&) = delete;
    explicit operator bool() const {
#ifdef __linux__
        return lock_.get() >= 0;
#else
        return true;
#endif
    }

private:
#ifdef __linux__
    LockFd lock_;
#endif
};

inline bool session_file_matches(const std::string& path, const struct stat& identity) {
    struct stat now{};
    return lstat(path.c_str(), &now) == 0 && same_file(now, identity);
}

inline void remove_session_file(const std::string& path, const SessionFile& owner, int published_fd) {
    const SessionDirectoryLock lock(path);
    struct stat identity{};
    if (!lock || fstat(published_fd, &identity) != 0 || identity.st_uid != getuid()) return;
    // The descriptor pins the last inode we published even if umask removed read permission.
    if (identity.st_mode & S_IRUSR) {
        SessionFile f;
        if (!read_session_file(path, &f) || f.pid != owner.pid || f.session != owner.session ||
            f.start_unix_ms != owner.start_unix_ms || f.proc_start_us != owner.proc_start_us ||
            f.boot != owner.boot) return;
    }
    if (session_file_matches(path, identity)) unlink(path.c_str());
}

#ifdef __linux__
// A replacement means the original name has already gone. The caller
// keeps the original inode pinned through the comparison.
inline bool unlink_owned_shm(const std::string& name, const struct stat& identity) {
    struct stat current{};
    if (lstat(("/dev/shm" + name).c_str(), &current) != 0) return errno == ENOENT;
    if (!same_file(identity, current)) return true;
    return shm_unlink(name.c_str()) == 0 || errno == ENOENT;
}
#else
bool reclaim_orphan_view(const std::string& session, const std::string& name);
#endif

// The client and the lister use the same control ownership checks.
bool reclaim_shm_session(const std::string& session, const SessionFile* stale = nullptr);

inline std::string session_temp_path(const std::string& path) {
    return path + ".tmp." + std::to_string((int)getpid());
}

// Write a complete record before it takes the final name. No fsync is needed
// because the reader only needs a complete file while the producer runs.
inline bool publish_session_file(const std::string& path, const std::string& tmp, const SessionFile& f,
                                 int fd, bool first, std::string* why) {
    const std::string body = session_json(f);
    const char* p = body.data();
    size_t left = body.size();
    while (left) {
        const ssize_t w = write(fd, p, left);
        if (w < 0) {
            if (errno == EINTR) continue;
            if (why) *why = std::string("write(session file): ") + std::strerror(errno);
            unlink(tmp.c_str());
            return false;
        }
        p += w;
        left -= (size_t)w;
    }
    const int rc = first ? link(tmp.c_str(), path.c_str()) : rename(tmp.c_str(), path.c_str());
    if (rc != 0) {
        if (why) *why = "publish('" + path + "'): " + std::strerror(errno);
        unlink(tmp.c_str());
        return false;
    }
    if (first) unlink(tmp.c_str());
    return true;
}

inline bool write_session_file(const std::string& path, const SessionFile& f, std::string* why,
                               int* published_fd = nullptr) {
    const SessionDirectoryLock lock(path);
    if (!lock) { if (why) *why = std::string("lock(session directory): ") + std::strerror(errno); return false; }
    const std::string tmp = session_temp_path(path);
    const int fd = open(tmp.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_NOFOLLOW | O_CLOEXEC, 0600);
    if (fd < 0) { if (why) *why = "open('" + tmp + "'): " + std::strerror(errno); return false; }
    const bool ok = publish_session_file(path, tmp, f, fd, false, why);
    if (ok && published_fd) {
        if (*published_fd >= 0) close(*published_fd);
        *published_fd = fd;
    } else {
        close(fd);
    }
    return ok;
}

#ifdef __linux__
// The directory lock covers the choice of name and the transfer between
// inodes. Keep the old record locked until the new record has its name.
inline bool write_owned_session_file(std::string& path, const std::string& stem, const SessionFile& f,
                                     std::string* why, LockFd& published) {
    const SessionDirectoryLock lock(path.empty() ? stem : path);
    if (!lock) { if (why) *why = std::string("lock(session directory): ") + std::strerror(errno); return false; }
    const bool first = path.empty();
    std::string next = path;
    struct stat st{};
    if (first) {
        next = stem + ".json";
        for (uint64_t n = 1; lstat(next.c_str(), &st) == 0; ++n) {
            next = stem + "-" + f.session;
            if (n > 1) next += "-" + std::to_string(n);
            next += ".json";
        }
        if (errno != ENOENT) {
            if (why) *why = "lstat('" + next + "'): " + std::strerror(errno);
            return false;
        }
    } else if (fstat(published.get(), &st) != 0 || !session_file_matches(path, st)) {
        if (why) *why = "session record changed";
        return false;
    }

    const std::string base = session_temp_path(next);
    std::string tmp = base;
    LockFd replacement;
    for (uint64_t n = 1;; ++n) {
        replacement.open([&] {
            return open(tmp.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, 0600);
        });
        if (replacement.get() >= 0 || errno != EEXIST) break;
        tmp = base + "-" + std::to_string(n);
    }
    const int fd = replacement.get();
    if (fd < 0) { if (why) *why = "open('" + tmp + "'): " + std::strerror(errno); return false; }
    if (flock(fd, LOCK_EX | LOCK_NB) != 0) {
        if (why) *why = std::string("lock(session record): ") + std::strerror(errno);
        unlink(tmp.c_str());
        return false;
    }
    if (!publish_session_file(next, tmp, f, fd, first, why)) return false;
    published.take(replacement);
    path = std::move(next);
    return true;
}

inline LockState session_record_lock(const std::string& path, const struct stat& identity) {
    const int fd = open(path.c_str(), O_RDONLY | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC);
    if (fd < 0) return LockState::Unknown;
    struct stat st{};
    // The read descriptor never keeps an exclusive lock or backs a mapping.
    const LockState result = fstat(fd, &st) == 0 && same_file(identity, st) ? probe_owner_lock(fd)
                                                                          : LockState::Unknown;
    close(fd);
    return result;
}
#endif

inline bool ensure_dir(const std::string& d) {
    struct stat st{};
    if (stat(d.c_str(), &st) == 0) return S_ISDIR(st.st_mode);
    // parents first (the data root may not exist yet)
    const size_t slash = d.find_last_of('/');
    if (slash != std::string::npos && slash > 0) ensure_dir(d.substr(0, slash));
    return mkdir(d.c_str(), 0700) == 0 || errno == EEXIST;
}

}  // namespace caliper_live
