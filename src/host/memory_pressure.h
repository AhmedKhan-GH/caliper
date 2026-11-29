#pragma once
// memory_pressure.h: cross-platform OS memory-pressure monitor and pure
// cross-platform parsers for Linux PSI / cgroup v2 and Windows low-memory
// notifications.
//
// Pressure levels:
//   - kNormal:   no system memory pressure.
//   - kWarning:  OS reports elevated memory pressure; consumers shrink
//                caches (step history rings, idle hub snapshots, Metal
//                precompiled shader cache).
//   - kCritical: OS reports critical memory pressure; consumers shrink caches,
//                stop heavy background jobs / managed runs, and refuse new
//                heavy work until pressure returns below critical.
//
// Platform sources (zero magic percentages invented by Caliper):
//   - macOS:   kern.memorystatus_vm_pressure_level (synchronous) and
//              DISPATCH_SOURCE_TYPE_MEMORYPRESSURE (event-driven via
//              libdispatch function-pointer handlers, compatible with plain
//              C++17 and Objective-C++ ARC without -fblocks).
//   - Linux:   /proc/pressure/memory (PSI `some` / `full`) and cgroup v2
//              `memory.events` (`high`, `max`, `oom`, `oom_kill`).
//   - Windows: CreateMemoryResourceNotification(LowMemoryResourceNotification)
//              and QueryMemoryResourceNotification (first signaled check ->
//              kWarning; consecutive sustained signal -> kCritical; cleared ->
//              kNormal). Forward-declared without <windows.h>.
//   - Emscripten / other: kNormal unless overridden.
//
// Override: CALIPER_MEMORY_PRESSURE_OVERRIDE ("normal", "warning", "critical",
// case-insensitive) overrides current_level() and current_memory_pressure_level()
// for deterministic testing and diagnosis.
#include "env_gen.h"
#include "machine_budget.h"

#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#if defined(__EMSCRIPTEN__)
// WebAssembly has no OS memory-pressure notification source.
#elif defined(__APPLE__)
#include <dispatch/dispatch.h>
#include <sys/sysctl.h>
#elif defined(_WIN32)
// Exact Win32 SDK prototypes for HANDLE (void*) and PBOOL (int*) without
// including <windows.h>. CreateMemoryResourceNotification takes the SDK enum
// _MEMORY_RESOURCE_NOTIFICATION_TYPE, so it is resolved from kernel32.dll
// via GetProcAddress to avoid C2733/redefinition collisions in translation
// units that also include <windows.h> or <winsock2.h>.
extern "C" {
__declspec(dllimport) int __stdcall QueryMemoryResourceNotification(
    void* ResourceNotificationHandle, int* ResourceState);
__declspec(dllimport) int __stdcall CloseHandle(void* hObject);
}
#endif

namespace caliper_host {

enum class MemoryPressureLevel : int {
    kNormal = 0,
    kWarning = 1,
    kCritical = 2,
};

inline const char* memory_pressure_name(MemoryPressureLevel level) {
    switch (level) {
        case MemoryPressureLevel::kNormal: return "normal";
        case MemoryPressureLevel::kWarning: return "warning";
        case MemoryPressureLevel::kCritical: return "critical";
    }
    return "normal";
}

// Parses "normal", "warning", or "critical" (case-insensitive, optional
// surrounding ASCII whitespace). Returns false for any other text.
inline bool parse_memory_pressure_level(const char* text, MemoryPressureLevel* out) {
    if (!text) return false;
    while (*text == ' ' || *text == '\t' || *text == '\r' || *text == '\n') ++text;
    char buf[16] = {};
    size_t n = 0;
    while ((*text >= 'a' && *text <= 'z') || (*text >= 'A' && *text <= 'Z')) {
        if (n + 1 >= sizeof(buf)) return false;
        buf[n++] = static_cast<char>(std::tolower(static_cast<unsigned char>(*text)));
        ++text;
    }
    buf[n] = '\0';
    while (*text == ' ' || *text == '\t' || *text == '\r' || *text == '\n') ++text;
    if (*text != '\0' || n == 0) return false;

    if (std::strcmp(buf, "normal") == 0) {
        if (out) *out = MemoryPressureLevel::kNormal;
        return true;
    }
    if (std::strcmp(buf, "warning") == 0) {
        if (out) *out = MemoryPressureLevel::kWarning;
        return true;
    }
    if (std::strcmp(buf, "critical") == 0) {
        if (out) *out = MemoryPressureLevel::kCritical;
        return true;
    }
    return false;
}

// Reads CALIPER_MEMORY_PRESSURE_OVERRIDE when set and valid.
inline bool memory_pressure_override(MemoryPressureLevel* out) {
    const char* v = std::getenv(caliper_env::kMemoryPressureOverride);
    if (!v || !*v) return false;
    return parse_memory_pressure_level(v, out);
}

// ---- Linux PSI & cgroup v2 pure parsers (compiled on every platform) ------------------

struct LinuxPsiSample {
    double some_avg10 = 0.0;
    double full_avg10 = 0.0;
    uint64_t some_total = 0;
    uint64_t full_total = 0;
    bool valid = false;
};

struct LinuxCgroupMemoryEvents {
    uint64_t high = 0;
    uint64_t max = 0;
    uint64_t oom = 0;
    uint64_t oom_kill = 0;
    bool valid = false;
};

namespace pressure_detail {

inline bool parse_u64_sv(std::string_view sv, uint64_t* out) {
    if (sv.empty()) return false;
    uint64_t value = 0;
    for (char ch : sv) {
        if (ch < '0' || ch > '9') return false;
        const uint64_t d = static_cast<uint64_t>(ch - '0');
        if (value > (std::numeric_limits<uint64_t>::max() - d) / 10ull) return false;
        value = value * 10ull + d;
    }
    if (out) *out = value;
    return true;
}

inline bool parse_double_sv(std::string_view sv, double* out) {
    if (sv.empty() || sv.size() >= 64) return false;
    char buf[64];
    std::memcpy(buf, sv.data(), sv.size());
    buf[sv.size()] = '\0';
    char* end = nullptr;
    const double v = std::strtod(buf, &end);
    if (end != buf + sv.size() || !std::isfinite(v) || v < 0.0) return false;
    if (out) *out = v;
    return true;
}

inline std::string_view trim_sv(std::string_view sv) {
    while (!sv.empty() &&
           (sv.front() == ' ' || sv.front() == '\t' || sv.front() == '\r' || sv.front() == '\n')) {
        sv.remove_prefix(1);
    }
    while (!sv.empty() &&
           (sv.back() == ' ' || sv.back() == '\t' || sv.back() == '\r' || sv.back() == '\n')) {
        sv.remove_suffix(1);
    }
    return sv;
}

#if defined(__linux__) && !defined(__EMSCRIPTEN__)
inline std::string linux_cgroup_memory_events_path() {
    const std::string rel =
        machine_budget_detail::parse_cgroup_v2_path(machine_budget_detail::read_small_file("/proc/self/cgroup"));
    if (rel.empty()) return "/sys/fs/cgroup/memory.events";
    std::string cur = rel;
    while (!cur.empty() && cur.back() == '/') cur.pop_back();
    if (cur.empty()) return "/sys/fs/cgroup/memory.events";
    return (cur.front() == '/' ? "/sys/fs/cgroup" + cur : "/sys/fs/cgroup/" + cur) + "/memory.events";
}
#endif

#if defined(_WIN32) && !defined(__EMSCRIPTEN__)
inline void* win_create_low_memory_notification() {
    using CreateMemNotifFn = void*(__stdcall*)(int);
    static const CreateMemNotifFn fn = []() -> CreateMemNotifFn {
        struct HINSTANCE__* k32 = GetModuleHandleA("kernel32.dll");
        if (!k32) return nullptr;
        return reinterpret_cast<CreateMemNotifFn>(GetProcAddress(k32, "CreateMemoryResourceNotification"));
    }();
    // 0 = LowMemoryResourceNotification in Win32 MEMORY_RESOURCE_NOTIFICATION_TYPE.
    return fn ? fn(0) : nullptr;
}
#endif

}  // namespace pressure_detail

// Parses `/proc/pressure/memory` into `LinuxPsiSample`.
inline LinuxPsiSample parse_linux_psi_sample(std::string_view psi_text) {
    LinuxPsiSample s;
    size_t pos = 0;
    while (pos < psi_text.size()) {
        size_t nl = psi_text.find('\n', pos);
        if (nl == std::string_view::npos) nl = psi_text.size();
        std::string_view line = pressure_detail::trim_sv(psi_text.substr(pos, nl - pos));
        pos = nl + 1;
        if (line.empty()) continue;

        const size_t sp = line.find_first_of(" \t");
        if (sp == std::string_view::npos) continue;
        const std::string_view kind = line.substr(0, sp);
        const bool is_some = (kind == "some");
        const bool is_full = (kind == "full");
        if (!is_some && !is_full) continue;

        s.valid = true;
        std::string_view rest = line.substr(sp + 1);
        while (!rest.empty()) {
            while (!rest.empty() && (rest.front() == ' ' || rest.front() == '\t')) rest.remove_prefix(1);
            if (rest.empty()) break;
            size_t tok_end = rest.find_first_of(" \t");
            if (tok_end == std::string_view::npos) tok_end = rest.size();
            const std::string_view tok = rest.substr(0, tok_end);
            rest.remove_prefix(tok_end);

            const size_t eq = tok.find('=');
            if (eq == std::string_view::npos) continue;
            const std::string_view key = tok.substr(0, eq);
            const std::string_view val = tok.substr(eq + 1);
            if (key == "avg10") {
                double d = 0.0;
                if (pressure_detail::parse_double_sv(val, &d)) {
                    if (is_some) s.some_avg10 = d;
                    else s.full_avg10 = d;
                }
            } else if (key == "total") {
                uint64_t u = 0;
                if (pressure_detail::parse_u64_sv(val, &u)) {
                    if (is_some) s.some_total = u;
                    else s.full_total = u;
                }
            }
        }
    }
    return s;
}

// Stateless classification of `/proc/pressure/memory`:
//   full avg10 > 0.0 -> kCritical
//   some avg10 > 0.0 -> kWarning
//   otherwise        -> kNormal
inline MemoryPressureLevel parse_linux_psi_memory(std::string_view psi_text) {
    const LinuxPsiSample s = parse_linux_psi_sample(psi_text);
    if (!s.valid) return MemoryPressureLevel::kNormal;
    if (s.full_avg10 > 0.0) return MemoryPressureLevel::kCritical;
    if (s.some_avg10 > 0.0) return MemoryPressureLevel::kWarning;
    return MemoryPressureLevel::kNormal;
}

// Parses Linux cgroup v2 `memory.events` text (`high <N>`, `max <N>`, `oom <N>`, `oom_kill <N>`).
inline LinuxCgroupMemoryEvents parse_linux_cgroup_memory_events(std::string_view events_text) {
    LinuxCgroupMemoryEvents ev;
    size_t pos = 0;
    while (pos < events_text.size()) {
        size_t nl = events_text.find('\n', pos);
        if (nl == std::string_view::npos) nl = events_text.size();
        std::string_view line = pressure_detail::trim_sv(events_text.substr(pos, nl - pos));
        pos = nl + 1;
        if (line.empty()) continue;

        const size_t sp = line.find_first_of(" \t");
        if (sp == std::string_view::npos) continue;
        const std::string_view key = line.substr(0, sp);
        const std::string_view val = pressure_detail::trim_sv(line.substr(sp + 1));
        uint64_t count = 0;
        if (!pressure_detail::parse_u64_sv(val, &count)) continue;

        if (key == "low" || key == "oom_group_kill") {
            ev.valid = true;
        } else if (key == "high") {
            ev.high = count;
            ev.valid = true;
        } else if (key == "max") {
            ev.max = count;
            ev.valid = true;
        } else if (key == "oom") {
            ev.oom = count;
            ev.valid = true;
        } else if (key == "oom_kill") {
            ev.oom_kill = count;
            ev.valid = true;
        }
    }
    return ev;
}

// Stateful Linux pressure tracker combining `/proc/pressure/memory` stall
// counters and `avg10` with cgroup v2 `memory.events` counter deltas.
// Any increase in `oom`, `oom_kill`, `max`, or `full` stall total (or
// `full avg10 > 0`) maps to kCritical; any increase in `high` or `some` stall
// total (or `some avg10 > 0`) maps to kWarning; otherwise kNormal.
class LinuxPressureTracker {
public:
    MemoryPressureLevel update(std::string_view psi_text, std::string_view cgroup_events_text = {}) {
        const LinuxPsiSample psi = parse_linux_psi_sample(psi_text);
        const LinuxCgroupMemoryEvents ev = parse_linux_cgroup_memory_events(cgroup_events_text);

        MemoryPressureLevel level = MemoryPressureLevel::kNormal;

        if (ev.valid && has_events_) {
            if (ev.oom > prev_events_.oom || ev.oom_kill > prev_events_.oom_kill ||
                ev.max > prev_events_.max) {
                level = MemoryPressureLevel::kCritical;
            } else if (ev.high > prev_events_.high) {
                level = MemoryPressureLevel::kWarning;
            }
        }

        if (psi.valid) {
            if ((has_psi_ && psi.full_total > prev_psi_.full_total) || psi.full_avg10 > 0.0) {
                level = MemoryPressureLevel::kCritical;
            } else if (level < MemoryPressureLevel::kWarning &&
                       ((has_psi_ && psi.some_total > prev_psi_.some_total) || psi.some_avg10 > 0.0)) {
                level = MemoryPressureLevel::kWarning;
            }
        }

        if (psi.valid) {
            prev_psi_ = psi;
            has_psi_ = true;
        }
        if (ev.valid) {
            prev_events_ = ev;
            has_events_ = true;
        }
        return level;
    }

    void reset() {
        prev_psi_ = {};
        prev_events_ = {};
        has_psi_ = false;
        has_events_ = false;
    }

private:
    LinuxPsiSample prev_psi_;
    LinuxCgroupMemoryEvents prev_events_;
    bool has_psi_ = false;
    bool has_events_ = false;
};

// Stateful Windows pressure tracker driven directly by the OS kernel's
// LowMemoryResourceNotification signal (zero invented percentages):
//   - unsignaled (false)             -> kNormal
//   - first signaled (true)          -> kWarning
//   - sustained consecutive (true)   -> kCritical
class WindowsPressureTracker {
public:
    MemoryPressureLevel update(bool low_signaled) {
        if (!low_signaled) {
            consecutive_low_ = 0;
            return MemoryPressureLevel::kNormal;
        }
        if (consecutive_low_ < 2) ++consecutive_low_;
        return consecutive_low_ >= 2 ? MemoryPressureLevel::kCritical
                                     : MemoryPressureLevel::kWarning;
    }

    void reset() { consecutive_low_ = 0; }

private:
    int consecutive_low_ = 0;
};

// Synchronous OS memory-pressure probe (honoring CALIPER_MEMORY_PRESSURE_OVERRIDE).
inline MemoryPressureLevel current_memory_pressure_level() {
    MemoryPressureLevel ov = MemoryPressureLevel::kNormal;
    if (memory_pressure_override(&ov)) return ov;

#if defined(__EMSCRIPTEN__)
    return MemoryPressureLevel::kNormal;
#elif defined(__APPLE__)
    int vm_level = 0;
    size_t len = sizeof(vm_level);
    if (sysctlbyname("kern.memorystatus_vm_pressure_level", &vm_level, &len, nullptr, 0) != 0) {
        return MemoryPressureLevel::kNormal;
    }
    if (vm_level >= 4) return MemoryPressureLevel::kCritical;
    if (vm_level >= 2) return MemoryPressureLevel::kWarning;
    return MemoryPressureLevel::kNormal;
#elif defined(__linux__)
    return parse_linux_psi_memory(machine_budget_detail::read_small_file("/proc/pressure/memory"));
#elif defined(_WIN32)
    void* h = pressure_detail::win_create_low_memory_notification();
    if (!h) return MemoryPressureLevel::kNormal;
    int low_state = 0;
    const int ok = QueryMemoryResourceNotification(h, &low_state);
    CloseHandle(h);
    return (ok && low_state != 0) ? MemoryPressureLevel::kWarning : MemoryPressureLevel::kNormal;
#else
    return MemoryPressureLevel::kNormal;
#endif
}

// Event-driven / background-polled OS memory-pressure monitor.
class MemoryPressureMonitor {
public:
    using Callback = std::function<void(MemoryPressureLevel)>;

    MemoryPressureMonitor() : state_(std::make_shared<SharedState>()) {
        state_->level.store(static_cast<int>(current_memory_pressure_level()), std::memory_order_release);
#if defined(__APPLE__) && !defined(__EMSCRIPTEN__)
        start_mac_source();
#elif defined(__linux__) && !defined(__EMSCRIPTEN__)
        start_linux_poller();
#elif defined(_WIN32) && !defined(__EMSCRIPTEN__)
        start_windows_poller();
#endif
    }

    ~MemoryPressureMonitor() {
        state_->alive.store(false, std::memory_order_release);
        {
            std::lock_guard<std::mutex> lk(state_->mu);
            state_->callbacks.clear();
        }
#if defined(__APPLE__) && !defined(__EMSCRIPTEN__)
        stop_mac_source();
#elif (defined(__linux__) || defined(_WIN32)) && !defined(__EMSCRIPTEN__)
        stop_poller();
#endif
    }

    MemoryPressureMonitor(const MemoryPressureMonitor&) = delete;
    MemoryPressureMonitor& operator=(const MemoryPressureMonitor&) = delete;

    uint64_t subscribe(Callback cb) {
        if (!cb) return 0;
        std::lock_guard<std::mutex> lk(state_->mu);
        const uint64_t id = state_->next_id++;
        state_->callbacks.emplace_back(id, std::move(cb));
        return id;
    }

    void unsubscribe(uint64_t id) {
        if (id == 0) return;
        std::lock_guard<std::mutex> lk(state_->mu);
        auto& cbs = state_->callbacks;
        for (auto it = cbs.begin(); it != cbs.end(); ++it) {
            if (it->first == id) {
                cbs.erase(it);
                break;
            }
        }
    }

    MemoryPressureLevel current_level() const {
        MemoryPressureLevel ov = MemoryPressureLevel::kNormal;
        if (memory_pressure_override(&ov)) return ov;
        return static_cast<MemoryPressureLevel>(state_->level.load(std::memory_order_acquire));
    }

    // Reads OS memory pressure now and notifies subscribers if the level changed.
    MemoryPressureLevel sample() {
        MemoryPressureLevel lvl = MemoryPressureLevel::kNormal;
#if defined(__linux__) && !defined(__EMSCRIPTEN__)
        {
            std::lock_guard<std::mutex> lk(poll_tracker_mu_);
            lvl = linux_tracker_.update(
                machine_budget_detail::read_small_file("/proc/pressure/memory"),
                machine_budget_detail::read_small_file(pressure_detail::linux_cgroup_memory_events_path()));
        }
#elif defined(_WIN32) && !defined(__EMSCRIPTEN__)
        {
            std::lock_guard<std::mutex> lk(poll_tracker_mu_);
            int low_state = 0;
            if (win_low_mem_handle_ && QueryMemoryResourceNotification(win_low_mem_handle_, &low_state)) {
                lvl = win_tracker_.update(low_state != 0);
            } else {
                lvl = win_tracker_.update(false);
            }
        }
#else
        lvl = current_memory_pressure_level();
#endif
        const int prev = state_->level.exchange(static_cast<int>(lvl), std::memory_order_acq_rel);
        if (prev != static_cast<int>(lvl)) state_->invoke_callbacks(lvl);
        return current_level();
    }

    // Updates stored level and fires registered callbacks synchronously so
    // unit tests can deterministically drive warning and critical reactions.
    void notify_for_test(MemoryPressureLevel level) {
        state_->level.store(static_cast<int>(level), std::memory_order_release);
        state_->invoke_callbacks(level);
    }

private:
    struct SharedState {
        std::atomic<int> level{static_cast<int>(MemoryPressureLevel::kNormal)};
        std::atomic<bool> alive{true};
        std::mutex mu;
        uint64_t next_id = 1;
        std::vector<std::pair<uint64_t, Callback>> callbacks;

#if defined(__APPLE__) && !defined(__EMSCRIPTEN__)
        std::mutex cancel_mu;
        std::condition_variable cancel_cv;
        bool cancelled = false;
        std::mutex dispatch_tid_mu;
        std::thread::id active_dispatch_thread{};
#endif

        void invoke_callbacks(MemoryPressureLevel lvl) {
            std::vector<Callback> copy;
            {
                std::lock_guard<std::mutex> lk(mu);
                copy.reserve(callbacks.size());
                for (const auto& entry : callbacks) copy.push_back(entry.second);
            }
            for (const Callback& cb : copy) {
                if (cb) cb(lvl);
            }
        }
    };

#if defined(__APPLE__) && !defined(__EMSCRIPTEN__)
    struct MacDispatchContext {
        std::shared_ptr<SharedState> state;
        void* source = nullptr;
    };

    static dispatch_source_t mac_borrow_source(void* raw) {
#if defined(__OBJC__) && __has_feature(objc_arc)
        return (__bridge dispatch_source_t)raw;
#else
        return static_cast<dispatch_source_t>(raw);
#endif
    }

    static void mac_event_handler(void* raw_ctx) {
        auto* ctx = static_cast<MacDispatchContext*>(raw_ctx);
        if (!ctx || !ctx->state || !ctx->source) return;
        std::shared_ptr<SharedState> st = ctx->state;
        if (!st->alive.load(std::memory_order_acquire)) return;

        const unsigned long flags = dispatch_source_get_data(mac_borrow_source(ctx->source));
        MemoryPressureLevel lvl = MemoryPressureLevel::kNormal;
        if (flags & DISPATCH_MEMORYPRESSURE_CRITICAL) {
            lvl = MemoryPressureLevel::kCritical;
        } else if (flags & DISPATCH_MEMORYPRESSURE_WARN) {
            lvl = MemoryPressureLevel::kWarning;
        }

        struct ThreadGuard {
            SharedState* s;
            explicit ThreadGuard(SharedState* p) : s(p) {
                std::lock_guard<std::mutex> lk(s->dispatch_tid_mu);
                s->active_dispatch_thread = std::this_thread::get_id();
            }
            ~ThreadGuard() {
                std::lock_guard<std::mutex> lk(s->dispatch_tid_mu);
                s->active_dispatch_thread = std::thread::id{};
            }
        } guard(st.get());

        st->level.store(static_cast<int>(lvl), std::memory_order_release);
        if (st->alive.load(std::memory_order_acquire)) st->invoke_callbacks(lvl);
    }

    static void mac_cancel_handler(void* raw_ctx) {
        std::unique_ptr<MacDispatchContext> ctx(static_cast<MacDispatchContext*>(raw_ctx));
        if (ctx && ctx->state) {
            {
                std::lock_guard<std::mutex> lk(ctx->state->cancel_mu);
                ctx->state->cancelled = true;
            }
            ctx->state->cancel_cv.notify_all();
        }
    }

    void start_mac_source() {
        dispatch_queue_t q = dispatch_get_global_queue(QOS_CLASS_UTILITY, 0);
        dispatch_source_t src = dispatch_source_create(
            DISPATCH_SOURCE_TYPE_MEMORYPRESSURE, 0,
            DISPATCH_MEMORYPRESSURE_NORMAL | DISPATCH_MEMORYPRESSURE_WARN | DISPATCH_MEMORYPRESSURE_CRITICAL,
            q);
        if (!src) return;
#if defined(__OBJC__) && __has_feature(objc_arc)
        dispatch_source_ = (__bridge_retained void*)src;
#else
        dispatch_source_ = static_cast<void*>(src);
#endif
        auto* ctx = new MacDispatchContext{state_, dispatch_source_};
        dispatch_set_context(src, ctx);
        dispatch_source_set_event_handler_f(src, &mac_event_handler);
        dispatch_source_set_cancel_handler_f(src, &mac_cancel_handler);
        dispatch_resume(src);
    }

    void stop_mac_source() {
        if (!dispatch_source_) return;
        dispatch_source_cancel(mac_borrow_source(dispatch_source_));
        bool on_dispatch_thread = false;
        {
            std::lock_guard<std::mutex> lk(state_->dispatch_tid_mu);
            on_dispatch_thread = (state_->active_dispatch_thread == std::this_thread::get_id());
        }
        if (!on_dispatch_thread) {
            std::unique_lock<std::mutex> lk(state_->cancel_mu);
            state_->cancel_cv.wait(lk, [&] { return state_->cancelled; });
        }
        void* raw = dispatch_source_;
        dispatch_source_ = nullptr;
#if defined(__OBJC__) && __has_feature(objc_arc)
        (void)(__bridge_transfer dispatch_source_t)raw;
#else
        dispatch_release(static_cast<dispatch_source_t>(raw));
#endif
    }

    void* dispatch_source_ = nullptr;
#elif (defined(__linux__) || defined(_WIN32)) && !defined(__EMSCRIPTEN__)
    void start_poller() {
        poll_thread_ = std::thread([this] {
            std::unique_lock<std::mutex> lk(stop_mu_);
            while (!stop_flag_) {
                if (stop_cv_.wait_for(lk, std::chrono::milliseconds(500), [&] { return stop_flag_; })) {
                    break;
                }
                lk.unlock();
                if (state_->alive.load(std::memory_order_acquire)) sample();
                lk.lock();
            }
        });
    }

#if defined(__linux__)
    void start_linux_poller() {
        // Seed baseline counters before spawning the background poller.
        {
            std::lock_guard<std::mutex> lk(poll_tracker_mu_);
            const MemoryPressureLevel lvl = linux_tracker_.update(
                machine_budget_detail::read_small_file("/proc/pressure/memory"),
                machine_budget_detail::read_small_file(pressure_detail::linux_cgroup_memory_events_path()));
            state_->level.store(static_cast<int>(lvl), std::memory_order_release);
        }
        start_poller();
    }
    LinuxPressureTracker linux_tracker_;
#endif

#if defined(_WIN32)
    void start_windows_poller() {
        win_low_mem_handle_ = pressure_detail::win_create_low_memory_notification();
        if (win_low_mem_handle_) {
            int low_state = 0;
            if (QueryMemoryResourceNotification(win_low_mem_handle_, &low_state)) {
                std::lock_guard<std::mutex> lk(poll_tracker_mu_);
                const MemoryPressureLevel lvl = win_tracker_.update(low_state != 0);
                state_->level.store(static_cast<int>(lvl), std::memory_order_release);
            }
            start_poller();
        }
    }
    void* win_low_mem_handle_ = nullptr;
    WindowsPressureTracker win_tracker_;
#endif

    void stop_poller() {
        {
            std::lock_guard<std::mutex> lk(stop_mu_);
            stop_flag_ = true;
        }
        stop_cv_.notify_all();
        if (poll_thread_.joinable()) poll_thread_.join();
#if defined(_WIN32)
        if (win_low_mem_handle_) {
            CloseHandle(win_low_mem_handle_);
            win_low_mem_handle_ = nullptr;
        }
#endif
    }

    std::mutex poll_tracker_mu_;
    std::mutex stop_mu_;
    std::condition_variable stop_cv_;
    bool stop_flag_ = false;
    std::thread poll_thread_;
#endif

    std::shared_ptr<SharedState> state_;
};

}  // namespace caliper_host
