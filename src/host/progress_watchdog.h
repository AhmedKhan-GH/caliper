#pragma once
// progress_watchdog.h: silence-based progress watchdogs for host and builder
// operations, replacing fixed wall-clock deadlines with liveness checks.
//
// Long-running work that continues to make forward progress (streaming bytes,
// tokens, chunks, rows, stderr output, or heartbeats) stays alive indefinitely;
// work that goes completely silent expires after the configured silence window.
//
// Default silence window (30 s) is derived from Caliper Net wire protocol v3
// (include/caliper/live_net.h, docs/reference/wire-protocol.md):
//   - kProtocolHeartbeatMs = 10000 (CALIPER_NET_PING_INTERVAL_MS: 10 s heartbeat)
//   - kDefaultSilenceMs    = 3 * kProtocolHeartbeatMs = 30000
//                            (CALIPER_NET_IDLE_TIMEOUT_MS: 3 missed heartbeats)
//
// Header-only C++17, zero background threads, zero link dependencies.
#include "env_gen.h"

#include <atomic>
#include <cctype>
#include <chrono>
#include <climits>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <utility>

namespace caliper_host {

// Wire Protocol v3 heartbeat period (CALIPER_NET_PING_INTERVAL_MS = 10000 ms).
inline constexpr int64_t kProtocolHeartbeatMs = 10000;

// Default silence limit: 3 missed protocol heartbeat periods
// (CALIPER_NET_IDLE_TIMEOUT_MS = 30000 ms).
inline constexpr int64_t kDefaultSilenceMs = 3 * kProtocolHeartbeatMs;

// Monotonic steady-clock timestamp in nanoseconds.
inline int64_t steady_clock_ns() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
               std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

// Parses a positive duration string into milliseconds:
//   - plain positive integer milliseconds (e.g. "30000", "500")
//   - positive integer or decimal number with case-insensitive unit suffix
//     `ms`, `s`, or `m`, with optional horizontal whitespace (e.g. "30s",
//     "1.5s", "2m", "250ms", " 30 s ").
// Rejects null, empty, <= 0, NaN/Inf, unknown units, trailing garbage, or
// int64_t overflow. Leaves *out_ms unchanged on failure.
inline bool parse_duration_ms(const char* text, int64_t* out_ms) {
    if (!text) return false;
    const char* p = text;
    while (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n') ++p;
    if (*p < '0' || *p > '9') return false;

    constexpr uint64_t kMaxI64 = static_cast<uint64_t>(std::numeric_limits<int64_t>::max());
    uint64_t int_part = 0;
    while (*p >= '0' && *p <= '9') {
        const uint64_t digit = static_cast<uint64_t>(*p - '0');
        if (int_part > (kMaxI64 - digit) / 10ull) return false;
        int_part = int_part * 10ull + digit;
        ++p;
    }

    bool has_dot = false;
    constexpr uint64_t kFracScale = 1000000000ull;  // 10^9 fractional precision
    uint64_t frac_num = 0;
    uint64_t frac_div = kFracScale;
    if (*p == '.') {
        has_dot = true;
        ++p;
        if (*p < '0' || *p > '9') return false;
        while (*p >= '0' && *p <= '9') {
            if (frac_div > 1ull) {
                frac_div /= 10ull;
                frac_num += static_cast<uint64_t>(*p - '0') * frac_div;
            }
            ++p;
        }
    }

    while (*p == ' ' || *p == '\t') ++p;

    char unit[8] = {};
    std::size_t ulen = 0;
    while ((*p >= 'a' && *p <= 'z') || (*p >= 'A' && *p <= 'Z')) {
        if (ulen + 1 >= sizeof(unit)) return false;
        unit[ulen++] = static_cast<char>(std::tolower(static_cast<unsigned char>(*p)));
        ++p;
    }
    unit[ulen] = '\0';

    while (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n') ++p;
    if (*p != '\0') return false;

    uint64_t mult = 1ull;
    if (ulen == 0) {
        if (has_dot) return false;  // plain form requires integer milliseconds
        mult = 1ull;
    } else if (std::strcmp(unit, "ms") == 0) {
        mult = 1ull;
    } else if (std::strcmp(unit, "s") == 0) {
        mult = 1000ull;
    } else if (std::strcmp(unit, "m") == 0) {
        mult = 60000ull;
    } else {
        return false;
    }

    if (int_part > kMaxI64 / mult) return false;
    const uint64_t base_ms = int_part * mult;
    const uint64_t frac_ms = has_dot ? ((frac_num * mult + (kFracScale / 2ull)) / kFracScale) : 0ull;
    if (frac_ms > kMaxI64 - base_ms) return false;
    const uint64_t total_ms = base_ms + frac_ms;
    if (total_ms == 0ull) return false;

    if (out_ms) *out_ms = static_cast<int64_t>(total_ms);
    return true;
}

// Resolves a silence window in milliseconds: checks `env_var` first (when
// non-null and non-empty), then `CALIPER_WATCHDOG_SILENCE_MS`, then falls back
// to `default_ms`. Logs a one-line warning to stderr on a malformed value.
inline int64_t resolve_silence_ms(const char* env_var, int64_t default_ms = kDefaultSilenceMs) {
    constexpr const char* kGlobalVar = caliper_env::kWatchdogSilenceMs;
    auto try_env = [](const char* name, int64_t* out) -> bool {
        if (!name || !*name) return false;
        const char* v = std::getenv(name);
        if (!v || !*v) return false;
        if (parse_duration_ms(v, out)) return true;
        std::fprintf(stderr,
                     "[watchdog] ignoring %s=\"%s\" "
                     "(want positive duration, e.g. \"30s\" or \"30000\"); falling back\n",
                     name, v);
        return false;
    };

    int64_t parsed = 0;
    if (env_var && *env_var) {
        if (try_env(env_var, &parsed)) return parsed;
    }
    if (!env_var || std::strcmp(env_var, kGlobalVar) != 0) {
        if (try_env(kGlobalVar, &parsed)) return parsed;
    }
    return default_ms;
}

inline int64_t acp_silence_ms() { return resolve_silence_ms(caliper_env::kAcpSilenceMs, kDefaultSilenceMs); }
inline int64_t mcp_silence_ms() { return resolve_silence_ms(caliper_env::kMcpSilenceMs, kDefaultSilenceMs); }
inline int64_t query_silence_ms() { return resolve_silence_ms(caliper_env::kQuerySilenceMs, kDefaultSilenceMs); }
inline int64_t probe_silence_ms() { return resolve_silence_ms(caliper_env::kProbeSilenceMs, kDefaultSilenceMs); }

// Clamps a millisecond silence duration to `[1, INT_MAX]` for APIs taking `int`.
inline int clamp_silence_int_ms(int64_t ms) {
    if (ms <= 1) return 1;
    constexpr int64_t kMaxInt = static_cast<int64_t>(INT_MAX);
    if (ms >= kMaxInt) return INT_MAX;
    return static_cast<int>(ms);
}

// Lock-free, thread-safe silence watchdog with no background thread.
// Call `touch()` whenever forward progress occurs (bytes, tokens, chunks, rows,
// or heartbeats); `expired()` returns true only after `silence_ms` elapses
// without progress. A non-positive `silence_ms` disables expiry.
class ProgressWatchdog {
public:
    using ClockFn = std::function<int64_t()>;

    explicit ProgressWatchdog(int64_t silence_ms = kDefaultSilenceMs, ClockFn clock = steady_clock_ns)
        : clock_(clock ? std::move(clock) : ClockFn(steady_clock_ns)),
          silence_ms_(silence_ms),
          last_progress_ns_(now_ns()) {}

    ProgressWatchdog(const ProgressWatchdog&) = delete;
    ProgressWatchdog& operator=(const ProgressWatchdog&) = delete;

    // Records forward progress, atomically advancing `last_progress_ns_` to at
    // least `now_ns()`, adding `units` to `total_units_`, and incrementing
    // `progress_events_`.
    void touch(uint64_t units = 1) {
        const int64_t ts = now_ns();
        int64_t cur = last_progress_ns_.load(std::memory_order_relaxed);
        while (cur < ts && !last_progress_ns_.compare_exchange_weak(
                               cur, ts, std::memory_order_release, std::memory_order_relaxed)) {
        }
        total_units_.fetch_add(units, std::memory_order_relaxed);
        progress_events_.fetch_add(1, std::memory_order_relaxed);
    }

    // Updates `silence_ms_` and refreshes `last_progress_ns_` to `now_ns()`.
    void reset(int64_t silence_ms) {
        last_progress_ns_.store(now_ns(), std::memory_order_release);
        silence_ms_.store(silence_ms, std::memory_order_release);
    }

    bool enabled() const { return silence_ms() > 0; }

    int64_t silence_ms() const { return silence_ms_.load(std::memory_order_acquire); }

    // Milliseconds since last progress, clamped >= 0.
    int64_t elapsed_ms() const {
        const int64_t last = last_progress_ns_.load(std::memory_order_acquire);
        const int64_t now = now_ns();
        if (now <= last) return 0;
        return (now - last) / kNsPerMs;
    }

    // Remaining milliseconds until expiry: -1 when disabled, 0 when expired,
    // otherwise >= 1.
    int64_t remaining_ms() const {
        const int64_t limit_ms = silence_ms_.load(std::memory_order_acquire);
        if (limit_ms <= 0) return -1;
        const int64_t last = last_progress_ns_.load(std::memory_order_acquire);
        const int64_t now = now_ns();
        const int64_t delta_ns = now > last ? (now - last) : 0;
        if (limit_ms > std::numeric_limits<int64_t>::max() / kNsPerMs) {
            const int64_t delta_ms = delta_ns / kNsPerMs;
            if (delta_ms >= limit_ms) return 0;
            return limit_ms - delta_ms;
        }
        const int64_t limit_ns = limit_ms * kNsPerMs;
        if (delta_ns >= limit_ns) return 0;
        const int64_t rem_ns = limit_ns - delta_ns;
        return (rem_ns - 1) / kNsPerMs + 1;
    }

    bool expired() const {
        const int64_t limit_ms = silence_ms_.load(std::memory_order_acquire);
        if (limit_ms <= 0) return false;
        const int64_t last = last_progress_ns_.load(std::memory_order_acquire);
        const int64_t now = now_ns();
        if (now <= last) return false;
        const int64_t delta_ns = now - last;
        if (limit_ms > std::numeric_limits<int64_t>::max() / kNsPerMs) {
            return (delta_ns / kNsPerMs) >= limit_ms;
        }
        return delta_ns >= limit_ms * kNsPerMs;
    }

    uint64_t progress_events() const { return progress_events_.load(std::memory_order_relaxed); }
    uint64_t total_units() const { return total_units_.load(std::memory_order_relaxed); }

private:
    static constexpr int64_t kNsPerMs = 1000000LL;

    int64_t now_ns() const { return clock_(); }

    ClockFn clock_;
    std::atomic<int64_t> silence_ms_{kDefaultSilenceMs};
    std::atomic<int64_t> last_progress_ns_{0};
    std::atomic<uint64_t> progress_events_{0};
    std::atomic<uint64_t> total_units_{0};
};

}  // namespace caliper_host
