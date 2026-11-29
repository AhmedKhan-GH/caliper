// Tests for caliper_host::ProgressWatchdog and duration/env helpers in
// src/host/progress_watchdog.h.
#include <doctest/doctest.h>

#include <caliper/live_net.h>

#include "progress_watchdog.h"

#include <atomic>
#include <climits>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <string>
#include <thread>
#include <vector>

#ifdef _WIN32
#define setenv(k, v, overwrite) _putenv_s(k, v)
#define unsetenv(k) _putenv_s(k, "")
#endif

using namespace caliper_host;

namespace {

constexpr int64_t kMs = 1000000LL;

struct ScopedEnv {
    std::string key;
    bool had_old = false;
    std::string old_val;

    ScopedEnv(const char* name, const char* value) : key(name) {
        if (const char* cur = std::getenv(name)) {
            had_old = true;
            old_val = cur;
        }
        if (value) setenv(key.c_str(), value, 1);
        else unsetenv(key.c_str());
    }
    ~ScopedEnv() {
        if (had_old) setenv(key.c_str(), old_val.c_str(), 1);
        else unsetenv(key.c_str());
    }
};

}  // namespace

TEST_CASE("progress_watchdog: protocol-sourced constants match Wire Protocol v3") {
    CHECK(kProtocolHeartbeatMs == 10000);
    CHECK(kProtocolHeartbeatMs == static_cast<int64_t>(CALIPER_NET_PING_INTERVAL_MS));
    CHECK(kDefaultSilenceMs == 3 * kProtocolHeartbeatMs);
    CHECK(kDefaultSilenceMs == 30000);
    CHECK(kDefaultSilenceMs == static_cast<int64_t>(CALIPER_NET_IDLE_TIMEOUT_MS));
}

TEST_CASE("progress_watchdog: parse_duration_ms accepts valid durations and rejects invalid ones") {
    int64_t out = 0;

    // Plain integer milliseconds.
    CHECK(parse_duration_ms("1", &out));
    CHECK(out == 1);
    CHECK(parse_duration_ms("500", &out));
    CHECK(out == 500);
    CHECK(parse_duration_ms("30000", &out));
    CHECK(out == 30000);
    CHECK(parse_duration_ms("  45000 \n", &out));
    CHECK(out == 45000);
    CHECK(parse_duration_ms("9223372036854775807", &out));
    CHECK(out == std::numeric_limits<int64_t>::max());

    // Unit suffixes ms, s, m (case-insensitive, optional whitespace, decimals).
    CHECK(parse_duration_ms("250ms", &out));
    CHECK(out == 250);
    CHECK(parse_duration_ms("250 MS", &out));
    CHECK(out == 250);
    CHECK(parse_duration_ms("1.5ms", &out));
    CHECK(out == 2);
    CHECK(parse_duration_ms("30s", &out));
    CHECK(out == 30000);
    CHECK(parse_duration_ms(" 30 S ", &out));
    CHECK(out == 30000);
    CHECK(parse_duration_ms("1.5s", &out));
    CHECK(out == 1500);
    CHECK(parse_duration_ms("0.25 s", &out));
    CHECK(out == 250);
    CHECK(parse_duration_ms("1.15s", &out));
    CHECK(out == 1150);
    CHECK(parse_duration_ms("0.001s", &out));
    CHECK(out == 1);
    CHECK(parse_duration_ms("2m", &out));
    CHECK(out == 120000);
    CHECK(parse_duration_ms("1.5 M", &out));
    CHECK(out == 90000);
    CHECK(parse_duration_ms("0.5m", &out));
    CHECK(out == 30000);
    CHECK(parse_duration_ms("9223372036854775.807s", &out));
    CHECK(out == std::numeric_limits<int64_t>::max());

    // Null output pointer is allowed.
    CHECK(parse_duration_ms("10s", nullptr));

    // Reject null, empty, <= 0, NaN/Inf, unknown units, trailing garbage, overflow.
    const char* bad[] = {
        nullptr,
        "",
        "   ",
        "0",
        "0ms",
        "0s",
        "0m",
        "0.0s",
        "0.0001s",
        "-1",
        "-30s",
        "+30s",
        "nan",
        "NaN",
        "inf",
        "Inf",
        "-inf",
        "infinity",
        "NaNs",
        "infs",
        "1.5",
        "1.s",
        ".5s",
        "1..5s",
        "ms",
        "s",
        "m",
        "10h",
        "10sec",
        "10s extra",
        "10 s!",
        "1e3s",
        "9223372036854775808",
        "999999999999999999999999",
        "9223372036854776s",
        "9223372036854775.808s",
        "9223372036854775807.5ms",
        "153722867280913m",
    };
    for (const char* s : bad) {
        CAPTURE(s ? s : "<null>");
        out = 7777;
        CHECK_FALSE(parse_duration_ms(s, &out));
        CHECK(out == 7777);
    }
}

TEST_CASE("progress_watchdog: resolve_silence_ms and CALIPER_*_SILENCE_MS overrides") {
    ScopedEnv clear_global("CALIPER_WATCHDOG_SILENCE_MS", nullptr);
    ScopedEnv clear_acp("CALIPER_ACP_SILENCE_MS", nullptr);
    ScopedEnv clear_mcp("CALIPER_MCP_SILENCE_MS", nullptr);
    ScopedEnv clear_query("CALIPER_QUERY_SILENCE_MS", nullptr);
    ScopedEnv clear_probe("CALIPER_PROBE_SILENCE_MS", nullptr);

    // Defaults when unset.
    CHECK(acp_silence_ms() == kDefaultSilenceMs);
    CHECK(mcp_silence_ms() == kDefaultSilenceMs);
    CHECK(query_silence_ms() == kDefaultSilenceMs);
    CHECK(probe_silence_ms() == kDefaultSilenceMs);
    CHECK(resolve_silence_ms(nullptr, 12345) == 12345);
    CHECK(resolve_silence_ms("", 12345) == 12345);

    // Global override applies when subsystem env var is unset.
    {
        ScopedEnv global("CALIPER_WATCHDOG_SILENCE_MS", "45s");
        CHECK(acp_silence_ms() == 45000);
        CHECK(mcp_silence_ms() == 45000);
        CHECK(query_silence_ms() == 45000);
        CHECK(probe_silence_ms() == 45000);
        CHECK(resolve_silence_ms(nullptr, 12345) == 45000);

        // Subsystem-specific override takes precedence over global override.
        {
            ScopedEnv acp("CALIPER_ACP_SILENCE_MS", "1.5m");
            ScopedEnv mcp("CALIPER_MCP_SILENCE_MS", "2500ms");
            ScopedEnv query("CALIPER_QUERY_SILENCE_MS", "12000");
            ScopedEnv probe("CALIPER_PROBE_SILENCE_MS", "5.5s");
            CHECK(acp_silence_ms() == 90000);
            CHECK(mcp_silence_ms() == 2500);
            CHECK(query_silence_ms() == 12000);
            CHECK(probe_silence_ms() == 5500);
        }

        // Malformed subsystem override logs warning and falls back to valid global.
        {
            ScopedEnv bad_acp("CALIPER_ACP_SILENCE_MS", "not-a-duration");
            CHECK(acp_silence_ms() == 45000);
        }

        // Empty subsystem env var is treated as unset and falls back to global.
        {
            ScopedEnv empty_acp("CALIPER_ACP_SILENCE_MS", "");
            CHECK(acp_silence_ms() == 45000);
        }
    }

    // Malformed global override falls back to default_ms.
    {
        ScopedEnv bad_global("CALIPER_WATCHDOG_SILENCE_MS", "-10s");
        CHECK(acp_silence_ms() == kDefaultSilenceMs);
        CHECK(resolve_silence_ms("CALIPER_ACP_SILENCE_MS", 7500) == 7500);
    }
}

TEST_CASE("progress_watchdog: clamp_silence_int_ms clamps to [1, INT_MAX]") {
    CHECK(clamp_silence_int_ms(-100) == 1);
    CHECK(clamp_silence_int_ms(0) == 1);
    CHECK(clamp_silence_int_ms(1) == 1);
    CHECK(clamp_silence_int_ms(30000) == 30000);
    CHECK(clamp_silence_int_ms(INT_MAX) == INT_MAX);
    CHECK(clamp_silence_int_ms(static_cast<int64_t>(INT_MAX) + 1) == INT_MAX);
    CHECK(clamp_silence_int_ms(std::numeric_limits<int64_t>::max()) == INT_MAX);
}

TEST_CASE("progress_watchdog: injected clock tracks repeated progress and silence expiration") {
    int64_t fake_now = 1000 * kMs;
    auto clock = [&]() -> int64_t { return fake_now; };

    ProgressWatchdog wd(1000, clock);
    CHECK(wd.enabled());
    CHECK(wd.silence_ms() == 1000);
    CHECK(wd.elapsed_ms() == 0);
    CHECK(wd.remaining_ms() == 1000);
    CHECK_FALSE(wd.expired());
    CHECK(wd.progress_events() == 0);
    CHECK(wd.total_units() == 0);

    // Repeated touches every 600 ms keep the watchdog alive well past its 1000 ms window.
    for (int i = 0; i < 20; ++i) {
        fake_now += 600 * kMs;
        CHECK_FALSE(wd.expired());
        CHECK(wd.elapsed_ms() == 600);
        CHECK(wd.remaining_ms() == 400);
        wd.touch(static_cast<uint64_t>(i + 1));
        CHECK(wd.elapsed_ms() == 0);
        CHECK(wd.remaining_ms() == 1000);
    }
    CHECK(wd.progress_events() == 20);
    CHECK(wd.total_units() == 210);
    CHECK_FALSE(wd.expired());

    // One nanosecond before expiry: still not expired, remaining_ms() >= 1.
    fake_now += 1000 * kMs - 1;
    CHECK_FALSE(wd.expired());
    CHECK(wd.elapsed_ms() == 999);
    CHECK(wd.remaining_ms() == 1);

    // Exact boundary: expired, remaining_ms() == 0.
    fake_now += 1;
    CHECK(wd.expired());
    CHECK(wd.elapsed_ms() == 1000);
    CHECK(wd.remaining_ms() == 0);

    // Touching after expiry clears expiry and restarts the silence window.
    fake_now += 500 * kMs;
    CHECK(wd.expired());
    wd.touch(42);
    CHECK_FALSE(wd.expired());
    CHECK(wd.elapsed_ms() == 0);
    CHECK(wd.remaining_ms() == 1000);
    CHECK(wd.progress_events() == 21);
    CHECK(wd.total_units() == 252);

    // reset() updates silence_ms and refreshes last progress timestamp.
    fake_now += 900 * kMs;
    wd.reset(250);
    CHECK(wd.enabled());
    CHECK(wd.silence_ms() == 250);
    CHECK(wd.elapsed_ms() == 0);
    CHECK(wd.remaining_ms() == 250);
    CHECK_FALSE(wd.expired());

    fake_now += 250 * kMs;
    CHECK(wd.expired());
    CHECK(wd.remaining_ms() == 0);
}

TEST_CASE("progress_watchdog: non-positive silence_ms disables expiry and huge values do not overflow") {
    int64_t fake_now = 0;
    auto clock = [&]() -> int64_t { return fake_now; };

    ProgressWatchdog zero_wd(0, clock);
    CHECK_FALSE(zero_wd.enabled());
    CHECK(zero_wd.silence_ms() == 0);
    CHECK(zero_wd.remaining_ms() == -1);
    CHECK_FALSE(zero_wd.expired());
    fake_now += 1000000LL * kMs;
    CHECK_FALSE(zero_wd.expired());
    CHECK(zero_wd.remaining_ms() == -1);

    ProgressWatchdog neg_wd(-500, clock);
    CHECK_FALSE(neg_wd.enabled());
    CHECK(neg_wd.remaining_ms() == -1);
    CHECK_FALSE(neg_wd.expired());

    // Disabling an active watchdog via reset(0).
    ProgressWatchdog active_wd(100, clock);
    fake_now += 200 * kMs;
    CHECK(active_wd.expired());
    active_wd.reset(0);
    CHECK_FALSE(active_wd.enabled());
    CHECK_FALSE(active_wd.expired());
    CHECK(active_wd.remaining_ms() == -1);

    // Large silence_ms near INT64_MAX does not overflow ns multiplication.
    ProgressWatchdog huge_wd(std::numeric_limits<int64_t>::max(), clock);
    CHECK(huge_wd.enabled());
    fake_now += 5000 * kMs;
    CHECK_FALSE(huge_wd.expired());
    CHECK(huge_wd.remaining_ms() == std::numeric_limits<int64_t>::max() - 5000);
}

TEST_CASE("progress_watchdog: concurrent touch and inspection are thread-safe") {
    ProgressWatchdog wd(5000);  // real steady_clock_ns
    constexpr int kWriters = 4;
    constexpr int kTouchesPerWriter = 5000;
    std::atomic<bool> stop_readers{false};

    std::vector<std::thread> readers;
    for (int r = 0; r < 2; ++r) {
        readers.emplace_back([&] {
            while (!stop_readers.load(std::memory_order_acquire)) {
                CHECK(wd.enabled());
                CHECK(wd.elapsed_ms() >= 0);
                CHECK(wd.remaining_ms() >= 0);
                (void)wd.expired();
            }
        });
    }

    std::vector<std::thread> writers;
    for (int w = 0; w < kWriters; ++w) {
        writers.emplace_back([&, w] {
            const uint64_t unit = static_cast<uint64_t>(w + 1);
            for (int i = 0; i < kTouchesPerWriter; ++i) {
                wd.touch(unit);
            }
        });
    }
    for (auto& t : writers) t.join();
    stop_readers.store(true, std::memory_order_release);
    for (auto& t : readers) t.join();

    CHECK(wd.progress_events() == static_cast<uint64_t>(kWriters * kTouchesPerWriter));
    // Sum of unit weights 1+2+3+4 = 10 per iteration.
    CHECK(wd.total_units() == static_cast<uint64_t>(10 * kTouchesPerWriter));
    CHECK_FALSE(wd.expired());
}
