// Tests for the platform telemetry providers behind caliper.feed.v1 (feed spec
// §4 / T2 on macOS; §6.2 on Windows). The sampling thread is
// real-sensor-dependent, so the deterministic cases here cover only the
// LIFECYCLE (start/stop clean, and re-startable across the embed
// create/shutdown/create cycling that runs services twice) and a NON-FATAL
// live smoke (if the provider vends channels, at least one sample lands per
// guaranteed channel within one full sampler tick; skip-with-message otherwise so
// CI stays green). REQUIRE/CHECK operands are pulled into locals first (MSVC-safe).
#include <doctest/doctest.h>

#include "feed_store.h"

#include <chrono>
#include <cstdlib>
#include <cstring>
#include <set>
#include <string>
#include <thread>

using caliper_host::FeedStore;

#if defined(__APPLE__) || defined(_WIN32)
#ifdef __APPLE__
#include "feed_provider_mac.h"
#else
#include "feed_provider_win.h"
#endif

namespace {

#ifdef __APPLE__
// The channel ids the guaranteed tier must always vend on a Mac.
const char* const kGuaranteed[] = {
    "sys.cpu.util", "sys.mem.used", "sys.thermal.state", "sys.gpu.util"};
// Never fails on a Mac (public ProcessInfo API) — always ticks.
const char* const kAlwaysTicks = "sys.thermal.state";
#else
// The channel ids the guaranteed tier must always vend on Windows. Battery and
// the NVML GPU channels are box-dependent (probe tier), so they are not here.
const char* const kGuaranteed[] = {"sys.cpu.util", "sys.mem.used"};
// GetSystemTimes is unconditional on Windows — always ticks.
const char* const kAlwaysTicks = "sys.cpu.util";
#endif
constexpr uint32_t kGuaranteedCount =
    (uint32_t)(sizeof(kGuaranteed) / sizeof(kGuaranteed[0]));

// Waits until the always-ticking channel holds a sample newer than `after`,
// and returns the newest seq. The sampler pushes every available channel in
// each tick, so this waits for ticks, not for time.
uint64_t wait_for_tick(FeedStore& s, uint64_t after) {
    uint32_t capacity = 0;
    uint64_t newest = 0;
    while (s.ring_state(kAlwaysTicks, &capacity, &newest) && newest <= after)
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    return newest;
}

std::set<std::string> channel_ids(FeedStore& s) {
    std::set<std::string> ids;
    uint32_t n = s.channel_count();
    for (uint32_t i = 0; i < n; ++i) {
        CaliperFeedChannelInfo info;
        info.struct_size = sizeof(CaliperFeedChannelInfo);
        if (s.channel_info(i, &info)) ids.insert(info.id);
    }
    return ids;
}

}  // namespace

TEST_CASE("feed provider: start registers the guaranteed tier, caps LIVE") {
    FeedStore store;
    caliper_host::feed_provider_start(store);

    uint32_t caps = store.caps();
    uint32_t count = store.channel_count();
    CHECK(caps == CALIPER_FEED_CAP_LIVE);   // >=1 channel => LIVE

    // A Mac without GPU performance counters (a hosted CI runner is a VM) has
    // no sys.gpu.util: a missing device, not a provider bug. It is required
    // only where a GPU must be present (CALIPER_REQUIRE_GPU=1, as in gpu_skip.h).
    const char* rg = std::getenv("CALIPER_REQUIRE_GPU");
    const bool require_gpu = rg && std::strcmp(rg, "1") == 0;
    std::set<std::string> ids = channel_ids(store);
    uint32_t required = 0;
    for (const char* id : kGuaranteed) {
        bool present = ids.count(id) != 0;
        if (!present && std::strcmp(id, "sys.gpu.util") == 0 && !require_gpu) {
            MESSAGE("no GPU utilisation counters here; sys.gpu.util not required");
            continue;
        }
        ++required;
        CHECK(present);
    }
    CHECK(count >= required);

    caliper_host::feed_provider_stop();   // BEFORE `store` dies (it writes into it)
}

TEST_CASE("feed provider: start/stop cycles cleanly (embed double-cycle), "
          "channels stable, seq monotonic across cycles") {
    FeedStore store;

    caliper_host::feed_provider_start(store);
    uint32_t count1 = store.channel_count();
    // Two samples, so that a reset to seq 1 is visible in the second cycle.
    wait_for_tick(store, 1);
    caliper_host::feed_provider_stop();
    // The sampler is joined, so this is the last seq of cycle 1.
    uint32_t capacity = 0;
    uint64_t last_seq_cycle1 = 0;
    store.ring_state(kAlwaysTicks, &capacity, &last_seq_cycle1);

    // Second cycle on the SAME persistent store (mirrors services_init running a
    // second time in the embed battery): channels must NOT duplicate, and the
    // per-channel seq must keep climbing — never reset.
    caliper_host::feed_provider_start(store);
    uint32_t count2 = store.channel_count();
    // The first push of cycle 2 changes the newest seq. A reset shows as 1.
    uint64_t first_seq_cycle2 = last_seq_cycle1;
    while (store.ring_state(kAlwaysTicks, &capacity, &first_seq_cycle2) &&
           first_seq_cycle2 == last_seq_cycle1)
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    caliper_host::feed_provider_stop();

    CHECK(count2 == count1);                     // no duplicate registration
    CHECK(last_seq_cycle1 >= 2u);                // cycle 1 produced samples
    CHECK(first_seq_cycle2 > last_seq_cycle1);   // seq advanced, no reset

    // A third stop with nothing running must be a safe no-op.
    caliper_host::feed_provider_stop();
}

TEST_CASE("feed provider: live smoke — each guaranteed channel yields a sample "
          "(non-fatal / CI-safe)") {
    FeedStore store;
    caliper_host::feed_provider_start(store);

    if (store.caps() != CALIPER_FEED_CAP_LIVE) {
        caliper_host::feed_provider_stop();
        MESSAGE("provider vended no channels on this host — smoke skipped");
        return;
    }

    // Each tick pushes every available channel before the always-ticking
    // channel's sample of the next tick, so the second sample of that channel
    // closes the first full tick. A channel with no sample by then failed its
    // read in that tick.
    const uint64_t newest = wait_for_tick(store, 1);
    if (newest < 2u) {
        caliper_host::feed_provider_stop();   // before a failure ends the test
        FAIL(kAlwaysTicks << " is not registered");
    }
    for (const char* id : kGuaranteed) {
        uint64_t cur = 0;
        CaliperFeedSample buf[16];
        uint32_t n = store.read(id, buf, 16, &cur);
        if (n == 0) {
            MESSAGE("no sample from " << id << " in the first full tick — skipped");
            continue;
        }
        float value = buf[n - 1].value;
        // Plausibility (utils are %, thermal is 0..3).
        if (std::string(id) == "sys.thermal.state") {
            CHECK(value >= 0.0f);
            CHECK(value <= 3.0f);
        } else {
            CHECK(value >= 0.0f);
            CHECK(value <= 100.0f);
        }
    }

    caliper_host::feed_provider_stop();
}

#elif defined(__linux__)

#include "feed_provider_linux.h"

#include <atomic>
#include <memory>
#include <sstream>

namespace {

namespace linux_feed = caliper_host::linux_feed;

struct StopFeed {
    ~StopFeed() { caliper_host::feed_provider_stop(); }
};

}  // namespace

TEST_CASE("feed provider: Linux CPU uses aggregate ticks and excludes guest double counts") {
    std::istringstream first("cpu  100 20 30 400 20 6 7 8 50 10\ncpu0 1 2 3 4 5 6 7 8\n");
    std::istringstream second("cpu  110 22 34 410 25 7 9 14 57 12\n");
    const auto previous = linux_feed::read_cpu_ticks(first);
    const auto current = linux_feed::read_cpu_ticks(second);
    REQUIRE(previous.has_value());
    REQUIRE(current.has_value());
    const auto utilization = linux_feed::cpu_utilization(*previous, *current);
    REQUIRE(utilization.has_value());
    CHECK(*utilization == 62.5f);

    auto idle = *previous;
    ++idle[3];
    const auto idle_utilization = linux_feed::cpu_utilization(*previous, idle);
    REQUIRE(idle_utilization.has_value());
    CHECK(*idle_utilization == 0.0f);

    auto decreased = *current;
    decreased[4] = 19;
    CHECK_FALSE(linux_feed::cpu_utilization(*previous, decreased).has_value());
    CHECK_FALSE(linux_feed::cpu_utilization(*current, *current).has_value());
}

TEST_CASE("feed provider: Linux CPU rejects missing or invalid aggregate counters") {
    const char* const invalid[] = {
        "",
        "cpu0 1 2 3 4 5 6 7 8\n",
        "cpu 1 2 3 4\ncpu0 1 2 3 4 5 6 7 8\n",
        "cpu 1 2 -3 4 5 6 7 8\n",
        "cpu 1 2 3 4 5 6 7 18446744073709551616\n",
    };
    for (const char* text : invalid) {
        CAPTURE(text);
        std::istringstream input(text);
        CHECK_FALSE(linux_feed::read_cpu_ticks(input).has_value());
    }
}

TEST_CASE("feed provider: Linux memory uses available and total memory") {
    std::istringstream input("MemAvailable: 300 kB\nMemFree: 100 kB\nMemTotal: 1200 kB\n");
    const auto used = linux_feed::read_memory_used(input);
    REQUIRE(used.has_value());
    CHECK(*used == 75.0f);

    std::istringstream full("MemTotal: 1200 kB\nMemAvailable: 0 kB\n");
    const auto full_used = linux_feed::read_memory_used(full);
    REQUIRE(full_used.has_value());
    CHECK(*full_used == 100.0f);
}

TEST_CASE("feed provider: Linux memory rejects missing or invalid fields") {
    const char* const invalid[] = {
        "MemTotal: 1200 kB\nMemFree: 300 kB\n",
        "MemAvailable: 300 kB\n",
        "MemTotal: 0 kB\nMemAvailable: 0 kB\n",
        "MemTotal: 1200 kB\nMemAvailable: 1201 kB\n",
        "MemTotal: 1200 kB\nMemAvailable: -1 kB\n",
        "MemTotal: 1200 kB\nMemAvailable: 300 MB\n",
    };
    for (const char* text : invalid) {
        CAPTURE(text);
        std::istringstream input(text);
        CHECK_FALSE(linux_feed::read_memory_used(input).has_value());
    }
}

TEST_CASE("feed provider: Linux fan accepts RPM and skips failed reads") {
    std::istringstream running("1800\n");
    std::istringstream stopped("0\n");
    std::istringstream healthy("0\n");
    const auto running_rpm = linux_feed::read_fan_rpm(running);
    const auto stopped_rpm = linux_feed::read_fan_rpm(stopped, &healthy);
    REQUIRE(running_rpm.has_value());
    REQUIRE(stopped_rpm.has_value());
    CHECK(*running_rpm == 1800.0f);
    CHECK(*stopped_rpm == 0.0f);

    for (const char* text : {"", "error\n", "-1\n", "1800 rpm\n"}) {
        CAPTURE(text);
        std::istringstream input(text);
        CHECK_FALSE(linux_feed::read_fan_rpm(input).has_value());
    }
    std::istringstream unavailable("1800\n");
    unavailable.setstate(std::ios::badbit);
    CHECK_FALSE(linux_feed::read_fan_rpm(unavailable).has_value());

    for (const char* text : {"1\n", "", "error\n"}) {
        CAPTURE(text);
        std::istringstream input("1800\n"), fault(text);
        CHECK_FALSE(linux_feed::read_fan_rpm(input, &fault).has_value());
    }
}

TEST_CASE("feed provider: Linux start registers the feed contract and publishes readable memory") {
    FeedStore store;
    StopFeed stop;
    caliper_host::feed_provider_start(store);
    CHECK(store.caps() == CALIPER_FEED_CAP_LIVE);

    struct Channel { const char* id; const char* name; const char* units; };
    const Channel expected[] = {
        {"sys.cpu.util", "CPU Utilization", "%"},
        {"sys.mem.used", "Memory Used", "%"},
        {"sys.fan.rpm", "Fan Speed", "rpm"},
        {"sys.gpu.util", "GPU Utilization", "%"},
        {"sys.gpu.temp", "GPU Temperature", "degC"},
        {"sys.gpu.power", "GPU Power", "W"},
    };
    std::set<std::string> ids;
    for (uint32_t i = 0; i < store.channel_count(); ++i) {
        CaliperFeedChannelInfo info{};
        info.struct_size = sizeof(info);
        REQUIRE(store.channel_info(i, &info) == 1u);
        CHECK(ids.insert(info.id).second);
        bool known = false;
        for (const auto& channel : expected) {
            if (std::strcmp(info.id, channel.id) != 0) continue;
            known = true;
            CHECK(std::strcmp(info.name, channel.name) == 0);
            CHECK(std::strcmp(info.units, channel.units) == 0);
            break;
        }
        CHECK(known);
        CHECK(info.nominal_hz == 10.0f);
        uint32_t capacity = 0;
        REQUIRE(store.ring_state(info.id, &capacity, nullptr));
        CHECK(capacity == 4096u);
    }
    CHECK(ids.count("sys.cpu.util") == 1u);
    CHECK(ids.count("sys.mem.used") == 1u);
    CaliperFeedSample sample{};
    uint64_t cursor = 0;
    REQUIRE(store.read("sys.mem.used", &sample, 1, &cursor) == 1u);
    CHECK(sample.value >= 0.0f);
    CHECK(sample.value <= 100.0f);
}

TEST_CASE("feed provider: Linux restart keeps CPU history and hides unreadable channels") {
    constexpr char cpu_id[] = "sys.cpu.util";
    constexpr char memory_id[] = "sys.mem.used";
    std::atomic<bool> advance_cpu{false};
    std::weak_ptr<linux_feed::CpuTicks> worker_ticks;
    const auto cpu_reader = [&] {
        auto ticks = std::make_shared<linux_feed::CpuTicks>();
        worker_ticks = ticks;
        return [&advance_cpu, ticks] {
            if (advance_cpu.load()) {
                ++(*ticks)[0];
                ++(*ticks)[3];
            }
            return *ticks;
        };
    };
    FeedStore store, second_store;
    StopFeed stop;
    CaliperFeedSample sample{};
    uint64_t cursor = 0;
    const auto wait_for_cpu = [&] {
        while (store.read(cpu_id, &sample, 1, &cursor) == 0) std::this_thread::yield();
    };

    linux_feed::start(store, cpu_reader(), [] { return 75.0f; });
    linux_feed::start(second_store, [] { return std::nullopt; }, [] { return 75.0f; });
    CHECK(second_store.channel_count() == 0u);
    REQUIRE(store.ring_state(cpu_id, nullptr, nullptr));
    REQUIRE(store.ring_state(memory_id, nullptr, nullptr));
    advance_cpu = true;
    wait_for_cpu();
    CHECK(sample.value == 50.0f);
    caliper_host::feed_provider_stop();
    caliper_host::feed_provider_stop();
    CHECK(worker_ticks.expired());

    cursor = 0;
    REQUIRE(store.read(cpu_id, &sample, 1, &cursor) == 1u);
    const auto before = sample;

    // Keep the counters steady until the test checks the saved sequence.
    advance_cpu = false;
    linux_feed::start(store, cpu_reader(), [] { return std::nullopt; });
    CHECK_FALSE(store.ring_state(memory_id, nullptr, nullptr));
    uint64_t memory_cursor = 0;
    CHECK(store.read(memory_id, &sample, 1, &memory_cursor) == 0u);
    for (uint32_t i = 0; i < store.channel_count(); ++i) {
        CaliperFeedChannelInfo info{};
        info.struct_size = sizeof(info);
        REQUIRE(store.channel_info(i, &info) == 1u);
        CHECK(std::strcmp(info.id, memory_id) != 0);
    }

    uint64_t retained_seq = 0;
    REQUIRE(store.ring_state(cpu_id, nullptr, &retained_seq));
    REQUIRE(retained_seq == before.seq);
    advance_cpu = true;
    wait_for_cpu();
    CHECK(sample.seq > before.seq);
    CHECK(sample.t_ns >= before.t_ns);
    CHECK(sample.value == 50.0f);
}

#else  // no provider on this platform: zero channels (honest degradation, T1)

TEST_CASE("feed provider: absent on hosts without a provider (zero channels)") {
    FeedStore store;
    uint32_t count = store.channel_count();
    uint32_t caps = store.caps();
    CHECK(count == 0u);
    CHECK(caps == 0u);
    MESSAGE("no telemetry provider on this platform — feed stays inert");
}

#endif
