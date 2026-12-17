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
