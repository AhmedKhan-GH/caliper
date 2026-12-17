// Tests for caliper_host::MachineBudget / machine_budget.h and
// caliper_host::MemoryPressureMonitor / memory_pressure.h, plus wiring into
// Hub::shrink_for_pressure() and JobSystem::on_memory_pressure().
#include <doctest/doctest.h>

#include "job_system.h"
#include "machine_budget.h"
#include "memory_pressure.h"
#include "net/hub.h"
#include "net/wire.h"
#include "net/ws.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <future>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#ifdef _WIN32
#define setenv(k, v, overwrite) _putenv_s(k, v)
#define unsetenv(k) _putenv_s(k, "")
#endif

using namespace caliper_host;

namespace {

constexpr uint64_t kKiB = 1ull << 10;
constexpr uint64_t kMiB = 1ull << 20;
constexpr uint64_t kGiB = 1ull << 30;
constexpr uint64_t kTiB = 1ull << 40;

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

struct WaitForJobExit {
    JobSystem& jobs;
    std::future<void> finished;
    uint64_t id = 0;

    ~WaitForJobExit() {
        // A refused job has no worker. A terminal worker has returned from its callback.
        if (jobs.is_running(id)) finished.wait();
    }
};

}  // namespace

TEST_CASE("machine_budget: parse_byte_size parses valid sizes and rejects invalid ones") {
    uint64_t out = 0;

    CHECK(parse_byte_size("1", &out));
    CHECK(out == 1);
    CHECK(parse_byte_size("4096", &out));
    CHECK(out == 4096);
    CHECK(parse_byte_size("  1048576  ", &out));
    CHECK(out == 1048576);
    CHECK(parse_byte_size("512B", &out));
    CHECK(out == 512);
    CHECK(parse_byte_size("512 b", &out));
    CHECK(out == 512);

    // Decimal units (powers of 10^3).
    CHECK(parse_byte_size("2KB", &out));
    CHECK(out == 2000ull);
    CHECK(parse_byte_size("3 mb", &out));
    CHECK(out == 3000000ull);
    CHECK(parse_byte_size("4GB", &out));
    CHECK(out == 4000000000ull);
    CHECK(parse_byte_size("1 TB", &out));
    CHECK(out == 1000000000000ull);

    // Binary units (powers of 2^10), case-insensitive.
    CHECK(parse_byte_size("8KiB", &out));
    CHECK(out == 8 * kKiB);
    CHECK(parse_byte_size("256 mib", &out));
    CHECK(out == 256 * kMiB);
    CHECK(parse_byte_size("2GiB", &out));
    CHECK(out == 2 * kGiB);
    CHECK(parse_byte_size("1 tib", &out));
    CHECK(out == kTiB);

    // Reject null, empty, zero, negative, decimals, unknown units, trailing junk, overflow.
    const char* bad[] = {
        nullptr,
        "",
        "   ",
        "0",
        "0B",
        "0GiB",
        "-1",
        "-64MiB",
        "+64MiB",
        "1.5GiB",
        "64M",
        "64G",
        "1PB",
        "GiB",
        "10GiB extra",
        "10 GiB!",
        "999999999999999999999999999",
        "18446744073709551615KiB",
        "20000000TiB",
    };
    for (const char* s : bad) {
        CAPTURE(s ? s : "<null>");
        out = 12345;
        CHECK_FALSE(parse_byte_size(s, &out));
        CHECK(out == 12345);
    }
}

TEST_CASE("machine_budget: derive_ram_share and resolve_ram_budget scale monotonically with no ceiling") {
    struct RuleRow {
        const char* name;
        BudgetShareRule rule;
        uint64_t expected_floor;
        const char* override_str;
        uint64_t override_bytes;
    };
    const RuleRow rows[] = {
        {"history", kHistoryBudgetRule, 768 * kMiB, "2GiB", 2 * kGiB},
        {"ws_queue", kWsQueueBudgetRule, 512 * kMiB, "1GiB", 1 * kGiB},
        {"hub_queue", kHubQueueBudgetRule, 160 * kMiB, "512MiB", 512 * kMiB},
        {"hub_retained", kHubRetainedBudgetRule, 1 * kGiB, "4GiB", 4 * kGiB},
        {"acp_queue", kAcpQueueBudgetRule, 64 * kMiB, "128MiB", 128 * kMiB},
        {"control_queue", kControlQueueBudgetRule, 16 * kMiB, "32MiB", 32 * kMiB},
    };

    for (const RuleRow& r : rows) {
        CAPTURE(r.name);
        ScopedEnv clear_env(r.rule.env_var, nullptr);

        // Zero RAM (unknown host / Emscripten) -> exact floor.
        CHECK(derive_ram_share(r.rule, 0) == r.expected_floor);
        CHECK(resolve_ram_budget(r.rule, 0) == r.expected_floor);

        // Small machine (8 GiB) -> exact floor for every rule.
        CHECK(derive_ram_share(r.rule, 8 * kGiB) == r.expected_floor);

        // Large machines (64 GiB, 256 GiB, 1 TiB) -> scales strictly monotonically, no artificial ceiling.
        const uint64_t b64 = derive_ram_share(r.rule, 64 * kGiB);
        const uint64_t b256 = derive_ram_share(r.rule, 256 * kGiB);
        const uint64_t b1024 = derive_ram_share(r.rule, 1 * kTiB);
        CHECK(b64 == std::max(r.expected_floor, static_cast<uint64_t>(static_cast<double>(64 * kGiB) * r.rule.share)));
        CHECK(b256 == static_cast<uint64_t>(static_cast<double>(256 * kGiB) * r.rule.share));
        CHECK(b1024 == static_cast<uint64_t>(static_cast<double>(1 * kTiB) * r.rule.share));
        CHECK(b64 >= r.expected_floor);
        CHECK(b256 > b64);
        CHECK(b1024 > b256);

        // Environment override wins.
        {
            ScopedEnv set_env(r.rule.env_var, r.override_str);
            CHECK(resolve_ram_budget(r.rule, 64 * kGiB) == r.override_bytes);
        }
        // Invalid environment value falls back to computed default.
        {
            ScopedEnv bad_env(r.rule.env_var, "not-a-byte-size");
            CHECK(resolve_ram_budget(r.rule, 256 * kGiB) == b256);
        }
    }
}

TEST_CASE("machine_budget: CALIPER_MACHINE_RAM_BYTES and CALIPER_GPU_MEMORY_BYTES overrides") {
    {
        ScopedEnv ram("CALIPER_MACHINE_RAM_BYTES", "128GiB");
        ScopedEnv gpu("CALIPER_GPU_MEMORY_BYTES", "24GiB");
        CHECK(physical_ram_bytes() == 128 * kGiB);
        const MachineMemory m = machine_memory();
        CHECK(m.ram_bytes == 128 * kGiB);
#if defined(__APPLE__) && !defined(__EMSCRIPTEN__)
        CHECK(m.metal_working_set_bytes == 24 * kGiB);
#else
        CHECK(m.cuda_total_bytes == 24 * kGiB);
#endif
        const MachineBudget b = MachineBudget::for_memory(m);
        CHECK(b.history_bytes >= 768 * kMiB);
        CHECK(b.hub_retained_bytes >= 1 * kGiB);
    }
    {
        ScopedEnv bad_ram("CALIPER_MACHINE_RAM_BYTES", "zero");
#if defined(__APPLE__) || defined(__linux__)
        CHECK(physical_ram_bytes() > 0);
#else
        (void)physical_ram_bytes();
#endif
    }
}

TEST_CASE("machine_budget: Linux memory values keep zero apart from no limit") {
    CHECK_FALSE(parse_linux_memory_value("max\n").has_value());
    CHECK_FALSE(parse_linux_memory_value("  max \r\n").has_value());
    CHECK(parse_linux_memory_value("8589934592\n") == 8589934592ull);
    CHECK(parse_linux_memory_value("  1073741824 \r\n") == 1073741824ull);
    CHECK(parse_linux_memory_value("0\n") == 0ull);
    CHECK_FALSE(parse_linux_memory_value("").has_value());
    CHECK_FALSE(parse_linux_memory_value("-4096\n").has_value());
    CHECK_FALSE(parse_linux_memory_value("invalid\n").has_value());
    CHECK_FALSE(parse_linux_memory_value("99999999999999999999999999999\n").has_value());
}

TEST_CASE("machine_budget: a shared CUDA pool has one limit from the RAM capacity") {
    using machine_budget_detail::linux_available_memory_bytes;
    using machine_budget_detail::linux_ram_capacity;
    ScopedEnv no_override("CALIPER_INTERP_MEMORY_BUDGET", nullptr);
    std::map<std::string, std::string> files{
        {"/proc/self/cgroup", "0::/job/leaf\n"},
        {"/proc/meminfo", "MemTotal: 67108864 kB\nMemAvailable: 33554432 kB\n"},
        {"/sys/fs/cgroup/job/leaf/memory.max", "max\n"},
        {"/sys/fs/cgroup/job/memory.max", "8589934592\n"},
        {"/sys/fs/cgroup/job/memory.current", "2147483648\n"},
        {"/sys/fs/cgroup/memory.max", "max\n"},
    };
    const auto read = [&](const std::string& path) {
        const auto it = files.find(path);
        return it == files.end() ? std::string() : it->second;
    };

    // Host RAM above an 8 GiB cgroup cap, with 24 GiB of CUDA capacity.
    MachineMemory mem;
    mem.ram_bytes = linux_ram_capacity(64 * kGiB, read);
    mem.cuda_total_bytes = 24 * kGiB;
    REQUIRE(mem.ram_bytes == 8 * kGiB);

    // Separate device memory: the RAM rules alone, and no combined limit.
    const MachineBudget separate = MachineBudget::for_memory(mem);
    CHECK_FALSE(separate.shared_limit_bytes.has_value());
    CHECK_FALSE(separate.shared_headroom_bytes(1 * kGiB, 1 * kGiB, read).has_value());

    mem.cuda_shared_physical_memory = true;
    const MachineBudget shared = MachineBudget::for_memory(mem);
    REQUIRE(shared.shared_limit_bytes.has_value());
    const uint64_t limit = *shared.shared_limit_bytes;
    CHECK(limit == derive_ram_share({kSharedPoolBudgetRule.share, 0, nullptr}, 8 * kGiB));
    CHECK(limit < 8 * kGiB);
    CHECK(shared.history_bytes == separate.history_bytes);

    // RSS and CUDA reservations both count against the one limit.
    CHECK(shared.shared_headroom_bytes(1 * kGiB, 2 * kGiB, read) == limit - 3 * kGiB);
    CHECK(shared.shared_headroom_bytes(limit, 0, read) == 0ull);
    CHECK(shared.shared_headroom_bytes(1 * kGiB, limit, read) == 0ull);
    // The room that the cgroup has left is smaller than the limit allows.
    files["/sys/fs/cgroup/job/memory.current"] = std::to_string(8 * kGiB - 512 * kMiB) + "\n";
    CHECK(linux_available_memory_bytes(read) == 512 * kMiB);
    CHECK(shared.shared_headroom_bytes(1 * kGiB, 0, read) == 512 * kMiB);
    // MemAvailable can be the smaller reading.
    files["/sys/fs/cgroup/job/memory.current"] = "0\n";
    files["/proc/meminfo"] = "MemAvailable: 20 kB\n";
    CHECK(shared.shared_headroom_bytes(0, 0, read) == 20ull * 1024);

    // A cgroup limit of zero is a capacity of zero, not an absent limit.
    files["/sys/fs/cgroup/job/leaf/memory.max"] = "0\n";
    files["/sys/fs/cgroup/job/leaf/memory.current"] = "0\n";
    CHECK(linux_available_memory_bytes(read) == 0ull);
    mem.ram_bytes = linux_ram_capacity(64 * kGiB, read);
    REQUIRE(mem.ram_bytes == 0ull);
    const MachineBudget none = MachineBudget::for_memory(mem);
    CHECK(none.shared_limit_bytes == 0ull);
    CHECK(none.shared_headroom_bytes(0, 0, read) == 0ull);

    // An unknown capacity gets the fallback of the rule.
    mem.ram_bytes.reset();
    CHECK(MachineBudget::for_memory(mem).shared_limit_bytes == kSharedPoolBudgetRule.floor_bytes);

    ScopedEnv override_env("CALIPER_INTERP_MEMORY_BUDGET", "3GiB");
    mem.ram_bytes = 8 * kGiB;
    CHECK(MachineBudget::for_memory(mem).shared_limit_bytes == 3 * kGiB);
}

TEST_CASE("memory_pressure: Linux PSI noise and independent cgroup event baselines") {
    using pressure_detail::LinuxPsiSource;
    std::string psi = "some avg10=0.00 total=1000\nfull avg10=0.00 total=50\n";
    LinuxPsiSource input([&] { return psi; }, [] { return 0.0; });
    LinuxPressureTracker tracker;
    const auto update = [&](std::string_view events, std::string_view source = "first") {
        return tracker.update(input.sample(), events, source);
    };
    CHECK(update("high 10\nmax 40\n") == MemoryPressureLevel::kNormal);

    psi = "some avg10=0.00 total=1001\nfull avg10=0.00 total=120\n";
    CHECK(update("high 10\nmax 40\n") == MemoryPressureLevel::kNormal);
    psi = "some avg10=0.00 total=1001\nfull avg10=0.00 total=130\n";
    CHECK(update("high 10\nmax 40\n") == MemoryPressureLevel::kNormal);

    psi.clear();
    CHECK(update("high 11\nmax 40\n") == MemoryPressureLevel::kWarning);
    CHECK(update("high 11\nmax 40\noom 4\n") == MemoryPressureLevel::kNormal);
    CHECK(update("max 41\noom 4\n") == MemoryPressureLevel::kCritical);
    CHECK(update("max 41\noom 5\noom_kill 2\n") == MemoryPressureLevel::kCritical);
    CHECK(update("high 12\noom_kill 3\n") == MemoryPressureLevel::kCritical);
    CHECK(update("high -1\nmax bad\n") == MemoryPressureLevel::kNormal);
    CHECK(update("high 12\nmax 41\n") == MemoryPressureLevel::kNormal);
    CHECK(update("max 1\n") == MemoryPressureLevel::kNormal);
    CHECK(update("max 2\n") == MemoryPressureLevel::kCritical);
    CHECK(update("high 500\nmax 500\n", "second") == MemoryPressureLevel::kNormal);
    CHECK(update("high 501\nmax 500\n", "second") == MemoryPressureLevel::kWarning);
}

TEST_CASE("memory_pressure: Linux PSI triggers use the GLib levels and free RAM check") {
    ScopedEnv clear_override("CALIPER_MEMORY_PRESSURE_OVERRIDE", nullptr);
    using pressure_detail::LinuxPsiEvents;
    using pressure_detail::read_linux_memory_pressure;
    double now = 0.0;
    LinuxPsiEvents pending;
    pressure_detail::LinuxPsiSource input(
        [] { return "some avg10=0.01 total=1001\nfull avg10=0.00 total=50\n"; },
        [&] { return now; }, [&] {
            const auto events = pending;
            pending = {};
            return events;
        });
    LinuxPressureTracker tracker;
    const auto update = [&](std::string_view events = {}) { return tracker.update(input.sample(), events); };
    CHECK(update("high 0\nmax 0\n") == MemoryPressureLevel::kNormal);
    pending = {true, true, true, std::nullopt};
    CHECK(update() == MemoryPressureLevel::kNormal);
    pending = {true, true, true, std::nextafter(0.5, 1.0)};
    CHECK(update() == MemoryPressureLevel::kNormal);

    // A direct read must leave the event visible to the next monitor sample.
    pending = {true, false, false, 0.5};
    CHECK(read_linux_memory_pressure(input) == MemoryPressureLevel::kWarning);
    CHECK(update() == MemoryPressureLevel::kWarning);
    CHECK(update("max 1\n") == MemoryPressureLevel::kCritical);
    now = 2.0;
    CHECK(update() == MemoryPressureLevel::kNormal);
    pending = {false, true, false, 0.5};
    CHECK(update() == MemoryPressureLevel::kWarning);
    pending = {true, true, true, 0.5};
    CHECK(update("high 1\n") == MemoryPressureLevel::kCritical);
    now = 3.0;
    pending = {true, false, false, 0.5};
    CHECK(update() == MemoryPressureLevel::kCritical);
    now = 4.0;
    CHECK(update() == MemoryPressureLevel::kWarning);
    now = 5.0;
    CHECK(update() == MemoryPressureLevel::kNormal);
    pending = {false, false, true, 0.0};
    CHECK(update() == MemoryPressureLevel::kCritical);
    now = 7.0;
    CHECK(update() == MemoryPressureLevel::kNormal);
}

TEST_CASE("memory_pressure: Linux PSI direct reads require an observed monotonic interval") {
    ScopedEnv clear_override("CALIPER_MEMORY_PRESSURE_OVERRIDE", nullptr);
    using pressure_detail::read_linux_memory_pressure;
    const std::string high = "some avg10=61.00\nfull avg10=60.01 total=1000000000\n";
    std::string psi = "some avg10=5.00\nfull avg10=2.11 total=1000000000\n";
    double now = 0.0;
    pressure_detail::LinuxPsiSource input([&] { return psi; }, [&] { return now; });
    CHECK(parse_linux_psi_sample(psi).some_avg10 == 5.0);
    CHECK(parse_linux_psi_sample(high).full_avg10 == 60.01);
    CHECK_FALSE(parse_linux_psi_sample("").some_avg10.has_value());
    CHECK(read_linux_memory_pressure(input) == MemoryPressureLevel::kNormal);

    psi = high;
    CHECK(read_linux_memory_pressure(input) == MemoryPressureLevel::kNormal);
    for (now = 0.5; now < 30.0; now += 0.5) {
        CHECK(read_linux_memory_pressure(input) == MemoryPressureLevel::kNormal);
    }
    CHECK(read_linux_memory_pressure(input) == MemoryPressureLevel::kCritical);
    psi = "some avg10=60.00\nfull avg10=60.00\n";
    CHECK(read_linux_memory_pressure(input) == MemoryPressureLevel::kNormal);
    psi = high;
    now = 60.0;
    CHECK(read_linux_memory_pressure(input) == MemoryPressureLevel::kNormal);
    now += 2.0;
    CHECK(read_linux_memory_pressure(input) == MemoryPressureLevel::kNormal);
    for (now = 63.0; now < 90.0; ++now) {
        CHECK(read_linux_memory_pressure(input) == MemoryPressureLevel::kNormal);
    }
    CHECK(read_linux_memory_pressure(input) == MemoryPressureLevel::kCritical);

    for (const auto* invalid : {"", "full total=1000000000", "full avg10=nan",
                                "full avg10=inf", "full avg10=101", "full avg10=-1"}) {
        psi = invalid;
        CHECK(read_linux_memory_pressure(input) == MemoryPressureLevel::kNormal);
        psi = high;
        CHECK(read_linux_memory_pressure(input) == MemoryPressureLevel::kNormal);
        const double start = now;
        for (++now; now < start + 30.0; ++now) {
            CHECK(read_linux_memory_pressure(input) == MemoryPressureLevel::kNormal);
        }
        CHECK(read_linux_memory_pressure(input) == MemoryPressureLevel::kCritical);
    }
    now -= 1.0;
    CHECK(read_linux_memory_pressure(input) == MemoryPressureLevel::kNormal);
    now = std::numeric_limits<double>::quiet_NaN();
    CHECK(read_linux_memory_pressure(input) == MemoryPressureLevel::kNormal);
    now = -1.0;
    CHECK(read_linux_memory_pressure(input) == MemoryPressureLevel::kNormal);
    now = 20000.0;
    CHECK(read_linux_memory_pressure(input) == MemoryPressureLevel::kNormal);
}

TEST_CASE("memory_pressure: a seldom Linux PSI reader does not join two high readings across a low interval") {
    ScopedEnv clear_override("CALIPER_MEMORY_PRESSURE_OVERRIDE", nullptr);
    using pressure_detail::read_linux_memory_pressure;
    uint64_t stalled_us = 1000000000;
    double now = 0.0;
    const auto high = [&] { return "some avg10=70.00\nfull avg10=61.00 total=" + std::to_string(stalled_us) + "\n"; };
    std::string psi = high();
    pressure_detail::LinuxPsiSource input([&] { return psi; }, [&] { return now; });
    CHECK(read_linux_memory_pressure(input) == MemoryPressureLevel::kNormal);

    // No reader for 30 seconds. Pressure was 61 percent for 20 seconds and
    // 50 percent for 10 seconds, so the latest high interval is 10 seconds old.
    now = 30.0;
    stalled_us += static_cast<uint64_t>((20 * 0.61 + 10 * 0.50) * 1e6);
    psi = high();
    CHECK(read_linux_memory_pressure(input) == MemoryPressureLevel::kNormal);

    // The same delay with pressure above the limit for all of it.
    now = 60.0;
    stalled_us += static_cast<uint64_t>(30 * 0.61 * 1e6);
    psi = high();
    CHECK(read_linux_memory_pressure(input) == MemoryPressureLevel::kCritical);

    // Without the stall counter, a long delay has no evidence and starts again.
    now = 90.0;
    psi = "some avg10=70.00\nfull avg10=61.00\n";
    CHECK(read_linux_memory_pressure(input) == MemoryPressureLevel::kNormal);
    // Readings within one window of each other continue the timer.
    for (now = 100.0; now < 120.0; now += 10.0) {
        CHECK(read_linux_memory_pressure(input) == MemoryPressureLevel::kNormal);
    }
    now = 120.0;
    CHECK(read_linux_memory_pressure(input) == MemoryPressureLevel::kCritical);
}

#if defined(__linux__) && !defined(__EMSCRIPTEN__)
TEST_CASE("memory_pressure: Linux PSI descriptor errors take precedence over events") {
    using pressure_detail::decode_linux_psi_poll_events;
    using pressure_detail::LinuxPsiEvents;
    std::array<pollfd, 3> fds{};
    fds[0].revents = POLLPRI;
    fds[1].revents = POLLIN;
    fds[2].revents = POLLPRI;
    LinuxPsiEvents events;
    CHECK(decode_linux_psi_poll_events(fds, events));
    CHECK(events.low);
    CHECK_FALSE(events.medium);
    CHECK(events.critical);

    for (const short error : {POLLERR, POLLHUP, POLLNVAL}) {
        fds[2].revents = static_cast<short>(POLLPRI | error);
        events = {};
        CHECK_FALSE(decode_linux_psi_poll_events(fds, events));
        CHECK_FALSE(events.low);
        CHECK_FALSE(events.critical);
    }
}

TEST_CASE("memory_pressure: each Linux monitor receives a PSI event after a delayed sample") {
    ScopedEnv clear_override("CALIPER_MEMORY_PRESSURE_OVERRIDE", nullptr);
    using pressure_detail::LinuxPsiEvents;
    using pressure_detail::read_linux_memory_pressure;
    double now = 0.0;
    std::string group = "first";
    LinuxPsiEvents pending;
    pressure_detail::LinuxPsiSource input(
        [] { return std::string{}; }, [&] { return now; }, [&] {
            auto events = pending;
            events.cgroup_dir = group;
            pending = {};
            return events;
        });
    auto events = [](const std::string&) { return std::string{}; };
    MemoryPressureMonitor first(input, events);
    MemoryPressureMonitor second(input, events);
    std::vector<MemoryPressureLevel> changes;
    first.subscribe([&](MemoryPressureLevel level) { changes.push_back(level); });

    pending = {true, false, false, 0.5};
    CHECK(read_linux_memory_pressure(input) == MemoryPressureLevel::kWarning);
    now = 2.0;
    CHECK(read_linux_memory_pressure(input) == MemoryPressureLevel::kNormal);
    CHECK(first.sample() == MemoryPressureLevel::kWarning);
    CHECK(first.sample() == MemoryPressureLevel::kNormal);
    CHECK(second.sample() == MemoryPressureLevel::kWarning);
    CHECK(second.sample() == MemoryPressureLevel::kNormal);
    pending = {false, false, true, 0.5};
    CHECK(read_linux_memory_pressure(input) == MemoryPressureLevel::kCritical);
    now = 4.0;
    CHECK(first.sample() == MemoryPressureLevel::kCritical);
    CHECK(first.sample() == MemoryPressureLevel::kNormal);
    const std::vector<MemoryPressureLevel> expected = {
        MemoryPressureLevel::kWarning, MemoryPressureLevel::kNormal,
        MemoryPressureLevel::kCritical, MemoryPressureLevel::kNormal,
    };
    CHECK(changes == expected);

    SUBCASE("Retire active and unread events from the old cgroup") {
        pending = {true, false, false, 0.5};
        CHECK(read_linux_memory_pressure(input) == MemoryPressureLevel::kWarning);
        group = "second";
        pending.source_changed = true;
        CHECK(first.sample() == MemoryPressureLevel::kNormal);
        CHECK(second.sample() == MemoryPressureLevel::kNormal);
    }

    SUBCASE("Deliver new cgroup events after the report window") {
        group = "second";
        pending = {false, false, true, 0.5, true};
        CHECK(read_linux_memory_pressure(input) == MemoryPressureLevel::kCritical);
        now = 6.0;
        CHECK(read_linux_memory_pressure(input) == MemoryPressureLevel::kNormal);

        MemoryPressureMonitor late(input, events);
        CHECK(late.current_level() == MemoryPressureLevel::kNormal);
        CHECK(late.sample() == MemoryPressureLevel::kNormal);
        CHECK(first.sample() == MemoryPressureLevel::kCritical);
        CHECK(second.sample() == MemoryPressureLevel::kCritical);
        CHECK(first.sample() == MemoryPressureLevel::kNormal);
        CHECK(second.sample() == MemoryPressureLevel::kNormal);
    }
}

TEST_CASE("memory_pressure: one Linux sample uses the same cgroup for PSI and memory.events") {
    ScopedEnv clear_override("CALIPER_MEMORY_PRESSURE_OVERRIDE", nullptr);
    std::string group = "first", file;
    bool move = false;
    pressure_detail::LinuxPsiSource input(
        [] { return std::string{}; }, [] { return 0.0; }, [&] {
            pressure_detail::LinuxPsiEvents events;
            events.cgroup_dir = group;
            if (move) group = "second";
            return events;
        });
    MemoryPressureMonitor monitor(input, [&](const std::string& path) {
        file = path;
        return path == "first/memory.events" ? "max 1\n" : "max 2\n";
    });
    move = true;
    CHECK(monitor.sample() == MemoryPressureLevel::kNormal);
    CHECK(group == "second");
    CHECK(file == "first/memory.events");
    CHECK(monitor.sample() == MemoryPressureLevel::kNormal);
    CHECK(file == "second/memory.events");
}

TEST_CASE("memory_pressure: Linux cgroup discovery retains the last known source") {
    ScopedEnv clear_override("CALIPER_MEMORY_PRESSURE_OVERRIDE", nullptr);
    using pressure_detail::LinuxPsiEvents;
    std::optional<std::string> membership;
    std::string directory;
    LinuxPsiEvents pending;
    double now = 0.0;
    pressure_detail::LinuxPsiSource input(
        [] { return std::string{}; }, [&] { return now; }, [&] {
            std::istringstream discovery(membership.value_or(""));
            if (!membership) discovery.setstate(std::ios::failbit);
            auto events = pending;
            pending = {};
            events.source_changed = pressure_detail::update_linux_cgroup_v2_directory(discovery, directory);
            events.cgroup_dir = directory;
            return events;
        });
    std::string counters = "max 1\n";
    std::string file;
    MemoryPressureMonitor monitor(input, [&](const std::string& path) {
        file = path;
        return counters;
    });
    CHECK(file == "/sys/fs/cgroup/memory.events");

    membership = "0::/first\n";
    counters = "max 4\n";
    CHECK(monitor.sample() == MemoryPressureLevel::kNormal);
    CHECK(file == "/sys/fs/cgroup/first/memory.events");
    pending = {true, false, false, 0.5};
    CHECK(input.sample().level() == MemoryPressureLevel::kWarning);

    // The report window ends without a monitor sample. Both file reads fail.
    now = std::chrono::duration<double>(pressure_detail::kLinuxPsiTriggerWindow).count();
    membership.reset();
    counters.clear();
    CHECK(monitor.sample() == MemoryPressureLevel::kWarning);
    CHECK(file == "/sys/fs/cgroup/first/memory.events");

    membership = "0::/first\n";
    counters = "max 5\n";
    CHECK(monitor.sample() == MemoryPressureLevel::kCritical);
    CHECK(monitor.sample() == MemoryPressureLevel::kNormal);

    pending = {true, false, false, 0.5};
    CHECK(input.sample().level() == MemoryPressureLevel::kWarning);
    membership = "0::/second\n";
    counters = "max 40\n";
    CHECK(monitor.sample() == MemoryPressureLevel::kNormal);
    CHECK(file == "/sys/fs/cgroup/second/memory.events");
    counters = "max 41\n";
    CHECK(monitor.sample() == MemoryPressureLevel::kCritical);

    membership = "5:memory:/second\n";
    counters = "max 80\n";
    CHECK(monitor.sample() == MemoryPressureLevel::kNormal);
    CHECK(file == "/sys/fs/cgroup/memory.events");
}

TEST_CASE("memory_pressure: Linux monitor observes timed PSI and retains its cgroup events") {
    ScopedEnv clear_override("CALIPER_MEMORY_PRESSURE_OVERRIDE", nullptr);
    std::string psi = "some avg10=61.00\nfull avg10=60.01\n";
    std::string events = "max 4\n";
    double now = 0.0;
    pressure_detail::LinuxPsiSource input([&] { return psi; }, [&] { return now; });
    MemoryPressureMonitor monitor(input, [&](const std::string&) { return events; });
    std::vector<MemoryPressureLevel> changes;
    monitor.subscribe([&](MemoryPressureLevel level) { changes.push_back(level); });
    CHECK(monitor.current_level() == MemoryPressureLevel::kNormal);
    // The first update arrives late, but the original sample starts the timer.
    for (now = 2.0; now < 30.0; now += 0.5) {
        CHECK(monitor.sample() == MemoryPressureLevel::kNormal);
    }
    CHECK(pressure_detail::read_linux_memory_pressure(input) == MemoryPressureLevel::kCritical);
    CHECK(monitor.sample() == MemoryPressureLevel::kCritical);
    {
        ScopedEnv override("CALIPER_MEMORY_PRESSURE_OVERRIDE", "normal");
        CHECK(pressure_detail::read_linux_memory_pressure(input) == MemoryPressureLevel::kNormal);
        CHECK(monitor.current_level() == MemoryPressureLevel::kNormal);
    }
    psi.clear();
    CHECK(monitor.sample() == MemoryPressureLevel::kNormal);
    events = "max 5\n";
    CHECK(pressure_detail::read_linux_memory_pressure(input) == MemoryPressureLevel::kNormal);
    CHECK(monitor.sample() == MemoryPressureLevel::kCritical);
    CHECK(monitor.sample() == MemoryPressureLevel::kNormal);
    const std::vector<MemoryPressureLevel> expected = {
        MemoryPressureLevel::kCritical, MemoryPressureLevel::kNormal,
        MemoryPressureLevel::kCritical, MemoryPressureLevel::kNormal,
    };
    CHECK(changes == expected);
}
#endif

TEST_CASE("memory_pressure: WindowsPressureTracker escalates on sustained low-memory signal") {
    WindowsPressureTracker tracker;
    CHECK(tracker.update(false) == MemoryPressureLevel::kNormal);
    CHECK(tracker.update(true) == MemoryPressureLevel::kWarning);
    CHECK(tracker.update(true) == MemoryPressureLevel::kCritical);
    CHECK(tracker.update(true) == MemoryPressureLevel::kCritical);
    CHECK(tracker.update(false) == MemoryPressureLevel::kNormal);
    CHECK(tracker.update(true) == MemoryPressureLevel::kWarning);
}

TEST_CASE("memory_pressure: live level query, override env, and synchronous notify_for_test") {
    ScopedEnv clear_override("CALIPER_MEMORY_PRESSURE_OVERRIDE", nullptr);

    const MemoryPressureLevel live = current_memory_pressure_level();
    CHECK((live == MemoryPressureLevel::kNormal || live == MemoryPressureLevel::kWarning ||
           live == MemoryPressureLevel::kCritical));

    std::vector<MemoryPressureLevel> seen;
    MemoryPressureMonitor monitor;
    const MemoryPressureLevel mon_live = monitor.current_level();
    CHECK((mon_live == MemoryPressureLevel::kNormal || mon_live == MemoryPressureLevel::kWarning ||
           mon_live == MemoryPressureLevel::kCritical));
    monitor.notify_for_test(MemoryPressureLevel::kNormal);

    {
        ScopedEnv ov("CALIPER_MEMORY_PRESSURE_OVERRIDE", "normal");
        CHECK(current_memory_pressure_level() == MemoryPressureLevel::kNormal);
        CHECK(monitor.current_level() == MemoryPressureLevel::kNormal);
    }
    {
        ScopedEnv ov("CALIPER_MEMORY_PRESSURE_OVERRIDE", "WARNING");
        CHECK(current_memory_pressure_level() == MemoryPressureLevel::kWarning);
        CHECK(monitor.current_level() == MemoryPressureLevel::kWarning);
    }
    {
        ScopedEnv ov("CALIPER_MEMORY_PRESSURE_OVERRIDE", "Critical");
        CHECK(current_memory_pressure_level() == MemoryPressureLevel::kCritical);
        CHECK(monitor.current_level() == MemoryPressureLevel::kCritical);
    }

    const uint64_t sub = monitor.subscribe([&](MemoryPressureLevel lvl) { seen.push_back(lvl); });
    REQUIRE(sub != 0);
    monitor.notify_for_test(MemoryPressureLevel::kWarning);
    monitor.notify_for_test(MemoryPressureLevel::kCritical);
    monitor.unsubscribe(sub);
    monitor.notify_for_test(MemoryPressureLevel::kNormal);

    REQUIRE(seen.size() == 2);
    CHECK(seen[0] == MemoryPressureLevel::kWarning);
    CHECK(seen[1] == MemoryPressureLevel::kCritical);
}

TEST_CASE("memory_pressure: JobSystem cancels running jobs and refuses new jobs on critical") {
    ScopedEnv normal_pressure("CALIPER_MEMORY_PRESSURE_OVERRIDE", "normal");

    JobSystem js;
    struct RunningJob {
        std::promise<void> entered, release, exited;
        std::future<void> released = release.get_future();
        bool cancelled_on_entry = false;
        bool cancelled_after_pressure = false;
    } running;
    auto work_fn = [](void* user, const CaliperJobControl* ctl) {
        auto& job = *static_cast<RunningJob*>(user);
        // The job system publishes its terminal state after this callback returns.
        job.exited.set_value_at_thread_exit();
        job.cancelled_on_entry = ctl->cancelled(ctl);
        ctl->progress(ctl, 0.5f, "working");
        job.entered.set_value();
        job.released.wait();
        job.cancelled_after_pressure = ctl->cancelled(ctl);
    };

    auto entered = running.entered.get_future();
    WaitForJobExit running_exit{js, running.exited.get_future()};
    uint64_t& running_id = running_exit.id;
    {
        struct ReleaseWorker {
            std::promise<void>& release;
            ~ReleaseWorker() { release.set_value(); }
        } release_on_exit{running.release};
        running_id = js.submit("heavy-work", work_fn, &running);
        REQUIRE(running_id != 0);
        REQUIRE(js.is_running(running_id));
        entered.wait();
        js.on_memory_pressure(MemoryPressureLevel::kCritical);
    }

    running_exit.finished.wait();
    REQUIRE_FALSE(js.is_running(running_id));
    CHECK_FALSE(running.cancelled_on_entry);
    CHECK(running.cancelled_after_pressure);
    CHECK(js.failed(running_id));
    bool found_stopped = false;
    for (const auto& v : js.views()) {
        if (v.id == running_id) {
            found_stopped = true;
            CHECK(v.failed);
            CHECK_FALSE(v.running);
            CHECK(v.message == "refused: stopped due to critical system memory pressure");
        }
    }
    CHECK(found_stopped);

    // Newly submitted jobs (regular and guarded) are refused while pressure remains critical.
    std::atomic<bool> refused_ran{false};
    struct RefusedJob {
        std::atomic<bool>& ran;
        std::promise<void> exited;
    } refused{refused_ran, {}}, guarded{refused_ran, {}};
    auto mark_fn = [](void* user, const CaliperJobControl*) {
        auto& job = *static_cast<RefusedJob*>(user);
        job.exited.set_value_at_thread_exit();
        job.ran.store(true);
    };
    WaitForJobExit refused_exit{js, refused.exited.get_future()};
    const uint64_t refused_id = refused_exit.id = js.submit("new-work", mark_fn, &refused);
    WaitForJobExit guarded_exit{js, guarded.exited.get_future()};
    const uint64_t refused_guarded = guarded_exit.id = js.submit_guarded("new-guarded", mark_fn, &guarded);
    auto owned_state = std::make_shared<int>(0);
    const std::weak_ptr<int> state_lifetime(owned_state);
    std::promise<void> owned_exited;
    WaitForJobExit owned_exit{js, owned_exited.get_future()};
    const auto owned = js.submit("new-owned", [state = std::move(owned_state), &owned_exited, &refused_ran] {
        owned_exited.set_value_at_thread_exit();
        refused_ran.store(++*state != 0);
    });
    owned_exit.id = owned.id;
    REQUIRE(refused_id != 0);
    REQUIRE(refused_guarded != 0);
    REQUIRE(owned.id != 0);
    CHECK_FALSE(owned.refusal.empty());
    CHECK(state_lifetime.expired());
    CHECK_FALSE(js.is_running(refused_id));
    CHECK_FALSE(js.is_running(refused_guarded));
    CHECK(js.failed(refused_id));
    CHECK(js.failed(refused_guarded));
    CHECK(js.failed(owned.id));
    CHECK_FALSE(refused_ran.load());
    bool found_refused = false;
    for (const auto& v : js.views()) {
        if (v.id == refused_id) {
            found_refused = true;
            CHECK(v.message == "refused: critical system memory pressure");
        }
    }
    CHECK(found_refused);

    // Once pressure subsides to normal, new jobs run normally again.
    js.on_memory_pressure(MemoryPressureLevel::kNormal);
    std::atomic<int> resumed_count{0};
    std::promise<void> resumed_exited;
    WaitForJobExit resumed_exit{js, resumed_exited.get_future()};
    const auto resumed = js.submit("resumed-work", [&] {
        resumed_exited.set_value_at_thread_exit();
        ++resumed_count;
    });
    resumed_exit.id = resumed.id;
    REQUIRE(resumed.id != 0);
    REQUIRE(resumed.refusal.empty());
    resumed_exit.finished.wait();
    REQUIRE_FALSE(js.is_running(resumed.id));
    CHECK(resumed_count.load() == 1);
    CHECK_FALSE(js.failed(resumed.id));
}

#ifndef _WIN32
TEST_CASE("memory_pressure: notify_for_test(kWarning) triggers Hub::shrink_for_pressure idle eviction") {
    ScopedEnv clear_override("CALIPER_MEMORY_PRESSURE_OVERRIDE", nullptr);

    namespace wire = caliper_net::wire;
    using caliper_net::Hub;
    using caliper_net::HubOptions;
    using caliper_net::Json;

    const std::string token = "budget_pressure_token-0123456789";
    HubOptions opt;
    opt.token = token;
    Hub hub(opt);
    hub.memory_pressure_monitor().notify_for_test(MemoryPressureLevel::kNormal);
    std::string err;
    REQUIRE_MESSAGE(hub.listen(&err), err);
    std::thread hub_thread([&] { hub.run(); });
    struct StopHub {
        Hub* h;
        std::thread* t;
        ~StopHub() {
            h->stop();
            if (t->joinable()) t->join();
        }
    } stopper{&hub, &hub_thread};

    const std::string url =
        "ws://127.0.0.1:" + std::to_string(hub.port()) + "/v3/stream?token=" + token;

    auto send_msg = [](caliper_net::Client& client, const wire::Message& m) {
        std::vector<uint8_t> bytes;
        std::string enc_err;
        REQUIRE_MESSAGE(wire::encode(m, &bytes, &enc_err), enc_err);
        REQUIRE(client.send(bytes.data(), bytes.size()));
    };

    auto decode_msg = [](const caliper_net::Event& e, const char* peer) {
        REQUIRE_MESSAGE(e.binary, peer, " received a text frame");
        wire::Message m;
        const auto r = wire::decode(e.data.data(), e.data.size(), &m);
        REQUIRE_MESSAGE(r.ok(), peer, " received an invalid frame (", r.reason, " ", r.message, ")");
        if (const auto* error = std::get_if<wire::Error>(&m)) {
            FAIL(peer, " received ", error->code, " (", error->message, ")");
        }
        return m;
    };

    caliper_net::Client producer;
    caliper_net::Client viewer;
    REQUIRE_MESSAGE(producer.connect(url, &err), err);

    bool prod_open = false, prod_welcomed = false;
    bool view_open = false, view_attached = false, view_got_snap = false;
    bool heat_subscribed = false, heat_accepted = false;
    uint32_t up_heat_sub = 0;
    uint32_t up_loss_sub = 0;
    constexpr size_t series_samples = CALIPER_NET_SERIES_RETAIN_MIN + 1;
    constexpr uint32_t views_ping_nonce = 1, pressure_ping_nonce = 2;
    bool pressure_pong = false;

    auto pump_peers = [&] {
        for (const auto& e : producer.poll(0)) {
            REQUIRE_MESSAGE(e.type != caliper_net::Event::Type::Closed,
                            "Producer disconnected (", e.code, " ", e.reason, ")");
            if (e.type == caliper_net::Event::Type::Open) {
                prod_open = true;
                wire::Hello h;
                h.role = CALIPER_NET_ROLE_PRODUCER;
                h.capabilities = {CALIPER_NET_CAP_EVENTS};
                wire::Identity id;
                id.id = "pressure-run";
                id.script = "train.py";
                id.pid = 4242;
                id.start_unix_ms = 1763200000000ull;
                h.session = id.to_json();
                send_msg(producer, h);
            } else if (e.type == caliper_net::Event::Type::Message) {
                const auto m = decode_msg(e, "Producer");
                if (const auto* ping = std::get_if<wire::Ping>(&m)) {
                    send_msg(producer, wire::Pong{ping->nonce});
                } else if (const auto* pong = std::get_if<wire::Pong>(&m)) {
                    if (pong->nonce == views_ping_nonce) {
                        REQUIRE_MESSAGE(up_loss_sub != 0, "The hub did not subscribe to loss after VIEWS");
                    } else {
                        REQUIRE(pong->nonce == pressure_ping_nonce);
                        pressure_pong = true;
                    }
                } else if (std::holds_alternative<wire::Welcome>(m)) {
                    prod_welcomed = true;
                    Json views = Json::array();
                    Json heat = Json::object();
                    heat.set("id", 1);
                    heat.set("name", "heat");
                    heat.set("kind", (int)CALIPER_NET_KIND_HEATMAP);
                    heat.set("sources", Json::array());
                    views.push(heat);
                    Json loss = Json::object();
                    loss.set("id", 2);
                    loss.set("name", "loss");
                    loss.set("kind", (int)CALIPER_NET_KIND_SERIES);
                    loss.set("sources", Json::array());
                    views.push(loss);
                    wire::Views v;
                    v.views = views;
                    send_msg(producer, v);
                    // The hub requests each series during VIEWS, before the next reply.
                    send_msg(producer, wire::Ping{views_ping_nonce});
                } else if (auto* sub = std::get_if<wire::Subscribe>(&m)) {
                    wire::ViewReply rep;
                    rep.request_id = sub->request_id;
                    rep.sub = sub->sub;
                    rep.view = sub->view;
                    rep.data_view = Json::object();
                    send_msg(producer, rep);
                    if (sub->view == "heat") {
                        up_heat_sub = sub->sub;
                        std::vector<float> payload(64 * 64, 1.0f);
                        wire::Snapshot s;
                        s.sub = sub->sub;
                        s.view = "heat";
                        s.seq = 1;
                        s.stamp_ns = 1000;
                        s.kind = CALIPER_NET_KIND_HEATMAP;
                        s.data_view = Json::object();
                        s.data = wire::Section::make("data", CALIPER_NET_DTYPE_F32, {64, 64},
                                                     payload.data(), payload.size() * sizeof(float));
                        s.stats = {1.0, 1.0};
                        send_msg(producer, s);
                    } else if (sub->view == "loss") {
                        up_loss_sub = sub->sub;
                        std::vector<float> vals(series_samples, 0.25f);
                        wire::Series ser;
                        ser.sub = sub->sub;
                        ser.view = "loss";
                        ser.start = 0;
                        ser.total = series_samples;
                        ser.stamp_ns = 1000;
                        ser.values = wire::Section::make("values", CALIPER_NET_DTYPE_F32,
                                                         {static_cast<int64_t>(series_samples)},
                                                         vals.data(), vals.size() * sizeof(float));
                        send_msg(producer, ser);
                    }
                }
            }
        }
        for (const auto& e : viewer.poll(0)) {
            REQUIRE_MESSAGE(e.type != caliper_net::Event::Type::Closed,
                            "Viewer disconnected (", e.code, " ", e.reason, ")");
            if (e.type == caliper_net::Event::Type::Open) {
                view_open = true;
                wire::Hello h;
                h.role = CALIPER_NET_ROLE_VIEWER;
                send_msg(viewer, h);
            } else if (e.type == caliper_net::Event::Type::Message) {
                const auto m = decode_msg(e, "Viewer");
                if (const auto* ping = std::get_if<wire::Ping>(&m)) {
                    send_msg(viewer, wire::Pong{ping->nonce});
                } else if (const auto* reply = std::get_if<wire::ViewReply>(&m)) {
                    REQUIRE(reply->request_id == 1);
                    REQUIRE(reply->sub == 1);
                    REQUIRE(reply->view == "heat");
                    REQUIRE_MESSAGE(reply->error.is_null(), "Heat subscription failed (", reply->error.dump(), ")");
                    heat_accepted = true;
                } else if (const auto* v = std::get_if<wire::Views>(&m)) {
                    if (!v->session || v->session->empty()) continue;
                    view_attached = true;
                    const bool has_heat = std::any_of(v->list.begin(), v->list.end(), [](const wire::ViewInfo& view) {
                        return view.name == "heat";
                    });
                    if (!heat_subscribed && has_heat) {
                        wire::Subscribe sub;
                        sub.sub = 1;
                        sub.view = "heat";
                        sub.request_id = 1;
                        sub.data_view = Json::object();
                        send_msg(viewer, sub);
                        heat_subscribed = true;
                    }
                } else if (const auto* snap = std::get_if<wire::Snapshot>(&m)) {
                    REQUIRE(heat_accepted);
                    REQUIRE(snap->sub == 1);
                    REQUIRE(snap->view == "heat");
                    REQUIRE(snap->seq == 1);
                    view_got_snap = true;
                }
            }
        }
    };

    const auto pump_until = [&](auto ready) {
        while (!ready()) {
            pump_peers();
            std::this_thread::yield();
        }
    };

    pump_until([&] { return prod_open && prod_welcomed && up_loss_sub != 0 && hub.stats().series_in != 0; });
    REQUIRE_MESSAGE(viewer.connect(url, &err), err);
    pump_until([&] {
        return view_open && view_attached && view_got_snap && up_heat_sub != 0 && hub.stats().snapshots_in != 0;
    });
    const auto active = hub.stats();
    REQUIRE(active.viewer_subscriptions == 1);
    REQUIRE(active.retained_snapshot_bytes > 0);
    REQUIRE(active.retained_series_bytes > CALIPER_NET_SERIES_RETAIN_MIN * sizeof(float));

    // Unsubscribe viewer from "heat" so the channel becomes idle with a cached snapshot.
    wire::Unsubscribe unsub;
    unsub.sub = 1;
    send_msg(viewer, unsub);
    pump_until([&] { return hub.stats().viewer_subscriptions == 0; });
    const auto idle = hub.stats();
    REQUIRE(idle.viewers == 1);
    REQUIRE(idle.retained_snapshot_bytes > 0);

    // Drive memory pressure warning through the monitor -> Hub::shrink_for_pressure().
    hub.memory_pressure_monitor().notify_for_test(MemoryPressureLevel::kWarning);

    // The hub processes pressure and publishes stats before it flushes the Pong.
    send_msg(producer, wire::Ping{pressure_ping_nonce});
    pump_until([&] { return pressure_pong; });

    const auto shrunk = hub.stats();
    CHECK(shrunk.retained_snapshot_bytes == 0);
    CHECK(shrunk.retained_series_bytes == CALIPER_NET_SERIES_RETAIN_MIN * sizeof(float));
}
#endif
