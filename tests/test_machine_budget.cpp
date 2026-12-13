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
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#ifdef _WIN32
#define setenv(k, v, overwrite) _putenv_s(k, v)
#define unsetenv(k) _putenv_s(k, "")
#endif

using namespace caliper_host;
using namespace std::chrono;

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

bool wait_until(const std::function<bool()>& pred, milliseconds timeout) {
    const auto deadline = steady_clock::now() + timeout;
    while (steady_clock::now() < deadline) {
        if (pred()) return true;
        std::this_thread::sleep_for(milliseconds(2));
    }
    return pred();
}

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

TEST_CASE("machine_budget: parse_cgroup_memory_max parses Linux cgroup v2 limits") {
    CHECK(parse_cgroup_memory_max("max\n") == 0);
    CHECK(parse_cgroup_memory_max("max") == 0);
    CHECK(parse_cgroup_memory_max("  max \r\n") == 0);
    CHECK(parse_cgroup_memory_max("8589934592\n") == 8589934592ull);
    CHECK(parse_cgroup_memory_max("  1073741824 \r\n") == 1073741824ull);
    CHECK(parse_cgroup_memory_max("") == 0);
    CHECK(parse_cgroup_memory_max("0\n") == 0);
    CHECK(parse_cgroup_memory_max("-4096\n") == 0);
    CHECK(parse_cgroup_memory_max("invalid\n") == 0);
    CHECK(parse_cgroup_memory_max("99999999999999999999999999999\n") == 0);
}

TEST_CASE("memory_pressure: Linux PSI warnings and independent cgroup event baselines") {
    using pressure_detail::LinuxPsiSource;
    std::string psi = "some avg10=0.00 total=1000\nfull avg10=0.00 total=50\n";
    LinuxPsiSource input([&] { return psi; }, [] { return 0.0; });
    LinuxPressureTracker tracker;
    const auto update = [&](std::string_view events, std::string_view source = "first") {
        return tracker.update(input.sample(), events, source);
    };
    CHECK(update("high 10\nmax 40\n") == MemoryPressureLevel::kNormal);

    psi = "some avg10=0.00 total=1001\nfull avg10=0.00 total=120\n";
    CHECK(update("high 10\nmax 40\n") == MemoryPressureLevel::kWarning);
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

TEST_CASE("memory_pressure: Linux PSI direct reads require an observed monotonic interval") {
    ScopedEnv clear_override("CALIPER_MEMORY_PRESSURE_OVERRIDE", nullptr);
    using pressure_detail::read_linux_memory_pressure;
    const std::string high = "some avg10=61.00\nfull avg10=60.01 total=1000000000\n";
    std::string psi = "some avg10=5.00\nfull avg10=2.11 total=1000000000\n";
    double now = 0.0;
    pressure_detail::LinuxPsiSource input([&] { return psi; }, [&] { return now; });
    CHECK(parse_linux_psi_memory(psi) == MemoryPressureLevel::kWarning);
    CHECK(parse_linux_psi_memory(high) == MemoryPressureLevel::kWarning);
    CHECK(parse_linux_psi_memory("") == MemoryPressureLevel::kNormal);
    CHECK(read_linux_memory_pressure(input) == MemoryPressureLevel::kWarning);

    psi = high;
    CHECK(read_linux_memory_pressure(input) == MemoryPressureLevel::kWarning);
    for (now = 0.5; now < 30.0; now += 0.5) {
        CHECK(read_linux_memory_pressure(input) == MemoryPressureLevel::kWarning);
    }
    CHECK(read_linux_memory_pressure(input) == MemoryPressureLevel::kCritical);
    psi = "some avg10=60.00\nfull avg10=60.00\n";
    CHECK(read_linux_memory_pressure(input) == MemoryPressureLevel::kWarning);
    psi = high;
    now = 60.0;
    CHECK(read_linux_memory_pressure(input) == MemoryPressureLevel::kWarning);
    now += 2.0;
    CHECK(read_linux_memory_pressure(input) == MemoryPressureLevel::kWarning);
    for (now = 63.0; now < 90.0; ++now) {
        CHECK(read_linux_memory_pressure(input) == MemoryPressureLevel::kWarning);
    }
    CHECK(read_linux_memory_pressure(input) == MemoryPressureLevel::kCritical);

    for (const auto* invalid : {"", "full total=1000000000", "full avg10=nan",
                                "full avg10=inf", "full avg10=101", "full avg10=-1"}) {
        psi = invalid;
        CHECK(read_linux_memory_pressure(input) == MemoryPressureLevel::kNormal);
        psi = high;
        CHECK(read_linux_memory_pressure(input) == MemoryPressureLevel::kWarning);
        const double start = now;
        for (++now; now < start + 30.0; ++now) {
            CHECK(read_linux_memory_pressure(input) == MemoryPressureLevel::kWarning);
        }
        CHECK(read_linux_memory_pressure(input) == MemoryPressureLevel::kCritical);
    }
    now -= 1.0;
    CHECK(read_linux_memory_pressure(input) == MemoryPressureLevel::kWarning);
    now = std::numeric_limits<double>::quiet_NaN();
    CHECK(read_linux_memory_pressure(input) == MemoryPressureLevel::kWarning);
    now = -1.0;
    CHECK(read_linux_memory_pressure(input) == MemoryPressureLevel::kWarning);
    now = 20000.0;
    CHECK(read_linux_memory_pressure(input) == MemoryPressureLevel::kWarning);
}

#if defined(__linux__) && !defined(__EMSCRIPTEN__)
TEST_CASE("memory_pressure: Linux monitor observes timed PSI and retains its cgroup events") {
    ScopedEnv clear_override("CALIPER_MEMORY_PRESSURE_OVERRIDE", nullptr);
    std::string psi = "some avg10=61.00\nfull avg10=60.01\n";
    std::string events = "max 4\n";
    double now = 0.0;
    pressure_detail::LinuxPsiSource input([&] { return psi; }, [&] { return now; });
    MemoryPressureMonitor monitor(input, [&] { return std::make_pair(std::string("test"), events); });
    std::vector<MemoryPressureLevel> changes;
    monitor.subscribe([&](MemoryPressureLevel level) { changes.push_back(level); });
    CHECK(monitor.current_level() == MemoryPressureLevel::kWarning);
    // The first update arrives late, but the original sample starts the timer.
    for (now = 2.0; now < 30.0; now += 0.5) {
        CHECK(monitor.sample() == MemoryPressureLevel::kWarning);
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

    MemoryPressureMonitor monitor;
    const MemoryPressureLevel mon_live = monitor.current_level();
    CHECK((mon_live == MemoryPressureLevel::kNormal || mon_live == MemoryPressureLevel::kWarning ||
           mon_live == MemoryPressureLevel::kCritical));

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

    std::vector<MemoryPressureLevel> seen;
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
    ScopedEnv clear_override("CALIPER_MEMORY_PRESSURE_OVERRIDE", nullptr);

    JobSystem js;
    std::atomic<bool> started{false};
    auto spin_fn = [](void* user, const CaliperJobControl* ctl) {
        static_cast<std::atomic<bool>*>(user)->store(true);
        while (!ctl->cancelled(ctl)) {
            ctl->progress(ctl, 0.5f, "working");
            std::this_thread::sleep_for(milliseconds(1));
        }
    };

    const uint64_t running_id = js.submit("heavy-work", spin_fn, &started);
    REQUIRE(running_id != 0);
    REQUIRE(wait_until([&] { return started.load(); }, milliseconds(2000)));

    js.on_memory_pressure(MemoryPressureLevel::kCritical);

    REQUIRE(wait_until([&] { return !js.is_running(running_id); }, milliseconds(2000)));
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
    auto mark_fn = [](void* user, const CaliperJobControl*) {
        static_cast<std::atomic<bool>*>(user)->store(true);
    };
    const uint64_t refused_id = js.submit("new-work", mark_fn, &refused_ran);
    const uint64_t refused_guarded = js.submit_guarded("new-guarded", mark_fn, &refused_ran);
    auto owned_state = std::make_shared<int>(0);
    const std::weak_ptr<int> state_lifetime(owned_state);
    const auto owned = js.submit("new-owned", [state = std::move(owned_state), &refused_ran] {
        refused_ran.store(++*state != 0);
    });
    REQUIRE(refused_id != 0);
    REQUIRE(refused_guarded != 0);
    REQUIRE(owned.id != 0);
    CHECK_FALSE(owned.refusal.empty());
    CHECK(state_lifetime.expired());
    CHECK_FALSE(refused_ran.load());
    CHECK_FALSE(js.is_running(refused_id));
    CHECK_FALSE(js.is_running(refused_guarded));
    CHECK(js.failed(refused_id));
    CHECK(js.failed(refused_guarded));
    CHECK(js.failed(owned.id));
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
    const auto resumed = js.submit("resumed-work", [&] { ++resumed_count; });
    REQUIRE(resumed.id != 0);
    CHECK(resumed.refusal.empty());
    REQUIRE(wait_until([&] { return !js.is_running(resumed.id); }, milliseconds(2000)));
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

    caliper_net::Client producer;
    caliper_net::Client viewer;
    REQUIRE_MESSAGE(producer.connect(url, &err), err);
    REQUIRE_MESSAGE(viewer.connect(url, &err), err);

    bool prod_open = false, prod_welcomed = false;
    bool view_open = false, view_attached = false, view_got_snap = false;
    bool heat_subscribed = false;
    uint32_t up_heat_sub = 0;
    uint32_t up_loss_sub = 0;

    auto pump_peers = [&] {
        for (auto& e : producer.poll(5)) {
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
                wire::Message m;
                const auto r = wire::decode(e.data.data(), e.data.size(), &m);
                if (!r.ok()) continue;
                if (std::holds_alternative<wire::Welcome>(m)) {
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
                        const size_t n = CALIPER_NET_SERIES_RETAIN_MIN + 2048;
                        std::vector<float> vals(n, 0.25f);
                        wire::Series ser;
                        ser.sub = sub->sub;
                        ser.view = "loss";
                        ser.start = 0;
                        ser.total = n;
                        ser.stamp_ns = 1000;
                        ser.values = wire::Section::make("values", CALIPER_NET_DTYPE_F32,
                                                         {static_cast<int64_t>(n)},
                                                         vals.data(), vals.size() * sizeof(float));
                        send_msg(producer, ser);
                    }
                }
            }
        }
        for (auto& e : viewer.poll(5)) {
            if (e.type == caliper_net::Event::Type::Open) {
                view_open = true;
                wire::Hello h;
                h.role = CALIPER_NET_ROLE_VIEWER;
                send_msg(viewer, h);
            } else if (e.type == caliper_net::Event::Type::Message) {
                wire::Message m;
                const auto r = wire::decode(e.data.data(), e.data.size(), &m);
                if (!r.ok()) continue;
                if (auto* v = std::get_if<wire::Views>(&m)) {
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
                } else if (std::holds_alternative<wire::Snapshot>(m)) {
                    view_got_snap = true;
                }
            }
        }
    };

    REQUIRE(wait_until([&] {
        pump_peers();
        return prod_open && prod_welcomed && view_open && view_attached && view_got_snap &&
               up_heat_sub != 0 && up_loss_sub != 0 &&
               hub.stats().retained_snapshot_bytes > 0 &&
               hub.stats().retained_series_bytes > CALIPER_NET_SERIES_RETAIN_MIN * sizeof(float);
    }, milliseconds(4000)));

    // Unsubscribe viewer from "heat" so the channel becomes idle with a cached snapshot.
    wire::Unsubscribe unsub;
    unsub.sub = 1;
    send_msg(viewer, unsub);
    REQUIRE(wait_until([&] {
        pump_peers();
        const auto st = hub.stats();
        return st.viewer_subscriptions == 0 && st.retained_snapshot_bytes > 0;
    }, milliseconds(3000)));

    // Drive memory pressure warning through the monitor -> Hub::shrink_for_pressure().
    hub.memory_pressure_monitor().notify_for_test(MemoryPressureLevel::kWarning);

    REQUIRE(wait_until([&] {
        pump_peers();
        const auto st = hub.stats();
        return st.retained_snapshot_bytes == 0 &&
               st.retained_series_bytes <= CALIPER_NET_SERIES_RETAIN_MIN * sizeof(float);
    }, milliseconds(3000)));

    CHECK(hub.stats().retained_snapshot_bytes == 0);
    CHECK(hub.stats().retained_series_bytes == CALIPER_NET_SERIES_RETAIN_MIN * sizeof(float));
}
#endif
