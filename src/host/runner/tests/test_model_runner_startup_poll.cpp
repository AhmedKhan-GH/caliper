// Tests of ModelRunner's fast startup attach polling (src/host/runner/model_runner.cpp):
// verifies that a managed run polls rapidly while waiting for link.txt, completing the
// loopback WebSocket handshake, and receiving its initial CONTROLS frame, then settles
// back to the idle poll cadence once connected with CONTROLS or after stopping/failing.
// Every wait timeout is a hang guard scaled by caliper_test::scaled_wait(), never a fixed sleep.
#include "../../env_gen.h"
#include "net/wire.h"
#include "net/ws.h"
#include "runner/model_runner.h"
#include "../../../../tests/test_wait.h"

#include <caliper/live_net.h>
#include <caliper_builder/session/events.h>

#include <doctest/doctest.h>

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <vector>

namespace cb = caliper_builder;
namespace cr = caliper_runner;
namespace fs = std::filesystem;
namespace wire = caliper_net::wire;
using nlohmann::json;

namespace {

std::string fresh_dir(const std::string& name) {
    const char* root = std::getenv(caliper_env::kRunnerTestTmp);
    const fs::path p = fs::path(root && *root ? root : CALIPER_RUNNER_TEST_TMP) / name;
    std::error_code ec;
    fs::remove_all(p, ec);
    fs::create_directories(p);
    return fs::canonical(p).u8string();
}

std::string test_python() {
    const std::string configured = CALIPER_RUNNER_TEST_PYTHON;
    return configured.empty() ? "python3" : configured;
}

const cb::RunEntry* find_run(const std::vector<cb::RunEntry>& runs, const std::string& id) {
    for (const auto& entry : runs)
        if (entry.id == id) return &entry;
    return nullptr;
}

auto state_is(const std::string& id, const std::string& state) {
    return [id, state](const std::vector<cb::RunEntry>& runs) {
        const cb::RunEntry* entry = find_run(runs, id);
        return entry && entry->state == state;
    };
}

struct EnvRestore {
    std::string key;
    std::optional<std::string> previous;
    explicit EnvRestore(std::string name) : key(std::move(name)) {
        if (const char* value = std::getenv(key.c_str())) previous = value;
    }
    void set(const std::string& value) const { setenv(key.c_str(), value.c_str(), 1); }
    ~EnvRestore() {
        if (previous) setenv(key.c_str(), previous->c_str(), 1);
        else unsetenv(key.c_str());
    }
};

struct RunnerGuard {
    cr::ModelRunner& runner;
    ~RunnerGuard() { runner.shutdown(); }
};

struct Events final : cb::EventSink {
    std::mutex m;
    std::condition_variable cv;
    std::vector<cb::Event> events;
    std::uint64_t push(cb::Event e) override {
        std::uint64_t count = 0;
        {
            std::lock_guard<std::mutex> lock(m);
            events.push_back(std::move(e));
            count = events.size();
        }
        cv.notify_all();
        return count;
    }
    std::vector<std::string> states(const std::string& run) {
        std::lock_guard<std::mutex> lock(m);
        std::vector<std::string> out;
        for (const auto& e : events)
            if (e.fields.value("run", std::string()) == run) out.push_back(e.fields.value("state", std::string()));
        return out;
    }
    bool wait_state(const std::string& run, const std::string& state, int timeout_ms) {
        std::unique_lock<std::mutex> lock(m);
        return cv.wait_for(lock, std::chrono::milliseconds(caliper_test::scaled_wait(timeout_ms)), [&] {
            for (const auto& e : events)
                if (e.fields.value("run", std::string()) == run && e.fields.value("state", std::string()) == state)
                    return true;
            return false;
        });
    }
};

// Records inter-pass intervals from ModelRunner::Options::before_pass using a
// condition variable (no fixed sleeps). Declare before ModelRunner so the
// runner's thread joins before this monitor is destroyed.
struct PassMonitor {
    std::mutex m;
    std::condition_variable cv;
    bool collecting = false;
    std::size_t skip_left = 0;
    std::size_t target_count = 0;
    bool have_prev = false;
    std::chrono::steady_clock::time_point prev{};
    std::vector<double> intervals_ms;

    void before_pass() {
        const auto now = std::chrono::steady_clock::now();
        std::lock_guard<std::mutex> lock(m);
        if (!collecting) return;
        if (skip_left > 0) {
            --skip_left;
            return;
        }
        if (!have_prev) {
            have_prev = true;
            prev = now;
            return;
        }
        intervals_ms.push_back(std::chrono::duration<double, std::milli>(now - prev).count());
        prev = now;
        if (intervals_ms.size() >= target_count) {
            collecting = false;
            cv.notify_all();
        }
    }

    // Hang guard: timeout_ms stops a stuck loop, not a speed bar.
    bool collect(std::size_t skip_passes, std::size_t count, int timeout_ms, std::vector<double>* out) {
        std::unique_lock<std::mutex> lock(m);
        collecting = true;
        skip_left = skip_passes;
        target_count = count;
        have_prev = false;
        intervals_ms.clear();
        intervals_ms.reserve(count);
        const bool ok = cv.wait_for(
            lock, std::chrono::milliseconds(caliper_test::scaled_wait(timeout_ms)),
            [&] { return !collecting; });
        collecting = false;
        if (ok && out) *out = intervals_ms;
        return ok;
    }
};

double min_of(const std::vector<double>& values) {
    return *std::min_element(values.begin(), values.end());
}

double median_of(std::vector<double> values) {
    std::sort(values.begin(), values.end());
    return values[values.size() / 2];
}

// In-process loopback wire-v3 server with explicit gates before accepting the
// WebSocket upgrade and before sending initial CONTROLS.
class ControlledServer {
public:
    ControlledServer(bool accept_immediately, bool send_controls_immediately, std::uint64_t step)
        : allow_accept_(accept_immediately), allow_controls_(send_controls_immediately), step_(step) {}

    ~ControlledServer() { stop(); }

    bool start(std::string* err) {
        if (!server_.listen(0, err)) return false;
        port_ = server_.port();
        thread_ = std::thread([this] { run(); });
        return true;
    }

    std::string url() const {
        return "http://127.0.0.1:" + std::to_string(port_) + "/?token=startup_poll_token_0123456789";
    }

    bool wait_request(int timeout_ms) {
        std::unique_lock<std::mutex> lock(m_);
        return cv_.wait_for(lock, std::chrono::milliseconds(caliper_test::scaled_wait(timeout_ms)),
                            [&] { return saw_request_; });
    }

    void release_accept() {
        {
            std::lock_guard<std::mutex> lock(m_);
            allow_accept_ = true;
        }
        server_.wake();
    }

    bool wait_hello(int timeout_ms) {
        std::unique_lock<std::mutex> lock(m_);
        return cv_.wait_for(lock, std::chrono::milliseconds(caliper_test::scaled_wait(timeout_ms)),
                            [&] { return saw_hello_; });
    }

    void release_controls() {
        {
            std::lock_guard<std::mutex> lock(m_);
            allow_controls_ = true;
        }
        server_.wake();
    }

    bool wait_controls_sent(int timeout_ms) {
        std::unique_lock<std::mutex> lock(m_);
        return cv_.wait_for(lock, std::chrono::milliseconds(caliper_test::scaled_wait(timeout_ms)),
                            [&] { return sent_controls_; });
    }

    void stop() {
        {
            std::lock_guard<std::mutex> lock(m_);
            stopping_ = true;
        }
        server_.wake();
        if (thread_.joinable()) thread_.join();
    }

private:
    void send_message(caliper_net::ConnId conn, const wire::Message& msg) {
        std::vector<std::uint8_t> bytes;
        if (wire::encode(msg, &bytes)) server_.send(conn, bytes.data(), bytes.size(), true);
    }

    void send_controls_now(caliper_net::ConnId conn) {
        wire::Controls controls;
        controls.run = caliper_net::Json::object();
        controls.run.set("state", "running");
        controls.run.set("step", step_);
        auto lr = caliper_net::Json::object();
        lr.set("name", "lr");
        lr.set("type", CALIPER_NET_PARAM_NUMBER);
        lr.set("value", 0.05);
        controls.params.push(std::move(lr));
        auto stop_action = caliper_net::Json::object();
        stop_action.set("name", "caliper.stop");
        stop_action.set("running", false);
        stop_action.set("queued", false);
        controls.actions.push(std::move(stop_action));
        send_message(conn, controls);
    }

    void run() {
        caliper_net::ConnId pending_request = 0;
        caliper_net::ConnId peer = 0;
        bool hello_seen = false;
        bool controls_sent = false;
        for (;;) {
            bool stop_now = false;
            bool can_accept = false;
            bool can_controls = false;
            {
                std::lock_guard<std::mutex> lock(m_);
                stop_now = stopping_;
                can_accept = allow_accept_;
                can_controls = allow_controls_;
            }
            if (stop_now) break;
            if (pending_request != 0 && can_accept) {
                server_.accept(pending_request);
                pending_request = 0;
            }
            if (peer != 0 && hello_seen && can_controls && !controls_sent) {
                send_controls_now(peer);
                controls_sent = true;
                {
                    std::lock_guard<std::mutex> lock(m_);
                    sent_controls_ = true;
                }
                cv_.notify_all();
            }
            for (const auto& event : server_.poll(50)) {
                if (event.type == caliper_net::Event::Type::Request) {
                    {
                        std::lock_guard<std::mutex> lock(m_);
                        saw_request_ = true;
                        can_accept = allow_accept_;
                    }
                    cv_.notify_all();
                    if (can_accept) server_.accept(event.conn);
                    else pending_request = event.conn;
                } else if (event.type == caliper_net::Event::Type::Message && event.binary) {
                    wire::Message msg;
                    if (!wire::decode(event.data.data(), event.data.size(), &msg).ok()) continue;
                    if (std::holds_alternative<wire::Hello>(msg)) {
                        peer = event.conn;
                        hello_seen = true;
                        wire::Welcome welcome;
                        welcome.role = CALIPER_NET_ROLE_PRODUCER;
                        welcome.session = wire::Identity{"startup-poll-fixture", "fast_link.py", 1, 1}.to_json();
                        welcome.capabilities = {CALIPER_NET_CAP_CONTROLS};
                        welcome.control = true;
                        send_message(peer, welcome);
                        wire::Views views;
                        views.session = "startup-poll-fixture";
                        views.views = caliper_net::Json::array();
                        send_message(peer, views);
                        {
                            std::lock_guard<std::mutex> lock(m_);
                            saw_hello_ = true;
                            can_controls = allow_controls_;
                        }
                        cv_.notify_all();
                        if (can_controls && !controls_sent) {
                            send_controls_now(peer);
                            controls_sent = true;
                            {
                                std::lock_guard<std::mutex> lock(m_);
                                sent_controls_ = true;
                            }
                            cv_.notify_all();
                        }
                    }
                } else if (event.type == caliper_net::Event::Type::Closed) {
                    if (event.conn == pending_request) pending_request = 0;
                    if (event.conn == peer) peer = 0;
                }
            }
        }
        server_.shutdown(caliper_net::kCloseGoingAway, 200);
    }

    caliper_net::Server server_;
    std::uint16_t port_ = 0;
    std::thread thread_;
    std::mutex m_;
    std::condition_variable cv_;
    bool stopping_ = false;
    bool allow_accept_ = true;
    bool allow_controls_ = true;
    bool saw_request_ = false;
    bool saw_hello_ = false;
    bool sent_controls_ = false;
    std::uint64_t step_ = 1;
};

void write_link_script(const std::string& path, const std::string& url, const std::string& trigger_path = {}) {
    std::ofstream f(path);
    f << "import os, threading, time\n"
      << "trigger = " << json(trigger_path).dump() << "\n"
      << "if trigger:\n"
      << "    while not os.path.exists(trigger):\n"
      << "        time.sleep(0.002)\n"
      << "link_file = os.environ['CALIPER_RUN_LINK_FILE']\n"
      << "with open(link_file + '.tmp', 'w', encoding='utf-8') as out:\n"
      << "    out.write(" << json(url).dump() << " + '\\n')\n"
      << "os.replace(link_file + '.tmp', link_file)\n"
      << "threading.Event().wait(60)\n";
}

}  // namespace

TEST_CASE("runner startup poll: fast loopback script reaches running, attached, and controls") {
    const std::string ws = fresh_dir("startup_poll_handshake");
    fs::create_directories(ws + "/scripts");

    ControlledServer server(/*accept_immediately=*/true, /*send_controls_immediately=*/true, /*step=*/7);
    std::string err;
    REQUIRE_MESSAGE(server.start(&err), err);
    write_link_script(ws + "/scripts/fast_link.py", server.url());

    Events events;
    cr::ModelRunner::Options options;
    options.workspace = ws;
    options.python = test_python();
    options.start_limit_s = 30.0;
    cr::ModelRunner runner(options);
    RunnerGuard guard{runner};
    runner.set_event_sink(&events);

    cb::RunStartRequest req;
    req.id = "fast-handshake";
    req.script = "scripts/fast_link.py";
    req.script_path = ws + "/" + req.script;
    cb::RunEntry entry;
    REQUIRE(!runner.start(req, &entry));
    CHECK(entry.state == "starting");

    // Wait deterministically for both State::open ("running") and initial CONTROLS (step 7).
    REQUIRE(runner.wait_for(
        [](const std::vector<cb::RunEntry>& runs) {
            const cb::RunEntry* e = find_run(runs, "fast-handshake");
            return e && e->state == "running" && e->step == 7;
        },
        caliper_test::scaled_wait(15000)));
    REQUIRE(events.wait_state("fast-handshake", "running", 15000));

    bool awaiting_attachment = false;
    const std::string attach_link = runner.frame(false, "", &awaiting_attachment);
    CHECK(attach_link == server.url());
    CHECK(awaiting_attachment);
    CHECK(runner.frame(true, attach_link, &awaiting_attachment).empty());
    CHECK_FALSE(awaiting_attachment);

    const auto listed = runner.list();
    REQUIRE(listed.size() == 1);
    CHECK(listed.front().attached);
    CHECK(listed.front().step == 7);

    cb::Error ctrl_err;
    cb::RunControl* control = runner.control_of("fast-handshake", &ctrl_err);
    REQUIRE_MESSAGE(control != nullptr, ctrl_err.message);
    const cb::RunState st = control->state();
    CHECK(st.attached);
    CHECK(st.control);
    REQUIRE(st.step.has_value());
    CHECK(*st.step == 7);
    CHECK(std::any_of(st.actions.begin(), st.actions.end(),
                      [](const cb::RunAction& a) { return a.name == "caliper.stop"; }));

    const auto states = events.states("fast-handshake");
    REQUIRE(states.size() >= 2);
    CHECK(states[0] == "starting");
    CHECK(states[1] == "running");

    cb::RunEntry stopped;
    REQUIRE(!runner.stop("fast-handshake", 0.0, &stopped));
    REQUIRE(runner.wait_for(state_is("fast-handshake", "exited"), caliper_test::scaled_wait(15000)));
    CHECK(runner.running_pids().empty());
}

TEST_CASE("runner startup poll: polls fast across link, connect, and controls then settles to idle") {
    const std::string ws = fresh_dir("startup_poll_cadence");
    fs::create_directories(ws + "/scripts");

    ControlledServer server(/*accept_immediately=*/false, /*send_controls_immediately=*/false, /*step=*/5);
    std::string err;
    REQUIRE_MESSAGE(server.start(&err), err);
    const std::string trigger = ws + "/ready.flag";
    write_link_script(ws + "/scripts/staged_link.py", server.url(), trigger);

    PassMonitor monitor;
    cr::ModelRunner::Options options;
    options.workspace = ws;
    options.python = test_python();
    options.start_limit_s = 30.0;
    options.before_pass = [&] { monitor.before_pass(); };
    cr::ModelRunner runner(options);
    RunnerGuard guard{runner};

    // Baseline idle cadence with no runs started (20 ms nominal wait).
    std::vector<double> idle_before;
    REQUIRE(monitor.collect(/*skip_passes=*/2, /*count=*/6, /*timeout_ms=*/15000, &idle_before));
    const double idle_before_median = median_of(idle_before);
    CHECK(idle_before_median >= 15.0);

    cb::RunStartRequest req;
    req.id = "staged-run";
    req.script = "scripts/staged_link.py";
    req.script_path = ws + "/" + req.script;
    cb::RunEntry entry;
    REQUIRE(!runner.start(req, &entry));
    CHECK(entry.state == "starting");

    // While trigger is absent, link.txt cannot exist yet: frame() reports awaiting_attachment.
    bool awaiting_attachment = false;
    CHECK(runner.frame(false, "", &awaiting_attachment).empty());
    CHECK(awaiting_attachment);

    // Phase 1: live starting process waiting for link.txt (!r.conn).
    std::vector<double> link_wait_dts;
    REQUIRE(monitor.collect(/*skip_passes=*/2, /*count=*/16, /*timeout_ms=*/15000, &link_wait_dts));
    CHECK(min_of(link_wait_dts) < 15.0);
    CHECK(min_of(link_wait_dts) < idle_before_median);

    // Allow the script to write link.txt; server holds the HTTP Upgrade request.
    {
        std::ofstream flag(trigger);
        flag << "go\n";
    }
    REQUIRE(server.wait_request(15000));

    // Phase 2: RunConnection::State::connecting before 101 Switching Protocols.
    std::vector<double> connecting_dts;
    REQUIRE(monitor.collect(/*skip_passes=*/2, /*count=*/16, /*timeout_ms=*/15000, &connecting_dts));
    CHECK(min_of(connecting_dts) < 15.0);
    CHECK(min_of(connecting_dts) < idle_before_median);

    // Accept the WebSocket upgrade; hold initial CONTROLS.
    server.release_accept();
    REQUIRE(server.wait_hello(15000));
    REQUIRE(runner.wait_for(state_is("staged-run", "running"), caliper_test::scaled_wait(15000)));
    CHECK(runner.frame(false, "") == server.url());

    // Phase 3: RunConnection::State::open while waiting for initial CONTROLS.
    std::vector<double> controls_wait_dts;
    REQUIRE(monitor.collect(/*skip_passes=*/2, /*count=*/16, /*timeout_ms=*/15000, &controls_wait_dts));
    CHECK(min_of(controls_wait_dts) < 15.0);
    CHECK(min_of(controls_wait_dts) < idle_before_median);

    // Deliver initial CONTROLS and verify immediate return to 20 ms idle cadence.
    server.release_controls();
    REQUIRE(server.wait_controls_sent(15000));
    REQUIRE(runner.wait_for(
        [](const std::vector<cb::RunEntry>& runs) {
            const cb::RunEntry* e = find_run(runs, "staged-run");
            return e && e->state == "running" && e->step == 5;
        },
        caliper_test::scaled_wait(15000)));

    std::vector<double> idle_after;
    REQUIRE(monitor.collect(/*skip_passes=*/2, /*count=*/6, /*timeout_ms=*/15000, &idle_after));
    CHECK(median_of(idle_after) >= 15.0);

    cb::RunEntry stopped;
    REQUIRE(!runner.stop("staged-run", 0.0, &stopped));
    REQUIRE(runner.wait_for(state_is("staged-run", "exited"), caliper_test::scaled_wait(15000)));
    CHECK(runner.running_pids().empty());
}

TEST_CASE("runner startup poll: stopping or failing a starting run settles back to idle cadence") {
    const std::string ws = fresh_dir("startup_poll_stop_and_fail");
    fs::create_directories(ws + "/scripts");

    {
        std::ofstream f(ws + "/scripts/wait_forever.py");
        f << "import threading\nthreading.Event().wait(60)\n";
    }
    write_link_script(ws + "/scripts/bad_link.py",
                      "http://10.0.0.2:12345/?token=invalid_remote_token_0123456789");

    PassMonitor monitor;
    cr::ModelRunner::Options options;
    options.workspace = ws;
    options.python = test_python();
    options.start_limit_s = 30.0;
    options.kill_grace_s = 1.0;
    options.before_pass = [&] { monitor.before_pass(); };
    cr::ModelRunner runner(options);
    RunnerGuard guard{runner};

    SUBCASE("stop during starting state returns loop to idle cadence") {
        cb::RunStartRequest req;
        req.id = "stop-early";
        req.script = "scripts/wait_forever.py";
        req.script_path = ws + "/" + req.script;
        cb::RunEntry entry;
        REQUIRE(!runner.start(req, &entry));
        CHECK(entry.state == "starting");

        std::vector<double> fast_dts;
        REQUIRE(monitor.collect(/*skip_passes=*/2, /*count=*/16, /*timeout_ms=*/15000, &fast_dts));
        CHECK(min_of(fast_dts) < 15.0);

        cb::RunEntry stopped;
        REQUIRE(!runner.stop("stop-early", 0.0, &stopped));
        REQUIRE(runner.wait_for(state_is("stop-early", "exited"), caliper_test::scaled_wait(15000)));
        CHECK(runner.running_pids().empty());

        std::vector<double> idle_dts;
        REQUIRE(monitor.collect(/*skip_passes=*/2, /*count=*/6, /*timeout_ms=*/15000, &idle_dts));
        CHECK(median_of(idle_dts) >= 15.0);
    }

    SUBCASE("invalid link.txt fails cleanly and returns loop to idle cadence") {
        cb::RunStartRequest req;
        req.id = "bad-link";
        req.script = "scripts/bad_link.py";
        req.script_path = ws + "/" + req.script;
        cb::RunEntry entry;
        REQUIRE(!runner.start(req, &entry));
        REQUIRE(runner.wait_for(state_is("bad-link", "failed"), caliper_test::scaled_wait(15000)));
        const auto listed = runner.list();
        REQUIRE(listed.size() == 1);
        REQUIRE(listed.front().error.has_value());
        CHECK(listed.front().error->find("not a link of this computer") != std::string::npos);
        CHECK(runner.running_pids().empty());

        std::vector<double> idle_dts;
        REQUIRE(monitor.collect(/*skip_passes=*/2, /*count=*/6, /*timeout_ms=*/15000, &idle_dts));
        CHECK(median_of(idle_dts) >= 15.0);
    }
}

TEST_CASE("runner startup poll: stand-in Caliper LIB run attaches and streams series") {
    const std::string python = CALIPER_RUNNER_TEST_PYTHON;
    if (python.empty()) {
        MESSAGE("skipped: the build names no Python that imports Caliper LIB");
        return;
    }
    const std::string ws = fresh_dir("startup_poll_stand_in");
    fs::create_directories(ws + "/scripts");
    fs::copy_file(CALIPER_RUNNER_STAND_IN, ws + "/scripts/stand_in_run.py");
    EnvRestore py_path("PYTHONPATH");
    py_path.set(CALIPER_RUNNER_PYTHONPATH);

    cr::ModelRunner::Options options;
    options.workspace = ws;
    options.python = python;
    options.start_limit_s = 60.0;
    cr::ModelRunner runner(options);
    RunnerGuard guard{runner};

    cb::RunStartRequest req;
    req.id = "fast-stand-in";
    req.script = "scripts/stand_in_run.py";
    req.script_path = ws + "/" + req.script;
    req.args = {"100000", "0.01"};
    req.params = json{{"lr", 0.05}};
    cb::RunEntry entry;
    REQUIRE(!runner.start(req, &entry));
    CHECK(entry.state == "starting");

    REQUIRE(runner.wait_for(state_is("fast-stand-in", "running"), caliper_test::scaled_wait(60000)));
    const std::string link = runner.frame(false, "");
    CHECK(link.rfind("http://127.0.0.1:", 0) == 0);
    CHECK(runner.frame(true, link).empty());
    CHECK(runner.list().at(0).attached);

    REQUIRE(runner.wait_for(
        [&](const auto&) {
            cb::ServedData data = runner.data_source()->read("run:fast-stand-in/loss", cb::ServedRequest());
            return !data.error && data.tensor.valid() && data.tensor.numel() >= 3;
        },
        caliper_test::scaled_wait(60000)));

    cb::RunEntry stopped;
    REQUIRE(!runner.stop("fast-stand-in", 10.0, &stopped));
    REQUIRE(runner.wait_for(state_is("fast-stand-in", "exited"), caliper_test::scaled_wait(60000)));
    CHECK(runner.running_pids().empty());
}
