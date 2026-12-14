// Tests of ModelRunner's fast startup attach polling (src/host/runner/model_runner.cpp):
// verifies exact poll wait durations (2 ms vs 20 ms) through ModelRunner::Options::on_poll_wait
// across link.txt wait, loopback WebSocket connect, and pre-CONTROLS open, then checks
// immediate return to 20 ms after CONTROLS, active stop, invalid link.txt, closed WebSocket,
// and startup_fast_poll_s expiry. Every wait timeout is a hang guard scaled by
// caliper_test::scaled_wait(), never a wall-clock speed bar or fixed sleep.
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
#include <cstddef>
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

constexpr int kFastPollMs = 2;
constexpr int kIdlePollMs = 20;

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

void touch_file(const std::string& path) {
    std::ofstream out(path);
    out << "go\n";
}

struct FileTouchGuard {
    std::string path;
    bool active = true;
    void trigger() {
        if (!active) return;
        active = false;
        touch_file(path);
    }
    ~FileTouchGuard() { trigger(); }
};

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

// Records exact wait durations reported by ModelRunner::Options::on_poll_wait
// using a condition variable (no wall-clock speed bars or fixed sleeps).
// Declare before ModelRunner so the runner's thread joins before destruction.
struct WaitMonitor {
    std::mutex m;
    std::condition_variable cv;
    std::vector<int> waits;

    void on_wait(int wait_ms) {
        {
            std::lock_guard<std::mutex> lock(m);
            waits.push_back(wait_ms);
        }
        cv.notify_all();
    }

    std::size_t seq() {
        std::lock_guard<std::mutex> lock(m);
        return waits.size();
    }

    // Hang guard: waits until `consecutive` adjacent waits at or after `from_seq`
    // all equal `expected_ms`. Sets *matched_end_seq to the index right after that streak.
    bool wait_for_consecutive(int expected_ms, std::size_t consecutive, std::size_t from_seq, int timeout_ms,
                              std::size_t* matched_end_seq = nullptr) {
        std::unique_lock<std::mutex> lock(m);
        std::size_t end_seq = 0;
        const auto has_run = [&] {
            std::size_t streak = 0;
            for (std::size_t i = from_seq; i < waits.size(); ++i) {
                if (waits[i] == expected_ms) {
                    if (++streak >= consecutive) {
                        end_seq = i + 1;
                        return true;
                    }
                } else {
                    streak = 0;
                }
            }
            return false;
        };
        const bool ok =
            cv.wait_for(lock, std::chrono::milliseconds(caliper_test::scaled_wait(timeout_ms)), has_run);
        if (ok && matched_end_seq) *matched_end_seq = end_seq;
        return ok;
    }

    // Hang guard: rechecks `pred()` on each runner poll wait without fixed sleeps.
    template <typename Pred>
    bool wait_until(Pred&& pred, int timeout_ms) {
        const auto deadline =
            std::chrono::steady_clock::now() + std::chrono::milliseconds(caliper_test::scaled_wait(timeout_ms));
        for (;;) {
            if (pred()) return true;
            std::unique_lock<std::mutex> lock(m);
            const std::size_t seen = waits.size();
            if (!cv.wait_until(lock, deadline, [&] { return waits.size() != seen; })) {
                lock.unlock();
                return pred();
            }
        }
    }

    std::vector<int> slice(std::size_t from_seq, std::size_t to_seq) {
        std::lock_guard<std::mutex> lock(m);
        const std::size_t a = std::min(from_seq, waits.size());
        const std::size_t b = std::min(std::max(a, to_seq), waits.size());
        return std::vector<int>(waits.begin() + static_cast<std::ptrdiff_t>(a),
                                waits.begin() + static_cast<std::ptrdiff_t>(b));
    }
};

struct Events final : cb::EventSink {
    WaitMonitor* monitor = nullptr;
    std::mutex m;
    std::condition_variable cv;
    std::vector<cb::Event> events;
    std::vector<std::size_t> event_seqs;

    explicit Events(WaitMonitor* wait_monitor = nullptr) : monitor(wait_monitor) {}

    std::uint64_t push(cb::Event e) override {
        // Read monitor sequence outside `m` so mutexes are never nested.
        const std::size_t seq = monitor ? monitor->seq() : 0;
        std::uint64_t count = 0;
        {
            std::lock_guard<std::mutex> lock(m);
            events.push_back(std::move(e));
            event_seqs.push_back(seq);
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

    bool wait_state(const std::string& run, const std::string& state, int timeout_ms,
                    std::size_t* seq_out = nullptr) {
        std::unique_lock<std::mutex> lock(m);
        std::size_t found_seq = 0;
        const bool ok =
            cv.wait_for(lock, std::chrono::milliseconds(caliper_test::scaled_wait(timeout_ms)), [&] {
                for (std::size_t i = 0; i < events.size(); ++i) {
                    if (events[i].fields.value("run", std::string()) == run &&
                        events[i].fields.value("state", std::string()) == state) {
                        found_seq = event_seqs[i];
                        return true;
                    }
                }
                return false;
            });
        if (ok && seq_out) *seq_out = found_seq;
        return ok;
    }
};

// In-process loopback wire-v3 server with explicit gates before accepting the
// WebSocket upgrade, before sending initial CONTROLS, and for closing the peer.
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

    void close_peer() {
        {
            std::lock_guard<std::mutex> lock(m_);
            close_peer_ = true;
        }
        server_.wake();
    }

    bool wait_peer_closed(int timeout_ms) {
        std::unique_lock<std::mutex> lock(m_);
        return cv_.wait_for(lock, std::chrono::milliseconds(caliper_test::scaled_wait(timeout_ms)),
                            [&] { return peer_closed_; });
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
        bool close_sent = false;
        for (;;) {
            bool stop_now = false;
            bool can_accept = false;
            bool can_controls = false;
            bool want_close_peer = false;
            {
                std::lock_guard<std::mutex> lock(m_);
                stop_now = stopping_;
                can_accept = allow_accept_;
                can_controls = allow_controls_;
                want_close_peer = close_peer_;
            }
            if (stop_now) break;
            if (pending_request != 0 && can_accept) {
                server_.accept(pending_request);
                pending_request = 0;
            }
            if (peer != 0 && want_close_peer && !close_sent) {
                server_.close(peer, caliper_net::kCloseGoingAway, "test peer close");
                close_sent = true;
            }
            if (peer != 0 && hello_seen && can_controls && !controls_sent && !close_sent) {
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
                } else if (event.type == caliper_net::Event::Type::Open) {
                    peer = event.conn;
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
                            want_close_peer = close_peer_;
                        }
                        cv_.notify_all();
                        if (want_close_peer && !close_sent) {
                            server_.close(peer, caliper_net::kCloseGoingAway, "test peer close");
                            close_sent = true;
                        } else if (can_controls && !controls_sent && !close_sent) {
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
                    if (event.conn == peer) {
                        peer = 0;
                        {
                            std::lock_guard<std::mutex> lock(m_);
                            peer_closed_ = true;
                        }
                        cv_.notify_all();
                    }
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
    bool close_peer_ = false;
    bool saw_request_ = false;
    bool saw_hello_ = false;
    bool sent_controls_ = false;
    bool peer_closed_ = false;
    std::uint64_t step_ = 1;
};

void write_link_script(const std::string& path, const std::string& url, const std::string& trigger_path = {}) {
    std::ofstream f(path);
    f << "import os, threading, time\n"
      << "trigger = " << json(trigger_path).dump() << "\n"
      << "if trigger:\n"
      << "    deadline = time.monotonic() + 300\n"
      << "    while not os.path.exists(trigger) and time.monotonic() < deadline:\n"
      << "        time.sleep(0.002)\n"
      << "link_file = os.environ['CALIPER_RUN_LINK_FILE']\n"
      << "with open(link_file + '.tmp', 'w', encoding='utf-8') as out:\n"
      << "    out.write(" << json(url).dump() << " + '\\n')\n"
      << "os.replace(link_file + '.tmp', link_file)\n"
      << "threading.Event().wait(300)\n";
}

void write_sigterm_trap_script(const std::string& path, const std::string& ready_path,
                               const std::string& sigterm_path, const std::string& release_path) {
    std::ofstream f(path);
    f << "import os, signal, threading, time\n"
      << "ready_path = " << json(ready_path).dump() << "\n"
      << "sigterm_path = " << json(sigterm_path).dump() << "\n"
      << "release_path = " << json(release_path).dump() << "\n"
      << "got_term = threading.Event()\n"
      << "def handle_term(signum, frame):\n"
      << "    got_term.set()\n"
      << "signal.signal(signal.SIGTERM, handle_term)\n"
      << "with open(ready_path + '.tmp', 'w', encoding='utf-8') as out:\n"
      << "    out.write('ready\\n')\n"
      << "os.replace(ready_path + '.tmp', ready_path)\n"
      << "if got_term.wait(300):\n"
      << "    with open(sigterm_path + '.tmp', 'w', encoding='utf-8') as out:\n"
      << "        out.write('term\\n')\n"
      << "    os.replace(sigterm_path + '.tmp', sigterm_path)\n"
      << "    deadline = time.monotonic() + 300\n"
      << "    while not os.path.exists(release_path) and time.monotonic() < deadline:\n"
      << "        time.sleep(0.005)\n";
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
    options.start_limit_s = caliper_test::scaled_wait(120.0);
    options.startup_fast_poll_s = caliper_test::scaled_wait(15.0);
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

    // Check presence rather than fixed index order: start() unlocks s.m before push_events(),
    // so the runner thread can emit "running" before start() finishes pushing "starting".
    const auto states = events.states("fast-handshake");
    REQUIRE(states.size() >= 2);
    CHECK(std::find(states.begin(), states.end(), "starting") != states.end());
    CHECK(std::find(states.begin(), states.end(), "running") != states.end());
    CHECK(std::find(states.begin(), states.end(), "failed") == states.end());

    cb::RunEntry stopped;
    REQUIRE(!runner.stop("fast-handshake", 0.0, &stopped));
    REQUIRE(runner.wait_for(state_is("fast-handshake", "exited"), caliper_test::scaled_wait(15000)));
    CHECK(runner.running_pids().empty());
}

TEST_CASE("runner startup poll: selects 2 ms across link, connect, and controls then settles to 20 ms") {
    const std::string ws = fresh_dir("startup_poll_cadence");
    fs::create_directories(ws + "/scripts");

    ControlledServer server(/*accept_immediately=*/false, /*send_controls_immediately=*/false, /*step=*/5);
    std::string err;
    REQUIRE_MESSAGE(server.start(&err), err);
    const std::string trigger = ws + "/ready.flag";
    write_link_script(ws + "/scripts/staged_link.py", server.url(), trigger);

    WaitMonitor monitor;
    Events events(&monitor);
    cr::ModelRunner::Options options;
    options.workspace = ws;
    options.python = test_python();
    options.start_limit_s = caliper_test::scaled_wait(120.0);
    options.startup_fast_poll_s = caliper_test::scaled_wait(15.0);
    options.on_poll_wait = [&](int wait_ms) { monitor.on_wait(wait_ms); };
    cr::ModelRunner runner(options);
    RunnerGuard guard{runner};
    runner.set_event_sink(&events);

    // Baseline idle wait with no runs started (exact 20 ms).
    std::size_t idle_before_end = 0;
    REQUIRE(monitor.wait_for_consecutive(kIdlePollMs, /*consecutive=*/2, /*from_seq=*/0, /*timeout_ms=*/15000,
                                         &idle_before_end));
    for (int w : monitor.slice(0, idle_before_end)) CHECK(w == kIdlePollMs);

    const std::size_t before_start = monitor.seq();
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

    // Phase 1: live starting process waiting for link.txt (!r.conn) selects exact 2 ms.
    REQUIRE(monitor.wait_for_consecutive(kFastPollMs, /*consecutive=*/2, before_start, /*timeout_ms=*/15000));

    // Allow the script to write link.txt; server holds the HTTP Upgrade request briefly.
    touch_file(trigger);
    REQUIRE(server.wait_request(15000));

    // Phase 2: RunConnection::State::connecting before 101 Switching Protocols selects 2 ms.
    // Release the upgrade right after observing 2 ms so we stay far inside header_timeout_ms (10 s).
    const std::size_t after_request = monitor.seq();
    std::size_t connecting_end = 0;
    REQUIRE(monitor.wait_for_consecutive(kFastPollMs, /*consecutive=*/2, after_request, /*timeout_ms=*/15000,
                                         &connecting_end));
    for (int w : monitor.slice(after_request, connecting_end)) CHECK(w == kFastPollMs);

    // Accept the WebSocket upgrade; hold initial CONTROLS.
    server.release_accept();
    REQUIRE(server.wait_hello(15000));
    std::size_t running_seq = 0;
    REQUIRE(events.wait_state("staged-run", "running", 15000, &running_seq));
    REQUIRE(runner.wait_for(state_is("staged-run", "running"), caliper_test::scaled_wait(15000)));
    CHECK(runner.frame(false, "") == server.url());

    // Phase 3: RunConnection::State::open while waiting for initial CONTROLS selects 2 ms.
    // running_seq was captured synchronously on the runner thread when "running" fired,
    // so every wait at or after running_seq occurred strictly after State::open.
    std::size_t controls_wait_end = 0;
    REQUIRE(monitor.wait_for_consecutive(kFastPollMs, /*consecutive=*/2, running_seq, /*timeout_ms=*/15000,
                                         &controls_wait_end));
    for (int w : monitor.slice(running_seq, controls_wait_end)) CHECK(w == kFastPollMs);

    // Deliver initial CONTROLS and verify immediate return to 20 ms idle wait.
    server.release_controls();
    REQUIRE(server.wait_controls_sent(15000));
    REQUIRE(runner.wait_for(
        [](const std::vector<cb::RunEntry>& runs) {
            const cb::RunEntry* e = find_run(runs, "staged-run");
            return e && e->state == "running" && e->step == 5;
        },
        caliper_test::scaled_wait(15000)));

    const std::size_t after_controls = monitor.seq();
    REQUIRE(monitor.wait_for_consecutive(kIdlePollMs, /*consecutive=*/2, after_controls, /*timeout_ms=*/15000));

    cb::RunEntry stopped;
    REQUIRE(!runner.stop("staged-run", 0.0, &stopped));
    REQUIRE(runner.wait_for(state_is("staged-run", "exited"), caliper_test::scaled_wait(15000)));
    CHECK(runner.running_pids().empty());
}

TEST_CASE("runner startup poll: stopping, failing, and closing settle back to 20 ms") {
    const std::string ws = fresh_dir("startup_poll_guards");
    fs::create_directories(ws + "/scripts");

    SUBCASE("active stop while child traps SIGTERM drops wait to 20 ms before exit") {
        const std::string ready_file = ws + "/trap_ready.flag";
        const std::string sigterm_file = ws + "/trap_sigterm.flag";
        const std::string release_file = ws + "/trap_release.flag";
        write_sigterm_trap_script(ws + "/scripts/trap_sigterm.py", ready_file, sigterm_file, release_file);

        WaitMonitor monitor;
        cr::ModelRunner::Options options;
        options.workspace = ws;
        options.python = test_python();
        options.start_limit_s = caliper_test::scaled_wait(120.0);
        options.startup_fast_poll_s = caliper_test::scaled_wait(15.0);
        options.kill_grace_s = caliper_test::scaled_wait(15.0);
        options.on_poll_wait = [&](int wait_ms) { monitor.on_wait(wait_ms); };
        cr::ModelRunner runner(options);
        RunnerGuard guard{runner};
        // Declared after RunnerGuard so release_file is touched before shutdown() waits.
        FileTouchGuard release_guard{release_file};

        const std::size_t before_start = monitor.seq();
        cb::RunStartRequest req;
        req.id = "stop-trapped";
        req.script = "scripts/trap_sigterm.py";
        req.script_path = ws + "/" + req.script;
        cb::RunEntry entry;
        REQUIRE(!runner.start(req, &entry));
        CHECK(entry.state == "starting");

        REQUIRE(monitor.wait_until(
            [&] {
                std::error_code ec;
                return fs::exists(ready_file, ec);
            },
            15000));
        REQUIRE(monitor.wait_for_consecutive(kFastPollMs, /*consecutive=*/2, before_start, /*timeout_ms=*/15000));

        cb::RunEntry stopped;
        REQUIRE(!runner.stop("stop-trapped", 0.0, &stopped));
        CHECK(stopped.stopping);
        CHECK(stopped.state == "starting");

        // Confirm the child received SIGTERM and stays alive while stopping.
        REQUIRE(monitor.wait_until(
            [&] {
                std::error_code ec;
                return fs::exists(sigterm_file, ec);
            },
            15000));

        const std::size_t after_sigterm = monitor.seq();
        REQUIRE(monitor.wait_for_consecutive(kIdlePollMs, /*consecutive=*/2, after_sigterm, /*timeout_ms=*/15000));

        // Verify the drop to 20 ms happened while the child is still alive and stopping (not exited).
        const auto listed = runner.list();
        REQUIRE(listed.size() == 1);
        CHECK(listed.front().state == "starting");
        CHECK(listed.front().stopping);
        CHECK(runner.running_pids().size() == 1);

        release_guard.trigger();
        REQUIRE(runner.wait_for(state_is("stop-trapped", "exited"), caliper_test::scaled_wait(15000)));
        CHECK(runner.running_pids().empty());
    }

    SUBCASE("invalid link.txt fails cleanly and returns loop to 20 ms") {
        write_link_script(ws + "/scripts/bad_link.py",
                          "http://10.0.0.2:12345/?token=invalid_remote_token_0123456789");

        WaitMonitor monitor;
        cr::ModelRunner::Options options;
        options.workspace = ws;
        options.python = test_python();
        options.start_limit_s = caliper_test::scaled_wait(120.0);
        options.startup_fast_poll_s = caliper_test::scaled_wait(15.0);
        options.kill_grace_s = caliper_test::scaled_wait(2.0);
        options.on_poll_wait = [&](int wait_ms) { monitor.on_wait(wait_ms); };
        cr::ModelRunner runner(options);
        RunnerGuard guard{runner};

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

        const std::size_t after_fail = monitor.seq();
        REQUIRE(monitor.wait_for_consecutive(kIdlePollMs, /*consecutive=*/2, after_fail, /*timeout_ms=*/15000));
    }

    SUBCASE("closed WebSocket while child stays alive drops wait to 20 ms") {
        ControlledServer server(/*accept_immediately=*/true, /*send_controls_immediately=*/false, /*step=*/11);
        std::string err;
        REQUIRE_MESSAGE(server.start(&err), err);
        write_link_script(ws + "/scripts/closed_ws.py", server.url());

        WaitMonitor monitor;
        Events events(&monitor);
        cr::ModelRunner::Options options;
        options.workspace = ws;
        options.python = test_python();
        options.start_limit_s = caliper_test::scaled_wait(120.0);
        options.startup_fast_poll_s = caliper_test::scaled_wait(15.0);
        options.on_poll_wait = [&](int wait_ms) { monitor.on_wait(wait_ms); };
        cr::ModelRunner runner(options);
        RunnerGuard guard{runner};
        runner.set_event_sink(&events);

        cb::RunStartRequest req;
        req.id = "closed-ws";
        req.script = "scripts/closed_ws.py";
        req.script_path = ws + "/" + req.script;
        cb::RunEntry entry;
        REQUIRE(!runner.start(req, &entry));

        REQUIRE(server.wait_hello(15000));
        std::size_t running_seq = 0;
        REQUIRE(events.wait_state("closed-ws", "running", 15000, &running_seq));
        REQUIRE(monitor.wait_for_consecutive(kFastPollMs, /*consecutive=*/2, running_seq, /*timeout_ms=*/15000));

        // Close the WebSocket from the server side while the Python child remains alive.
        server.close_peer();
        REQUIRE(server.wait_peer_closed(15000));
        REQUIRE(runner.wait_for(
            [&](const std::vector<cb::RunEntry>&) {
                cb::Error ctrl_err;
                return runner.control_of("closed-ws", &ctrl_err) == nullptr;
            },
            caliper_test::scaled_wait(15000)));

        const std::size_t after_closed = monitor.seq();
        REQUIRE(monitor.wait_for_consecutive(kIdlePollMs, /*consecutive=*/2, after_closed, /*timeout_ms=*/15000));

        // Child process is still alive and non-stopping; State::closed alone ended fast polling.
        const auto listed = runner.list();
        REQUIRE(listed.size() == 1);
        CHECK(listed.front().state == "running");
        CHECK_FALSE(listed.front().stopping);
        CHECK(runner.running_pids().size() == 1);

        cb::RunEntry stopped;
        REQUIRE(!runner.stop("closed-ws", 0.0, &stopped));
        REQUIRE(runner.wait_for(state_is("closed-ws", "exited"), caliper_test::scaled_wait(15000)));
        CHECK(runner.running_pids().empty());
    }
}

TEST_CASE("runner startup poll: startup_fast_poll_s caps both link wait and pre-CONTROLS open") {
    const std::string ws = fresh_dir("startup_poll_window_expiry");
    fs::create_directories(ws + "/scripts");

    ControlledServer server(/*accept_immediately=*/false, /*send_controls_immediately=*/false, /*step=*/9);
    std::string err;
    REQUIRE_MESSAGE(server.start(&err), err);
    const std::string trigger = ws + "/link_trigger.flag";
    write_link_script(ws + "/scripts/delayed_link.py", server.url(), trigger);

    WaitMonitor monitor;
    Events events(&monitor);
    cr::ModelRunner::Options options;
    options.workspace = ws;
    options.python = test_python();
    // Large start_limit_s (as used for installed demos) must never hold 2 ms polling past startup_fast_poll_s.
    options.start_limit_s = caliper_test::scaled_wait(1800.0);
    options.startup_fast_poll_s = caliper_test::scaled_wait(0.05);
    options.on_poll_wait = [&](int wait_ms) { monitor.on_wait(wait_ms); };
    cr::ModelRunner runner(options);
    RunnerGuard guard{runner};
    runner.set_event_sink(&events);

    REQUIRE(monitor.wait_for_consecutive(kIdlePollMs, /*consecutive=*/2, /*from_seq=*/0, /*timeout_ms=*/15000));

    // Part 1: !r.conn link wait enters 2 ms, then expires back to 20 ms while the run stays alive.
    const std::size_t before_start = monitor.seq();
    cb::RunStartRequest req;
    req.id = "window-expiry";
    req.script = "scripts/delayed_link.py";
    req.script_path = ws + "/" + req.script;
    cb::RunEntry entry;
    REQUIRE(!runner.start(req, &entry));
    CHECK(entry.state == "starting");

    std::size_t link_fast_end = 0;
    REQUIRE(monitor.wait_for_consecutive(kFastPollMs, /*consecutive=*/1, before_start, /*timeout_ms=*/15000,
                                         &link_fast_end));
    REQUIRE(monitor.wait_for_consecutive(kIdlePollMs, /*consecutive=*/2, link_fast_end, /*timeout_ms=*/15000));

    {
        const auto listed = runner.list();
        REQUIRE(listed.size() == 1);
        CHECK(listed.front().state == "starting");
        CHECK_FALSE(listed.front().error.has_value());
        CHECK(runner.running_pids().size() == 1);
    }

    // Part 2: once link.txt arrives later, State::connecting and State::open (pre-CONTROLS)
    // poll at 2 ms, then State::open expires back to 20 ms when no CONTROLS frame arrives.
    touch_file(trigger);
    REQUIRE(server.wait_request(15000));
    const std::size_t after_request = monitor.seq();
    REQUIRE(monitor.wait_for_consecutive(kFastPollMs, /*consecutive=*/1, after_request, /*timeout_ms=*/15000));

    server.release_accept();
    REQUIRE(server.wait_hello(15000));
    std::size_t running_seq = 0;
    REQUIRE(events.wait_state("window-expiry", "running", 15000, &running_seq));

    std::size_t open_fast_end = 0;
    REQUIRE(monitor.wait_for_consecutive(kFastPollMs, /*consecutive=*/1, running_seq, /*timeout_ms=*/15000,
                                         &open_fast_end));
    REQUIRE(monitor.wait_for_consecutive(kIdlePollMs, /*consecutive=*/2, open_fast_end, /*timeout_ms=*/15000));

    {
        const auto listed = runner.list();
        REQUIRE(listed.size() == 1);
        CHECK(listed.front().state == "running");
        CHECK(runner.running_pids().size() == 1);
        cb::Error ctrl_err;
        cb::RunControl* control = runner.control_of("window-expiry", &ctrl_err);
        REQUIRE_MESSAGE(control != nullptr, ctrl_err.message);
        const cb::RunState st = control->state();
        CHECK(st.attached);
        CHECK_FALSE(st.control);
    }

    cb::RunEntry stopped;
    REQUIRE(!runner.stop("window-expiry", 0.0, &stopped));
    REQUIRE(runner.wait_for(state_is("window-expiry", "exited"), caliper_test::scaled_wait(15000)));
    CHECK(runner.running_pids().empty());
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
    options.start_limit_s = caliper_test::scaled_wait(60.0);
    options.startup_fast_poll_s = caliper_test::scaled_wait(15.0);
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
    REQUIRE(!runner.stop("fast-stand-in", caliper_test::scaled_wait(10.0), &stopped));
    REQUIRE(runner.wait_for(state_is("fast-stand-in", "exited"), caliper_test::scaled_wait(60000)));
    CHECK(runner.running_pids().empty());
}
