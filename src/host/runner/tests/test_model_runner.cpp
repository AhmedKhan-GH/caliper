// Tests of the model runner (src/host/runner/model_runner.h,
// design/hosted-runs.md): the child processes, the stream links, and managed
// runs of the stand-in script tests/stand_in_run.py, which follows the
// process contract with Caliper LIB: a start, the run sources, the run
// control through the runner's connection, a fork from a checkpoint with a
// lower learning rate whose loss continues from its parent's, a stop of both,
// a start that writes no link, a stop of a fork that waits for its
// checkpoint, a script that ends with another code than 0 during a stop
// (failed) and one that the runner ends after the limit (stopped), a fork
// whose parent exits just after its checkpoint reply, the end of the child's
// whole process group, the size limit and the mode of output.log, and no
// child left at the end. Every wait waits on the runner's state, never on a
// fixed sleep, and every child is ended by its own process id, also when a
// check fails. Where a slow machine could change the order of two events, a
// gate holds the runner's passes (PassGate) and forces the order.
// Every wait timeout in this file (runner.wait_for, child->wait, PassGate,
// and the poll loops) is a hang guard that stops a stuck test, not a speed
// bar.
#include "../../../app_paths.h"
#include "../../../caliper_codes.gen.h"
#include "../../env_gen.h"
#include "runner/child_process.h"
#include "runner/model_runner.h"
#include "runner/run_connection.h"
#include "net/wire.h"
#include "net/ws.h"
#include "../../../../tests/probe_metadata.h"
#include "../../../../tests/intervention_metadata.h"

#include <caliper_builder/session/events.h>
#include <caliper_builder/session/session.h>
#include <caliper_builder/commands/command_table.h>
#include <caliper_builder/commands/schema.h>

#include <doctest/doctest.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <csignal>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <mutex>
#include <optional>
#include <sstream>
#include <thread>

#include <arpa/inet.h>
#include <netinet/in.h>
#include <signal.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <unistd.h>

namespace cb = caliper_builder;
namespace cr = caliper_runner;
namespace fs = std::filesystem;
using nlohmann::json;

TEST_CASE("runner: native interpretation validation and protocol errors need no model") {
    namespace wire = caliper_net::wire;
    caliper_net::Server server;
    std::string why;
    REQUIRE(server.listen(0, &why));
    cr::RunConnection connection;
    REQUIRE(connection.open("ws://127.0.0.1:" + std::to_string(server.port()) +
        "/v3/stream?token=native_fixture_0123456789", &why));
    caliper_net::ConnId peer = 0;
    std::uint32_t pong = 0;
    bool closure_announced = false;
    std::vector<wire::Control> received;
    const auto send = [&](const wire::Message& message) {
        std::vector<std::uint8_t> bytes;
        REQUIRE(wire::encode(message, &bytes));
        REQUIRE(server.send(peer, bytes.data(), bytes.size()));
    };
    const auto pump = [&] {
        const auto state_before = connection.state();
        const bool first_change = connection.poll(0);
        for (auto& event : server.poll(5)) {
            if (event.type == caliper_net::Event::Type::Request) REQUIRE(server.accept(event.conn));
            if (event.type != caliper_net::Event::Type::Message) continue;
            peer = event.conn;
            wire::Message message;
            REQUIRE(wire::decode(event.data.data(), event.data.size(), &message).ok());
            if (std::holds_alternative<wire::Hello>(message)) {
                wire::Welcome welcome;
                welcome.role = CALIPER_NET_ROLE_PRODUCER;
                welcome.session = wire::Identity{"native-fixture", "fixture.py", 1, 1}.to_json();
                welcome.capabilities = {CALIPER_NET_CAP_INTERPRETATION, CALIPER_NET_CAP_CONTROLS};
                welcome.control = true;
                send(welcome);
            } else if (auto* control = std::get_if<wire::Control>(&message)) received.push_back(*control);
            else if (auto* reply = std::get_if<wire::Pong>(&message)) pong = reply->nonce;
        }
        const bool last_change = connection.poll(5);
        if (state_before != cr::RunConnection::State::closed && connection.state() == cr::RunConnection::State::closed)
            closure_announced = first_change || last_change;
    };
    // Hang guard: stops a stuck loopback exchange, not a speed bar.
    const auto until = [&](const std::function<bool()>& ready) {
        for (unsigned i = 0; i < 200 && !ready(); ++i) pump();
        REQUIRE(ready());
    };
    until([&] { return !connection.session().empty(); });
    CHECK(connection.send_control(CALIPER_NET_OP_SET, "prompt", json(std::string("\xc3\x28", 2)), 0, &why) == 0);
    CHECK(why.find("UTF-8") != std::string::npos);
    const auto raw_reply = [&](const caliper_net::Json& meta) {
        std::vector<std::uint8_t> bytes;
        REQUIRE(wire::encode_frame(CALIPER_NET_MSG_CONTROL_REPLY, meta, {}, &bytes));
        REQUIRE(server.send(peer, bytes.data(), bytes.size()));
    };
    std::string prompt;
    for (unsigned i = 0; i < 2048; ++i) prompt += "\xc3\xa9";
    for (const auto& invalid : {std::string("a\0b", 3), prompt + "\xc3\xa9", std::string("\xc3\x28", 2)}) {
        const auto result = connection.interpret("trace.run", {{"prompt", invalid}}, 0);
        REQUIRE(result.contains("error"));
        CHECK(result["error"]["code"] == "interpret.refused");
        CHECK(result["error"]["message"].get<std::string>().size() <= CALIPER_NET_TEXT_MAX);
    }
    const auto queued = connection.interpret("trace.run", {{"prompt", prompt}}, 0);
    REQUIRE(queued.contains("request_id"));
    const auto id = queued["request_id"].get<std::uint32_t>();
    CHECK(connection.interpret("trace.run", json::object(), id + 1)["error"]["code"] == "interpret.unknown_request");
    CHECK(connection.interpret("trace.validate", json::object(), id)["error"]["code"] == "interpret.unknown_request");
    CHECK(connection.interpret("trace.run", {{"prompt", "new"}}, id)["error"]["code"] == "command.invalid_args");
    until([&] { return !received.empty(); });
    REQUIRE(received.size() == 1);
    CHECK(received.front().request_id == id);
    CHECK(received.front().interpretation.find("params")->find("prompt")->as_string() == prompt);
    std::size_t expected_received = 1;
    SUBCASE("text parameters require the producer capability") {
        expected_received = 3;
        wire::Controls controls;
        controls.run = caliper_net::Json::object();
        controls.run.set("state", "running");
        controls.run.set("step", 1);
        auto parameter = caliper_net::Json::object();
        parameter.set("name", "prompt");
        parameter.set("type", "text");
        parameter.set("value", "initial");
        controls.params.push(parameter);
        send(controls);
        until([&] { return !connection.controls().is_null(); });
        for (const auto& value : {std::string("short"), std::string(), prompt}) {
            CHECK(connection.send_control("set", "prompt", value, 0, &why) == 0);
            CHECK(why.find("text_params") != std::string::npos);
        }
        const auto choice = connection.send_control("set", "choice", "line\n\tbreak", 0, &why);
        REQUIRE(choice != 0);
        until([&] { return received.size() == 2; });
        wire::Welcome welcome;
        welcome.role = CALIPER_NET_ROLE_PRODUCER;
        welcome.session = wire::Identity{"native-fixture", "fixture.py", 1, 1}.to_json();
        welcome.capabilities = {CALIPER_NET_CAP_INTERPRETATION, CALIPER_NET_CAP_CONTROLS, CALIPER_NET_CAP_TEXT_PARAMS};
        welcome.control = true;
        send(welcome);
        send(wire::Ping{19});
        until([&] { return pong == 19; });
        REQUIRE(connection.send_control("set", "prompt", prompt, 0, &why) != 0);
        until([&] { return received.size() == 3; });
        CHECK(received.back().value.as_string() == prompt);
        wire::Error error;
        error.in_reply_to = CALIPER_NET_MSG_CONTROL;
        error.request_id = id;
        error.code = CALIPER_NET_ERR_BAD_REQUEST;
        error.message = "The fixture ended this request.";
        send(error);
    }
    SUBCASE("CONTROL ERROR") {
        wire::Error error;
        error.in_reply_to = CALIPER_NET_MSG_CONTROL;
        error.request_id = id;
        error.code = CALIPER_NET_ERR_BAD_REQUEST;
        error.message = "The fixture refused this request.";
        send(error);
    }
    SUBCASE("malformed CONTROL_REPLY") {
        auto meta = caliper_net::Json::object();
        meta.set("request_id", id); meta.set("op", "interpret"); meta.set("status", "ok");
        raw_reply(meta);
    }
    SUBCASE("malformed CONTROL_REPLY without an operation") {
        auto meta = caliper_net::Json::object();
        meta.set("request_id", id); meta.set("status", "ok");
        raw_reply(meta);
    }
    SUBCASE("malformed CONTROL_REPLY with a non-string operation") {
        auto meta = caliper_net::Json::object();
        meta.set("request_id", id); meta.set("op", 7); meta.set("status", "ok");
        raw_reply(meta);
    }
    SUBCASE("malformed CONTROL_REPLY with an empty operation") {
        auto meta = caliper_net::Json::object();
        meta.set("request_id", id); meta.set("op", ""); meta.set("status", "ok");
        raw_reply(meta);
    }
    SUBCASE("malformed CONTROL_REPLY without a usable request ID") {
        auto meta = caliper_net::Json::object();
        meta.set("request_id", "invalid"); meta.set("op", "interpret"); meta.set("status", "ok");
        raw_reply(meta);
    }
    SUBCASE("unrelated errors preserve the pending request") {
        for (const auto& request : {caliper_net::Json(id + 100), caliper_net::Json("invalid"), caliper_net::Json()}) {
            auto meta = caliper_net::Json::object();
            if (!request.is_null()) meta.set("request_id", request);
            meta.set("status", "invalid");
            raw_reply(meta);
        }
        for (const auto* op : {"set", "run", "pause", "intervene"}) {
            for (const auto& request : {caliper_net::Json(id), caliper_net::Json("invalid"), caliper_net::Json()}) {
                auto meta = caliper_net::Json::object();
                if (!request.is_null()) meta.set("request_id", request);
                meta.set("op", op); meta.set("status", "invalid");
                raw_reply(meta);
            }
        }
        wire::Error error;
        error.code = CALIPER_NET_ERR_BAD_REQUEST;
        error.message = "The fixture refused an unrelated message.";
        send(error);
        error.in_reply_to = CALIPER_NET_MSG_CONTROL;
        send(error);
        error.request_id = id;
        error.sub = 1;
        send(error);
        send(wire::Ping{17});
        until([&] { return pong == 17; });
        CHECK(connection.interpret("trace.run", json::object(), id) == queued);
        error.sub.reset();
        send(error);
    }
    SUBCASE("BYE ends pending queries before the socket closes") {
        send(wire::Bye{CALIPER_NET_BYE_NORMAL, "The fixture ended."});
        until([&] { return connection.state() == cr::RunConnection::State::closed; });
        CHECK(closure_announced);
        CHECK(connection.interpret("trace.run", json::object(), id)["error"]["code"] == "run.not_attached");
        return;
    }
    until([&] { return connection.interpret("trace.run", json::object(), id).contains("error"); });
    const auto final = connection.interpret("trace.run", json::object(), id);
    CHECK(final["error"]["code"] == CALIPER_NET_ERR_BAD_REQUEST);
    wire::ControlReply late;
    late.request_id = id; late.op = CALIPER_NET_OP_INTERPRET; late.status = "queued";
    send(late);
    pump();
    CHECK(connection.interpret("trace.run", json::object(), id) == final);
    connection.close();
    CHECK(connection.interpret("trace.status", json::object(), 0)["error"]["code"] == "run.not_attached");
    REQUIRE(connection.open("ws://127.0.0.1:" + std::to_string(server.port()) +
        "/v3/stream?token=native_fixture_0123456789", &why));
    until([&] { return connection.interpret("trace.run", json::object(), id).value("error", json::object())
        .value("code", std::string()) == "interpret.unknown_request"; });
    CHECK(received.size() == expected_received);
}

namespace {

std::string fresh_dir(const std::string& name) {
    const char* root = std::getenv(caliper_env::kRunnerTestTmp);
    const fs::path p = fs::path(root && *root ? root : CALIPER_RUNNER_TEST_TMP) / name;
    std::error_code ec;
    fs::remove_all(p, ec);
    fs::create_directories(p);
    return fs::canonical(p).u8string();
}

std::string read_file(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    std::stringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

// A workspace with the stand-in script, and the Python that runs it.
struct Workspace {
    std::string ws;
    std::string python = CALIPER_RUNNER_TEST_PYTHON;
    explicit Workspace(const std::string& name) {
        ws = fresh_dir(name);
        fs::create_directories(ws + "/scripts");
        fs::copy_file(CALIPER_RUNNER_STAND_IN, ws + "/scripts/stand_in_run.py");
        // The children import Caliper LIB from this checkout.
        setenv("PYTHONPATH", CALIPER_RUNNER_PYTHONPATH, 1);
    }
    cb::RunStartRequest start(std::vector<std::string> args, json params = json::object(), std::string id = {}) const {
        cb::RunStartRequest r;
        r.script_path = ws + "/scripts/stand_in_run.py";
        r.script = "scripts/stand_in_run.py";
        r.args = std::move(args);
        r.params = std::move(params);
        r.id = std::move(id);
        return r;
    }
};

// A sink that keeps the events.
struct Events final : cb::EventSink {
    std::mutex m;
    std::vector<cb::Event> events;
    std::uint64_t push(cb::Event e) override {
        std::lock_guard<std::mutex> lock(m);
        events.push_back(std::move(e));
        return events.size();
    }
    std::vector<std::string> states(const std::string& run) {
        std::lock_guard<std::mutex> lock(m);
        std::vector<std::string> out;
        for (const auto& e : events)
            if (e.fields.value("run", std::string()) == run) out.push_back(e.fields.value("state", std::string()));
        return out;
    }
};

const cb::RunEntry* find(const std::vector<cb::RunEntry>& runs, const std::string& id) {
    for (const auto& e : runs)
        if (e.id == id) return &e;
    return nullptr;
}

// Predicate for runner.wait_for. Every caller timeout is a hang guard, not a speed bar.
auto state_is(const std::string& id, const std::string& state) {
    return [id, state](const std::vector<cb::RunEntry>& runs) {
        const cb::RunEntry* e = find(runs, id);
        return e && e->state == state;
    };
}

// The values of a run source, or none.
std::vector<float> values_of(cr::ModelRunner& runner, const std::string& id) {
    cb::ServedData d = runner.data_source()->read(id, cb::ServedRequest());
    std::vector<float> out;
    if (d.error || !d.tensor.valid()) return out;
    for (std::uint64_t i = 0; i < d.tensor.numel(); ++i) out.push_back(static_cast<float>(d.tensor.element(i)));
    return out;
}

// Holds the runner's passes (ModelRunner::Options::before_pass): from the
// pass close_at on, the runner's thread waits before each pass until open()
// or step(). Declare it before the runner, so that it outlives the runner's
// thread.
struct PassGate {
    std::mutex m;
    std::condition_variable cv;
    std::uint64_t passes = 0;
    std::uint64_t close_at = 0;   // 0: open
    std::uint64_t holds = 0;      // how often the runner's thread began to wait
    void before_pass() {
        std::unique_lock<std::mutex> lock(m);
        ++passes;
        if (close_at == 0 || passes < close_at) return;
        ++holds;
        cv.notify_all();
        cv.wait(lock, [&] { return close_at == 0 || passes < close_at; });
    }
    // Holds the runner's thread before its next pass, and returns once it waits.
    bool hold(int timeout_ms) { return let_through(timeout_ms); }
    // Lets exactly one pass of the held runner run, and returns once the
    // runner's thread waits before the next one.
    bool step(int timeout_ms) { return let_through(timeout_ms); }
    // Hang guard: timeout_ms stops a stuck gate wait, not a speed bar.
    bool let_through(int timeout_ms) {
        std::unique_lock<std::mutex> lock(m);
        const std::uint64_t before = holds;
        close_at = passes + 1;
        cv.notify_all();
        return cv.wait_for(lock, std::chrono::milliseconds(timeout_ms), [&] { return holds > before; });
    }
    void open() {
        std::lock_guard<std::mutex> lock(m);
        close_at = 0;
        cv.notify_all();
    }
};

}  // namespace

TEST_CASE("runner: a child process writes its output to the file and reports its exit code") {
    const std::string dir = fresh_dir("child");
    cr::ChildSpec spec;
    spec.program = "/bin/sh";
    spec.args = {"-c", "echo out; echo err 1>&2; echo \"$RUNNER_TEST_VALUE\"; pwd; exit 3"};
    spec.env = {{"RUNNER_TEST_VALUE", "from the runner"}, {"PATH", "/usr/bin:/bin"}};
    spec.cwd = dir;
    spec.output = dir + "/output.log";
    std::string err;
    auto child = cr::start_child(spec, &err);
    REQUIRE_MESSAGE(child, err);
    std::int64_t code = 0;
    REQUIRE(child->wait(10000, &code));   // hang guard
    CHECK(code == 3);
    const std::string out = read_file(spec.output);
    CHECK(out.find("out\n") != std::string::npos);
    CHECK(out.find("err\n") != std::string::npos);
    CHECK(out.find("from the runner\n") != std::string::npos);
    CHECK(out.find(dir) != std::string::npos);
    // Only the person who runs the app reads the output.
    CHECK((fs::status(spec.output).permissions() & fs::perms::all) == (fs::perms::owner_read | fs::perms::owner_write));
    // Once ended, the process id is never used again.
    child->kill();
    CHECK(child->poll(&code));

    // A child that runs on ends at the request to end, as a signal.
    spec.args = {"-c", "while :; do sleep 1; done"};
    auto sleeper = cr::start_child(spec, &err);
    REQUIRE_MESSAGE(sleeper, err);
    CHECK_FALSE(sleeper->poll(&code));
    sleeper->terminate();
    REQUIRE(sleeper->wait(10000, &code));   // hang guard
    CHECK(code == -15);

    // A request to end reaches the child's whole process group: a process
    // that the child started, as a venv launcher starts the interpreter,
    // ends with it.
    const std::string pid_file = dir + "/grandchild.pid";
    spec.args = {"-c", "sleep 120 & echo $! > grandchild.pid.tmp; mv grandchild.pid.tmp grandchild.pid; wait"};
    auto launcher = cr::start_child(spec, &err);
    REQUIRE_MESSAGE(launcher, err);
    // Hang guard: polls up to 10 s for the child to write the PID file.
    for (int i = 0; i < 500 && !fs::exists(pid_file); ++i) std::this_thread::sleep_for(std::chrono::milliseconds(20));
    REQUIRE(fs::exists(pid_file));
    const pid_t grandchild = static_cast<pid_t>(std::stol(read_file(pid_file)));
    REQUIRE(grandchild > 1);
    launcher->terminate();
    REQUIRE(launcher->wait(10000, &code));   // hang guard
    bool gone = false;
    // Hang guard: polls up to 10 s for the grandchild to exit.
    for (int i = 0; i < 500 && !gone; ++i) {
        gone = ::kill(grandchild, 0) != 0 && errno == ESRCH;
        if (!gone) std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }
    if (!gone) ::kill(grandchild, SIGKILL);   // by its own id, so that no process is left
    CHECK(gone);

    spec.program = dir + "/missing";
    CHECK_FALSE(cr::start_child(spec, &err));
    CHECK(err.find("could not start") != std::string::npos);
}

TEST_CASE("runner: a page link or a stream link of this computer becomes the stream URL") {
    std::string err;
    const std::string token = "OHD2DeXPUL-50Xq5BD4cNKIvVnuNIRt-";
    CHECK(cr::stream_url_of("http://127.0.0.1:51988/?token=" + token, &err) ==
          "ws://127.0.0.1:51988/v3/stream?token=" + token);
    CHECK(cr::stream_url_of("ws://localhost:80/v3/stream?token=" + token, &err) ==
          "ws://localhost:80/v3/stream?token=" + token);
    CHECK(cr::stream_url_of("http://10.0.0.2:51988/?token=" + token, &err).empty());
    CHECK(cr::stream_url_of("http://127.0.0.1:51988/", &err).empty());
    CHECK(cr::stream_url_of("ftp://127.0.0.1:1/?token=" + token, &err).empty());
    CHECK(cr::stream_url_of("http://127.0.0.1:x/?token=" + token, &err).empty());
}

TEST_CASE("runner: demo environment overrides inherited caches and preserves the run contract") {
    Workspace w("runner_demo_environment");
    std::ofstream(w.ws + "/scripts/environment.py") <<
        "import json, os\n"
        "print(json.dumps({key: os.environ[key] for key in "
        "['HF_HOME', 'TORCH_HOME', 'CALIPER_RUN_ID', 'PYTHONUNBUFFERED']}), flush=True)\n";
    cr::ModelRunner::Options o;
    o.workspace = w.ws;
    o.python = w.python.empty() ? "python3" : w.python;
    o.environment = {{"HF_HOME", w.ws + "/models/huggingface"}, {"TORCH_HOME", w.ws + "/models/torch"},
                     {"CALIPER_RUN_ID", "ignored"}, {"PYTHONUNBUFFERED", "0"}};
    cr::ModelRunner runner(o);
    cb::RunStartRequest request;
    request.id = "environment";
    request.script = "scripts/environment.py";
    request.script_path = w.ws + "/" + request.script;
    cb::RunEntry entry;
    REQUIRE(!runner.start(request, &entry));
    REQUIRE(runner.wait_for(state_is(entry.id, "exited"), 15000));
    const auto output = json::parse(read_file(w.ws + "/runs/environment/output.log"));
    CHECK(output["HF_HOME"] == w.ws + "/models/huggingface");
    CHECK(output["TORCH_HOME"] == w.ws + "/models/torch");
    CHECK(output["CALIPER_RUN_ID"] == "environment");
    CHECK(output["PYTHONUNBUFFERED"] == "1");
}

TEST_CASE("runner: a start that writes no link fails at the start limit, and its process ends") {
    Workspace w("runner_no_link");
    std::ofstream(w.ws + "/scripts/silent.py") << "import time\nprint('silent', flush=True)\ntime.sleep(120)\n";
    // The runner's passes wait until the script has printed its line, so that
    // a slow start of the interpreter cannot meet the short start limit first.
    PassGate gate;
    gate.close_at = 1;
    cr::ModelRunner::Options o;
    o.workspace = w.ws;
    o.python = w.python.empty() ? "python3" : w.python;
    o.start_limit_s = 1.0;
    o.kill_grace_s = 1.0;
    o.before_pass = [&] { gate.before_pass(); };
    cr::ModelRunner runner(o);
    struct Opener {
        PassGate& g;
        ~Opener() { g.open(); }   // before the runner's shutdown, also when a check fails
    } opener{gate};
    cb::RunStartRequest r;
    r.script_path = w.ws + "/scripts/silent.py";
    r.script = "scripts/silent.py";
    cb::RunEntry e;
    REQUIRE(!runner.start(r, &e));
    CHECK(e.id == "silent-1");
    CHECK(e.state == "starting");
    CHECK(fs::is_directory(w.ws + "/runs/silent-1"));
    bool awaiting_attachment = false;
    CHECK(runner.frame(false, "", &awaiting_attachment).empty());
    CHECK(awaiting_attachment);
    bool printed = false;
    // Hang guard: polls up to 60 s for the child to flush its first line.
    for (int i = 0; i < 3000 && !printed; ++i) {
        printed = read_file(w.ws + "/runs/silent-1/output.log").find("silent\n") != std::string::npos;
        if (!printed) std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }
    REQUIRE(printed);
    gate.open();
    REQUIRE(runner.wait_for(state_is("silent-1", "failed"), 20000));   // hang guard
    CHECK(runner.frame(false, "", &awaiting_attachment).empty());
    CHECK_FALSE(awaiting_attachment);
    const cb::RunEntry got = runner.list().at(0);
    REQUIRE(got.error);
    CHECK(got.error->find("no stream link") != std::string::npos);
    REQUIRE(got.exit_code);
    CHECK(*got.exit_code < 0);
    CHECK(runner.running_pids().empty());
    // The id of an existing run folder is refused; another one is chosen.
    r.id = "silent-1";
    CHECK(runner.start(r, &e).code == cb::kRunExists);
    r.id = "";
    REQUIRE(!runner.start(r, &e));
    CHECK(e.id == "silent-2");
    runner.shutdown();
    CHECK(runner.running_pids().empty());
    std::vector<std::string> lines;
    REQUIRE(!runner.logs("silent-1", 10, &lines));
    REQUIRE(!lines.empty());
    CHECK(lines.front() == "silent");
}

TEST_CASE("runner: a managed run starts, forks from a checkpoint with a lower lr, and both stop") {
    Workspace w("runner_fork");
    if (w.python.empty()) {
        MESSAGE("skipped: the build names no Python that imports Caliper LIB");
        return;
    }
    cr::ModelRunner::Options o;
    o.workspace = w.ws;
    o.python = w.python;
    o.start_limit_s = 60.0;
    cr::ModelRunner runner(o);
    Events events;
    runner.set_event_sink(&events);
    struct Guard {   // every child ends, also when a check fails
        cr::ModelRunner& r;
        ~Guard() { r.shutdown(); }
    } guard{runner};

    cb::RunEntry base;
    REQUIRE(!runner.start(w.start({"100000", "0.01"}, json{{"lr", 0.05}}, "base"), &base));
    CHECK(base.state == "starting");
    REQUIRE(runner.wait_for(state_is("base", "running"), 60000));   // hang guard: stops a stuck run, not a speed bar
    // The app attaches to the new run at its next frame.
    std::string link = runner.frame(false, "");
    CHECK(link.rfind("http://127.0.0.1:", 0) == 0);
    CHECK(runner.frame(true, link).empty());
    CHECK(runner.list().at(0).attached);

    // Its loss is a run source, and it grows.
    REQUIRE(runner.wait_for([&](const auto&) { return values_of(runner, "run:base/loss").size() >= 20; }, 60000));
    cb::CatalogFilter filter;
    filter.kind = cb::CatalogKind::run;
    const cb::CatalogListResult listed = runner.catalog_provider()->list(filter);
    REQUIRE(listed.entries.size() == 1);
    CHECK(listed.entries[0].id == "run:base/loss");
    CHECK(runner.data_source()->generation("run:base/loss") > 0);

    // The run commands act on it through the runner's connection, and the
    // app switches to it.
    runner.frame(true, "http://127.0.0.1:1/?token=another-scripts-token-xx");
    cb::Error err;
    cb::RunControl* control = runner.control_of("base", &err);
    REQUIRE(control);
    const cb::RunState st = control->state();
    CHECK(st.attached);
    CHECK(st.control);
    CHECK(st.script == "scripts/stand_in_run.py");
    bool has_checkpoint = false;
    for (const auto& a : st.actions) has_checkpoint = has_checkpoint || a.name == "caliper.checkpoint";
    CHECK(has_checkpoint);
    CHECK(runner.frame(true, "http://127.0.0.1:1/?token=another-scripts-token-xx") == link);
    CHECK(runner.control_of("nope", &err) == nullptr);
    CHECK(err.code == cb::kRunNotFound);

    // A fork with a lower learning rate starts from the parent's checkpoint.
    cb::RunForkRequest fr;
    fr.parent = "base";
    fr.params = json{{"lr", 0.01}};
    cb::RunEntry fork;
    REQUIRE(!runner.fork(fr, &fork));
    CHECK(fork.id == "stand-in-run-1");
    CHECK(fork.parent == std::optional<std::string>("base"));
    REQUIRE(runner.wait_for(state_is(fork.id, "running"), 60000));
    REQUIRE(runner.wait_for([&](const auto&) {
        std::size_t real = 0;
        for (float v : values_of(runner, "run:" + fork.id + "/loss")) real += std::isnan(v) ? 0 : 1;
        return real >= 5;
    }, 60000));
    // The fork resumed at the checkpoint's step: its first loss continues the
    // parent's at the lower rate, below the parent's first loss.
    const std::vector<std::string> checkpoints = [&] {
        std::vector<std::string> out;
        for (const auto& f : fs::directory_iterator(w.ws + "/runs/base"))
            if (f.path().filename().u8string().rfind("checkpoint-", 0) == 0) out.push_back(f.path().u8string());
        return out;
    }();
    REQUIRE(checkpoints.size() == 1);
    const json ck = json::parse(read_file(checkpoints[0]));
    const std::vector<float> forked = values_of(runner, "run:" + fork.id + "/loss");
    const std::vector<float> parent = values_of(runner, "run:base/loss");
    // The fork's source starts at the checkpoint's step, after NaN values,
    // so that its curve continues its parent's on one step axis.
    const std::size_t at = static_cast<std::size_t>(ck["step"].get<std::uint64_t>());
    REQUIRE(forked.size() > at);
    for (std::size_t i = 0; i < at; ++i) CHECK(std::isnan(forked[i]));
    // caliper.series transmits loss values as IEEE 754 float32 (RunConnection::Series::values).
    CHECK(forked[at] == static_cast<float>(ck["loss"].get<double>() * (1.0 - 0.01)));
    CHECK(forked[at] < parent.front());
    std::vector<std::string> lines;
    REQUIRE(!runner.logs(fork.id, 200, &lines));
    bool resumed = false;
    for (const auto& l : lines) resumed = resumed || l.find("resumed from checkpoint-") == 0;
    CHECK(resumed);

    // Both stop at their next checkpoint and exit with code 0.
    cb::RunEntry stopped;
    REQUIRE(!runner.stop("base", 30, &stopped));
    CHECK(stopped.stopping);
    REQUIRE(!runner.stop(fork.id, 30, &stopped));
    REQUIRE(runner.wait_for(state_is("base", "exited"), 60000));
    REQUIRE(runner.wait_for(state_is(fork.id, "exited"), 60000));
    for (const auto& e : runner.list()) {
        REQUIRE(e.exit_code);
        CHECK(*e.exit_code == 0);
    }
    CHECK(runner.running_pids().empty());
    REQUIRE(!runner.logs("base", 3, &lines));
    REQUIRE(lines.size() >= 1);
    CHECK(lines.back().find("stopped at step") == 0);
    // The series stay after the runs end, with every value the run had sent.
    CHECK(values_of(runner, "run:base/loss").size() >= parent.size());
    // The runner events gave each state in order.
    const std::vector<std::string> seen = events.states("base");
    CHECK(seen == std::vector<std::string>{"starting", "running", "exited"});
    // A finished run has no control.
    CHECK(runner.control_of("base", &err) == nullptr);
    CHECK(err.code == cb::kRunNotReady);
    runner.set_event_sink(nullptr);
}

TEST_CASE("runner: run.list adds the person's own attached script as user") {
    const std::string ws = fresh_dir("runner_user");
    cr::ModelRunner::Options o;
    o.workspace = ws;
    cr::ModelRunner runner(o);
    struct App final : cb::RunControl {
        cb::RunState state() override {
            cb::RunState s;
            s.attached = true;
            s.script = "mine.py";
            s.state = "paused";
            s.step = 9;
            return s;
        }
        cb::Error set_param(const std::string&, const json&) override { return {}; }
        cb::Error run_action(const std::string&) override { return {}; }
        cb::Error pause(cb::RunPauseOp, std::int64_t) override { return {}; }
    } app;
    runner.set_app_control(&app);
    CHECK(runner.list().empty());
    runner.frame(true, "http://127.0.0.1:2/?token=the-persons-own-script-token");
    const auto runs = runner.list();
    REQUIRE(runs.size() == 1);
    CHECK(runs[0].id == "user");
    CHECK_FALSE(runs[0].managed);
    CHECK(runs[0].state == "paused");
    CHECK(runs[0].script == "mine.py");
    CHECK(runs[0].step == std::optional<std::uint64_t>(9));
    cb::Error err;
    CHECK(runner.control_of("user", &err) == &app);
    runner.frame(false, "");
    CHECK(runner.control_of("user", &err) == nullptr);
    runner.set_app_control(nullptr);
}

namespace {

// A runner of the stand-in that every check ends, also when one fails.
struct StandIn {
    Workspace w;
    cr::ModelRunner runner;
    explicit StandIn(const std::string& name, double start_limit_s = 60.0, std::function<void()> before_pass = {})
        : w(name), runner([&] {
              cr::ModelRunner::Options o;
              o.workspace = w.ws;
              o.python = w.python;
              o.start_limit_s = start_limit_s;
              o.before_pass = std::move(before_pass);
              return o;
          }()) {}
    ~StandIn() { runner.shutdown(); }
};

}  // namespace

TEST_CASE("runner: a stop ends a fork that waits for its checkpoint, and the checkpoint starts nothing") {
    if (std::string(CALIPER_RUNNER_TEST_PYTHON).empty()) {
        MESSAGE("skipped: the build names no Python that imports Caliper LIB");
        return;
    }
    StandIn t("runner_stop_waiting_fork");
    cr::ModelRunner& runner = t.runner;
    cb::RunEntry base;
    // One step a second, so that the fork waits for the checkpoint.
    REQUIRE(!runner.start(t.w.start({"100000", "1.0"}, json::object(), "base"), &base));
    REQUIRE(runner.wait_for(state_is("base", "running"), 60000));
    cb::RunForkRequest fr;
    fr.parent = "base";
    cb::RunEntry fork;
    REQUIRE(!runner.fork(fr, &fork));
    CHECK(fork.state == "starting");
    cb::RunEntry stopped;
    REQUIRE(!runner.stop(fork.id, 10, &stopped));
    CHECK(stopped.state == "exited");
    CHECK(stopped.stopping);
    // The parent saves the checkpoint at its next step and goes on; the fork
    // stays ended and starts no process.
    const std::string checkpoint_dir = t.w.ws + "/runs/base";
    REQUIRE(runner.wait_for([&](const auto&) {
        for (const auto& f : fs::directory_iterator(checkpoint_dir))
            if (f.path().filename().u8string().rfind("checkpoint-", 0) == 0) return values_of(runner, "run:base/loss").size() >= 4;
        return false;
    }, 60000));
    CHECK(runner.running_pids().size() == 1);
    REQUIRE(!runner.stop("base", 30, &stopped));
    REQUIRE(runner.wait_for(state_is("base", "exited"), 60000));
    // The parent's end read every reply that it sent, so the checkpoint's
    // reply has been handled here, also on a slow machine: it started nothing.
    const std::vector<cb::RunEntry> runs = runner.list();
    const cb::RunEntry* after = find(runs, fork.id);
    REQUIRE(after);
    CHECK(after->state == "exited");
    CHECK_FALSE(fs::exists(t.w.ws + "/runs/" + fork.id + "/output.log"));
    CHECK(runner.running_pids().empty());
}

TEST_CASE("runner: a script that ends with another code than 0 during a stop failed, and one that the runner ends stopped") {
    if (std::string(CALIPER_RUNNER_TEST_PYTHON).empty()) {
        MESSAGE("skipped: the build names no Python that imports Caliper LIB");
        return;
    }
    StandIn t("runner_stop_outcomes");
    // A script that serves without a checkpoint, and ends with 3 when the file quit is in its folder.
    std::ofstream(t.w.ws + "/scripts/quits.py")
        << "import os, sys, time\nimport caliper\nserver = caliper.serve()\n"
           "run_dir = os.environ['" << caliper_env::kRunDir << "']\n"
           "with open(os.path.join(run_dir, 'link.tmp'), 'w') as f:\n    f.write(server.url)\n"
           "os.replace(os.path.join(run_dir, 'link.tmp'), os.environ['" << caliper_env::kRunLinkFile << "'])\n"
           "while not os.path.exists(os.path.join(run_dir, 'quit')):\n    time.sleep(0.02)\n"
           "sys.exit(3)\n";
    cr::ModelRunner& runner = t.runner;
    for (const std::string id : {"quits", "ignores"}) {
        cb::RunStartRequest r;
        r.script_path = t.w.ws + "/scripts/quits.py";
        r.script = "scripts/quits.py";
        r.id = id;
        cb::RunEntry e;
        REQUIRE(!runner.start(r, &e));
    }
    REQUIRE(runner.wait_for(state_is("quits", "running"), 60000));
    REQUIRE(runner.wait_for(state_is("ignores", "running"), 60000));
    // The stop waits for a checkpoint that never comes, and the script ends on its own with 3.
    cb::RunEntry stopped;
    REQUIRE(!runner.stop("quits", 60, &stopped));
    CHECK(stopped.stopping);
    std::ofstream(t.w.ws + "/runs/quits/quit") << "now";
    REQUIRE(runner.wait_for(state_is("quits", "failed"), 60000));
    // The runner ends a script that reaches no checkpoint after the limit: a stop, not a failure.
    REQUIRE(!runner.stop("ignores", 1, &stopped));
    REQUIRE(runner.wait_for(state_is("ignores", "exited"), 60000));
    const std::vector<cb::RunEntry> runs = runner.list();
    const cb::RunEntry* quits = find(runs, "quits");
    const cb::RunEntry* ignores = find(runs, "ignores");
    REQUIRE(quits);
    REQUIRE(ignores);
    REQUIRE(quits->exit_code);
    CHECK(*quits->exit_code == 3);
    REQUIRE(quits->error);
    CHECK(quits->error->find("exit code 3") != std::string::npos);
    REQUIRE(ignores->exit_code);
    CHECK(*ignores->exit_code < 0);
    CHECK_FALSE(ignores->error);
    CHECK(runner.running_pids().empty());
}

TEST_CASE("runner: a fork starts when its parent exits in the pass of its checkpoint reply") {
    if (std::string(CALIPER_RUNNER_TEST_PYTHON).empty()) {
        MESSAGE("skipped: the build names no Python that imports Caliper LIB");
        return;
    }
    PassGate gate;
    StandIn t("runner_fork_parent_exits", 60.0, [&] { gate.before_pass(); });
    struct Opener {
        PassGate& g;
        ~Opener() { g.open(); }   // before the runner's shutdown, also when a check fails
    } opener{gate};
    cr::ModelRunner& runner = t.runner;
    cb::RunEntry base;
    REQUIRE(!runner.start(t.w.start({"100000", "0.02", "exit-after-checkpoint"}, json::object(), "base"), &base));
    REQUIRE(runner.wait_for(state_is("base", "running"), 60000));
    cb::RunForkRequest fr;
    fr.parent = "base";
    fr.params = json{{"lr", 0.01}};
    cb::RunEntry fork;
    // The order that a slow machine gives: one pass writes the checkpoint
    // request, then the runner reads nothing until the parent has replied,
    // closed its stream and ended. The runner is held before the fork, so
    // that no pass can run between the request and the hold.
    REQUIRE(gate.hold(60000));
    REQUIRE(!runner.fork(fr, &fork));
    REQUIRE(gate.step(60000));
    bool ended = false;
    // Hang guard: polls up to 60 s for the parent process to exit.
    for (int i = 0; i < 3000 && !ended; ++i) {
        ended = runner.running_pids().empty();
        if (!ended) std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }
    REQUIRE(ended);
    {
        const std::vector<cb::RunEntry> held = runner.list();
        const cb::RunEntry* f = find(held, fork.id);
        REQUIRE(f);
        CHECK(f->state == "starting");   // the runner has not read the reply yet
    }
    // Then the runner's first poll writes before it reads, into a socket
    // that the ended parent has reset: a frame waits in the runner's queue
    // (a pause for the parent), and the reset is there already. A ping
    // written beside the runner's connection reaches the parent's closed
    // socket, whose system answers with the reset; a later write fails once
    // the runner's socket took it. The reply is still unread, so the runner
    // starts the fork only if it reads what is left after its write failed
    // (src/host/net/ws.cpp).
    {
        const std::string link = read_file(t.w.ws + "/runs/base/link.txt");
        const std::size_t colon = link.find("127.0.0.1:");
        REQUIRE(colon != std::string::npos);
        const int port = std::atoi(link.c_str() + colon + 10);
        REQUIRE(port > 0);
        int sock = -1;
        for (int fd = 0; fd < 4096 && sock < 0; ++fd) {
            sockaddr_in theirs{};
            socklen_t tl = sizeof theirs;
            if (::getpeername(fd, (sockaddr*)&theirs, &tl) == 0 && theirs.sin_family == AF_INET &&
                ntohs(theirs.sin_port) == port)
                sock = fd;
        }
        REQUIRE(sock >= 0);
#ifdef MSG_NOSIGNAL
        const int flags = MSG_NOSIGNAL;
#else
        const int flags = 0;   // Apple: the runner's socket has SO_NOSIGPIPE
#endif
        const unsigned char ping[] = {0x89, 0x80, 0, 0, 0, 0};   // a masked ping with no payload
        bool reset = false;
        // Hang guard: polls up to 5 s for the closed peer socket to report reset.
        for (int i = 0; i < 5000 && !reset; ++i) {
            reset = ::send(sock, ping, sizeof ping, flags) < 0 && (errno == EPIPE || errno == ECONNRESET);
            if (!reset) std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        REQUIRE(reset);
        cb::Error ce;
        cb::RunControl* control = runner.control_of("base", &ce);
        REQUIRE(control);
        REQUIRE(!control->pause(cb::RunPauseOp::pause, 1));
    }
    gate.open();
    REQUIRE(runner.wait_for([&](const std::vector<cb::RunEntry>& runs) {
        const cb::RunEntry* f = find(runs, fork.id);
        return f && f->state != "starting";
    }, 60000));
    REQUIRE(runner.wait_for(state_is("base", "exited"), 60000));
    const std::vector<cb::RunEntry> runs = runner.list();
    const cb::RunEntry* f = find(runs, fork.id);
    REQUIRE(f);
    INFO("the fork: " << f->state << " " << f->error.value_or(""));
    CHECK(f->state == "running");
    std::vector<std::string> lines;
    REQUIRE(!runner.logs("base", 200, &lines));
    REQUIRE(!lines.empty());
    CHECK(lines.back().find("exits after the checkpoint") == 0);
    // The process contract gives the child the app's process id.
    bool app_pid = false;
    for (const auto& l : lines) app_pid = app_pid || l.find("for the app " + std::to_string(::getpid())) != std::string::npos;
    CHECK(app_pid);
    cb::RunEntry stopped;
    REQUIRE(!runner.stop(fork.id, 30, &stopped));
    REQUIRE(runner.wait_for(state_is(fork.id, "exited"), 60000));
    CHECK(runner.running_pids().empty());
}

TEST_CASE("runner: output.log moves to output.log.1 at its size limit, and run.logs reads both") {
    Workspace w("runner_output_limit");
    std::ofstream(w.ws + "/scripts/noisy.py")
        << "import time\nfor i in range(3000):\n    print('line %05d ' % i + 'x' * 90)\nprint('done', flush=True)\n"
           "time.sleep(120)\n";
    cr::ModelRunner::Options o;
    o.workspace = w.ws;
    o.python = w.python.empty() ? "python3" : w.python;
    o.start_limit_s = 60.0;
    o.kill_grace_s = 1.0;
    o.output_limit_bytes = 64 * 1024;
    cr::ModelRunner runner(o);
    struct Guard {
        cr::ModelRunner& r;
        ~Guard() { r.shutdown(); }
    } guard{runner};
    cb::RunStartRequest r;
    r.script_path = w.ws + "/scripts/noisy.py";
    r.script = "scripts/noisy.py";
    cb::RunEntry e;
    REQUIRE(!runner.start(r, &e));
    const std::string out = w.ws + "/runs/" + e.id + "/output.log";
    // The script printed about 290 KiB; the runner keeps the file near the
    // limit at each pass.
    bool done = false;
    // Hang guard: polls up to 20 s for output rotation to settle.
    for (int i = 0; i < 1000 && !done; ++i) {
        std::vector<std::string> lines;
        std::error_code ec;
        done = !runner.logs(e.id, 3, &lines) && std::find(lines.begin(), lines.end(), "done") != lines.end() &&
               fs::file_size(out, ec) <= o.output_limit_bytes && !ec;
        if (!done) std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }
    REQUIRE(done);
    REQUIRE(fs::exists(out + ".1"));
    CHECK(read_file(out + ".1").find("line ") != std::string::npos);
    const auto owner_only = fs::perms::owner_read | fs::perms::owner_write;
    CHECK((fs::status(out).permissions() & fs::perms::all) == owner_only);
    CHECK((fs::status(out + ".1").permissions() & fs::perms::all) == owner_only);
    CHECK(read_file(out).find("caliper: output.log reached 65536 bytes") != std::string::npos);
    // run.logs reads the older lines from output.log.1 when output.log has
    // fewer.
    std::vector<std::string> lines;
    REQUIRE(!runner.logs(e.id, 200, &lines));
    CHECK(lines.size() == 200);
    CHECK(std::find(lines.begin(), lines.end(), "done") != lines.end());
    CHECK(std::find(lines.begin(), lines.end(), "line 02999 " + std::string(90, 'x')) != lines.end());
    cb::RunEntry stopped;
    REQUIRE(!runner.stop(e.id, 0, &stopped));
    REQUIRE(runner.wait_for([&](const std::vector<cb::RunEntry>& runs) {
        const cb::RunEntry* x = find(runs, e.id);
        return x && (x->state == "exited" || x->state == "failed");
    }, 20000));
    CHECK(runner.running_pids().empty());
}

namespace {

// Starts the stand-in `base` at a pace of 0.02 seconds and waits until its step is at least `step`.
// The 60000 ms timeouts are hang guards, not speed bars.
void start_parent_at(StandIn& t, std::uint64_t step) {
    cb::RunEntry base;
    REQUIRE(!t.runner.start(t.w.start({"100000", "0.02"}, json::object(), "base"), &base));
    REQUIRE(t.runner.wait_for(state_is("base", "running"), 60000));
    REQUIRE(t.runner.wait_for([&](const std::vector<cb::RunEntry>& runs) {
        const cb::RunEntry* e = find(runs, "base");
        return e && e->step && *e->step >= step;
    }, 60000));
}

json one_ablate() {
    return json::array({json{{"point", "blocks.1.attn#2"}, {"op", "ablate"}}});
}

bool has_line(const std::vector<std::string>& lines, const std::string& part) {
    return std::any_of(lines.begin(), lines.end(), [&](const std::string& l) { return l.find(part) != std::string::npos; });
}

}  // namespace

TEST_CASE("runner: a fork with a step starts at once from the newest kept checkpoint at or before it") {
    if (std::string(CALIPER_RUNNER_TEST_PYTHON).empty()) {
        MESSAGE("skipped: the build names no Python that imports Caliper LIB");
        return;
    }
    StandIn t("runner_fork_at_step");
    cr::ModelRunner& runner = t.runner;
    start_parent_at(t, 30);
    cb::RunForkRequest fr;
    fr.parent = "base";
    fr.step = 17;
    fr.interventions = one_ablate();
    cb::RunEntry fork;
    // A scheduled fork must wait, even though checkpoint 15 can serve a normal fork at 17.
    fr.require_exact_step = true;
    CHECK(runner.fork(fr, &fork).code == cb::kRunNotReady);
    CHECK(runner.list().size() == 1);
    SUBCASE("ordinary fork uses the previous checkpoint") { fr.require_exact_step = false; }
    SUBCASE("exact fork resumes the checkpoint at its real step") { fr.step = 15; }
    REQUIRE(!runner.fork(fr, &fork));
    CHECK(fork.parent == std::optional<std::string>("base"));
    REQUIRE(runner.wait_for(state_is(fork.id, "running"), 60000));
    CHECK(fs::is_regular_file(t.w.ws + "/runs/" + fork.id + "/resume-15.json"));
    // The loss source starts after 15 NaN values, as the step of the kept checkpoint.
    REQUIRE(runner.wait_for([&](const auto&) {
        std::size_t real = 0;
        for (float v : values_of(runner, "run:" + fork.id + "/loss")) real += std::isnan(v) ? 0 : 1;
        return real >= 3;
    }, 60000));
    const std::vector<float> forked = values_of(runner, "run:" + fork.id + "/loss");
    REQUIRE(forked.size() >= 15 + 3);   // the 15 NaN values and the three the wait above saw
    for (std::size_t i = 0; i < 15; ++i) CHECK(std::isnan(forked[i]));
    CHECK_FALSE(std::isnan(forked[15]));
    std::vector<std::string> lines;
    REQUIRE(!runner.logs(fork.id, 200, &lines));
    CHECK(has_line(lines, "resumed from resume-15.json at step 15"));
    CHECK(has_line(lines, "interventions [{\"op\":\"ablate\",\"point\":\"blocks.1.attn#2\"}]"));
    cb::RunEntry stopped;
    REQUIRE(!runner.stop(fork.id, 30, &stopped));
    REQUIRE(!runner.stop("base", 30, &stopped));
    REQUIRE(runner.wait_for(state_is(fork.id, "exited"), 60000));
    REQUIRE(runner.wait_for(state_is("base", "exited"), 60000));
    CHECK(runner.running_pids().empty());
}

TEST_CASE("runner: a fork before the oldest kept checkpoint or with an until_step that it reaches is refused") {
    if (std::string(CALIPER_RUNNER_TEST_PYTHON).empty()) {
        MESSAGE("skipped: the build names no Python that imports Caliper LIB");
        return;
    }
    StandIn t("runner_fork_refused");
    cr::ModelRunner& runner = t.runner;
    start_parent_at(t, 30);
    cb::RunEntry out;
    cb::RunForkRequest fr;
    fr.parent = "base";
    fr.step = 0;
    cb::Error e = runner.fork(fr, &out);
    CHECK(e.code == cb::kRunNotReady);
    CHECK(e.message.find("oldest kept checkpoint is at step 1") != std::string::npos);
    CHECK_FALSE(fs::exists(t.w.ws + "/runs/stand-in-run-1"));
    std::size_t folders = 0;
    for (const auto& f : fs::directory_iterator(t.w.ws + "/runs")) folders += f.is_directory() ? 1 : 0;
    CHECK(folders == 1);   // only the parent's

    fr.step = 17;
    fr.interventions = json::array({json{{"point", "blocks.1.attn#2"}, {"op", "ablate"}, {"until_step", std::uint64_t(15)}}});
    e = runner.fork(fr, &out);
    CHECK(e.code == cb::kInterveneBadRange);
    folders = 0;
    for (const auto& f : fs::directory_iterator(t.w.ws + "/runs")) folders += f.is_directory() ? 1 : 0;
    CHECK(folders == 1);
    cb::RunEntry stopped;
    REQUIRE(!runner.stop("base", 30, &stopped));
    REQUIRE(runner.wait_for(state_is("base", "exited"), 60000));
    CHECK(runner.running_pids().empty());
}

TEST_CASE("runner: a symbolic link among the kept checkpoints is never used for a fork") {
    if (std::string(CALIPER_RUNNER_TEST_PYTHON).empty()) {
        MESSAGE("skipped: the build names no Python that imports Caliper LIB");
        return;
    }
    StandIn t("runner_fork_symlink");
    cr::ModelRunner& runner = t.runner;
    start_parent_at(t, 30);
    const std::string real = t.w.ws + "/runs/base/other-checkpoint.json";
    {
        std::ofstream f(real);
        f << R"({"step": 16, "loss": 1.0, "params": {"lr": 0.05}})";
    }
    std::error_code ec;
    fs::create_symlink(real, t.w.ws + "/runs/base/kept/checkpoint-16.json", ec);
    REQUIRE_MESSAGE(!ec, ec.message());
    cb::RunForkRequest fr;
    fr.parent = "base";
    fr.step = 17;
    cb::RunEntry fork;
    REQUIRE(!runner.fork(fr, &fork));
    REQUIRE(runner.wait_for(state_is(fork.id, "running"), 60000));
    CHECK(fs::is_regular_file(t.w.ws + "/runs/" + fork.id + "/resume-15.json"));
    CHECK_FALSE(fs::exists(t.w.ws + "/runs/" + fork.id + "/resume-16.json"));
    std::vector<std::string> lines;
    REQUIRE(!runner.logs(fork.id, 200, &lines));
    CHECK(has_line(lines, "resumed from resume-15.json at step 15"));
    cb::RunEntry stopped;
    REQUIRE(!runner.stop(fork.id, 30, &stopped));
    REQUIRE(!runner.stop("base", 30, &stopped));
    REQUIRE(runner.wait_for(state_is(fork.id, "exited"), 60000));
    REQUIRE(runner.wait_for(state_is("base", "exited"), 60000));
    CHECK(runner.running_pids().empty());
}

TEST_CASE("runner: semantic probe metadata survives the managed connection") {
    const std::string pythonpath = std::getenv("PYTHONPATH") ? std::getenv("PYTHONPATH") : "";
    Workspace workspace("probe-metadata");
    // Retain an external CPU guard before the checkout path in child processes.
    if (!pythonpath.empty()) setenv("PYTHONPATH", pythonpath.c_str(), 1);
    REQUIRE(!workspace.python.empty());
    const json expected = caliper_test::probe_descriptors();
    std::ofstream script(workspace.ws + "/scripts/stand_in_run.py");
    script << "import json, os, threading\nfrom pathlib import Path\nimport torch\nimport caliper\n"
              "from caliper._controls import CONTROLS\n"
              "from caliper import _net_programs\n"
              "class Descriptors:\n"
              "    def points(self, unused):\n"
              "        return json.loads(" << json(expected.dump()).dump() << ")\n"
              "fixture = torch.nn.Module().to('cpu')\n"
              "CONTROLS.interventions_on(fixture, adapter=Descriptors())\n"
              // Announce the watch capability without a program manager or device.
              "_net_programs.enable()\n"
              "done = threading.Event()\n"
              "caliper.action('caliper.stop', done.set)\n"
              "server = caliper.serve(control=True)\n"
              "Path(os.environ['" << caliper_env::kRunLinkFile << "']).write_text(server.url)\n"
              "while not done.wait(0.01):\n"
              "    caliper.step()\n"
              "caliper.close()\n"
              "_net_programs.disable()\n";
    script.close();
    cr::ModelRunner::Options options;
    options.workspace = workspace.ws;
    options.python = workspace.python;
    cr::ModelRunner runner(options);
    struct Guard { cr::ModelRunner& runner; ~Guard() { runner.shutdown(); } } guard{runner};
    cb::RunEntry entry;
    REQUIRE(!runner.start(workspace.start({}, json::object(), "probe-metadata"), &entry));
    REQUIRE(runner.wait_for(state_is(entry.id, "running"), 30000));   // hang guard
    cb::Error error;
    auto* control = runner.control_of(entry.id, &error);
    REQUIRE(control);
    REQUIRE(runner.wait_for([&](const auto&) { return control->intervention_points().size() == expected.size(); }, 30000));
    CHECK(runner.intervention_points(entry.id).size() == expected.size());
    auto opened = cb::Session::open(workspace.ws);
    REQUIRE(opened.session);
    opened.session->set_run_control(control);
    cb::CommandInvocation command;
    command.name = "intervene.points";
    command.args = json::object();
    command.origin = cb::CommandOrigin::mcp;
    const auto reply = opened.session->invoke(command);
    REQUIRE_MESSAGE(reply.ok, reply.error.message);
    CHECK(reply.result.at("points") == expected);
    const auto* descriptor = cb::find_command_descriptor(command.name);
    REQUIRE(descriptor);
    CHECK(cb::validate_command_value(descriptor->result, reply.result).ok());
}

TEST_CASE("runner: intervention discriminators survive the managed route") {
    namespace wire = caliper_net::wire;
    caliper_net::Server server;
    std::string why;
    REQUIRE(server.listen(0, &why));
    Workspace workspace("intervention-discriminators");
    REQUIRE(!workspace.python.empty());
    // This bounded child supplies only the process contract. The native fixture serves the wire.
    std::ofstream script(workspace.ws + "/scripts/discriminator_fixture.py");
    script << "import os, threading\nfrom pathlib import Path\n"
              "print('fixture_pid=' + str(os.getpid()), flush=True)\n"
              "Path(os.environ['" << caliper_env::kRunLinkFile << "']).write_text('ws://127.0.0.1:"
           << server.port() << "/v3/stream?token=native_fixture_0123456789')\n"
              "threading.Event().wait(60)\n";
    script.close();
    cr::ModelRunner::Options options;
    options.workspace = workspace.ws;
    options.python = workspace.python;
    options.start_limit_s = 10;
    options.kill_grace_s = 0.1;
    cr::ModelRunner runner(options);
    struct ExitEvidence {
        cr::ModelRunner& runner;
        std::string workspace;
        ~ExitEvidence() {
            runner.shutdown();
            json result = json::array();
            for (const auto& run : runner.list())
                result.push_back({{"state", run.state}, {"exit_code", run.exit_code ? json(*run.exit_code) : json()}});
            std::ofstream(workspace + "/fixture-exit.json") << result.dump() << '\n';
        }
    } evidence{runner, workspace.ws};
    const auto records = caliper_test::intervention_records();
    const auto controls = caliper_test::intervention_controls(records);
    cb::RunEntry entry;
    auto request = workspace.start({}, json::object(), "discriminator-fixture");
    request.script = "scripts/discriminator_fixture.py";
    request.script_path = workspace.ws + "/" + request.script;
    REQUIRE(runner.start(request, &entry).ok());
    std::vector<wire::Control> received;
    const auto pump = [&] {
        for (auto& event : server.poll(5)) {
            if (event.type == caliper_net::Event::Type::Request) REQUIRE(server.accept(event.conn));
            if (event.type != caliper_net::Event::Type::Message) continue;
            wire::Message message;
            REQUIRE(wire::decode(event.data.data(), event.data.size(), &message).ok());
            const auto send = [&](const wire::Message& outgoing) {
                std::vector<std::uint8_t> bytes;
                REQUIRE(wire::encode(outgoing, &bytes));
                REQUIRE(server.send(event.conn, bytes.data(), bytes.size()));
            };
            if (std::holds_alternative<wire::Hello>(message)) {
                wire::Welcome welcome;
                welcome.role = CALIPER_NET_ROLE_PRODUCER;
                welcome.session = wire::Identity{"discriminator-fixture", "fixture.py", 1, 1}.to_json();
                welcome.capabilities = {CALIPER_NET_CAP_CONTROLS, CALIPER_NET_CAP_INTERVENTIONS};
                welcome.control = true;
                send(welcome);
                send(controls);
            } else if (const auto* control = std::get_if<wire::Control>(&message)) {
                received.push_back(*control);
            }
        }
    };
    const auto until = [&](const std::function<bool()>& ready) {
        // Hang guard: stops a stuck wire exchange, not a speed bar.
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
        while (!ready() && std::chrono::steady_clock::now() < deadline) pump();
        REQUIRE(ready());
    };
    cb::RunControl* control = nullptr;
    until([&] {
        cb::Error error;
        control = runner.control_of(entry.id, &error);
        return control && control->state().control && control->interventions_supported();
    });
    auto opened = cb::Session::open(workspace.ws);
    REQUIRE(opened.session);
    opened.session->set_run_control(control);
    const auto interventions = caliper_test::check_intervention_records(*control, *opened.session, records);
    for (const auto& intervention : interventions) REQUIRE(control->intervene_set(intervention).ok());
    until([&] { return received.size() == interventions.size(); });
    for (std::size_t index = 0; index < received.size(); ++index) {
        CHECK(received[index].op == "intervene");
        CHECK(json::parse(received[index].intervene.dump()).at("set") == cb::intervention_set_spec(interventions[index]));
    }
    runner.shutdown();
    CHECK(runner.running_pids().empty());
    const auto ended = runner.list();
    REQUIRE(ended.size() == 1);
    REQUIRE(ended[0].exit_code);
}

TEST_CASE("runner: interpretation uses the managed connection without attachment") {
    Workspace w("interpretation");
    if (const char* python = std::getenv(caliper_env::kInterpretPython)) w.python = python;
    REQUIRE(!w.python.empty());
    std::ofstream script(w.ws + "/scripts/stand_in_run.py");
    script << R"PY(import os
from pathlib import Path
import caliper
from caliper._controls import CONTROLS
from caliper.interp._service import register_service
service = register_service()
server = caliper.serve(control=True)
Path(os.environ[")PY" << caliper_env::kRunLinkFile << R"PY("]).write_text(server.url)
while True:
    with CONTROLS.cond:
        CONTROLS.cond.wait_for(lambda: service.pending, timeout=1)
    if service.pending:
        caliper.step()
)PY";
    script.close();
    cr::ModelRunner::Options options;
    options.workspace = w.ws;
    options.python = w.python;
    cr::ModelRunner runner(options);
    struct Guard { cr::ModelRunner& runner; ~Guard() { runner.shutdown(); } } guard{runner};
    cb::RunEntry entry;
    REQUIRE(!runner.start(w.start({}, json::object(), "interpretation"), &entry));
    REQUIRE(runner.wait_for(state_is(entry.id, "running"), 30000));   // hang guard
    cb::Error error;
    auto* control = runner.control_of(entry.id, &error);
    REQUIRE(control);
    REQUIRE(runner.wait_for([&](const auto&) { return control->state().control; }, 30000));
    auto output = control->interpret("trace.status", json::object(), 0);
    REQUIRE(!output.error);
    const auto request = output.result.at("request_id").get<std::uint32_t>();
    REQUIRE(runner.wait_for([&](const auto&) {
        output = control->interpret("trace.status", json::object(), request);
        return output.error || !output.result.at("pending").get<bool>();
    }, 30000));
    REQUIRE(!output.error);
    CHECK(output.result.at("result").at("state") == "idle");
    output = control->interpret("feature.dictionary", json::object(), 0);
    REQUIRE(!output.error);
    const auto missing = output.result.at("request_id").get<std::uint32_t>();
    REQUIRE(runner.wait_for([&](const auto&) {
        output = control->interpret("feature.dictionary", json::object(), missing);
        return static_cast<bool>(output.error);
    }, 30000));
    CHECK(output.error.code == "interpret.missing_dictionary");
    CHECK(control->interpret("trace.read", json::object(), request).error.code == "interpret.unknown_request");
}

TEST_CASE("runner: interpretation final replies survive reordered transport replies") {
    Workspace w("interpretation-replies");
    if (const char* python = std::getenv(caliper_env::kInterpretPython)) w.python = python;
    REQUIRE(!w.python.empty());
    std::ofstream script(w.ws + "/scripts/stand_in_run.py");
    script << R"PY(import os
import threading
from pathlib import Path
import caliper
from caliper import _wire
from caliper._controls import CONTROLS
from caliper.interp._service import register_service
register_service()
original = CONTROLS._on_control

def reordered(route, conn, meta, **kwargs):
    if meta["op"] != "interpret":
        return original(route, conn, meta, **kwargs)
    rid = meta["request_id"]
    method = meta["interpretation"]["method"]
    # These deferred frames follow the final reply returned to the sender.
    route._reply(conn, _wire.ControlReply(rid, "interpret", "queued").to_meta())
    route._reply(conn, _wire.ControlReply(rid, "interpret", "error",
        error={"code": "interpret.closed", "message": "late duplicate"}).to_meta())
    if method == "feature.dictionary":
        return _wire.ControlReply(rid, "interpret", "error",
            error={"code": "interpret.missing_dictionary", "message": "fixture refusal"}).to_meta()
    return _wire.ControlReply(rid, "interpret", "ok", result={"state": "idle"}).to_meta()

CONTROLS._on_control = reordered
server = caliper.serve(control=True)
Path(os.environ[")PY" << caliper_env::kRunLinkFile << R"PY("]).write_text(server.url)
threading.Event().wait()
)PY";
    script.close();
    cr::ModelRunner::Options options;
    options.workspace = w.ws;
    options.python = w.python;
    cr::ModelRunner runner(options);
    struct Guard { cr::ModelRunner& runner; ~Guard() { runner.shutdown(); } } guard{runner};
    cb::RunEntry entry;
    REQUIRE(!runner.start(w.start({}, json::object(), "interpretation-replies"), &entry));
    REQUIRE(runner.wait_for(state_is(entry.id, "running"), 30000));   // hang guard
    cb::Error error;
    auto* control = runner.control_of(entry.id, &error);
    REQUIRE(control);
    REQUIRE(runner.wait_for([&](const auto&) { return control->state().control; }, 30000));
    std::vector<std::pair<std::string, std::uint32_t>> requests;
    for (const auto* method : {"trace.status", "feature.dictionary", "trace.read"}) {
        auto output = control->interpret(method, json::object(), 0);
        REQUIRE(!output.error);
        const auto request = output.result.at("request_id").get<std::uint32_t>();
        requests.emplace_back(method, request);
        REQUIRE(runner.wait_for([&](const auto&) {
            output = control->interpret(method, json::object(), request);
            return output.error || !output.result.at("pending").get<bool>();
        }, 30000));
    }
    // The third reply fences the late frames for the first two requests.
    auto success = control->interpret(requests[0].first, json::object(), requests[0].second);
    REQUIRE(!success.error);
    CHECK_FALSE(success.result.at("pending").get<bool>());
    CHECK(success.result.at("result").at("state") == "idle");
    auto refused = control->interpret(requests[1].first, json::object(), requests[1].second);
    CHECK(refused.error.code == "interpret.missing_dictionary");
}

TEST_CASE("runner: native inference keeps prompts out of arguments and excludes shadow packages") {
    Workspace w("inference-entry");
    if (const char* python = std::getenv(caliper_env::kInterpretPython)) w.python = python;
    REQUIRE(!w.python.empty());
    std::string installation;
    bool check_fork = false;
    SUBCASE("installed package") { installation = "installed"; }
    SUBCASE("editable package") { installation = "editable"; }
    SUBCASE("editable package fork") { installation = "editable"; check_fork = true; }
    cr::ChildSpec setup;
    setup.program = w.python;
    setup.args = {(fs::path(CALIPER_RUNNER_STAND_IN).parent_path() / "inference_probe.py").u8string(),
                  w.ws, CALIPER_RUNNER_PYTHONPATH, installation};
    setup.env = cr::current_environment();
    setup.output = w.ws + "/setup.log";
    std::string error;
    auto child = cr::start_child(setup, &error);
    REQUIRE_MESSAGE(child, error);
    struct ChildGuard {
        cr::ChildProcess& child;
        ~ChildGuard() { child.kill(); std::int64_t code = 0; child.wait(2000, &code); }
    } child_guard{*child};
    std::int64_t code = 0;
    REQUIRE(child->wait(15000, &code));   // hang guard
    REQUIRE_MESSAGE(code == 0, read_file(setup.output));

    struct Environment {
        std::vector<std::pair<std::string, std::optional<std::string>>> values;
        void set(const std::string& name, const std::string& value) {
            const char* old = std::getenv(name.c_str());
            values.emplace_back(name, old ? std::optional<std::string>(old) : std::nullopt);
            setenv(name.c_str(), value.c_str(), 1);
        }
        ~Environment() {
            for (const auto& [name, value] : values) {
                if (value) setenv(name.c_str(), value->c_str(), 1);
                else unsetenv(name.c_str());
            }
        }
    } environment;
    environment.set("PYTHONPATH", w.ws + "/shadow-path");
    environment.set(caliper_env::kRunPrompt, "stale inherited prompt");
    environment.set(caliper_env::kRunPython, "");
    cr::ModelRunner::Options options;
    options.workspace = w.ws;
    if (check_fork) options.start_limit_s = 60;
    cr::ModelRunner runner(options);
    struct Guard { cr::ModelRunner& runner; ~Guard() { runner.shutdown(); } } guard{runner};
    cb::RunStartRequest request;
    request.kind = "inference";
    request.id = "inference-probe";
    request.model = "fixture model";
    request.dictionary = "fixture dictionary";
    request.prompt = u8"native prompt marker: 'quotes' \"double\" $value $(literal)\n\u03bb";
    request.params = json{{"prompt", "parameter override"}};
    const std::string hold = w.ws + "/hold-inference";
    if (check_fork) {
        std::ofstream(hold) << "held";
        environment.set(caliper_env::kTestInferenceHold, hold);
    }
    const auto wait_for_output = [&](const std::string& id) {
        // Hang guard: stops a stuck inference probe, not a speed bar.
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(15);
        do {
            if (runner.wait_for([&](const auto&) {
                    const auto output = read_file(w.ws + "/runs/" + id + "/output.log");
                    return !output.empty() && output.back() == '\n';
                }, 20)) return true;
        } while (std::chrono::steady_clock::now() < deadline);
        return false;
    };
    cb::RunEntry entry;
    REQUIRE(!runner.start(request, &entry));
    REQUIRE(wait_for_output(entry.id));
    const auto observed = json::parse(read_file(w.ws + "/runs/" + entry.id + "/output.log"));
    CHECK(observed.at("prompt_sha256") == "014352fd1b6ffba4ae7b72f3282b141b682998315ed1cfb7d38dc7e51d693bc5");
    CHECK(observed.at("model") == request.model);
    CHECK(observed.at("dictionary") == request.dictionary);
    CHECK(observed.at("params") == json{{"prompt_sha256", "49c55f34c6fd4deb504e86b271408e6a2eafd912d87c56a2786a984bf40c2f8c"}});
    CHECK(observed.at("prompt_removed") == true);
    CHECK(observed.at("executable") == w.ws + "/.venv/bin/python");
    const auto arguments = observed.at("original_argv").get<std::vector<std::string>>();
    CAPTURE(observed.at("original_argv").dump());
    REQUIRE(!arguments.empty());
    const std::vector<std::string> interpreter_options(arguments.begin() + 1, arguments.end());
    std::vector<std::string> expected{"-E", "-P", "-u", "-m", "caliper.interp._entry",
                                     "--model=" + request.model, "--dictionary=" + request.dictionary};
    CHECK(interpreter_options == expected);
    for (const char* key : {"original_argv", "argv"}) {
        CHECK(observed.at(key).dump().find("native prompt marker") == std::string::npos);
        CHECK(observed.at(key).dump().find("--prompt") == std::string::npos);
    }
    if (check_fork) {
        const auto kept = fs::path(w.ws) / "runs" / entry.id / "kept";
        fs::create_directory(kept);
        std::ofstream(kept / "checkpoint-3.json") << "{}";
        cb::RunForkRequest fork;
        fork.parent = entry.id;
        fork.step = 3;
        fork.params = {{"prompt", "fork parameter override"}};
        fork.interventions = one_ablate();
        cb::RunEntry child_entry;
        const auto fork_error = runner.fork(fork, &child_entry);
        REQUIRE_MESSAGE(!fork_error, fork_error.code << ": " << fork_error.message);
        REQUIRE(wait_for_output(child_entry.id));
        const auto forked = json::parse(read_file(w.ws + "/runs/" + child_entry.id + "/output.log"));
        CHECK(forked.at("original_argv") == observed.at("original_argv"));
        CHECK(forked.at("prompt_sha256") == observed.at("prompt_sha256"));
        CHECK(forked.at("params") == json{{"prompt_sha256", "39b4e34992ee0d750716c80183a045d7d99a989cf5531fcae01b3f582c0454df"}});
        CHECK(forked.at("prompt_removed") == true);
        CHECK(forked.at("parent") == entry.id);
        CHECK(forked.at("resume") == w.ws + "/runs/" + child_entry.id + "/resume-3.json");
        CHECK(forked.at("interventions") == fork.interventions);
        fs::remove(hold);
        REQUIRE(runner.wait_for(state_is(child_entry.id, "exited"), 15000));   // hang guard
    }
    REQUIRE(runner.wait_for(state_is(entry.id, "exited"), 15000));
    CHECK(runner.running_pids().empty());

    if (check_fork) return;
    auto script = w.start({"ordinary script argument"}, json::object(), "script-probe");
    script.script = "script_probe.py";
    script.script_path = w.ws + "/script_probe.py";
    REQUIRE(!runner.start(script, &entry));
    REQUIRE(runner.wait_for(state_is(entry.id, "exited"), 15000));
    const auto ordinary = json::parse(read_file(w.ws + "/runs/" + entry.id + "/output.log"));
    CHECK(ordinary.at("argv") == script.args);
    CHECK(ordinary.at("value") == "script path retained");
    CHECK(ordinary.at("prompt_removed") == true);
    CHECK(runner.running_pids().empty());
}

TEST_CASE("runner: RunConnection subscribes to heatmap and image views and keeps bounded stamped history") {
    namespace wire = caliper_net::wire;
    caliper_net::Server server;
    std::string why;
    REQUIRE(server.listen(0, &why));
    // Per-view cap of 3 snapshots, per-run cap of 64 bytes (4 snapshots of 16 bytes each across all views).
    cr::RunConnection connection(256, 3, 64);
    REQUIRE(connection.open("ws://127.0.0.1:" + std::to_string(server.port()) +
                            "/v3/stream?token=snapshot_fixture_0123456789", &why));
    caliper_net::ConnId peer = 0;
    bool hello_has_timelines = false;
    std::map<std::string, wire::Subscribe> subs;
    std::uint32_t pong = 0;

    const auto send = [&](const wire::Message& message) {
        std::vector<std::uint8_t> bytes;
        REQUIRE(wire::encode(message, &bytes));
        REQUIRE(server.send(peer, bytes.data(), bytes.size()));
    };
    const auto pump = [&] {
        connection.poll(0);
        for (auto& event : server.poll(5)) {
            if (event.type == caliper_net::Event::Type::Request) REQUIRE(server.accept(event.conn));
            if (event.type != caliper_net::Event::Type::Message) continue;
            peer = event.conn;
            wire::Message message;
            REQUIRE(wire::decode(event.data.data(), event.data.size(), &message).ok());
            if (const auto* hello = std::get_if<wire::Hello>(&message)) {
                hello_has_timelines = std::find(hello->capabilities.begin(), hello->capabilities.end(),
                                                CALIPER_NET_CAP_TIMELINES) != hello->capabilities.end();
                wire::Welcome welcome;
                welcome.role = CALIPER_NET_ROLE_PRODUCER;
                welcome.session = wire::Identity{"snap-fixture", "fixture.py", 1, 1}.to_json();
                welcome.capabilities = {CALIPER_NET_CAP_CONTROLS, CALIPER_NET_CAP_TIMELINES};
                welcome.control = true;
                send(welcome);

                caliper_net::Json views_json = caliper_net::Json::array();
                auto add_view = [&](std::uint64_t id, const char* name, int64_t kind) {
                    caliper_net::Json v = caliper_net::Json::object();
                    v.set("id", id);
                    v.set("name", name);
                    v.set("kind", kind);
                    v.set("sources", caliper_net::Json::array());
                    views_json.push(std::move(v));
                };
                add_view(1, "loss", CALIPER_NET_KIND_SERIES);
                add_view(2, "lora_norms", CALIPER_NET_KIND_HEATMAP);
                add_view(3, "sample", CALIPER_NET_KIND_IMAGE);

                caliper_net::Json timelines = caliper_net::Json::array();
                caliper_net::Json t0 = caliper_net::Json::object();
                t0.set("name", "step");
                t0.set("kind", CALIPER_NET_TIMELINE_SEQUENCE);
                caliper_net::Json t1 = caliper_net::Json::object();
                t1.set("name", "time");
                t1.set("kind", CALIPER_NET_TIMELINE_TIME);
                timelines.push(std::move(t0));
                timelines.push(std::move(t1));

                wire::Views views;
                views.session = "snap-fixture";
                views.views = std::move(views_json);
                views.timelines = std::move(timelines);
                send(views);
            } else if (const auto* sub = std::get_if<wire::Subscribe>(&message)) {
                subs[sub->view] = *sub;
            } else if (const auto* reply = std::get_if<wire::Pong>(&message)) {
                pong = reply->nonce;
            }
        }
        connection.poll(5);
    };
    const auto until = [&](const std::function<bool()>& ready) {
        // Hang guard: stops a stuck loopback exchange, not a speed bar.
        for (unsigned i = 0; i < 200 && !ready(); ++i) pump();
        REQUIRE(ready());
    };
    const auto sync_wire = [&](std::uint32_t nonce) {
        send(wire::Ping{nonce});
        until([&] { return pong == nonce; });
    };

    until([&] { return subs.size() == 3; });
    CHECK(hello_has_timelines);
    REQUIRE(subs.count("loss") == 1);
    REQUIRE(subs.count("lora_norms") == 1);
    REQUIRE(subs.count("sample") == 1);
    CHECK(subs.at("lora_norms").max_rate.has_value());
    CHECK(subs.at("sample").max_rate.has_value());

    std::uint64_t seq = 1;
    const auto send_heatmap = [&](const std::vector<float>& vals, std::vector<int64_t> shape,
                                  std::optional<std::int64_t> step) {
        wire::Snapshot sn;
        sn.sub = subs.at("lora_norms").sub;
        sn.view = "lora_norms";
        sn.seq = seq++;
        sn.stamp_ns = seq * 1000;
        sn.kind = CALIPER_NET_KIND_HEATMAP;
        sn.data = wire::Section::make("data", CALIPER_NET_DTYPE_F32, std::move(shape),
                                      vals.data(), vals.size() * sizeof(float));
        std::int64_t stamp_buf[2] = {step.value_or(CALIPER_NET_STAMP_ABSENT), static_cast<std::int64_t>(sn.stamp_ns)};
        if (step) {
            sn.stamp = wire::Section::make("stamp", CALIPER_NET_DTYPE_I64, {2}, stamp_buf, sizeof(stamp_buf));
        }
        send(sn);
    };
    const auto send_image = [&](const std::vector<std::uint8_t>& px, std::vector<int64_t> shape,
                                std::optional<std::int64_t> step) {
        wire::Snapshot sn;
        sn.sub = subs.at("sample").sub;
        sn.view = "sample";
        sn.seq = seq++;
        sn.stamp_ns = seq * 1000;
        sn.kind = CALIPER_NET_KIND_IMAGE;
        sn.data = wire::Section::make("data", CALIPER_NET_DTYPE_U8, std::move(shape), px.data(), px.size());
        std::int64_t stamp_buf[2] = {step.value_or(CALIPER_NET_STAMP_ABSENT), static_cast<std::int64_t>(sn.stamp_ns)};
        if (step) {
            sn.stamp = wire::Section::make("stamp", CALIPER_NET_DTYPE_I64, {2}, stamp_buf, sizeof(stamp_buf));
        }
        send(sn);
    };

    // 1. Unstamped snapshot updates latest without entering history.
    send_heatmap({1.0f, 2.0f, 3.0f, 4.0f}, {2, 2}, std::nullopt);
    sync_wire(1);
    REQUIRE(connection.snapshots().count("lora_norms") == 1);
    {
        const auto& s = connection.snapshots().at("lora_norms");
        CHECK(s.dtype == cr::RunConnection::SnapshotDtype::f32);
        CHECK(s.shape == std::vector<std::int64_t>{2, 2});
        CHECK_FALSE(s.step.has_value());
        CHECK(s.generation == 1);
        CHECK(s.history.empty());
        CHECK_FALSE(s.uniform_history());
    }

    // 2. Stamped heatmap snapshots: same step replaces in-place; distinct steps append.
    send_heatmap({10.0f, 10.0f, 10.0f, 10.0f}, {2, 2}, 10);
    send_heatmap({11.0f, 11.0f, 11.0f, 11.0f}, {2, 2}, 10);  // replaces step 10 in-place
    send_heatmap({20.0f, 20.0f, 20.0f, 20.0f}, {2, 2}, 20);
    send_heatmap({30.0f, 30.0f, 30.0f, 30.0f}, {2, 2}, 30);
    sync_wire(2);
    {
        const auto& s = connection.snapshots().at("lora_norms");
        REQUIRE(s.history.size() == 3);
        CHECK(s.uniform_history());
        CHECK(s.history[0].step == 10);
        float first_val = 0.0f;
        std::memcpy(&first_val, s.history[0].bytes.data(), sizeof(float));
        CHECK(first_val == 11.0f);
        CHECK(s.history[1].step == 20);
        CHECK(s.history[2].step == 30);
        CHECK(connection.snapshot_history_bytes() == 48);
    }

    // 3. Per-view cap (3) drops step 10 when step 40 arrives.
    send_heatmap({40.0f, 40.0f, 40.0f, 40.0f}, {2, 2}, 40);
    sync_wire(3);
    {
        const auto& s = connection.snapshots().at("lora_norms");
        REQUIRE(s.history.size() == 3);
        CHECK(s.history[0].step == 20);
        CHECK(s.history[1].step == 30);
        CHECK(s.history[2].step == 40);
        CHECK(connection.snapshot_history_bytes() == 48);
    }

    // 4. Per-run byte cap (64 bytes): adding two 16-byte image snapshots evicts the globally oldest heatmap entry.
    send_image(std::vector<std::uint8_t>(16, 55), {2, 2, 4}, 25);
    send_image(std::vector<std::uint8_t>(16, 66), {2, 2, 4}, 35);
    sync_wire(4);
    {
        CHECK(connection.snapshot_history_bytes() == 64);
        const auto& hm = connection.snapshots().at("lora_norms");
        const auto& im = connection.snapshots().at("sample");
        REQUIRE(hm.history.size() == 2);
        CHECK(hm.history[0].step == 30);
        CHECK(hm.history[1].step == 40);
        REQUIRE(im.history.size() == 2);
        CHECK(im.history[0].step == 25);
        CHECK(im.history[1].step == 35);
        CHECK(im.uniform_history());
    }

    // 5. Mixed shape inside history makes uniform_history() false while mixed, then true once the old shape ages out.
    send_heatmap({1.0f, 2.0f, 3.0f, 4.0f}, {1, 4}, 50);
    sync_wire(5);
    {
        const auto& hm = connection.snapshots().at("lora_norms");
        CHECK(hm.shape == std::vector<std::int64_t>{1, 4});
        REQUIRE(hm.history.size() == 2);
        CHECK_FALSE(hm.uniform_history());
        CHECK(connection.snapshot_history_bytes() == 64);
    }
    send_heatmap({5.0f, 6.0f, 7.0f, 8.0f}, {1, 4}, 60);
    sync_wire(6);
    {
        const auto& hm = connection.snapshots().at("lora_norms");
        REQUIRE(hm.history.size() == 2);
        CHECK(hm.uniform_history());
        CHECK(hm.history[0].step == 50);
        CHECK(hm.history[1].step == 60);
        CHECK(connection.snapshot_history_bytes() == 64);
    }
    connection.close();
}

TEST_CASE("runner: heatmap and image views expose latest, steps, and history across parent and fork") {
    if (std::string(CALIPER_RUNNER_TEST_PYTHON).empty()) {
        MESSAGE("skipped: the build names no Python that imports Caliper LIB");
        return;
    }
    Workspace w("runner_tensor_sources");
    std::ofstream script(w.ws + "/scripts/multi_views.py");
    script << R"PY(import json
import os
import time
import torch
import caliper


def main() -> None:
    run_dir = os.environ["CALIPER_RUN_DIR"]
    link_file = os.environ["CALIPER_RUN_LINK_FILE"]
    params = json.loads(os.environ.get("CALIPER_RUN_PARAMS") or "{}")
    resume = os.environ.get("CALIPER_RUN_RESUME")

    state = {"step": 0, "stop": False}
    tag0 = 1
    if resume:
        with open(resume, encoding="utf-8") as f:
            saved = json.load(f)
        state["step"] = int(saved["step"])
        tag0 = int(saved["params"]["tag"])
    tag = caliper.param("tag", int(params.get("tag", tag0)), min=1, max=100)

    def checkpoint() -> str:
        path = os.path.join(run_dir, f"checkpoint-{state['step']}.json")
        with open(path + ".tmp", "w", encoding="utf-8") as f:
            json.dump({"step": state["step"], "params": {"tag": int(tag.value)}}, f)
        os.replace(path + ".tmp", path)
        return path

    def stop() -> str:
        state["stop"] = True
        return "stopping"

    caliper.action("caliper.checkpoint", checkpoint)
    caliper.action("caliper.stop", stop)
    server = caliper.serve()
    with open(link_file + ".tmp", "w", encoding="utf-8") as f:
        f.write(server.url)
    os.replace(link_file + ".tmp", link_file)

    for _ in range(10000):
        state["step"] += 1
        caliper.step(state["step"])
        if state["stop"]:
            caliper.flush()
            raise SystemExit(0)
        t = int(tag.value)
        s = state["step"]
        caliper.series(float(t * 10 + s), name="loss")
        hm = torch.full((4, 4), float(t * 100 + s), dtype=torch.float32)
        caliper.show(hm, name="lora_norms", rate=0)
        px = torch.empty((4, 4, 4), dtype=torch.uint8)
        px[..., 0] = t
        px[..., 1] = s & 0xFF
        px[..., 2] = (s * 3) & 0xFF
        px[..., 3] = 255
        caliper.show(px, name="sample", rate=0)
        time.sleep(0.05)


if __name__ == "__main__":
    main()
)PY";
    script.close();

    cr::ModelRunner::Options o;
    o.workspace = w.ws;
    o.python = w.python;
    o.start_limit_s = 60.0;
    cr::ModelRunner runner(o);
    struct Guard {
        cr::ModelRunner& r;
        ~Guard() { r.shutdown(); }
    } guard{runner};

    cb::RunStartRequest start_req;
    start_req.script_path = w.ws + "/scripts/multi_views.py";
    start_req.script = "scripts/multi_views.py";
    start_req.params = json{{"tag", 1}};
    start_req.id = "parent";
    cb::RunEntry parent;
    REQUIRE(!runner.start(start_req, &parent));
    REQUIRE(runner.wait_for(state_is("parent", "running"), 60000));   // hang guard

    auto has_steps = [&](const std::string& id, std::uint64_t want) {
        cb::ServedData d = runner.data_source()->read(id, cb::ServedRequest());
        return !d.error && d.tensor.valid() && d.tensor.numel() >= want;
    };
    REQUIRE(runner.wait_for([&](const auto&) {
        return has_steps("run:parent/lora_norms/steps", 3) && has_steps("run:parent/sample/steps", 3);
    }, 60000));

    cb::RunForkRequest fork_req;
    fork_req.parent = "parent";
    fork_req.params = json{{"tag", 2}};
    fork_req.id = "child";
    cb::RunEntry child;
    REQUIRE(!runner.fork(fork_req, &child));
    REQUIRE(runner.wait_for(state_is("child", "running"), 60000));
    REQUIRE(runner.wait_for([&](const auto&) {
        return has_steps("run:child/lora_norms/steps", 2) && has_steps("run:child/sample/steps", 2);
    }, 60000));

    // Verify catalog entries for both parent and fork simultaneously.
    cb::CatalogFilter filter;
    filter.kind = cb::CatalogKind::run;
    const cb::CatalogListResult listed = runner.catalog_provider()->list(filter);
    std::map<std::string, cb::CatalogEntry> by_id;
    for (const cb::CatalogEntry& e : listed.entries) {
        REQUIRE_MESSAGE(cb::validate_catalog_entry(e).ok(), e.id);
        by_id[e.id] = e;
    }
    for (const std::string& run_id : {std::string("parent"), std::string("child")}) {
        REQUIRE(by_id.count("run:" + run_id + "/loss") == 1);
        CHECK(by_id.at("run:" + run_id + "/loss").origin.view_type == "series");

        REQUIRE(by_id.count("run:" + run_id + "/lora_norms") == 1);
        const auto& hm_e = by_id.at("run:" + run_id + "/lora_norms");
        CHECK(hm_e.origin.view_type == "heatmap");
        CHECK(hm_e.dtype == cb::CatalogDtype::f32);
        CHECK(hm_e.shape == std::vector<std::int64_t>{4, 4});

        REQUIRE(by_id.count("run:" + run_id + "/lora_norms/steps") == 1);
        const auto& hm_steps_e = by_id.at("run:" + run_id + "/lora_norms/steps");
        CHECK(hm_steps_e.dtype == cb::CatalogDtype::f32);
        REQUIRE(hm_steps_e.shape);
        CHECK(hm_steps_e.shape->size() == 1);

        REQUIRE(by_id.count("run:" + run_id + "/lora_norms/history") == 1);
        const auto& hm_hist_e = by_id.at("run:" + run_id + "/lora_norms/history");
        CHECK(hm_hist_e.dtype == cb::CatalogDtype::f32);
        REQUIRE(hm_hist_e.shape);
        REQUIRE(hm_hist_e.shape->size() == 3);
        CHECK((*hm_hist_e.shape)[1] == 4);
        CHECK((*hm_hist_e.shape)[2] == 4);

        REQUIRE(by_id.count("run:" + run_id + "/sample") == 1);
        const auto& im_e = by_id.at("run:" + run_id + "/sample");
        CHECK(im_e.origin.view_type == "image");
        CHECK(im_e.dtype == cb::CatalogDtype::u8);
        CHECK(im_e.shape == std::vector<std::int64_t>{4, 4, 4});

        REQUIRE(by_id.count("run:" + run_id + "/sample/steps") == 1);
        REQUIRE(by_id.count("run:" + run_id + "/sample/history") == 1);
        const auto& im_hist_e = by_id.at("run:" + run_id + "/sample/history");
        CHECK(im_hist_e.dtype == cb::CatalogDtype::u8);
        REQUIRE(im_hist_e.shape);
        REQUIRE(im_hist_e.shape->size() == 4);
        CHECK((*im_hist_e.shape)[1] == 4);
        CHECK((*im_hist_e.shape)[2] == 4);
        CHECK((*im_hist_e.shape)[3] == 4);
    }

    auto verify_run_views = [&](const std::string& run_id, int tag) {
        auto ds = runner.data_source();
        auto cp = runner.catalog_provider();

        // Heatmap latest, steps, and history.
        CHECK(ds->generation("run:" + run_id + "/lora_norms") > 0);
        CHECK(ds->generation("run:" + run_id + "/lora_norms/steps") > 0);
        CHECK(ds->generation("run:" + run_id + "/lora_norms/history") > 0);
        const cb::ServedData hm_latest = ds->read("run:" + run_id + "/lora_norms", cb::ServedRequest());
        REQUIRE(!hm_latest.error);
        CHECK(hm_latest.tensor.dtype() == cb::DType::f32);
        CHECK(hm_latest.tensor.shape() == std::vector<std::int64_t>{4, 4});
        CHECK(hm_latest.generation > 0);

        const cb::ServedData hm_steps = ds->read("run:" + run_id + "/lora_norms/steps", cb::ServedRequest());
        const cb::ServedData hm_hist = ds->read("run:" + run_id + "/lora_norms/history", cb::ServedRequest());
        REQUIRE(!hm_steps.error);
        REQUIRE(!hm_hist.error);
        CHECK(hm_steps.tensor.dtype() == cb::DType::f32);
        CHECK(hm_hist.tensor.dtype() == cb::DType::f32);
        const std::uint64_t k_hm = std::min<std::uint64_t>(hm_steps.tensor.numel(),
                                                           static_cast<std::uint64_t>(hm_hist.tensor.shape().at(0)));
        REQUIRE(k_hm >= 2);
        for (std::uint64_t k = 0; k < k_hm; ++k) {
            const float step_v = static_cast<float>(hm_steps.tensor.element(k));
            if (k > 0) CHECK(step_v > static_cast<float>(hm_steps.tensor.element(k - 1)));
            const float expected = static_cast<float>(tag * 100) + step_v;
            CHECK(static_cast<float>(hm_hist.tensor.element(k * 16)) == expected);
            CHECK(static_cast<float>(hm_hist.tensor.element(k * 16 + 15)) == expected);
        }

        // Image latest, steps, and history.
        CHECK(ds->generation("run:" + run_id + "/sample") > 0);
        CHECK(ds->generation("run:" + run_id + "/sample/steps") > 0);
        CHECK(ds->generation("run:" + run_id + "/sample/history") > 0);
        const cb::ServedData im_latest = ds->read("run:" + run_id + "/sample", cb::ServedRequest());
        REQUIRE(!im_latest.error);
        CHECK(im_latest.tensor.dtype() == cb::DType::u8);
        CHECK(im_latest.tensor.shape() == std::vector<std::int64_t>{4, 4, 4});
        CHECK(im_latest.tensor.data()[0] == static_cast<std::uint8_t>(tag));
        CHECK(im_latest.tensor.data()[3] == 255);

        const cb::ServedData im_steps = ds->read("run:" + run_id + "/sample/steps", cb::ServedRequest());
        const cb::ServedData im_hist = ds->read("run:" + run_id + "/sample/history", cb::ServedRequest());
        REQUIRE(!im_steps.error);
        REQUIRE(!im_hist.error);
        CHECK(im_steps.tensor.dtype() == cb::DType::f32);
        CHECK(im_hist.tensor.dtype() == cb::DType::u8);
        const std::uint64_t k_im = std::min<std::uint64_t>(im_steps.tensor.numel(),
                                                           static_cast<std::uint64_t>(im_hist.tensor.shape().at(0)));
        REQUIRE(k_im >= 2);
        for (std::uint64_t k = 0; k < k_im; ++k) {
            const int step_i = static_cast<int>(im_steps.tensor.element(k));
            if (k > 0) CHECK(step_i > static_cast<int>(im_steps.tensor.element(k - 1)));
            const std::uint8_t* frame = im_hist.tensor.data() + k * 64;
            CHECK(frame[0] == static_cast<std::uint8_t>(tag));
            CHECK(frame[1] == static_cast<std::uint8_t>(step_i & 0xFF));
            CHECK(frame[2] == static_cast<std::uint8_t>((step_i * 3) & 0xFF));
            CHECK(frame[3] == 255);
        }

        // Catalog sample() and max_bytes enforcement.
        const cb::CatalogSampleResult s_im = cp->sample("run:" + run_id + "/sample", cb::CatalogSampleRequest());
        REQUIRE(!s_im.error);
        CHECK(s_im.sample.dtype == cb::CatalogDtype::u8);
        CHECK(s_im.sample.shape == std::vector<std::int64_t>{4, 4, 4});

        const cb::CatalogSampleResult s_hist = cp->sample("run:" + run_id + "/sample/history", cb::CatalogSampleRequest());
        REQUIRE(!s_hist.error);
        CHECK(s_hist.sample.dtype == cb::CatalogDtype::u8);
        REQUIRE(s_hist.sample.shape);
        CHECK(s_hist.sample.shape->size() == 4);

        cb::ServedRequest tiny;
        tiny.max_bytes = 1;
        CHECK(ds->read("run:" + run_id + "/sample", tiny).error.code == caliper_codes::kResolveTooLarge);
        CHECK(ds->read("run:" + run_id + "/sample/history", tiny).error.code == caliper_codes::kResolveTooLarge);
    };

    verify_run_views("parent", 1);
    verify_run_views("child", 2);

    // Stop both runs cleanly and verify snapshot sources remain readable afterward.
    cb::RunEntry stopped;
    REQUIRE(!runner.stop("parent", 30, &stopped));
    REQUIRE(!runner.stop("child", 30, &stopped));
    REQUIRE(runner.wait_for(state_is("parent", "exited"), 60000));
    REQUIRE(runner.wait_for(state_is("child", "exited"), 60000));
    CHECK(runner.running_pids().empty());

    verify_run_views("parent", 1);
    verify_run_views("child", 2);
}

TEST_CASE("runner: a shipped start takes the interpreter and the import path from the app, not the workspace") {
    Workspace w("shipped-start");
    struct Environment {
        std::optional<std::string> old;
        Environment() {
            if (const char* value = std::getenv(caliper_env::kRunPython)) old = value;
            unsetenv(caliper_env::kRunPython);
        }
        ~Environment() {
            if (old) setenv(caliper_env::kRunPython, old->c_str(), 1);
        }
    } environment;
    // The interpreter: a workspace .venv is used for an ordinary start and skipped for a shipped one.
    fs::create_directories(w.ws + "/.venv/bin");
    std::ofstream(w.ws + "/.venv/bin/python") << "";
    cr::ModelRunner::Options options;
    options.workspace = w.ws;
    std::string error;
    CHECK(cr::runner_python(options, &error, false) == w.ws + "/.venv/bin/python");
    CHECK(cr::runner_python(options, &error, true) != w.ws + "/.venv/bin/python");
    options.python = w.python;
    CHECK(cr::runner_python(options, &error, true) == w.python);

    // The import path: a module beside the script is found by an ordinary start and not by a shipped one.
    std::ofstream(w.ws + "/shadowmod.py") << "";
    std::ofstream(w.ws + "/path_probe.py")
        << "import importlib.util, json, sys\n"
           "print(json.dumps({'found': importlib.util.find_spec('shadowmod') is not None,\n"
           "                  'safe_path': bool(sys.flags.safe_path)}))\n";
    cr::ModelRunner runner(options);
    struct Guard { cr::ModelRunner& runner; ~Guard() { runner.shutdown(); } } guard{runner};
    for (const bool shipped : {false, true}) {
        cb::RunStartRequest request;
        request.script = "path_probe.py";
        request.script_path = w.ws + "/path_probe.py";
        request.id = shipped ? "probe-shipped" : "probe-ordinary";
        request.shipped = shipped;
        cb::RunEntry entry;
        REQUIRE(!runner.start(request, &entry));
        REQUIRE(runner.wait_for(state_is(entry.id, "exited"), 15000));   // hang guard
        const auto seen = json::parse(read_file(w.ws + "/runs/" + entry.id + "/output.log"));
        CHECK(seen.at("found") == !shipped);
        CHECK(seen.at("safe_path") == shipped);
    }
    CHECK(runner.running_pids().empty());
}

TEST_CASE("runner: the interpreter that a card names is the one that the start runs") {
    Workspace w("interpreter-line");
    struct Environment {
        std::optional<std::string> old;
        Environment() {
            if (const char* value = std::getenv(caliper_env::kRunPython)) old = value;
            unsetenv(caliper_env::kRunPython);
        }
        ~Environment() {
            if (old) setenv(caliper_env::kRunPython, old->c_str(), 1);
        }
    } environment;
    // A workspace .venv whose interpreter writes its own name into a marker file and ends.
    fs::create_directories(w.ws + "/.venv/bin");
    const std::string venv_python = w.ws + "/.venv/bin/python";
    const std::string marker = w.ws + "/marker.txt";
    std::ofstream(venv_python) << "#!/bin/sh\necho \"$0\" > '" << marker << "'\n";
    fs::permissions(venv_python, fs::perms::owner_all);
    std::ofstream(w.ws + "/.venv/pyvenv.cfg") << "home = /usr/bin\nversion = 3.12.4\n";

    cr::ModelRunner::Options options;
    options.workspace = w.ws;
    std::string error;
    const cb::RunInterpreter chosen = cr::runner_interpreter(options, &error, false);
    CHECK(chosen.path == venv_python);
    CHECK(chosen.source == "workspace");
    CHECK(chosen.version == "3.12.4");
    // Wait bound derived from ModelRunner::Options::start_limit_s (registry/limits.toml
    // [limit.runner_start_limit_s], 120 s), bounded below the 300 s ctest suite timeout in
    // src/host/runner/runner.cmake; acts only as a hang guard for the one-line shell fixture's exit.
    const int child_exit_wait_ms = static_cast<int>(cr::ModelRunner::Options{}.start_limit_s * 1000.0);
    {
        cr::ModelRunner runner(options);
        struct Guard { cr::ModelRunner& runner; ~Guard() { runner.shutdown(); } } guard{runner};
        CHECK(runner.interpreter().path == chosen.path);   // the runner's own answer is the same choice
        cb::RunStartRequest request = w.start({});
        request.id = "named";
        cb::RunEntry entry;
        REQUIRE(!runner.start(request, &entry));
        REQUIRE(runner.wait_for(state_is(entry.id, "exited"), child_exit_wait_ms));
        CHECK(read_file(marker) == venv_python + "\n");   // the start ran exactly the named interpreter
    }
    // The other configured sources: environment, option, and demo.
    setenv(caliper_env::kRunPython, venv_python.c_str(), 1);
    CHECK(cr::runner_interpreter(options, &error, false).source == "environment");
    options.python = venv_python;
    CHECK(cr::runner_interpreter(options, &error, false).source == "option");
    options.python_source = "demo";
    CHECK(cr::runner_interpreter(options, &error, false).source == "demo");
    options.python_source.clear();
    // A shipped start skips the workspace choice, so the card for it would not name the .venv.
    options.python.clear();
    unsetenv(caliper_env::kRunPython);
    CHECK(cr::runner_interpreter(options, &error, true).source != "workspace");

    // Managed and PATH fallback sources (tested deterministically via set_app_data_dir_override and PATH).
    struct DataAndPathGuard {
        std::optional<std::string> old_path;
        DataAndPathGuard() {
            if (const char* v = std::getenv("PATH")) old_path = v;
        }
        ~DataAndPathGuard() {
            caliper::set_app_data_dir_override("");
            if (old_path) setenv("PATH", old_path->c_str(), 1);
            else unsetenv("PATH");
        }
    } data_path_guard;

    const std::string managed_data = w.ws + "/managed-data";
    fs::create_directories(managed_data + "/venv/bin");
    const std::string managed_py = managed_data + "/venv/bin/python";
    std::ofstream(managed_py) << "#!/bin/sh\nexit 0\n";
    fs::permissions(managed_py, fs::perms::owner_all);
    std::ofstream(managed_data + "/venv/pyvenv.cfg") << "home = /usr/bin\nversion = 3.12.7\n";
    caliper::set_app_data_dir_override(managed_data);
    {
        const cb::RunInterpreter managed = cr::runner_interpreter(options, &error, true);
        CHECK(managed.path == managed_py);
        CHECK(managed.source == "managed");
        CHECK(managed.version == "3.12.7");
    }

    const std::string empty_data = w.ws + "/empty-data";
    const std::string fake_path_bin = w.ws + "/fake-path-bin";
    fs::create_directories(empty_data);
    fs::create_directories(fake_path_bin);
    const std::string path_py = fake_path_bin + "/python3";
    std::ofstream(path_py) << "#!/bin/sh\nexit 0\n";
    fs::permissions(path_py, fs::perms::owner_all);
    caliper::set_app_data_dir_override(empty_data);
    setenv("PATH", fake_path_bin.c_str(), 1);
    {
        const cb::RunInterpreter from_path = cr::runner_interpreter(options, &error, true);
        CHECK(from_path.path == path_py);
        CHECK(from_path.source == "path");
        CHECK(from_path.version.empty());
    }
}

#ifndef _WIN32
TEST_CASE("runner: pyvenv.cfg FIFO and oversized file never block runner_interpreter or identity checks") {
    Workspace w("pyvenv-nonblocking");
    struct Environment {
        std::optional<std::string> old;
        Environment() {
            if (const char* value = std::getenv(caliper_env::kRunPython)) old = value;
            unsetenv(caliper_env::kRunPython);
        }
        ~Environment() {
            if (old) setenv(caliper_env::kRunPython, old->c_str(), 1);
            else unsetenv(caliper_env::kRunPython);
        }
    } environment;

    fs::create_directories(w.ws + "/.venv/bin");
    const std::string venv_python = w.ws + "/.venv/bin/python";
    const std::string venv_cfg = w.ws + "/.venv/pyvenv.cfg";
    std::ofstream(venv_python) << "#!/bin/sh\nexit 0\n";
    fs::permissions(venv_python, fs::perms::owner_all);

    // Place a named pipe (FIFO) at .venv/pyvenv.cfg with no writer: open() without O_NONBLOCK would hang forever.
    REQUIRE(::mkfifo(venv_cfg.c_str(), 0600) == 0);
    cr::ModelRunner::Options options;
    options.workspace = w.ws;
    std::string error;
    const cb::RunInterpreter fifo_choice = cr::runner_interpreter(options, &error, false);
    CHECK(fifo_choice.path == venv_python);
    CHECK(fifo_choice.source == "workspace");
    CHECK(fifo_choice.version.empty());
    const std::string fifo_identity = cb::run_interpreter_identity(venv_python);
    CHECK_FALSE(fifo_identity.empty());
    fs::remove(venv_cfg);

    // A regular pyvenv.cfg larger than the 4096-byte read cap stops at the cap and never reads unbounded content.
    {
        std::ofstream out(venv_cfg, std::ios::binary);
        out << std::string(5000, ' ') << "\nversion = 3.99.9\n";
    }
    const cb::RunInterpreter big_choice = cr::runner_interpreter(options, &error, false);
    CHECK(big_choice.path == venv_python);
    CHECK(big_choice.source == "workspace");
    CHECK(big_choice.version.empty());
}

TEST_CASE("runner: ModelRunner::start enforces reviewed_interpreter and launches its exact path when valid") {
    Workspace w("reviewed-interpreter-enforce");
    struct Environment {
        std::optional<std::string> old;
        Environment() {
            if (const char* value = std::getenv(caliper_env::kRunPython)) old = value;
            unsetenv(caliper_env::kRunPython);
        }
        ~Environment() {
            if (old) setenv(caliper_env::kRunPython, old->c_str(), 1);
            else unsetenv(caliper_env::kRunPython);
        }
    } environment;

    const std::string marker_a = w.ws + "/ran_a.txt";
    const std::string marker_b = w.ws + "/ran_b.txt";
    const fs::path py_a = fs::path(w.ws) / "py-a";
    const fs::path py_b = fs::path(w.ws) / "py-b";
    std::ofstream(py_a) << "#!/bin/sh\necho \"$0\" > '" << marker_a << "'\n";
    std::ofstream(py_b) << "#!/bin/sh\necho \"$0\" > '" << marker_b << "'\n";
    fs::permissions(py_a, fs::perms::owner_all);
    fs::permissions(py_b, fs::perms::owner_all);

    fs::create_directories(w.ws + "/.venv/bin");
    const std::string venv_python = w.ws + "/.venv/bin/python";
    const std::string venv_cfg = w.ws + "/.venv/pyvenv.cfg";
    fs::create_symlink(py_a, venv_python);
    std::ofstream(venv_cfg) << "home = /usr/bin\nversion = 3.12.4\n";

    cr::ModelRunner::Options options;
    options.workspace = w.ws;
    cr::ModelRunner runner(options);
    struct Guard { cr::ModelRunner& runner; ~Guard() { runner.shutdown(); } } guard{runner};

    const cb::RunInterpreter reviewed = runner.interpreter();
    const std::string reviewed_identity = cb::run_interpreter_identity(reviewed.path);
    REQUIRE(reviewed.path == venv_python);
    REQUIRE(reviewed.source == "workspace");
    REQUIRE(reviewed.version == "3.12.4");
    REQUIRE_FALSE(reviewed_identity.empty());

    // Wait bound derived from ModelRunner::Options::start_limit_s (registry/limits.toml
    // [limit.runner_start_limit_s], 120 s), bounded below the 300 s ctest suite timeout in
    // src/host/runner/runner.cmake; acts only as a hang guard for the one-line shell fixture's exit.
    const int child_exit_wait_ms = static_cast<int>(cr::ModelRunner::Options{}.start_limit_s * 1000.0);

    // Matching reviewed_interpreter succeeds and runs the exact reviewed path.
    {
        cb::RunStartRequest req = w.start({});
        req.id = "match-ok";
        req.reviewed_interpreter = reviewed;
        req.reviewed_interpreter_identity = reviewed_identity;
        cb::RunEntry entry;
        REQUIRE_MESSAGE(!runner.start(req, &entry), "matching reviewed_interpreter should launch");
        REQUIRE(runner.wait_for(state_is(entry.id, "exited"), child_exit_wait_ms));
        CHECK(read_file(marker_a) == venv_python + "\n");
        fs::remove(marker_a);
    }

    // Source changes from workspace to environment (same path and version): refused cleanly.
    {
        setenv(caliper_env::kRunPython, venv_python.c_str(), 1);
        cb::RunStartRequest req = w.start({});
        req.id = "source-env-refused";
        req.reviewed_interpreter = reviewed;
        cb::RunEntry entry;
        const cb::Error err = runner.start(req, &entry);
        CHECK(err.code == caliper_codes::kHistoryConflict);
        CHECK_FALSE(fs::exists(w.ws + "/runs/source-env-refused"));
        CHECK_FALSE(fs::exists(marker_a));
        unsetenv(caliper_env::kRunPython);
    }

    // Version changes in pyvenv.cfg (same path and source): refused cleanly.
    {
        std::ofstream(venv_cfg) << "home = /usr/bin\nversion = 3.13.0\n";
        cb::RunStartRequest req = w.start({});
        req.id = "version-refused";
        req.reviewed_interpreter = reviewed;
        cb::RunEntry entry;
        const cb::Error err = runner.start(req, &entry);
        CHECK(err.code == caliper_codes::kHistoryConflict);
        CHECK_FALSE(fs::exists(w.ws + "/runs/version-refused"));
        CHECK_FALSE(fs::exists(marker_a));
        std::ofstream(venv_cfg) << "home = /usr/bin\nversion = 3.12.4\n";
    }

    // Path mismatch: refused cleanly.
    {
        cb::RunStartRequest req = w.start({});
        req.id = "path-refused";
        req.reviewed_interpreter = cb::RunInterpreter{"/other/python", "workspace", "3.12.4"};
        cb::RunEntry entry;
        const cb::Error err = runner.start(req, &entry);
        CHECK(err.code == caliper_codes::kHistoryConflict);
        CHECK_FALSE(fs::exists(w.ws + "/runs/path-refused"));
        CHECK_FALSE(fs::exists(marker_a));
    }

    // Symlink target swap (same path, source, and version): refused via reviewed_interpreter_identity.
    {
        fs::remove(venv_python);
        fs::create_symlink(py_b, venv_python);
        cb::RunStartRequest req = w.start({});
        req.id = "symlink-refused";
        req.reviewed_interpreter = reviewed;
        req.reviewed_interpreter_identity = reviewed_identity;
        cb::RunEntry entry;
        const cb::Error err = runner.start(req, &entry);
        CHECK(err.code == caliper_codes::kHistoryConflict);
        CHECK_FALSE(fs::exists(w.ws + "/runs/symlink-refused"));
        CHECK_FALSE(fs::exists(marker_a));
        CHECK_FALSE(fs::exists(marker_b));
        fs::remove(venv_python);
        fs::create_symlink(py_a, venv_python);
    }

    // pyvenv.cfg home change (same path, source, and version): refused via reviewed_interpreter_identity.
    {
        std::ofstream(venv_cfg) << "home = /evil/bin\nversion = 3.12.4\n";
        cb::RunStartRequest req = w.start({});
        req.id = "pyvenv-home-refused";
        req.reviewed_interpreter = reviewed;
        req.reviewed_interpreter_identity = reviewed_identity;
        cb::RunEntry entry;
        const cb::Error err = runner.start(req, &entry);
        CHECK(err.code == caliper_codes::kHistoryConflict);
        CHECK_FALSE(fs::exists(w.ws + "/runs/pyvenv-home-refused"));
        CHECK_FALSE(fs::exists(marker_a));
        std::ofstream(venv_cfg) << "home = /usr/bin\nversion = 3.12.4\n";
    }

    // Source changes from workspace to option (separate runner with options.python set): refused cleanly.
    {
        cr::ModelRunner::Options opt_opts = options;
        opt_opts.python = venv_python;
        cr::ModelRunner opt_runner(opt_opts);
        struct OptGuard { cr::ModelRunner& r; ~OptGuard() { r.shutdown(); } } opt_guard{opt_runner};
        cb::RunStartRequest req = w.start({});
        req.id = "source-option-refused";
        req.reviewed_interpreter = reviewed;
        cb::RunEntry entry;
        const cb::Error err = opt_runner.start(req, &entry);
        CHECK(err.code == caliper_codes::kHistoryConflict);
        CHECK_FALSE(fs::exists(w.ws + "/runs/source-option-refused"));
        CHECK_FALSE(fs::exists(marker_a));
    }

    // Direct unreviewed start (reviewed_interpreter == std::nullopt) continues to launch normally.
    {
        cb::RunStartRequest req = w.start({});
        req.id = "unreviewed-ok";
        cb::RunEntry entry;
        REQUIRE(!runner.start(req, &entry));
        REQUIRE(runner.wait_for(state_is(entry.id, "exited"), child_exit_wait_ms));
        CHECK(read_file(marker_a) == venv_python + "\n");
    }
    CHECK(runner.running_pids().empty());
}
#endif
