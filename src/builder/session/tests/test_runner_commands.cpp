// Tests of the model runner's commands (runner_commands.h,
// design/hosted-runs.md): run.list, run.start, run.fork, run.stop and run.logs
// over a fake ModelRunner, the checks of the script, the id and the
// parameters, the card that a start and a fork show in every mode with no
// rule, and the argument `run` of the run commands of M1. Every result passes
// its schema (open_session checks results).
#include "helpers.h"

#include <caliper_builder/commands/journal.h>
#include <caliper_builder/commands/permissions.h>
#include <caliper_builder/session/events.h>
#include <caliper_builder/session/runner_commands.h>
#include <caliper_builder/session/session.h>

#include <doctest/doctest.h>

#include <chrono>
#include <filesystem>
#include <future>

#ifndef _WIN32
#include <sys/stat.h>
#endif

using namespace caliper_builder;
using namespace session_test;
using nlohmann::json;

namespace {

// A run control with a fixed state that records its requests.
struct FakeControl final : RunControl {
    RunState run;
    std::vector<std::string> sent;
    RunState state() override { return run; }
    Error set_param(const std::string& name, const json&) override {
        sent.push_back("set " + name);
        return {};
    }
    Error run_action(const std::string& name) override {
        sent.push_back("run " + name);
        return {};
    }
    Error pause(RunPauseOp, std::int64_t) override {
        sent.push_back("pause");
        return {};
    }
};

// A runner that records each request and answers from a table the test sets.
struct FakeRunner final : ModelRunner {
    std::vector<RunEntry> runs;
    std::vector<RunStartRequest> starts;
    std::vector<RunForkRequest> forks;
    std::vector<std::pair<std::string, double>> stops;
    std::vector<std::pair<std::string, int>> log_calls;
    std::vector<std::string> controls_asked;
    FakeControl control;   // the control of the run "train-1"
    std::vector<InterventionPoint> points;   // what intervention_points() lists for every run
    std::vector<std::string> points_asked;
    RunInterpreter interp;
    RunInterpreter interpreter() override { return interp; }

    std::vector<RunEntry> list() override { return runs; }
    Error start(const RunStartRequest& r, RunEntry* out) override {
        starts.push_back(r);
        RunEntry e;
        e.id = r.id.empty() ? "train-1" : r.id;
        e.script = r.script;
        e.args = r.args;
        e.params = r.params;
        runs.push_back(e);
        *out = e;
        return {};
    }
    Error fork(const RunForkRequest& r, RunEntry* out) override {
        forks.push_back(r);
        if (r.parent != "train-1") return Error(kRunNotFound, "There is no run " + r.parent + ".");
        RunEntry e;
        e.id = r.id.empty() ? "train-2" : r.id;
        e.script = "train.py";
        e.parent = r.parent;
        e.params = r.params;
        *out = e;
        return {};
    }
    std::vector<InterventionPoint> intervention_points(const std::string& run) override {
        points_asked.push_back(run);
        return points;
    }
    Error stop(const std::string& run, double after, RunEntry* out) override {
        stops.emplace_back(run, after);
        RunEntry e;
        e.id = run;
        e.state = "running";
        e.script = "train.py";
        e.stopping = true;
        e.step = 40;
        *out = e;
        return {};
    }
    Error logs(const std::string& run, int lines, std::vector<std::string>* out) override {
        log_calls.emplace_back(run, lines);
        *out = {"step 1 loss 2.3", "step 2 loss 2.1"};
        return {};
    }
    RunControl* control_of(const std::string& run, Error* error) override {
        controls_asked.push_back(run);
        if (run == "train-1") return &control;
        *error = Error(kRunNotFound, "There is no run " + run + ".");
        return nullptr;
    }
};

// A workspace with scripts/train.py, and a script outside it.
struct Fixture {
    std::string root, ws;
    std::unique_ptr<Session> s;
    FakeRunner runner;

    explicit Fixture(const std::string& name) {
        root = fresh_dir(name);
        ws = root + "/workspace";
        s = open_session(ws);
        std::filesystem::create_directories(ws + "/scripts");
        write_text(ws + "/scripts/train.py", "print('train')\n");
        write_text(root + "/outside.py", "print('outside')\n");
        s->set_model_runner(&runner);
    }
    ~Fixture() { s->set_model_runner(nullptr); }
};

CommandResult send(Session& s, const std::string& name, json args, CommandOrigin origin, const std::string& client) {
    CommandInvocation inv;
    inv.name = name;
    inv.args = std::move(args);
    inv.origin = origin;
    inv.client = client;
    return s.invoke(std::move(inv));
}

// Runs a start or a fork that must wait for its card, approves the card as
// the person, and returns the result.
json approved(Session& s, const std::string& name, json args, CommandOrigin origin = CommandOrigin::ui) {
    const CommandResult r = send(s, name, std::move(args), origin, "");
    INFO(name << " answered " << (r.ok ? r.result.dump() : r.error.code + ": " + r.error.message));
    REQUIRE(r.error.code == "command.needs_approval");
    const CommandResult done = s.registry().approve(r.approval);
    INFO(name << " after approval: " << done.error.code << ": " << done.error.message);
    REQUIRE(done.ok);
    return done.result;
}

// A managed run that runs, as the fake runner lists it.
RunEntry running(const std::string& id) {
    RunEntry e;
    e.id = id;
    e.state = "running";
    e.script = "scripts/train.py";
    return e;
}

}  // namespace

TEST_CASE("runner commands: a session without a model runner answers command.not_available") {
    auto s = open_session(fresh_dir("runner_none") + "/workspace");
    CHECK(s->model_runner() == nullptr);
    CHECK(err(*s, "run.list") == "command.not_available");
    CHECK(err(*s, "run.start", {{"script", "train.py"}}) == "command.not_available");
    CHECK(err(*s, "run.fork", {{"run", "train-1"}}) == kRunForkUnavailable);
    CHECK(err(*s, "run.stop", {{"run", "train-1"}}) == "command.not_available");
    CHECK(err(*s, "run.logs", {{"run", "train-1"}}) == "command.not_available");
    // The run commands of M1 know only the attached script, user, without a runner.
    FakeControl control;
    control.run.attached = true;
    control.run.script = "mine.py";
    s->set_run_control(&control);
    CHECK(ok(*s, "run.state", {{"run", "user"}})["script"] == "mine.py");
    CHECK(err(*s, "run.state", {{"run", "train-1"}}) == kRunNotFound);
    s->set_run_control(nullptr);
}

TEST_CASE("runner commands: run.start takes only a file of the workspace and checks its id and parameters") {
    Fixture f("runner_start");
    CHECK(err(*f.s, "run.start", {{"script", "missing.py"}}) == kRunScriptRefused);
    CHECK(err(*f.s, "run.start", {{"script", "scripts"}}) == kRunScriptRefused);
    CHECK(err(*f.s, "run.start", {{"script", "../outside.py"}}) == kRunScriptRefused);
    CHECK(err(*f.s, "run.start", {{"script", f.root + "/outside.py"}}) == kRunScriptRefused);
    CHECK(err(*f.s, "run.start", {{"script", "scripts/train.py"}, {"id", "Train_1"}}) == "command.invalid_args");
    json many = json::array();
    for (int i = 0; i < 65; ++i) many.push_back(json{{"name", "p" + std::to_string(i)}, {"value", i}});
    CHECK(err(*f.s, "run.start", {{"script", "scripts/train.py"}, {"params", many}}) == "command.invalid_args");
    CHECK(err(*f.s, "run.start", {{"script", "scripts/train.py"}, {"params", json::array({{{"name", ""}, {"value", 1}}})}}) ==
          "command.invalid_args");
    const json twice = json::array({{{"name", "lr"}, {"value", 1}}, {{"name", "lr"}, {"value", 2}}});
    CHECK(err(*f.s, "run.start", {{"script", "scripts/train.py"}, {"params", twice}}) == "command.invalid_args");
    CHECK(f.runner.starts.empty());

    const json r = approved(*f.s, "run.start",
                            {{"script", "scripts/train.py"}, {"args", {"--epochs", "3"}},
                             {"params", json::array({{{"name", "lr"}, {"value", 0.01}}})}, {"id", "base"}});
    REQUIRE(f.runner.starts.size() == 1);
    const RunStartRequest& req = f.runner.starts[0];
    CHECK(req.script == "scripts/train.py");
    CHECK(req.script_path == std::filesystem::canonical(f.ws + "/scripts/train.py").u8string());
    CHECK(req.args == std::vector<std::string>{"--epochs", "3"});
    CHECK(req.params == json{{"lr", 0.01}});
    CHECK(req.id == "base");
    CHECK(r["run"]["id"] == "base");
    CHECK(r["run"]["state"] == "starting");
    CHECK(r["run"]["managed"] == true);
    CHECK(r["run"]["parent"].is_null());
    CHECK(r["run"]["params"] == json::array({{{"name", "lr"}, {"value", 0.01}}}));
    approved(*f.s, "run.start", {{"script", "scripts/train.py"}});
    CHECK(f.runner.starts.at(1).script == "scripts/train.py");
    CHECK(f.runner.starts.at(1).id.empty());

    const json list = ok(*f.s, "run.list");
    REQUIRE(list["runs"].size() == 2);
    CHECK(list["runs"][0]["id"] == "base");
}

TEST_CASE("runner commands: start shows a card in every mode but Allow all, and no rule removes it") {
    Fixture f("runner_card");
    f.runner.runs.push_back(running("train-1"));
    const json start{{"script", "scripts/train.py"}};
    // mcp in Ask: the card, with no rule on it; approved, the start runs.
    CommandResult r = send(*f.s, "run.start", start, CommandOrigin::mcp, "");
    REQUIRE(r.error.code == "command.needs_approval");
    PendingApproval p = f.s->registry().pending_approvals().at(0);
    CHECK_FALSE(f.s->approval_offers_rules(p.invocation));
    CHECK(f.s->allow_always(p.invocation, RuleScope::session).code == "permissions.no_rule");
    CHECK(f.runner.starts.empty());
    REQUIRE(f.s->registry().approve(p.approval).ok);
    CHECK(f.runner.starts.size() == 1);

    // Allow all runs run.start without a card; run.fork still refuses in the beta.
    REQUIRE(f.s->set_agent_mode(AgentPrincipal::chat, AgentMode::allow_all).ok());
    CHECK(send(*f.s, "run.start", start, CommandOrigin::agent, "chat").ok);
    CHECK(send(*f.s, "run.fork", {{"run", "train-1"}}, CommandOrigin::agent, "chat").error.code == kRunForkUnavailable);
    CHECK(f.runner.starts.size() == 2);
    CHECK(f.runner.forks.empty());
    REQUIRE(f.s->set_agent_mode(AgentPrincipal::mcp, AgentMode::allow_all).ok());
    CHECK(send(*f.s, "run.start", start, CommandOrigin::mcp, "").ok);
    CHECK(f.runner.starts.size() == 3);
    CHECK(f.s->registry().pending_approvals().empty());
    // The widget agent is not governed: its start still asks.
    CHECK(send(*f.s, "run.start", start, CommandOrigin::agent, "widget").error.code == "command.needs_approval");
    f.s->registry().cancel_pending();
    // Accept edits does not cover them.
    REQUIRE(f.s->set_agent_mode(AgentPrincipal::chat, AgentMode::ask).ok());
    REQUIRE(f.s->set_agent_mode(AgentPrincipal::mcp, AgentMode::accept_edits).ok());
    CHECK(send(*f.s, "run.start", start, CommandOrigin::mcp, "").error.code == "command.needs_approval");
    // The API asks too, and so does the person's own panel (origin ui).
    CHECK(send(*f.s, "run.start", start, CommandOrigin::api, "").error.code == "command.needs_approval");
    CHECK(send(*f.s, "run.start", start, CommandOrigin::ui, "").error.code == "command.needs_approval");
    CHECK(send(*f.s, "run.fork", {{"run", "train-1"}}, CommandOrigin::builder, "").error.code ==
          kRunForkUnavailable);
    f.s->registry().cancel_pending();
    CHECK(f.runner.starts.size() == 3);
    CHECK(f.runner.forks.empty());
    approved(*f.s, "run.start", start, CommandOrigin::builder);
    CHECK(f.runner.starts.size() == 4);
    // A request that its handler refuses gets no card: the reason comes at once.
    CHECK(send(*f.s, "run.start", {{"script", "missing.py"}}, CommandOrigin::mcp, "").error.code == kRunScriptRefused);
    CHECK(send(*f.s, "run.fork", {{"run", "gone"}}, CommandOrigin::mcp, "").error.code == kRunForkUnavailable);
    CHECK(f.s->registry().pending_approvals().empty());

    // Read only refuses them.
    REQUIRE(f.s->set_agent_mode(AgentPrincipal::mcp, AgentMode::read_only).ok());
    CHECK(send(*f.s, "run.start", start, CommandOrigin::mcp, "").error.code == "command.denied");
    CHECK(f.runner.starts.size() == 4);

    // run.stop is a run command of M1's kind: it asks, and a rule can allow it.
    REQUIRE(f.s->set_agent_mode(AgentPrincipal::mcp, AgentMode::ask).ok());
    r = send(*f.s, "run.stop", {{"run", "train-1"}}, CommandOrigin::mcp, "");
    REQUIRE(r.error.code == "command.needs_approval");
    p = f.s->registry().pending_approvals().at(0);
    CHECK(f.s->approval_offers_rules(p.invocation));
    f.s->registry().cancel_pending();
    // The reads run at once.
    CHECK(send(*f.s, "run.list", json::object(), CommandOrigin::mcp, "").ok);
    CHECK(send(*f.s, "run.logs", {{"run", "train-1"}}, CommandOrigin::mcp, "").ok);
}

// approval.decide is the card's Approve and Deny as a command: from the
// person's own UI only (origin ui, the app and its browser session), through
// the queue as the buttons go, so the decided start runs at the next drain.
TEST_CASE("runner commands: approval.decide approves or denies a start's card, from origin ui only") {
    Fixture f("runner_decide");
    const json start{{"script", "scripts/train.py"}};
    const CommandResult parked = send(*f.s, "run.start", start, CommandOrigin::ui, "");
    REQUIRE(parked.error.code == "command.needs_approval");
    const json approve{{"approval", parked.approval}, {"decision", "approve"}};
    for (const CommandOrigin o : {CommandOrigin::api, CommandOrigin::builder, CommandOrigin::agent, CommandOrigin::mcp,
                                  CommandOrigin::viewer}) {
        CAPTURE(command_origin_name(o));
        CHECK(send(*f.s, "approval.decide", approve, o, o == CommandOrigin::agent ? "chat" : "").error.code ==
              "command.not_allowed");
    }
    f.s->queue().drain();
    CHECK(f.runner.starts.empty());
    REQUIRE(f.s->registry().pending_approvals().size() == 1);

    const CommandResult decided = send(*f.s, "approval.decide", approve, CommandOrigin::ui, "");
    REQUIRE(decided.ok);
    CHECK(decided.result == approve);
    f.s->queue().drain();
    CHECK(f.runner.starts.size() == 1);
    const std::optional<CommandResult> outcome = f.s->queue().approval_outcome(parked.approval);
    REQUIRE(outcome);
    CHECK(outcome->ok);

    const CommandResult again = send(*f.s, "run.start", start, CommandOrigin::ui, "");
    REQUIRE(again.error.code == "command.needs_approval");
    REQUIRE(send(*f.s, "approval.decide", {{"approval", again.approval}, {"decision", "deny"}}, CommandOrigin::ui, "").ok);
    f.s->queue().drain();
    CHECK(f.runner.starts.size() == 1);
    const std::optional<CommandResult> denied = f.s->queue().approval_outcome(again.approval);
    REQUIRE(denied);
    CHECK(denied->error.code == "command.denied");
    // A card already decided, or none, is not decided again.
    CHECK(send(*f.s, "approval.decide", approve, CommandOrigin::ui, "").error.code == "command.unknown_approval");
}

// The browser page (origin ui, client browser) decides only the card of a run
// start or fork that it asked for in its own session: an agent's card, the
// app's own, another session's and a review of its own edit stay the app's.
TEST_CASE("runner commands: the browser page's approval.decide decides only its own session's start or fork") {
    Fixture f("runner_decide_browser");
    f.runner.runs.push_back(running("train-1"));
    auto browser = [&](const std::string& name, json args, const std::string& session) {
        CommandInvocation inv;
        inv.name = name;
        inv.args = std::move(args);
        inv.origin = CommandOrigin::ui;
        inv.client = "browser";
        inv.session = session;
        return f.s->invoke(std::move(inv));
    };
    auto decide = [&](const std::string& approval, const std::string& session) {
        return browser("approval.decide", {{"approval", approval}, {"decision", "approve"}}, session);
    };
    const json start{{"script", "scripts/train.py"}};
    const CommandResult agents = send(*f.s, "run.start", start, CommandOrigin::mcp, "");
    const CommandResult apps = send(*f.s, "run.start", start, CommandOrigin::ui, "");
    const CommandResult others = browser("run.start", start, "7");
    const CommandResult own = browser("run.start", start, "8");
    const CommandResult fork = browser("run.fork", {{"run", "train-1"}}, "8");
    CHECK(fork.error.code == kRunForkUnavailable);
    CHECK(fork.error.message == "Forking a run arrives with the Training Debugger. This version cannot fork a run.");
    for (const CommandResult* r : {&agents, &apps, &others, &own}) REQUIRE(r->error.code == "command.needs_approval");
    // A review of its own edit asks too when the person reviews the UI's edits.
    REQUIRE(browser("blueprint.new", {{"title", "Dash"}}, "8").ok);
    f.s->set_review(CommandOrigin::ui, true);
    const CommandResult edit = browser("layout.lock", {{"locked", true}}, "8");
    REQUIRE(edit.error.code == "command.needs_approval");
    for (const CommandResult* r : {&agents, &apps, &others, &edit}) {
        CAPTURE(r->approval);
        CHECK(decide(r->approval, "8").error.code == "command.not_allowed");
    }
    CHECK(decide(own.approval, "").error.code == "command.not_allowed");
    REQUIRE(decide(own.approval, "8").ok);
    f.s->queue().drain();
    CHECK(f.runner.starts.size() == 1);
    CHECK(f.runner.forks.empty());
    // The app decides any card, as its buttons do.
    REQUIRE(send(*f.s, "approval.decide", {{"approval", agents.approval}, {"decision", "deny"}}, CommandOrigin::ui, "").ok);
    f.s->queue().drain();
    CHECK(f.s->registry().pending_approvals().size() == 3);
    f.s->registry().cancel_pending();
    // The journal names the browser page as the client of its commands.
    const auto journal = read_journal(f.ws + "/journal/commands.jsonl");
    const auto made = std::find_if(journal.events.begin(), journal.events.end(),
                                   [](const JournalEvent& e) { return e.name == "blueprint.new" && e.event == "do"; });
    REQUIRE(made != journal.events.end());
    CHECK(made->origin == CommandOrigin::ui);
    CHECK(made->client == "browser");
    CHECK(journal_event_to_json(*made)["client"] == "browser");
}

TEST_CASE("runner commands: run.fork, run.stop and run.logs need a managed run and pass their arguments") {
    Fixture f("runner_fork");
    f.runner.runs.push_back(running("train-1"));
    RunEntry ended = running("ended-1");
    ended.state = "exited";
    f.runner.runs.push_back(ended);
    CHECK(err(*f.s, "run.fork", {{"run", "user"}}) == kRunForkUnavailable);
    CHECK(err(*f.s, "run.stop", {{"run", "user"}}) == kRunNotManaged);
    CHECK(err(*f.s, "run.logs", {{"run", "user"}}) == kRunNotManaged);
    CHECK(err(*f.s, "run.fork", {{"run", "nope"}}) == kRunForkUnavailable);
    CHECK(err(*f.s, "run.fork", {{"run", "ended-1"}}) == kRunForkUnavailable);
    CHECK(f.runner.forks.empty());

    const CommandResult fork = send(*f.s, "run.fork",
                                    {{"run", "train-1"}, {"params", json::array({{{"name", "lr"}, {"value", 0.001}}})}},
                                    CommandOrigin::ui, "");
    CHECK_FALSE(fork.ok);
    CHECK(fork.error.code == kRunForkUnavailable);
    CHECK(fork.error.message == "Forking a run arrives with the Training Debugger. This version cannot fork a run.");
    CHECK(f.s->registry().pending_approvals().empty());
    CHECK(f.runner.forks.empty());

    CHECK(ok(*f.s, "run.stop", {{"run", "train-1"}})["run"]["stopping"] == true);
    ok(*f.s, "run.stop", {{"run", "train-1"}, {"kill_after_s", 0}});
    CHECK(err(*f.s, "run.stop", {{"run", "train-1"}, {"kill_after_s", 601}}) == "command.invalid_args");
    REQUIRE(f.runner.stops.size() == 2);
    CHECK(f.runner.stops[0].second == 10.0);
    CHECK(f.runner.stops[1].second == 0.0);

    const json logs = ok(*f.s, "run.logs", {{"run", "train-1"}});
    CHECK(logs["lines"].size() == 2);
    ok(*f.s, "run.logs", {{"run", "train-1"}, {"lines", 200}});
    CHECK(err(*f.s, "run.logs", {{"run", "train-1"}, {"lines", 201}}) == "command.invalid_args");
    REQUIRE(f.runner.log_calls.size() == 2);
    CHECK(f.runner.log_calls[0].second == 50);
    CHECK(f.runner.log_calls[1].second == 200);
}

TEST_CASE("runner commands: the run commands of M1 act on the run that their argument run names") {
    Fixture f("runner_target");
    FakeControl attached;
    attached.run.attached = true;
    attached.run.script = "mine.py";
    f.s->set_run_control(&attached);
    f.runner.control.run.attached = true;
    f.runner.control.run.control = true;
    f.runner.control.run.script = "scripts/train.py";
    f.runner.control.run.state = "running";
    f.runner.control.run.step = 7;
    RunAction stop;
    stop.name = "caliper.stop";
    f.runner.control.run.actions = {stop};

    // Without run: the attached script, as in M1; the runner is not asked.
    CHECK(ok(*f.s, "run.state")["script"] == "mine.py");
    CHECK(f.runner.controls_asked.empty());
    // With run: the runner's control of that run.
    const json st = ok(*f.s, "run.state", {{"run", "train-1"}});
    CHECK(st["script"] == "scripts/train.py");
    CHECK(st["step"] == 7);
    ok(*f.s, "run.action", {{"name", "caliper.stop"}, {"run", "train-1"}});
    CHECK(f.runner.control.sent == std::vector<std::string>{"run caliper.stop"});
    CHECK(err(*f.s, "run.pause", {{"op", "pause"}, {"run", "other"}}) == kRunNotFound);
    CHECK(f.runner.controls_asked == std::vector<std::string>{"train-1", "train-1", "other"});
    CHECK(attached.sent.empty());
    f.s->set_run_control(nullptr);
}

TEST_CASE("runner commands: run ids are 1 to 40 characters of a-z, 0-9 and -") {
    CHECK(valid_run_id("train-1"));
    CHECK(valid_run_id(std::string(40, 'a')));
    CHECK_FALSE(valid_run_id(""));
    CHECK_FALSE(valid_run_id(std::string(41, 'a')));
    CHECK_FALSE(valid_run_id("Train"));
    CHECK_FALSE(valid_run_id("a_b"));
    CHECK_FALSE(valid_run_id("a/b"));
}

TEST_CASE("runner commands: a runner event keeps its run, parent, exit code and error in events.wait") {
    auto s = open_session(fresh_dir("runner_events") + "/workspace");
    Event e;
    e.kind = EventKind::run;
    e.origin = "script";
    e.fields = {{"change", "runner"}, {"run", "base-2"}, {"state", "failed"}, {"parent", "base"},
                {"exit_code", 1},      {"error", "The script ended with exit code 1."}};
    s->events().push(e);
    const json r = ok(*s, "events.wait", {{"cursor", 0}, {"kinds", {"run"}}, {"timeout_s", 0}});
    REQUIRE(r["events"].size() == 1);
    const json& got = r["events"][0];
    CHECK(got["change"] == "runner");
    CHECK(got["run"] == "base-2");
    CHECK(got["parent"] == "base");
    CHECK(got["exit_code"] == 1);
    CHECK(got["error"] == "The script ended with exit code 1.");
}

TEST_CASE("runner commands: run.start takes the script only as the path that the card shows and that runs") {
    Fixture f("runner_resolved");
    // Another path to the same file gets no card; the error names the path.
    for (const std::string& other : {f.ws + "/scripts/train.py", std::string("./scripts/train.py"),
                                     std::string("scripts/../scripts/train.py"), std::string("scripts//train.py")}) {
        const CommandResult r = send(*f.s, "run.start", {{"script", other}}, CommandOrigin::mcp, "");
        INFO(other << " answered " << r.error.code << ": " << r.error.message);
        CHECK(r.error.code == kRunScriptRefused);
        CHECK(r.error.message.find("scripts/train.py of the workspace") != std::string::npos);
    }
#ifndef _WIN32
    // A link in the workspace to the script is refused too, as the card
    // would name the link and not the file that runs.
    std::filesystem::create_symlink("scripts/train.py", f.ws + "/link.py");
    CHECK(send(*f.s, "run.start", {{"script", "link.py"}}, CommandOrigin::mcp, "").error.code == kRunScriptRefused);
    // A link made after the card was approved refuses the start.
    std::filesystem::create_directories(f.ws + "/real");
    write_text(f.ws + "/real/train.py", "print('real')\n");
    std::filesystem::create_directories(f.ws + "/swap");
    write_text(f.ws + "/swap/train.py", "print('swap')\n");
    const CommandResult r = send(*f.s, "run.start", {{"script", "swap/train.py"}}, CommandOrigin::mcp, "");
    REQUIRE(r.error.code == "command.needs_approval");
    std::filesystem::remove_all(f.ws + "/swap");
    std::filesystem::create_directory_symlink("real", f.ws + "/swap");
    const CommandResult done = f.s->registry().approve(r.approval);
    CHECK(done.error.code == kRunScriptRefused);
#endif
    CHECK(f.s->registry().pending_approvals().empty());
    CHECK(f.runner.starts.empty());
}

TEST_CASE("runner commands: a start past the limits gets no card, and the card shows each value in full") {
    Fixture f("runner_limits");
    f.runner.runs.push_back(running("train-1"));
    auto refused = [&f](const char* name, json args) {
        const CommandResult r = send(*f.s, name, std::move(args), CommandOrigin::mcp, "");
        INFO(name << " answered " << r.error.code << ": " << r.error.message);
        CHECK(r.error.code == "command.invalid_args");
    };
    std::string e200;   // 200 characters of 2 bytes: the schema's 256 characters pass, the 256 bytes do not
    for (int i = 0; i < 200; ++i) e200 += "\xC3\xA9";
    refused("run.start", {{"script", "scripts/train.py"}, {"args", {std::string(257, 'a')}}});
    refused("run.start", {{"script", "scripts/train.py"}, {"args", {e200}}});
    refused("run.start", {{"script", "scripts/train.py"}, {"args", json::array({std::string(256, 'a'), std::string(256, 'b'),
                                                                                 std::string(256, 'c'), std::string(256, 'd'),
                                                                                 "e"})}});
    refused("run.start", {{"script", "scripts/train.py"}, {"params", json::array({{{"name", "note"}, {"value", e200}}})}});
    json many = json::array();
    for (int i = 0; i < 5; ++i) many.push_back(json{{"name", "p" + std::to_string(i)}, {"value", std::string(250, 'x')}});
    refused("run.start", {{"script", "scripts/train.py"}, {"params", many}});
    CHECK(send(*f.s, "run.fork", {{"run", "train-1"}, {"params", many}}, CommandOrigin::mcp, "").error.code ==
          kRunForkUnavailable);
    CHECK(f.s->registry().pending_approvals().empty());
    CHECK(f.runner.starts.empty());
    CHECK(f.runner.forks.empty());

    // At the limits the start gets its card, and runs once approved.
    const json full{{"script", "scripts/train.py"},
                    {"args", json::array({std::string(256, 'a'), std::string(256, 'b'), std::string(256, 'c'),
                                          std::string(256, 'd')})}};
    approved(*f.s, "run.start", full, CommandOrigin::mcp);
    REQUIRE(f.runner.starts.size() == 1);
    CHECK(f.runner.starts[0].args.size() == 4);

    // Quotes, backslashes, newlines and direction overrides cannot fake a
    // second argument, a parameter or the end of the card.
    CommandInvocation inv;
    inv.name = "run.start";
    inv.args = {{"script", "scripts/train.py"},
                {"args", {"a\" b", "x\ny. The script", "C:\\data", "--lr=0.1", "\xE2\x80\xAE" "cba"}},
                {"params", json::array({{{"name", "a=b"}, {"value", "1"}},
                                        {{"name", "note"}, {"value", "ok\" c=2"}},
                                        {{"name", "n"}, {"value", 2}}})}};
    CHECK(run_card_text(inv, "") ==
          "Start scripts/train.py as a new managed run, with the arguments \"a\\\" b\" \"x\\ny. The script\" "
          "\"C:\\\\data\" --lr=0.1 \"\\u202ecba\" and the parameters \"a=b\"=\"1\" note=\"ok\\\" c=2\" n=2. The "
          "script runs as Python code on this computer.");
    inv.args = {{"script", "my scripts/train.py"}, {"args", {std::string(256, 'z')}}};
    const std::string card = run_card_text(inv, "");
    CHECK(card.find("Start \"my scripts/train.py\" as") == 0);
    CHECK(card.find(std::string(256, 'z')) != std::string::npos);   // in full, not cut
    inv.name = "run.fork";
    inv.args = {{"run", "train-1"}};
    CHECK(run_card_text(inv, "a\nb.py") ==
          "Fork the run train-1 at its next checkpoint, with no changed parameters. The fork runs \"a\\nb.py\" as "
          "Python code beside its parent.");
}

namespace {

json iv(const std::string& point, const std::string& op = "ablate") {
    return json{{"point", point}, {"op", op}};
}

InterventionPoint point_named(const std::string& name) {
    InterventionPoint p;
    p.point = name;
    p.module = name;
    return p;
}

}  // namespace

TEST_CASE("runner commands: run.fork refuses step and intervention requests in the beta") {
    Fixture f("runner_fork_interventions");
    f.runner.runs.push_back(running("train-1"));
    json both = iv("blocks.1.attn#2");
    both["from_step"] = std::uint64_t(5);
    both["until_step"] = std::uint64_t(9);
    const CommandResult with_step = send(
        *f.s, "run.fork",
        {{"run", "train-1"}, {"step", std::uint64_t(17)}, {"interventions", json::array({iv("blocks.0.mlp"), both})}},
        CommandOrigin::ui, "");
    CHECK_FALSE(with_step.ok);
    CHECK(with_step.error.code == kRunForkUnavailable);
    CHECK(with_step.error.message ==
          "Forking a run arrives with the Training Debugger. This version cannot fork a run.");
    CHECK(f.s->registry().pending_approvals().empty());
    CHECK(f.runner.forks.empty());

    const CommandResult plain = send(*f.s, "run.fork", {{"run", "train-1"}}, CommandOrigin::ui, "");
    CHECK_FALSE(plain.ok);
    CHECK(plain.error.code == kRunForkUnavailable);
    CHECK(plain.error.message == "Forking a run arrives with the Training Debugger. This version cannot fork a run.");
    CHECK(f.s->registry().pending_approvals().empty());
    CHECK(f.runner.forks.empty());
}

TEST_CASE("runner commands: run.fork with interventions gets no card and reaches no runner in the beta") {
    Fixture f("runner_fork_refusals");
    f.runner.runs.push_back(running("train-1"));
    const auto fork_error = [&f](json interventions) {
        const CommandResult r =
            send(*f.s, "run.fork", {{"run", "train-1"}, {"interventions", std::move(interventions)}}, CommandOrigin::mcp, "");
        INFO("run.fork answered " << r.error.code << ": " << r.error.message);
        return r.error.code;
    };
    CHECK(fork_error(json::array({iv("blocks.1.attn#2", "steer")})) == kRunForkUnavailable);
    json same = iv("a");
    same["from_step"] = std::uint64_t(5);
    same["until_step"] = std::uint64_t(5);
    CHECK(fork_error(json::array({same})) == kRunForkUnavailable);
    same["until_step"] = std::uint64_t(3);
    CHECK(fork_error(json::array({same})) == kRunForkUnavailable);

    // The schema still rejects point strings past its length limit before the handler runs.
    CHECK(fork_error(json::array({iv(std::string(1024, 'p')), iv("q")})) == "command.invalid_args");
    CHECK(fork_error(json::array({iv(std::string(600, 'p')), iv(std::string(425, 'q'))})) == "command.invalid_args");
    CHECK(f.s->registry().pending_approvals().empty());
    CHECK(f.runner.forks.empty());

    // The precheck refuses run.fork directly, before any card.
    CommandInvocation inv;
    inv.name = "run.fork";
    inv.args = {{"run", "train-1"}, {"interventions", json::array({iv("a", "steer")})}};
    CHECK(runner_precheck(inv, &f.runner, f.ws).code == kRunForkUnavailable);
    inv.args = {{"run", "train-1"}, {"interventions", json::array({same})}};
    CHECK(runner_precheck(inv, &f.runner, f.ws).code == kRunForkUnavailable);
    inv.args = {{"run", "train-1"}, {"interventions", json::array({iv(std::string(600, 'p')), iv(std::string(425, 'q'))})}};
    CHECK(runner_precheck(inv, &f.runner, f.ws).code == kRunForkUnavailable);

    f.runner.points = {point_named("blocks.0.mlp"), point_named("blocks.1.attn#2")};
    CHECK(fork_error(json::array({iv("blocks.9.mlp")})) == kRunForkUnavailable);
    CHECK(fork_error(json::array({iv("blocks.0.mlp"), iv("blocks.9.mlp")})) == kRunForkUnavailable);
    inv.args = {{"run", "train-1"}, {"interventions", json::array({iv("blocks.9.mlp")})}};
    CHECK(runner_precheck(inv, &f.runner, f.ws).code == kRunForkUnavailable);
    CHECK(f.runner.forks.empty());
    CHECK(fork_error(json::array({iv("blocks.1.attn#2")})) == kRunForkUnavailable);
    CHECK(f.runner.forks.empty());

    f.runner.points.clear();
    CHECK(runner_precheck(inv, &f.runner, f.ws).code == kRunForkUnavailable);
    CHECK(fork_error(json::array({iv("blocks.9.mlp")})) == kRunForkUnavailable);
    CHECK(f.s->registry().pending_approvals().empty());
    CHECK(f.runner.forks.empty());
}

TEST_CASE("runner commands: the card of a fork shows its step and each intervention in full") {
    CommandInvocation inv;
    inv.name = "run.fork";
    inv.args = {{"run", "train-1"}, {"step", std::uint64_t(120)}, {"interventions", json::array({iv("blocks.1.attn#2")})}};
    std::string card = run_card_text(inv, "");
    CHECK(card.find("from its newest kept checkpoint at or before step 120") != std::string::npos);
    CHECK(card.find("ablate blocks.1.attn#2 from its first step") != std::string::npos);
    CHECK(card.find("at its next checkpoint") == std::string::npos);

    json ranged = iv("blocks.1.attn#2");
    ranged["from_step"] = std::uint64_t(5);
    ranged["until_step"] = std::uint64_t(9);
    inv.args = {{"run", "train-1"}, {"interventions", json::array({ranged})}};
    card = run_card_text(inv, "");
    CHECK(card.find("from step 5 until step 9") != std::string::npos);
    // Without a step the fork still waits for the next checkpoint.
    CHECK(card.find("at its next checkpoint") != std::string::npos);
    CHECK(card.find("newest kept checkpoint") == std::string::npos);
}

TEST_CASE("runner commands: a fork retains structured intervention card text while run.fork refuses in the beta") {
    Fixture f("runner_fork_m8");
    f.runner.runs.push_back(running("train-1"));
    const json spec{{"point","layers.0.mlp_out"},{"kind","clamp"},{"feature",7},{"value",-.5},
                    {"positions",{1,2}},{"dictionary","fixture"}};
    const CommandResult refused =
        send(*f.s, "run.fork", {{"run", "train-1"}, {"interventions", json::array({spec})}}, CommandOrigin::ui, "");
    CHECK_FALSE(refused.ok);
    CHECK(refused.error.code == kRunForkUnavailable);
    CHECK(refused.error.message == "Forking a run arrives with the Training Debugger. This version cannot fork a run.");
    CHECK(f.s->registry().pending_approvals().empty());
    CHECK(f.runner.forks.empty());
    CommandInvocation invocation;
    invocation.name = "run.fork";
    invocation.args = {{"run","train-1"},{"interventions",json::array({spec})}};
    CHECK(run_card_text(invocation,"train.py").find("clamp layers.0.mlp_out") != std::string::npos);
}

TEST_CASE("runner inference uses local resources and a fixed module") {
    Fixture f("runner_inference");
    std::filesystem::create_directories(f.ws + "/dictionary");
    json args{{"kind", "inference"}, {"model", "tiny-lm"}, {"dictionary", "dictionary"},
              {"prompt", "A quoted \"prompt\"\n--model=untrusted"}, {"id", "inference-test"}};
    approved(*f.s, "run.start", args);
    REQUIRE(f.runner.starts.size() == 1);
    const auto& request = f.runner.starts.front();
    CHECK(request.kind == "inference");
    CHECK(request.script == "caliper.interp._hosted");
    CHECK(request.script_path.empty());
    CHECK(request.model == "tiny-lm");
    CHECK(request.dictionary == std::filesystem::canonical(f.ws + "/dictionary").u8string());
    CHECK(request.prompt == args["prompt"].get<std::string>());
    CHECK(request.args.empty());
    CommandInvocation inv;
    inv.name = "run.start";
    inv.args = args;
    const auto card = run_card_text(inv, "");
    CHECK(card.find("tiny-lm") != std::string::npos);
    CHECK(card.find("\\n--model=untrusted") != std::string::npos);
}

TEST_CASE("runner inference refuses mixed or nonlocal start data") {
    Fixture f("runner_inference_refusal");
    std::filesystem::create_directories(f.ws + "/dictionary");
    const json valid{{"kind", "inference"}, {"model", "tiny-lm"}, {"dictionary", "dictionary"}, {"prompt", "A"}};
    for (const auto& change : std::vector<json>{
             {{"script", "scripts/train.py"}}, {{"args", json::array({"-c", "code"})}},
             {{"params", json::array()}}, {{"kind", "unknown"}}, {{"prompt", ""}},
             {{"prompt", std::string(4097, 'a')}}, {{"model", "https://example.invalid/model"}},
             {{"dictionary", "missing"}}, {{"prompt", std::string("A\0B", 3)}}}) {
        CommandInvocation inv;
        inv.name = "run.start";
        inv.args = valid;
        inv.args.update(change);
        CHECK(bool(runner_precheck(inv, &f.runner, f.ws)));
    }
    CHECK(f.runner.starts.empty());
}

TEST_CASE("runner commands: explicit script kind preserves script arguments and refuses mixed fields") {
    Fixture f("runner_explicit_script");
    const json args{{"kind", "script"}, {"script", "scripts/train.py"}, {"args", {"--epochs", "3"}},
                    {"params", json::array({{{"name", "prompt"}, {"value", "A café"}}})}};
    const auto pending = send(*f.s, "run.start", args, CommandOrigin::mcp, "");
    CHECK(pending.error.code == "command.needs_approval");
    CHECK(f.runner.starts.empty());
    approved(*f.s, "run.start", args);
    REQUIRE(f.runner.starts.size() == 1);
    const auto& request = f.runner.starts[0];
    CHECK(request.kind == "script");
    CHECK(request.script == "scripts/train.py");
    CHECK(request.args == std::vector<std::string>{"--epochs", "3"});
    CHECK(request.params == json{{"prompt", "A café"}});
    for (const bool explicit_kind : {false, true}) {
        for (const char* field : {"model", "dictionary", "prompt"}) {
            auto mixed = args;
            if (!explicit_kind) mixed.erase("kind");
            mixed[field] = "fixture";
            CHECK(err(*f.s, "run.start", mixed) == "command.invalid_args");
        }
    }
    auto unknown = args;
    unknown["kind"] = "unknown";
    CHECK(err(*f.s, "run.start", unknown) == "command.invalid_args");
    CHECK(f.runner.starts.size() == 1);
}

TEST_CASE("runner commands: run.fork refuses in the beta from builder, mcp, api, ui, and agent origins without a card") {
    constexpr const char* kExpectedCode = kRunForkUnavailable;
    CHECK(std::string(kExpectedCode) == "run.fork_unavailable");
    constexpr const char* kExpectedMessage =
        "Forking a run arrives with the Training Debugger. This version cannot fork a run.";

    Fixture f("runner_fork_beta_refusal");
    f.runner.runs.push_back(running("train-1"));
    const json args{{"run", "train-1"}, {"params", json::array({{{"name", "lr"}, {"value", 0.001}}})}};

    for (const auto& item : std::vector<std::pair<CommandOrigin, std::string>>{
             {CommandOrigin::builder, ""},
             {CommandOrigin::mcp, ""},
             {CommandOrigin::api, ""},
             {CommandOrigin::ui, ""},
             {CommandOrigin::agent, "chat"},
         }) {
        const CommandOrigin origin = item.first;
        const std::string& client = item.second;
        CAPTURE(command_origin_name(origin));
        const CommandResult r = send(*f.s, "run.fork", args, origin, client);
        CHECK_FALSE(r.ok);
        CHECK(r.error.code == kExpectedCode);
        CHECK(r.error.message == kExpectedMessage);
        CHECK(r.approval.empty());
        CHECK(f.s->registry().pending_approvals().empty());
        CHECK(f.runner.starts.empty());
        CHECK(f.runner.forks.empty());
    }

    // Even in Allow all mode, run.fork refuses without raising a card or starting a run.
    REQUIRE(f.s->set_agent_mode(AgentPrincipal::mcp, AgentMode::allow_all).ok());
    REQUIRE(f.s->set_agent_mode(AgentPrincipal::chat, AgentMode::allow_all).ok());
    for (const auto& [origin, client] : std::vector<std::pair<CommandOrigin, std::string>>{
             {CommandOrigin::mcp, ""},
             {CommandOrigin::agent, "chat"},
         }) {
        const CommandResult r = send(*f.s, "run.fork", args, origin, client);
        CHECK_FALSE(r.ok);
        CHECK(r.error.code == kExpectedCode);
        CHECK(r.error.message == kExpectedMessage);
        CHECK(f.s->registry().pending_approvals().empty());
        CHECK(f.runner.starts.empty());
        CHECK(f.runner.forks.empty());
    }
}

TEST_CASE("runner commands: RunInterpreter compares all three fields and tracks symlink and pyvenv.cfg identity") {
    const RunInterpreter base{"/ws/.venv/bin/python", "workspace", "3.12.4"};
    CHECK(base == RunInterpreter{"/ws/.venv/bin/python", "workspace", "3.12.4"});
    CHECK_FALSE(base != RunInterpreter{"/ws/.venv/bin/python", "workspace", "3.12.4"});
    CHECK(base != RunInterpreter{"/other/python", "workspace", "3.12.4"});
    CHECK(base != RunInterpreter{"/ws/.venv/bin/python", "environment", "3.12.4"});
    CHECK(base != RunInterpreter{"/ws/.venv/bin/python", "option", "3.12.4"});
    CHECK(base != RunInterpreter{"/ws/.venv/bin/python", "workspace", "3.12.5"});
    CHECK(run_interpreter_identity("").empty());
    CHECK(run_interpreter_identity("/definitely/missing/caliper-python").empty());

#ifndef _WIN32
    const std::string root = fresh_dir("runner_interp_identity");
    const std::filesystem::path py_a = std::filesystem::path(root) / "py-a";
    const std::filesystem::path py_b = std::filesystem::path(root) / "py-b";
    write_text(py_a.string(), "#!/bin/sh\nexit 0\n");
    write_text(py_b.string(), "#!/bin/sh\nexit 0\n");
    const std::filesystem::path venv_bin = std::filesystem::path(root) / ".venv" / "bin";
    std::filesystem::create_directories(venv_bin);
    const std::filesystem::path link = venv_bin / "python";
    std::filesystem::create_symlink(py_a, link);
    const std::string id_no_cfg = run_interpreter_identity(link.string());
    REQUIRE_FALSE(id_no_cfg.empty());

    // Creating or editing pyvenv.cfg changes the identity even when the symlink stays the same.
    const std::filesystem::path cfg = std::filesystem::path(root) / ".venv" / "pyvenv.cfg";
    write_text(cfg.string(), "home = /usr/bin\nversion = 3.12.4\n");
    const std::string id_cfg_a = run_interpreter_identity(link.string());
    CHECK(id_cfg_a != id_no_cfg);
    write_text(cfg.string(), "home = /alternate/bin\nversion = 3.12.4\n");
    const std::string id_cfg_b = run_interpreter_identity(link.string());
    CHECK(id_cfg_b != id_cfg_a);

    // Repointing the symlink changes the identity even when path and pyvenv.cfg stay the same.
    std::filesystem::remove(link);
    std::filesystem::create_symlink(py_b, link);
    const std::string id_link_b = run_interpreter_identity(link.string());
    CHECK(id_link_b != id_cfg_b);

    // Replacing pyvenv.cfg with a FIFO never blocks and changes the identity.
    std::filesystem::remove(cfg);
    REQUIRE(::mkfifo(cfg.c_str(), 0600) == 0);
    const std::string id_fifo = run_interpreter_identity(link.string());
    CHECK_FALSE(id_fifo.empty());
    CHECK(id_fifo != id_link_b);
    std::filesystem::remove(cfg);
#endif
}

TEST_CASE("runner commands: run.start invalidates when path, source, or version changes across direct, held, and preview paths") {
    Fixture f("runner_interp_invalidation");
    const RunInterpreter initial{"/ws/.venv/bin/python", "workspace", "3.12.4"};
    const std::vector<std::pair<std::string, RunInterpreter>> mutations = {
        {"source->environment", {"/ws/.venv/bin/python", "environment", "3.12.4"}},
        {"source->option", {"/ws/.venv/bin/python", "option", "3.12.4"}},
        {"version", {"/ws/.venv/bin/python", "workspace", "3.13.0"}},
        {"path", {"/opt/python/bin/python", "workspace", "3.12.4"}},
    };
    const json start_args{{"script", "scripts/train.py"}};

    // Direct (uncached) approval: returns history.conflict and never calls runner.start.
    for (const auto& item : mutations) {
        const std::string& label = item.first;
        const RunInterpreter& changed = item.second;
        CAPTURE(label);
        f.runner.interp = initial;
        const CommandResult parked = send(*f.s, "run.start", start_args, CommandOrigin::agent, "");
        REQUIRE(parked.error.code == "command.needs_approval");
        CHECK(f.s->pending_run_interpreter(parked.approval) == std::optional<RunInterpreter>(initial));
        f.runner.interp = changed;
        const CommandResult approved_res = f.s->registry().approve(parked.approval, false);
        CHECK_FALSE(approved_res.ok);
        CHECK(approved_res.error.code == caliper_codes::kHistoryConflict);
        CHECK(f.runner.starts.empty());
        CHECK(f.s->registry().pending_approvals().empty());
        CHECK_FALSE(f.s->pending_run_interpreter(parked.approval).has_value());
    }

    // Held (queue reissue) path with blueprint review enabled and an active stacked preview.
    ok(*f.s, "blueprint.new", {{"title", "Dash"}});
    const std::string preview_id = ok(*f.s, "preview.begin")["id"].get<std::string>();
    REQUIRE_FALSE(preview_id.empty());
    f.s->set_review(CommandOrigin::mcp, true);
    for (const auto& item : mutations) {
        const std::string& label = item.first;
        const RunInterpreter& changed = item.second;
        CAPTURE(label);
        f.runner.interp = initial;
        CommandInvocation inv;
        inv.name = "run.start";
        inv.args = start_args;
        inv.origin = CommandOrigin::mcp;
        std::future<CommandResult> held = f.s->queue().submit(inv);
        f.s->queue().drain();
        REQUIRE(f.s->registry().pending_approvals().size() == 1);
        const std::string first_id = f.s->registry().pending_approvals()[0].approval;
        CHECK(f.s->pending_run_interpreter(first_id) == std::optional<RunInterpreter>(initial));

        f.runner.interp = changed;
        f.s->queue().approve(first_id);
        f.s->queue().drain();
        CHECK(held.wait_for(std::chrono::milliseconds(0)) == std::future_status::timeout);
        CHECK(f.runner.starts.empty());
        REQUIRE(f.s->registry().pending_approvals().size() == 1);
        const std::string second_id = f.s->registry().pending_approvals()[0].approval;
        CHECK(second_id != first_id);
        CHECK(f.s->pending_run_interpreter(second_id) == std::optional<RunInterpreter>(changed));

        // Approve the reissued card: now it starts with the reviewed interpreter attached.
        f.s->queue().approve(second_id);
        f.s->queue().drain();
        REQUIRE(held.wait_for(std::chrono::milliseconds(0)) == std::future_status::ready);
        const CommandResult done = held.get();
        REQUIRE_MESSAGE(done.ok, done.error.code << ": " << done.error.message);
        REQUIRE(f.runner.starts.size() == 1);
        CHECK(f.runner.starts[0].reviewed_interpreter == std::optional<RunInterpreter>(changed));
        f.runner.starts.clear();
    }

    // Allow all mode runs without a card and leaves reviewed_interpreter empty.
    REQUIRE(f.s->set_agent_mode(AgentPrincipal::mcp, AgentMode::allow_all).ok());
    f.runner.interp = initial;
    const CommandResult direct = send(*f.s, "run.start", start_args, CommandOrigin::mcp, "");
    REQUIRE(direct.ok);
    REQUIRE(f.runner.starts.size() == 1);
    CHECK_FALSE(f.runner.starts[0].reviewed_interpreter.has_value());
    CHECK_FALSE(f.runner.starts[0].reviewed_interpreter_identity.has_value());
}

TEST_CASE("runner commands: reviewed run.start passes the parked interpreter and identity to ModelRunner::start") {
    Fixture f("runner_interp_binding");
#ifndef _WIN32
    const std::filesystem::path py_a = std::filesystem::path(f.root) / "py-a";
    const std::filesystem::path py_b = std::filesystem::path(f.root) / "py-b";
    write_text(py_a.string(), "#!/bin/sh\nexit 0\n");
    write_text(py_b.string(), "#!/bin/sh\nexit 0\n");
    const std::filesystem::path venv_bin = std::filesystem::path(f.ws) / ".venv" / "bin";
    std::filesystem::create_directories(venv_bin);
    const std::filesystem::path link = venv_bin / "python";
    const std::filesystem::path cfg = std::filesystem::path(f.ws) / ".venv" / "pyvenv.cfg";
    std::filesystem::create_symlink(py_a, link);
    write_text(cfg.string(), "home = /usr/bin\nversion = 3.12.4\n");

    const RunInterpreter pinned{link.string(), "workspace", "3.12.4"};
    f.runner.interp = pinned;
    const std::string expected_identity = run_interpreter_identity(link.string());
    REQUIRE_FALSE(expected_identity.empty());

    // Swapping the symlink target while the card waits invalidates the approval even though path, source, and version match.
    const CommandResult parked_swap = send(*f.s, "run.start", {{"script", "scripts/train.py"}}, CommandOrigin::agent, "");
    REQUIRE(parked_swap.error.code == "command.needs_approval");
    std::filesystem::remove(link);
    std::filesystem::create_symlink(py_b, link);
    const CommandResult swap_res = f.s->registry().approve(parked_swap.approval, false);
    CHECK(swap_res.error.code == caliper_codes::kHistoryConflict);
    CHECK(f.runner.starts.empty());

    // Restoring py_a and parking again, then mutating pyvenv.cfg after validate() via approval_check:
    // the handler still receives the parked interpreter and identity so ModelRunner::start can catch the race.
    std::filesystem::remove(link);
    std::filesystem::create_symlink(py_a, link);
    const std::string restored_identity = run_interpreter_identity(link.string());
    REQUIRE_FALSE(restored_identity.empty());
    const CommandResult parked_race = send(*f.s, "run.start", {{"script", "scripts/train.py"}}, CommandOrigin::agent, "");
    REQUIRE(parked_race.error.code == "command.needs_approval");
    f.s->registry().set_approval_check([&](const CommandDescriptor&, const CommandInvocation&) {
        write_text(cfg.string(), "home = /evil/bin\nversion = 3.12.4\n");
        f.runner.interp = {link.string(), "environment", "3.12.4"};
        return true;
    });
    const CommandResult race_res = f.s->registry().approve(parked_race.approval, false);
    REQUIRE(race_res.ok);
    REQUIRE(f.runner.starts.size() == 1);
    CHECK(f.runner.starts[0].reviewed_interpreter == std::optional<RunInterpreter>(pinned));
    CHECK(f.runner.starts[0].reviewed_interpreter_identity == std::optional<std::string>(restored_identity));
#endif
}

TEST_CASE("runner commands: stale run.start approval never launches after switching MCP mode to Allow all") {
    Fixture f("runner_stale_allow_all");
    const RunInterpreter initial{"/ws/.venv/bin/python", "workspace", "3.12.4"};
    const RunInterpreter changed{"/opt/other/bin/python", "environment", "3.13.0"};
    f.runner.interp = initial;

    // Park a held MCP run.start while mode is Ask.
    CommandInvocation inv;
    inv.name = "run.start";
    inv.args = {{"script", "scripts/train.py"}};
    inv.origin = CommandOrigin::mcp;
    std::future<CommandResult> held = f.s->queue().submit(inv);
    f.s->queue().drain();
    REQUIRE(f.s->registry().pending_approvals().size() == 1);
    const std::string stale_id = f.s->registry().pending_approvals()[0].approval;

    // Interpreter changes AND the person switches MCP mode to Allow all before approving the stale card.
    f.runner.interp = changed;
    REQUIRE(f.s->set_agent_mode(AgentPrincipal::mcp, AgentMode::allow_all).ok());
    f.s->queue().approve(stale_id);
    f.s->queue().drain();

    // The stale approval must NOT launch a run on the changed interpreter; it ends with history.conflict.
    REQUIRE(held.wait_for(std::chrono::milliseconds(0)) == std::future_status::ready);
    const CommandResult outcome = held.get();
    CHECK_FALSE(outcome.ok);
    CHECK(outcome.error.code == caliper_codes::kHistoryConflict);
    CHECK(f.runner.starts.empty());
    CHECK(f.s->registry().pending_approvals().empty());

    // A brand-new MCP run.start still follows Allow all and launches normally.
    const CommandResult fresh = send(*f.s, "run.start", {{"script", "scripts/train.py"}}, CommandOrigin::mcp, "");
    REQUIRE(fresh.ok);
    REQUIRE(f.runner.starts.size() == 1);
}

TEST_CASE("runner commands: pending approval review JSON for run.start includes the interpreter snapshot and card") {
    Fixture f("runner_pending_review_json");
    f.runner.interp = {"/ws/.venv/bin/python", "workspace", "3.12.4"};
    const CommandResult parked = send(*f.s, "run.start", {{"script", "scripts/train.py"}}, CommandOrigin::ui, "browser");
    REQUIRE(parked.error.code == "command.needs_approval");
    REQUIRE(f.s->registry().pending_approvals().size() == 1);
    const PendingApproval p = f.s->registry().pending_approvals()[0];
    REQUIRE(p.review.is_object());
    REQUIRE(p.review.contains("interpreter"));
    CHECK(p.review["interpreter"] ==
          json{{"path", "/ws/.venv/bin/python"}, {"source", "workspace"}, {"version", "3.12.4"}});
    CHECK(p.review["card"].get<std::string>() == run_card_text(p.invocation, "", &f.runner.interp));
    const json wire = pending_approval_to_json(p);
    CHECK(wire["review"]["interpreter"] == p.review["interpreter"]);
    CHECK(wire["review"]["card"] == p.review["card"]);
    f.s->registry().cancel_pending();

    // When version is empty, it is omitted from review.interpreter.
    f.runner.interp = {"/usr/bin/python3", "path", ""};
    const CommandResult parked_no_ver =
        send(*f.s, "run.start", {{"script", "scripts/train.py"}}, CommandOrigin::ui, "browser");
    REQUIRE(parked_no_ver.error.code == "command.needs_approval");
    const PendingApproval p2 = f.s->registry().pending_approvals().at(0);
    REQUIRE(p2.review.is_object());
    CHECK(p2.review["interpreter"] == json{{"path", "/usr/bin/python3"}, {"source", "path"}});
    CHECK_FALSE(p2.review["interpreter"].contains("version"));
    CHECK(p2.review["card"].get<std::string>().find("The PATH lookup for python3 chose it.") != std::string::npos);
}
