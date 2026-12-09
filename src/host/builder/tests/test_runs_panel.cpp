// Tests of the runs panel (runs_panel.h, design/hosted-runs.md): the fields,
// the card text, the id it suggests, the workspace's scripts, the layout at
// two window sizes, and the panel's clicks over a real session, whose
// run.start, run.fork and run.stop reach a fake model runner with the origin
// ui; then, with a Python that imports Caliper LIB, the same clicks over the
// app's model runner and the stand-in run, from the start to the stop of a
// run and its fork, with no child left. Every wait waits on the runner's
// state, never on a fixed sleep, and every child ends by its process id, also
// when a check fails.
#include "builder/runs_panel.h"
#include "builder/demo_launch.h"
#include "pages/load_progress.h"
#include <caliper_builder/source_gate.h>
#include "blueprint_runtime/blueprint_runtime.h"
#include "catalog_providers/metrics_catalog.h"
#include "runner/model_runner.h"
#include "runs_panel_fake_runner.h"

#include <caliper_builder/session/session.h>

#include <doctest/doctest.h>

#include <imgui_internal.h>

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>

namespace cb = caliper_builder;
namespace fs = std::filesystem;
using caliper_host::RunsPanel;
using nlohmann::json;
using runs_panel_test::FakeRunner;

namespace {

std::string fresh_dir(const std::string& name) {
    const fs::path p = fs::path(CALIPER_RUNS_PANEL_TEST_TMP) / name;
    std::error_code ec;
    fs::remove_all(p, ec);
    fs::create_directories(p);
    return fs::canonical(p).u8string();
}

void write_text(const fs::path& p, const std::string& text) {
    fs::create_directories(p.parent_path());
    std::ofstream(p, std::ios::binary) << text;
}

std::unique_ptr<cb::Session> open_session(const std::string& ws) {
    cb::Session::Open o = cb::Session::open(ws);
    REQUIRE_MESSAGE(!o.error, o.error.message);
    return std::move(o.session);
}

// One frame of the app: the session's queue runs what waits, then the panel
// reads the answer, as AppSession::frame() and the panel's frame() do.
void tick(cb::Session& s, RunsPanel& panel, cb::ModelRunner* runner) {
    s.queue().drain();
    panel.frame(&s, runner);
}

// Six pixels a character, as a monospace face would measure.
float measure(const std::string& t) { return 6.0f * static_cast<float>(t.size()); }

struct HeadlessUi {
    ImGuiContext* context = ImGui::CreateContext();

    HeadlessUi() {
        ImGuiIO& io = ImGui::GetIO();
        io.IniFilename = nullptr;
        io.LogFilename = nullptr;
        io.BackendFlags |= ImGuiBackendFlags_RendererHasTextures;
        io.DisplaySize = ImVec2(900, 420);
        io.DeltaTime = 1.0f / 60.0f;
    }

    ~HeadlessUi() { ImGui::DestroyContext(context); }

    void frame(const std::function<void()>& draw) {
        ImGui::NewFrame();
        draw();
        ImGui::Render();
        for (ImTextureData* tex : ImGui::GetPlatformIO().Textures) {
            if (tex->Status == ImTextureStatus_WantCreate || tex->Status == ImTextureStatus_WantUpdates) {
                tex->SetTexID((ImTextureID)(intptr_t)1);
                tex->SetStatus(ImTextureStatus_OK);
            } else if (tex->Status == ImTextureStatus_WantDestroy) {
                tex->SetTexID(ImTextureID_Invalid);
                tex->SetStatus(ImTextureStatus_Destroyed);
            }
        }
    }
};

}  // namespace

TEST_CASE("demo launch: an installed demo starts no run here, and its approved fork is still executed") {
    const auto ws = fresh_dir("demo-launch");
    write_text(fs::path(ws) / "capture.py", "print('capture')\n");
    struct ScheduledRunner : FakeRunner {
        bool checkpoint_ready = false;
        cb::Error fork(const cb::RunForkRequest& r, cb::RunEntry* out) override {
            if (!checkpoint_ready) return cb::Error(cb::kRunNotReady, "The exact checkpoint is not ready.");
            return FakeRunner::fork(r, out);
        }
    } runner;
    caliper_host::BuiltInDemo demo;
    demo.demo_dir = ws;
    caliper_host::DemoRunSpec run;
    run.id = "capture-1";
    run.script = "capture.py";
    run.instruments = {"model", "words"};
    run.args = {"--prompt", "two words"};
    run.fork_id = "capture-2";
    run.fork_step = 100;
    run.fork_params_json = R"({"lr":0.001})";
    demo.runs = {run};
    // The launch of an installed demo starts nothing: code runs only through the shipped demo and an approved request.
    CHECK(caliper_host::start_demo_run(demo, ws, runner, true));
    CHECK(runner.starts.empty());
    // The pages say so, with the path of the demo's script, until a run is attached.
    demo.source_dir = ws + "/repo";
    caliper_host::DemoScriptCheck check;
    CHECK(check.notice(demo, ws, false) ==
          "Caliper App starts only the shipped MNIST demo. Run this demo's script with Python, and Caliper App "
          "attaches to it. The script is " + ws + "/repo/capture.py.");
    CHECK(check.notice(demo, ws, true).empty());
    caliper_host::BuiltInDemo without_runs = demo;
    without_runs.runs.clear();
    CHECK(check.notice(without_runs, ws, false).empty());
    // A parent that was approved elsewhere still gets its scheduled fork.
    cb::RunStartRequest parent;
    parent.script = "capture.py";
    parent.id = "capture-1";
    parent.args = run.args;
    parent.params = json{{"fork_id", "capture-2"}, {"fork_step", 100}, {"fork_lr", 0.001}};
    cb::RunEntry started;
    REQUIRE(!runner.start(parent, &started));
    std::set<std::string> attempted;
    runner.runs[0].state = "running";
    runner.runs[0].step = 99;
    CHECK(caliper_host::advance_demo_forks(demo, runner, attempted).empty());
    CHECK(runner.forks.empty());
    runner.runs[0].step = 100;
    CHECK(caliper_host::advance_demo_forks(demo, runner, attempted).empty());
    CHECK(runner.forks.empty());
    CHECK(attempted.empty());
    runner.checkpoint_ready = true;
    CHECK(caliper_host::advance_demo_forks(demo, runner, attempted).empty());
    REQUIRE(runner.forks.size() == 1);
    CHECK(runner.forks[0].step == 100);
    CHECK(runner.forks[0].require_exact_step);
    CHECK(runner.forks[0].params["lr"] == 0.001);
    CHECK(caliper_host::advance_demo_forks(demo, runner, attempted).empty());
    CHECK(runner.forks.size() == 1);
}

namespace {

// A built-in demo as it ships: the app's copy of the run script, and the workspace copy made from it.
struct ShippedDemo {
    std::string source, ws;
    FakeRunner runner;
    caliper_host::DemoScriptCheck check;
    caliper_host::BuiltInDemo demo;
    explicit ShippedDemo(const std::string& name) {
        source = fresh_dir(name + "-app");
        ws = fresh_dir(name + "-ws");
        write_text(fs::path(source) / "mnist.py", "print('shipped')\n");
        write_text(fs::path(ws) / "mnist.py", "print('shipped')\n");
        demo.id = "mnist";
        demo.source_dir = source;
        demo.run_script = "mnist.py";
        demo.run_args = {"--mode", "app", "--steps", "400"};
    }
    bool launch(bool by_person = true, std::string* error = nullptr) {
        return caliper_host::start_demo_run(demo, ws, runner, by_person, error);
    }
    void set_run(std::size_t at, const std::string& state) {
        runner.runs[at].managed = true;
        runner.runs[at].state = state;
    }
};

}  // namespace

TEST_CASE("demo launch: the unchanged shipped demo starts directly, with the app's script and arguments") {
    ShippedDemo d("demo-direct");
    std::string error;
    REQUIRE(d.launch(true, &error));
    CHECK(error.empty());
    REQUIRE(d.runner.starts.size() == 1);
    const auto& start = d.runner.starts[0];
    CHECK(start.shipped);
    CHECK(start.script == "mnist.py");
    CHECK(start.script_path == (fs::path(d.ws) / "mnist.py").u8string());
    CHECK(start.args == d.demo.run_args);
    CHECK_FALSE(d.check.changed(d.demo, d.ws));
    CHECK(d.check.notice(d.demo, d.ws, false).empty());
}

TEST_CASE("demo launch: the script has the shipped bytes at the moment the run starts") {
    // The compare and the start are one call on one thread. A runner that reads the script inside start()
    // sees the bytes that were compared, and no edit comes between the two.
    struct CheckingRunner : FakeRunner {
        std::string seen;
        cb::Error start(const cb::RunStartRequest& r, cb::RunEntry* out) override {
            std::ifstream in(r.script_path, std::ios::binary);
            seen.assign(std::istreambuf_iterator<char>(in), {});
            return FakeRunner::start(r, out);
        }
    } runner;
    ShippedDemo d("demo-compare-start");
    REQUIRE(caliper_host::start_demo_run(d.demo, d.ws, runner, true));
    REQUIRE(runner.starts.size() == 1);
    CHECK(runner.seen == "print('shipped')\n");
}

TEST_CASE("demo launch: a new run starts after the earlier one ended, and none while one is live") {
    ShippedDemo d("demo-restart");
    REQUIRE(d.launch());
    REQUIRE(d.runner.starts.size() == 1);
    d.set_run(0, "running");
    REQUIRE(d.launch());   // a live run: the instrument shows it, and nothing starts
    CHECK(d.runner.starts.size() == 1);
    for (const char* live : {"starting", "paused"}) {
        d.set_run(0, live);
        REQUIRE(d.launch());
        CHECK(d.runner.starts.size() == 1);
    }
    std::size_t expected = 1;
    for (const char* ended : {"finished", "failed", "stopped", "exited"}) {
        d.set_run(d.runner.runs.size() - 1, ended);
        for (auto& run : d.runner.runs) run.managed = true;
        REQUIRE(d.launch());
        CHECK(d.runner.starts.size() == ++expected);   // a new run each time
        d.runner.runs.back().state = ended;
    }
    CHECK(d.runner.runs.size() == expected);   // the earlier runs stay in the list
}

TEST_CASE("demo launch: a changed, missing or linked script starts nothing, says so, and an attached run clears it") {
    {
        ShippedDemo d("demo-edited");
        write_text(fs::path(d.ws) / "mnist.py", "print('edited')\n");
        REQUIRE(d.launch());
        CHECK(d.runner.starts.empty());
        CHECK(d.check.changed(d.demo, d.ws));
        CHECK(d.check.notice(d.demo, d.ws, false) ==
              "The demo script was changed. Caliper App starts only the shipped script. "
              "Run your script with Python, and Caliper App attaches to it.");
        CHECK(d.check.notice(d.demo, d.ws, true).empty());   // a run that the app attached to clears it
        write_text(fs::path(d.ws) / "mnist.py", "print('shipped')\n");   // the person undoes the edit
        CHECK_FALSE(d.check.changed(d.demo, d.ws));
        CHECK(d.check.notice(d.demo, d.ws, false).empty());
        CHECK(d.launch());
        CHECK(d.runner.starts.size() == 1);
    }
    {
        ShippedDemo d("demo-missing");
        fs::remove(fs::path(d.ws) / "mnist.py");
        REQUIRE(d.launch());
        CHECK(d.runner.starts.empty());
        CHECK_FALSE(d.check.notice(d.demo, d.ws, false).empty());
    }
    {
        ShippedDemo d("demo-linked");
        write_text(fs::path(d.ws) / "other.py", "print('shipped')\n");
        fs::remove(fs::path(d.ws) / "mnist.py");
        fs::create_symlink(fs::path(d.ws) / "other.py", fs::path(d.ws) / "mnist.py");
        REQUIRE(d.launch());
        CHECK(d.runner.starts.empty());
        CHECK_FALSE(d.check.notice(d.demo, d.ws, false).empty());
    }
    {
        ShippedDemo d("demo-agent");   // not the person's own launch: nothing starts, though the script is unchanged
        REQUIRE(d.launch(false));
        CHECK(d.runner.starts.empty());
    }
    {
        ShippedDemo d("demo-no-workspace");   // before the first launch no workspace exists, so no note
        fs::remove_all(d.ws);
        CHECK_FALSE(d.check.changed(d.demo, d.ws));
    }
}

TEST_CASE("demo launch: an agent run.start raises a card, Approve starts the run, Cancel starts nothing") {
    for (const bool approve : {true, false}) {
        const auto ws = fresh_dir(approve ? "agent-approve" : "agent-cancel");
        write_text(fs::path(ws) / "mnist.py", "print('x')\n");
        auto session = open_session(ws);
        FakeRunner runner;
        session->set_model_runner(&runner);
        cb::CommandInvocation inv;
        inv.name = "run.start";
        inv.origin = cb::CommandOrigin::agent;
        inv.args = json{{"script", "mnist.py"}};
        cb::SubmitOptions options;
        options.wait_for_approval = false;
        auto answer = session->queue().submit(inv, options);
        session->queue().drain();
        const cb::CommandResult result = answer.get();
        CHECK_FALSE(result.ok);
        CHECK(result.error.code == "command.needs_approval");
        CHECK(runner.starts.empty());   // nothing runs before the person decides
        const auto waiting = session->registry().pending_approvals();
        REQUIRE(waiting.size() == 1);
        if (approve) session->queue().approve(waiting[0].approval);
        else session->queue().deny(waiting[0].approval);
        session->queue().drain();
        CHECK(session->registry().pending_approvals().empty());   // the card goes
        if (approve) {
            REQUIRE(runner.starts.size() == 1);
            CHECK_FALSE(runner.starts[0].shipped);   // an ordinary start, never a shipped one
        } else {
            CHECK(runner.starts.empty());
        }
        session->set_model_runner(nullptr);
    }
}

TEST_CASE("demo launch: shipped registry schedules no fork and attached user runs never fork") {
    const auto empty_dir = fresh_dir("demo-shipped-catalog");
    std::vector<caliper_host::DemoSpec> catalog;
    std::string source;
    std::string error;
    REQUIRE_MESSAGE(caliper_host::load_demo_catalog(&catalog, &source, &error, "", empty_dir), error);
    CHECK(source == "built-in");
    REQUIRE_FALSE(catalog.empty());

    bool saw_stable_diffusion = false;
    bool saw_finetune = false;
    for (const auto& entry : catalog) {
        for (const auto& spec : entry.runs) {
            CHECK(spec.fork_id.empty());
            CHECK(spec.fork_step == 0);
            CHECK(spec.fork_params_json == "{}");
            if (entry.id == "stable-diffusion" && spec.id == "finetune-1") saw_finetune = true;
        }
        if (entry.id == "stable-diffusion") {
            saw_stable_diffusion = true;
            CHECK(entry.summary.find("fork") == std::string::npos);
        }
    }
    CHECK(saw_stable_diffusion);
    CHECK(saw_finetune);

    // Load BuiltInDemo records through the same path the app uses, plus any built-in demos with runs.
    std::vector<caliper_host::BuiltInDemo> shipped = caliper_host::discover_external_demos(empty_dir, catalog);
    for (const auto& entry : catalog) {
        if (entry.kind != "external" && !entry.runs.empty()) {
            caliper_host::BuiltInDemo demo;
            demo.id = entry.id;
            demo.title = entry.title;
            demo.summary = entry.summary;
            demo.runs = entry.runs;
            shipped.push_back(std::move(demo));
        }
    }
    REQUIRE_FALSE(shipped.empty());

    FakeRunner runner;
    for (const auto& demo : shipped) {
        for (const auto& spec : demo.runs) {
            cb::RunEntry managed;
            managed.id = spec.id;
            managed.managed = true;
            managed.state = "running";
            managed.script = spec.script;
            managed.step = std::max<std::uint64_t>(100, spec.fork_step);
            if (!spec.fork_id.empty()) {
                managed.params["fork_id"] = spec.fork_id;
                managed.params["fork_step"] = spec.fork_step;
                const json fork_params = json::parse(spec.fork_params_json);
                for (const auto& [key, value] : fork_params.items()) managed.params["fork_" + key] = value;
            } else {
                managed.params = json{{"fork_id", "finetune-2"}, {"fork_step", 100}, {"fork_lr", 0.001}};
            }
            runner.runs.push_back(std::move(managed));
        }
    }

    cb::RunEntry attached_user;
    attached_user.id = cb::kUserRunId;
    attached_user.managed = false;
    attached_user.attached = true;
    attached_user.state = "running";
    attached_user.script = "src/caliper_diffusion/finetune.py";
    attached_user.step = 100;
    runner.runs.push_back(attached_user);

    std::set<std::string> attempted;
    for (const auto& demo : shipped) {
        CHECK(caliper_host::advance_demo_forks(demo, runner, attempted).empty());
    }
    CHECK(runner.forks.empty());
    CHECK(runner.starts.empty());
    CHECK(attempted.empty());

    // Even when a demo spec carries fork fields, an attached user run without approved fork params never forks.
    caliper_host::BuiltInDemo synthetic_demo;
    synthetic_demo.id = "stable-diffusion";
    caliper_host::DemoRunSpec synthetic_spec;
    synthetic_spec.id = "finetune-1";
    synthetic_spec.script = "src/caliper_diffusion/finetune.py";
    synthetic_spec.fork_id = "finetune-2";
    synthetic_spec.fork_step = 100;
    synthetic_spec.fork_params_json = R"({"lr":0.001})";
    synthetic_demo.runs.push_back(synthetic_spec);

    // Case 1: attached user run with the app's kUserRunId ("user").
    FakeRunner attach_runner;
    attach_runner.runs.push_back(attached_user);
    std::set<std::string> attach_attempted;
    CHECK(caliper_host::advance_demo_forks(synthetic_demo, attach_runner, attach_attempted).empty());
    CHECK(attach_runner.forks.empty());
    CHECK(attach_runner.starts.empty());
    CHECK(attach_attempted.empty());

    // Case 2: attached user run with the same id as the spec ("finetune-1"), so the result does not rest on id mismatch.
    cb::RunEntry attached_same_id = attached_user;
    attached_same_id.id = synthetic_spec.id;
    FakeRunner same_id_runner;
    same_id_runner.runs.push_back(attached_same_id);
    std::set<std::string> same_id_attempted;
    CHECK(caliper_host::advance_demo_forks(synthetic_demo, same_id_runner, same_id_attempted).empty());
    CHECK(same_id_runner.forks.empty());
    CHECK(same_id_runner.starts.empty());
    CHECK(same_id_attempted.empty());
}

TEST_CASE("demo launch: saved run folders do not collide with the next session") {
    const auto ws = fresh_dir("demo-run-bindings");
    fs::create_directories(fs::path(ws) / "runs/finetune-1");
    fs::create_directories(fs::path(ws) / "runs/finetune-2");
    const auto folder = fs::path(ws) / "instruments/finetune";
    write_text(folder / "finetune.caliper.toml",
               "[instrument]\nid = 'local.finetune'\nname = 'Finetune'\nversion = '1.0.0'\n"
               "kind = 'blueprint'\nblueprint = 'comparison.toml'\n");
    const auto file = folder / "comparison.toml";
    write_text(file, "caliper_blueprint = 4\n[[source]]\nid = 'parent'\ncatalog = 'run:finetune-1/loss'\n"
                     "[[source]]\nid = 'fork'\ncatalog = 'run:finetune-2/loss'\n");
    caliper_host::BuiltInDemo demo;
    caliper_host::DemoRunSpec spec;
    spec.id = "finetune-1";
    spec.fork_id = "finetune-2";
    spec.instruments = {"finetune"};
    demo.runs = {spec};
    cb::blueprint::Blueprint capture;
    std::string error;
    REQUIRE_MESSAGE(caliper_host::prepare_demo_launch(demo, ws, &capture, &error), error);
    CHECK(demo.runs[0].id == "finetune-1-1");
    CHECK(demo.runs[0].fork_id == "finetune-2-1");
    std::ifstream input(file);
    const std::string text((std::istreambuf_iterator<char>(input)), {});
    CHECK(text.find("run:finetune-1-1/loss") != std::string::npos);
    CHECK(text.find("run:finetune-2-1/loss") != std::string::npos);
}

TEST_CASE("runs panel: the Parameters and Arguments fields") {
    json pairs;
    std::string problem;
    REQUIRE(caliper_host::parse_run_params("lr=0.01 momentum=0.9, opt=adam warm=true n=3 note=\"a b\"", &pairs,
                                           &problem));
    CHECK(pairs == json::parse(R"([{"name":"lr","value":0.01},{"name":"momentum","value":0.9},)"
                               R"({"name":"opt","value":"adam"},{"name":"warm","value":true},)"
                               R"({"name":"n","value":3},{"name":"note","value":"a b"}])"));
    CHECK(caliper_host::run_params_text(pairs) == "lr=0.01 momentum=0.9 opt=adam warm=true n=3 note=\"a b\"");
    CHECK(caliper_host::run_params_text(json{{"lr", 0.05}}) == "lr=0.05");
    REQUIRE(caliper_host::parse_run_params("", &pairs, &problem));
    CHECK(pairs.empty());

    CHECK_FALSE(caliper_host::parse_run_params("lr", &pairs, &problem));
    CHECK(problem == "Parameter lr has no value; write name=value.");
    CHECK_FALSE(caliper_host::parse_run_params("lr=1 lr=2", &pairs, &problem));
    CHECK(problem == "Parameter lr is given twice.");
    CHECK_FALSE(caliper_host::parse_run_params("=1", &pairs, &problem));
    CHECK_FALSE(caliper_host::parse_run_params("note=\"open", &pairs, &problem));

    std::vector<std::string> args;
    REQUIRE(caliper_host::split_run_args("200  0.05 \"two words\"", &args, &problem));
    CHECK(args == std::vector<std::string>{"200", "0.05", "two words"});
    CHECK_FALSE(caliper_host::split_run_args("\"open", &args, &problem));
}

// The card of a start or a fork, as the session's card and the panel's show it.
static std::string card_text(const char* name, json args, const std::string& script = {}) {
    cb::CommandInvocation inv;
    inv.name = name;
    inv.args = std::move(args);
    return cb::run_card_text(inv, script);
}

TEST_CASE("runs panel: the card text of a start and a fork") {
    json pairs;
    std::string problem;
    REQUIRE(caliper_host::parse_run_params("lr=0.01", &pairs, &problem));
    CHECK(card_text("run.start", {{"script", "scripts/train.py"}, {"id", "train-1"}, {"args", {"200", "a b"}},
                                  {"params", pairs}}) ==
          "Start scripts/train.py as the managed run train-1, with the arguments 200 \"a b\" and the parameters "
          "lr=0.01. The script runs as Python code on this computer.");
    CHECK(card_text("run.start", {{"script", "train.py"}}) ==
          "Start train.py as a new managed run, with no arguments and no parameters. The script runs as Python code "
          "on this computer.");
    CHECK(card_text("run.fork", {{"run", "train-1"}, {"params", pairs}}, "scripts/train.py") ==
          "Fork the run train-1 at its next checkpoint, with the parameters lr=0.01. The fork runs scripts/train.py "
          "as Python code beside its parent.");
}

// The fields read every text as the card writes it: the Parameters field of
// a fork holds the card's own text of the parent's parameters, and it reads
// back to the same names and values; the arguments of a card read back to the
// same arguments.
TEST_CASE("runs panel: the fields read the card's quotes and escapes") {
    const json pairs = json::parse(R"([{"name":"a=b","value":"1"},{"name":"note","value":"ok\" c=2"},)"
                                   R"({"name":"path","value":"C:\\data\\new"},{"name":"lines","value":"x\ny\r\tz"},)"
                                   R"({"name":"two words","value":"a b"},{"name":"list","value":"a,b"},)"
                                   R"({"name":"empty","value":""},{"name":"truth","value":"true"},)"
                                   R"({"name":"eq","value":"x=y"},{"name":"mark","value":"\u202ecba"},)"
                                   R"({"name":"tag","value":"\udb40\udc41"},{"name":"cafe","value":"caf\u00e9"},)"
                                   R"({"name":"n","value":2},{"name":"lr","value":0.5},{"name":"on","value":false}])");
    const std::string text = caliper_host::run_params_text(pairs);
    CHECK(text == R"("a=b"="1" note="ok\" c=2" path="C:\\data\\new" lines="x\ny\r\tz" "two words"="a b" )"
                  R"(list="a,b" empty="" truth="true" eq=x=y mark="\u202ecba" tag="\udb40\udc41" )"
                  "cafe=\"caf\xC3\xA9\" n=2 lr=0.5 on=false");
    CHECK(card_text("run.fork", {{"run", "train-1"}, {"params", pairs}}, "train.py") ==
          "Fork the run train-1 at its next checkpoint, with the parameters " + text +
              ". The fork runs train.py as Python code beside its parent.");
    json back;
    std::string problem;
    REQUIRE_MESSAGE(caliper_host::parse_run_params(text, &back, &problem), problem);
    CHECK(back == pairs);

    const std::vector<std::string> args{"a\" b", "x\ny. The script", "C:\\data", "--lr=0.1", "\xE2\x80\xAE" "cba",
                                        "",      "a,b",              "caf\xC3\xA9"};
    const std::string start = card_text("run.start", {{"script", "train.py"}, {"args", args}});
    const std::string head = "Start train.py as a new managed run, with the arguments ";
    const std::string tail = " and no parameters. The script runs as Python code on this computer.";
    REQUIRE(start.size() > head.size() + tail.size());
    REQUIRE(start.compare(0, head.size(), head) == 0);
    REQUIRE(start.compare(start.size() - tail.size(), tail.size(), tail) == 0);
    std::vector<std::string> read;
    REQUIRE_MESSAGE(caliper_host::split_run_args(start.substr(head.size(), start.size() - head.size() - tail.size()),
                                                 &read, &problem),
                    problem);
    CHECK(read == args);

    // Outside quotes a backslash is itself; inside, only the escapes of the
    // card are known, and an escaped quote does not close the quotes.
    REQUIRE(caliper_host::split_run_args(R"(C:\data)", &read, &problem));
    CHECK(read == std::vector<std::string>{"C:\\data"});
    CHECK_FALSE(caliper_host::split_run_args(R"("a\")", &read, &problem));
    CHECK(problem == "A quote in Arguments is not closed.");
    CHECK_FALSE(caliper_host::parse_run_params(R"(path="C:\data")", &back, &problem));
    CHECK(problem == "Parameters has the escape \\d in quotes, which is not known; write \\\\ for a backslash.");
    CHECK_FALSE(caliper_host::parse_run_params(R"(p="\ud800")", &back, &problem));
    CHECK(problem == "Parameters has the escape \\ud800 in quotes without its other half.");
    CHECK_FALSE(caliper_host::parse_run_params(R"(p="\u12")", &back, &problem));
    CHECK(problem == "Parameters has a \\u in quotes without four hex digits.");
    // A name in quotes keeps its '='; a quoted word with no '=' outside the
    // quotes has no value.
    CHECK_FALSE(caliper_host::parse_run_params(R"("lr=1")", &back, &problem));
    CHECK(problem == "Parameter \"lr=1\" has no value; write name=value.");
}

// The lines of the drawn card keep every character of the session's text:
// quotes, escapes and an argument wider than a line show in full and in
// order, each line inside the card.
TEST_CASE("runs panel: the card's lines keep every character of its text") {
    const caliper_host::RunsPanelMetrics m = caliper_host::RunsPanelMetrics::for_text_scale(1.0f);
    caliper_host::RunsPanelLayoutInput in;
    in.area = {0, 40, 1440, 820};
    in.card = card_text("run.start", {{"script", "train.py"},
                                      {"args", {"a\" b", "C:\\data", "x\ny", "two words"}},
                                      {"params", json::array({{{"name", "note"}, {"value", "ok\" c=2"}}})}});
    caliper_host::RunsPanelLayout L = caliper_host::layout_runs_panel(in, m, measure);
    REQUIRE(L.card_lines.size() == 2);   // the argument wider than a line takes a second line
    std::string joined;
    for (const auto& line : L.card_lines) {
        CHECK(measure(line) <= L.card.w - 2 * m.gap);
        joined += (joined.empty() ? "" : " ") + line;
    }
    CHECK(joined == in.card);

    in.card = card_text("run.start", {{"script", "train.py"}, {"args", {std::string(256, 'z')}}});
    L = caliper_host::layout_runs_panel(in, m, measure);
    std::string all, want;
    for (const auto& line : L.card_lines) {
        CHECK(measure(line) <= L.card.w - 2 * m.gap);
        all += line;
    }
    for (const char c : in.card)
        if (c != ' ') want += c;
    all.erase(std::remove(all.begin(), all.end(), ' '), all.end());
    CHECK(all == want);
}

// What a person types with quotes, backslashes, spaces, '=' and newlines goes
// to the session as it is, and the one card shows it as it runs: the card's
// text of the fields is the typed text, and the fork's field holds the card's
// text again.
TEST_CASE("runs panel: typed quotes and escapes run as the card shows them") {
    const std::string ws = fresh_dir("panel_escapes") + "/workspace";
    auto s = open_session(ws);
    write_text(fs::path(ws) / "train.py", "print('train')\n");
    FakeRunner runner;
    s->set_model_runner(&runner);
    RunsPanel panel;
    panel.frame(s.get(), &runner);
    panel.set_open(true);
    REQUIRE(panel.script() == "train.py");

    const std::string args = R"("say \"hi\"" "C:\\data dir" "x\ny" --lr=0.1 "")";
    const std::string params = R"("a=b"="1" note="ok\" c=2" path="C:\\data\\new" lines="x\ny" eq=x=y n=2)";
    panel.set_args(args);
    panel.set_params(params);
    REQUIRE_MESSAGE(panel.review(), panel.problem());
    tick(*s, panel, &runner);
    REQUIRE(s->registry().pending_approvals().size() == 1);
    CHECK(panel.card() == "Start train.py as the managed run train-1, with the arguments " + args +
                              " and the parameters " + params + ". The script runs as Python code on this computer.");
    CHECK(panel.card() == cb::run_card_text(s->registry().pending_approvals()[0].invocation, ""));
    REQUIRE(panel.approve());
    tick(*s, panel, &runner);
    REQUIRE(runner.starts.size() == 1);
    CHECK(runner.starts[0].args == std::vector<std::string>{"say \"hi\"", "C:\\data dir", "x\ny", "--lr=0.1", ""});
    const json values{{"a=b", "1"}, {"note", "ok\" c=2"}, {"path", "C:\\data\\new"}, {"lines", "x\ny"},
                      {"eq", "x=y"},  {"n", 2}};
    CHECK(runner.starts[0].params == values);

    // The fork's field holds the parent's parameters as the card writes them
    // (by name), and submitting it through run.fork refuses in the beta.
    runner.runs[0].state = "running";
    panel.frame(s.get(), &runner);
    panel.begin_fork("train-1");
    const std::string field = R"("a=b"="1" eq=x=y lines="x\ny" n=2 note="ok\" c=2" path="C:\\data\\new")";
    CHECK(panel.params() == field);
    REQUIRE_MESSAGE(panel.review(), panel.problem());
    tick(*s, panel, &runner);
    CHECK(panel.card().empty());
    CHECK(s->registry().pending_approvals().empty());
    CHECK(runner.forks.empty());
    CHECK(panel.problem() == "Forking a run arrives with the Training Debugger. This version cannot fork a run.");
}

TEST_CASE("runs panel: the suggested id and the workspace's scripts") {
    const std::string ws = fresh_dir("scripts");
    write_text(fs::path(ws) / "train.py", "");
    write_text(fs::path(ws) / "scripts" / "Eval Model.py", "");
    write_text(fs::path(ws) / "scripts" / "notes.txt", "");
    write_text(fs::path(ws) / "a" / "b" / "c" / "deep.py", "");
    write_text(fs::path(ws) / "a" / "b" / "c" / "d" / "deeper.py", "");
    write_text(fs::path(ws) / "runs" / "train-1" / "copy.py", "");
    write_text(fs::path(ws) / ".venv" / "lib" / "site.py", "");
    write_text(fs::path(ws) / "scripts" / "__pycache__" / "x.py", "");
    CHECK(caliper_host::workspace_scripts(ws) ==
          std::vector<std::string>{"a/b/c/deep.py", "scripts/Eval Model.py", "train.py"});

    std::vector<cb::RunEntry> runs(1);
    runs[0].id = "train-2";
    // runs/train-1 exists and train-2 is listed: the next free id is train-3.
    CHECK(caliper_host::suggest_run_id("train.py", runs, ws) == "train-3");
    CHECK(caliper_host::suggest_run_id("scripts/Eval Model.py", runs, ws) == "eval-model-1");
    CHECK(caliper_host::suggest_run_id("___.py", {}, ws) == "run-1");
}

TEST_CASE("runs panel: the layout at two window sizes") {
    const caliper_host::RunsPanelMetrics m = caliper_host::RunsPanelMetrics::for_text_scale(1.0f);
    for (const auto& size : {std::pair<float, float>{2560, 1440}, std::pair<float, float>{1440, 900}}) {
        caliper_host::RunsPanelLayoutInput in;
        in.area = {0, 40, size.first, size.second - 80};
        in.runs = 4;
        in.scripts = {"scripts/eval.py", "scripts/train.py"};
        in.card = card_text("run.fork", {{"run", "train-1"}, {"params", {{{"name", "lr"}, {"value", 0.02}}}}},
                            "scripts/train.py");
        in.problem = true;
        const caliper_host::RunsPanelLayout L = caliper_host::layout_runs_panel(in, m, measure);
        CAPTURE(size.first);
        CHECK(L.window.w == doctest::Approx(std::round(size.first * m.share_w)));
        CHECK(L.window.x >= in.area.x);
        CHECK(L.window.right() <= in.area.right());
        CHECK(L.window.y >= in.area.y);
        CHECK(L.window.bottom() <= in.area.bottom());
        CHECK(L.hosted_rows.h == 4 * m.row);
        // Each part sits inside the window, below the one before.
        const float right = L.window.right() - m.pad;
        CHECK(L.stop.right() <= right + 0.5f);
        CHECK(L.column_x[5] + L.column_w[5] <= L.fork.x + 0.5f);
        CHECK(L.scripts.size() == 2);
        CHECK(L.script.y > L.hosted_rows.bottom());
        CHECK(L.params.y > L.args.bottom());
        CHECK(L.go.right() <= right + 0.5f);
        CHECK(L.card.y > L.id.bottom());
        CHECK_FALSE(L.card_lines.empty());
        for (const auto& line : L.card_lines) CHECK(measure(line) <= L.card.w - 2 * m.gap);
        CHECK(L.approve.bottom() <= L.card.bottom());
        CHECK(L.problem.bottom() <= L.window.bottom() - m.pad + 0.5f);
    }

    // Both tables have space for rows in a small work area.
    caliper_host::RunsPanelLayoutInput in;
    in.area = {0, 0, 900, 420};
    in.runs = 30;
    in.metric_rows = 30;
    const caliper_host::RunsPanelLayout L = caliper_host::layout_runs_panel(in, m, measure);
    CHECK(L.hosted_rows.h >= m.row);
    CHECK(L.hosted_rows.h < in.runs * m.row);
    CHECK(L.metric_rows.h >= m.row);
    CHECK(L.metric_rows.h < in.metric_rows * m.row);
    CHECK(L.window.bottom() <= in.area.bottom());
    CHECK(L.form_title.y > L.metric_rows.bottom());

    // The minimum grows with the text scale.
    CHECK(caliper_host::RunsPanelMetrics::for_text_scale(2.0f).min_w == 2 * m.min_w);
}

TEST_CASE("runs panel: scrolling makes all 30 runs reachable") {
    FakeRunner runner;
    auto metrics = std::make_shared<caliper_host::MetricsRunSnapshot>();
    std::vector<std::string> ids;
    constexpr int run_count = 30;
    for (int i = 1; i <= run_count; ++i) {
        const std::string id = "run-" + std::to_string(i);
        ids.push_back(id);
        cb::RunEntry run;
        run.id = id;
        run.state = "running";
        run.script = "train.py";
        run.managed = true;
        runner.runs.push_back(run);
        metrics->rows.push_back({static_cast<std::uint64_t>(i), "metrics-" + id, "train/loss", {}});
    }
    RunsPanel panel;
    panel.frame(nullptr, &runner, false, metrics);
    panel.set_open(true);
    const std::vector<std::string> shown = panel.visible_text();
    for (const std::string& id : ids) {
        CHECK(std::count(shown.begin(), shown.end(), id) == 1);
        CHECK(std::count(shown.begin(), shown.end(), "metrics-" + id) == 1);
    }

    HeadlessUi ui;
    const caliper_host::BlueprintLook look;
    const caliper_host::RunsRect area{0, 0, 900, 420};
    const auto draw = [&] { panel.draw(area.x, area.y, area.w, area.h, look); };
    ui.frame(draw);
    ui.frame(draw);
    ImGuiWindow* popup = ImGui::FindWindowByName("##runs.panel");
    REQUIRE(popup != nullptr);
    const auto find_child = [popup](const char* name) {
        const std::string prefix = std::string(popup->Name) + "/" + name + "_";
        for (ImGuiWindow* window : ImGui::GetCurrentContext()->Windows)
            if (window->ParentWindow == popup && std::string(window->Name).compare(0, prefix.size(), prefix) == 0)
                return window;
        return static_cast<ImGuiWindow*>(nullptr);
    };
    ImGuiWindow* hosted = find_child("##runs.hosted");
    ImGuiWindow* metric_rows = find_child("##runs.metrics");
    REQUIRE(hosted != nullptr);
    REQUIRE(metric_rows != nullptr);
    CHECK(hosted->ScrollMax.y > 0.0f);
    CHECK(metric_rows->ScrollMax.y > 0.0f);

    caliper_host::RunsPanelMetrics m = caliper_host::RunsPanelMetrics::for_text_scale(look.text_scale);
    m.scrollbar = ImGui::GetStyle().ScrollbarSize;
    m.pad = std::max(m.pad, m.scrollbar);
    const auto ui_measure = [&look](const std::string& text) {
        ImFont* font = look.ui ? look.ui : ImGui::GetFont();
        return font->CalcTextSizeA(look.ui_size, FLT_MAX, 0.0f, text.c_str()).x;
    };
    const caliper_host::RunsPanelLayout layout =
        caliper_host::layout_runs_panel(panel.layout_input(area), m, ui_measure);
    ImGuiIO& io = ImGui::GetIO();
    io.AddMousePosEvent((metric_rows->InnerClipRect.Min.x + metric_rows->InnerClipRect.Max.x) * 0.5f,
                        (metric_rows->InnerClipRect.Min.y + metric_rows->InnerClipRect.Max.y) * 0.5f);
    ui.frame(draw);
    io.AddMouseWheelEvent(0.0f, -metric_rows->ScrollMax.y);
    ui.frame(draw);
    CHECK(metric_rows->Scroll.y == doctest::Approx(metric_rows->ScrollMax.y));
    const float last_metric_y = metric_rows->DC.CursorStartPos.y + (run_count - 1) * m.row;
    CHECK(last_metric_y >= metric_rows->InnerClipRect.Min.y);
    CHECK(last_metric_y + m.row <= metric_rows->InnerClipRect.Max.y + 0.5f);

    io.AddMousePosEvent((hosted->InnerClipRect.Min.x + hosted->InnerClipRect.Max.x) * 0.5f,
                        (hosted->InnerClipRect.Min.y + hosted->InnerClipRect.Max.y) * 0.5f);
    ui.frame(draw);
    io.AddMouseWheelEvent(0.0f, -hosted->ScrollMax.y);
    ui.frame(draw);
    CHECK(hosted->Scroll.y == doctest::Approx(hosted->ScrollMax.y));

    const float last_row_y = hosted->DC.CursorStartPos.y + (run_count - 1) * m.row;
    io.AddMousePosEvent(layout.fork.x + layout.fork.w * 0.5f, last_row_y + layout.fork.y + layout.fork.h * 0.5f);
    ui.frame(draw);
    io.AddMouseButtonEvent(0, true);
    ui.frame(draw);
    io.AddMouseButtonEvent(0, false);
    ui.frame(draw);
    CHECK(panel.fork_of() == ids.back());
}

TEST_CASE("runs panel: instrument metrics show a run name, tag, step and value") {
    RunsPanel panel;
    auto metrics = std::make_shared<caliper_host::MetricsRunSnapshot>();
    metrics->rows = {{1, "libtorch-cnn", "train/loss", caliper_host::MetricsRunSnapshot::Point{42, 0.125}}};
    panel.set_open(true);
    panel.frame(nullptr, nullptr, false, std::move(metrics));
    const auto shown = panel.visible_text();
    for (const char* t : {"libtorch-cnn", "train/loss", "42", "0.125"})
        CHECK(std::find(shown.begin(), shown.end(), t) != shown.end());
}

TEST_CASE("runs panel: start, fork and stop go through run.start, run.fork and run.stop with the origin ui") {
    const std::string ws = fresh_dir("panel_fake") + "/workspace";
    auto s = open_session(ws);
    write_text(fs::path(ws) / "scripts" / "train.py", "print('train')\n");
    FakeRunner runner;
    s->set_model_runner(&runner);
    RunsPanel panel;
    panel.frame(s.get(), &runner);
    panel.set_open(true);
    CHECK(panel.runs().empty());
    CHECK(panel.scripts() == std::vector<std::string>{"scripts/train.py"});
    CHECK(panel.script() == "scripts/train.py");
    CHECK(panel.id() == "train-1");

    // Start sends run.start, which the session parks on its one card; the
    // panel shows that card, and nothing starts before Approve.
    panel.set_args("200");
    panel.set_params("lr=0.05");
    REQUIRE(panel.review());
    CHECK(panel.busy());
    CHECK_FALSE(panel.review());           // one command in flight
    tick(*s, panel, &runner);
    const std::vector<cb::PendingApproval> waiting = s->registry().pending_approvals();
    REQUIRE(waiting.size() == 1);
    CHECK(waiting[0].invocation.name == "run.start");
    CHECK(waiting[0].invocation.origin == cb::CommandOrigin::ui);
    CHECK(panel.card() ==
          "Start scripts/train.py as the managed run train-1, with the arguments 200 and the parameters lr=0.05. "
          "The script runs as Python code on this computer.");
    CHECK(panel.card() == cb::run_card_text(waiting[0].invocation, ""));
    tick(*s, panel, &runner);
    CHECK(runner.starts.empty());
    REQUIRE(panel.approve());
    CHECK(panel.card().empty());
    CHECK_FALSE(panel.approve());          // decided once
    CHECK(panel.busy());
    panel.frame(s.get(), &runner);         // the decision waits for the drain; the card stays gone
    CHECK(panel.card().empty());
    tick(*s, panel, &runner);
    CHECK(s->registry().pending_approvals().empty());
    CHECK_FALSE(panel.busy());
    REQUIRE(runner.starts.size() == 1);
    CHECK(runner.starts[0].script == "scripts/train.py");
    CHECK(runner.starts[0].script_path == fs::canonical(fs::path(ws) / "scripts" / "train.py").u8string());
    CHECK(runner.starts[0].args == std::vector<std::string>{"200"});
    CHECK(runner.starts[0].params == json{{"lr", 0.05}});
    CHECK(runner.starts[0].id == "train-1");
    CHECK(panel.last_run() == "train-1");
    CHECK(panel.problem().empty());
    REQUIRE(panel.runs().size() == 1);
    // The next free id follows.
    CHECK(panel.id() == "train-2");

    // A starting run offers Stop and not Fork; a running one both.
    CHECK_FALSE(RunsPanel::can_fork(panel.runs()[0]));
    CHECK(RunsPanel::can_stop(panel.runs()[0]));
    runner.runs[0].state = "running";
    panel.frame(s.get(), &runner);
    panel.begin_fork("train-1");
    CHECK(panel.fork_of() == "train-1");
    CHECK(panel.params() == "lr=0.05");
    panel.set_params("lr=0.01");
    REQUIRE(panel.review());
    tick(*s, panel, &runner);
    CHECK(panel.card().empty());
    CHECK(s->registry().pending_approvals().empty());
    CHECK(runner.forks.empty());
    CHECK(panel.problem() == "Forking a run arrives with the Training Debugger. This version cannot fork a run.");
    panel.cancel_fork();
    CHECK(panel.fork_of().empty());
    CHECK(panel.last_run() == "train-1");

    // Stop: at once, with the default limit.
    REQUIRE(panel.stop("train-1"));
    tick(*s, panel, &runner);
    REQUIRE(runner.stops.size() == 1);
    CHECK(runner.stops[0].first == "train-1");
    CHECK(runner.stops[0].second == doctest::Approx(10.0));
    CHECK_FALSE(RunsPanel::can_stop(panel.runs()[0]));   // stopping
    CHECK_FALSE(panel.stop("train-1"));

    // Cancel denies the session's card: nothing starts.
    REQUIRE(panel.review());
    tick(*s, panel, &runner);
    REQUIRE_FALSE(panel.card().empty());
    REQUIRE(panel.cancel_review());
    tick(*s, panel, &runner);
    CHECK_FALSE(panel.busy());
    CHECK(panel.card().empty());
    CHECK(runner.starts.size() == 1);
    CHECK_FALSE(panel.problem().empty());

    // The session's refusal shows as the problem: an id that exists.
    panel.set_id("train-1");
    REQUIRE(panel.review());
    tick(*s, panel, &runner);
    if (!panel.card().empty()) {
        REQUIRE(panel.approve());
        tick(*s, panel, &runner);
    }
    CHECK(runner.starts.size() == 2);
    CHECK(panel.problem() == "A run train-1 exists in this workspace.");
    // A wrong field never reaches the session.
    panel.set_params("lr");
    CHECK_FALSE(panel.review());
    CHECK(panel.problem() == "Parameter lr has no value; write name=value.");
    panel.set_params("");
    panel.set_id("Bad Id");
    CHECK_FALSE(panel.review());
    CHECK(runner.starts.size() == 2);

    const std::vector<std::string> shown = panel.visible_text();
    for (const char* t : {"Runs", "Id", "State", "Script", "Parent", "Step", "Detail", "train-1",
                          "RUNNING", "stopping", "Start", "Parameters"})
        CHECK_MESSAGE(std::find(shown.begin(), shown.end(), std::string(t)) != shown.end(), t);
    CHECK(std::find(shown.begin(), shown.end(), std::string("train-2")) == shown.end());
    s->set_model_runner(nullptr);
}

TEST_CASE("runs panel: without a model runner or a workspace, Start says why") {
    RunsPanel panel;
    panel.frame(nullptr, nullptr);
    panel.set_open(true);
    panel.set_script("train.py");
    CHECK_FALSE(panel.review());
    CHECK(panel.problem() == "No workspace is open.");
    const std::string ws = fresh_dir("panel_none") + "/workspace";
    auto s = open_session(ws);
    panel.frame(s.get(), nullptr);
    CHECK_FALSE(panel.review());
    CHECK(panel.problem() == "This app has no model runner.");
}

TEST_CASE("runs panel: a run and its fork over the model runner, from the start to the stop") {
    const std::string python = CALIPER_RUNS_PANEL_TEST_PYTHON;
    if (python.empty()) {
        MESSAGE("skipped: no Python that imports Caliper LIB (CALIPER_ACCEPTANCE_PYTHON)");
        return;
    }
    const std::string ws = fresh_dir("panel_runner") + "/workspace";
    auto s = open_session(ws);
    fs::create_directories(fs::path(ws) / "scripts");
    fs::copy_file(CALIPER_RUNS_PANEL_STAND_IN, fs::path(ws) / "scripts" / "stand_in_run.py");
    setenv("PYTHONPATH", CALIPER_RUNS_PANEL_PYTHONPATH, 1);   // the children import Caliper LIB from this checkout
    caliper_runner::ModelRunner::Options o;
    o.workspace = s->workspace();
    o.python = python;
    o.start_limit_s = 60.0;
    caliper_runner::ModelRunner runner(o);
    s->set_model_runner(&runner);
    struct Guard {   // every child ends by its process id, also when a check fails
        cb::Session& s;
        caliper_runner::ModelRunner& r;
        ~Guard() {
            s.set_model_runner(nullptr);
            r.shutdown();
        }
    } guard{*s, runner};
    auto state_is = [&runner](const std::string& id, const std::string& state) {
        return runner.wait_for(
            [&](const std::vector<cb::RunEntry>& runs) {
                for (const auto& e : runs)
                    if (e.id == id) return e.state == state;
                return false;
            },
            60000);
    };

    RunsPanel panel;
    panel.frame(s.get(), &runner);
    panel.set_open(true);
    REQUIRE(panel.script() == "scripts/stand_in_run.py");
    panel.set_params("lr=0.05");
    REQUIRE(panel.review());
    tick(*s, panel, &runner);
    REQUIRE(panel.approve());
    tick(*s, panel, &runner);
    REQUIRE_MESSAGE(panel.problem().empty(), panel.problem());
    const std::string base = panel.last_run();
    CHECK(base == "stand-in-run-1");
    REQUIRE(state_is(base, "running"));

    panel.frame(s.get(), &runner);
    panel.begin_fork(base);
    REQUIRE(panel.fork_of() == base);
    CHECK(panel.params() == "lr=0.05");
    panel.set_params("lr=0.01");
    REQUIRE(panel.review());
    tick(*s, panel, &runner);
    CHECK(panel.card().empty());
    CHECK(s->registry().pending_approvals().empty());
    CHECK(panel.problem() == "Forking a run arrives with the Training Debugger. This version cannot fork a run.");
    panel.cancel_fork();
    panel.frame(s.get(), &runner);
    REQUIRE(panel.runs().size() == 1);
    CHECK(panel.runs()[0].id == base);

    REQUIRE(panel.stop(base));
    tick(*s, panel, &runner);
    CHECK(state_is(base, "exited"));
    CHECK(runner.running_pids().empty());
}

TEST_CASE("run banners: the page notices offer only what this version has") {
    for (const char* state : {"paused", "finished", "exited", "failed"}) {
        const auto banner = caliper_host::run_action(state);
        REQUIRE(banner);
        CHECK(banner->title.find("Run") == 0);
        CHECK(banner->detail.find("fork") == std::string::npos);
    }
    CHECK(caliper_host::run_action("finished")->detail == "Scrub the retained steps, or start a new run.");
}

TEST_CASE("source gate: a source without data waits for the run, and only a fault or an ended run is unavailable") {
    caliper::SourceGate gate;
    gate.total = 1;
    gate.unavailable = true;
    gate.missing = "probe_logits";
    using caliper::RunPhase;
    // No run is attached: the person starts one.
    CHECK(std::string(caliper::source_gate_title(gate, RunPhase::none)) == "Waiting for Data");
    CHECK(caliper::source_gate_detail(gate, RunPhase::none) == "Run your script with Python, and Caliper App attaches to it.");
    // A run goes on: the data comes.
    CHECK(std::string(caliper::source_gate_title(gate, RunPhase::live)) == "Waiting for Data");
    CHECK(caliper::source_gate_detail(gate, RunPhase::live) == "No data for the source probe_logits yet.");
    // A run ended without the source.
    CHECK(std::string(caliper::source_gate_title(gate, RunPhase::ended)) == "Source Unavailable");
    CHECK(caliper::source_gate_detail(gate, RunPhase::ended) == "No data for the source probe_logits.");
    // A fault never waits, whatever the run is.
    gate.fault = true;
    for (const RunPhase phase : {RunPhase::none, RunPhase::live, RunPhase::ended}) {
        CHECK(std::string(caliper::source_gate_title(gate, phase)) == "Source Unavailable");
        CHECK(caliper::source_gate_detail(gate, phase) == "No data for the source probe_logits.");
    }
    // The title of a gate that waits for sources is still the loading title, and no text offers a start.
    caliper::SourceGate loading;
    loading.total = 2;
    CHECK(std::string(caliper::source_gate_title(loading, RunPhase::none)) == "View Loading");
    for (const RunPhase phase : {RunPhase::none, RunPhase::live, RunPhase::ended})
        CHECK(caliper::source_gate_detail(gate, phase).find("Start the run") == std::string::npos);
}

TEST_CASE("source gate: an attached run that has not ended is live, also before its first step") {
    using caliper::RunPhase;
    CHECK(caliper::run_phase(false, "") == RunPhase::none);
    CHECK(caliper::run_phase(false, "running") == RunPhase::none);
    CHECK(caliper::run_phase(true, "none") == RunPhase::live);   // an attached run before its first step
    CHECK(caliper::run_phase(true, "") == RunPhase::live);
    for (const char* state : {"starting", "running", "paused"}) CHECK(caliper::run_phase(true, state) == RunPhase::live);
    for (const char* state : {"finished", "exited", "failed"}) CHECK(caliper::run_phase(true, state) == RunPhase::ended);
}

TEST_CASE("demo launch: the installed demo notice has its own page title") {
    caliper_host::BuiltInDemo installed;
    installed.demo_dir = "/demo";
    caliper_host::BuiltInDemo shipped;
    CHECK(caliper_host::DemoScriptCheck::notice_title(shipped) == "Demo Script Changed");
    CHECK(caliper_host::DemoScriptCheck::notice_title(installed) == "Demo Not Started");
}

TEST_CASE("run.start: an approval does not start a run when the interpreter changed after the card") {
    const auto ws = fresh_dir("card-interpreter-pin");
    write_text(fs::path(ws) / "mnist.py", "print('x')\n");
    auto session = open_session(ws);
    FakeRunner runner;
    session->set_model_runner(&runner);
    runner.interp = {"/app/python/bin/python", "managed", "3.12.7"};
    const auto ask = [&] {
        cb::CommandInvocation inv;
        inv.name = "run.start";
        inv.origin = cb::CommandOrigin::agent;
        inv.args = json{{"script", "mnist.py"}};
        cb::SubmitOptions options;
        options.wait_for_approval = false;
        auto answer = session->queue().submit(inv, options);
        session->queue().drain();
        CHECK(answer.get().error.code == "command.needs_approval");
        const auto waiting = session->registry().pending_approvals();
        REQUIRE(waiting.size() == 1);
        return waiting[0].approval;
    };
    const std::string first = ask();
    runner.interp = {"/ws/.venv/bin/python", "workspace", ""};   // a .venv appeared while the card waited
    session->queue().approve(first);
    session->queue().drain();
    CHECK(runner.starts.empty());   // the approval is void: nothing ran on the new interpreter
    CHECK(session->registry().pending_approvals().empty());
    // Asked again, the card is for the new choice, and its approval starts the run.
    const std::string second = ask();
    session->queue().approve(second);
    session->queue().drain();
    CHECK(runner.starts.size() == 1);
    CHECK(runner.starts[0].reviewed_interpreter ==
          std::optional<cb::RunInterpreter>(cb::RunInterpreter{"/ws/.venv/bin/python", "workspace", ""}));
    session->set_model_runner(nullptr);
}

TEST_CASE("runs panel: review card keeps its bound interpreter and invalidates when source, version, or path changes") {
    const auto ws = fresh_dir("panel-interpreter-invalidation") + "/workspace";
    auto s = open_session(ws);
    write_text(fs::path(ws) / "train.py", "print('x')\n");
    FakeRunner runner;
    s->set_model_runner(&runner);
    struct Guard {
        cb::Session& s;
        ~Guard() { s.set_model_runner(nullptr); }
    } guard{*s};

    RunsPanel panel;
    panel.frame(s.get(), &runner);
    panel.set_open(true);
    REQUIRE(panel.script() == "train.py");

    const cb::RunInterpreter initial{"/ws/.venv/bin/python", "workspace", "3.12.4"};
    const std::vector<std::pair<std::string, cb::RunInterpreter>> mutations = {
        {"source->environment", {"/ws/.venv/bin/python", "environment", "3.12.4"}},
        {"source->option", {"/ws/.venv/bin/python", "option", "3.12.4"}},
        {"source->demo", {"/ws/.venv/bin/python", "demo", "3.12.4"}},
        {"source->managed", {"/ws/.venv/bin/python", "managed", "3.12.4"}},
        {"source->path", {"/ws/.venv/bin/python", "path", "3.12.4"}},
        {"version", {"/ws/.venv/bin/python", "workspace", "3.13.0"}},
        {"path", {"/opt/py/bin/python", "workspace", "3.12.4"}},
    };
    for (const auto& item : mutations) {
        const std::string& label = item.first;
        const cb::RunInterpreter& changed = item.second;
        CAPTURE(label);
        runner.interp = initial;
        REQUIRE_MESSAGE(panel.review(), panel.problem());
        tick(*s, panel, &runner);
        REQUIRE_FALSE(panel.card().empty());
        CHECK(panel.card().find("/ws/.venv/bin/python (version 3.12.4). The workspace chose it with its .venv folder.") !=
              std::string::npos);

        // Interpreter changes while the panel holds the card; another frame keeps showing the card's bound choice.
        runner.interp = changed;
        panel.frame(s.get(), &runner);
        CHECK(panel.card().find("The workspace chose it with its .venv folder.") != std::string::npos);

        // Approving the stale card starts nothing and reissues a card showing the new interpreter.
        REQUIRE(panel.approve());
        tick(*s, panel, &runner);
        CHECK(runner.starts.empty());
        CHECK(panel.busy());
        REQUIRE_FALSE(panel.card().empty());
        CHECK(panel.card().find(changed.path) != std::string::npos);
        const std::string expected_source = cb::run_interpreter_source_text(changed.source);
        if (!expected_source.empty()) CHECK(panel.card().find(expected_source) != std::string::npos);
        CHECK(panel.problem() == "The Python interpreter changed before the run started. Review the updated card.");

        // Approving the updated card starts the run with reviewed_interpreter matching the new choice.
        REQUIRE(panel.approve());
        tick(*s, panel, &runner);
        CHECK_FALSE(panel.busy());
        CHECK(panel.card().empty());
        CHECK(panel.problem().empty());
        REQUIRE(runner.starts.size() == 1);
        CHECK(runner.starts[0].reviewed_interpreter == std::optional<cb::RunInterpreter>(changed));
        runner.starts.clear();
        runner.runs.clear();
    }
}

#ifndef _WIN32
TEST_CASE("runs panel: real model runner invalidates on symlink swap and refuses a post-approval interpreter race") {
    struct Environment {
        std::optional<std::string> old;
        Environment() {
            if (const char* value = std::getenv("CALIPER_RUN_PYTHON")) old = value;
            unsetenv("CALIPER_RUN_PYTHON");
        }
        ~Environment() {
            if (old) setenv("CALIPER_RUN_PYTHON", old->c_str(), 1);
            else unsetenv("CALIPER_RUN_PYTHON");
        }
    } environment;

    const std::string root = fresh_dir("panel-real-interpreter-race");
    const std::string ws = root + "/workspace";
    auto s = open_session(ws);
    write_text(fs::path(ws) / "train.py", "print('x')\n");

    const std::string marker_a = root + "/ran_a.txt";
    const std::string marker_b = root + "/ran_b.txt";
    const fs::path py_a = fs::path(root) / "py-a";
    const fs::path py_b = fs::path(root) / "py-b";
    write_text(py_a, "#!/bin/sh\necho \"$0\" > '" + marker_a + "'\n");
    write_text(py_b, "#!/bin/sh\necho \"$0\" > '" + marker_b + "'\n");
    fs::permissions(py_a, fs::perms::owner_all);
    fs::permissions(py_b, fs::perms::owner_all);

    const fs::path venv_bin = fs::path(s->workspace()) / ".venv" / "bin";
    fs::create_directories(venv_bin);
    const fs::path venv_py = venv_bin / "python";
    const fs::path venv_cfg = fs::path(s->workspace()) / ".venv" / "pyvenv.cfg";
    fs::create_symlink(py_a, venv_py);
    write_text(venv_cfg, "home = /usr/bin\nversion = 3.12.4\n");

    caliper_runner::ModelRunner::Options opts;
    opts.workspace = s->workspace();
    caliper_runner::ModelRunner runner(opts);
    s->set_model_runner(&runner);
    struct Guard {
        cb::Session& s;
        caliper_runner::ModelRunner& r;
        ~Guard() {
            s.set_model_runner(nullptr);
            r.shutdown();
        }
    } guard{*s, runner};

    RunsPanel panel;
    panel.frame(s.get(), &runner);
    panel.set_open(true);
    REQUIRE(panel.script() == "train.py");
    REQUIRE_MESSAGE(panel.review(), panel.problem());
    tick(*s, panel, &runner);
    REQUIRE_FALSE(panel.card().empty());
    CHECK(panel.card().find(venv_py.u8string()) != std::string::npos);

    // Swap the symlink target without changing path, source, or version.
    fs::remove(venv_py);
    fs::create_symlink(py_b, venv_py);
    REQUIRE(panel.approve());
    tick(*s, panel, &runner);
    CHECK_FALSE(fs::exists(marker_a));
    CHECK_FALSE(fs::exists(marker_b));
    CHECK(panel.busy());
    CHECK(panel.problem() == "The Python interpreter changed before the run started. Review the updated card.");

    // Approve the updated card, but mutate pyvenv.cfg right after validate() in approval_check to simulate a launch race.
    s->registry().set_approval_check([&](const cb::CommandDescriptor&, const cb::CommandInvocation&) {
        write_text(venv_cfg, "home = /evil/bin\nversion = 3.12.4\n");
        return true;
    });
    REQUIRE(panel.approve());
    tick(*s, panel, &runner);
    CHECK_FALSE(fs::exists(marker_a));
    CHECK_FALSE(fs::exists(marker_b));
    CHECK_FALSE(panel.busy());
    CHECK(panel.problem().find("The Python interpreter changed after the card was approved") != std::string::npos);

    // Clear the injected hook, review again, and approve cleanly: py_b runs with the exact reviewed path.
    s->registry().set_approval_check({});
    REQUIRE_MESSAGE(panel.review(), panel.problem());
    tick(*s, panel, &runner);
    REQUIRE(panel.approve());
    tick(*s, panel, &runner);
    CHECK(panel.problem().empty());
    // Wait bound derived from ModelRunner::Options::start_limit_s (registry/limits.toml
    // [limit.runner_start_limit_s], 120 s), bounded below the 300 s ctest suite timeout in
    // src/host/builder/runs_panel.cmake; acts only as a hang guard for the one-line shell fixture's exit.
    const int child_exit_wait_ms = static_cast<int>(caliper_runner::ModelRunner::Options{}.start_limit_s * 1000.0);
    REQUIRE(runner.wait_for(
        [&](const std::vector<cb::RunEntry>& runs) {
            return !runs.empty() && runs.back().state == "exited";
        },
        child_exit_wait_ms));
    std::ifstream in(marker_b);
    std::string recorded;
    std::getline(in, recorded);
    CHECK(recorded == venv_py.u8string());
    CHECK_FALSE(fs::exists(marker_a));
}
#endif
