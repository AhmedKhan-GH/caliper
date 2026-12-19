// The browser's mirror of the app's session (blueprint_mirror.h), headless: the history answers the
// snapshot's cursor, kept steps, resources and kept values, and moves the browser's own cursor over the
// app's kept steps; the run control shows the app's run and refuses every request; the workspace
// pieces answer as the folder form does; the values take the app's values except the keys that the
// person changed in the browser; and a new blueprint or another instrument starts the mirror over.
#include "blueprint_runtime/blueprint_mirror.h"

#include "blueprint_test_data.h"

#include <caliper_builder/session/page_snapshot.h>

#include <doctest/doctest.h>

#include <limits>

using namespace caliper_host;
using namespace blueprint_test;
namespace cb = caliper_builder;

namespace {

const char* const kInstrument = R"toml(caliper_blueprint = 4
[[source]]
id = "m"
catalog = "table:run"
[[state]]
id = "digit"
type = "integer"
default = 0
min = 0.0
max = 9.0
[[state]]
id = "mode"
type = "text"
default = "a"
choices = ["a", "b"]
[[panel]]
id = "p"
primitive = "series"
bind = { y = "m.loss" }
)toml";

cb::PageSnapshot snapshot(const std::string& toml, std::int64_t latest) {
    cb::PageSnapshot s;
    s.instrument = "run42";
    s.open_in_app = true;
    s.blueprint_version = "b1";
    s.frame_version = "f" + std::to_string(latest);
    s.blueprint_text = blueprint::to_snapshot_text(parse(toml));
    cb::PageFrame f;
    f.catalog_revision = 3;
    auto d = std::make_shared<cb::PanelData>(data({column("y", "m.loss", {1.0, 0.5, 0.25})}, blueprint::Primitive::series));
    d->generation = 77;
    f.panels = {d};
    f.states = {{"digit", 4}, {"mode", "a"}};
    f.run = "run-1";
    f.cursor = {latest, 10, latest, true, false, 10.0};
    f.kept_steps = {10, 20, 30, 40, latest};
    cb::SnapshotResource r;
    r.kept.key = "bars/values";
    r.kept.versions = 2;
    cb::ResourceVersion v;
    v.step = 30;
    v.count = 1;
    v.stride = 4;
    v.serial = 9;
    v.bytes = std::make_shared<const std::vector<std::uint8_t>>(std::vector<std::uint8_t>{1, 2, 3, 4});
    r.at = v;
    f.resources = {r};
    f.kept_values = {{"loss", 30, f32("value", "loss", {}, {0.5f}).tensor}};
    cb::RunState rs;
    rs.attached = true;
    rs.control = true;
    rs.state = "paused";
    f.run_state = rs;
    f.progress = {{"state", "running"}};
    f.load_state = "paused";
    f.load_shaders = caliper::LoadUnits{2, 5};
    s.frame = std::move(f);
    return s;
}

blueprint::Reference state_ref(const std::string& id) {
    blueprint::Reference r;
    r.kind = blueprint::Reference::Kind::state;
    r.target = id;
    return r;
}

}  // namespace

TEST_CASE("mirror: the panels, history and run control answer from the snapshot") {
    BlueprintMirror m;
    const BlueprintMirror::Applied a = m.apply(snapshot(kInstrument, 50));
    REQUIRE(a.why.empty());
    CHECK(a.blueprint);
    CHECK(a.frame);
    REQUIRE(m.blueprint());
    CHECK(m.blueprint_version() == "b1");
    CHECK(m.frame_version() == "f50");
    const cb::PanelData d = m.panels().resolve(*m.blueprint(), "p");
    CHECK(d.error.ok());
    REQUIRE(d.slots.size() == 1);
    CHECK(d.slots[0].kind == SlotData::Kind::column);
    CHECK(m.panels().generation(*m.blueprint(), "p") == 77);
    // A panel that no frame gave waits.
    CHECK(m.panels().resolve(*m.blueprint(), "q").error.code == "resolve.waiting");

    cb::StepHistorySource& h = m.history();
    CHECK(h.run() == "run-1");
    CHECK(h.cursor().live);
    CHECK(h.cursor().step == 50);
    CHECK(h.kept_steps() == std::vector<std::int64_t>{10, 20, 30, 40, 50});
    CHECK(h.window("loss", 0, 100).empty());
    REQUIRE(h.resource_at("bars/values", std::numeric_limits<std::int64_t>::max()));
    CHECK(h.resource_at("bars/values", 30)->serial == 9);
    CHECK_FALSE(h.resource_at("bars/values", 29));
    CHECK(h.resource_versions("bars/values").size() == 1);
    CHECK(h.kept_resources().size() == 1);
    REQUIRE(h.at("loss", 40));
    CHECK(h.at("loss", 40)->first == 30);
    CHECK_FALSE(h.at("loss", 20));

    cb::RunControl& run = m.run();
    CHECK(run.state().state == "paused");
    // The run's controls cannot act from the browser, and say so as the page that this one replaces did.
    CHECK_FALSE(run.state().control);
    CHECK(run.state().why_not.find("only reads") != std::string::npos);
    CHECK(run.progress_state()["state"] == "running");
    CHECK(run.pause(cb::RunPauseOp::resume, 1).code == "command.not_available");
    CHECK(run.set_param("lr", 0.1).code == "command.not_available");
    CHECK(run.run_action("save").code == "command.not_available");
    // What the app page's loading surfaces read, for the page's own.
    CHECK(m.load_state() == "paused");
    REQUIRE(m.load_shaders());
    CHECK(m.load_shaders()->total == 5);
}

TEST_CASE("mirror: playback ends at the live edge while the app cursor stays held") {
    BlueprintMirror m;
    cb::PageSnapshot initial = snapshot(kInstrument, 50);
    initial.frame->cursor.live = false;
    initial.frame->cursor.step = 20;
    REQUIRE(m.apply(std::move(initial)).why.empty());
    cb::StepHistorySource& h = m.history();
    CHECK_FALSE(m.page_step());
    CHECK_FALSE(m.page_live());
    CHECK_FALSE(h.cursor().live);
    CHECK(h.cursor().step == 20);
    cb::CursorState want = h.cursor();
    want.live = false;
    want.step = 26;
    CHECK(h.set_cursor(want).step == 30);   // the nearest kept step
    CHECK(m.page_step() == std::optional<std::int64_t>(30));
    CHECK(h.step_cursor(-2).step == 10);
    CHECK(h.step_cursor(-1).step == 10);
    // Playback advances at the requested speed and goes live at the newest step.
    want = h.cursor();
    want.playing = true;
    want.speed = 100.0;
    h.set_cursor(want);
    h.tick(0.2);
    CHECK(h.cursor().step == 30);
    h.tick(1.0);
    CHECK(h.cursor().live);
    CHECK(h.cursor().step == 50);
    CHECK_FALSE(m.page_step());
    CHECK(m.page_live());
    // The app can stay held as the page cursor follows the newer publication.
    cb::PageSnapshot newest = snapshot(kInstrument, 60);
    newest.frame->cursor.live = false;
    newest.frame->cursor.step = 20;
    newest.frame->page_live = true;
    REQUIRE(m.apply(std::move(newest)).why.empty());
    CHECK_FALSE(m.panels().frame_held());
    CHECK(h.cursor().step == 60);
    want = h.cursor();
    want.live = false;
    want.step = 20;
    h.set_cursor(want);
    REQUIRE(m.apply(snapshot(kInstrument, 70)).why.empty());
    CHECK(h.cursor().step == 20);
    CHECK(h.cursor().latest == 70);
    want.live = true;
    CHECK(h.set_cursor(want).step == 70);
}

TEST_CASE("mirror: the displayed cursor and its resources wait for the requested snapshot") {
    BlueprintMirror m;
    cb::PageSnapshot initial = snapshot(kInstrument, 50);
    initial.frame->cursor.live = false;
    initial.frame->cursor.step = 20;
    initial.frame->resources.front().at->step = 20;
    REQUIRE(m.apply(std::move(initial)).frame);
    cb::StepHistorySource& h = m.history();
    CHECK_FALSE(m.panels().frame_held());

    cb::CursorState wanted = h.cursor();
    wanted.live = false;
    wanted.step = 50;
    CHECK(h.set_cursor(wanted).step == 50);
    CHECK(m.panels().frame_held());
    wanted.step = 40;
    CHECK(h.set_cursor(wanted).step == 40);
    CHECK(m.page_step() == std::optional<std::int64_t>(40));
    CHECK(m.panels().frame_held());
    CHECK_FALSE(h.frame_cursor().live);
    CHECK(h.frame_cursor().step == 20);
    const auto previous = h.resource_at("bars/values", h.frame_cursor().step);
    REQUIRE(previous);
    CHECK(previous->step == 20);

    cb::PageSnapshot held = snapshot(kInstrument, 50);
    held.blueprint_text.reset();
    held.frame_version = "held40";
    held.frame->cursor.live = false;
    held.frame->cursor.step = 20;
    held.frame->page_step = 40;
    REQUIRE(m.apply(std::move(held)).frame);
    CHECK_FALSE(m.panels().frame_held());
    CHECK_FALSE(h.frame_cursor().live);
    CHECK(h.frame_cursor().step == 40);
    const auto sparse = h.resource_at("bars/values", h.frame_cursor().step);
    REQUIRE(sparse);
    CHECK(sparse->step == 30);

    wanted = h.cursor();
    wanted.live = true;
    CHECK(h.set_cursor(wanted).live);
    CHECK_FALSE(m.page_step());
    CHECK(m.page_live());
    CHECK(m.panels().frame_held());
    CHECK(h.frame_cursor().step == 40);

    cb::PageSnapshot follow = snapshot(kInstrument, 60);
    follow.blueprint_text.reset();
    follow.frame->cursor.live = false;
    follow.frame->cursor.step = 20;
    REQUIRE(m.apply(follow).frame);
    CHECK(m.panels().frame_held());
    CHECK_FALSE(h.frame_cursor().live);
    CHECK(h.frame_cursor().step == 20);
    CHECK(h.cursor().live);
    CHECK(h.cursor().step == 60);

    follow.frame_version = "live60";
    follow.frame->page_live = true;
    follow.frame->resources.front().at->step = 60;
    REQUIRE(m.apply(std::move(follow)).frame);
    CHECK_FALSE(m.panels().frame_held());
    CHECK(h.frame_cursor().live);
    CHECK_FALSE(h.frame_cursor().playing);
    CHECK(h.frame_cursor().step == 60);
    const auto latest = h.resource_at("bars/values", h.frame_cursor().step);
    REQUIRE(latest);
    CHECK(latest->step == 60);

    cb::PageSnapshot restarted = snapshot(kInstrument, 50);
    restarted.blueprint_text.reset();
    restarted.frame->cursor.live = false;
    restarted.frame->cursor.step = 10;
    restarted.frame->page_live = true;
    REQUIRE(m.apply(restarted).frame);
    CHECK_FALSE(m.page_live());
    CHECK_FALSE(h.cursor().live);
    CHECK(h.cursor().step == 10);
    CHECK(m.panels().frame_held());

    restarted.frame_version = "restart50-follow";
    restarted.frame->page_live = false;
    restarted.frame->resources.front().at.reset();
    REQUIRE(m.apply(std::move(restarted)).frame);
    CHECK_FALSE(m.panels().frame_held());
    CHECK(h.frame_cursor().step == 10);
}

TEST_CASE("mirror: a value that the person changes in the browser keeps over later snapshots") {
    BlueprintMirror m;
    REQUIRE(m.apply(snapshot(kInstrument, 50)).why.empty());
    const blueprint::Reference digit = state_ref("digit");
    const blueprint::Reference mode = state_ref("mode");
    CHECK(m.values().value(digit) == 4);
    // The runtime writes the person's change into the mirror, as a piece or a control does.
    REQUIRE(m.values().set_state("digit", 7, "p", cb::CommandOrigin::ui, nullptr).ok());
    cb::PageSnapshot next = snapshot(kInstrument, 60);
    next.frame->states = {{"digit", 5}, {"mode", "b"}};
    next.blueprint_text.reset();
    REQUIRE(m.apply(std::move(next)).why.empty());
    CHECK(m.values().value(digit) == 7);    // the browser's own
    CHECK(m.values().value(mode) == "b");   // the app's
    CHECK(m.local_keys().count({cb::InputKey::Kind::state, "digit"}) == 1);
    CHECK(m.local_keys().count({cb::InputKey::Kind::state, "mode"}) == 0);
    // A pick in the browser keeps too.
    cb::PickFields pick;
    pick.entity = "p";
    pick.index = 2;
    m.values().record_pick("p", pick, cb::CommandOrigin::ui, nullptr);
    cb::PageSnapshot third = snapshot(kInstrument, 70);
    third.blueprint_text.reset();
    REQUIRE(m.apply(std::move(third)).why.empty());
    REQUIRE(m.values().last_pick("p"));
    CHECK(m.values().last_pick("p")->index == std::optional<std::int64_t>(2));
    // Another blueprint starts the mirror over: the app's values again.
    cb::PageSnapshot other = snapshot(std::string(kInstrument) + "[instrument]\ntitle = \"Other\"\n", 80);
    other.blueprint_version = "b2";
    const BlueprintMirror::Applied a = m.apply(std::move(other));
    CHECK(a.blueprint);
    CHECK(m.local_keys().empty());
    CHECK(m.values().value(digit) == 4);
    CHECK_FALSE(m.values().last_pick("p"));
}

TEST_CASE("mirror: the pieces that the blueprint pins answer as the folder form, and another instrument clears all") {
    BlueprintMirror m;
    cb::PageSnapshot s = snapshot(kInstrument, 50);
    s.pieces = {{"broken", 1, "", {}, cb::Error("piece.bad_manifest", "The piece's folder has no piece.toml.", "")}};
    s.frame->notices["p"] = {"run.start", cb::Error("run.busy", "A run is active.", "")};
    REQUIRE(m.apply(std::move(s)).why.empty());
    CHECK(m.pieces().find("broken", 1).error.code == "piece.bad_manifest");
    CHECK(m.pieces().find("absent", 1).error.code == "piece.not_found");

    auto replaced = snapshot(kInstrument, 50);
    replaced.blueprint_version = "b2";
    replaced.frame.reset();
    replaced.pieces = {{"broken", 1, "", {}, cb::Error("piece.hash_mismatch", "The files changed.", "")}};
    const auto change = m.apply(std::move(replaced));
    REQUIRE(change.why.empty());
    CHECK_FALSE(change.blueprint);
    CHECK(change.reload_pieces);
    CHECK_FALSE(change.frame);
    CHECK(m.notices().at("p").error.code == "run.busy");
    CHECK(m.pieces().find("broken", 1).error.code == "piece.hash_mismatch");

    cb::PageSnapshot gone;
    gone.instrument = "run42";
    gone.open_in_app = false;
    const BlueprintMirror::Applied a = m.apply(std::move(gone));
    CHECK(a.blueprint);
    CHECK_FALSE(m.blueprint());
    CHECK_FALSE(m.open_in_app());
    CHECK(m.frame_version().empty());
    CHECK(m.notices().empty());
    CHECK(m.pieces().find("broken", 1).error.code == "piece.not_found");
    // A frame without its blueprint is refused.
    cb::PageSnapshot frame_only = snapshot(kInstrument, 60);
    frame_only.blueprint_text.reset();
    CHECK_FALSE(m.apply(std::move(frame_only)).why.empty());
}

TEST_CASE("mirror: the saved copy drops app values even when it uses the same blueprint") {
    BlueprintMirror m;
    auto live = snapshot(kInstrument, 50);
    live.frame->states["mode"] = "b";
    REQUIRE(m.apply(std::move(live)).why.empty());
    REQUIRE(m.values().value(state_ref("digit")) == 4);
    REQUIRE(m.values().value(state_ref("mode")) == "b");
    cb::PickFields pick;
    pick.index = 2;
    m.values().record_pick("p", pick, cb::CommandOrigin::ui, nullptr);
    REQUIRE(m.values().last_pick("p"));

    cb::PageSnapshot saved;
    saved.instrument = "run42";
    saved.blueprint_version = m.blueprint_version();
    saved.frame_version = "saved";
    saved.frame.emplace();
    saved.frame->panels = snapshot(kInstrument, 50).frame->panels;
    REQUIRE(m.apply(std::move(saved)).why.empty());
    CHECK(m.values().value(state_ref("digit")) == 0);
    CHECK(m.values().value(state_ref("mode")) == "a");
    CHECK_FALSE(m.values().last_pick("p"));
    CHECK(m.history().run().empty());
    CHECK(m.history().kept_steps().empty());
    CHECK(m.local_keys().empty());

    REQUIRE(m.values().set_state("digit", 7, "p", cb::CommandOrigin::ui, nullptr).ok());
    auto reopened = snapshot(kInstrument, 60);
    reopened.blueprint_text.reset();
    REQUIRE(m.apply(std::move(reopened)).why.empty());
    CHECK(m.values().value(state_ref("digit")) == 4);
}

TEST_CASE("mirror: an unchanged saved instrument keeps its blueprint and frame") {
    BlueprintMirror m;
    cb::PageSnapshot saved = snapshot(kInstrument, 50);
    saved.open_in_app = false;
    cb::PageFrame saved_frame;
    saved_frame.catalog_revision = saved.frame->catalog_revision;
    saved_frame.panels = std::move(saved.frame->panels);
    saved.frame = std::move(saved_frame);

    cb::PageSnapshot unchanged;
    unchanged.instrument = saved.instrument;
    unchanged.blueprint_version = saved.blueprint_version;
    unchanged.frame_version = saved.frame_version;
    REQUIRE(m.apply(std::move(saved)).why.empty());

    const BlueprintMirror::Applied same = m.apply(std::move(unchanged));
    REQUIRE(same.why.empty());
    CHECK_FALSE(same.blueprint);
    CHECK_FALSE(same.frame);
    CHECK_FALSE(m.open_in_app());
    CHECK(m.blueprint_version() == "b1");
    CHECK(m.frame_version() == "f50");
    REQUIRE(m.blueprint());
    CHECK(m.panels().generation(*m.blueprint(), "p") == 77);

    const BlueprintMirror::Applied gone = m.apply(cb::PageSnapshot{});
    REQUIRE(gone.why.empty());
    CHECK(gone.blueprint);
    CHECK_FALSE(m.blueprint());
    CHECK(m.blueprint_version().empty());
    CHECK(m.frame_version().empty());
}

TEST_CASE("mirror: a new retained evaluation refreshes the prepared panels at the same held step") {
    auto first = snapshot(R"toml(caliper_blueprint = 4
[[source]]
id = "input"
catalog = "live:eval.single.input"
history = 8
[[source]]
id = "activation"
catalog = "live:eval.single.conv1.act"
history = 8
[[panel]]
id = "ink"
primitive = "ui"
bind = { ink = "input" }
[[panel]]
id = "layer"
primitive = "ui"
bind = { activation = "activation" }
)toml", 4);
    first.frame->workspace_generation = "workspace-a";
    first.frame->cursor = {4, 4, 4, false, false, 1.0};
    first.frame->kept_steps = {4};
    const auto evaluation = [](const char* panel, const char* slot, const char* binding, char id, float value) {
        auto tensor = f32(slot, binding, {1}, {value});
        tensor.evaluation_id = std::string(32, id);
        tensor.parent_evaluation = std::string(32, 'a');
        tensor.step = 4;
        auto record = std::make_shared<cb::PanelData>(data({tensor}, blueprint::Primitive::ui, panel));
        record->generation = 77;
        return record;
    };
    first.frame->panels = {evaluation("ink", "ink", "input", 'c', 3),
                           evaluation("layer", "activation", "activation", 'c', 4)};
    BlueprintMirror mirror;
    REQUIRE(mirror.apply(first).frame);
    REQUIRE(mirror.blueprint());
    auto held = mirror.history().cursor();
    REQUIRE(mirror.history().set_cursor(held).step == 4);
    BlueprintTextures textures;
    BlueprintRuntime runtime(textures);
    runtime.set_blueprint(*mirror.blueprint());
    runtime.set_source(&mirror.panels());
    runtime.set_instrument_state(&mirror.values(), &mirror.history());
    const auto prepared = [&](const char* panel, const char* slot) -> const PreparedUiRawSource& {
        const auto* view = runtime.prepared(panel);
        REQUIRE(view);
        REQUIRE(view->ui.raw_sources.count(slot));
        return view->ui.raw_sources.at(slot);
    };
    runtime.update();
    CHECK(prepared("ink", "ink").tensor.element(0) == 3);
    CHECK(prepared("layer", "activation").tensor.element(0) == 4);
    const auto revision = mirror.panels().revision();

    auto next = first;
    next.blueprint_text.reset();
    next.frame_version = "evaluation-d";
    next.frame->page_step = 4;
    next.frame->panels = {evaluation("ink", "ink", "input", 'd', 5),
                          evaluation("layer", "activation", "activation", 'd', 6)};
    REQUIRE(mirror.apply(next).frame);
    CHECK(mirror.panels().revision() == revision);
    CHECK(mirror.page_step() == 4);
    CHECK(mirror.history().frame_cursor().step == 4);
    CHECK(mirror.workspace_generation() == "workspace-a");
    runtime.update();
    CHECK(prepared("ink", "ink").tensor.element(0) == 5);
    CHECK(prepared("layer", "activation").tensor.element(0) == 6);

    const auto serial = prepared("ink", "ink").serial;
    next.frame_version = "same-evaluation-d";
    REQUIRE(mirror.apply(next).frame);
    runtime.update();
    CHECK(prepared("ink", "ink").serial == serial);
}

TEST_CASE("mirror: the app's runtime keeps the refusals behind its notices, which page.snapshot carries") {
    BlueprintTextures textures;
    BlueprintRuntime rt(textures);
    const std::uint64_t gen = rt.blueprint_generation();
    rt.note_command_result("p", "run.eval",
                           cb::CommandResult::failure("", cb::Error("run.not_attached", "No script is attached.", "")), gen);
    auto refusals = rt.command_refusals();
    REQUIRE(refusals.count("p") == 1);
    CHECK(refusals.at("p").first == "run.eval");
    CHECK(refusals.at("p").second.code == "run.not_attached");
    CHECK(refusals.at("p").second.message == "No script is attached.");
    // A request that waits for approval changes nothing; a later success clears the refusal.
    rt.note_command_result("p", "run.eval", cb::CommandResult::failure("", cb::Error("command.needs_approval", "", "")), gen);
    CHECK(rt.command_refusals().count("p") == 1);
    rt.note_command_result("p", "run.eval", cb::CommandResult::success("", json::object()), gen);
    CHECK(rt.command_refusals().empty());
}

TEST_CASE("mirror: a same-run tab keeps the hold and a different workspace clears it after a complete frame") {
    BlueprintMirror m;
    auto first = snapshot(kInstrument, 50);
    first.frame->workspace_generation = "workspace-a";
    REQUIRE(m.apply(std::move(first)).frame);
    auto wanted = m.history().cursor();
    wanted.live = false;
    wanted.step = 20;
    CHECK(m.history().set_cursor(wanted).step == 20);

    auto tab = snapshot(kInstrument, 60);
    tab.instrument = "second-tab";
    tab.blueprint_text.reset();
    tab.frame->workspace_generation = "workspace-a";
    tab.frame->cursor.first = 30;
    tab.frame->kept_steps = {30, 40, 60};
    tab.frame->page_step = 30;
    auto cold_tab = tab;
    cold_tab.frame_version = "cold";
    cold_tab.frame->cursor.first = cold_tab.frame->cursor.latest;
    cold_tab.frame->kept_steps.clear();
    cold_tab.frame->page_step = 20;
    REQUIRE(m.apply(cold_tab).frame);
    CHECK(m.page_step() == 20);
    CHECK(m.history().frame_cursor().step == 20);

    const auto applied_tab = m.apply(tab);
    CHECK(applied_tab.frame);
    CHECK_FALSE(applied_tab.scope);
    CHECK(m.page_step() == 30);
    CHECK(m.history().frame_cursor().step == 30);

    REQUIRE(m.values().set_state("digit", 7, "p", cb::CommandOrigin::ui, nullptr).ok());
    auto next = snapshot(kInstrument, 70);
    next.instrument = tab.instrument;
    next.frame->workspace_generation = "workspace-b";
    next.frame->page_step = 30;
    next.frame->progress = nullptr;
    const auto needs_retake = m.apply(next);
    CHECK(needs_retake.pending);
    CHECK(needs_retake.drop_override);
    CHECK(m.workspace_generation() == "workspace-a");
    CHECK(m.page_step() == 30);

    next.frame->page_step.reset();
    auto partial = next;
    partial.frame->panels.clear();
    CHECK(m.apply(std::move(partial)).pending);
    CHECK(m.workspace_generation() == "workspace-a");
    CHECK(m.values().value(state_ref("digit")) == 7);

    auto source_wait = next;
    auto panel = std::make_shared<cb::PanelData>(*next.frame->panels.front());
    panel->sources = {{"m.loss", "y", caliper::SourceState::pending}};
    source_wait.frame->panels = {panel};
    CHECK(m.apply(source_wait).pending);
    CHECK(m.workspace_generation() == "workspace-a");
    CHECK(m.values().value(state_ref("digit")) == 7);
    const auto explicit_unavailable = [&] {
        auto unavailable = source_wait;
        auto record = std::make_shared<cb::PanelData>(*panel);
        record->sources.front().state = caliper::SourceState::unavailable;
        unavailable.frame->panels = {record};
        return unavailable;
    }();
    CHECK(m.apply(explicit_unavailable, true).stage_workspace);
    auto terminal = source_wait;
    terminal.frame->load_state = "failed";
    CHECK(m.apply(terminal, true).stage_workspace);
    CHECK(m.apply(next, true).stage_workspace);
    CHECK(m.values().value(state_ref("digit")) == 7);

    const auto applied_workspace = m.apply(std::move(next));
    CHECK(applied_workspace.frame);
    CHECK(applied_workspace.scope);
    CHECK(m.instrument() == tab.instrument);
    CHECK(m.history().run() == tab.frame->run);
    CHECK(m.workspace_generation() == "workspace-b");
    CHECK_FALSE(m.page_step());
    CHECK(m.values().value(state_ref("digit")) == 4);
    CHECK(m.run().progress_state().is_null());
}
