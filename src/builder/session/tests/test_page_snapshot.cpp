// Tests of page.snapshot (page_snapshot.h), the snapshot of the session that Caliper Web's instrument
// page draws from: every part reads back to the same values, the command gives the open instrument's
// blueprint part and frame part, leaves out a part whose version the page has, reads at the page's own
// held cursor, and reads a saved instrument that is not open as panel.data does, with nothing beyond it.
#include <caliper_builder/programs/pieces.h>
#include <caliper_builder/session/page_snapshot.h>
#include <caliper_builder/session/panel_data.h>
#include <caliper_builder/session/panel_snapshot.h>
#include <caliper_builder/session/piece_commands.h>
#include <caliper_builder/session/session.h>

#include <doctest/doctest.h>

#include <cstring>
#include <initializer_list>
#include <limits>

#include "helpers.h"
#include "parquet_writer.h"

using namespace caliper_builder;
using namespace session_test;
using nlohmann::json;

namespace {

const char* const kInstrument = R"toml(caliper_blueprint = 4
[instrument]
title = "Run 42"
[[source]]
id = "metrics"
catalog = "table:run42_metrics"
[[state]]
id = "level"
type = "number"
default = 0.5
min = 0.0
max = 1.0
[[panel]]
id = "curves"
primitive = "series"
title = "Loss and accuracy"
bind = { x = "metrics.step", y = ["metrics.loss", "metrics.accuracy"] }
[[panel]]
id = "rows"
primitive = "table"
bind = { rows = "metrics" }
)toml";

struct Fixture {
    std::string ws;
    std::unique_ptr<Session> s;
    explicit Fixture(const std::string& name) {
        ws = fresh_dir(name) + "/workspace";
        write_parquet(ws + "/data/run42_metrics.parquet",
                      "SELECT range AS step, 1.0 / CAST(range + 1 AS DOUBLE) AS loss, "
                      "CAST(range AS DOUBLE) / 10 AS accuracy FROM range(10)");
        s = open_session(ws);
        ok(*s, "data.import", {{"paths", {"data/run42_metrics.parquet"}}});
        ok(*s, "blueprint.new");
        ok(*s, "blueprint.set_text", {{"text", kInstrument}});
        ok(*s, "instrument.save", {{"id", "run42"}});
    }
    void add_points_programs(std::initializer_list<const char*> ids) {
        blueprint::ParseResult parsed = blueprint::parse_toml(kInstrument);
        REQUIRE(parsed.ok());
        blueprint::Panel world;
        world.id = "world";
        world.primitive = blueprint::Primitive::scene;
        parsed.blueprint.panels.push_back(std::move(world));

        const blueprint::Piece* points = PieceLibrary::builtin().find("points", 1);
        REQUIRE(points);
        for (const char* id : ids) {
            blueprint::Program program;
            program.id = id;
            program.panel = "world";
            program.piece = blueprint::PieceRef{points->name, points->version, points->hash, blueprint::PieceFrom::library};
            program.bind = {{"positions", "live:emb.act"}, {"values", "live:emb.val"}};
            parsed.blueprint.programs.push_back(std::move(program));
        }
        ok(*s, "blueprint.set_text", {{"text", blueprint::to_toml(parsed.blueprint)}});
    }
    PageSnapshot snapshot(json args) {
        const json r = ok(*s, "page.snapshot", std::move(args));
        PageSnapshotDecode d = page_snapshot_from_json(json::parse(r.dump()));
        REQUIRE_MESSAGE(d.ok(), d.why);
        return std::move(d.snapshot);
    }
};

TensorData f32_tensor(std::vector<std::int64_t> shape, const std::vector<float>& v) {
    std::vector<std::uint8_t> bytes(v.size() * 4);
    std::memcpy(bytes.data(), v.data(), bytes.size());
    TensorResult r = TensorData::from_bytes(DType::f32, std::move(shape), std::move(bytes));
    REQUIRE(r.error.ok());
    return r.tensor;
}

}  // namespace

TEST_CASE("page snapshot: UI audio keeps its description and leaves samples on the audio route") {
    TensorData clip = f32_tensor({2, 1}, {0.25f, -0.5f});
    clip.set_sample_rate_hz(16000);
    SlotData speech;
    speech.slot = "speech";
    speech.source = "live:voice";
    speech.step = 7;
    speech.snapshot_step = 8;
    speech.generation = 19;
    speech.tensor = clip;
    SlotData values;
    values.slot = "values";
    values.tensor = f32_tensor({2}, {1.25f, -2.0f});
    PanelData panel;
    panel.panel = "player";
    panel.primitive = blueprint::Primitive::ui;
    panel.slots = {speech, values};
    panel.sources = {{"live:voice", "speech", caliper::SourceState::ready, 7}};
    PageSnapshot snapshot;
    PageFrame& f = snapshot.frame.emplace();
    f.panels = {std::make_shared<const PanelData>(panel)};
    f.kept_values = {{"live:voice", 7, clip}, {"live:value", 7, values.tensor}};

    const json encoded = page_snapshot_json(snapshot);
    const auto& encoded_panel = encoded.at("frame").at("panels").at(0);
    CHECK_FALSE(encoded_panel.at("slots").at(0).contains("tensor"));
    CHECK(encoded.at("frame").at("kept_values").size() == 1);
    const auto& audio = encoded_panel.at("audio_sources").at("speech");
    CHECK(audio.at("source") == "live:voice");
    CHECK(audio.at("slot") == "speech");
    CHECK(audio.at("sample_rate") == 16000);
    CHECK(audio.at("channels") == 1);
    CHECK(audio.at("frames") == 2);
    CHECK(audio.at("duration_s").get<double>() == doctest::Approx(2.0 / 16000));
    CHECK(audio.at("step") == 7);
    CHECK(audio.at("generation") == 19);

    const auto decoded = page_snapshot_from_json(json::parse(encoded.dump()));
    REQUIRE_MESSAGE(decoded.ok(), decoded.why);
    REQUIRE(decoded.snapshot.frame);
    const PageFrame& frame = *decoded.snapshot.frame;
    REQUIRE(frame.audio_sources.count("player") == 1);
    REQUIRE(frame.audio_sources.at("player").count("speech") == 1);
    CHECK(panel_audio_source_json(frame.audio_sources.at("player").at("speech")) == audio);
    CHECK_FALSE(frame.panels.at(0)->slots.at(0).tensor.valid());
    CHECK(frame.panels.at(0)->sources.at(0).state == caliper::SourceState::ready);
    CHECK(frame.panels.at(0)->slots.at(1).tensor.element(0) == 1.25);
    CHECK(frame.kept_values.at(0).source == "live:value");
    CHECK(page_snapshot_json(decoded.snapshot) == encoded);
}

TEST_CASE("page snapshot: every part of a snapshot reads back to the same values") {
    PageSnapshot s;
    s.instrument = "run42";
    s.open_in_app = true;
    s.blueprint_version = "0123456789abcdef";
    s.frame_version = "fedcba9876543210";
    s.blueprint_text = "{\"caliper_blueprint\":4}";
    s.pieces = {{"glow", 2, "name = \"glow\"\nversion = 2\n", {{"draw.wgsl", "// draw\n"}, {"ui.luau", "-- ui\n"}}, {}},
                {"gone", 1, "", {}, Error("piece.not_found", "The workspace has no piece gone version 1.", "")}};
    PageFrame f;
    f.catalog_revision = 41;
    PanelData p;
    p.panel = "curves";
    p.primitive = blueprint::Primitive::series;
    SlotData y;
    y.slot = "y";
    y.tensor = f32_tensor({3}, {1.0f, 2.0f, 3.0f});
    p.slots = {y};
    f.panels = {std::make_shared<const PanelData>(p)};
    f.states = {{"level", 0.25}, {"label", "a"}};
    f.controls = {{"gain", 3}};
    PickFields pick;
    pick.entity = "net/points";
    pick.index = 7;
    pick.position = std::array<double, 3>{1.5, -2.0, 0.0};
    pick.value = 0.125;
    pick.program = "digit_bars";
    pick.item = 3;
    pick.program_fields = {{"digit", 3.0}, {"accuracy", 0.75}};
    pick.tensor_index = std::array<std::int64_t, 4>{3, -1, -1, -1};
    f.picks = {{"digits", pick}};
    f.run = "run-7";
    f.cursor = {40, 0, 90, false, true, 25.0};
    f.page_step = 30;
    // Two even runs and a lone step.
    f.kept_steps = {0, 10, 20, 30, 35, 40, 45, 1000};
    SnapshotResource r;
    r.kept = {"digit_bars/bars", 0, 40, 5, 256, 10, 4096, {{"value", "f32", 0}, {"label", "u32", 4}}};
    ResourceVersion v;
    v.step = 30;
    v.count = 2;
    v.stride = 8;
    v.elements = 4;
    v.serial = 12;
    v.bytes = std::make_shared<const std::vector<std::uint8_t>>(std::vector<std::uint8_t>{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16});
    r.at = v;
    f.resources = {r, SnapshotResource{{"probe/img", 0, 0, 0, 1, 0, 0, {}}, std::nullopt}};
    f.kept_values = {{"loss", 30, f32_tensor({}, {0.5f})}};
    RunState rs;
    rs.attached = true;
    rs.script = "train.py";
    rs.control = false;
    rs.why_not = "The stream takes no control.";
    rs.state = "paused";
    rs.step = 40;
    RunParam lr;
    lr.name = "lr";
    lr.type = "number";
    lr.value = 0.01;
    lr.pending = 0.02;
    lr.min = 0.0;
    lr.max = 1.0;
    lr.log = true;
    lr.help = "Learning rate";
    RunParam mode;
    mode.name = "mode";
    mode.type = "choice";
    mode.value = "a";
    mode.choices = {"a", "b"};
    rs.params = {lr, mode};
    rs.actions = {{"save", "Save a checkpoint", false, true}};
    f.run_state = rs;
    f.progress = {{"state", "running"}, {"label", "Training"}, {"done", 3}, {"total", 10}};
    f.load_state = "paused";
    f.load_shaders = caliper::LoadUnits{1, 3};
    f.notices = {{"digits", {"run.eval", Error("run.not_attached", "No script is attached.", "run")}}};
    s.frame = f;

    json encoded = page_snapshot_json(s);
    CHECK_FALSE(encoded["frame"]["run_state"].contains("script"));
    CHECK_FALSE(encoded["frame"]["run_state"].contains("why_not"));
    // A response from an older host can still contain these fields.
    encoded["frame"]["run_state"]["script"] = rs.script;
    encoded["frame"]["run_state"]["why_not"] = rs.why_not;
    const PageSnapshotDecode d = page_snapshot_from_json(json::parse(encoded.dump()));
    REQUIRE_MESSAGE(d.ok(), d.why);
    const PageSnapshot& b = d.snapshot;
    CHECK(b.instrument == s.instrument);
    CHECK(b.open_in_app);
    CHECK(b.blueprint_version == s.blueprint_version);
    CHECK(b.frame_version == s.frame_version);
    CHECK(b.blueprint_text == s.blueprint_text);
    REQUIRE(b.pieces.size() == 2);
    CHECK(b.pieces[0].files == s.pieces[0].files);
    CHECK(b.pieces[0].manifest == s.pieces[0].manifest);
    CHECK(b.pieces[0].error.ok());
    CHECK(b.pieces[1].error.code == "piece.not_found");
    REQUIRE(b.frame);
    const PageFrame& g = *b.frame;
    CHECK(g.catalog_revision == 41);
    REQUIRE(g.panels.size() == 1);
    CHECK(g.panels[0]->slots[0].tensor.element(2) == 3.0);
    CHECK(g.states == f.states);
    CHECK(g.controls == f.controls);
    REQUIRE(g.picks.count("digits") == 1);
    CHECK(pick_snapshot_json(g.picks.at("digits")) == pick_snapshot_json(pick));
    CHECK(g.picks.at("digits").program_fields == pick.program_fields);
    CHECK(g.run == "run-7");
    CHECK(g.cursor.step == 40);
    CHECK(g.cursor.latest == 90);
    CHECK_FALSE(g.cursor.live);
    CHECK(g.cursor.playing);
    CHECK(g.cursor.speed == 25.0);
    CHECK(g.page_step == std::optional<std::int64_t>(30));
    CHECK(g.kept_steps == f.kept_steps);
    REQUIRE(g.resources.size() == 2);
    CHECK(g.resources[0].kept.key == "digit_bars/bars");
    CHECK(g.resources[0].kept.fields.size() == 2);
    CHECK(g.resources[0].kept.fields[1].offset == 4);
    REQUIRE(g.resources[0].at);
    CHECK(g.resources[0].at->elements == std::optional<std::uint32_t>(4));
    CHECK(g.resources[0].at->serial == 12);
    CHECK(*g.resources[0].at->bytes == *v.bytes);
    CHECK_FALSE(g.resources[1].at);
    REQUIRE(g.kept_values.size() == 1);
    CHECK(g.kept_values[0].value.element(0) == 0.5);
    REQUIRE(g.run_state);
    CHECK(run_state_snapshot_json(*g.run_state) == run_state_snapshot_json(rs));
    CHECK(g.run_state->params[0].min == std::optional<double>(0.0));
    CHECK(g.run_state->script.empty());
    CHECK(g.run_state->why_not.empty());
    CHECK(g.progress == f.progress);
    CHECK(g.load_state == "paused");
    REQUIRE(g.load_shaders);
    CHECK(g.load_shaders->done == 1);
    CHECK(g.load_shaders->total == 3);
    REQUIRE(g.notices.count("digits") == 1);
    CHECK(g.notices.at("digits").command == "run.eval");
    CHECK(g.notices.at("digits").error.code == "run.not_attached");
    CHECK(g.notices.at("digits").error.where == "run");
}

TEST_CASE("page.snapshot gives the open instrument and leaves out the parts that the page has") {
    Fixture f("page_snapshot_parts");
    const PageSnapshot first = f.snapshot({{"instrument", "run42"}});
    CHECK(first.open_in_app);
    CHECK(first.instrument == "run42");
    CHECK(first.blueprint_version.size() == 16);
    CHECK(first.frame_version.size() == 16);
    REQUIRE(first.blueprint_text);
    REQUIRE(first.frame);
    const blueprint::ParseResult parsed = blueprint::from_snapshot_text(*first.blueprint_text);
    REQUIRE(parsed.ok());
    CHECK(parsed.blueprint.instrument.title == "Run 42");
    // Every panel's data with each slot's kind and binding, every line of the list.
    REQUIRE(first.frame->panels.size() == 2);
    const PanelData& curves = *first.frame->panels[0];
    CHECK(curves.panel == "curves");
    REQUIRE(curves.slots.size() == 3);
    CHECK(curves.slots[1].kind == SlotData::Kind::column);
    CHECK(curves.slots[2].binding == "metrics.accuracy");
    CHECK(curves.slots[2].index == 1);
    CHECK(curves.slots[2].values.size() == 10);
    CHECK(first.frame->states.at("level") == 0.5);
    CHECK_FALSE(first.frame->page_step);

    // The page has both parts: nothing comes back but the versions.
    const PageSnapshot same = f.snapshot({{"instrument", "run42"},
                                          {"known_blueprint", first.blueprint_version},
                                          {"known_frame", first.frame_version}});
    CHECK(same.blueprint_version == first.blueprint_version);
    CHECK(same.frame_version == first.frame_version);
    CHECK_FALSE(same.blueprint_text);
    CHECK_FALSE(same.frame);

    // A state changes: a new frame, the same blueprint.
    ok(*f.s, "state.set", {{"id", "level"}, {"value", 0.75}});
    const PageSnapshot moved = f.snapshot({{"instrument", "run42"},
                                           {"known_blueprint", first.blueprint_version},
                                           {"known_frame", first.frame_version}});
    CHECK(moved.blueprint_version == first.blueprint_version);
    CHECK(moved.frame_version != first.frame_version);
    CHECK_FALSE(moved.blueprint_text);
    REQUIRE(moved.frame);
    CHECK(moved.frame->states.at("level") == 0.75);
    REQUIRE(moved.frame->panels.size() == 2);

    // The page's own held cursor: the frame is read at that step, and the app's cursor stays.
    const PageSnapshot held = f.snapshot({{"instrument", "run42"}, {"known_blueprint", first.blueprint_version}, {"cursor_step", 5}});
    REQUIRE(held.frame);
    CHECK(held.frame->page_step == std::optional<std::int64_t>(5));
    CHECK(held.frame_version != moved.frame_version);
    CHECK(ok(*f.s, "cursor.get")["cursor"]["live"] == true);

    // The blueprint changes: both parts are new.
    ok(*f.s, "panel.patch", {{"id", "rows"}, {"patch", {{"title", "Rows"}}}});
    const PageSnapshot edited = f.snapshot({{"instrument", "run42"},
                                            {"known_blueprint", first.blueprint_version},
                                            {"known_frame", moved.frame_version}});
    CHECK(edited.blueprint_version != first.blueprint_version);
    CHECK(edited.blueprint_text);
    CHECK(edited.frame);
}

TEST_CASE("page.snapshot sends a replacement at the same step for a source used only in bound text") {
    Fixture f("page_snapshot_text");
    ok(*f.s, "blueprint.set_text", {{"text", std::string(kInstrument) + R"toml(
[[source]]
id = "live_scalar"
catalog = "live:metric.scalar"
[[panel]]
id = "summary"
primitive = "text"
options = { format = "Loss {loss:.2f}", fields = { loss = "live_scalar" } }
)toml"}});

    StepHistory& history = f.s->history();
    history.append("live:metric.scalar", 5, f32_tensor({1}, {1.75f}));
    const PageSnapshot first = f.snapshot(json::object());
    REQUIRE(first.frame);
    REQUIRE(first.frame->kept_values.size() == 1);
    CHECK(first.frame->kept_values[0].value.element(0) == 1.75);

    history.append("live:metric.scalar", 5, f32_tensor({1}, {0.25f}));
    const PageSnapshot changed = f.snapshot({{"known_blueprint", first.blueprint_version},
                                             {"known_frame", first.frame_version}});
    CHECK_FALSE(changed.blueprint_text);
    CHECK(changed.frame_version != first.frame_version);
    REQUIRE(changed.frame);
    CHECK(changed.frame->cursor.step == first.frame->cursor.step);
    CHECK(changed.frame->kept_steps == first.frame->kept_steps);
    REQUIRE(changed.frame->kept_values.size() == 1);
    const SnapshotKeptValue& loss = changed.frame->kept_values[0];
    CHECK(loss.source == "live_scalar");
    CHECK(loss.step == 5);
    CHECK(loss.value.element(0) == 0.25);

    const PageSnapshot same = f.snapshot({{"known_frame", changed.frame_version}});
    CHECK(same.frame_version == changed.frame_version);
    CHECK_FALSE(same.frame);
}

TEST_CASE("page.snapshot reads the live edge while the app cursor stays held") {
    Fixture f("page_snapshot_cursor_modes");
    f.add_points_programs({"draw"});

    StepHistory& history = f.s->history();
    for (const std::int64_t step : {2, 5, 9}) {
        ResourceVersion v;
        v.step = step;
        v.count = 1;
        v.stride = 32;
        v.bytes = std::make_shared<const std::vector<std::uint8_t>>(v.stride, 0);
        history.append_resource("draw", "points", 3, {}, std::move(v));
    }
    ok(*f.s, "cursor.set", {{"step", 2}});

    const auto check_frame = [](const PageSnapshot& snap, std::int64_t resource_step, std::size_t samples) {
        REQUIRE(snap.frame);
        CHECK_FALSE(snap.frame->cursor.live);
        CHECK(snap.frame->cursor.step == 2);
        CHECK(snap.frame->cursor.latest == 9);
        REQUIRE(snap.frame->resources.size() == 1);
        REQUIRE(snap.frame->resources[0].at);
        CHECK(snap.frame->resources[0].at->step == resource_step);
        REQUIRE_FALSE(snap.frame->panels.empty());
        REQUIRE(snap.frame->panels[0]);
        REQUIRE(snap.frame->panels[0]->slots.size() == 3);
        CHECK(snap.frame->panels[0]->slots[2].values.size() == samples);
    };

    const PageSnapshot following = f.snapshot({{"instrument", "run42"}});
    check_frame(following, 2, 3);
    CHECK_FALSE(page_snapshot_json(following).at("frame").contains("page_step"));

    const PageSnapshot held = f.snapshot({{"instrument", "run42"}, {"cursor_step", 5},
                                          {"known_frame", following.frame_version}});
    check_frame(held, 5, 6);
    CHECK(held.frame->page_step == std::optional<std::int64_t>(5));
    CHECK_FALSE(held.frame->page_live);

    const PageSnapshot live = f.snapshot({{"instrument", "run42"}, {"cursor_step", nullptr},
                                          {"known_frame", held.frame_version}});
    check_frame(live, 9, 10);
    CHECK_FALSE(live.frame->page_step);
    CHECK(live.frame->page_live);
    CHECK(page_snapshot_json(live).at("frame").at("page_step").is_null());
    CHECK_FALSE(history.cursor().live);
    CHECK(history.cursor().step == 2);

    const PageSnapshot same = f.snapshot({{"instrument", "run42"}, {"cursor_step", nullptr},
                                          {"known_frame", live.frame_version}});
    CHECK_FALSE(same.frame);
}

TEST_CASE("page.snapshot sends an interior retained step change at a held cursor") {
    Fixture f("page_snapshot_retained_steps");
    f.add_points_programs({"anchors", "moving"});

    StepHistory& history = f.s->history();
    const auto publish = [&](const char* program, std::uint32_t keep, std::int64_t step) {
        ResourceVersion v;
        v.step = step;
        v.count = 1;
        v.stride = 32;
        v.bytes = std::make_shared<const std::vector<std::uint8_t>>(v.stride, 0);
        history.append_resource(program, "points", keep, {}, std::move(v));
    };
    publish("anchors", 2, 1);
    publish("moving", 1, 4);
    publish("anchors", 2, 10);

    const PageSnapshot first = f.snapshot({{"cursor_step", 1}});
    REQUIRE(first.frame);
    CHECK(first.frame->kept_steps == std::vector<std::int64_t>{1, 4, 10});
    REQUIRE(first.frame->resources.size() == 1);
    CHECK(first.frame->resources[0].kept.key == "anchors/points");
    REQUIRE(first.frame->resources[0].at);
    CHECK(first.frame->resources[0].at->step == 1);

    // The one-version ring replaces an interior step, beyond the page's held cursor.
    publish("moving", 1, 5);
    const PageSnapshot changed = f.snapshot({{"cursor_step", 1}, {"known_blueprint", first.blueprint_version},
                                             {"known_frame", first.frame_version}});
    CHECK(changed.frame_version != first.frame_version);
    CHECK_FALSE(changed.blueprint_text);
    REQUIRE(changed.frame);
    CHECK(changed.frame->kept_steps == std::vector<std::int64_t>{1, 5, 10});
    CHECK(changed.frame->page_step == std::optional<std::int64_t>(1));
    REQUIRE(changed.frame->resources.size() == 1);
    CHECK(changed.frame->resources[0].kept.key == "anchors/points");
    REQUIRE(changed.frame->resources[0].at);
    CHECK(changed.frame->resources[0].at->serial == first.frame->resources[0].at->serial);

    const PageSnapshot same = f.snapshot({{"cursor_step", 1}, {"known_blueprint", changed.blueprint_version},
                                          {"known_frame", changed.frame_version}});
    CHECK(same.frame_version == changed.frame_version);
    CHECK_FALSE(same.frame);
}

TEST_CASE("page.snapshot reads a saved instrument that is not open as panel.data does, and nothing beyond it") {
    Fixture f("page_snapshot_saved");
    ok(*f.s, "state.set", {{"id", "level"}, {"value", 0.75}});
    ok(*f.s, "blueprint.new", {{"title", "Other"}});
    const PageSnapshot saved = f.snapshot({{"instrument", "run42"}});
    CHECK_FALSE(saved.open_in_app);
    CHECK(saved.instrument == "run42");
    REQUIRE(saved.blueprint_text);
    const blueprint::ParseResult parsed = blueprint::from_snapshot_text(*saved.blueprint_text);
    REQUIRE(parsed.ok());
    CHECK(parsed.blueprint.instrument.title == "Run 42");
    REQUIRE(saved.frame);
    const PageFrame& fr = *saved.frame;
    // Each panel's data is what panel.data gives for the same saved instrument.
    REQUIRE(fr.panels.size() == parsed.blueprint.panels.size());
    for (std::size_t i = 0; i < fr.panels.size(); ++i) {
        const std::string& id = parsed.blueprint.panels[i].id;
        CAPTURE(id);
        const json pd = ok(*f.s, "panel.data", {{"instrument", "run42"}, {"panel", id}});
        const json mine = panel_data_result(parsed.blueprint, *fr.panels[i], fr.catalog_revision);
        CHECK(mine["error"] == pd["error"]);
        CHECK(mine["state"] == pd["state"]);
        CHECK(mine["data"] == pd["data"]);
    }
    // Nothing of the open instrument's session: no values, picks, cursor, kept steps, resources or run.
    CHECK(fr.states.empty());
    CHECK(fr.controls.empty());
    CHECK(fr.picks.empty());
    CHECK(fr.kept_steps.empty());
    CHECK(fr.resources.empty());
    CHECK(fr.kept_values.empty());
    CHECK_FALSE(fr.run_state);
    CHECK(fr.progress.is_null());
    CHECK(fr.notices.empty());
    CHECK(fr.run.empty());
    CHECK(fr.cursor.live);
    CHECK(fr.cursor.step == 0);
    // Known versions leave both parts out, as for the open instrument.
    const PageSnapshot same = f.snapshot({{"instrument", "run42"},
                                          {"known_blueprint", saved.blueprint_version},
                                          {"known_frame", saved.frame_version}});
    CHECK_FALSE(same.blueprint_text);
    CHECK_FALSE(same.frame);
    // An instrument that is not saved is refused as panel.data refuses it.
    CHECK(err(*f.s, "page.snapshot", {{"instrument", "absent"}}) == err(*f.s, "panel.data", {{"instrument", "absent"}, {"panel", "curves"}}));
    // A session with no blueprint open and none named.
    auto bare = open_session(fresh_dir("page_snapshot_none") + "/workspace");
    const json none = ok(*bare, "page.snapshot");
    CHECK(none["open_in_app"] == false);
    CHECK_FALSE(none.contains("frame"));
    CHECK_FALSE(none.contains("blueprint"));
}

namespace {

struct ScriptRun final : RunControl {
    RunState st;
    RunState state() override { return st; }
    Error set_param(const std::string&, const json&) override { return {}; }
    Error run_action(const std::string&) override { return {}; }
    Error pause(RunPauseOp, std::int64_t) override { return {}; }
};

// A runner that lists its runs and does nothing else.
struct ListedRuns final : ModelRunner {
    std::vector<RunEntry> runs;
    std::vector<RunEntry> list() override { return runs; }
    Error start(const RunStartRequest&, RunEntry*) override { return {}; }
    Error fork(const RunForkRequest&, RunEntry*) override { return {}; }
    Error stop(const std::string&, double, RunEntry*) override { return {}; }
    Error logs(const std::string&, int, std::vector<std::string>*) override { return {}; }
    RunControl* control_of(const std::string&, Error*) override { return nullptr; }
};

}  // namespace

TEST_CASE("page.snapshot gives the state of the run that the page's loading surfaces read") {
    Fixture f("page_snapshot_load");
    ok(*f.s, "blueprint.set_text", {{"text", std::string(kInstrument)}});
    // The attached run's state.
    ScriptRun run;
    run.st.attached = true;
    run.st.script = "train.py";
    run.st.state = "paused";
    f.s->set_run_control(&run);
    PageSnapshot snap = f.snapshot(json::object());
    REQUIRE(snap.frame);
    CHECK(snap.frame->load_state == "paused");
    CHECK_FALSE(snap.frame->load_shaders);
    // Without an attached run, the state of the only run in the runner's list, as the app's page reads it.
    run.st = RunState{};
    ListedRuns runner;
    RunEntry ended;
    ended.id = "train-1";
    ended.state = "finished";
    runner.runs = {ended};
    f.s->set_model_runner(&runner);
    snap = f.snapshot(json::object());
    f.s->set_model_runner(nullptr);
    f.s->set_run_control(nullptr);
    REQUIRE(snap.frame);
    CHECK(snap.frame->load_state == "finished");
}

TEST_CASE("page.snapshot carries only the run parameters and actions that the blueprint's controls bind") {
    Fixture f("page_snapshot_run");
    ok(*f.s, "blueprint.set_text", {{"text", std::string(kInstrument) + R"toml(
[[control]]
id = "lr_ctl"
kind = "slider"
bind = "param:lr"
options = { min = 0.0, max = 1.0, value = 0.1 }
[[control]]
id = "save_btn"
kind = "button"
bind = "action:save"
)toml"}});
    ScriptRun run;
    run.st.attached = true;
    run.st.control = true;
    run.st.script = "train.py";
    run.st.state = "running";
    RunParam lr, momentum;
    lr.name = "lr";
    lr.type = "number";
    lr.value = 0.1;
    momentum.name = "momentum";
    momentum.type = "number";
    momentum.value = 0.9;
    run.st.params = {lr, momentum};
    run.st.actions = {{"save", "Save a checkpoint", false, false}, {"reset", "Reset the weights", false, false}};
    f.s->set_run_control(&run);
    const PageSnapshot snap = f.snapshot(json::object());
    f.s->set_run_control(nullptr);
    REQUIRE(snap.frame);
    REQUIRE(snap.frame->run_state);
    const RunState& st = *snap.frame->run_state;
    CHECK(st.attached);
    CHECK(st.state == "running");
    REQUIRE(st.params.size() == 1);
    CHECK(st.params[0].name == "lr");
    REQUIRE(st.actions.size() == 1);
    CHECK(st.actions[0].name == "save");
}

TEST_CASE("page.snapshot carries only the published resources of approved draw and UI programs") {
    namespace bp = caliper_builder::blueprint;
    bp::Piece producer;
    producer.name = "scores";
    bp::Resource score;
    score.id = "score";
    score.layout.element = "f32";
    score.count = 1;
    producer.resources = {score};
    producer.derive.emplace();
    producer.derive->passes.push_back({"run", {1, 1, 1}, {"score"}});
    producer.files["derive.wgsl"] = "@compute @workgroup_size(1) fn run() { score[0] = 0.5; }";
    producer.hash = programs::piece_hash(producer);

    bp::Piece ui = producer;
    ui.name = "scores_ui";
    ui.ui = bp::Ui{4.0};
    ui.files["ui.luau"] =
        "return { draw = function(_ctx: UiContext)\n"
        "    local name = 'dynamic_source' .. '/score'\n"
        "    ui.text(tostring(sources.resource(name)))\n"
        "    ui.text(tostring(sources.resource('external')))\n"
        "end }";
    ui.hash = programs::piece_hash(ui);

    const auto& library = PieceLibrary::builtin();
    const bp::Piece* points = library.find("points", 1);
    REQUIRE(points);
    bp::Piece draw = *points;
    draw.name = "linked_points";
    bp::PieceInput input;
    input.name = "external";
    input.kind = bp::InputKind::buffer;
    input.layout = score.layout;
    draw.inputs.push_back(input);
    draw.hash = programs::piece_hash(draw);

    bp::Blueprint blueprint;
    blueprint.version = 4;
    blueprint.provenance.foreign = true;
    blueprint.pieces = {ui, draw, producer};
    for (const auto& [id, primitive] : {std::pair{"inspector", bp::Primitive::ui}, std::pair{"world", bp::Primitive::scene}}) {
        bp::Panel panel;
        panel.id = id;
        panel.primitive = primitive;
        blueprint.panels.push_back(std::move(panel));
    }
    auto add = [&](const std::string& id, const bp::Piece& piece, bp::PieceFrom from = bp::PieceFrom::inline_piece) {
        bp::Program program;
        program.id = id;
        program.piece = bp::PieceRef{piece.name, piece.version, piece.hash, from};
        blueprint.programs.push_back(std::move(program));
        return &blueprint.programs.back();
    };
    add("ui_source", producer, bp::PieceFrom::workspace);
    add("scene_source", producer);
    add("dynamic_source", producer);
    add("unreviewed", producer);
    bp::Program* inspector = add("inspector", ui);
    inspector->panel = "inspector";
    inspector->bind["external"] = "program:ui_source/score";
    bp::Program* scene = add("scene", draw);
    scene->panel = "world";
    scene->bind = {{"positions", "live:emb.act"}, {"values", "live:emb.val"}, {"external", "program:scene_source/score"}};

    const std::string ws = fresh_dir("page-snapshot-resource-reach") + "/workspace";
    auto s = open_session(ws);
    const std::string piece_path = ws + "/pieces/scores/1";
    write_text(piece_path + "/piece.toml", bp::piece_to_toml(producer));
    write_text(piece_path + "/derive.wgsl", producer.files.at("derive.wgsl"));
    write_text(ws + "/foreign.blueprint.toml", bp::to_toml(blueprint));
    ok(*s, "blueprint.open", {{"path", "foreign.blueprint.toml"}});

    auto publish = [&](const char* program, const char* resource, std::int64_t step, std::uint32_t stride = 4) {
        ResourceVersion v;
        v.step = step;
        v.count = 1;
        v.stride = stride;
        v.bytes = std::make_shared<const std::vector<std::uint8_t>>(stride, 1);
        s->history().append_resource(program, resource, 0, {}, std::move(v));
    };
    publish("scene", "points", 3, 32);
    publish("scene", "points", 5, 32);
    publish("scene_source", "score", 3);
    publish("inspector", "score", 3);
    publish("ui_source", "score", 3);
    publish("dynamic_source", "score", 3);
    publish("unreviewed", "score", 3);
    publish("inspector", "undeclared", 3);
    auto read = [&](json args) {
        return ok(*s, "page.snapshot", std::move(args), CommandOrigin::viewer);
    };
    auto keys = [](const json& snapshot) {
        std::vector<std::string> out;
        for (const json& resource : snapshot.at("frame").at("resources")) out.push_back(resource.at("key").get<std::string>());
        return out;
    };

    CHECK(keys(read({{"cursor_step", 3}})).empty());
    for (const bp::Program& program : blueprint.programs) {
        if (program.id != "inspector" && program.id != "unreviewed")
            REQUIRE(s->approve_foreign_piece(bp::program_target(program), program.piece->hash).ok());
    }
    CHECK(keys(read({{"cursor_step", 3}})) == std::vector<std::string>{"scene/points", "scene_source/score"});
    REQUIRE(s->approve_foreign_piece("program:inspector", ui.hash).ok());

    const json approved = read({{"cursor_step", 3}});
    REQUIRE(keys(approved) == std::vector<std::string>{"dynamic_source/score", "inspector/score", "scene/points",
                                                       "scene_source/score", "ui_source/score"});
    CHECK(approved.at("frame").at("resources").at(2).at("at").at("step") == 3);
    const json known = {{"cursor_step", 3}, {"known_frame", approved.at("frame_version")},
                        {"known_blueprint", approved.at("blueprint_version")}};
    publish("unreviewed", "score", 3);
    CHECK_FALSE(read(known).contains("frame"));

    // A workspace version can fail verification while the retained data and pin stay in place.
    write_text(piece_path + "/derive.wgsl", "// Changed after review.\n");
    const json refused = read(known);
    CHECK(refused.at("frame_version") != approved.at("frame_version"));
    CHECK(keys(refused) == std::vector<std::string>{"dynamic_source/score", "inspector/score", "scene/points",
                                                   "scene_source/score"});
}

TEST_CASE("page.snapshot versions distinguish workspaces with the same run and instrument") {
    Fixture first("page_snapshot_workspace_first");
    Fixture second("page_snapshot_workspace_second");
    first.s->history().select_run("same-run");
    second.s->history().select_run("same-run");

    const auto before = first.snapshot(json::object());
    REQUIRE(before.frame);
    CHECK(before.instrument == "run42");
    CHECK(before.frame->run == "same-run");
    CHECK_FALSE(before.frame->workspace_generation.empty());

    // Save writes a copy. Open selects it for the unpinned snapshot.
    ok(*first.s, "instrument.save", {{"id", "other"}});
    ok(*first.s, "instrument.open", {{"id", "other"}});
    const auto tab = first.snapshot(json::object());
    REQUIRE(tab.frame);
    CHECK(tab.open_in_app);
    CHECK(tab.instrument == "other");
    CHECK(tab.frame->run == before.frame->run);
    CHECK(tab.frame->workspace_generation == before.frame->workspace_generation);

    const auto replacement = second.snapshot({{"known_blueprint", before.blueprint_version},
                                              {"known_frame", before.frame_version}});
    REQUIRE(replacement.frame);
    CHECK(replacement.instrument == before.instrument);
    CHECK(replacement.frame->run == before.frame->run);
    CHECK(replacement.blueprint_version == before.blueprint_version);
    CHECK(replacement.frame_version != before.frame_version);
    CHECK(replacement.frame->workspace_generation != before.frame->workspace_generation);

    auto older = page_snapshot_json(before);
    older["frame"].erase("workspace_generation");
    const auto decoded = page_snapshot_from_json(older);
    REQUIRE_MESSAGE(decoded.ok(), decoded.why);
    REQUIRE(decoded.snapshot.frame);
    CHECK(decoded.snapshot.frame->workspace_generation.empty());
}
