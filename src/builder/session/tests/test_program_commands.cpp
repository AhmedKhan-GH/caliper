// Tests of the program commands (program_commands.h,
// design/gpu-programs.md, Commands): the session binds all four, the edits
// check the source with the sandbox and file a diff and an undo step, the
// refusals carry the sandbox's codes with line and column, program.status
// merges the program host with the draw host, the status item has
// the keys of the command table's program_status, and a program event keeps
// the keys of its kind. The cases that compile WGSL run only in a build with
// the caliper-wgsl library; the others run in every build.
#include "helpers.h"

#include <caliper_builder/commands/command_table.h>
#include <caliper_builder/programs/pieces.h>
#include <caliper_builder/programs/sandbox.h>
#include <caliper_builder/session/panel_data.h>
#include <caliper_builder/session/piece_commands.h>
#include <caliper_builder/session/program_commands.h>
#include <caliper_builder/session/session.h>
#include <caliper_builder/blueprint/format.h>

#include <doctest/doctest.h>

#include <caliper_builder/session/chain_hooks.h>

#include <cstring>
#include <set>

using namespace caliper_builder;
using namespace session_test;
using nlohmann::json;

TEST_CASE("programs: the session binds the program commands and has no hosts at first") {
    auto s = open_session(fresh_dir("program_commands_bound") + "/workspace");
    CHECK(s->program_host() == nullptr);
    CHECK(s->draw_host() == nullptr);
    for (const char* name : {"program.create", "program.patch", "program.remove", "program.status"}) {
        const CommandDescriptor* d = find_command_descriptor(name);
        REQUIRE(d);
        CAPTURE(name);
        const auto r = invoke(*s, name, d->examples.front());
        CHECK((r.ok || r.error.code != "command.not_bound"));
        CHECK(is_blueprint_edit_command(name) == d->mutates);
    }
}

TEST_CASE("programs: a status item has exactly the keys of the table's program_status") {
    const CommandDescriptor* d = find_command_descriptor("program.status");
    REQUIRE(d);
    const json& item = d->result["properties"]["programs"]["items"];
    std::set<std::string> want;
    for (const auto& k : item["required"]) want.insert(k.get<std::string>());
    ProgramStatus st;
    st.id = "rows";
    st.kind = "geometry";
    st.error = ProgramError{"program.over_time", "The program went over its time limit on 3 passes in a row.", 0, 0};
    const json j = program_status_json(st);
    std::set<std::string> have;
    for (const auto& kv : j.items()) have.insert(kv.key());
    CHECK(have == want);
    CHECK(j["error"]["code"] == "program.over_time");
    CHECK(j["warning"].is_null());
}

TEST_CASE("programs: a program event carries its id, change, host and error") {
    EventRing ring;
    ProgramStatus st;
    st.id = "rows";
    st.host = "script";
    st.panel = "world";
    st.error = ProgramError{"program.writes_input", "The input w is not var<storage, read>.", 2, 1};
    push_program_event(ring, st, "refused");
    ProgramStatus warned;
    warned.id = "rows";
    warned.host = "script";
    warned.panel = "world";
    warned.warning = ProgramError{"program.over_budget", "Passes exceed the training budget.", 0, 0};
    push_program_event(ring, warned, "warned");
    const auto read = ring.read(0, {}, 8);
    REQUIRE(read.events.size() == 2);
    const json e = event_json(read.events.front());
    CHECK(e["kind"] == "program");
    CHECK(e["panel"] == "world");
    CHECK(e["program"] == "rows");
    CHECK(e["change"] == "refused");
    CHECK(e["host"] == "script");
    CHECK(e["code"] == "program.writes_input");
    CHECK(e["line"] == 2);
    const json w = event_json(read.events.back());
    CHECK(w["kind"] == "program");
    CHECK(w["change"] == "warned");
    CHECK(w["host"] == "script");
    CHECK(w["code"] == "program.over_budget");
}

namespace {

namespace cp = caliper_builder::programs;

const char* const kRows =
    "@group(0) @binding(0) var<storage, read> w: array<f32>;\n"
    "@group(0) @binding(1) var<storage, read_write> positions: array<f32>;\n"
    "@group(0) @binding(2) var<storage, read_write> count: atomic<u32>;\n"
    "@compute @workgroup_size(64) fn fill(@builtin(global_invocation_id) id: vec3<u32>) {\n"
    "  let i = id.x;\n"
    "  if (i >= 256u) { return; }\n"
    "  positions[3u * i] = w[3u * i];\n"
    "  positions[3u * i + 1u] = w[3u * i + 1u];\n"
    "  positions[3u * i + 2u] = w[3u * i + 2u];\n"
    "  atomicAdd(&count, 1u);\n"
    "}\n";


json rows_args() {
    return {{"id", "rows"},
            {"wgsl", kRows},
            {"inputs", json::array({{{"var", "w"}, {"source", "live:layers.0.weight"}}})},
            {"output",
             {{"kind", "geometry"}, {"panel", "world"}, {"max_count", 256}, {"arrays", json::array({"positions"})}}},
            {"limits", {{"every", 10}}}};
}

// A session with a new blueprint that holds the scene panel world and the series
// panel chart.
std::unique_ptr<Session> scene_session(const std::string& name) {
    auto s = open_session(fresh_dir(name) + "/workspace");
    ok(*s, "blueprint.new");
    ok(*s, "source.add", {{"id", "loss"}, {"catalog", "live:loss"}});
    ok(*s, "panel.create", {{"id", "world"}, {"primitive", "scene"}, {"bind", {{"scene", "live:model"}}}});
    ok(*s, "panel.create", {{"id", "chart"}, {"primitive", "series"}, {"bind", {{"y", "loss"}}}});
    return s;
}

CommandResult call(Session& s, const std::string& name, json args) { return invoke(s, name, std::move(args)); }

}  // namespace

TEST_CASE("programs: program.create adds a checked program with a diff and an undo step") {
    auto s = scene_session("program_create");
    const blueprint::Blueprint before = s->open_blueprint()->blueprint;
    CHECK(before.version == 4);
    json dry = rows_args();
    dry["dry_run"] = true;
    const json d = ok(*s, "program.create", dry);
    CHECK(d["applied"] == false);
    CHECK(s->open_blueprint()->blueprint == before);

    const json r = ok(*s, "program.create", rows_args());
    CHECK(r["id"] == "rows");
    CHECK(r["applied"] == true);
    CHECK(r["diff"].get<std::string>().find("+[[program]]") != std::string::npos);
    if (cp::compiler_available()) {
        CHECK(r["messages"].empty());
    } else {
        REQUIRE(r["messages"].size() == 1);
        CHECK(r["messages"][0]["code"] == cp::kProgramNotChecked);
        CHECK(r["messages"][0]["severity"] == "warning");
        CHECK(r["warnings"][0]["code"] == cp::kProgramNotChecked);
    }
    const blueprint::Blueprint after = s->open_blueprint()->blueprint;
    REQUIRE(after.programs.size() == 1);
    CHECK(after.programs[0].limits.every == std::optional<std::uint32_t>(10));
    CHECK(err(*s, "program.create", rows_args()) == cp::kProgramExists);
    ok(*s, "history.undo");
    CHECK(s->open_blueprint()->blueprint == before);
    ok(*s, "history.redo");
    CHECK(s->open_blueprint()->blueprint == after);
}

TEST_CASE("programs: the editor refuses a target, a limit and a directive with the sandbox's codes") {
    auto s = scene_session("program_refusals");
    json chart = rows_args();
    chart["output"]["panel"] = "chart";
    CHECK(err(*s, "program.create", chart) == cp::kProgramBadTarget);
    json nowhere = rows_args();
    nowhere["output"]["panel"] = "nowhere";
    CHECK(err(*s, "program.create", nowhere) == cp::kProgramBadTarget);
    json budget = rows_args();
    budget["output"]["max_count"] = 1000000;
    budget["limits"]["memory_mb"] = 1;
    CHECK(err(*s, "program.create", budget) == cp::kProgramOverLimits);
    json directive = rows_args();
    directive["wgsl"] = std::string("enable f16;\n") + kRows;
    const CommandResult r = call(*s, "program.create", directive);
    REQUIRE_FALSE(r.ok);
    CHECK(r.error.code == cp::kProgramDirectiveNotAllowed);
    CHECK(r.error.where == "args.wgsl:1:1");
    CHECK(r.error.message.find("(line 1, column 1)") != std::string::npos);
    CHECK(s->open_blueprint()->blueprint.programs.empty());
}

TEST_CASE("programs: with the compiler the editor refuses a write to an input, an undeclared binding and a compile error") {
    if (!cp::compiler_available()) {
        MESSAGE("skipped: this build has no caliper-wgsl library");
        return;
    }
    auto s = scene_session("program_compiled_refusals");
    json writes = rows_args();
    std::string rw = kRows;
    rw.replace(rw.find("read> w"), 7, "read_write> w");
    writes["wgsl"] = rw;
    CommandResult r = call(*s, "program.create", writes);
    REQUIRE_FALSE(r.ok);
    CHECK(r.error.code == cp::kProgramWritesInput);
    CHECK(r.error.where == "args.wgsl:1:48");

    json undeclared = rows_args();
    undeclared["inputs"] = json::array();
    CHECK(err(*s, "program.create", undeclared) == cp::kProgramBindingUndeclared);

    json broken = rows_args();
    std::string bad = kRows;
    bad.replace(bad.find("let i = id.x;"), 13, "let i = ;");
    broken["wgsl"] = bad;
    r = call(*s, "program.create", broken);
    REQUIRE_FALSE(r.ok);
    CHECK(r.error.code == cp::kProgramCompileFailed);
    CHECK(r.error.where.rfind("args.wgsl:5:", 0) == 0);
    CHECK(s->open_blueprint()->blueprint.programs.empty());
}

TEST_CASE("programs: program.patch merges a patch and checks again, and program.remove removes") {
    auto s = scene_session("program_patch");
    ok(*s, "program.create", rows_args());
    json r = ok(*s, "program.patch", {{"id", "rows"}, {"patch", {{"limits", {{"every", 20}}}, {"output", {{"max_count", 128}}}}}});
    CHECK(r["program"]["limits"]["every"] == 20);
    CHECK(r["program"]["output"]["max_count"] == 128);
    CHECK(r["program"]["output"]["panel"] == "world");
    CHECK(r["messages"].empty());
    CHECK(s->open_blueprint()->blueprint.programs[0].output.max_count == 128);
    CHECK(err(*s, "program.patch", {{"id", "rows"}, {"patch", {{"output", {{"panel", "chart"}}}}}}) ==
          cp::kProgramBadTarget);
    CHECK(err(*s, "program.patch", {{"id", "other"}, {"patch", {{"title", "x"}}}}) == cp::kProgramNotFound);
    // A new kind replaces the output instead of merging into it.
    const std::string image =
        "@group(0) @binding(0) var<storage, read_write> pixels: array<u32>;\n"
        "@compute @workgroup_size(8, 8) fn fill(@builtin(global_invocation_id) id: vec3<u32>) {\n"
        "  if (id.x < 16u && id.y < 16u) { pixels[id.y * 16u + id.x] = 0xff0000ffu; }\n"
        "}\n";
    r = ok(*s, "program.patch",
           {{"id", "rows"},
            {"patch", {{"wgsl", image}, {"inputs", json::array()}, {"output", {{"kind", "pixels"}, {"width", 16}, {"height", 16}}}}}});
    CHECK(r["program"]["output"] == json::parse(R"({"kind": "pixels", "width": 16, "height": 16, "format": "rgba8unorm"})"));
    CHECK(ok(*s, "program.remove", {{"id", "rows"}})["id"] == "rows");
    CHECK(s->open_blueprint()->blueprint.programs.empty());
    CHECK(err(*s, "program.remove", {{"id", "rows"}}) == cp::kProgramNotFound);
    ok(*s, "history.undo");
    CHECK(s->open_blueprint()->blueprint.programs.size() == 1);
}

namespace {

// Hosts that report fixed items and count their reconciles.
struct FakeProgramHost : ProgramHost {
    std::vector<ProgramStatus> items;
    int reconciles = 0;
    std::size_t last_programs = 0;
    void reconcile(const blueprint::Blueprint& s) override {
        ++reconciles;
        last_programs = s.programs.size();
    }
    std::vector<ProgramStatus> status() const override { return items; }
};

}  // namespace

TEST_CASE("programs: program.status lists the blueprint's items with what the program host reports") {
    auto s = scene_session("program_status");
    ok(*s, "program.create", rows_args());
    json r = ok(*s, "program.status");
    REQUIRE(r["programs"].size() == 1);
    CHECK(r["programs"][0]["host"] == "none");
    CHECK(r["programs"][0]["state"] == "waiting");
    CHECK(r["programs"][0]["every_min"] == 10);
    CHECK(r["programs"][0]["memory_limit_bytes"] == 64u << 20);
    CHECK(r["programs"][0]["kind"] == "geometry");

    FakeProgramHost programs;
    ProgramStatus running;
    running.id = "rows";
    running.kind = "geometry";
    running.host = "script";
    running.state = "running";
    running.every = 12;
    running.runs = 3;
    programs.items = {running};
    s->set_program_host(&programs);
    r = ok(*s, "program.status");
    CHECK(r["programs"][0]["host"] == "script");
    CHECK(r["programs"][0]["every"] == 12);
    CHECK(r["programs"][0]["runs"] == 3);
    CHECK(err(*s, "program.status", {{"id", "nothing"}}) == cp::kProgramNotFound);
    s->set_program_host(nullptr);
}

TEST_CASE("programs: program.status lists the program of an operator that runs in the script, with kind operator") {
    // program.status reads the blueprint it is given, so the test parses it from TOML without a session.
    const blueprint::ParseResult parsed = blueprint::parse_toml(
        "caliper_blueprint = 4\n[[source]]\nid = \"w\"\n"
        "catalog = \"live:blocks.0.attn.proj.weight\"\ntransform = [{ op = \"surface\", max_cells = 4096 }]\n"
        "[[source]]\nid = \"recent\"\ncatalog = \"live:blocks.0.attn.proj.act\"\n"
        "transform = [{ op = \"window\", steps = 8 }, { op = \"surface\" }]\n");
    REQUIRE(parsed.ok());
    const CommandDescriptor* d = find_command_descriptor("program.status");
    REQUIRE(d);
    CommandInvocation inv;
    inv.name = "program.status";
    inv.args = json::object();
    const CommandContext ctx{inv, *d};
    CommandOutput out = program_command(ctx, parsed.blueprint, nullptr, nullptr);
    REQUIRE_FALSE(out.error);
    json r = out.result;
    REQUIRE(r["programs"].size() == 1);   // the operator after a window runs in the app
    CHECK(r["programs"][0]["id"] == "operator.w.0");
    CHECK(r["programs"][0]["kind"] == "operator");
    CHECK(r["programs"][0]["host"] == "none");
    CHECK(r["programs"][0]["state"] == "waiting");

    FakeProgramHost programs;
    ProgramStatus running;
    running.id = "operator.w.0";
    running.kind = "operator";
    running.host = "script";
    running.state = "running";
    running.runs = 2;
    programs.items = {running};
    inv.args = {{"id", "operator.w.0"}};
    out = program_command(ctx, parsed.blueprint, &programs, nullptr);
    REQUIRE_FALSE(out.error);
    r = out.result;
    REQUIRE(r["programs"].size() == 1);
    CHECK(r["programs"][0]["host"] == "script");
    CHECK(r["programs"][0]["state"] == "running");
}

TEST_CASE("programs: in a foreign blueprint an unreviewed source waits for a review and provenance stays as it is") {
    const std::string ws = fresh_dir("program_foreign") + "/workspace";
    auto s = open_session(ws);
    write_text(ws + "/foreign.blueprint.toml", read_text(fixture_path("programs.blueprint.toml")));
    ok(*s, "blueprint.open", {{"path", "foreign.blueprint.toml"}});
    const json r = ok(*s, "program.status");
    REQUIRE(r["programs"].size() == 2);
    CHECK(r["programs"][0]["state"] == "waiting");   // rows: its hash is reviewed
    CHECK(r["programs"][1]["state"] == "review");    // image: no review
    // An edit keeps the provenance table, and no text can change it.
    ok(*s, "program.patch", {{"id", "image"}, {"patch", {{"title", "Gradient"}}}});
    CHECK(s->open_blueprint()->blueprint.provenance.foreign);
    std::string text = read_text(fixture_path("programs.blueprint.toml"));
    text = text.substr(0, text.find("[provenance]"));
    CHECK(err(*s, "blueprint.set_text", {{"text", text}}) == "blueprint.provenance_locked");
}

TEST_CASE("programs: a button control enters the blueprint and retired toggle is refused") {
    auto s = scene_session("button_blueprint");
    std::string text = blueprint::to_toml(s->open_blueprint()->blueprint);
    const std::string retired =
        text + "\n[[control]]\nid = \"ablate\"\nkind = \"toggle\"\ntitle = \"Ablate head 3\"\nbind = \"intervene:blocks.0.attn#3\"\n";
    CHECK(err(*s, "blueprint.set_text", {{"text", retired}}) == "blueprint.unknown_control_kind");
    text += "\n[[control]]\nid = \"pause\"\nkind = \"button\"\ntitle = \"Pause\"\nbind = \"run:pause\"\n";
    ok(*s, "blueprint.set_text", {{"text", text}});
    REQUIRE(s->open_blueprint()->blueprint.controls.size() == 1);
    CHECK(s->open_blueprint()->blueprint.controls[0].kind == blueprint::ControlKind::button);
    CHECK(s->open_blueprint()->blueprint.controls[0].bind == "run:pause");
}

// ---- the operator steps in the app (chain_hooks.h, operator_steps.cpp)

namespace {

TensorData floats(std::vector<int64_t> shape, const std::vector<float>& v) {
    std::vector<uint8_t> bytes(v.size() * 4);
    std::memcpy(bytes.data(), v.data(), bytes.size());
    TensorResult r = TensorData::from_bytes(DType::f32, std::move(shape), std::move(bytes));
    REQUIRE_FALSE(r.error);
    return std::move(r.tensor);
}

std::vector<float> values_of(const TensorData& t) {
    std::vector<float> v(static_cast<std::size_t>(t.numel()));
    std::memcpy(v.data(), t.data(), v.size() * 4);
    return v;
}

}  // namespace

TEST_CASE("operator steps: surface and path give their named arrays, with the window's steps as coordinates") {
    // A window of 4 kept steps of a row of 6: (4, 6), cell (r, c) = 10 r + c.
    std::vector<float> g;
    for (int r = 0; r < 4; ++r)
        for (int c = 0; c < 6; ++c) g.push_back(float(10 * r + c));
    const TensorData input = floats({4, 6}, g);
    const TensorData steps = floats({4}, {200, 201, 202, 203});

    blueprint::Transform surface;
    surface.op = blueprint::TransformOp::surface;
    surface.max_cells = 6;
    GeometryArrays out;
    REQUIRE_FALSE(apply_operator(surface, input, &steps, &out));
    REQUIRE(out.count("height"));
    CHECK(out["height"].shape() == std::vector<int64_t>{2, 3});
    CHECK(values_of(out["height"]) == std::vector<float>{5.5f, 7.5f, 9.5f, 25.5f, 27.5f, 29.5f});
    CHECK(values_of(out["x"]) == std::vector<float>{200.5f, 202.5f});
    CHECK(values_of(out["y"]) == std::vector<float>{0.5f, 2.5f, 4.5f});

    blueprint::Transform path;
    path.op = blueprint::TransformOp::path;
    path.columns = {5, 0};
    path.max_points = 2;
    REQUIRE_FALSE(apply_operator(path, input, &steps, &out));
    CHECK(out.count("height") == 0);
    CHECK(out["positions"].shape() == std::vector<int64_t>{2, 3});
    CHECK(values_of(out["positions"]) == std::vector<float>{5, 0, 0, 25, 20, 0});
    CHECK(values_of(out["values"]) == std::vector<float>{200, 202});

    // Another rank, and a column past the input.
    Error err = apply_operator(surface, floats({24}, g), nullptr, &out);
    CHECK(err.code == "resolve.operator_shape");
    path.columns = {6, 0};
    CHECK(apply_operator(path, input, nullptr, &out).code == "resolve.operator_shape");
    // A column of 2^32 is refused as it is, not read as column 0 after a cast to int.
    path.columns = {int64_t{1} << 32, 0};
    err = apply_operator(path, input, nullptr, &out);
    CHECK(err.code == "resolve.operator_shape");
    CHECK(err.message.find("4294967296") != std::string::npos);
}

TEST_CASE("operator steps: only the first step of a live tensor source runs in the script") {
    blueprint::Blueprint s;
    blueprint::Source live;
    live.id = "w";
    live.catalog = "live:blocks.0.attn.proj.weight";
    blueprint::Transform op;
    op.op = blueprint::TransformOp::surface;
    live.transforms = {op};
    blueprint::Source plain;
    plain.id = "act";
    plain.catalog = "live:blocks.0.attn.proj.act";
    blueprint::Source derived;
    derived.id = "terrain";
    derived.from = "act";
    derived.transforms = {op};
    blueprint::Source windowed = derived;
    windowed.id = "recent";
    blueprint::Transform window;
    window.op = blueprint::TransformOp::window;
    window.steps = 16;
    windowed.transforms = {window, op};
    blueprint::Source file = live;
    file.id = "f";
    file.catalog = "tensor:acts";
    s.sources = {live, plain, derived, windowed, file};
    CHECK(operator_runs_in_script(s, s.sources[0], 0));
    CHECK(operator_runs_in_script(s, s.sources[2], 0));    // from a live source without steps
    CHECK_FALSE(operator_runs_in_script(s, s.sources[3], 1));   // after a window: in the app
    CHECK_FALSE(operator_runs_in_script(s, s.sources[4], 0));   // not live
    s.sources[1].transforms = {window};
    CHECK_FALSE(operator_runs_in_script(s, s.sources[2], 0));   // its root has a step
}

TEST_CASE("programs: UI piece authored, bound, saved, and updated through builder commands alone") {
    const std::string ws = fresh_dir("ui_piece_builder_e2e") + "/workspace";
    write_text(ws + "/data/metrics.csv", "step,loss,acc\n0,1.2,0.4\n1,0.8,0.65\n2,0.5,0.82\n");
    auto s = open_session(ws);
    ok(*s, "data.import", {{"paths", {"data/metrics.csv"}}});
    ok(*s, "blueprint.new");
    ok(*s, "source.add", {{"id", "m"}, {"catalog", "table:metrics"}});

    // panel.create with primitive = "ui" accepts arbitrary named bind slots.
    ok(*s, "panel.create",
       {{"id", "inspector"},
        {"primitive", "ui"},
        {"title", "Metrics Inspector"},
        {"bind", {{"loss", "m.loss"}, {"table_slot", "m"}}}});
    {
        const blueprint::Blueprint bp = s->open_blueprint()->blueprint;
        const blueprint::Panel* p = bp.find_panel("inspector");
        REQUIRE(p != nullptr);
        CHECK(p->primitive == blueprint::Primitive::ui);
        REQUIRE(p->bind.count("loss") == 1);
        CHECK(p->bind.at("loss").bindings == std::vector<std::string>{"m.loss"});
        REQUIRE(p->bind.count("table_slot") == 1);
        CHECK(p->bind.at("table_slot").bindings == std::vector<std::string>{"m"});
    }

    // panel.patch updates custom bind slots (adding acc and removing table_slot).
    ok(*s, "panel.patch",
       {{"id", "inspector"},
        {"patch", {{"bind", {{"acc", "m.acc"}, {"table_slot", nullptr}}}}}});
    {
        const blueprint::Blueprint bp = s->open_blueprint()->blueprint;
        const blueprint::Panel* p = bp.find_panel("inspector");
        REQUIRE(p != nullptr);
        CHECK(p->bind.count("loss") == 1);
        CHECK(p->bind.count("acc") == 1);
        CHECK(p->bind.count("table_slot") == 0);
    }

    const std::string ui_v1 =
        "--!strict\n"
        "local function draw(_ctx: UiContext): ()\n"
        "    local s = sources.series(\"loss\")\n"
        "    ui.text(if s then tostring(#s.y) else \"empty\")\n"
        "end\n"
        "return { draw = draw }\n";
    json inline_piece = {
        {"name", "metrics_ui"},
        {"description", "Inspects loss and accuracy"},
        {"ui", {{"frame_ms", 8.0}}},
        {"files", {{"ui", ui_v1}}},
    };
    ok(*s, "program.create", {{"id", "ui_prog"}, {"inline", inline_piece}, {"panel", "inspector"}});
    {
        const blueprint::Blueprint bp = s->open_blueprint()->blueprint;
        REQUIRE(bp.pieces.size() == 1);
        const blueprint::Program* prog = bp.find_program("ui_prog");
        REQUIRE(prog != nullptr);
        REQUIRE(prog->piece.has_value());
        CHECK(prog->piece->from == blueprint::PieceFrom::inline_piece);
        CHECK_FALSE(prog->piece->hash.empty());
    }

    // piece.save moves the inline UI piece into the workspace and repins the program.
    const json saved = ok(*s, "piece.save", {{"name", "metrics_ui"}});
    CHECK(saved["path"] == "pieces/metrics_ui/1");
    CHECK(saved["programs"] == json::array({"ui_prog"}));
    CHECK(fs::exists(ws + "/pieces/metrics_ui/1/ui.luau"));
    CHECK(read_text(ws + "/pieces/metrics_ui/1/ui.luau") == ui_v1);
    {
        const blueprint::Blueprint bp = s->open_blueprint()->blueprint;
        CHECK(bp.pieces.empty());
        CHECK(bp.find_program("ui_prog")->piece->from == blueprint::PieceFrom::workspace);
    }

    // piece.update writes version 2 of the workspace UI piece.
    const std::string ui_v2 =
        "--!strict\n"
        "local function draw(_ctx: UiContext): ()\n"
        "    ui.text(\"metrics v2\")\n"
        "end\n"
        "return { draw = draw }\n";
    json updated_piece = inline_piece;
    updated_piece["files"]["ui"] = ui_v2;
    const json upd = ok(*s, "piece.update", {{"piece", updated_piece}});
    CHECK(upd["version"] == 2);
    CHECK(upd["path"] == "pieces/metrics_ui/2");
    CHECK(upd["hash"] != saved["hash"]);
    CHECK(read_text(ws + "/pieces/metrics_ui/2/ui.luau") == ui_v2);
}

TEST_CASE("programs: Session::approve_foreign_piece approves foreign UI pieces with person-only gate and undo") {
    const std::string ws = fresh_dir("foreign_ui_review") + "/workspace";
    const std::string ui_src =
        "--!strict\n"
        "local function draw(_ctx: UiContext): ()\n"
        "    ui.text(\"reviewed ok\")\n"
        "end\n"
        "return { draw = draw }\n";

    blueprint::Piece piece;
    piece.name = "foreign_ui_card";
    piece.version = 1;
    piece.ui = blueprint::Ui{4.0};
    piece.files["ui.luau"] = ui_src;
    const std::string hash = programs::piece_hash(piece);
    const std::string hash_hex = hash.substr(7);

    blueprint::Blueprint bp;
    bp.version = 4;
    bp.provenance.foreign = true;
    bp.provenance.from = "external";
    blueprint::Panel panel;
    panel.id = "ui_panel";
    panel.primitive = blueprint::Primitive::ui;
    bp.panels.push_back(panel);
    bp.pieces.push_back(piece);
    blueprint::Program prog;
    prog.id = "ui_prog";
    prog.panel = "ui_panel";
    prog.piece = blueprint::PieceRef{"foreign_ui_card", 1, hash, blueprint::PieceFrom::inline_piece};
    bp.programs.push_back(prog);

    auto s = open_session(ws);
    write_text(ws + "/foreign_ui.blueprint.toml", blueprint::to_toml(bp));
    ok(*s, "blueprint.open", {{"path", "foreign_ui.blueprint.toml"}});

    // Initially in review: program.status reports review and viewer_ui_piece strips source.
    const json st0 = ok(*s, "program.status");
    REQUIRE(st0["programs"].size() == 1);
    CHECK(st0["programs"][0]["state"] == "review");

    ViewerInputs vin;
    vin.library = &PieceLibrary::builtin();
    vin.workspace = ws;
    vin.values = &s->values();
    vin.history = &s->history();
    const json v0 = viewer_ui_piece(s->open_blueprint()->blueprint, "ui_panel", vin, nullptr);
    CHECK(v0["state"] == "review");
    CHECK(v0["error"]["code"] == "program.needs_review");
    CHECK(v0["source"] == "");

    // Agent and MCP callers cannot invoke provenance.approve.
    const json approve_args = {{"target", "program:ui_prog"}, {"sha256", hash_hex}};
    CHECK(err(*s, "provenance.approve", approve_args, CommandOrigin::agent) == "command.not_allowed");
    CHECK(err(*s, "provenance.approve", approve_args, CommandOrigin::mcp) == "command.not_allowed");

    // Person approves via Session::approve_foreign_piece -> reviewed entry written and source exposed.
    const Error app_err = s->approve_foreign_piece("program:ui_prog", hash);
    REQUIRE_MESSAGE(app_err.ok(), app_err.code << ": " << app_err.message);
    {
        const blueprint::Blueprint cur = s->open_blueprint()->blueprint;
        REQUIRE(cur.provenance.reviewed.size() == 1);
        CHECK(cur.provenance.reviewed[0].target == "program:ui_prog");
        CHECK(cur.provenance.reviewed[0].sha256 == hash_hex);
    }
    const json v1 = viewer_ui_piece(s->open_blueprint()->blueprint, "ui_panel", vin, nullptr);
    CHECK(v1["state"] == "ready");
    CHECK(v1["source"] == ui_src);

    // Undo reverts approval back to review with source stripped; redo restores ready.
    ok(*s, "history.undo");
    CHECK(s->open_blueprint()->blueprint.provenance.reviewed.empty());
    const json v_undo = viewer_ui_piece(s->open_blueprint()->blueprint, "ui_panel", vin, nullptr);
    CHECK(v_undo["state"] == "review");
    CHECK(v_undo["source"] == "");

    ok(*s, "history.redo");
    REQUIRE(s->open_blueprint()->blueprint.provenance.reviewed.size() == 1);
    const json v_redo = viewer_ui_piece(s->open_blueprint()->blueprint, "ui_panel", vin, nullptr);
    CHECK(v_redo["state"] == "ready");
    CHECK(v_redo["source"] == ui_src);
}
