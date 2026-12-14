// Tests of what panel.data gives the browser's blueprint page for the programs of
// a scene panel and for a control of the layout (panel_data.h,
// panel_data_viewer.cpp): the instance form of a library, workspace-less and
// inline piece with its newest resource, the review state of a foreign blueprint,
// a pin with another hash, the state of each control from the run and the
// session's values, and panel.data of a control from the viewer origin.
#include "caliper_codes.gen.h"
#include <caliper_builder/programs/pieces.h>
#include <caliper_builder/programs/sandbox.h>
#include <caliper_builder/session/history.h>
#include <caliper_builder/session/panel_data.h>
#include <caliper_builder/session/piece_commands.h>
#include <caliper_builder/session/run_control.h>
#include <caliper_builder/session/session.h>
#include <caliper_builder/session/values.h>
#include <caliper_builder/blueprint/format.h>

#include <doctest/doctest.h>

#include <cstring>
#include <limits>

#include "helpers.h"
#include "parquet_writer.h"

using namespace caliper_builder;
using namespace session_test;
using nlohmann::json;

namespace {

namespace sp = caliper_builder::blueprint;

// The library's points@1, pinned with its hash, drawing in the scene panel "world".
sp::Blueprint points_blueprint(const std::string& hash) {
    sp::Blueprint s;
    s.version = 4;
    sp::Panel world;
    world.id = "world";
    world.primitive = sp::Primitive::scene;
    s.panels.push_back(world);
    sp::Program p;
    p.id = "dots";
    p.piece = sp::PieceRef{"points", 1, hash, sp::PieceFrom::library};
    p.panel = "world";
    p.bind["positions"] = "live:emb.act";
    p.params["size"] = 3.0;
    s.programs.push_back(p);
    return s;
}

std::string library_hash() {
    const FoundPiece f = find_piece(PieceLibrary::builtin(), "", sp::Blueprint{}, sp::PieceFrom::library, "points", 1);
    REQUIRE_FALSE(f.error);
    return programs::piece_hash(f.piece);
}

ResourceVersion version(std::int64_t step, std::uint8_t fill) {
    ResourceVersion v;
    v.step = step;
    v.count = 2;
    v.stride = 24;
    v.bytes = std::make_shared<const std::vector<std::uint8_t>>(48, fill);
    return v;
}

struct FakeRun final : RunControl {
    RunState st;
    std::vector<Intervention> ivs;
    RunState state() override { return st; }
    Error set_param(const std::string&, const json&) override { return {}; }
    Error run_action(const std::string&) override { return {}; }
    Error pause(RunPauseOp, std::int64_t) override { return {}; }
    bool interventions_supported() override { return true; }
    std::vector<Intervention> interventions() override { return ivs; }
};

}  // namespace

TEST_CASE("a scene panel's library piece goes to the viewer in its instance form, with its newest resource") {
    const std::string hash = library_hash();
    const sp::Blueprint s = points_blueprint(hash);
    StepHistory history;
    history.configure(s);   // the open blueprint's instances, whose resources it keeps
    ViewerInputs in;
    in.library = &PieceLibrary::builtin();
    in.history = &history;
    std::string d0;
    json out = viewer_programs(s, "world", in, &d0);
    REQUIRE(out.size() == 1);
    CHECK(out[0]["id"] == "dots");
    CHECK(out[0]["state"] == "ready");
    CHECK(out[0]["error"].is_null());
    const json& inst = out[0]["instance"];
    CHECK(inst["op"] == "set");
    CHECK(inst["piece"]["hash"] == hash);
    CHECK(inst["panel"] == "world");
    CHECK(inst["params"]["size"] == 3.0);
    CHECK_FALSE(inst["draw"].get<std::string>().empty());
    CHECK(inst["manifest"].is_object());
    CHECK(out[0]["resources"].empty());
    CHECK(d0.size() == 16);
    // Another panel holds none of it.
    CHECK(viewer_programs(s, "other", in, nullptr).empty());

    // The newest version at a live cursor, in base64, and a new digest.
    history.append_resource("dots", "points", 0, {}, version(5, 1));
    history.append_resource("dots", "points", 0, {}, version(9, 2));
    std::string d1;
    out = viewer_programs(s, "world", in, &d1);
    REQUIRE(out[0]["resources"].size() == 1);
    const json& r = out[0]["resources"][0];
    CHECK(r["resource"] == "points");
    CHECK(r["step"] == 9);
    CHECK(r["count"] == 2);
    CHECK(r["stride"] == 24);
    CHECK(r["base64"].get<std::string>().rfind("AgIC", 0) == 0);
    CHECK(d1 != d0);
}

TEST_CASE("viewer resource versions preserve typed metadata and replacements at the same step") {
    const FoundPiece found = find_piece(PieceLibrary::builtin(), "", sp::Blueprint{}, sp::PieceFrom::library, "points", 1);
    REQUIRE_FALSE(found.error);
    sp::Piece piece = found.piece;
    piece.name = "typed_points";
    sp::Resource narrow;
    narrow.id = "narrow";
    narrow.kind = sp::ResourceKind::buffer;
    narrow.layout.element = "u16";
    narrow.count = 8;
    piece.resources.push_back(narrow);
    sp::Resource texture;
    texture.id = "texture";
    texture.kind = sp::ResourceKind::texture;
    texture.format = "r32uint";
    texture.width = 2;
    texture.height = 2;
    piece.resources.push_back(texture);
    piece.hash.clear();
    piece.hash = programs::piece_hash(piece);
    sp::Blueprint blueprint = points_blueprint(piece.hash);
    blueprint.pieces.push_back(piece);
    blueprint.programs[0].piece = sp::PieceRef{piece.name, 1, piece.hash, sp::PieceFrom::inline_piece};
    StepHistory history;
    history.configure(blueprint);
    ResourceVersion n;
    n.step = 9;
    n.count = 2;
    n.stride = 4;
    n.elements = 3;
    n.bytes = std::make_shared<const std::vector<std::uint8_t>>(8, 1);
    history.append_resource("dots", "narrow", 0, {}, n);
    ResourceVersion image;
    image.step = 9;
    image.count = 4;
    image.stride = 4;
    image.width = image.height = 2;
    image.format = "r32uint";
    image.bytes = std::make_shared<const std::vector<std::uint8_t>>(16, 0);
    history.append_resource("dots", "texture", 0, {}, image);
    ViewerInputs in;
    in.library = &PieceLibrary::builtin();
    in.history = &history;
    std::string first_digest;
    json out = viewer_programs(blueprint, "world", in, &first_digest);
    REQUIRE(out[0]["resources"].size() == 2);
    CHECK(out[0]["resources"][0]["elements"] == 3);
    CHECK(out[0]["resources"][1]["format"] == "r32uint");
    CHECK(out[0]["resources"][1]["width"] == 2);
    CHECK(out[0]["resources"][1]["height"] == 2);
    const auto first_version = out[0]["resources"][1]["version"];
    auto changed = std::make_shared<std::vector<std::uint8_t>>(16, 0);
    (*changed)[0] = 1; // The unchanged tail cannot identify this replacement.
    image.bytes = changed;
    history.append_resource("dots", "texture", 0, {}, image);
    std::string next_digest;
    out = viewer_programs(blueprint, "world", in, &next_digest);
    CHECK(out[0]["resources"][1]["version"] != first_version);
    CHECK(next_digest != first_digest);
}

TEST_CASE("a foreign blueprint's program stays in review for the viewer, and a wrong pin is refused, without files") {
    const std::string hash = library_hash();
    ViewerInputs in;
    in.library = &PieceLibrary::builtin();

    sp::Blueprint foreign = points_blueprint(hash);
    foreign.provenance.foreign = true;
    json out = viewer_programs(foreign, "world", in, nullptr);
    REQUIRE(out.size() == 1);
    CHECK(out[0]["state"] == "review");
    CHECK(out[0]["error"]["code"] == "program.needs_review");
    CHECK(out[0]["instance"].is_null());
    CHECK(out[0]["resources"].empty());

    // Reviewed: it goes out.
    sp::ReviewedSource rp;
    rp.target = sp::program_target(foreign.programs[0]);
    rp.sha256 = hash.substr(7);
    foreign.provenance.reviewed.push_back(rp);
    CHECK(viewer_programs(foreign, "world", in, nullptr)[0]["state"] == "ready");

    const std::string other = "sha256:" + std::string(64, '0');
    out = viewer_programs(points_blueprint(other), "world", in, nullptr);
    CHECK(out[0]["state"] == "refused");
    CHECK(out[0]["instance"].is_null());
    CHECK(out[0]["error"]["code"] == "piece.hash_mismatch");

    sp::Blueprint missing = points_blueprint(hash);
    missing.programs[0].piece->name = "no_such_piece";
    out = viewer_programs(missing, "world", in, nullptr);
    CHECK(out[0]["state"] == "refused");
    CHECK(out[0]["instance"].is_null());
}

TEST_CASE("an inline piece goes to the viewer from the blueprint itself") {
    const FoundPiece f = find_piece(PieceLibrary::builtin(), "", sp::Blueprint{}, sp::PieceFrom::library, "points", 1);
    REQUIRE_FALSE(f.error);
    sp::Piece inline_piece = f.piece;
    inline_piece.name = "my_points";
    inline_piece.hash.clear();
    const std::string hash = programs::piece_hash(inline_piece);
    inline_piece.hash = hash;
    sp::Blueprint s = points_blueprint(hash);
    s.pieces.push_back(inline_piece);
    s.programs[0].piece = sp::PieceRef{"my_points", 1, hash, sp::PieceFrom::inline_piece};
    ViewerInputs in;
    in.library = &PieceLibrary::builtin();
    const json out = viewer_programs(s, "world", in, nullptr);
    REQUIRE(out.size() == 1);
    CHECK(out[0]["state"] == "ready");
    CHECK(out[0]["piece"]["from"] == "inline");
    CHECK(out[0]["instance"]["piece"]["name"] == "my_points");
}

TEST_CASE("a control shows the run's and the session's state to the viewer, which cannot change it") {
    sp::Blueprint s;
    s.version = 4;
    sp::Control pause;
    pause.id = "pause";
    pause.kind = sp::ControlKind::button;
    pause.title = "Pause Run";
    pause.bind = "run:pause";
    ViewerInputs in;
    // No run: disabled, and why.
    json r = control_data_result(s, pause, in, nullptr, "v1");
    CHECK(r["primitive"] == "control");
    CHECK(r["version"] == "v1");
    CHECK(r["data"]["enabled"] == false);
    CHECK(r["data"]["why"] == "No script is attached.");
    CHECK(r["data"]["text"] == "Pause");
    // Attached paused run: shows Resume and viewer read-only explanation.
    FakeRun run;
    run.st.attached = true;
    run.st.control = true;
    run.st.state = "paused";
    r = control_data_result(s, pause, in, &run, "v2");
    CHECK(r["data"]["enabled"] == false);
    CHECK(r["data"]["text"] == "Resume");
    CHECK(r["data"]["why"].get<std::string>().find("only reads") != std::string::npos);

    // A slider bound to a value: the session's value, else its start.
    sp::Control lr;
    lr.id = "lr";
    lr.kind = sp::ControlKind::slider;
    lr.bind = "value";
    lr.options.min = 0.0;
    lr.options.max = 1.0;
    lr.options.value = 0.25;
    s.controls.push_back(lr);
    r = control_data_result(s, lr, in, nullptr, "");
    CHECK(r["data"]["value"] == 0.25);
    CHECK(r["data"]["min"] == 0.0);
    CHECK(r["data"]["max"] == 1.0);
    CHECK(r["data"]["enabled"] == false);
}

TEST_CASE("panel.data answers a control of the layout to the viewer origin, versioned") {
    const std::string ws = fresh_dir("viewer-controls") + "/workspace";
    std::unique_ptr<Session> s = open_session(ws);
    ok(*s, "blueprint.new");
    ok(*s, "blueprint.set_text", {{"text", R"toml(caliper_blueprint = 4
[[control]]
id = "lr"
kind = "slider"
bind = "value"
options = { min = 0.0, max = 2.0, value = 0.5 }
)toml"}});
    ok(*s, "instrument.save", {{"id", "ctl"}});
    const json a = ok(*s, "panel.data", {{"instrument", "ctl"}, {"panel", "lr"}}, CommandOrigin::viewer);
    CHECK(a["primitive"] == "control");
    CHECK(a["data"]["kind"] == "slider");
    CHECK(a["data"]["value"] == 0.5);
    CHECK(a["data"]["enabled"] == false);
    const json b = ok(*s, "panel.data", {{"instrument", "ctl"}, {"panel", "lr"}, {"known", a["version"]}}, CommandOrigin::viewer);
    CHECK(b["unchanged"] == true);
    // The viewer still may not set it.
    const auto set = invoke(*s, "control.set", {{"id", "lr"}, {"value", 1.0}}, CommandOrigin::viewer);
    CHECK_FALSE(set.ok);
    CHECK(set.error.code == "command.not_allowed");
    const auto none = invoke(*s, "panel.data", {{"instrument", "ctl"}, {"panel", "nothing"}}, CommandOrigin::viewer);
    CHECK_FALSE(none.ok);
    CHECK(none.error.code == "panel.not_found");
    // blueprint.get says whether the app has the instrument open, which a viewer cannot change.
    CHECK(ok(*s, "blueprint.get", {{"instrument", "ctl"}}, CommandOrigin::viewer)["open_in_app"] == true);
    ok(*s, "blueprint.new");
    CHECK(ok(*s, "blueprint.get", {{"instrument", "ctl"}}, CommandOrigin::viewer)["open_in_app"] == false);
    const auto reopen = invoke(*s, "instrument.open", {{"id", "ctl"}}, CommandOrigin::viewer);
    CHECK_FALSE(reopen.ok);
    CHECK(reopen.error.code == "command.not_allowed");
}

TEST_CASE("viewer slider control reports current script parameter value") {
    sp::Blueprint s;
    sp::Control lr;
    lr.id = "lr";
    lr.kind = sp::ControlKind::slider;
    lr.bind = "param:lr";
    s.controls.push_back(lr);
    ViewerInputs in;
    FakeRun run;
    run.st.attached = true;
    RunParam param;
    param.name = "lr";
    param.type = "number";
    param.value = 0.01;
    run.st.params.push_back(param);
    CHECK(control_data_result(s, lr, in, &run, "")["data"]["value"] == 0.01);
    run.st.params.back().pending = 0.05;
    CHECK(control_data_result(s, lr, in, &run, "")["data"]["value"] == 0.05);
    run.st.params.clear();
    CHECK(control_data_result(s, lr, in, &run, "")["data"]["value"].is_null());
}

TEST_CASE("viewer_ui_piece and panel.data deliver ui_piece, series, states, and version invalidation") {
    sp::Piece piece;
    piece.name = "viewer_ui_test";
    piece.version = 1;
    piece.ui = sp::Ui{4.0};
    sp::PieceParam pp;
    pp.name = "scale";
    pp.default_value = 2.0;
    piece.params.push_back(pp);
    piece.files["ui.luau"] =
        "--!strict\nlocal function draw(ctx: UiContext): ()\n    ui.text(\"ok\")\nend\nreturn { draw = draw }\n";
    const std::string hash = programs::piece_hash(piece);

    sp::Blueprint s;
    s.version = 4;
    sp::StateVar sv;
    sv.id = "gain";
    sv.type = sp::StateType::number;
    sv.default_value = 1.25;
    s.states.push_back(sv);
    sp::Panel panel;
    panel.id = "ui_panel";
    panel.primitive = sp::Primitive::ui;
    s.panels.push_back(panel);
    s.pieces.push_back(piece);
    sp::Program prog;
    prog.id = "ui_prog";
    prog.title = "UI Program";
    prog.piece = sp::PieceRef{"viewer_ui_test", 1, hash, sp::PieceFrom::inline_piece};
    prog.panel = "ui_panel";
    prog.params["scale"] = 3.5;
    s.programs.push_back(prog);

    ViewerInputs in;
    in.library = &PieceLibrary::builtin();
    std::string d0;
    json ui = viewer_ui_piece(s, "ui_panel", in, &d0);
    REQUIRE(ui.is_object());
    CHECK(ui["id"] == "ui_prog");
    CHECK(ui["title"] == "UI Program");
    CHECK(ui["state"] == "ready");
    CHECK(ui["error"].is_null());
    CHECK(ui["frame_ms"] == 4.0);
    CHECK(ui["params"]["scale"] == 3.5);
    CHECK(ui["piece"]["hash"] == hash);
    CHECK(ui["source"] == piece.files["ui.luau"]);
    CHECK_FALSE(ui.contains("modules"));
    CHECK(d0.size() == 16);
    CHECK(viewer_ui_piece(s, "other_panel", in, nullptr).is_null());

    // Hash mismatch refuses and strips source.
    sp::Blueprint bad_hash = s;
    bad_hash.programs[0].piece->hash = "sha256:" + std::string(64, '0');
    json refused = viewer_ui_piece(bad_hash, "ui_panel", in, nullptr);
    CHECK(refused["state"] == "refused");
    CHECK(refused["error"]["code"] == programs::kPieceHashMismatch);
    CHECK(refused["source"] == "");

    // Unreviewed foreign blueprint enters review and strips source.
    sp::Blueprint foreign = s;
    foreign.provenance.foreign = true;
    json review = viewer_ui_piece(foreign, "ui_panel", in, nullptr);
    CHECK(review["state"] == "review");
    CHECK(review["error"]["code"] == "program.needs_review");
    CHECK(review["source"] == "");

    // Full Session panel.data returns series, states, step, ui_piece, and invalidates version on state.set.
    const std::string ws = fresh_dir("ui-panel-data") + "/workspace";
    std::unique_ptr<Session> ses = open_session(ws);
    ok(*ses, "blueprint.new");
    ok(*ses, "blueprint.set_text", {{"text", sp::to_toml(s)}});
    const json p0 = ok(*ses, "panel.data", {{"panel", "ui_panel"}}, CommandOrigin::viewer);
    CHECK(p0["primitive"] == "ui");
    CHECK(p0["error"].is_null());
    CHECK(p0["state"].is_null());
    REQUIRE(p0["data"].is_object());
    CHECK(p0["data"]["series"].is_object());
    CHECK(p0["data"]["states"]["gain"] == 1.25);
    CHECK(p0["data"]["ui_piece"]["state"] == "ready");
    CHECK(p0["data"]["ui_piece"]["source"] == piece.files["ui.luau"]);

    const json same = ok(*ses, "panel.data", {{"panel", "ui_panel"}, {"known", p0["version"]}}, CommandOrigin::viewer);
    CHECK(same["unchanged"] == true);

    ok(*ses, "state.set", {{"id", "gain"}, {"value", 2.5}});
    const json p1 = ok(*ses, "panel.data", {{"panel", "ui_panel"}, {"known", p0["version"]}}, CommandOrigin::viewer);
    CHECK(p1["unchanged"] == false);
    CHECK(p1["version"] != p0["version"]);
    CHECK(p1["data"]["states"]["gain"] == 2.5);

    // The run state of an attached script reaches the page, and a change of it invalidates the version.
    CHECK_FALSE(p1["data"].contains("run_state"));
    FakeRun run;
    run.st.attached = true;
    run.st.state = "none";
    ses->set_run_control(&run);
    const json paused = ok(*ses, "panel.data", {{"panel", "ui_panel"}, {"known", p1["version"]}}, CommandOrigin::viewer);
    CHECK(paused["unchanged"] == false);
    CHECK(paused["data"]["run_state"] == "none");
    run.st.state = "paused";
    const json paused2 = ok(*ses, "panel.data", {{"panel", "ui_panel"}, {"known", paused["version"]}}, CommandOrigin::viewer);
    CHECK(paused2["unchanged"] == false);
    CHECK(paused2["data"]["run_state"] == "paused");
    run.st.state = "running";
    const json running = ok(*ses, "panel.data", {{"panel", "ui_panel"}, {"known", paused2["version"]}}, CommandOrigin::viewer);
    CHECK(running["unchanged"] == false);
    CHECK(running["data"]["run_state"] == "running");
    run.st.attached = false;
    const json detached = ok(*ses, "panel.data", {{"panel", "ui_panel"}, {"known", running["version"]}}, CommandOrigin::viewer);
    CHECK(detached["unchanged"] == false);
    CHECK_FALSE(detached["data"].contains("run_state"));
    // Attached, but the panel's instrument is not the open document: the page gets no run state.
    // The open document is saved as a real instrument, and a new document then replaces it, so that the
    // saved instrument answers and is not the open one.
    run.st.attached = true;
    ok(*ses, "instrument.save", {{"id", "ui-saved"}});
    ok(*ses, "blueprint.new");
    ok(*ses, "blueprint.set_text", {{"text", sp::to_toml(s)}});
    const json other = ok(*ses, "panel.data", {{"panel", "ui_panel"}, {"instrument", "ui-saved"}}, CommandOrigin::viewer);
    CHECK(other["primitive"] == "ui");
    CHECK(other["data"]["ui_piece"]["state"] == "ready");
    CHECK_FALSE(other["data"].contains("run_state"));
    // The same panel of the open document, asked without an instrument, still carries it.
    const json open_doc = ok(*ses, "panel.data", {{"panel", "ui_panel"}}, CommandOrigin::viewer);
    CHECK(open_doc["data"]["run_state"] == "running");
    ses->set_run_control(nullptr);
}

TEST_CASE("viewer_ui_piece lists the piece's modules by name and hash") {
    auto make = [](const std::string& bytes, std::string* hash) {
        sp::Piece piece;
        piece.name = "viewer_mod_test";
        piece.version = 1;
        piece.ui = sp::Ui{4.0};
        piece.files["ui.luau"] = "--!strict\nlocal function draw(ctx: UiContext): ()\nend\nreturn { draw = draw }\n";
        if (!bytes.empty()) {
            piece.modules.push_back(sp::PieceModule{"layout", "modules/layout.wasm", 1});
            piece.files["modules/layout.wasm"] = bytes;
        }
        *hash = programs::piece_hash(piece);
        sp::Blueprint s;
        s.version = 4;
        sp::Panel panel;
        panel.id = "ui_panel";
        panel.primitive = sp::Primitive::ui;
        s.panels.push_back(panel);
        s.pieces.push_back(piece);
        sp::Program prog;
        prog.id = "ui_prog";
        prog.piece = sp::PieceRef{"viewer_mod_test", 1, *hash, sp::PieceFrom::inline_piece};
        prog.panel = "ui_panel";
        s.programs.push_back(prog);
        return s;
    };
    ViewerInputs in;
    in.library = &PieceLibrary::builtin();
    const std::string wasm("\0asm\1\0\0\0 one", 12);
    const std::string wasm2("\0asm\1\0\0\0 two", 12);
    std::string h1, h2, h0, hash;
    const json with = viewer_ui_piece(make(wasm, &hash), "ui_panel", in, &h1);
    REQUIRE(with["state"] == "ready");
    REQUIRE(with["modules"].is_array());
    REQUIRE(with["modules"].size() == 1);
    CHECK(with["modules"][0]["name"] == "layout");
    CHECK(with["modules"][0]["hash"] == programs::sha256_hex(wasm));
    CHECK(with["modules"][0]["hash"].get<std::string>().size() == 64);
    // A changed module changes the panel version.
    const json other = viewer_ui_piece(make(wasm2, &hash), "ui_panel", in, &h2);
    CHECK(other["modules"][0]["hash"] == programs::sha256_hex(wasm2));
    CHECK(h1 != h2);
    // A piece without modules has no key.
    const json none = viewer_ui_piece(make("", &hash), "ui_panel", in, &h0);
    REQUIRE(none["state"] == "ready");
    CHECK_FALSE(none.contains("modules"));
}

TEST_CASE("viewer_ui_piece refuses a piece with modules in a foreign blueprint") {
    sp::Piece piece;
    piece.name = "viewer_mod_foreign";
    piece.version = 1;
    piece.ui = sp::Ui{4.0};
    piece.files["ui.luau"] = "--!strict\nlocal function draw(ctx: UiContext): ()\nend\nreturn { draw = draw }\n";
    piece.modules.push_back(sp::PieceModule{"layout", "modules/layout.wasm", 1});
    piece.files["modules/layout.wasm"] = std::string("\0asm\1\0\0\0", 8);
    const std::string hash = programs::piece_hash(piece);
    sp::Blueprint s;
    s.version = 4;
    s.provenance.foreign = true;
    sp::Panel panel;
    panel.id = "ui_panel";
    panel.primitive = sp::Primitive::ui;
    s.panels.push_back(panel);
    s.pieces.push_back(piece);
    sp::Program prog;
    prog.id = "ui_prog";
    prog.piece = sp::PieceRef{"viewer_mod_foreign", 1, hash, sp::PieceFrom::inline_piece};
    prog.panel = "ui_panel";
    s.programs.push_back(prog);
    ViewerInputs in;
    in.library = &PieceLibrary::builtin();
    std::string digest;
    const json ui = viewer_ui_piece(s, "ui_panel", in, &digest);
    CHECK(ui["state"] == "refused");
    CHECK(ui["error"]["code"] == caliper_codes::kProgramUiModulesForeign);
    CHECK_FALSE(ui.contains("modules"));
}

TEST_CASE("encode_ui and viewer_ui_piece deliver tensors, tables, cursor-scrubbed resources, and selections") {
    // 1. Direct panel_data_result check for tensors (normal + truncated) and tables (table + column + truncated).
    sp::Blueprint enc_bp;
    enc_bp.version = 4;
    sp::Panel enc_panel;
    enc_panel.id = "ui_data";
    enc_panel.primitive = sp::Primitive::ui;
    enc_bp.panels.push_back(enc_panel);

    PanelData pd;
    pd.panel = "ui_data";
    pd.primitive = sp::Primitive::ui;

    // Rank-2 tensor slot.
    SlotData t_slot;
    t_slot.slot = "weights";
    t_slot.kind = SlotData::Kind::tensor;
    const std::vector<float> wvals = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f};
    std::vector<std::uint8_t> wbytes(wvals.size() * sizeof(float));
    std::memcpy(wbytes.data(), wvals.data(), wbytes.size());
    TensorResult wr = TensorData::from_bytes(DType::f32, {2, 3}, std::move(wbytes));
    REQUIRE_FALSE(wr.error);
    t_slot.tensor = std::move(wr.tensor);
    pd.slots.push_back(std::move(t_slot));

    // Large tensor exceeding 65,536 values triggers truncation.
    SlotData big_t;
    big_t.slot = "big_weights";
    big_t.kind = SlotData::Kind::tensor;
    TensorResult br = TensorData::allocate(DType::f32, {1000000, 3});
    REQUIRE_FALSE(br.error);
    big_t.tensor = std::move(br.tensor);
    pd.slots.push_back(std::move(big_t));

    // Multi-column table exceeding 1,024 rows triggers truncation.
    SlotData tbl_slot;
    tbl_slot.slot = "metrics";
    tbl_slot.kind = SlotData::Kind::table;
    tbl_slot.columns = {{"step", "BIGINT"}, {"loss", "DOUBLE"}, {"tag", "VARCHAR"}};
    for (int i = 0; i < 1030; ++i)
        tbl_slot.values.push_back(json::array({i, 1.0 / (i + 1), "row" + std::to_string(i)}));
    pd.slots.push_back(std::move(tbl_slot));

    // Single column slot becomes a 1-column table.
    SlotData col_slot;
    col_slot.slot = "loss_col";
    col_slot.column = "loss";
    col_slot.kind = SlotData::Kind::column;
    col_slot.columns = {{"loss", "DOUBLE"}};
    col_slot.values = json::array({0.9, 0.4, 0.2});
    pd.slots.push_back(std::move(col_slot));

    const json encoded = panel_data_result(enc_bp, pd, 1);
    REQUIRE(encoded["error"].is_null());
    REQUIRE(encoded["state"].is_null());
    REQUIRE(encoded["data"].is_object());

    const json& tensors = encoded["data"]["tensors"];
    REQUIRE(tensors.contains("weights"));
    CHECK(tensors["weights"]["shape"] == json::array({2, 3}));
    CHECK(tensors["weights"]["dtype"] == "f32");
    CHECK(tensors["weights"]["truncated"] == false);
    CHECK(tensors["weights"]["values"]["dtype"] == "f64");
    CHECK(tensors["weights"]["values"]["shape"] == json::array({6}));
    CHECK_FALSE(tensors["weights"]["values"]["base64"].get<std::string>().empty());

    REQUIRE(tensors.contains("big_weights"));
    CHECK(tensors["big_weights"]["truncated"] == true);
    CHECK(tensors["big_weights"]["values"]["shape"] == json::array({65536}));

    const auto& raw = encoded["data"]["raw_sources"];
    CHECK(raw["big_weights"]["shape"] == json::array({1000000, 3}));
    CHECK(raw["big_weights"]["dtype"] == "f32");
    CHECK(raw["big_weights"]["base64"].get_ref<const std::string&>().size() == 16000000);
    CHECK(raw["weights"]["source"] == "weights");

    const json& tables = encoded["data"]["tables"];
    REQUIRE(tables.contains("metrics"));
    CHECK(tables["metrics"]["columns"] == json::array({"step", "loss", "tag"}));
    CHECK(tables["metrics"]["rows"].size() == 1024);
    CHECK(tables["metrics"]["total_rows"] == 1030);
    CHECK(tables["metrics"]["truncated"] == true);
    CHECK(tables["metrics"]["rows"][0] == json::array({0, 1.0, "row0"}));

    REQUIRE(tables.contains("loss_col"));
    CHECK(tables["loss_col"]["columns"] == json::array({"loss"}));
    CHECK(tables["loss_col"]["rows"] == json::array({json::array({0.9}), json::array({0.4}), json::array({0.2})}));
    CHECK(tables["loss_col"]["total_rows"] == 3);
    CHECK(tables["loss_col"]["truncated"] == false);

    // 2. Full Session panel.data check for cursor-scrubbed resources (short, full, bound slot) and selections.
    sp::Piece ui_piece;
    ui_piece.name = "res_ui";
    ui_piece.version = 1;
    ui_piece.ui = sp::Ui{4.0};
    ui_piece.files["ui.luau"] =
        "--!strict\nlocal function draw(_ctx: UiContext): ()\n    ui.text(\"ok\")\nend\nreturn { draw = draw }\n";
    const std::string ui_hash = programs::piece_hash(ui_piece);

    sp::Piece prod_piece;
    prod_piece.name = "prod_scores";
    prod_piece.version = 1;
    sp::Resource score_res;
    score_res.id = "scores";
    score_res.kind = sp::ResourceKind::buffer;
    score_res.layout.type_name = "Score";
    score_res.layout.fields = {{"id", "u32"}, {"weight", "f32"}};
    score_res.count = 8;
    prod_piece.resources.push_back(score_res);
    sp::DerivePass dpass;
    dpass.entry = "run";
    dpass.writes = {"scores"};
    prod_piece.derive = sp::Derive{};
    prod_piece.derive->passes.push_back(dpass);
    prod_piece.files["derive.wgsl"] =
        "@compute @workgroup_size(1) fn run(@builtin(global_invocation_id) id: vec3<u32>) {\n"
        "    scores[0].id = 1u;\n"
        "    scores[0].weight = 0.5;\n"
        "}\n";
    const std::string prod_hash = programs::piece_hash(prod_piece);

    sp::Blueprint bp;
    bp.version = 4;
    sp::Panel ui_panel;
    ui_panel.id = "inspector";
    ui_panel.primitive = sp::Primitive::ui;
    bp.panels.push_back(ui_panel);
    bp.pieces.push_back(ui_piece);
    bp.pieces.push_back(prod_piece);

    sp::Program prod_prog;
    prod_prog.id = "producer";
    prod_prog.piece = sp::PieceRef{"prod_scores", 1, prod_hash, sp::PieceFrom::inline_piece};
    bp.programs.push_back(prod_prog);

    sp::Program ui_prog;
    ui_prog.id = "ui_prog";
    ui_prog.piece = sp::PieceRef{"res_ui", 1, ui_hash, sp::PieceFrom::inline_piece};
    ui_prog.panel = "inspector";
    ui_prog.bind["ext_scores"] = "program:producer/scores";
    bp.programs.push_back(ui_prog);

    const std::string ws = fresh_dir("ui-panel-resources-picks") + "/workspace";
    std::unique_ptr<Session> ses = open_session(ws);
    ok(*ses, "blueprint.new");
    ok(*ses, "blueprint.set_text", {{"text", sp::to_toml(bp)}});

    auto make_score_ver = [](std::int64_t step, std::uint32_t id_val, float w_val) {
        ResourceVersion v;
        v.step = step;
        v.count = 1;
        v.stride = 8;
        auto bytes = std::make_shared<std::vector<std::uint8_t>>(8, 0);
        std::memcpy(bytes->data(), &id_val, 4);
        std::memcpy(bytes->data() + 4, &w_val, 4);
        v.bytes = std::move(bytes);
        return v;
    };
    const std::vector<ResourceField> score_fields = {{"id", "u32", 0}, {"weight", "f32", 4}};
    ses->history().append_resource("producer", "scores", 0, score_fields, make_score_ver(10, 7, 0.25f));
    ses->history().append_resource("producer", "scores", 0, score_fields, make_score_ver(20, 9, 0.75f));

    // Also append a scalar resource owned directly by ui_prog to check short-name registration.
    auto make_scalar_ver = [](std::int64_t step, float a, float b) {
        ResourceVersion v;
        v.step = step;
        v.count = 2;
        v.stride = 4;
        auto bytes = std::make_shared<std::vector<std::uint8_t>>(8, 0);
        std::memcpy(bytes->data(), &a, 4);
        std::memcpy(bytes->data() + 4, &b, 4);
        v.bytes = std::move(bytes);
        return v;
    };
    ses->history().append_resource("ui_prog", "norms", 0, {{"", "f32", 0}}, make_scalar_ver(20, 1.5f, 2.5f));

    // Live cursor sees latest step (20) under full key, bound slot, and short name.
    const json live = ok(*ses, "panel.data", {{"panel", "inspector"}}, CommandOrigin::viewer);
    const json& live_res = live["data"]["ui_piece"]["resources"];
    REQUIRE(live_res.contains("producer/scores"));
    REQUIRE(live_res.contains("ext_scores"));
    CHECK(live_res["producer/scores"]["step"] == 20);
    CHECK(live_res["producer/scores"]["fields"] == json::array({"id", "weight"}));
    CHECK(live_res["producer/scores"]["values"][0]["id"] == 9);
    CHECK(live_res["producer/scores"]["values"][0]["weight"].get<double>() == doctest::Approx(0.75));
    CHECK(live_res["ext_scores"] == live_res["producer/scores"]);

    REQUIRE(live_res.contains("ui_prog/norms"));
    REQUIRE(live_res.contains("norms"));
    CHECK(live_res["norms"]["values"][0].get<double>() == doctest::Approx(1.5));
    CHECK(live_res["norms"]["values"][1].get<double>() == doctest::Approx(2.5));

    // A browser can read the retained result at 10 while the app stays live at 20.
    const json local = ok(*ses, "panel.data", {{"panel", "inspector"}, {"cursor_step", 10},
                                               {"known", live["version"]}}, CommandOrigin::viewer);
    CHECK(local["unchanged"] == false);
    CHECK(local["data"]["ui_piece"]["resources"]["ext_scores"]["step"] == 10);
    CHECK_FALSE(local["data"]["ui_piece"]["resources"].contains("norms"));
    CHECK(local["data"]["cursor_info"]["step"] == 10);
    CHECK(ses->history().cursor().live);

    // Scrubbing cursor to step 10 invalidates panel.data version and serves step 10 resource values.
    ok(*ses, "cursor.set", {{"live", false}, {"step", 10}});
    const json scrubbed =
        ok(*ses, "panel.data", {{"panel", "inspector"}, {"known", live["version"]}}, CommandOrigin::viewer);
    CHECK(scrubbed["unchanged"] == false);
    CHECK(scrubbed["version"] != live["version"]);
    const json& scrub_res = scrubbed["data"]["ui_piece"]["resources"];
    REQUIRE(scrub_res.contains("producer/scores"));
    CHECK(scrub_res["producer/scores"]["step"] == 10);
    CHECK(scrub_res["producer/scores"]["values"][0]["id"] == 7);
    CHECK(scrub_res["producer/scores"]["values"][0]["weight"].get<double>() == doctest::Approx(0.25));
    CHECK_FALSE(scrub_res.contains("norms"));

    const json following = ok(*ses, "panel.data", {{"panel", "inspector"}, {"cursor_step", nullptr}},
                              CommandOrigin::viewer);
    CHECK(following["data"]["ui_piece"]["resources"]["ext_scores"]["step"] == 20);
    CHECK(ses->history().cursor().step == 10);

    // Updating a panel selection populates ui_piece.selections and invalidates panel.data version.
    ok(*ses, "selection.set", {{"panel", "inspector"}, {"index", 4}});
    const json with_pick =
        ok(*ses, "panel.data", {{"panel", "inspector"}, {"known", scrubbed["version"]}}, CommandOrigin::viewer);
    CHECK(with_pick["unchanged"] == false);
    CHECK(with_pick["version"] != scrubbed["version"]);
    const json& sels = with_pick["data"]["ui_piece"]["selections"];
    REQUIRE(sels.contains("inspector"));
    CHECK(sels["inspector"]["index"] == 4);
}

TEST_CASE("panel.data delivers bound text fields with and without bind.value and invalidates version on updates") {
    // 0. Direct panel_data_result check: a text panel with options.bound_text and neither
    // bind.value nor options.text (or with an all-null value column) is not marked empty.
    {
        sp::Blueprint bp;
        bp.version = 4;
        sp::Panel p;
        p.id = "fmt_only";
        p.primitive = sp::Primitive::text;
        sp::BoundText bt;
        bt.format = "Gain {gain:.2f} | Boosts {boosts:d}";
        sp::Reference gain_ref;
        gain_ref.kind = sp::Reference::Kind::state;
        gain_ref.target = "gain";
        bt.fields["gain"] = gain_ref;
        sp::Reference boosts_ref;
        boosts_ref.kind = sp::Reference::Kind::state;
        boosts_ref.target = "boost_clicks";
        bt.fields["boosts"] = boosts_ref;
        p.options.bound_text = bt;
        bp.panels.push_back(p);

        PanelData empty_pd;
        empty_pd.panel = "fmt_only";
        empty_pd.primitive = sp::Primitive::text;
        const json enc_no_bind = panel_data_result(bp, empty_pd, 1);
        CHECK(enc_no_bind["error"].is_null());
        CHECK(enc_no_bind["state"].is_null());
        REQUIRE(enc_no_bind["data"].is_object());
        CHECK(enc_no_bind["data"]["value"].is_null());

        PanelData null_col_pd = empty_pd;
        SlotData null_slot;
        null_slot.slot = "value";
        null_slot.binding = "null_signal.raw";
        null_slot.kind = SlotData::Kind::column;
        null_slot.values = json::array({nullptr, nullptr});
        null_col_pd.slots.push_back(std::move(null_slot));
        const json enc_null_col = panel_data_result(bp, null_col_pd, 1);
        CHECK(enc_null_col["error"].is_null());
        CHECK(enc_null_col["state"].is_null());
        REQUIRE(enc_null_col["data"].is_object());
        CHECK(enc_null_col["data"]["value"].is_null());
    }

    const std::string root = fresh_dir("bound-text-panel-data");
    const std::string ws = root + "/workspace";
    const std::string pq = root + "/signal.parquet";
    const std::string null_pq = root + "/null_signal.parquet";
    write_parquet(pq, "SELECT * FROM (VALUES (0, 0.25), (1, 0.7452)) AS t(step, raw)");
    write_parquet(null_pq, "SELECT 0 AS step, CAST(NULL AS DOUBLE) AS raw");

    std::unique_ptr<Session> ses = open_session(ws);
    const json imported = ok(*ses, "data.import", {{"paths", {pq, null_pq}}, {"run", true}});
    REQUIRE(imported["refused"].empty());

    FakeRun run;
    run.st.attached = true;
    RunParam scale_param;
    scale_param.name = "demo.scale";
    scale_param.type = "number";
    scale_param.value = 3.0;
    run.st.params.push_back(scale_param);
    ses->set_run_control(&run);

    ok(*ses, "blueprint.new");
    ok(*ses, "blueprint.set_text", {{"text", R"toml(caliper_blueprint = 4

[[source]]
id = "signal"
catalog = "table:signal"

[[source]]
id = "null_signal"
catalog = "table:null_signal"

[[source]]
id = "live_scalar"
catalog = "live:metric.scalar"

[[source]]
id = "live_matrix"
catalog = "live:metric.matrix"

[[state]]
id = "gain"
title = "Gain"
type = "number"
default = 1.5
min = 0.1
max = 4.0

[[state]]
id = "boost_clicks"
title = "Boost Clicks"
type = "integer"
default = 0
min = 0
max = 10000

[[control]]
id = "scale_ctl"
kind = "slider"
bind = "param:demo.scale"
options = { min = 0.0, max = 10.0, value = 1.0 }

[[panel]]
id = "picker_ui"
primitive = "ui"
title = "Picker"

[[panel]]
id = "summary"
primitive = "text"
title = "Shared State"
bind = { value = "signal.raw" }
options = { format = "Latest {value:.3f} | Gain {gain:.2f} | Boosts {boosts:d}", fields = { gain = { state = "gain" }, boosts = { state = "boost_clicks" } } }

[[panel]]
id = "state_only"
primitive = "text"
title = "State Only"
bind = { value = "null_signal.raw" }
options = { format = "Gain {gain:.2f} | Boosts {boosts:d} | Scale {scale:.1f} | Pick {pick:d} | S {sc:.2f} | M {mat:s}", fields = { gain = { state = "gain" }, boosts = { state = "boost_clicks" }, scale = { control = "scale_ctl", default = 0.5 }, pick = { selection = "picker_ui", field = "index", default = -1 }, sc = "live_scalar", mat = "live_matrix" } }
)toml"}});
    ok(*ses, "instrument.save", {{"id", "bound-text-inst"}});

    // 1. Bound text panel WITH bind.value delivers value + fields and updates version on state.set.
    const json s0 = ok(*ses, "panel.data", {{"panel", "summary"}}, CommandOrigin::viewer);
    CHECK(s0["primitive"] == "text");
    CHECK(s0["error"].is_null());
    CHECK(s0["state"].is_null());
    REQUIRE(s0["data"].is_object());
    CHECK(s0["data"]["value"].get<double>() == doctest::Approx(0.7452));
    REQUIRE(s0["data"]["fields"].is_object());
    CHECK(s0["data"]["fields"]["gain"].get<double>() == doctest::Approx(1.5));
    CHECK(s0["data"]["fields"]["boosts"] == 0);

    const json s_same = ok(*ses, "panel.data", {{"panel", "summary"}, {"known", s0["version"]}}, CommandOrigin::viewer);
    CHECK(s_same["unchanged"] == true);

    ok(*ses, "state.set", {{"id", "gain"}, {"value", 2.25}});
    ok(*ses, "state.set", {{"id", "boost_clicks"}, {"value", 3}});
    const json s1 = ok(*ses, "panel.data", {{"panel", "summary"}, {"known", s0["version"]}}, CommandOrigin::viewer);
    CHECK(s1["unchanged"] == false);
    CHECK(s1["version"] != s0["version"]);
    CHECK(s1["data"]["value"].get<double>() == doctest::Approx(0.7452));
    CHECK(s1["data"]["fields"]["gain"].get<double>() == doctest::Approx(2.25));
    CHECK(s1["data"]["fields"]["boosts"] == 3);

    // 2. Bound text panel with null value (no options.text) is NOT marked empty ("No data").
    const json o0 = ok(*ses, "panel.data", {{"panel", "state_only"}}, CommandOrigin::viewer);
    CHECK(o0["primitive"] == "text");
    CHECK(o0["error"].is_null());
    CHECK(o0["state"].is_null());
    REQUIRE(o0["data"].is_object());
    CHECK(o0["data"]["value"].is_null());
    REQUIRE(o0["data"]["fields"].is_object());
    CHECK(o0["data"]["fields"]["gain"].get<double>() == doctest::Approx(2.25));
    CHECK(o0["data"]["fields"]["boosts"] == 3);
    CHECK(o0["data"]["fields"]["scale"].get<double>() == doctest::Approx(3.0));
    CHECK(o0["data"]["fields"]["pick"] == -1);
    CHECK(o0["data"]["fields"]["sc"].is_null());
    CHECK(o0["data"]["fields"]["mat"].is_null());

    const json o_same =
        ok(*ses, "panel.data", {{"panel", "state_only"}, {"known", o0["version"]}}, CommandOrigin::viewer);
    CHECK(o_same["unchanged"] == true);

    // Updating state, selection, control param, and history tensors updates fields and version.
    ok(*ses, "state.set", {{"id", "gain"}, {"value", 3.5}});
    ok(*ses, "selection.set", {{"panel", "picker_ui"}, {"index", 7}});
    run.st.params[0].pending = 4.5;

    TensorResult scalar_tr = TensorData::allocate(DType::f32, {1});
    REQUIRE(scalar_tr.error.ok());
    *reinterpret_cast<float*>(scalar_tr.tensor.mutable_data()) = 1.75f;
    ses->history().append("live:metric.scalar", 5, scalar_tr.tensor);

    TensorResult mat_tr = TensorData::allocate(DType::f32, {2, 3});
    REQUIRE(mat_tr.error.ok());
    ses->history().append("live:metric.matrix", 5, mat_tr.tensor);

    const json o1 = ok(*ses, "panel.data", {{"panel", "state_only"}, {"known", o0["version"]}}, CommandOrigin::viewer);
    CHECK(o1["unchanged"] == false);
    CHECK(o1["version"] != o0["version"]);
    CHECK(o1["data"]["fields"]["gain"].get<double>() == doctest::Approx(3.5));
    CHECK(o1["data"]["fields"]["scale"].get<double>() == doctest::Approx(4.5));
    CHECK(o1["data"]["fields"]["pick"] == 7);
    CHECK(o1["data"]["fields"]["sc"].get<double>() == doctest::Approx(1.75));
    CHECK(o1["data"]["fields"]["mat"] == json{{"shape", {2, 3}}});

    // Non-finite scalar source tensor encodes as "NaN".
    TensorResult nan_tr = TensorData::allocate(DType::f32, {1});
    REQUIRE(nan_tr.error.ok());
    *reinterpret_cast<float*>(nan_tr.tensor.mutable_data()) = std::numeric_limits<float>::quiet_NaN();
    ses->history().append("live:metric.scalar", 6, nan_tr.tensor);
    const json o_nan =
        ok(*ses, "panel.data", {{"panel", "state_only"}, {"known", o1["version"]}}, CommandOrigin::viewer);
    CHECK(o_nan["unchanged"] == false);
    CHECK(o_nan["data"]["fields"]["sc"] == "NaN");

    // 3. Saved instrument read while not open in app falls back to state initial values and ref fallbacks.
    ok(*ses, "blueprint.new");
    const json closed =
        ok(*ses, "panel.data", {{"instrument", "bound-text-inst"}, {"panel", "state_only"}}, CommandOrigin::viewer);
    CHECK(closed["error"].is_null());
    CHECK(closed["state"].is_null());
    REQUIRE(closed["data"].is_object());
    CHECK(closed["data"]["fields"]["gain"].get<double>() == doctest::Approx(1.5));
    CHECK(closed["data"]["fields"]["boosts"] == 0);
    CHECK(closed["data"]["fields"]["pick"] == -1);
    CHECK(closed["data"]["fields"]["sc"].is_null());

    ses->set_run_control(nullptr);
}

// A bound text field reads an evaluation source by the rule of the resolver:
// the newest reply when the source states no history, also at a held cursor,
// and the reply kept at the cursor when it states history
// (docs/builder/time-cursor.md).
TEST_CASE("panel.data gives a bound text the newest evaluation reply at a held cursor, and a stated history its kept reply") {
    std::unique_ptr<Session> ses = open_session(fresh_dir("bound-text-eval") + "/workspace");
    ok(*ses, "blueprint.new");
    ok(*ses, "blueprint.set_text", {{"text", R"toml(caliper_blueprint = 4

[[source]]
id = "loss"
catalog = "live:loss"

[[source]]
id = "score"
catalog = "live:eval.score"

[[source]]
id = "recorded"
catalog = "live:eval.score"
history = 64

[[panel]]
id = "readout"
primitive = "text"
title = "Readout"
options = { format = "Now {now:.2f} | Then {then:.2f}", fields = { now = "score", then = "recorded" } }
)toml"}});
    auto one = [](float v) {
        TensorResult r = TensorData::allocate(DType::f32, {1});
        REQUIRE(r.error.ok());
        *reinterpret_cast<float*>(r.tensor.mutable_data()) = v;
        return r.tensor;
    };
    ses->history().append_view("live:loss", 10, one(0.5f));
    ses->history().append_view("live:eval.score", 10, one(1));
    json d = ok(*ses, "panel.data", {{"panel", "readout"}}, CommandOrigin::viewer);
    CHECK(d["data"]["fields"]["now"].get<double>() == doctest::Approx(1));
    CHECK(d["data"]["fields"]["then"].get<double>() == doctest::Approx(1));

    // The cursor holds at step 10, and the run answers again at step 20.
    ok(*ses, "cursor.set", {{"step", 10}});
    REQUIRE_FALSE(ses->history().cursor().live);
    ses->history().append_view("live:loss", 20, one(0.25f));
    ses->history().append_view("live:eval.score", 20, one(2));
    d = ok(*ses, "panel.data", {{"panel", "readout"}}, CommandOrigin::viewer);
    CHECK(d["data"]["fields"]["now"].get<double>() == doctest::Approx(2));
    CHECK(d["data"]["fields"]["then"].get<double>() == doctest::Approx(1));
}

TEST_CASE("panel.data delivers cursor_info for ui and scene panels, caps steps at 4096, and coerces boolean params") {
    sp::Piece ui_piece;
    ui_piece.name = "cursor_ui_test";
    ui_piece.version = 1;
    ui_piece.ui = sp::Ui{4.0};
    ui_piece.files["ui.luau"] =
        "--!strict\nlocal function draw(_ctx: UiContext): ()\n    ui.text(\"cursor\")\nend\nreturn { draw = draw }\n";
    const std::string ui_hash = programs::piece_hash(ui_piece);
    const std::string pts_hash = library_hash();

    sp::Blueprint bp;
    bp.version = 4;

    sp::Source live_src;
    live_src.id = "live_scalar";
    live_src.catalog = "live:metric.scalar";
    live_src.history = 5000;
    bp.sources.push_back(live_src);

    sp::Panel ui_panel;
    ui_panel.id = "ctrl";
    ui_panel.primitive = sp::Primitive::ui;
    bp.panels.push_back(ui_panel);

    sp::Panel scene_panel;
    scene_panel.id = "world";
    scene_panel.primitive = sp::Primitive::scene;
    bp.panels.push_back(scene_panel);

    bp.pieces.push_back(ui_piece);

    sp::Program ui_prog;
    ui_prog.id = "ctrl_prog";
    ui_prog.piece = sp::PieceRef{"cursor_ui_test", 1, ui_hash, sp::PieceFrom::inline_piece};
    ui_prog.panel = "ctrl";
    bp.programs.push_back(ui_prog);

    sp::Program scene_prog;
    scene_prog.id = "dots";
    scene_prog.piece = sp::PieceRef{"points", 1, pts_hash, sp::PieceFrom::library};
    scene_prog.panel = "world";
    scene_prog.bind["positions"] = "live:emb.act";
    scene_prog.params["size"] = 3.0;
    bp.programs.push_back(scene_prog);

    const std::string ws = fresh_dir("cursor-info-panel-data") + "/workspace";
    std::unique_ptr<Session> ses = open_session(ws);
    ok(*ses, "blueprint.new");
    ok(*ses, "blueprint.set_text", {{"text", sp::to_toml(bp)}});

    // 1. Before any steps are kept, cursor_info is present with has_history = false on both ui and scene panels.
    const json ui0 = ok(*ses, "panel.data", {{"panel", "ctrl"}}, CommandOrigin::viewer);
    const json sc0 = ok(*ses, "panel.data", {{"panel", "world"}}, CommandOrigin::viewer);
    REQUIRE(ui0["data"].contains("cursor_info"));
    REQUIRE(sc0["data"].contains("cursor_info"));
    for (const json* ci : {&ui0["data"]["cursor_info"], &sc0["data"]["cursor_info"]}) {
        CHECK((*ci)["step"] == 0);
        CHECK((*ci)["first"] == 0);
        CHECK((*ci)["latest"] == 0);
        CHECK((*ci)["live"] == true);
        CHECK((*ci)["playing"] == false);
        CHECK((*ci)["speed"].get<double>() == doctest::Approx(10.0));
        CHECK((*ci)["has_history"] == false);
        CHECK((*ci)["steps"] == json::array());
    }

    // 2. Appending kept steps [10, 20, 30] populates cursor_info and invalidates panel.data versions.
    ses->history().append_resource("dots", "points", 0, {}, version(10, 1));
    ses->history().append_resource("dots", "points", 0, {}, version(20, 2));
    ses->history().append_resource("dots", "points", 0, {}, version(30, 3));

    const json ui1 = ok(*ses, "panel.data", {{"panel", "ctrl"}, {"known", ui0["version"]}}, CommandOrigin::viewer);
    const json sc1 = ok(*ses, "panel.data", {{"panel", "world"}, {"known", sc0["version"]}}, CommandOrigin::viewer);
    CHECK(ui1["unchanged"] == false);
    CHECK(sc1["unchanged"] == false);
    for (const json* ci : {&ui1["data"]["cursor_info"], &sc1["data"]["cursor_info"]}) {
        CHECK((*ci)["step"] == 30);
        CHECK((*ci)["first"] == 10);
        CHECK((*ci)["latest"] == 30);
        CHECK((*ci)["live"] == true);
        CHECK((*ci)["playing"] == false);
        CHECK((*ci)["speed"].get<double>() == doctest::Approx(10.0));
        CHECK((*ci)["has_history"] == true);
        CHECK((*ci)["steps"] == json::array({10, 20, 30}));
    }

    // 3. Scrubbing cursor updates cursor_info and invalidates version on both ui and scene panels.
    ok(*ses, "cursor.set", {{"live", false}, {"step", 10}, {"playing", false}, {"speed", 25.0}});
    const json ui2 = ok(*ses, "panel.data", {{"panel", "ctrl"}, {"known", ui1["version"]}}, CommandOrigin::viewer);
    const json sc2 = ok(*ses, "panel.data", {{"panel", "world"}, {"known", sc1["version"]}}, CommandOrigin::viewer);
    CHECK(ui2["unchanged"] == false);
    CHECK(sc2["unchanged"] == false);
    for (const json* ci : {&ui2["data"]["cursor_info"], &sc2["data"]["cursor_info"]}) {
        CHECK((*ci)["step"] == 10);
        CHECK((*ci)["first"] == 10);
        CHECK((*ci)["latest"] == 30);
        CHECK((*ci)["live"] == false);
        CHECK((*ci)["playing"] == false);
        CHECK((*ci)["speed"].get<double>() == doctest::Approx(25.0));
        CHECK((*ci)["has_history"] == true);
        CHECK((*ci)["steps"] == json::array({10, 20, 30}));
    }

    // 4. Kept steps array in cursor_info is capped at 4,096 entries (retaining the newest steps).
    TensorResult tr = TensorData::allocate(DType::f32, {1});
    REQUIRE(tr.error.ok());
    *reinterpret_cast<float*>(tr.tensor.mutable_data()) = 1.0f;
    for (std::int64_t step = 100; step < 4250; ++step) {
        ses->history().append("live:metric.scalar", step, tr.tensor);
    }
    const json ui_cap = ok(*ses, "panel.data", {{"panel", "ctrl"}}, CommandOrigin::viewer);
    const json sc_cap = ok(*ses, "panel.data", {{"panel", "world"}}, CommandOrigin::viewer);
    for (const json* ci : {&ui_cap["data"]["cursor_info"], &sc_cap["data"]["cursor_info"]}) {
        CHECK((*ci)["has_history"] == true);
        CHECK((*ci)["steps"].size() == 4096);
        CHECK((*ci)["steps"].back() == 4249);
    }

    // 5. Boolean state params coerce to 1.0 / 0.0 in viewer_programs and viewer_ui_piece (matching DrawHost).
    sp::Blueprint bool_bp = bp;
    sp::StateVar inv_state;
    inv_state.id = "invert_flag";
    inv_state.type = sp::StateType::boolean;
    inv_state.default_value = true;
    bool_bp.states.push_back(inv_state);

    sp::Reference inv_ref;
    inv_ref.kind = sp::Reference::Kind::state;
    inv_ref.target = "invert_flag";
    bool_bp.programs[0].params["invert"] = inv_ref;
    bool_bp.programs[1].params["size"] = inv_ref;

    ValueStore vals;
    vals.reset(bool_bp);
    ViewerInputs vin;
    vin.library = &PieceLibrary::builtin();
    vin.workspace = ws;
    vin.values = &vals;
    std::string digest;
    const json ui_true = viewer_ui_piece(bool_bp, "ctrl", vin, &digest);
    const json sc_true = viewer_programs(bool_bp, "world", vin, &digest);
    CHECK(ui_true["params"]["invert"] == 1.0);
    CHECK(sc_true[0]["params"]["size"] == 1.0);

    REQUIRE(vals.set_state("invert_flag", json(false), "test", CommandOrigin::ui, nullptr).ok());
    const json ui_false = viewer_ui_piece(bool_bp, "ctrl", vin, &digest);
    const json sc_false = viewer_programs(bool_bp, "world", vin, &digest);
    CHECK(ui_false["params"]["invert"] == 0.0);
    CHECK(sc_false[0]["params"]["size"] == 0.0);
}

TEST_CASE("viewer_ui_piece selects ui program after draw program and panel.data emits programs on ui panels with draw") {
    const std::string pts_hash = library_hash();

    sp::Piece ui_only;
    ui_only.name = "overlay_ui";
    ui_only.version = 1;
    ui_only.ui = sp::Ui{4.0};
    ui_only.files["ui.luau"] =
        "--!strict\nlocal function draw(_ctx: UiContext): ()\n    ui.text(\"overlay\")\nend\nreturn { draw = draw }\n";
    const std::string ui_only_hash = programs::piece_hash(ui_only);

    // 1. Direct Blueprint fixture: [draw]-only program precedes [ui]-only program on the same ui panel.
    sp::Blueprint mixed;
    mixed.version = 4;
    sp::Panel dash;
    dash.id = "dash";
    dash.primitive = sp::Primitive::ui;
    mixed.panels.push_back(dash);
    mixed.pieces.push_back(ui_only);

    sp::Program draw_first;
    draw_first.id = "dots_on_ui";
    draw_first.piece = sp::PieceRef{"points", 1, pts_hash, sp::PieceFrom::library};
    draw_first.panel = "dash";
    draw_first.bind["positions"] = "live:emb.act";
    draw_first.params["size"] = 4.0;
    mixed.programs.push_back(draw_first);

    sp::Program ui_second;
    ui_second.id = "dash_ui";
    ui_second.piece = sp::PieceRef{"overlay_ui", 1, ui_only_hash, sp::PieceFrom::inline_piece};
    ui_second.panel = "dash";
    mixed.programs.push_back(ui_second);

    StepHistory hist;
    hist.configure(mixed);
    hist.append_resource("dots_on_ui", "points", 0, {}, version(7, 3));

    ViewerInputs vin;
    vin.library = &PieceLibrary::builtin();
    vin.history = &hist;

    std::string ui_digest;
    const json ui_sel = viewer_ui_piece(mixed, "dash", vin, &ui_digest);
    REQUIRE(ui_sel.is_object());
    CHECK(ui_sel["id"] == "dash_ui");
    CHECK(ui_sel["state"] == "ready");
    CHECK(ui_sel["source"] == ui_only.files["ui.luau"]);
    CHECK(ui_digest.size() == 16);

    // viewer_programs on a ui panel returns only draw programs and skips [ui]-only pieces.
    std::string prog_digest;
    const json progs = viewer_programs(mixed, "dash", vin, &prog_digest);
    REQUIRE(progs.size() == 1);
    CHECK(progs[0]["id"] == "dots_on_ui");
    CHECK(progs[0]["state"] == "ready");
    CHECK(progs[0]["instance"]["panel"] == "dash");
    CHECK(progs[0]["instance"]["manifest"].is_object());
    CHECK_FALSE(progs[0]["instance"]["draw"].get<std::string>().empty());
    CHECK(progs[0]["params"]["size"] == 4.0);
    REQUIRE(progs[0]["resources"].size() == 1);
    CHECK(progs[0]["resources"][0]["resource"] == "points");
    CHECK(progs[0]["resources"][0]["step"] == 7);
    CHECK(prog_digest.size() == 16);

    // Even when the later [ui] program has a bad hash, viewer_ui_piece selects it and reports hash_mismatch.
    sp::Blueprint bad_ui_hash = mixed;
    bad_ui_hash.programs[1].piece->hash = "sha256:" + std::string(64, '0');
    const json bad_ui_res = viewer_ui_piece(bad_ui_hash, "dash", vin, nullptr);
    CHECK(bad_ui_res["id"] == "dash_ui");
    CHECK(bad_ui_res["state"] == "refused");
    CHECK(bad_ui_res["error"]["code"] == programs::kPieceHashMismatch);

    // Fallback when no matching program has [ui]: returns first matching program's refusal.
    sp::Blueprint draw_only_on_ui = mixed;
    draw_only_on_ui.programs.pop_back();
    const json fallback = viewer_ui_piece(draw_only_on_ui, "dash", vin, nullptr);
    CHECK(fallback["id"] == "dots_on_ui");
    CHECK(fallback["state"] == "refused");
    CHECK(fallback["error"]["code"] == programs::kPieceBadManifest);

    // Pure [ui] blueprint yields empty viewer_programs on the ui panel.
    sp::Blueprint pure_bp = mixed;
    pure_bp.programs.erase(pure_bp.programs.begin());
    CHECK(viewer_programs(pure_bp, "dash", vin, nullptr).empty());

    // 2. Full Session panel.data: pure [ui] panel omits "programs", hybrid [ui]+[draw] ui panel includes both.
    sp::Piece hybrid;
    hybrid.name = "hybrid_ui_draw";
    hybrid.version = 1;
    sp::PieceParam hp;
    hp.name = "gain";
    hp.default_value = 1.0;
    hybrid.params.push_back(hp);
    sp::Resource hres;
    hres.id = "points";
    hres.kind = sp::ResourceKind::buffer;
    hres.layout.element = "f32";
    hres.count = 8;
    hybrid.resources.push_back(hres);
    sp::DerivePass hd;
    hd.entry = "run";
    hd.writes = {"points"};
    hybrid.derive = sp::Derive{};
    hybrid.derive->passes.push_back(hd);
    hybrid.files["derive.wgsl"] =
        "@compute @workgroup_size(1) fn run(@builtin(global_invocation_id) id: vec3<u32>) {\n"
        "    points[0] = params.gain;\n"
        "}\n";
    sp::DrawPass hdraw;
    hdraw.kind = sp::PassKind::render;
    hdraw.fragment = "frag";
    hybrid.draw = sp::Draw{};
    hybrid.draw->camera = sp::CameraMode::none;
    hybrid.draw->passes.push_back(hdraw);
    hybrid.files["draw.wgsl"] =
        "@fragment fn frag(_in: CaliperFullscreen) -> @location(0) vec4<f32> {\n"
        "    return vec4<f32>(points[0] * params.gain, 0.0, 0.0, 1.0);\n"
        "}\n";
    hybrid.ui = sp::Ui{4.0};
    hybrid.files["ui.luau"] =
        "--!strict\nlocal function draw(_ctx: UiContext): ()\n    ui.text(\"hybrid\")\nend\nreturn { draw = draw }\n";
    const std::string hybrid_hash = programs::piece_hash(hybrid);

    sp::Blueprint ses_bp;
    ses_bp.version = 4;
    sp::StateVar gain_var;
    gain_var.id = "gain";
    gain_var.type = sp::StateType::number;
    gain_var.default_value = 1.5;
    ses_bp.states.push_back(gain_var);

    sp::Panel pure_panel;
    pure_panel.id = "pure_ui";
    pure_panel.primitive = sp::Primitive::ui;
    ses_bp.panels.push_back(pure_panel);

    sp::Panel hybrid_panel;
    hybrid_panel.id = "hybrid_ui";
    hybrid_panel.primitive = sp::Primitive::ui;
    ses_bp.panels.push_back(hybrid_panel);

    ses_bp.pieces.push_back(ui_only);
    ses_bp.pieces.push_back(hybrid);

    sp::Program pure_prog;
    pure_prog.id = "pure_prog";
    pure_prog.piece = sp::PieceRef{"overlay_ui", 1, ui_only_hash, sp::PieceFrom::inline_piece};
    pure_prog.panel = "pure_ui";
    ses_bp.programs.push_back(pure_prog);

    sp::Reference gain_ref;
    gain_ref.kind = sp::Reference::Kind::state;
    gain_ref.target = "gain";
    sp::Program hybrid_prog;
    hybrid_prog.id = "hybrid_prog";
    hybrid_prog.piece = sp::PieceRef{"hybrid_ui_draw", 1, hybrid_hash, sp::PieceFrom::inline_piece};
    hybrid_prog.panel = "hybrid_ui";
    hybrid_prog.params["gain"] = gain_ref;
    ses_bp.programs.push_back(hybrid_prog);

    const std::string ws = fresh_dir("ui-panel-draw-programs") + "/workspace";
    std::unique_ptr<Session> ses = open_session(ws);
    ok(*ses, "blueprint.new");
    ok(*ses, "blueprint.set_text", {{"text", sp::to_toml(ses_bp)}});

    // Pure [ui] panel omits "programs".
    const json pure_data = ok(*ses, "panel.data", {{"panel", "pure_ui"}}, CommandOrigin::viewer);
    CHECK(pure_data["primitive"] == "ui");
    CHECK(pure_data["error"].is_null());
    REQUIRE(pure_data["data"].is_object());
    CHECK(pure_data["data"]["ui_piece"]["state"] == "ready");
    CHECK_FALSE(pure_data["data"].contains("programs"));

    // Hybrid [ui]+[draw] panel includes both "ui_piece" and "programs" with WGSL, manifest, params, and resources.
    ResourceVersion pts_v1;
    pts_v1.step = 12;
    pts_v1.count = 2;
    pts_v1.stride = 4;
    auto bytes_v1 = std::make_shared<std::vector<std::uint8_t>>(8, 0);
    const float f0 = 0.5f;
    const float f1 = 1.0f;
    std::memcpy(bytes_v1->data(), &f0, 4);
    std::memcpy(bytes_v1->data() + 4, &f1, 4);
    pts_v1.bytes = std::move(bytes_v1);
    ses->history().append_resource("hybrid_prog", "points", 0, {{"", "f32", 0}}, pts_v1);

    const json h0 = ok(*ses, "panel.data", {{"panel", "hybrid_ui"}}, CommandOrigin::viewer);
    CHECK(h0["primitive"] == "ui");
    CHECK(h0["error"].is_null());
    REQUIRE(h0["data"].is_object());
    CHECK(h0["data"]["ui_piece"]["id"] == "hybrid_prog");
    CHECK(h0["data"]["ui_piece"]["state"] == "ready");
    CHECK(h0["data"]["ui_piece"]["source"] == hybrid.files["ui.luau"]);
    REQUIRE(h0["data"].contains("programs"));
    REQUIRE(h0["data"]["programs"].is_array());
    REQUIRE(h0["data"]["programs"].size() == 1);
    const json& hp0 = h0["data"]["programs"][0];
    CHECK(hp0["id"] == "hybrid_prog");
    CHECK(hp0["state"] == "ready");
    CHECK(hp0["instance"]["panel"] == "hybrid_ui");
    CHECK(hp0["instance"]["manifest"].is_object());
    CHECK(hp0["instance"]["draw"].get<std::string>().find("fn frag") != std::string::npos);
    CHECK(hp0["instance"]["derive"].get<std::string>().find("fn run") != std::string::npos);
    CHECK(hp0["params"]["gain"].get<double>() == doctest::Approx(1.5));
    REQUIRE(hp0["resources"].size() == 1);
    CHECK(hp0["resources"][0]["resource"] == "points");
    CHECK(hp0["resources"][0]["step"] == 12);
    CHECK_FALSE(hp0["resources"][0]["base64"].get<std::string>().empty());

    // Same version returns unchanged; state.set invalidates version and updates both states and programs.params.
    const json h_same =
        ok(*ses, "panel.data", {{"panel", "hybrid_ui"}, {"known", h0["version"]}}, CommandOrigin::viewer);
    CHECK(h_same["unchanged"] == true);

    ok(*ses, "state.set", {{"id", "gain"}, {"value", 2.75}});
    const json h1 = ok(*ses, "panel.data", {{"panel", "hybrid_ui"}, {"known", h0["version"]}}, CommandOrigin::viewer);
    CHECK(h1["unchanged"] == false);
    CHECK(h1["version"] != h0["version"]);
    CHECK(h1["data"]["states"]["gain"].get<double>() == doctest::Approx(2.75));
    CHECK(h1["data"]["programs"][0]["params"]["gain"].get<double>() == doctest::Approx(2.75));
}

TEST_CASE("panel.data: a source without data waits for the run, and says so by the run phase") {
    sp::Blueprint bp;
    bp.version = 4;
    sp::Panel panel;
    panel.id = "ui_wait";
    panel.primitive = sp::Primitive::ui;
    bp.panels.push_back(panel);
    PanelData pd;
    pd.panel = "ui_wait";
    pd.sources = {{"probe_logits", "logits", caliper::SourceState::unavailable, {}, false}};
    // No run attached: the person starts one.
    json none = panel_data_result(bp, pd, 1, {}, caliper::RunPhase::none);
    CHECK(none["source_gate"]["title"] == "Waiting for Data");
    CHECK(none["source_gate"]["detail"] == "Run your script with Python, and Caliper App attaches to it.");
    // A run attached and going on, also before its first step.
    json live = panel_data_result(bp, pd, 1, {}, caliper::RunPhase::live);
    CHECK(live["source_gate"]["title"] == "Waiting for Data");
    CHECK(live["source_gate"]["detail"] == "No data for the source probe_logits yet.");
    // A run that ended without the source.
    json ended = panel_data_result(bp, pd, 1, {}, caliper::RunPhase::ended);
    CHECK(ended["source_gate"]["title"] == "Source Unavailable");
    CHECK(ended["source_gate"]["detail"] == "No data for the source probe_logits.");
}
