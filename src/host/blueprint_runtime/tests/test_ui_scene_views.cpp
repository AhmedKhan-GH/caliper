// Metal GPU tests for native GPU scene viewports inside a UI piece panel:
//   1. scene.points + scene.lines + scene.draw_circle_filled composite on Frame 1 and click routes inp.pick (1 frame).
//   2. Separate [draw] program on a ui panel receives same-frame state.set -> WGSL params and resolves GPU FramePick.
//   3. opts.interactive = false suppresses camera pan while inp.drag_x/drag_y still reports drag to Luau.
#include "blueprint_runtime/blueprint_offscreen.h"
#include "blueprint_runtime/blueprint_runtime.h"

#include "blueprint_test_canvas.h"
#include "blueprint_test_data.h"

#if defined(__APPLE__)
#include "gfx/metal_backend.h"
#include "gfx/shaders/generated/programs_metal.h"
#endif

#include "live/live_scene.h"
#include "scene/camera.h"

#include <caliper_builder/blueprint/format.h>
#include <caliper_builder/programs/pieces.h>
#include <caliper_builder/session/history.h>
#include <caliper_builder/session/session.h>
#include <caliper_builder/session/values.h>

#include <doctest/doctest.h>
#include <imgui.h>

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <string>
#include <thread>
#include <variant>
#include <vector>

using namespace caliper_host;
using namespace blueprint_test;
namespace blueprint = caliper_builder::blueprint;
namespace pg = caliper_builder::programs;

#if defined(__APPLE__)
namespace {

void attach_metal_scene_layer(BlueprintRuntime& runtime, BlueprintOffscreen* c) {
    runtime.set_scene_layer([dev = c->native_device(), q = c->native_queue()](
                                std::unique_ptr<caliper_gfx::Backend>* owned,
                                caliper_gfx::Backend** gfx,
                                const caliper_gfx::ProgramDesc** programs,
                                std::string* err) {
        *owned = caliper_gfx::make_metal_backend(dev, q);
        if (!*owned) {
            if (err) *err = "no Metal backend";
            return false;
        }
        *gfx = owned->get();
        *programs = caliper_gfx::shaders::kMetalPrograms;
        return true;
    });
}

blueprint::Piece make_inline_ui_piece(std::string name, std::string luau_src) {
    blueprint::Piece p;
    p.name = std::move(name);
    p.version = 1;
    p.ui = blueprint::Ui{8.0};
    p.files["ui.luau"] = std::move(luau_src);
    p.hash = pg::piece_hash(p);
    return p;
}

blueprint::StateVar make_number_state(std::string id, double initial = 0.0) {
    blueprint::StateVar s;
    s.id = std::move(id);
    s.type = blueprint::StateType::number;
    s.default_value = initial;
    return s;
}

blueprint::StateVar make_string_state(std::string id, std::string initial = "") {
    blueprint::StateVar s;
    s.id = std::move(id);
    s.type = blueprint::StateType::text;
    s.default_value = std::move(initial);
    return s;
}

Image render_runtime_frame(BlueprintOffscreen* c, BlueprintRuntime& rt, int w, int h) {
    REQUIRE(c->resize(w, h));
    Image img;
    img.w = w;
    img.h = h;
    std::string why;
    const bool ok = c->render(1, [&](const ImRect& area) { rt.draw(area, c->look()); }, &img.px, &why);
    REQUIRE_MESSAGE(ok, why);
    return img;
}

double read_state_num(const caliper_builder::ValueStore& values, const std::string& id, double fallback = 0.0) {
    blueprint::Reference ref;
    ref.kind = blueprint::Reference::Kind::state;
    ref.target = id;
    const nlohmann::json v = values.value(ref);
    return v.is_number() ? v.get<double>() : fallback;
}

std::string read_state_str(const caliper_builder::ValueStore& values, const std::string& id) {
    blueprint::Reference ref;
    ref.kind = blueprint::Reference::Kind::state;
    ref.target = id;
    const nlohmann::json v = values.value(ref);
    return v.is_string() ? v.get<std::string>() : std::string();
}

}  // namespace

TEST_SUITE("gpu") {

TEST_CASE("ui scene: scene.points, scene.lines, and scene.draw_* composite on Frame 1 and click routes inp.pick") {
    BlueprintOffscreen* c = canvas();
    if (!c) return;

    const std::string src = R"luau(
--!strict
local hits: number = 0

return {
    draw = function(ctx: UiContext): ()
        if scene.begin("vp", 320, 320, {
            center_x = 0.0,
            center_y = 0.0,
            half_height = 1.0,
            y_down = false,
            interactive = false,
        }) then
            scene.points("dots", {
                xs = { 0.0, 0.55 },
                ys = { 0.0, 0.55 },
                color = theme.rgba(255, 32, 32, 255),
                size = 28.0,
            })
            scene.lines("seg", {
                xs = { -0.8, 0.8 },
                ys = { -0.6, -0.6 },
                color = theme.rgba(32, 255, 32, 255),
                width = 8.0,
                strip = true,
            })
            local px0, py0 = scene.world_to_pixels(0.0, 0.0)
            scene.draw_circle_filled(px0, py0 - 70.0, 14.0, theme.rgba(32, 96, 255, 255))
            if ctx.frame == 1 then
                state.set("click_px", px0)
                state.set("click_py", py0)
            end
            local inp = scene.finish()
            if inp.pick then
                hits += 1
                state.set("pick_hits", hits)
                state.set("pick_entity", inp.pick.entity or "")
                state.set("pick_index", inp.pick.index or -1)
                state.set("pick_x", inp.pick.x or 999.0)
                state.set("pick_y", inp.pick.y or 999.0)
            end
        end
    end,
}
)luau";

    blueprint::Piece piece = make_inline_ui_piece("scene_batch_demo", src);
    blueprint::Blueprint bp;
    bp.version = blueprint::kFormatVersion;
    blueprint::Panel panel;
    panel.id = "main";
    panel.primitive = blueprint::Primitive::ui;
    bp.panels.push_back(panel);
    bp.states.push_back(make_number_state("click_px", 0.0));
    bp.states.push_back(make_number_state("click_py", 0.0));
    bp.states.push_back(make_number_state("pick_hits", 0.0));
    bp.states.push_back(make_string_state("pick_entity", ""));
    bp.states.push_back(make_number_state("pick_index", -1.0));
    bp.states.push_back(make_number_state("pick_x", 999.0));
    bp.states.push_back(make_number_state("pick_y", 999.0));
    bp.pieces.push_back(piece);
    blueprint::Program prog;
    prog.id = "ui_prog";
    prog.panel = "main";
    prog.piece = blueprint::PieceRef{piece.name, piece.version, piece.hash, blueprint::PieceFrom::inline_piece};
    bp.programs.push_back(prog);

    caliper_builder::ValueStore values;
    values.reset(bp);

    std::unique_ptr<BlueprintRuntime> rt;
    c->with_context([&] {
        rt = std::make_unique<BlueprintRuntime>(c->textures());
        rt->set_instrument_state(&values, nullptr);
        attach_metal_scene_layer(*rt, c);
        rt->set_blueprint(bp);
        ImGui::GetIO().AddMousePosEvent(4.0f, 4.0f);
    });

    // Frame 1: GPU points@1 (red), GPU lines@1 (green), and channel-1 overlay circle (blue) all appear on Frame 1.
    const Image f1 = render_runtime_frame(c, *rt, 420, 420);
    const auto out1 = rt->ui_panel_output("main");
    REQUIRE(out1.has_value());
    REQUIRE_MESSAGE(out1->error.ok(), out1->error.code << ": " << out1->error.message);

    const auto red = f1.count([](uint32_t rgb) {
        const int r = int(rgb & 0xff), g = int((rgb >> 8) & 0xff), b = int((rgb >> 16) & 0xff);
        return r > 200 && g < 80 && b < 80;
    });
    const auto green = f1.count([](uint32_t rgb) {
        const int r = int(rgb & 0xff), g = int((rgb >> 8) & 0xff), b = int((rgb >> 16) & 0xff);
        return g > 200 && r < 80 && b < 80;
    });
    const auto blue = f1.count([](uint32_t rgb) {
        const int r = int(rgb & 0xff), g = int((rgb >> 8) & 0xff), b = int((rgb >> 16) & 0xff);
        return b > 200 && r < 80 && g < 140;
    });
    CHECK(red.n > 200);
    CHECK(green.n > 150);
    CHECK(blue.n > 150);

    const float click_px = static_cast<float>(read_state_num(values, "click_px"));
    const float click_py = static_cast<float>(read_state_num(values, "click_py"));
    REQUIRE(click_px > 20.0f);
    REQUIRE(click_py > 20.0f);

    // Click dot 0 at (0, 0).
    c->with_context([&] {
        ImGuiIO& io = ImGui::GetIO();
        io.AddMousePosEvent(click_px, click_py);
    });
    render_runtime_frame(c, *rt, 420, 420);
    c->with_context([&] { ImGui::GetIO().AddMouseButtonEvent(ImGuiMouseButton_Left, true); });
    render_runtime_frame(c, *rt, 420, 420);
    c->with_context([&] { ImGui::GetIO().AddMouseButtonEvent(ImGuiMouseButton_Left, false); });
    render_runtime_frame(c, *rt, 420, 420);

    // Allow async Metal pick readback to complete over a few frames.
    for (int i = 0; i < 8 && read_state_num(values, "pick_hits") < 1.0; ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
        render_runtime_frame(c, *rt, 420, 420);
    }

    CHECK(read_state_num(values, "pick_hits") == 1.0);
    CHECK(read_state_str(values, "pick_entity") == "dots");
    CHECK(read_state_num(values, "pick_index") == 0.0);
    CHECK(read_state_num(values, "pick_x") == doctest::Approx(0.0).epsilon(0.15));
    CHECK(read_state_num(values, "pick_y") == doctest::Approx(0.0).epsilon(0.15));

    // Render 3 more idle frames: inp.pick MUST NOT repeat (strict 1-frame delivery).
    for (int i = 0; i < 3; ++i)
        render_runtime_frame(c, *rt, 420, 420);
    CHECK(read_state_num(values, "pick_hits") == 1.0);

    c->with_context([&] { rt.reset(); });
}

TEST_CASE("ui scene: [draw] program on ui panel sees same-frame state.set params and resolves GPU FramePick") {
    BlueprintOffscreen* c = canvas();
    if (!c) return;

    // Inline [draw] piece reading params.tint and writing pick::id(1u) against resource 'items'.
    blueprint::Piece draw_piece;
    draw_piece.name = "ui_draw_layer";
    draw_piece.version = 1;
    draw_piece.imports = {"pick@1"};
    blueprint::PieceParam tint_param;
    tint_param.name = "tint";
    tint_param.default_value = 0.0;
    tint_param.min = 0.0;
    tint_param.max = 1.0;
    draw_piece.params.push_back(tint_param);

    blueprint::Resource res;
    res.id = "items";
    res.kind = blueprint::ResourceKind::buffer;
    res.layout.type_name = "Item";
    res.layout.fields = {{"index", "u32"}, {"score", "f32"}};
    res.count = 4;
    res.publish = true;
    draw_piece.resources.push_back(res);

    blueprint::Draw draw_half;
    draw_half.camera = blueprint::CameraMode::pan_zoom;
    blueprint::DrawPass pass;
    pass.kind = blueprint::PassKind::render;
    pass.fragment = "fs";
    pass.pick = true;
    draw_half.passes.push_back(pass);
    blueprint::PickMap pmap;
    pmap.resource = "items";
    pmap.fields = {"index", "score"};
    draw_half.pick = pmap;
    draw_piece.draw = draw_half;
    draw_piece.files["draw.wgsl"] = R"wgsl(
@fragment
fn fs(in: CaliperFullscreen) -> CaliperPicked {
    var out: CaliperPicked;
    let t = clamp(params.tint, 0.0, 1.0);
    out.color = vec4<f32>(t, 0.1, 1.0 - t, 1.0);
    out.id = pick::id(1u);
    return out;
}
)wgsl";
    draw_piece.hash = pg::piece_hash(draw_piece);

    const std::string ui_src = R"luau(
--!strict
local pick_count: number = 0

return {
    draw = function(ctx: UiContext): ()
        -- On frame 2, update state:tint BEFORE scene.begin to verify same-frame WGSL params flush.
        if ctx.frame >= 2 then
            state.set("tint", 1.0)
        end
        if scene.begin("vp", 300, 300, { interactive = false }) then
            local r = scene.rect()
            if ctx.frame == 1 then
                state.set("mid_x", r.x + r.w * 0.5)
                state.set("mid_y", r.y + r.h * 0.5)
            end
            local inp = scene.finish()
            if inp.pick then
                pick_count += 1
                state.set("prog_hits", pick_count)
                state.set("prog_name", inp.pick.program or "")
                state.set("prog_item", inp.pick.item or -1)
                state.set("prog_index", inp.pick.index or -1)
                if inp.pick.fields then
                    state.set("prog_score", inp.pick.fields["score"] or -1.0)
                end
            end
        end
    end,
}
)luau";
    blueprint::Piece ui_piece = make_inline_ui_piece("ui_draw_shell", ui_src);

    blueprint::Blueprint bp;
    bp.version = blueprint::kFormatVersion;
    blueprint::Panel panel;
    panel.id = "main";
    panel.primitive = blueprint::Primitive::ui;
    bp.panels.push_back(panel);
    bp.states.push_back(make_number_state("tint", 0.0));
    bp.states.push_back(make_number_state("mid_x", 0.0));
    bp.states.push_back(make_number_state("mid_y", 0.0));
    bp.states.push_back(make_number_state("prog_hits", 0.0));
    bp.states.push_back(make_string_state("prog_name", ""));
    bp.states.push_back(make_number_state("prog_item", -1.0));
    bp.states.push_back(make_number_state("prog_index", -1.0));
    bp.states.push_back(make_number_state("prog_score", -1.0));
    bp.pieces.push_back(draw_piece);
    bp.pieces.push_back(ui_piece);

    // Put [draw] program BEFORE [ui] program to also exercise find_ui_program selection!
    blueprint::Program draw_prog;
    draw_prog.id = "shader";
    draw_prog.panel = "main";
    draw_prog.piece = blueprint::PieceRef{draw_piece.name, draw_piece.version, draw_piece.hash, blueprint::PieceFrom::inline_piece};
    blueprint::Reference tint_ref;
    tint_ref.kind = blueprint::Reference::Kind::state;
    tint_ref.target = "tint";
    draw_prog.params["tint"] = tint_ref;
    bp.programs.push_back(draw_prog);

    blueprint::Program ui_prog;
    ui_prog.id = "shell";
    ui_prog.panel = "main";
    ui_prog.piece = blueprint::PieceRef{ui_piece.name, ui_piece.version, ui_piece.hash, blueprint::PieceFrom::inline_piece};
    bp.programs.push_back(ui_prog);

    caliper_builder::ValueStore values;
    values.reset(bp);
    caliper_builder::StepHistory history;
    history.configure(bp);

    struct ItemRow {
        std::uint32_t index;
        float score;
    };
    const std::vector<ItemRow> rows = {{10u, 0.25f}, {42u, 0.875f}, {77u, 0.5f}, {99u, 1.0f}};
    caliper_builder::ResourceVersion rv;
    rv.step = 5;
    rv.count = 4;
    rv.stride = sizeof(ItemRow);
    const auto* raw_bytes = reinterpret_cast<const std::uint8_t*>(rows.data());
    rv.bytes = std::make_shared<const std::vector<std::uint8_t>>(raw_bytes, raw_bytes + rows.size() * sizeof(ItemRow));
    history.append_resource("shader", "items", 4, {}, rv);

    std::unique_ptr<BlueprintRuntime> rt;
    c->with_context([&] {
        rt = std::make_unique<BlueprintRuntime>(c->textures());
        rt->set_instrument_state(&values, &history);
        attach_metal_scene_layer(*rt, c);
        rt->set_blueprint(bp);
        ImGui::GetIO().AddMousePosEvent(4.0f, 4.0f);
    });

    // Frame 1: tint == 0.0 -> shader renders BLUE.
    const Image f1 = render_runtime_frame(c, *rt, 400, 400);
    const auto out1 = rt->ui_panel_output("main");
    REQUIRE(out1.has_value());
    REQUIRE_MESSAGE(out1->error.ok(), out1->error.code << ": " << out1->error.message);
    for (const auto& ds : app_draw_status_host()->status()) {
        if (ds.id == "shader" && ds.draw && ds.draw->error) {
            FAIL_CHECK("shader draw error: " << ds.draw->error->code << " at " << ds.draw->error_where
                                             << ": " << ds.draw->error->message);
        }
    }
    const auto blue1 = f1.count([](uint32_t rgb) {
        const int r = int(rgb & 0xff), b = int((rgb >> 16) & 0xff);
        return b > 200 && r < 40;
    });
    const auto red1 = f1.count([](uint32_t rgb) {
        const int r = int(rgb & 0xff), b = int((rgb >> 16) & 0xff);
        return r > 200 && b < 40;
    });
    CHECK(blue1.n > 10000);
    CHECK(red1.n == 0);

    // Frame 2: Luau calls state.set("tint", 1.0) BEFORE scene.begin -> WGSL params immediately turns RED on Frame 2!
    const Image f2 = render_runtime_frame(c, *rt, 400, 400);
    const auto red2 = f2.count([](uint32_t rgb) {
        const int r = int(rgb & 0xff), b = int((rgb >> 16) & 0xff);
        return r > 200 && b < 40;
    });
    const auto blue2 = f2.count([](uint32_t rgb) {
        const int r = int(rgb & 0xff), b = int((rgb >> 16) & 0xff);
        return b > 200 && r < 40;
    });
    CHECK(red2.n > 10000);
    CHECK(blue2.n == 0);

    // Click viewport center to exercise GPU program FramePick -> inp.pick.
    const float mid_x = static_cast<float>(read_state_num(values, "mid_x"));
    const float mid_y = static_cast<float>(read_state_num(values, "mid_y"));
    REQUIRE(mid_x > 20.0f);
    REQUIRE(mid_y > 20.0f);

    c->with_context([&] { ImGui::GetIO().AddMousePosEvent(mid_x, mid_y); });
    render_runtime_frame(c, *rt, 400, 400);
    c->with_context([&] { ImGui::GetIO().AddMouseButtonEvent(ImGuiMouseButton_Left, true); });
    render_runtime_frame(c, *rt, 400, 400);
    c->with_context([&] { ImGui::GetIO().AddMouseButtonEvent(ImGuiMouseButton_Left, false); });
    render_runtime_frame(c, *rt, 400, 400);

    for (int i = 0; i < 8 && read_state_num(values, "prog_hits") < 1.0; ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
        render_runtime_frame(c, *rt, 400, 400);
    }

    CHECK(read_state_num(values, "prog_hits") == 1.0);
    CHECK(read_state_str(values, "prog_name") == "shader");
    CHECK(read_state_num(values, "prog_item") == 1.0);
    CHECK(read_state_num(values, "prog_index") == 42.0);
    CHECK(read_state_num(values, "prog_score") == doctest::Approx(0.875));

    c->with_context([&] { rt.reset(); });
}

TEST_CASE("ui scene: interactive = false suppresses camera pan while drag_x/drag_y still reports drag") {
    BlueprintOffscreen* c = canvas();
    if (!c) return;

    auto run_drag_case = [&](bool interactive, double* out_drag_x, double* out_drag_y,
                             double* out_cam_cx, double* out_cam_cy) {
        const std::string src = std::string(R"luau(
--!strict
return {
    draw = function(ctx: UiContext): ()
        if scene.begin("vp", 300, 300, {
            center_x = 0.0,
            center_y = 0.0,
            half_height = 1.0,
            y_down = false,
            interactive = )luau") + (interactive ? "true" : "false") + R"luau(,
        }) then
            scene.points("pts", { xs = { 0.0 }, ys = { 0.0 }, size = 8.0 })
            local r = scene.rect()
            if ctx.frame == 1 then
                state.set("mid_x", r.x + r.w * 0.5)
                state.set("mid_y", r.y + r.h * 0.5)
            end
            local inp = scene.finish()
            if inp.active then
                state.set("drag_x", inp.drag_x)
                state.set("drag_y", inp.drag_y)
            end
        end
    end,
}
)luau";
        blueprint::Piece piece = make_inline_ui_piece(interactive ? "drag_on" : "drag_off", src);
        blueprint::Blueprint bp;
        bp.version = blueprint::kFormatVersion;
        blueprint::Panel panel;
        panel.id = "main";
        panel.primitive = blueprint::Primitive::ui;
        bp.panels.push_back(panel);
        bp.states.push_back(make_number_state("mid_x", 0.0));
        bp.states.push_back(make_number_state("mid_y", 0.0));
        bp.states.push_back(make_number_state("drag_x", 0.0));
        bp.states.push_back(make_number_state("drag_y", 0.0));
        bp.pieces.push_back(piece);
        blueprint::Program prog;
        prog.id = "ui_prog";
        prog.panel = "main";
        prog.piece = blueprint::PieceRef{piece.name, piece.version, piece.hash, blueprint::PieceFrom::inline_piece};
        bp.programs.push_back(prog);

        caliper_builder::ValueStore values;
        values.reset(bp);

        std::unique_ptr<BlueprintRuntime> rt;
        c->with_context([&] {
            rt = std::make_unique<BlueprintRuntime>(c->textures());
            rt->set_instrument_state(&values, nullptr);
            attach_metal_scene_layer(*rt, c);
            rt->set_blueprint(bp);
            ImGui::GetIO().AddMousePosEvent(4.0f, 4.0f);
        });

        render_runtime_frame(c, *rt, 400, 400);
        const float mx = static_cast<float>(read_state_num(values, "mid_x"));
        const float my = static_cast<float>(read_state_num(values, "mid_y"));
        REQUIRE(mx > 20.0f);
        REQUIRE(my > 20.0f);

        // Press and drag (+80, +40) px inside the viewport.
        c->with_context([&] { ImGui::GetIO().AddMousePosEvent(mx, my); });
        render_runtime_frame(c, *rt, 400, 400);
        c->with_context([&] { ImGui::GetIO().AddMouseButtonEvent(ImGuiMouseButton_Left, true); });
        render_runtime_frame(c, *rt, 400, 400);
        c->with_context([&] { ImGui::GetIO().AddMousePosEvent(mx + 80.0f, my + 40.0f); });
        render_runtime_frame(c, *rt, 400, 400);

        *out_drag_x = read_state_num(values, "drag_x");
        *out_drag_y = read_state_num(values, "drag_y");

        caliper_live_views::SceneView* sv = rt->ui_viewport_scene("main", "vp");
        REQUIRE(sv != nullptr);
        const auto* pz = std::get_if<caliper_scene::PanZoom>(&sv->camera());
        REQUIRE(pz != nullptr);
        *out_cam_cx = pz->center[0];
        *out_cam_cy = pz->center[1];

        c->with_context([&] {
            ImGui::GetIO().AddMouseButtonEvent(ImGuiMouseButton_Left, false);
            rt.reset();
        });
    };

    double dx_off = 0.0, dy_off = 0.0, cx_off = 0.0, cy_off = 0.0;
    run_drag_case(/*interactive=*/false, &dx_off, &dy_off, &cx_off, &cy_off);
    CHECK(dx_off == doctest::Approx(80.0).epsilon(1.0));
    CHECK(dy_off == doctest::Approx(40.0).epsilon(1.0));
    CHECK(cx_off == doctest::Approx(0.0).epsilon(1e-6));
    CHECK(cy_off == doctest::Approx(0.0).epsilon(1e-6));

    double dx_on = 0.0, dy_on = 0.0, cx_on = 0.0, cy_on = 0.0;
    run_drag_case(/*interactive=*/true, &dx_on, &dy_on, &cx_on, &cy_on);
    CHECK(dx_on == doctest::Approx(80.0).epsilon(1.0));
    CHECK(dy_on == doctest::Approx(40.0).epsilon(1.0));
    CHECK(std::fabs(cx_on) > 0.2);
    CHECK(std::fabs(cy_on) > 0.1);
}

TEST_CASE("ui scene: scene.begin with panel borrows an unplaced entity scene panel") {
    BlueprintOffscreen* c = canvas();
    if (!c) return;

    const std::string src = R"luau(
--!strict
return {
    draw = function(_ctx: UiContext): ()
        if scene.begin("borrowed", 300, 300, { panel = "hidden_scene", interactive = false }) then
            scene.finish()
        end
    end,
}
)luau";
    blueprint::Piece ui_piece = make_inline_ui_piece("ui_borrow_scene", src);

    blueprint::Blueprint bp;
    bp.version = blueprint::kFormatVersion;

    // Unplaced scene panel (omitted from bp.layout!).
    blueprint::Panel hidden;
    hidden.id = "hidden_scene";
    hidden.primitive = blueprint::Primitive::scene;
    blueprint::Entity pts;
    pts.path = "cloud";
    pts.draw = blueprint::DrawKind::points;
    pts.options = nlohmann::json{{"size_px", 24.0}, {"colormap", "viridis"}, {"vmin", 0.0}, {"vmax", 1.0}};
    pts.slots["positions"] = std::string("pts");
    pts.slots["values"] = std::string("vals");
    hidden.entities.push_back(pts);
    bp.panels.push_back(hidden);

    blueprint::Panel main_panel;
    main_panel.id = "main";
    main_panel.primitive = blueprint::Primitive::ui;
    bp.panels.push_back(main_panel);

    bp.pieces.push_back(ui_piece);
    blueprint::Program ui_prog;
    ui_prog.id = "shell";
    ui_prog.panel = "main";
    ui_prog.piece = blueprint::PieceRef{ui_piece.name, ui_piece.version, ui_piece.hash, blueprint::PieceFrom::inline_piece};
    bp.programs.push_back(ui_prog);

    // Explicit layout containing ONLY "main" — "hidden_scene" is intentionally unplaced!
    bp.layout = blueprint::LayoutNode::of_panel("main");

    struct HiddenSceneSource final : BlueprintPanelSource {
        caliper_builder::PanelData resolve(const blueprint::Blueprint&, std::string_view panel_id) override {
            caliper_builder::PanelData d;
            d.panel = std::string(panel_id);
            if (panel_id == "hidden_scene") {
                d.primitive = blueprint::Primitive::scene;
                caliper_builder::EntityData ed;
                ed.path = "cloud";
                ed.generation = 1;
                std::vector<float> pos = {
                    -0.3f, -0.3f, 0.0f,
                     0.0f,  0.0f, 0.0f,
                     0.3f,  0.3f, 0.0f,
                    -0.3f,  0.3f, 0.0f,
                     0.3f, -0.3f, 0.0f,
                };
                std::vector<float> vals = {1.0f, 1.0f, 1.0f, 1.0f, 1.0f};
                ed.slots = {f32("positions", "pts", {5, 3}, pos), f32("values", "vals", {5}, vals)};
                d.entities.push_back(std::move(ed));
                d.generation = 1;
            }
            return d;
        }
        uint64_t revision() const override { return 1; }
        uint64_t generation(const blueprint::Blueprint&, std::string_view) override { return 1; }
    };
    HiddenSceneSource source;

    std::unique_ptr<BlueprintRuntime> rt;
    c->with_context([&] {
        rt = std::make_unique<BlueprintRuntime>(c->textures());
        rt->set_source(&source);
        attach_metal_scene_layer(*rt, c);
        rt->set_blueprint(bp);
    });

    const Image img = render_runtime_frame(c, *rt, 400, 400);
    const auto out = rt->ui_panel_output("main");
    REQUIRE(out.has_value());
    REQUIRE_MESSAGE(out->error.ok(), out->error.code << ": " << out->error.message);

    // Unplaced scene panel was resolved by update_only and rendered bright viridis(1.0) yellow points!
    const auto yellow = img.count([](uint32_t rgb) {
        const int r = int(rgb & 0xff), g = int((rgb >> 8) & 0xff), b = int((rgb >> 16) & 0xff);
        return r > 200 && g > 190 && b < 80;
    });
    CHECK(yellow.n > 150);

    c->with_context([&] { rt.reset(); });
}

}  // TEST_SUITE("gpu")
#endif  // defined(__APPLE__)
