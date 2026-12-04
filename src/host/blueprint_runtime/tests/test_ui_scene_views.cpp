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
#include "live/ui_scene_host.h"
#include "scene/camera.h"

#include <caliper_builder/blueprint/format.h>
#include <caliper_builder/programs/pieces.h>
#include <caliper_builder/programs/sandbox.h>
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
#include <sstream>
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

TEST_CASE("ui scene: cached targets survive tentative draws and viewport eviction") {
    BlueprintOffscreen* c = canvas();
    if (!c) return;
    bool evict = false;
    SUBCASE("tentative redraw") {}
    SUBCASE("viewport eviction") { evict = true; }
    auto gfx = caliper_gfx::make_metal_backend(c->native_device(), c->native_queue());
    REQUIRE(gfx != nullptr);
    caliper_live_views::UiSceneHost scenes;
    scenes.set_backend(gfx.get(), caliper_gfx::shaders::kMetalPrograms);
    caliper_ui::UiPanelHost host;
    host.set_scene_provider(&scenes);
    caliper_ui::UiFrameLimits limits;
    limits.max_steps = 2000;
    host.set_piece("cached_scene", "h", R"luau(
return { draw = function(ctx: UiContext)
    if scene.begin('v', 160, 160, {interactive=false, half_height=1}) then
        scene.points('dot', {xs={0}, ys={0}, size=40,
            color=if ctx.frame == 1 then 0xFF0000FF else 0xFF00FF00})
        scene.finish()
    end
    if ctx.frame > 1 then while true do end end
end }
)luau", limits);
    REQUIRE_MESSAGE(host.diagnostic().ok(), host.diagnostic().message);
    std::vector<std::uint8_t> good, guarded;
    caliper_ui::UiPanelDrawOutput result;
    std::string why;
    for (int frame = 1; frame <= 2; ++frame) {
        REQUIRE(c->render(1, [&](const ImRect& area) {
            caliper_ui::UiFrameInput input;
            input.panel_id = "p";
            input.frame = frame;
            result = host.draw(area.Min, area.Max, input, {});
        }, frame == 1 ? &good : &guarded, &why));
        if (frame == 1) {
            REQUIRE_MESSAGE(result.error.ok(), result.error.message);
            if (evict) scenes.reset();
        }
    }
    CHECK_FALSE(result.retried_after_gc);
    CHECK(result.kept_last_good_frame);
    CHECK(good == guarded);

    REQUIRE(c->render(1, [&](const ImRect& area) {
        caliper_ui::UiFrameInput input;
        input.panel_id = "p";
        input.frame = 3;
        result = host.draw(area.Min, area.Max, input, {});
    }, &guarded, &why));
    CHECK(result.error_card);
}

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
            local r = scene.rect()
            local px0, py0 = scene.world_to_pixels(0.0, 0.0)
            scene.draw_circle_filled(px0, py0 - 70.0, 14.0, theme.rgba(32, 96, 255, 255))
            if ctx.frame == 1 then
                state.set("local_px", px0)
                state.set("local_py", py0)
                state.set("click_px", r.x + px0)
                state.set("click_py", r.y + py0)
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
    bp.states.push_back(make_number_state("local_px", 0.0));
    bp.states.push_back(make_number_state("local_py", 0.0));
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

    CHECK(read_state_num(values, "local_px") == doctest::Approx(160.0).epsilon(1.0));
    CHECK(read_state_num(values, "local_py") == doctest::Approx(160.0).epsilon(1.0));
    const float click_px = static_cast<float>(read_state_num(values, "click_px"));
    const float click_py = static_cast<float>(read_state_num(values, "click_py"));
    REQUIRE(click_px > 160.0f);
    REQUIRE(click_py > 160.0f);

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
    bool stamped_ui = false;
    SUBCASE("scene cursor preview") {}
    SUBCASE("stamped UI sources share the scene cursor") { stamped_ui = true; }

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
            cursor.set({ step = 6, live = false })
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
    if (stamped_ui) {
        blueprint::PieceInput input;
        input.name = "items";
        input.kind = blueprint::InputKind::buffer;
        input.layout = res.layout;
        ui_piece.inputs.push_back(input);
        ui_piece.hash = pg::piece_hash(ui_piece);
    }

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
    if (stamped_ui) ui_prog.bind["items"] = "program:shader/items";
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
    rv.step = 6;
    history.append_resource("shader", "items", 4, {}, rv);
    auto cursor = history.cursor();
    cursor.step = 5;
    cursor.live = false;
    history.set_cursor(cursor);

    std::unique_ptr<BlueprintRuntime> rt;
    c->with_context([&] {
        rt = std::make_unique<BlueprintRuntime>(c->textures());
        rt->set_instrument_state(&values, &history);
        attach_metal_scene_layer(*rt, c);
        rt->set_blueprint(bp);
        ImGui::GetIO().AddMousePosEvent(4.0f, 4.0f);
    });

    // The first complete frame follows the resource upload and renders blue.
    Image f1 = render_runtime_frame(c, *rt, 400, 400);
    auto out1 = rt->ui_panel_output("main");
    REQUIRE(out1.has_value());
    // The project test policy permits a ten-second hang guard for a missing upload acknowledgment.
    const auto upload_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
    while (out1->loading) {
        REQUIRE(std::chrono::steady_clock::now() < upload_deadline);
        f1 = render_runtime_frame(c, *rt, 400, 400);
        out1 = rt->ui_panel_output("main");
        REQUIRE(out1.has_value());
    }
    REQUIRE_FALSE(out1->loading);
    REQUIRE_MESSAGE(!out1->empty_state, out1->source_gate.missing);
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
    REQUIRE(rt->ui_viewport_scene("main", "vp") != nullptr);
    CHECK(rt->ui_viewport_scene("main", "vp")->program_step() == (stamped_ui ? 5 : 6));
    if (stamped_ui) {
        CHECK(rt->ui_panel_output("main")->shown_step == 5);
        CHECK(history.cursor().step == 6);
        render_runtime_frame(c, *rt, 400, 400);
        CHECK(rt->ui_viewport_scene("main", "vp")->program_step() == 6);
        CHECK(rt->ui_panel_output("main")->shown_step == 6);
        CHECK_FALSE(rt->ui_panel_output("main")->loading);
        CHECK_FALSE(rt->ui_panel_output("main")->kept_last_good_frame);
    }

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

    bool gated = false;
    bool unequal = false;
    SUBCASE("static entities") {}
    SUBCASE("pending entity source") { gated = true; }
    SUBCASE("unequal entity steps") { gated = true; unequal = true; }
    const std::string src = R"luau(
--!strict
return {
    draw = function(_ctx: UiContext): ()
        state.set("committed", 1)
        cursor.set({ speed = 2 })
        if scene.begin("borrowed", 300, 300, { panel = "hidden_scene", interactive = false }) then
            scene.finish()
        end
    end,
}
)luau";
    blueprint::Piece ui_piece = make_inline_ui_piece("ui_borrow_scene", src);

    blueprint::Blueprint bp;
    bp.version = blueprint::kFormatVersion;
    bp.states.push_back(make_number_state("committed", 0));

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
        std::vector<caliper::BoundSource> states;
        std::uint64_t rev = 1;
        caliper_builder::PanelData resolve(const blueprint::Blueprint&, std::string_view panel_id) override {
            caliper_builder::PanelData d;
            d.panel = std::string(panel_id);
            if (panel_id == "hidden_scene") {
                d.primitive = blueprint::Primitive::scene;
                d.sources = states;
                caliper_builder::EntityData ed;
                ed.path = "cloud";
                ed.generation = rev;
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
                d.generation = rev;
            }
            return d;
        }
        uint64_t revision() const override { return rev; }
        uint64_t generation(const blueprint::Blueprint&, std::string_view) override { return rev; }
    };
    HiddenSceneSource source;
    if (gated) source.states = {{"pts", "positions", caliper::SourceState::ready, 2},
        {"vals", "values", unequal ? caliper::SourceState::ready : caliper::SourceState::pending,
         unequal ? std::optional<std::int64_t>(1) : std::nullopt}};
    caliper_builder::ValueStore values;
    values.reset(bp);
    caliper_builder::StepHistory history;
    history.configure(bp);
    const double original_speed = history.cursor().speed;

    std::unique_ptr<BlueprintRuntime> rt;
    c->with_context([&] {
        rt = std::make_unique<BlueprintRuntime>(c->textures());
        rt->set_source(&source);
        rt->set_instrument_state(&values, &history);
        attach_metal_scene_layer(*rt, c);
        rt->set_blueprint(bp);
    });

    const Image img = render_runtime_frame(c, *rt, 400, 400);
    const auto out = rt->ui_panel_output("main");
    REQUIRE(out.has_value());
    REQUIRE_MESSAGE(out->error.ok(), out->error.code << ": " << out->error.message);

    auto count_yellow = [](const Image& image) {
        return image.count([](uint32_t rgb) {
            const int r = int(rgb & 0xff), g = int((rgb >> 8) & 0xff), b = int((rgb >> 16) & 0xff);
            return r > 200 && g > 190 && b < 80;
        });
    };
    const auto yellow = count_yellow(img);
    if (gated && !unequal) {
        CHECK(yellow.n == 0);
        CHECK(out->loading);
        CHECK(out->source_gate.total == 2);
        CHECK(read_state_num(values, "committed") == 0);
        CHECK(history.cursor().speed == original_speed);
        OffscreenPanelRenderer renderer(c);
        const auto check = renderer.check_blueprint(bp, {source.resolve(bp, "hidden_scene")}, 400, 400);
        REQUIRE_MESSAGE(check.ok(), check.error);
        REQUIRE_FALSE(check.panels.empty());
        CHECK(check.panels.front().loading);
        CHECK(check.panels.front().source_gate.ready == 1);
        CHECK_FALSE(check.panels.front().partial_frame);
        source.states.back() = {"vals", "values", caliper::SourceState::ready, 2};
        ++source.rev;
        render_runtime_frame(c, *rt, 400, 400);
        CHECK(read_state_num(values, "committed") == (rt->ui_panel_output("main")->loading ? 0 : 1));
        CHECK(history.cursor().speed == (rt->ui_panel_output("main")->loading ? original_speed : 2));
        // The project test policy permits a ten-second hang guard for a missing upload acknowledgment.
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
        while (rt->ui_panel_output("main")->loading) {
            REQUIRE(std::chrono::steady_clock::now() < deadline);
            render_runtime_frame(c, *rt, 400, 400);
        }
        CHECK_FALSE(rt->ui_panel_output("main")->loading);
        CHECK(rt->ui_panel_output("main")->shown_step == 2);
        CHECK(read_state_num(values, "committed") == 1);
        CHECK(history.cursor().speed == 2);
    } else if (gated && unequal) {
        // Sources at different steps (pts@2, vals@1) are complete at their own cadences.
        Image ready_img = img;
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
        while (rt->ui_panel_output("main")->loading) {
            REQUIRE(std::chrono::steady_clock::now() < deadline);
            ready_img = render_runtime_frame(c, *rt, 400, 400);
        }
        const auto ready_out = rt->ui_panel_output("main");
        REQUIRE(ready_out.has_value());
        CHECK_FALSE(ready_out->loading);
        CHECK(count_yellow(ready_img).n > 150);
        CHECK(ready_out->shown_step == 2);
        CHECK(read_state_num(values, "committed") == 1);
        CHECK(history.cursor().speed == 2);
    } else {
        CHECK(yellow.n > 150);
        CHECK(read_state_num(values, "committed") == 1);
    }

    c->with_context([&] { rt.reset(); });
}

TEST_CASE("ui scene: scene.draw_rect draws visible border pixels and non-zero viewport origin aligns coordinates") {
    BlueprintOffscreen* c = canvas();
    if (!c) return;

    const std::string src = R"luau(
--!strict
local handle_x: number = 0.3
local handle_y: number = 0.25
local dragging: boolean = false
local was_down: boolean = false

return {
    draw = function(ctx: UiContext): ()
        ui.text("Header above embedded scene")
        ui.button("Top Toolbar Button", 140, 28)
        if scene.begin("offset_vp", 260, 220, {
            center_x = 0.0,
            center_y = 0.0,
            half_height = 1.0,
            y_down = false,
            interactive = not dragging,
        }) then
            scene.points("anchor", {
                xs = { 0.0 },
                ys = { 0.0 },
                color = theme.rgba(255, 40, 40, 255),
                size = 12.0,
            })
            local r = scene.rect()
            -- Viewport-local bordered rectangle at (20, 20), size 120 x 80, thickness 3.
            scene.draw_rect(20.0, 20.0, 120.0, 80.0, theme.rgba(255, 220, 20, 255), 3.0)

            local hx, hy = scene.world_to_pixels(handle_x, handle_y, 0.0)
            local cur = scene.input()
            local pressed = cur.down and not was_down
            was_down = cur.down
            local dx, dy = cur.x - hx, cur.y - hy
            if pressed and (dx * dx + dy * dy) <= 225.0 then
                dragging = true
            end
            if dragging and cur.down then
                local wx, wy, _wz = scene.pixels_to_world(cur.x, cur.y, 0.0)
                handle_x, handle_y = wx, wy
                hx, hy = cur.x, cur.y
            elseif not cur.down then
                dragging = false
            end
            scene.draw_circle_filled(hx, hy, 9.0, theme.rgba(240, 40, 240, 255))
            local rwx, rwy, _rwz = scene.pixels_to_world(hx, hy, 0.0)

            local inp = scene.finish()
            state.set(
                "geom",
                string.format(
                    "%.6f %.6f %.6f %.6f %.6f %.6f %.6f %.6f %.6f %.6f",
                    r.x, r.y, hx, hy, inp.x, inp.y, handle_x, handle_y, rwx, rwy
                )
            )
        end
    end,
}
)luau";

    blueprint::Piece piece = make_inline_ui_piece("offset_rect_demo", src);
    blueprint::Blueprint bp;
    bp.version = blueprint::kFormatVersion;
    blueprint::Panel panel;
    panel.id = "main";
    panel.primitive = blueprint::Primitive::ui;
    bp.panels.push_back(panel);
    bp.states.push_back(make_string_state("geom", ""));
    bp.pieces.push_back(piece);
    blueprint::Program prog;
    prog.id = "ui_prog";
    prog.panel = "main";
    prog.piece = blueprint::PieceRef{piece.name, piece.version, piece.hash, blueprint::PieceFrom::inline_piece};
    bp.programs.push_back(prog);

    caliper_builder::ValueStore values;
    values.reset(bp);

    auto read_geom = [&]() {
        std::vector<double> nums;
        std::istringstream iss(read_state_str(values, "geom"));
        double v = 0.0;
        while (iss >> v) nums.push_back(v);
        REQUIRE(nums.size() == 10);
        return nums;
    };

    std::unique_ptr<BlueprintRuntime> rt;
    c->with_context([&] {
        rt = std::make_unique<BlueprintRuntime>(c->textures());
        rt->set_instrument_state(&values, nullptr);
        attach_metal_scene_layer(*rt, c);
        rt->set_blueprint(bp);
        ImGui::GetIO().AddMousePosEvent(2.0f, 2.0f);
    });

    const Image f1 = render_runtime_frame(c, *rt, 420, 420);
    const auto out1 = rt->ui_panel_output("main");
    REQUIRE(out1.has_value());
    REQUIRE_MESSAGE(out1->error.ok(), out1->error.code << ": " << out1->error.message);

    const std::vector<double> g1 = read_geom();
    const float rx = static_cast<float>(g1[0]);
    const float ry = static_cast<float>(g1[1]);
    const float hx = static_cast<float>(g1[2]);
    const float hy = static_cast<float>(g1[3]);

    // Viewport sits well below panel title, ui.text, and ui.button.
    REQUIRE(ry > 50.0f);
    // Viewport-local handle projection for (0.3, 0.25) in 260x220 (aspect = 260/220, half_height = 1.0):
    const double expect_hx = (0.3 / (260.0 / 220.0) + 1.0) * 0.5 * 260.0;
    const double expect_hy = (1.0 - 0.25) * 0.5 * 220.0;
    CHECK(hx == doctest::Approx(expect_hx).epsilon(1.0));
    CHECK(hy == doctest::Approx(expect_hy).epsilon(1.0));
    CHECK(g1[8] == doctest::Approx(0.3).epsilon(0.01));
    CHECK(g1[9] == doctest::Approx(0.25).epsilon(0.01));

    // Verify scene.draw_rect(20, 20, 120, 80, yellow, 3.0) drew visible border pixels at (rx+20..rx+140, ry+20..ry+100)
    // and left the interior unfilled.
    auto is_yellow = [](uint32_t rgb) {
        const int r = int(rgb & 0xff), g = int((rgb >> 8) & 0xff), b = int((rgb >> 16) & 0xff);
        return r > 200 && g > 170 && b < 70;
    };
    const int bx0 = static_cast<int>(std::floor(rx + 16.0f));
    const int by0 = static_cast<int>(std::floor(ry + 16.0f));
    const int bx1 = static_cast<int>(std::ceil(rx + 144.0f));
    const int by1 = static_cast<int>(std::ceil(ry + 104.0f));
    const auto border = f1.count(is_yellow, bx0, by0, bx1, by1);
    CHECK(border.n > 400);
    CHECK(border.cx == doctest::Approx(rx + 80.0).epsilon(2.5));
    CHECK(border.cy == doctest::Approx(ry + 60.0).epsilon(2.5));
    const auto interior = f1.count(
        is_yellow,
        static_cast<int>(rx + 35.0f),
        static_cast<int>(ry + 35.0f),
        static_cast<int>(rx + 125.0f),
        static_cast<int>(ry + 85.0f));
    CHECK(interior.n == 0);

    // Verify scene.draw_circle_filled(hx, hy, ...) landed at screen (rx + hx, ry + hy) with no offset!
    auto is_magenta = [](uint32_t rgb) {
        const int r = int(rgb & 0xff), g = int((rgb >> 8) & 0xff), b = int((rgb >> 16) & 0xff);
        return r > 180 && b > 180 && g < 90;
    };
    const auto handle_px = f1.count(is_magenta);
    CHECK(handle_px.n > 120);
    CHECK(handle_px.cx == doctest::Approx(rx + hx).epsilon(2.5));
    CHECK(handle_px.cy == doctest::Approx(ry + hy).epsilon(2.5));

    // Move mouse to the screen position of the handle and confirm SceneInput.x/y matches viewport-local (hx, hy),
    // then press and drag the handle by (-40, +30) px without moving the camera.
    c->with_context([&] { ImGui::GetIO().AddMousePosEvent(rx + hx, ry + hy); });
    render_runtime_frame(c, *rt, 420, 420);
    const std::vector<double> g2 = read_geom();
    CHECK(g2[4] == doctest::Approx(hx).epsilon(1.0));
    CHECK(g2[5] == doctest::Approx(hy).epsilon(1.0));

    c->with_context([&] { ImGui::GetIO().AddMouseButtonEvent(ImGuiMouseButton_Left, true); });
    render_runtime_frame(c, *rt, 420, 420);
    c->with_context([&] { ImGui::GetIO().AddMousePosEvent(rx + hx - 40.0f, ry + hy + 30.0f); });
    render_runtime_frame(c, *rt, 420, 420);
    c->with_context([&] { ImGui::GetIO().AddMouseButtonEvent(ImGuiMouseButton_Left, false); });
    render_runtime_frame(c, *rt, 420, 420);

    const std::vector<double> g3 = read_geom();
    const double moved_x = g3[6];
    const double moved_y = g3[7];
    const double expect_moved_x = (((hx - 40.0) / 260.0) * 2.0 - 1.0) * (260.0 / 220.0);
    const double expect_moved_y = 1.0 - ((hy + 30.0) / 220.0) * 2.0;
    CHECK(moved_x == doctest::Approx(expect_moved_x).epsilon(0.03));
    CHECK(moved_y == doctest::Approx(expect_moved_y).epsilon(0.03));

    caliper_live_views::SceneView* sv = rt->ui_viewport_scene("main", "offset_vp");
    REQUIRE(sv != nullptr);
    const auto* pz = std::get_if<caliper_scene::PanZoom>(&sv->camera());
    REQUIRE(pz != nullptr);
    CHECK(pz->center[0] == doctest::Approx(0.0).epsilon(1e-6));
    CHECK(pz->center[1] == doctest::Approx(0.0).epsilon(1e-6));

    c->with_context([&] { rt.reset(); });
}

TEST_CASE("ui scene: 3-D orbit world_to_pixels/pixels_to_world round-trip and 30 Hz hover_pick") {
    BlueprintOffscreen* c = canvas();
    if (!c) return;

    const std::string src = R"luau(
--!strict
return {
    draw = function(ctx: UiContext): ()
        if scene.begin("orbit_vp", 300, 300, {
            camera = "orbit",
            target = { 0.0, 0.0, 0.0 },
            distance = 4.0,
            azimuth = 35.0,
            elevation = 20.0,
            up = "y",
            interactive = false,
        }) then
            scene.points("dots3d", {
                xs = { 0.0, -1.0 },
                ys = { 0.0, 0.8 },
                zs = { 0.0, 0.0 },
                color = theme.rgba(255, 64, 64, 255),
                size = 32.0,
            })
            local r = scene.rect()
            if ctx.frame == 1 then
                local c0x, c0y = scene.world_to_pixels(0.0, 0.0, 0.0)
                local p1x, p1y = scene.world_to_pixels(0.5, 0.25, 0.0)
                local w1x, w1y, w1z = scene.pixels_to_world(p1x, p1y, 0.0)
                local p2x, p2y = scene.world_to_pixels(0.3, -0.2, 0.4)
                local w2x, w2y, w2z = scene.pixels_to_world(p2x, p2y, 0.4)
                state.set(
                    "proj",
                    string.format(
                        "%.6f %.6f %.6f %.6f %.6f %.6f %.6f %.6f %.6f %.6f %.6f %.6f",
                        c0x, c0y, p1x, p1y, w1x, w1y, w1z, w2x, w2y, w2z, r.x + c0x, r.y + c0y
                    )
                )
            end
            local inp = scene.finish()
            state.set("has_click", if inp.pick ~= nil then 1.0 else 0.0)
            if inp.hover_pick then
                state.set("has_hover", 1.0)
                state.set("hover_entity", inp.hover_pick.entity or "")
                state.set("hover_index", inp.hover_pick.index or -1)
            else
                state.set("has_hover", 0.0)
                state.set("hover_entity", "")
                state.set("hover_index", -1.0)
            end
        end
    end,
}
)luau";

    blueprint::Piece piece = make_inline_ui_piece("orbit_hover_demo", src);
    blueprint::Blueprint bp;
    bp.version = blueprint::kFormatVersion;
    blueprint::Panel panel;
    panel.id = "main";
    panel.primitive = blueprint::Primitive::ui;
    bp.panels.push_back(panel);
    bp.states.push_back(make_string_state("proj", ""));
    for (const char* k : {"has_click", "has_hover", "hover_index"}) {
        bp.states.push_back(make_number_state(k, -1.0));
    }
    bp.states.push_back(make_string_state("hover_entity", ""));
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
        ImGui::GetIO().AddMousePosEvent(2.0f, 2.0f);
    });

    render_runtime_frame(c, *rt, 420, 420);
    const auto out1 = rt->ui_panel_output("main");
    REQUIRE(out1.has_value());
    REQUIRE_MESSAGE(out1->error.ok(), out1->error.code << ": " << out1->error.message);

    std::vector<double> pr;
    {
        std::istringstream iss(read_state_str(values, "proj"));
        double v = 0.0;
        while (iss >> v) pr.push_back(v);
    }
    REQUIRE(pr.size() == 12);

    // Target (0, 0, 0) projects to viewport-local center (150, 150).
    CHECK(pr[0] == doctest::Approx(150.0).epsilon(1.0));
    CHECK(pr[1] == doctest::Approx(150.0).epsilon(1.0));
    // Non-origin 3-D points project away from center and unproject back onto their z planes.
    CHECK(std::fabs(pr[2] - 150.0) > 10.0);
    CHECK(std::fabs(pr[3] - 150.0) > 5.0);
    CHECK(pr[4] == doctest::Approx(0.5).epsilon(0.01));
    CHECK(pr[5] == doctest::Approx(0.25).epsilon(0.01));
    CHECK(pr[6] == doctest::Approx(0.0).epsilon(0.01));
    CHECK(pr[7] == doctest::Approx(0.3).epsilon(0.01));
    CHECK(pr[8] == doctest::Approx(-0.2).epsilon(0.01));
    CHECK(pr[9] == doctest::Approx(0.4).epsilon(0.01));

    // Hover over dot 0 at (0, 0, 0) without clicking -> 30 Hz GPU hover_pick resolves!
    const float hsx = static_cast<float>(pr[10]);
    const float hsy = static_cast<float>(pr[11]);
    c->with_context([&] { ImGui::GetIO().AddMousePosEvent(hsx, hsy); });
    for (int i = 0; i < 10 && read_state_num(values, "has_hover") < 0.5; ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(40));
        render_runtime_frame(c, *rt, 420, 420);
    }

    CHECK(read_state_num(values, "has_click") == 0.0);
    CHECK(read_state_num(values, "has_hover") == 1.0);
    CHECK(read_state_str(values, "hover_entity") == "dots3d");
    CHECK(read_state_num(values, "hover_index") == 0.0);

    // Move mouse outside viewport -> hover_pick clears cleanly to nil.
    c->with_context([&] { ImGui::GetIO().AddMousePosEvent(2.0f, 2.0f); });
    render_runtime_frame(c, *rt, 420, 420);
    CHECK(read_state_num(values, "has_hover") == 0.0);

    c->with_context([&] { rt.reset(); });
}

TEST_CASE("ui scene: foreign review gates an unreviewed [draw] program beside an approved [ui] program") {
    BlueprintOffscreen* c = canvas();
    if (!c) return;

    auto strip_sha256 = [](const std::string& h) {
        return h.compare(0, 7, "sha256:") == 0 ? h.substr(7) : h;
    };

    blueprint::Piece draw_piece;
    draw_piece.name = "foreign_draw_layer";
    draw_piece.version = 1;
    blueprint::Draw draw_half;
    draw_half.camera = blueprint::CameraMode::pan_zoom;
    blueprint::DrawPass pass;
    pass.kind = blueprint::PassKind::render;
    pass.fragment = "fs";
    draw_half.passes.push_back(pass);
    draw_piece.draw = draw_half;
    draw_piece.files["draw.wgsl"] = R"wgsl(
@fragment
fn fs(in: CaliperFullscreen) -> @location(0) vec4<f32> {
    return vec4<f32>(1.0, 0.0, 1.0, 1.0);
}
)wgsl";
    draw_piece.hash = pg::piece_hash(draw_piece);

    const std::string ui_src = R"luau(
--!strict
return {
    draw = function(_ctx: UiContext): ()
        if scene.begin("vp", 260, 260, { interactive = false }) then
            scene.finish()
        end
    end,
}
)luau";
    blueprint::Piece ui_piece = make_inline_ui_piece("approved_ui_shell", ui_src);

    blueprint::Blueprint bp;
    bp.version = blueprint::kFormatVersion;
    blueprint::Panel panel;
    panel.id = "main";
    panel.primitive = blueprint::Primitive::ui;
    bp.panels.push_back(panel);
    bp.pieces.push_back(ui_piece);
    bp.pieces.push_back(draw_piece);

    blueprint::Program ui_prog;
    ui_prog.id = "shell";
    ui_prog.panel = "main";
    ui_prog.piece = blueprint::PieceRef{ui_piece.name, ui_piece.version, ui_piece.hash, blueprint::PieceFrom::inline_piece};
    bp.programs.push_back(ui_prog);

    blueprint::Program draw_prog;
    draw_prog.id = "shader";
    draw_prog.panel = "main";
    draw_prog.piece = blueprint::PieceRef{draw_piece.name, draw_piece.version, draw_piece.hash, blueprint::PieceFrom::inline_piece};
    bp.programs.push_back(draw_prog);

    // Foreign blueprint where ONLY the [ui] piece is reviewed; the [draw] program awaits review.
    bp.provenance.foreign = true;
    bp.provenance.from = "external-test";
    bp.provenance.reviewed.push_back(
        blueprint::ReviewedSource{blueprint::program_target(ui_prog), strip_sha256(ui_piece.hash)});

    caliper_builder::ValueStore values;
    values.reset(bp);

    std::unique_ptr<BlueprintRuntime> rt;
    c->with_context([&] {
        rt = std::make_unique<BlueprintRuntime>(c->textures());
        rt->set_instrument_state(&values, nullptr);
        attach_metal_scene_layer(*rt, c);
        rt->set_blueprint(bp);
    });

    auto is_magenta = [](uint32_t rgb) {
        const int r = int(rgb & 0xff), g = int((rgb >> 8) & 0xff), b = int((rgb >> 16) & 0xff);
        return r > 220 && b > 220 && g < 40;
    };

    // Unreviewed [draw] shader MUST be blocked from running, and the review card MUST appear on "main".
    const Image blocked = render_runtime_frame(c, *rt, 420, 420);
    const auto out_blocked = rt->ui_panel_output("main");
    REQUIRE(out_blocked.has_value());
    CHECK_MESSAGE(out_blocked->error.ok(), out_blocked->error.code << ": " << out_blocked->error.message);
    CHECK(blocked.count(is_magenta).n == 0);
    CHECK(rt->foreign_approve_rects().count("main") == 1);
    bool saw_review_state = false;
    for (const auto& ds : app_draw_status_host()->status()) {
        if (ds.id == "shader" && ds.draw && ds.draw->state == "review") {
            saw_review_state = true;
        }
    }
    CHECK(saw_review_state);

    // Approving the [draw] program clears the review gate and renders its magenta shader pixels.
    bp.provenance.reviewed.push_back(
        blueprint::ReviewedSource{blueprint::program_target(draw_prog), strip_sha256(draw_piece.hash)});
    c->with_context([&] { rt->set_blueprint(bp); });

    const Image approved_img = render_runtime_frame(c, *rt, 420, 420);
    CHECK(rt->foreign_approve_rects().count("main") == 0);
    CHECK(approved_img.count(is_magenta).n > 10000);

    c->with_context([&] { rt.reset(); });
}

TEST_CASE("ui scene: 100,000-point script scene.points renders on Metal GPU with zero refusal") {
    BlueprintOffscreen* c = canvas();
    if (!c) return;

    const std::string src = R"luau(
--!strict
local N = 100000
local xs: { number } = table.create(N, 0.0)
local ys: { number } = table.create(N, 0.0)
local built = false

return {
    draw = function(_ctx: UiContext): ()
        if not built then
            for i = 1, N do
                local u = ((i - 1) % 316) / 315.0
                local v = math.floor((i - 1) / 316) / 316.0
                xs[i] = -0.75 + 1.5 * u
                ys[i] = -0.75 + 1.5 * v
            end
            built = true
        end
        if scene.begin("cloud100k", 360, 360, {
            center_x = 0.0,
            center_y = 0.0,
            half_height = 1.0,
            y_down = false,
            interactive = false,
        }) then
            scene.points("pts", {
                xs = xs,
                ys = ys,
                color = theme.rgba(255, 80, 32, 255),
                size = 2.0,
            })
            scene.finish()
        end
    end,
}
)luau";

    blueprint::Piece piece = make_inline_ui_piece("scene_100k_gpu", src);
    piece.ui = blueprint::Ui{16.0};
    piece.hash = pg::piece_hash(piece);

    blueprint::Blueprint bp;
    bp.version = blueprint::kFormatVersion;
    blueprint::Panel panel;
    panel.id = "main";
    panel.primitive = blueprint::Primitive::ui;
    bp.panels.push_back(panel);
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
    });

    const Image f1 = render_runtime_frame(c, *rt, 420, 420);
    const auto out1 = rt->ui_panel_output("main");
    REQUIRE(out1.has_value());
    CHECK_MESSAGE(out1->error.ok(), out1->error.code << ": " << out1->error.message);
    CHECK_FALSE(out1->error_card);
    REQUIRE(out1->guard_usage.count("scene_points") == 1);
    CHECK(out1->guard_usage.at("scene_points").used == 100000u);

    const auto orange = f1.count([](uint32_t rgb) {
        const int r = int(rgb & 0xff), g = int((rgb >> 8) & 0xff), b = int((rgb >> 16) & 0xff);
        return r > 200 && g < 140 && b < 80;
    });
    CHECK(orange.n > 5000);

    c->with_context([&] { rt.reset(); });
}

}  // TEST_SUITE("gpu")
#endif  // defined(__APPLE__)
