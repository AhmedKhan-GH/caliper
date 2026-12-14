#include <doctest/doctest.h>

#include "caliper_codes.gen.h"
#include "ui_piece/ui_gestures.h"
#include "ui_piece/ui_imgui.h"
#include "ui_piece/ui_imgui_internal.h"
#include "ui_piece/ui_limits.h"
#include "ui_piece/ui_vm.h"

#include <imgui.h>
#include <imgui_internal.h>
#include <implot.h>
#include <implot_internal.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

namespace {

struct HeadlessImGui {
    ImGuiContext* imgui = nullptr;
    ImPlotContext* implot = nullptr;
    bool prev_left_down = false;
    bool prev_escape_down = false;

    HeadlessImGui() {
        imgui = ImGui::CreateContext();
        implot = ImPlot::CreateContext();
        ImGuiIO& io = ImGui::GetIO();
        io.IniFilename = nullptr;
        io.LogFilename = nullptr;
        io.DisplaySize = ImVec2(960.0f, 640.0f);
        io.DeltaTime = 1.0f / 60.0f;
        io.ConfigErrorRecoveryEnableAssert = false;
        io.ConfigErrorRecoveryEnableTooltip = false;
        io.ConfigErrorRecoveryEnableDebugLog = false;
        io.ConfigInputTrickleEventQueue = false;

        unsigned char* pixels = nullptr;
        int w = 0;
        int h = 0;
        io.Fonts->GetTexDataAsRGBA32(&pixels, &w, &h);
        io.Fonts->SetTexID(static_cast<ImTextureID>(1));
        io.AddFocusEvent(true);
    }

    ~HeadlessImGui() {
        if (ImGui::GetCurrentContext() && ImGui::GetCurrentContext()->WithinFrameScope)
            ImGui::EndFrame();
        ImPlot::DestroyContext(implot);
        ImGui::DestroyContext(imgui);
    }

    void step_input(
        float mx,
        float my,
        bool left_down,
        bool escape_down = false,
        float wheel_y = 0.0f) {
        ImGuiIO& io = ImGui::GetIO();
        io.AddMousePosEvent(mx, my);
        if (left_down != prev_left_down) {
            io.AddMouseButtonEvent(ImGuiMouseButton_Left, left_down);
            prev_left_down = left_down;
        }
        if (escape_down != prev_escape_down) {
            io.AddKeyEvent(ImGuiKey_Escape, escape_down);
            prev_escape_down = escape_down;
        }
        if (wheel_y != 0.0f)
            io.AddMouseWheelEvent(0.0f, wheel_y);
        ImGui::NewFrame();
    }

    void end_frame() {
        ImGui::Render();
    }
};

class RecordingSceneProvider final : public caliper_ui::UiSceneProvider {
public:
    bool last_next_suppress_left_drag = false;
    int suppress_left_drag_camera_calls = 0;
    int suppress_next_true_calls = 0;
    int abort_viewport_calls = 0;
    bool camera_left_drag_moved = false;
    std::vector<caliper_ui::UiRegionGesture> staged_gestures;

    void set_next_suppress_left_drag(bool suppress) override {
        last_next_suppress_left_drag = suppress;
        if (suppress)
            ++suppress_next_true_calls;
    }

    void suppress_left_drag_camera() override {
        ++suppress_left_drag_camera_calls;
        camera_left_drag_moved = false;
    }

    void stage_region_gesture(const caliper_ui::UiRegionGesture& gesture) override {
        staged_gestures.push_back(gesture);
    }

    BeginResult begin_viewport(
        std::string_view /*panel_id*/,
        std::string_view /*scene_id*/,
        ImVec2 rmin,
        ImVec2 rmax,
        const caliper_ui::UiSceneOpts& /*opts*/,
        const caliper_ui::UiCanvasInput& canvas_input,
        const caliper_ui::UiLookColors& /*look*/) override {
        vp_w_ = std::max(1.0f, rmax.x - rmin.x);
        vp_h_ = std::max(1.0f, rmax.y - rmin.y);
        if (!last_next_suppress_left_drag && canvas_input.down.left &&
            (canvas_input.dx != 0.0f || canvas_input.dy != 0.0f)) {
            camera_left_drag_moved = true;
        }
        BeginResult res;
        res.ok = true;
        res.input.canvas = canvas_input;
        return res;
    }

    void stage_points(std::string_view /*id*/, const caliper_ui::UiScenePoints& /*pts*/) override {}
    void stage_lines(std::string_view /*id*/, const caliper_ui::UiSceneLines& /*lines*/) override {}

    // Simple deterministic mapping: world [-2, 2] x [-1, 1] -> viewport [0, vp_w] x [vp_h, 0].
    std::pair<float, float> world_to_pixels(double x, double y, double /*z*/) const override {
        const float px = static_cast<float>((x + 2.0) * 0.25 * static_cast<double>(vp_w_));
        const float py = static_cast<float>((1.0 - y) * 0.5 * static_cast<double>(vp_h_));
        return {px, py};
    }

    std::tuple<double, double, double> pixels_to_world(float px, float py, double z) const override {
        const double wx = (static_cast<double>(px) / static_cast<double>(vp_w_)) * 4.0 - 2.0;
        const double wy = 1.0 - (static_cast<double>(py) / static_cast<double>(vp_h_)) * 2.0;
        return {wx, wy, z};
    }

    caliper_ui::UiSceneInput finish_viewport(ImDrawList* /*dl*/) override {
        return {};
    }

    void abort_viewport() override {
        ++abort_viewport_calls;
    }

private:
    float vp_w_ = 300.0f;
    float vp_h_ = 200.0f;
};

caliper_ui::UiFrameResult run_imgui_panel_frame(
    HeadlessImGui& gui,
    caliper_ui::UiVm& vm,
    nlohmann::json& states,
    float mx,
    float my,
    bool left_down,
    bool escape_down = false,
    caliper_ui::UiSceneProvider* scene_provider = nullptr,
    float wheel_y = 0.0f,
    const std::map<std::string, std::string>& slot_to_source = {}) {
    gui.step_input(mx, my, left_down, escape_down, wheel_y);
    ImGui::SetNextWindowPos(ImVec2(0.0f, 0.0f), ImGuiCond_Always);
    ImGui::SetNextWindowSize(ImVec2(900.0f, 600.0f), ImGuiCond_Always);
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(0.0f, 0.0f));
    ImGui::PushStyleVar(ImGuiStyleVar_WindowBorderSize, 0.0f);
    ImGui::Begin(
        "##gesture_test_win",
        nullptr,
        ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_NoMove | ImGuiWindowFlags_NoResize |
            ImGuiWindowFlags_NoSavedSettings | ImGuiWindowFlags_NoScrollbar);
    caliper_ui::UiLookColors look;
    std::vector<caliper_ui::UiWidgetRect> widgets;
    caliper_ui::ImGuiUiBackend backend(
        look, ImVec2(0.0f, 0.0f), ImVec2(900.0f, 600.0f), widgets, "test_panel", scene_provider);

    caliper_ui::UiFrameInput input;
    input.panel_id = "test_panel";
    input.width = 900.0f;
    input.height = 600.0f;
    input.states = states;
    input.slot_to_source = slot_to_source;
    caliper_ui::UiFrameResult res = vm.frame(input, backend);
    for (const auto& sw : res.state_writes)
        states[sw.id] = sw.value;

    ImGui::End();
    ImGui::PopStyleVar(2);
    gui.end_frame();
    return res;
}

}  // namespace

TEST_CASE("ui_gestures: lasso and hover share resolved key spaces and both canvas.mark forms") {
    HeadlessImGui gui;
    caliper_ui::UiVm vm;
    REQUIRE(vm.load(R"luau(
--!strict
return {
    draw = function(_ctx: UiContext): ()
        canvas.begin("marks", 260, 160)
        canvas.rect_filled(40, 40, 40, 40, theme.plate, { key = "tile", key_space = "slot" })
        canvas.mark(100, 40, 40, 40, { key = "box", key_space = "slot" })
        canvas.mark("point", 180, 60, { key_space = "slot" })
        local keys, _gesture = canvas.lasso("lasso", { key_space = "root", draw = false })
        state.set("keys", keys)
        local h = picks.hovered("root")
        state.set("hover", h and h.key or "none")
        canvas.finish()
    end,
}
)luau"));
    nlohmann::json states = nlohmann::json::object();
    auto frame = [&](float x, float y, bool down) {
        const auto result = run_imgui_panel_frame(gui, vm, states, x, y, down,
                                                 false, nullptr, 0, {{"slot", "root"}});
        REQUIRE_MESSAGE(result.ok(), result.error.message);
    };
    frame(60, 60, false);
    frame(60, 60, false);
    CHECK(states["hover"] == "tile");
    frame(120, 60, false);
    CHECK(states["hover"] == "box");
    frame(20, 20, true);
    frame(220, 20, true);
    frame(220, 100, true);
    frame(20, 100, true);
    frame(20, 20, false);
    CHECK(states["keys"] == nlohmann::json::array({"tile", "box", "point"}));
}

TEST_CASE("ui_gestures: geometry helpers handle concave polygons, polylines, and snap values") {
    // Concave U-shape: pocket at (50, 40) is outside, arms at (15, 50) and (85, 50) are inside.
    const std::vector<std::pair<float, float>> u_poly = {
        {0.0f, 0.0f},
        {30.0f, 0.0f},
        {30.0f, 70.0f},
        {70.0f, 70.0f},
        {70.0f, 0.0f},
        {100.0f, 0.0f},
        {100.0f, 100.0f},
        {0.0f, 100.0f},
    };
    CHECK(caliper_ui::gesture_point_in_polygon_even_odd(15.0f, 50.0f, u_poly));
    CHECK(caliper_ui::gesture_point_in_polygon_even_odd(85.0f, 50.0f, u_poly));
    CHECK(caliper_ui::gesture_point_in_polygon_even_odd(50.0f, 85.0f, u_poly));
    CHECK_FALSE(caliper_ui::gesture_point_in_polygon_even_odd(50.0f, 40.0f, u_poly));
    CHECK_FALSE(caliper_ui::gesture_point_in_polygon_even_odd(-5.0f, 50.0f, u_poly));
    // Boundary point counts as inside.
    CHECK(caliper_ui::gesture_point_in_polygon_even_odd(0.0f, 50.0f, u_poly));

    // L-shaped polyline of total length 200: (0,0) -> (100,0) -> (100,100).
    const std::vector<std::pair<double, double>> l_path = {
        {0.0, 0.0},
        {100.0, 0.0},
        {100.0, 100.0},
    };
    double px = 0.0, py = 0.0, pt = 0.0;
    REQUIRE(caliper_ui::gesture_project_onto_polyline(50.0, -15.0, l_path, &px, &py, &pt));
    CHECK(px == doctest::Approx(50.0));
    CHECK(py == doctest::Approx(0.0));
    CHECK(pt == doctest::Approx(0.25));

    REQUIRE(caliper_ui::gesture_project_onto_polyline(120.0, 50.0, l_path, &px, &py, &pt));
    CHECK(px == doctest::Approx(100.0));
    CHECK(py == doctest::Approx(50.0));
    CHECK(pt == doctest::Approx(0.75));

    double ex = 0.0, ey = 0.0;
    REQUIRE(caliper_ui::gesture_eval_polyline_at_t(l_path, 0.75, &ex, &ey));
    CHECK(ex == doctest::Approx(100.0));
    CHECK(ey == doctest::Approx(50.0));

    // Snap values prefer bounded candidates inside [min, max].
    const std::vector<double> snaps = {0.0, 25.0, 60.0, 100.0};
    CHECK(caliper_ui::gesture_snap_to_values(28.0, snaps, std::nullopt, std::nullopt) == doctest::Approx(25.0));
    CHECK(caliper_ui::gesture_snap_to_values(20.0, snaps, 30.0, 100.0) == doctest::Approx(60.0));
}

TEST_CASE("ui_gestures: strict Luau types accept drag, brush, lasso, mark, keys, and state.set") {
    constexpr const char* kSrc = R"(--!strict
local hx = 80.0
local hy = 60.0

return {
    draw = function(_ctx: UiContext): ()
        canvas.begin("c", 240, 160)
        local drag: DragState
        hx, hy, drag = canvas.drag("knob", hx, hy, {
            axis = "x",
            min_x = 20,
            max_x = 220,
            snap_x = 5,
            radius = 12,
        })
        canvas.circle_filled(hx, hy, 8, theme.accent, { id = "knob", key = "k0", key_space = "main" })
        canvas.rect(10, 10, 20, 20, theme.line, 1, { key = 1, key_space = "main" })
        canvas.text(40, 20, "lbl", theme.text, { key = "t1", key_space = "main" })
        canvas.mark("m1", 120, 80, { space = "pixels", key_space = "main" })
        local bkeys, bstate = canvas.brush("b1", { key_space = "main", draw = true, clear_on_click = true })
        local lkeys, lstate = canvas.lasso("l1", { key_space = "main", draw = false })
        if bstate.changed then
            state.set("brushed", bkeys)
        end
        if lstate.changed then
            state.set("lassoed", lkeys)
        end
        canvas.finish()

        if plot.begin("p", { x_min = 0, x_max = 10, y_min = 0, y_max = 10, width = 200, height = 140 }) then
            plot.scatter("pts", { 1, 2, 3 }, { 2, 4, 6 }, { keys = { 10, 20, 30 }, key_space = "pts" })
            local pkeys, pstate = canvas.brush("pb", { key_space = "pts" })
            if pstate.has_selection and pstate.plot_bounds ~= nil then
                state.set("pkeys", pkeys)
            end
            plot.finish()
        end
    end,
}
)";
    const caliper_ui::UiCheckResult check = caliper_ui::check_and_compile_ui_piece(kSrc);
    INFO("diag=" << check.diagnostic.code << " " << check.diagnostic.message);
    CHECK(check.ok());
    CHECK(check.analysis.has_continuous_ui_gesture);
    CHECK(check.analysis.has_continuous_gesture);
    CHECK(check.lint.empty());
}

TEST_CASE("ui_gestures: ui_lint recognizes canvas.drag, canvas.brush, and canvas.lasso as continuous gestures") {
    constexpr const char* kDragOnly = R"(--!strict
local x, y = 50.0, 50.0
return {
    draw = function(_ctx: UiContext): ()
        canvas.begin("c", 200, 160)
        x, y = canvas.drag("h", x, y, { radius = 10 })
        canvas.circle_filled(x, y, 6, theme.accent, { id = "h" })
        canvas.finish()
    end,
}
)";
    constexpr const char* kBrushOnly = R"(--!strict
return {
    draw = function(_ctx: UiContext): ()
        canvas.begin("c", 200, 160)
        canvas.circle_filled(50, 50, 6, theme.accent, { key = 1 })
        local _keys = canvas.brush("b")
        canvas.finish()
    end,
}
)";
    constexpr const char* kLassoOnly = R"(--!strict
return {
    draw = function(_ctx: UiContext): ()
        canvas.begin("c", 200, 160)
        canvas.circle_filled(50, 50, 6, theme.accent, { key = 1 })
        local _keys = canvas.lasso("l")
        canvas.finish()
    end,
}
)";
    for (const char* src : {kDragOnly, kBrushOnly, kLassoOnly}) {
        const caliper_ui::UiCheckResult r = caliper_ui::check_and_compile_ui_piece(src);
        CHECK(r.ok());
        CHECK(r.analysis.has_continuous_ui_gesture);
        CHECK(r.analysis.has_continuous_gesture);
        CHECK(r.lint.empty());
    }
}

TEST_CASE("ui_gestures: canvas.drag owns press, zero-jump offset, out-of-bounds capture, clamp, release, and Escape") {
    HeadlessImGui gui;
    caliper_ui::UiVm vm;

    constexpr const char* kSrc = R"(--!strict
local hx = 100.0
local hy = 80.0

return {
    draw = function(_ctx: UiContext): ()
        canvas.begin("drag_stage", 300, 200)
        canvas.rect_filled(0, 0, 300, 200, theme.deep)
        canvas.circle_filled(hx, hy, 10, theme.accent, { id = "knob" })
        local drag: DragState
        hx, hy, drag = canvas.drag("knob", hx, hy, {
            min_x = 20,
            max_x = 260,
            min_y = 20,
            max_y = 180,
        })
        state.set("hx", hx)
        state.set("hy", hy)
        state.set("active", drag.active)
        state.set("started", drag.started)
        state.set("changed", drag.changed)
        state.set("released", drag.released)
        state.set("cancelled", drag.cancelled)
        canvas.finish()
    end,
}
)";
    REQUIRE(vm.load(kSrc));
    nlohmann::json states = nlohmann::json::object();

    // Frame 0: idle hover 4 px off-center inside radius-10 circle at (100, 80).
    auto r = run_imgui_panel_frame(gui, vm, states, 104.0f, 82.0f, false);
    REQUIRE(r.ok());
    CHECK(states["hx"].get<double>() == doctest::Approx(100.0));
    CHECK(states["hy"].get<double>() == doctest::Approx(80.0));
    CHECK(states["active"].get<bool>() == false);

    // Frame 1: press at (104, 82) -> captures with zero jump!
    r = run_imgui_panel_frame(gui, vm, states, 104.0f, 82.0f, true);
    REQUIRE(r.ok());
    CHECK(states["started"].get<bool>() == true);
    CHECK(states["active"].get<bool>() == true);
    CHECK(states["hx"].get<double>() == doctest::Approx(100.0));
    CHECK(states["hy"].get<double>() == doctest::Approx(80.0));

    // Frame 2: fast move far outside canvas bounds (520, 410) -> stays captured and clamps to (260, 180).
    r = run_imgui_panel_frame(gui, vm, states, 520.0f, 410.0f, true);
    REQUIRE(r.ok());
    CHECK(states["active"].get<bool>() == true);
    CHECK(states["changed"].get<bool>() == true);
    CHECK(states["hx"].get<double>() == doctest::Approx(260.0));
    CHECK(states["hy"].get<double>() == doctest::Approx(180.0));

    // Frame 3: move back inside to (154, 112) -> offset (-4, -2) yields (150, 110).
    r = run_imgui_panel_frame(gui, vm, states, 154.0f, 112.0f, true);
    REQUIRE(r.ok());
    CHECK(states["active"].get<bool>() == true);
    CHECK(states["hx"].get<double>() == doctest::Approx(150.0));
    CHECK(states["hy"].get<double>() == doctest::Approx(110.0));

    // Frame 4: release -> commits (150, 110).
    r = run_imgui_panel_frame(gui, vm, states, 154.0f, 112.0f, false);
    REQUIRE(r.ok());
    CHECK(states["active"].get<bool>() == false);
    CHECK(states["released"].get<bool>() == true);
    CHECK(states["hx"].get<double>() == doctest::Approx(150.0));
    CHECK(states["hy"].get<double>() == doctest::Approx(110.0));

    // Frame 5..7: start a new drag from (150, 110), drag to (220, 140), then press Escape -> snaps straight back to (150, 110)!
    r = run_imgui_panel_frame(gui, vm, states, 150.0f, 110.0f, true);
    REQUIRE(r.ok());
    CHECK(states["started"].get<bool>() == true);

    r = run_imgui_panel_frame(gui, vm, states, 220.0f, 140.0f, true);
    REQUIRE(r.ok());
    CHECK(states["hx"].get<double>() == doctest::Approx(220.0));
    CHECK(states["hy"].get<double>() == doctest::Approx(140.0));

    r = run_imgui_panel_frame(gui, vm, states, 220.0f, 140.0f, true, /*escape_down=*/true);
    REQUIRE(r.ok());
    CHECK(states["active"].get<bool>() == false);
    CHECK(states["cancelled"].get<bool>() == true);
    CHECK(states["changed"].get<bool>() == true);
    CHECK(states["hx"].get<double>() == doctest::Approx(150.0));
    CHECK(states["hy"].get<double>() == doctest::Approx(110.0));
}

TEST_CASE("ui_gestures: canvas.drag constraints (axis, snap, polyline path + t, transform + radius before draw)") {
    HeadlessImGui gui;
    caliper_ui::UiVm vm;

    constexpr const char* kSrc = R"(--!strict
local px = 20.0
local py = 100.0
local ax = 60.0
local ay = 40.0

return {
    draw = function(_ctx: UiContext): ()
        canvas.begin("constraints", 360, 240)
        canvas.push_transform()
        canvas.translate(20, 20)
        canvas.scale(1.5, 1.5)

        -- Constrained polyline drag called BEFORE drawing handle (uses radius fallback).
        local pdrag: DragState
        px, py, pdrag = canvas.drag("path_knob", px, py, {
            path = { { 20, 100 }, { 120, 100 }, { 120, 20 } },
            snap_values = { 0.0, 0.25, 0.5, 0.75, 1.0 },
            radius = 14,
        })
        canvas.circle_filled(px, py, 6, theme.accent, { id = "path_knob" })

        -- Axis-locked snapped drag.
        local adrag: DragState
        ax, ay, adrag = canvas.drag("axis_knob", ax, ay, {
            axis = "x",
            min_x = 20,
            max_x = 140,
            snap_x = 20,
            radius = 12,
        })
        canvas.circle_filled(ax, ay, 6, theme.warning, { id = "axis_knob" })
        canvas.pop_transform()

        state.set("px", px)
        state.set("py", py)
        state.set("pt", pdrag.t or -1)
        state.set("ax", ax)
        state.set("ay", ay)
        canvas.finish()
    end,
}
)";
    REQUIRE(vm.load(kSrc));
    nlohmann::json states = nlohmann::json::object();

    // Screen position of local (20, 100) under translate(20, 20) + scale(1.5, 1.5) is (50, 170).
    // Frame 0: idle -> initial t == 0.0.
    auto r = run_imgui_panel_frame(gui, vm, states, 50.0f, 170.0f, false);
    REQUIRE(r.ok());
    CHECK(states["pt"].get<double>() == doctest::Approx(0.0));

    // Frame 1: press on path_knob at (50, 170).
    r = run_imgui_panel_frame(gui, vm, states, 50.0f, 170.0f, true);
    REQUIRE(r.ok());

    // Frame 2: drag to screen (200, 110) -> local (120, 60) -> total path len 180,
    // distance along path = 100 + 40 = 140 -> t = 140/180 = 0.777... snaps to 0.75 -> s = 135 -> (120, 65).
    r = run_imgui_panel_frame(gui, vm, states, 200.0f, 110.0f, true);
    REQUIRE(r.ok());
    CHECK(states["pt"].get<double>() == doctest::Approx(0.75));
    CHECK(states["px"].get<double>() == doctest::Approx(120.0));
    CHECK(states["py"].get<double>() == doctest::Approx(65.0));

    // Frame 3: release path_knob.
    r = run_imgui_panel_frame(gui, vm, states, 200.0f, 110.0f, false);
    REQUIRE(r.ok());

    // Frame 4..6: drag axis_knob from local (60, 40) [screen (110, 80)] to screen (182, 190) [local (108, 113.3)].
    // axis="x" keeps ay==40, snap_x=20 snaps 108 -> 100.
    r = run_imgui_panel_frame(gui, vm, states, 110.0f, 80.0f, true);
    REQUIRE(r.ok());
    r = run_imgui_panel_frame(gui, vm, states, 182.0f, 190.0f, true);
    REQUIRE(r.ok());
    CHECK(states["ax"].get<double>() == doctest::Approx(100.0));
    CHECK(states["ay"].get<double>() == doctest::Approx(40.0));
    r = run_imgui_panel_frame(gui, vm, states, 182.0f, 190.0f, false);
    REQUIRE(r.ok());
}

TEST_CASE("ui_gestures: plot.begin supports plot-space drag, keyed scatter brush, plot_bounds, and suppresses ImPlot pan") {
    HeadlessImGui gui;
    caliper_ui::UiVm vm;

    constexpr const char* kSrc = R"(--!strict
local hx = 2.0
local hy = 2.0

return {
    draw = function(_ctx: UiContext): ()
        if plot.begin("InteractivePlot", { width = 320, height = 220, legend = false }) then
            -- Fixed initial limits only on frame 1 would normally let ImPlot pan freely.
            -- Here we leave limits unlocked on subsequent frames via no x_min/x_max after seeding,
            -- OR check that dragging does not pan unlocked ImPlot axes.
            plot.scatter("pts", { 1, 5, 9 }, { 1, 5, 9 }, { keys = { "p1", "p5", "p9" } })
            local drag: DragState
            hx, hy, drag = canvas.drag("pt_handle", hx, hy, { space = "plot", radius = 14 })
            canvas.circle_filled(hx, hy, 6, theme.warning, { space = "plot", screen_space = true, id = "pt_handle" })

            local bkeys, bstate = canvas.brush("plot_brush")
            local lim = plot.limits()
            local sx0, sy0 = plot.plot_to_pixels(2.0, 2.0)
            local sx1, sy1 = plot.plot_to_pixels(8.0, 8.0)
            local bx0, by0 = plot.plot_to_pixels(3.5, 6.5)
            local bx1, by1 = plot.plot_to_pixels(6.5, 3.5)

            state.set("handle", { hx, hy })
            state.set("lims", { lim.x_min, lim.x_max, lim.y_min, lim.y_max })
            state.set("pts_px", { sx0, sy0, sx1, sy1, bx0, by0, bx1, by1 })
            state.set("bkeys", bkeys)
            state.set("bhas", bstate.has_selection)
            if bstate.plot_bounds ~= nil then
                state.set("pbounds", {
                    bstate.plot_bounds.x0,
                    bstate.plot_bounds.x1,
                    bstate.plot_bounds.y0,
                    bstate.plot_bounds.y1,
                })
            end
            plot.finish()
        end
    end,
}
)";
    REQUIRE(vm.load(kSrc));
    nlohmann::json states = nlohmann::json::object();

    // Warm up 2 frames so ImPlot auto-fits [1,9]x[1,9] and caches screen coords.
    auto r = run_imgui_panel_frame(gui, vm, states, 10.0f, 10.0f, false);
    INFO("plot frame 0 err=" << r.error.code << " " << r.error.message);
    REQUIRE(r.ok());
    r = run_imgui_panel_frame(gui, vm, states, 10.0f, 10.0f, false);
    REQUIRE(r.ok());

    const double base_x0 = states["lims"][0].get<double>();
    const double base_x1 = states["lims"][1].get<double>();
    const double base_y0 = states["lims"][2].get<double>();
    const double base_y1 = states["lims"][3].get<double>();
    const float sx0 = static_cast<float>(states["pts_px"][0].get<double>());
    const float sy0 = static_cast<float>(states["pts_px"][1].get<double>());
    const float sx1 = static_cast<float>(states["pts_px"][2].get<double>());
    const float sy1 = static_cast<float>(states["pts_px"][3].get<double>());

    // Drag the plot-space handle from (2,2) to (8,8): ImPlot limits MUST NOT pan!
    r = run_imgui_panel_frame(gui, vm, states, sx0, sy0, false);
    REQUIRE(r.ok());
    r = run_imgui_panel_frame(gui, vm, states, sx0, sy0, true);
    REQUIRE(r.ok());
    r = run_imgui_panel_frame(gui, vm, states, sx1, sy1, true);
    REQUIRE(r.ok());
    CHECK(states["handle"][0].get<double>() == doctest::Approx(8.0).epsilon(0.15));
    CHECK(states["handle"][1].get<double>() == doctest::Approx(8.0).epsilon(0.15));
    CHECK(states["lims"][0].get<double>() == doctest::Approx(base_x0).epsilon(1e-3));
    CHECK(states["lims"][1].get<double>() == doctest::Approx(base_x1).epsilon(1e-3));
    CHECK(states["lims"][2].get<double>() == doctest::Approx(base_y0).epsilon(1e-3));
    CHECK(states["lims"][3].get<double>() == doctest::Approx(base_y1).epsilon(1e-3));
    r = run_imgui_panel_frame(gui, vm, states, sx1, sy1, false);
    REQUIRE(r.ok());

    // Now brush around (5, 5) — encloses ONLY "p5" on the exact same frame and reports plot_bounds!
    const float bx0 = static_cast<float>(states["pts_px"][4].get<double>());
    const float by0 = static_cast<float>(states["pts_px"][5].get<double>());
    const float bx1 = static_cast<float>(states["pts_px"][6].get<double>());
    const float by1 = static_cast<float>(states["pts_px"][7].get<double>());

    r = run_imgui_panel_frame(gui, vm, states, bx0, by0, true);
    REQUIRE(r.ok());
    r = run_imgui_panel_frame(gui, vm, states, bx1, by1, true);
    REQUIRE(r.ok());
    CHECK(states["bhas"].get<bool>() == true);
    REQUIRE(states["bkeys"].is_array());
    REQUIRE(states["bkeys"].size() == 1);
    CHECK(states["bkeys"][0].get<std::string>() == "p5");
    CHECK(states["pbounds"][0].get<double>() == doctest::Approx(3.5).epsilon(0.2));
    CHECK(states["pbounds"][1].get<double>() == doctest::Approx(6.5).epsilon(0.2));
    CHECK(states["pbounds"][2].get<double>() == doctest::Approx(3.5).epsilon(0.2));
    CHECK(states["pbounds"][3].get<double>() == doctest::Approx(6.5).epsilon(0.2));
    CHECK(states["lims"][0].get<double>() == doctest::Approx(base_x0).epsilon(1e-3));
    CHECK(states["lims"][2].get<double>() == doctest::Approx(base_y0).epsilon(1e-3));
}

TEST_CASE("ui_gestures: scene.begin supports world drag, lasso, camera suppression, and stages UiRegionGesture for GPU") {
    HeadlessImGui gui;
    RecordingSceneProvider scene_provider;
    caliper_ui::UiVm vm;

    constexpr const char* kSrc = R"(--!strict
local wx = -1.0
local wy = 0.0

return {
    draw = function(_ctx: UiContext): ()
        if scene.begin("world_vp", 400, 200, { interactive = true }) then
            -- World handle drag at (-1, 0) -> viewport pixel (100, 100)
            local drag: DragState
            wx, wy, drag = canvas.drag("w_knob", wx, wy, { space = "world", z = 0, radius = 12 })
            canvas.circle_filled(wx, wy, 7, theme.warning, { space = "world", screen_space = true, id = "w_knob" })

            -- Three world-space marks: mA at (0.5, 0.2) -> (250, 80), mB at (1.0, -0.2) -> (300, 120), mC at (-1.5, 0.8) -> (50, 20)
            canvas.mark("mA", 0.5, 0.2, { space = "world", key_space = "gpu_pts" })
            canvas.mark("mB", 1.0, -0.2, { space = "world", key_space = "gpu_pts" })
            canvas.mark("mC", -1.5, 0.8, { space = "world", key_space = "gpu_pts" })

            local lkeys, lstate = canvas.lasso("scene_lasso", { key_space = "gpu_pts" })
            state.set("wx", wx)
            state.set("wy", wy)
            state.set("lkeys", lkeys)
            state.set("lhas", lstate.has_selection)
            state.set("lcancelled", lstate.cancelled)
            state.set("lcleared", lstate.cleared)
            scene.finish()
        end
    end,
}
)";
    REQUIRE(vm.load(kSrc));
    nlohmann::json states = nlohmann::json::object();

    auto step_scene = [&](float mx, float my, bool down, bool esc = false) {
        return run_imgui_panel_frame(gui, vm, states, mx, my, down, esc, &scene_provider);
    };

    // Idle frame: establishes scope_suppresses_navigation (because scene_lasso is active in this scope).
    auto r = step_scene(100.0f, 100.0f, false);
    REQUIRE(r.ok());

    // Drag world handle from (100, 100) [world (-1, 0)] to (200, 50) [world (0, 0.5)].
    r = step_scene(100.0f, 100.0f, true);
    REQUIRE(r.ok());
    r = step_scene(200.0f, 50.0f, true);
    REQUIRE(r.ok());
    CHECK(states["wx"].get<double>() == doctest::Approx(0.0).epsilon(0.05));
    CHECK(states["wy"].get<double>() == doctest::Approx(0.5).epsilon(0.05));
    CHECK_FALSE(scene_provider.camera_left_drag_moved);
    CHECK(scene_provider.suppress_left_drag_camera_calls > 0);
    r = step_scene(200.0f, 50.0f, false);
    REQUIRE(r.ok());

    // Draw a polygon lasso enclosing mA (250, 80) and mB (300, 120) while excluding mC (50, 20).
    scene_provider.staged_gestures.clear();
    r = step_scene(220.0f, 50.0f, true);
    REQUIRE(r.ok());
    r = step_scene(340.0f, 50.0f, true);
    REQUIRE(r.ok());
    r = step_scene(340.0f, 150.0f, true);
    REQUIRE(r.ok());
    r = step_scene(220.0f, 150.0f, true);
    REQUIRE(r.ok());
    // Same-frame keys returned while still dragging!
    CHECK(states["lhas"].get<bool>() == true);
    REQUIRE(states["lkeys"].size() == 2);
    CHECK(states["lkeys"][0].get<std::string>() == "mA");
    CHECK(states["lkeys"][1].get<std::string>() == "mB");

    // Release lasso -> publishes released UiRegionGesture with vertices and space="gpu_pts".
    r = step_scene(220.0f, 150.0f, false);
    REQUIRE(r.ok());
    REQUIRE_FALSE(scene_provider.staged_gestures.empty());
    const auto& last_g = scene_provider.staged_gestures.back();
    CHECK(last_g.kind == caliper_ui::UiRegionGestureKind::Lasso);
    CHECK(last_g.released == true);
    CHECK(last_g.active == false);
    CHECK(last_g.vertices.size() == 4);
    REQUIRE(last_g.space.has_value());
    CHECK(*last_g.space == "gpu_pts");
    CHECK(last_g.seq > 0);
    CHECK_FALSE(scene_provider.camera_left_drag_moved);

    // Start a second lasso and press Escape -> restores previous {mA, mB} selection!
    r = step_scene(10.0f, 10.0f, true);
    REQUIRE(r.ok());
    r = step_scene(90.0f, 10.0f, true);
    REQUIRE(r.ok());
    r = step_scene(90.0f, 60.0f, true);
    REQUIRE(r.ok());
    r = step_scene(90.0f, 60.0f, true, /*esc=*/true);
    REQUIRE(r.ok());
    CHECK(states["lcancelled"].get<bool>() == true);
    CHECK(states["lhas"].get<bool>() == true);
    REQUIRE(states["lkeys"].size() == 2);
    CHECK(states["lkeys"][0].get<std::string>() == "mA");
    CHECK(states["lkeys"][1].get<std::string>() == "mB");

    // Release mouse after cancel, then empty click -> clears selection and publishes UiRegionGestureKind::Clear!
    r = step_scene(90.0f, 60.0f, false);
    REQUIRE(r.ok());
    r = step_scene(15.0f, 15.0f, true);
    REQUIRE(r.ok());
    INFO("after press states=" << states.dump() << " last_kind=" << static_cast<int>(scene_provider.staged_gestures.back().kind));
    r = step_scene(15.5f, 15.5f, false);
    REQUIRE(r.ok());
    INFO("after release states=" << states.dump() << " last_kind=" << static_cast<int>(scene_provider.staged_gestures.back().kind));
    CHECK(states["lcleared"].get<bool>() == true);
    CHECK(states["lhas"].get<bool>() == false);
    CHECK(states["lkeys"].empty());
    CHECK(scene_provider.staged_gestures.back().kind == caliper_ui::UiRegionGestureKind::Clear);
}

TEST_CASE("ui_gestures: lasso enforces >= 2 px decimation, a vertex bound without a frame failure, and clear_on_click=false") {
    caliper_ui::UiGestureStore store;
    caliper_ui::UiRegionOptions opts;
    opts.clear_on_click = false;

    caliper_ui::UiGesturePointer ptr;
    ptr.valid = true;
    ptr.hovered = true;
    ptr.surface_active = true;
    ptr.surface_w = 5000.0f;
    ptr.surface_h = 5000.0f;

    // Frame 1: press at (10, 10).
    store.begin_frame();
    store.begin_scope("canvas:test");
    ptr.local_x = 10.0f;
    ptr.local_y = 10.0f;
    ptr.left_down = true;
    ptr.left_pressed = true;
    ptr.left_released = false;
    auto res = store.step_lasso("canvas:test", "l", opts, ptr, false);
    store.end_scope("canvas:test");
    store.end_frame();
    REQUIRE(res.state.points.size() == 1);

    // Frame 2: move only 1.0 px -> decimated away (< 2.0 px).
    store.begin_frame();
    store.begin_scope("canvas:test");
    ptr.left_pressed = false;
    ptr.local_x = 11.0f;
    ptr.local_y = 10.0f;
    res = store.step_lasso("canvas:test", "l", opts, ptr, false);
    store.end_scope("canvas:test");
    store.end_frame();
    CHECK(res.state.points.size() == 1);

    // Each move past the decimation distance appends one vertex, up to the cap that the next check tests.
    constexpr std::size_t kMoves = 100;
    for (std::size_t i = 0; i < kMoves; ++i) {
        store.begin_frame();
        store.begin_scope("canvas:test");
        ptr.local_x = 10.0f + static_cast<float>((i % 200) * 3 + 3);
        ptr.local_y = 10.0f + static_cast<float>((i / 200) * 3 + 3);
        res = store.step_lasso("canvas:test", "l", opts, ptr, false);
        store.end_scope("canvas:test");
        store.end_frame();
    }
    CHECK(res.state.points.size() == kMoves + 1);

    // The lasso keeps at most kGestureLassoVerticesMax vertices; further moves are dropped and the
    // frame does not fail.
    constexpr std::size_t kLassoVerticesMax = caliper_ui::limits::kGestureLassoVerticesMax;
    for (std::size_t i = res.state.points.size(); i < kLassoVerticesMax + 2; ++i) {
        store.begin_frame();
        store.begin_scope("canvas:test");
        ptr.local_x = 10.0f + static_cast<float>(i % 2) * 50.0f;
        ptr.local_y = 20.0f;
        res = store.step_lasso("canvas:test", "l", opts, ptr, false);
        store.end_scope("canvas:test");
        store.end_frame();
    }
    CHECK(res.state.points.size() == kLassoVerticesMax);

    // Release to keep selection.
    store.begin_frame();
    store.begin_scope("canvas:test");
    ptr.left_down = false;
    ptr.left_released = true;
    res = store.step_lasso("canvas:test", "l", opts, ptr, false);
    store.end_scope("canvas:test");
    store.end_frame();
    CHECK(res.state.has_selection);

    // Empty click with clear_on_click = false preserves existing selection.
    store.begin_frame();
    store.begin_scope("canvas:test");
    ptr.local_x = 5.0f;
    ptr.local_y = 5.0f;
    ptr.left_down = true;
    ptr.left_pressed = true;
    ptr.left_released = false;
    store.step_lasso("canvas:test", "l", opts, ptr, false);
    store.end_scope("canvas:test");
    store.end_frame();

    store.begin_frame();
    store.begin_scope("canvas:test");
    ptr.left_down = false;
    ptr.left_pressed = false;
    ptr.left_released = true;
    res = store.step_lasso("canvas:test", "l", opts, ptr, false);
    store.end_scope("canvas:test");
    store.end_frame();
    CHECK_FALSE(res.state.cleared);
    CHECK(res.state.has_selection);
    CHECK(res.state.points.size() == kLassoVerticesMax);
}

TEST_CASE("ui_gestures: script-drawn marks register across FillOpts, StrokeOpts, TextOpts, ImageOpts, and explicit marks") {
    HeadlessImGui gui;
    caliper_ui::UiVm vm;

    constexpr const char* kSrc = R"(--!strict
return {
    draw = function(_ctx: UiContext): ()
        canvas.begin("marks_stage", 300, 200)
        canvas.rect_filled(0, 0, 300, 200, theme.deep)
        -- FillOpts.key at (40, 40)
        canvas.circle_filled(40, 40, 8, theme.accent, { key = "fill_k" })
        -- StrokeOpts.key at (80, 40)
        canvas.rect(70, 30, 20, 20, theme.line, 1.5, { key = "stroke_k" })
        -- TextOpts.key at (120, 40)
        canvas.text(120, 40, "T", theme.text, { key = "text_k" })
        -- ImageOpts.key at center (160, 40)
        canvas.image(150, 30, 20, 20, { 0, 1, 1, 0 }, 2, 2, { key = "img_k" })
        -- Path fill key at center (200, 40)
        canvas.begin_path()
        canvas.move_to(190, 30)
        canvas.line_to(210, 30)
        canvas.line_to(210, 50)
        canvas.line_to(190, 50)
        canvas.close_path()
        canvas.fill(theme.warning, { key = "path_k" })
        -- Out-of-box mark at (270, 170)
        canvas.circle_filled(270, 170, 8, theme.secondary, { key = "outside_k" })

        local bkeys, _bs = canvas.brush("all_marks")
        local ekeys, _es = canvas.brush("explicit_marks", {
            draw = false,
            marks = {
                { key = 101, x = 60, y = 40 },
                { key = 202, x = 260, y = 170 },
            },
        })
        state.set("bkeys", bkeys)
        state.set("ekeys", ekeys)
        canvas.finish()
    end,
}
)";
    REQUIRE(vm.load(kSrc));
    nlohmann::json states = nlohmann::json::object();

    auto r = run_imgui_panel_frame(gui, vm, states, 20.0f, 20.0f, false);
    REQUIRE(r.ok());
    r = run_imgui_panel_frame(gui, vm, states, 20.0f, 20.0f, true);
    REQUIRE(r.ok());
    r = run_imgui_panel_frame(gui, vm, states, 220.0f, 70.0f, true);
    REQUIRE(r.ok());

    REQUIRE(states["bkeys"].is_array());
    REQUIRE(states["bkeys"].size() == 5);
    CHECK(states["bkeys"][0].get<std::string>() == "fill_k");
    CHECK(states["bkeys"][1].get<std::string>() == "stroke_k");
    CHECK(states["bkeys"][2].get<std::string>() == "text_k");
    CHECK(states["bkeys"][3].get<std::string>() == "img_k");
    CHECK(states["bkeys"][4].get<std::string>() == "path_k");
    // Only the first brush captured the pointer (single-capture exclusivity).
    CHECK(states["ekeys"].empty());
}

TEST_CASE("ui_gestures: opts.marks explicit selection, brush Escape restore, and option error validation") {
    HeadlessImGui gui;
    caliper_ui::UiVm vm;

    constexpr const char* kExplicitSrc = R"(--!strict
return {
    draw = function(_ctx: UiContext): ()
        canvas.begin("explicit_stage", 300, 200)
        canvas.rect_filled(0, 0, 300, 200, theme.deep)
        local keys, bs = canvas.brush("ex", {
            draw = false,
            marks = {
                { key = 10, x = 50, y = 50 },
                { key = 20, x = 150, y = 50 },
                { key = 30, x = 250, y = 150 },
            },
        })
        state.set("keys", keys)
        state.set("has", bs.has_selection)
        state.set("cancelled", bs.cancelled)
        canvas.finish()
    end,
}
)";
    REQUIRE(vm.load(kExplicitSrc));
    nlohmann::json states = nlohmann::json::object();

    // First brush selects key 10 and key 20.
    REQUIRE(run_imgui_panel_frame(gui, vm, states, 30.0f, 30.0f, false).ok());
    REQUIRE(run_imgui_panel_frame(gui, vm, states, 30.0f, 30.0f, true).ok());
    REQUIRE(run_imgui_panel_frame(gui, vm, states, 170.0f, 80.0f, true).ok());
    REQUIRE(run_imgui_panel_frame(gui, vm, states, 170.0f, 80.0f, false).ok());
    REQUIRE(states["keys"].size() == 2);
    CHECK(states["keys"][0].get<double>() == doctest::Approx(10.0));
    CHECK(states["keys"][1].get<double>() == doctest::Approx(20.0));

    // Second brush over key 30, then Escape restores prior {10, 20} selection!
    REQUIRE(run_imgui_panel_frame(gui, vm, states, 220.0f, 120.0f, true).ok());
    REQUIRE(run_imgui_panel_frame(gui, vm, states, 280.0f, 180.0f, true).ok());
    REQUIRE(states["keys"].size() == 1);
    CHECK(states["keys"][0].get<double>() == doctest::Approx(30.0));

    REQUIRE(run_imgui_panel_frame(gui, vm, states, 280.0f, 180.0f, true, /*escape_down=*/true).ok());
    CHECK(states["cancelled"].get<bool>() == true);
    CHECK(states["has"].get<bool>() == true);
    REQUIRE(states["keys"].size() == 2);
    CHECK(states["keys"][0].get<double>() == doctest::Approx(10.0));
    CHECK(states["keys"][1].get<double>() == doctest::Approx(20.0));

    // Invalid option values rejected cleanly at runtime.
    constexpr const char* kBadPath = R"(--!strict
return {
    draw = function(_ctx: UiContext): ()
        canvas.begin("bad", 200, 120)
        canvas.drag("d", 10, 10, { path = { { 10, 10 } } })
        canvas.finish()
    end,
}
)";
    caliper_ui::UiVm bad_vm;
    REQUIRE(bad_vm.load(kBadPath));
    nlohmann::json bad_states = nlohmann::json::object();
    const auto bad_res = run_imgui_panel_frame(gui, bad_vm, bad_states, 10.0f, 10.0f, false);
    CHECK_FALSE(bad_res.ok());
    CHECK(bad_res.error.code == caliper_codes::kProgramUiError);
}

TEST_CASE("ui_gestures: sub-slop click with clear_on_click=false publishes inactive UiRegionGesture in scene.begin") {
    HeadlessImGui gui;
    RecordingSceneProvider scene_provider;
    caliper_ui::UiVm vm;

    constexpr const char* kBrushSrc = R"(--!strict
return {
    draw = function(_ctx: UiContext): ()
        if scene.begin("vp_brush", 300, 200, { interactive = true }) then
            canvas.mark("m1", 100, 100, { space = "pixels" })
            local keys, st = canvas.brush("b", { clear_on_click = false })
            state.set("keys", keys)
            state.set("has", st.has_selection)
            state.set("active", st.active)
            state.set("released", st.released)
            scene.finish()
        end
    end,
}
)";
    REQUIRE(vm.load(kBrushSrc));
    nlohmann::json states = nlohmann::json::object();

    auto step = [&](float mx, float my, bool down) {
        return run_imgui_panel_frame(gui, vm, states, mx, my, down, false, &scene_provider);
    };

    // Sub-slop click with NO prior selection -> must publish Clear with active == false, released == true.
    REQUIRE(step(40.0f, 40.0f, false).ok());
    scene_provider.staged_gestures.clear();
    REQUIRE(step(40.0f, 40.0f, true).ok());
    REQUIRE_FALSE(scene_provider.staged_gestures.empty());
    CHECK(scene_provider.staged_gestures.back().active == true);

    REQUIRE(step(41.0f, 41.0f, false).ok());
    REQUIRE(scene_provider.staged_gestures.size() >= 2);
    CHECK(scene_provider.staged_gestures.back().kind == caliper_ui::UiRegionGestureKind::Clear);
    CHECK(scene_provider.staged_gestures.back().active == false);
    CHECK(scene_provider.staged_gestures.back().released == true);

    // Establish a brush selection enclosing m1 at (100, 100), then do a sub-slop click with clear_on_click=false.
    REQUIRE(step(60.0f, 60.0f, true).ok());
    REQUIRE(step(140.0f, 140.0f, true).ok());
    REQUIRE(step(140.0f, 140.0f, false).ok());
    REQUIRE(states["has"].get<bool>() == true);
    REQUIRE(states["keys"].size() == 1);

    scene_provider.staged_gestures.clear();
    REQUIRE(step(10.0f, 10.0f, true).ok());
    REQUIRE_FALSE(scene_provider.staged_gestures.empty());
    CHECK(scene_provider.staged_gestures.back().active == true);

    REQUIRE(step(11.0f, 11.0f, false).ok());
    REQUIRE(scene_provider.staged_gestures.size() >= 2);
    const auto& restored_brush = scene_provider.staged_gestures.back();
    CHECK(restored_brush.kind == caliper_ui::UiRegionGestureKind::Brush);
    CHECK(restored_brush.active == false);
    CHECK(restored_brush.released == true);
    CHECK(restored_brush.x0 == doctest::Approx(60.0f));
    CHECK(restored_brush.x1 == doctest::Approx(140.0f));
    CHECK(states["has"].get<bool>() == true);
    CHECK(states["keys"].size() == 1);

    // Repeat the same two checks for canvas.lasso with clear_on_click = false.
    caliper_ui::UiVm lasso_vm;
    constexpr const char* kLassoSrc = R"(--!strict
return {
    draw = function(_ctx: UiContext): ()
        if scene.begin("vp_lasso", 300, 200, { interactive = true }) then
            canvas.mark("m1", 100, 100, { space = "pixels" })
            local keys, st = canvas.lasso("l", { clear_on_click = false })
            state.set("keys", keys)
            state.set("has", st.has_selection)
            scene.finish()
        end
    end,
}
)";
    REQUIRE(lasso_vm.load(kLassoSrc));
    nlohmann::json lstates = nlohmann::json::object();
    auto lstep = [&](float mx, float my, bool down) {
        return run_imgui_panel_frame(gui, lasso_vm, lstates, mx, my, down, false, &scene_provider);
    };

    // Sub-slop click with no prior selection -> Clear, active == false, released == true.
    REQUIRE(lstep(20.0f, 20.0f, false).ok());
    scene_provider.staged_gestures.clear();
    REQUIRE(lstep(20.0f, 20.0f, true).ok());
    CHECK(scene_provider.staged_gestures.back().active == true);
    REQUIRE(lstep(20.5f, 20.5f, false).ok());
    CHECK(scene_provider.staged_gestures.back().kind == caliper_ui::UiRegionGestureKind::Clear);
    CHECK(scene_provider.staged_gestures.back().active == false);
    CHECK(scene_provider.staged_gestures.back().released == true);

    // Establish lasso around (100, 100), then sub-slop click -> restored Lasso, active == false, released == true.
    REQUIRE(lstep(70.0f, 70.0f, true).ok());
    REQUIRE(lstep(130.0f, 70.0f, true).ok());
    REQUIRE(lstep(130.0f, 130.0f, true).ok());
    REQUIRE(lstep(70.0f, 130.0f, true).ok());
    REQUIRE(lstep(70.0f, 130.0f, false).ok());
    REQUIRE(lstates["has"].get<bool>() == true);

    scene_provider.staged_gestures.clear();
    REQUIRE(lstep(15.0f, 15.0f, true).ok());
    CHECK(scene_provider.staged_gestures.back().active == true);
    REQUIRE(lstep(16.0f, 15.0f, false).ok());
    const auto& restored_lasso = scene_provider.staged_gestures.back();
    CHECK(restored_lasso.kind == caliper_ui::UiRegionGestureKind::Lasso);
    CHECK(restored_lasso.active == false);
    CHECK(restored_lasso.released == true);
    CHECK(restored_lasso.vertices.size() == 4);
    CHECK(lstates["has"].get<bool>() == true);
}

TEST_CASE("ui_gestures: mid-scope Luau error unwind cancels active drag and lasso capture inside scene.begin") {
    HeadlessImGui gui;
    RecordingSceneProvider scene_provider;
    caliper_ui::UiVm vm;

    constexpr const char* kSrc = R"(--!strict
local hx = 80.0
local hy = 80.0

return {
    draw = function(_ctx: UiContext): ()
        if scene.begin("unwind_vp", 300, 200, { interactive = true }) then
            local mode = state.get("mode")
            if mode == "drag" then
                local d: DragState
                hx, hy, d = canvas.drag("h", hx, hy, { radius = 14 })
                state.set("hx", hx)
                state.set("hy", hy)
                state.set("dactive", d.active)
                if state.get("fail") == true then
                    error("mid-drag boom")
                end
            else
                local _keys, ls = canvas.lasso("l")
                state.set("lactive", ls.active)
                state.set("lhas", ls.has_selection)
                if state.get("fail") == true then
                    error("mid-lasso boom")
                end
            end
            scene.finish()
        end
    end,
}
)";
    REQUIRE(vm.load(kSrc));
    nlohmann::json states = {{"mode", "drag"}, {"fail", false}};

    auto step = [&](float mx, float my, bool down) {
        return run_imgui_panel_frame(gui, vm, states, mx, my, down, false, &scene_provider);
    };

    // Start dragging handle at (80, 80).
    REQUIRE(step(80.0f, 80.0f, false).ok());
    CHECK_FALSE(vm.has_active_gesture_capture());
    REQUIRE(step(80.0f, 80.0f, true).ok());
    CHECK(states["dactive"].get<bool>() == true);
    CHECK(vm.has_active_gesture_capture());

    // Throw mid-drag inside scene.begin while left button remains held.
    // Even though canvas.drag touched capture on this frame, error unwind MUST cancel capture!
    states["fail"] = true;
    const int aborts_before = scene_provider.abort_viewport_calls;
    auto err_res = step(140.0f, 110.0f, true);
    CHECK_FALSE(err_res.ok());
    CHECK(scene_provider.abort_viewport_calls == aborts_before + 1);
    CHECK_FALSE(vm.has_active_gesture_capture());

    // Release mouse, use a fresh VM in lasso mode, start lasso, then throw mid-lasso inside scene.begin.
    caliper_ui::UiVm lasso_vm;
    REQUIRE(lasso_vm.load(kSrc));
    nlohmann::json lstates = {{"mode", "lasso"}, {"fail", false}};
    auto lstep = [&](float mx, float my, bool down) {
        return run_imgui_panel_frame(gui, lasso_vm, lstates, mx, my, down, false, &scene_provider);
    };

    REQUIRE(lstep(30.0f, 30.0f, false).ok());
    CHECK_FALSE(lasso_vm.has_active_gesture_capture());
    REQUIRE(lstep(30.0f, 30.0f, true).ok());
    CHECK(lstates["lactive"].get<bool>() == true);
    CHECK(lasso_vm.has_active_gesture_capture());

    lstates["fail"] = true;
    const int aborts_before_lasso = scene_provider.abort_viewport_calls;
    err_res = lstep(110.0f, 30.0f, true);
    CHECK_FALSE(err_res.ok());
    CHECK(scene_provider.abort_viewport_calls == aborts_before_lasso + 1);
    CHECK_FALSE(lasso_vm.has_active_gesture_capture());
}

TEST_CASE("ui_gestures: strict Luau accepts per-mark key_space in GestureMark opts.marks") {
    constexpr const char* kSrc = R"(--!strict
return {
    draw = function(_ctx: UiContext): ()
        canvas.begin("mark_spaces", 240, 160)
        local marks: { GestureMark } = {
            { key = "a1", x = 60, y = 60, key_space = "grp_a" },
            { key = "b1", x = 60, y = 60, key_space = "grp_b" },
            { key = "a2", x = 180, y = 120, z = 0, key_space = "grp_a" },
        }
        local bkeys, _bs = canvas.brush("b_space", { key_space = "grp_a", marks = marks })
        local lkeys, _ls = canvas.lasso("l_space", { key_space = "grp_b", draw = false, marks = marks })
        state.set("bkeys", bkeys)
        state.set("lkeys", lkeys)
        canvas.finish()
    end,
}
)";
    const caliper_ui::UiCheckResult check = caliper_ui::check_and_compile_ui_piece(kSrc);
    INFO("diag=" << check.diagnostic.code << " " << check.diagnostic.message);
    REQUIRE(check.ok());
    CHECK(check.lint.empty());

    HeadlessImGui gui;
    caliper_ui::UiVm vm;
    REQUIRE(vm.load(kSrc));
    nlohmann::json states = nlohmann::json::object();

    REQUIRE(run_imgui_panel_frame(gui, vm, states, 40.0f, 40.0f, false).ok());
    REQUIRE(run_imgui_panel_frame(gui, vm, states, 40.0f, 40.0f, true).ok());
    REQUIRE(run_imgui_panel_frame(gui, vm, states, 90.0f, 90.0f, true).ok());
    REQUIRE(states["bkeys"].is_array());
    REQUIRE(states["bkeys"].size() == 1);
    CHECK(states["bkeys"][0].get<std::string>() == "a1");
}

TEST_CASE("ui_gestures: polyline path with min/max bounds clamps segment domain without violating axis bounds") {
    HeadlessImGui gui;
    caliper_ui::UiVm vm;

    constexpr const char* kSrc = R"(--!strict
local hx = 10.0
local hy = 10.0

return {
    draw = function(_ctx: UiContext): ()
        canvas.begin("bounded_path", 240, 200)
        local d: DragState
        hx, hy, d = canvas.drag("diag", hx, hy, {
            path = { { 0, 0 }, { 100, 100 } },
            max_x = 50,
            radius = 12,
        })
        state.set("hx", hx)
        state.set("hy", hy)
        state.set("ht", d.t or -1)
        canvas.finish()
    end,
}
)";
    REQUIRE(vm.load(kSrc));
    nlohmann::json states = nlohmann::json::object();

    // Drag sloped polyline handle toward (50, 100) and (100, 100): must NEVER violate max_x = 50.
    REQUIRE(run_imgui_panel_frame(gui, vm, states, 10.0f, 10.0f, false).ok());
    REQUIRE(run_imgui_panel_frame(gui, vm, states, 10.0f, 10.0f, true).ok());
    REQUIRE(run_imgui_panel_frame(gui, vm, states, 50.0f, 100.0f, true).ok());
    CHECK(states["hx"].get<double>() <= 50.0 + 1e-9);
    CHECK(states["hx"].get<double>() == doctest::Approx(50.0));
    CHECK(states["hy"].get<double>() == doctest::Approx(50.0));
    CHECK(states["ht"].get<double>() == doctest::Approx(0.5));

    REQUIRE(run_imgui_panel_frame(gui, vm, states, 120.0f, 140.0f, true).ok());
    CHECK(states["hx"].get<double>() <= 50.0 + 1e-9);
    CHECK(states["hx"].get<double>() == doctest::Approx(50.0));
    CHECK(states["hy"].get<double>() == doctest::Approx(50.0));

    // Drag inside allowed sub-interval -> projects normally onto diagonal.
    REQUIRE(run_imgui_panel_frame(gui, vm, states, 20.0f, 20.0f, true).ok());
    CHECK(states["hx"].get<double>() == doctest::Approx(20.0));
    CHECK(states["hy"].get<double>() == doctest::Approx(20.0));
    CHECK(states["ht"].get<double>() == doctest::Approx(0.2));
    REQUIRE(run_imgui_panel_frame(gui, vm, states, 20.0f, 20.0f, false).ok());

    // Disjoint polyline and bounds: path = {{60,60},{100,100}}, max_x = 50 -> clamped endpoint with px <= 50.
    caliper_ui::UiGestureStore store;
    caliper_ui::UiDragOptions dopts;
    dopts.path = {{60.0, 60.0}, {100.0, 100.0}};
    dopts.max_x = 50.0;
    dopts.radius = 20.0;

    caliper_ui::UiGesturePointer ptr;
    ptr.valid = true;
    ptr.hovered = true;
    ptr.surface_active = true;
    ptr.screen_x = 60.0f;
    ptr.screen_y = 60.0f;
    ptr.left_down = true;
    ptr.left_pressed = true;
    store.begin_frame();
    auto r0 = store.step_drag("canvas:disjoint", "k", 60.0, 60.0, dopts, ptr, 60.0, 60.0, 60.0f, 60.0f, true);
    store.end_frame();
    REQUIRE(r0.state.active);

    ptr.left_pressed = false;
    store.begin_frame();
    auto r1 = store.step_drag("canvas:disjoint", "k", r0.x, r0.y, dopts, ptr, 40.0, 95.0, 60.0f, 60.0f, false);
    store.end_frame();
    CHECK(r1.x <= 50.0 + 1e-9);
    CHECK(r1.x == doctest::Approx(50.0));
    CHECK(r1.y == doctest::Approx(100.0));
}

TEST_CASE("ui_gestures: plot.begin suppresses ImPlot wheel zoom and double-click fit during active capture and restores cleanly") {
    HeadlessImGui gui;
    const ImPlotInputMap default_map = ImPlot::GetInputMap();

    // Direct ImGuiUiBackend verification of ZoomRate=0, double-click fit masking, and clean restore.
    {
        gui.step_input(120.0f, 110.0f, true, false, /*wheel_y=*/2.0f);
        ImGui::GetIO().MouseDoubleClicked[ImGuiMouseButton_Left] = true;
        ImGui::SetNextWindowPos(ImVec2(0.0f, 0.0f), ImGuiCond_Always);
        ImGui::SetNextWindowSize(ImVec2(400.0f, 300.0f), ImGuiCond_Always);
        ImGui::Begin("##plot_zoom_cap_test");
        caliper_ui::UiLookColors look;
        std::vector<caliper_ui::UiWidgetRect> widgets;
        caliper_ui::ImGuiUiBackend backend(look, ImVec2(0.0f, 0.0f), ImVec2(400.0f, 300.0f), widgets);
        backend.set_next_plot_suppress_pan(true);
        backend.set_next_plot_capture_active(true);

        caliper_ui::UiPlotOptions popts;
        popts.width = 320.0f;
        popts.height = 200.0f;
        popts.x_min = 0.0;
        popts.x_max = 10.0;
        popts.y_min = 0.0;
        popts.y_max = 10.0;
        REQUIRE(backend.plot_begin("ZoomGuard", popts));

        // While capture is active inside plot.begin, ZoomRate is 0 and double-click did NOT trigger FitThisFrame.
        CHECK(ImPlot::GetInputMap().ZoomRate == doctest::Approx(0.0f));
        REQUIRE(ImPlot::GetCurrentContext() != nullptr);
        REQUIRE(ImPlot::GetCurrentContext()->CurrentPlot != nullptr);
        CHECK_FALSE(ImPlot::GetCurrentContext()->CurrentPlot->FitThisFrame);
        // Double-click state was restored for Luau canvas.input() after ImPlot::UpdateInput().
        CHECK(ImGui::GetIO().MouseDoubleClicked[ImGuiMouseButton_Left] == true);

        backend.plot_finish();
        // Restored cleanly on plot_finish.
        CHECK(ImPlot::GetInputMap().ZoomRate == doctest::Approx(default_map.ZoomRate));
        CHECK(ImPlot::GetInputMap().ZoomMod == default_map.ZoomMod);
        CHECK(ImPlot::GetInputMap().PanMod == default_map.PanMod);
        CHECK(ImPlot::GetInputMap().SelectMod == default_map.SelectMod);

        ImGui::End();
        gui.end_frame();
    }

    // Mid-plot Luau error unwind during active drag must also restore ImPlot InputMap cleanly.
    caliper_ui::UiVm vm;
    constexpr const char* kSrc = R"(--!strict
local hx = 5.0
local hy = 5.0

return {
    draw = function(_ctx: UiContext): ()
        if plot.begin("UnwindPlot", { width = 320, height = 220, x_min = 0, x_max = 10, y_min = 0, y_max = 10, legend = false }) then
            local sx, sy = plot.plot_to_pixels(5.0, 5.0)
            state.set("px", sx)
            state.set("py", sy)
            local d: DragState
            hx, hy, d = canvas.drag("ph", hx, hy, { space = "plot", radius = 16 })
            state.set("active", d.active)
            if state.get("fail") == true then
                error("mid-plot drag boom")
            end
            plot.finish()
        end
    end,
}
)";
    REQUIRE(vm.load(kSrc));
    nlohmann::json states = {{"fail", false}};

    REQUIRE(run_imgui_panel_frame(gui, vm, states, 10.0f, 10.0f, false).ok());
    const float px = static_cast<float>(states["px"].get<double>());
    const float py = static_cast<float>(states["py"].get<double>());

    // Start dragging handle in plot.
    REQUIRE(run_imgui_panel_frame(gui, vm, states, px, py, true).ok());
    CHECK(states["active"].get<bool>() == true);
    CHECK(ImPlot::GetInputMap().ZoomRate == doctest::Approx(default_map.ZoomRate));

    // Wheel input + throw mid-plot while capture is active -> error caught AND InputMap restored!
    states["fail"] = true;
    auto err_res = run_imgui_panel_frame(gui, vm, states, px + 20.0f, py - 10.0f, true, false, nullptr, /*wheel_y=*/3.0f);
    CHECK_FALSE(err_res.ok());
    CHECK(ImPlot::GetInputMap().ZoomRate == doctest::Approx(default_map.ZoomRate));
    CHECK(ImPlot::GetInputMap().ZoomMod == default_map.ZoomMod);
    CHECK(ImPlot::GetInputMap().PanMod == default_map.PanMod);
    CHECK(ImPlot::GetInputMap().SelectMod == default_map.SelectMod);
}

TEST_CASE("ui_gestures: right-button strokes retain capture through left release and cancel with Escape") {
    caliper_ui::UiGestureStore store;
    caliper_ui::UiDragOptions opts;
    opts.right_button = true;
    opts.min_x = 0;
    opts.max_x = 100;
    caliper_ui::UiGesturePointer ptr;
    ptr.valid = ptr.hovered = true;
    auto step = [&](double x, double y) {
        store.begin_frame();
        const auto result = store.step_drag("pad", "erase", 20, 30, opts, ptr, x, y, 20, 30, true);
        store.end_frame();
        return result;
    };
    ptr.left_pressed = ptr.left_down = true;
    CHECK_FALSE(step(20, 30).state.active);
    ptr.right_pressed = ptr.right_down = true;
    REQUIRE(step(20, 30).state.started);
    ptr.right_pressed = ptr.left_pressed = ptr.left_down = false;
    ptr.left_released = true;
    ptr.hovered = false;
    const auto moved = step(150, 50);
    CHECK(moved.state.active);
    CHECK(moved.x == 100);
    CHECK(moved.y == 50);
    ptr.escape_pressed = true;
    const auto cancelled = step(160, 70);
    CHECK(cancelled.state.cancelled);
    CHECK(cancelled.x == 20);
    CHECK(cancelled.y == 30);
    CHECK_FALSE(store.has_active_capture());
    ptr.escape_pressed = ptr.left_released = false;
    ptr.hovered = ptr.right_pressed = true;
    REQUIRE(step(20, 30).state.active);
    ptr.right_pressed = ptr.right_down = false;
    ptr.right_released = true;
    CHECK(step(40, 50).state.released);
    CHECK_FALSE(store.has_active_capture());
}

TEST_CASE("ui_gestures: lasso coordinates consume the cumulative resource guard") {
    HeadlessImGui gui;
    caliper_ui::UiFrameLimits limits;
    // Two lasso vertices return four coordinates, one more than this configured guard.
    limits.max_resource_elements = 3;
    caliper_ui::UiVm vm;
    REQUIRE(vm.load(R"(
return { draw = function(_ctx)
    canvas.begin("surface", 260, 160)
    pcall(function() canvas.lasso("region", {draw = false}) end)
    canvas.finish()
end }
)", limits));
    nlohmann::json states = nlohmann::json::object();
    REQUIRE(run_imgui_panel_frame(gui, vm, states, 20, 20, false).ok());
    REQUIRE(run_imgui_panel_frame(gui, vm, states, 20, 20, true).ok());
    const auto result = run_imgui_panel_frame(gui, vm, states, 100, 20, true);
    CHECK(result.error.code == caliper_codes::kProgramUiOverLimits);
    CHECK(result.guard_usage.at("resource_elements").used == 4);
}

namespace {

// A scene that counts what the piece stages, for the robust-behavior tests of the Class Separation pieces.
class CountingScene final : public caliper_ui::UiSceneProvider {
public:
    int points = 0;
    int lines = 0;
    double points_sum = 0.0;
    std::vector<std::string> parts;
    std::vector<std::pair<float, float>> point_positions;
    BeginResult begin_viewport(std::string_view, std::string_view, ImVec2, ImVec2, const caliper_ui::UiSceneOpts&,
                               const caliper_ui::UiCanvasInput& canvas_input, const caliper_ui::UiLookColors&) override {
        BeginResult res;
        res.ok = true;
        res.input.canvas = canvas_input;
        return res;
    }
    void stage_points(std::string_view id, const caliper_ui::UiScenePoints& pts) override {
        parts.emplace_back(id);
        ++points;
        points_sum = 0.0;
        point_positions.clear();
        for (std::size_t i = 0; i < pts.count; ++i) {
            point_positions.emplace_back(pts.xs[i], pts.ys[i]);
            points_sum += static_cast<double>(pts.xs[i]) + 3.0 * static_cast<double>(pts.ys[i]);
        }
    }
    double lines_sum = 0.0;
    void stage_lines(std::string_view id, const caliper_ui::UiSceneLines& l) override {
        parts.emplace_back(id);
        if (id != "trajectory") return;
        ++lines;
        lines_sum = 0.0;
        for (std::size_t i = 0; i < l.count; ++i) lines_sum += static_cast<double>(l.xs[i]) + 3.0 * static_cast<double>(l.ys[i]);
    }
    std::pair<float, float> world_to_pixels(double x, double y, double) const override {
        return {static_cast<float>(300.0 + 200.0 * x), static_cast<float>(200.0 - 200.0 * y)};
    }
    std::tuple<double, double, double> pixels_to_world(float px, float py, double z) const override {
        return {(static_cast<double>(px) - 300.0) / 200.0, (200.0 - static_cast<double>(py)) / 200.0, z};
    }
    caliper_ui::UiSceneInput finish_viewport(ImDrawList*) override { return {}; }
    void abort_viewport() override {}
};

constexpr char kClassAxesPiece[] = "examples/mnist/pieces/mnist_class_axes/5/ui.luau";
constexpr char kDigitInspectorPiece[] = "examples/mnist/pieces/mnist_digit_inspector/4/ui.luau";

// One piece of the Class Separation instrument with its inputs, drawn frame by frame.
struct ClassSeparationPiece {
    HeadlessImGui gui;
    caliper_ui::UiVm vm;
    CountingScene scene;
    std::vector<caliper_ui::UiWidgetRect> widgets;
    std::vector<ImU32> colors;
    int cursor_step = 10;
    int data_step = 10;
    std::optional<std::int64_t> logits_stamp;
    std::vector<std::int64_t> kept_steps{10, 12};
    int selected = 3;
    int shift = 0;
    bool with_trajectory = true;
    bool with_image = true;
    bool tour = false;
    float dt = 1.0f / 60.0f;
    bool live = false;
    int latest = 12;
    bool has_step = true;
    bool with_data = true;
    int tensor_digit = 3;   // the digit that the served slices of the trajectory and the image show
    int lag_left = 0;       // frames that the served slices still show the old digit after a selection
    int override_digit = -1;   // the digit that the host serves whatever is selected, for a host that lags
    float mouse_x = -50.0f;
    float mouse_y = -50.0f;
    bool mouse_down = false;
    std::vector<caliper_ui::UiStateWrite> writes;

    void select(int digit, int lag) {
        selected = digit;
        lag_left = lag;
    }

    explicit ClassSeparationPiece(const std::string& relative) {
        namespace fs = std::filesystem;
        std::ifstream in(fs::path(CALIPER_TEST_SOURCE_ROOT) / relative, std::ios::binary);
        REQUIRE_MESSAGE(in.good(), relative);
        std::ostringstream text;
        text << in.rdbuf();
        REQUIRE_MESSAGE(vm.load(text.str()), vm.diagnostic().code << ": " << vm.diagnostic().message);
    }

    static caliper_ui::UiTensorData tensor(std::vector<std::int64_t> shape, std::vector<double> values) {
        caliper_ui::UiTensorData t;
        t.shape = std::move(shape);
        t.dtype = "f32";
        t.values = std::move(values);
        return t;
    }

    void frame() {
        std::vector<double> labels(512), logits(5120, -2.0);
        for (int i = 0; i < 512; ++i) {
            labels[static_cast<std::size_t>(i)] = i % 10;
            logits[static_cast<std::size_t>(i * 10 + (i + shift) % 10)] = 4.0;
        }
        caliper_ui::UiFrameInput input;
        input.panel_id = "class_separation_piece";
        input.width = 900.0f;
        input.height = 600.0f;
        if (has_step) input.step = data_step;
        if (tensor_digit != selected) {
            if (lag_left <= 0) tensor_digit = selected;
            else --lag_left;
        }
        const double mark = static_cast<double>(override_digit >= 0 ? override_digit : tensor_digit);
        input.states["selected_digit"] = selected;
        input.states["grand_tour_rotation"] = tour;
        input.dt = dt;
        input.states["projection_space"] = "probs";
        if (with_data) {
            input.tensors["labels"] = tensor({512}, labels);
            input.tensors["logits"] = tensor({512, 10}, logits);
            if (logits_stamp)
                input.bound_sources.push_back({"probe_logits", "logits", caliper::SourceState::ready, logits_stamp});
            if (with_trajectory)
                input.tensors["trajectory"] = tensor({12, 10}, std::vector<double>(120, 0.1 + 0.05 * mark));
            if (with_image) {
                input.tensors["image_top"] = tensor({392}, std::vector<double>(392, 0.3 + 0.05 * mark));
                input.tensors["image_bot"] = tensor({392}, std::vector<double>(392, 0.3 + 0.05 * mark));
            }
        }
        input.cursor.step = cursor_step;
        input.cursor.first = kept_steps.front();
        input.cursor.latest = latest;
        input.cursor.live = live;
        input.cursor.has_history = true;
        input.cursor.steps = kept_steps;
        gui.step_input(mouse_x, mouse_y, mouse_down);
        ImGui::SetNextWindowPos(ImVec2(0.0f, 0.0f), ImGuiCond_Always);
        ImGui::SetNextWindowSize(ImVec2(900.0f, 600.0f), ImGuiCond_Always);
        ImGui::Begin("##class_separation_piece", nullptr, ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_NoMove);
        caliper_ui::UiLookColors look;
        widgets.clear();
        caliper_ui::ImGuiUiBackend backend(look, ImVec2(0.0f, 0.0f), ImVec2(900.0f, 600.0f), widgets, "class_separation_piece", &scene);
        scene.points = 0;
        scene.lines = 0;
        scene.parts.clear();
        const auto result = vm.frame(input, backend);
        REQUIRE_MESSAGE(result.ok(), result.error.message);
        writes.insert(writes.end(), result.state_writes.begin(), result.state_writes.end());
        colors.clear();
        for (const auto& vertex : ImGui::GetWindowDrawList()->VtxBuffer)
            colors.push_back(vertex.col);
        ImGui::End();
        gui.end_frame();
    }

    bool has_widget(const std::string& kind, const std::string& label_part) const {
        for (const auto& w : widgets)
            if (w.kind == kind && w.label.find(label_part) != std::string::npos) return true;
        return false;
    }

    // Moves the pointer onto the widget, presses and releases it in three frames.
    void click(const std::string& kind, const std::string& label_part) {
        frame();
        for (const auto& w : widgets) {
            if (w.kind != kind || w.label.find(label_part) == std::string::npos) continue;
            mouse_x = w.rect[0] + w.rect[2] * 0.5f;
            mouse_y = w.rect[1] + w.rect[3] * 0.5f;
            break;
        }
        frame();
        mouse_down = true;
        frame();
        mouse_down = false;
        frame();
        mouse_x = -50.0f;
        mouse_y = -50.0f;
    }

    bool wrote(const std::string& id, const nlohmann::json& value) const {
        for (const auto& w : writes)
            if (w.id == id && w.value == value) return true;
        return false;
    }
};

}  // namespace

TEST_CASE("ui_gestures: the Class-Axis Projection draws the axes under the points and the dragged handle above the other handles") {
    ClassSeparationPiece piece(kClassAxesPiece);
    piece.frame();
    const auto rect = std::find_if(piece.widgets.begin(), piece.widgets.end(),
        [](const auto& widget) { return widget.label == "class_axes_scene"; });
    REQUIRE(rect != piece.widgets.end());
    piece.mouse_x = rect->rect[0] + 300.0f;
    piece.mouse_y = rect->rect[1] + 200.0f - 200.0f * 0.4472136f;
    piece.frame();
    piece.mouse_down = true;
    piece.frame();
    piece.mouse_y += 70.0f;
    piece.frame();

    const auto first = piece.scene.parts.begin();
    const auto end = piece.scene.parts.end();
    const auto points = std::find(first, end, "digits");
    REQUIRE(points != end);
    CHECK(std::find(first, points, "axes") != points);
    CHECK(std::find(first, points, "centroids") != points);

    const auto find_last_color = [&](ImU32 rgb, ImU32 alpha) {
        return std::find(piece.colors.rbegin(), piece.colors.rend(),
                         (rgb & ~IM_COL32_A_MASK) | (alpha << IM_COL32_A_SHIFT));
    };
    const auto active = find_last_color(caliper_ui::evaluate_ui_series_color(1), 240);
    const auto inactive = find_last_color(caliper_ui::evaluate_ui_series_color(10), 250);
    const auto selected = find_last_color(caliper_ui::evaluate_ui_series_color(4), 255);
    REQUIRE(active != piece.colors.rend());
    REQUIRE(inactive != piece.colors.rend());
    CHECK(active < inactive);
    REQUIRE(selected != piece.colors.rend());
    CHECK(selected < active);
}

TEST_CASE("ui_gestures: the Class-Axis Projection takes a frame only when the step of its data equals the cursor step") {
    ClassSeparationPiece piece(kClassAxesPiece);
    piece.frame();
    REQUIRE(piece.scene.points > 0);
    const double first = piece.scene.points_sum;
    // The cursor is at step 12 and the bound data carries step 11, another frame: the cloud stays as it was.
    piece.cursor_step = 12;
    piece.data_step = 11;
    piece.shift = 3;
    piece.frame();
    CHECK(piece.scene.points_sum == first);
    // The frame of step 12 replaces it.
    piece.data_step = 12;
    piece.frame();
    CHECK(piece.scene.points_sum != first);
}

TEST_CASE("ui_gestures: both Class Separation pieces use the latest kept probe at every scrub step") {
    ClassSeparationPiece projection(kClassAxesPiece);
    ClassSeparationPiece inspector(kDigitInspectorPiece);
    for (auto* piece : {&projection, &inspector}) {
        piece->latest = 6;
        piece->kept_steps = {0, 1, 2, 3, 4, 5, 6};
    }
    std::array<std::vector<std::pair<float, float>>, 7> forward_cloud;
    for (const bool backward : {false, true}) {
        for (int i = 0; i <= 6; ++i) {
            const int cursor = backward ? 6 - i : i;
            const int stamp = cursor - cursor % 2;  // The probe publishes at even steps.
            CAPTURE(cursor);
            CAPTURE(stamp);
            for (auto* piece : {&projection, &inspector}) {
                piece->cursor_step = cursor;
                piece->data_step = cursor;  // The series has a publication at every step.
                piece->logits_stamp = stamp;
                piece->shift = stamp;
                piece->frame();
            }
            CHECK(projection.scene.points == 1);
            CHECK(inspector.has_widget("plot", "Confusion  step " + std::to_string(stamp) + " "));
            CHECK(inspector.has_widget("image", ""));
            if (backward) {
                CHECK(projection.scene.point_positions == forward_cloud[cursor]);
            } else {
                forward_cloud[cursor] = projection.scene.point_positions;
            }
        }
    }
    CHECK(forward_cloud[0] != forward_cloud[2]);
    CHECK(forward_cloud[2] != forward_cloud[4]);
    CHECK(forward_cloud[4] != forward_cloud[6]);
    CHECK(forward_cloud[0] == forward_cloud[1]);
    CHECK(forward_cloud[2] == forward_cloud[3]);
    CHECK(forward_cloud[4] == forward_cloud[5]);
}

TEST_CASE("ui_gestures: the Class-Axis Projection draws no trail by default") {
    ClassSeparationPiece piece(kClassAxesPiece);
    piece.frame();
    piece.frame();
    CHECK(piece.scene.lines == 0);
}

TEST_CASE("ui_gestures: Grand Tour Rotation moves the class axes only while it is on") {
    ClassSeparationPiece piece(kClassAxesPiece);
    piece.frame();
    piece.frame();
    const double still = piece.scene.points_sum;
    piece.frame();
    CHECK(piece.scene.points_sum == still);
    piece.tour = true;
    piece.frame();
    piece.frame();
    CHECK(piece.scene.points_sum != still);
}

TEST_CASE("ui_gestures: a new frame of a live run moves the points to their new place in half a second") {
    ClassSeparationPiece piece(kClassAxesPiece);
    piece.live = true;
    piece.frame();
    piece.frame();
    const double first = piece.scene.points_sum;
    piece.cursor_step = 12;
    piece.data_step = 12;
    piece.shift = 3;
    piece.frame();
    const double part = piece.scene.points_sum;
    CHECK(part != first);
    for (int k = 0; k < 40; ++k) piece.frame();
    const double done = piece.scene.points_sum;
    CHECK(done != first);
    CHECK(done != part);
    piece.frame();
    CHECK(piece.scene.points_sum == done);
}

TEST_CASE("ui_gestures: the Test Digit Inspector drops the image of the old digit when another digit is selected") {
    ClassSeparationPiece piece(kDigitInspectorPiece);
    piece.frame();
    piece.frame();
    CHECK(piece.has_widget("image", ""));
    piece.selected = 4;
    piece.with_image = false;
    piece.frame();
    CHECK_FALSE(piece.has_widget("image", ""));
}

TEST_CASE("ui_gestures: the Test Digit Inspector keeps its confusion matrix of the shown step while a late frame waits") {
    ClassSeparationPiece piece(kDigitInspectorPiece);
    piece.frame();
    CHECK(piece.has_widget("plot", "step 10"));
    piece.cursor_step = 12;
    piece.data_step = 11;
    piece.frame();
    CHECK(piece.has_widget("plot", "step 10"));
    CHECK_FALSE(piece.has_widget("plot", "step 12"));
    piece.data_step = 12;
    piece.frame();
    CHECK(piece.has_widget("plot", "step 12"));
}

TEST_CASE("ui_gestures: the transport shows its speed menu only for a placed cursor") {
    namespace fs = std::filesystem;
    std::ifstream in(fs::path(CALIPER_TEST_SOURCE_ROOT) / "src/builder/programs/library/pieces/control_transport/1/ui.luau",
                     std::ios::binary);
    REQUIRE(in.good());
    std::ostringstream text;
    text << in.rdbuf();

    HeadlessImGui gui;
    caliper_ui::UiVm vm;
    REQUIRE(vm.load(text.str()));

    auto widgets_of = [&](bool live, bool playing) {
        caliper_ui::UiFrameInput input;
        input.panel_id = "transport";
        input.width = 640.0f;
        input.height = 28.0f;
        input.control_chrome = true;
        input.props = nlohmann::json{{"id", "t"}, {"title", "Time"}, {"show_title", false}, {"has_history_host", true},
                                     {"has_kept", true}, {"live", live}, {"playing", playing}, {"step", 40},
                                     {"latest", 80}, {"speed", 10.0}, {"run_paused", false}};
        gui.step_input(-50.0f, -50.0f, false);
        ImGui::SetNextWindowPos(ImVec2(0.0f, 0.0f), ImGuiCond_Always);
        ImGui::SetNextWindowSize(ImVec2(640.0f, 28.0f), ImGuiCond_Always);
        ImGui::Begin("##transport_test", nullptr, ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_NoMove);
        caliper_ui::UiLookColors look;
        std::vector<caliper_ui::UiWidgetRect> widgets;
        caliper_ui::ImGuiUiBackend backend(look, ImVec2(0.0f, 0.0f), ImVec2(640.0f, 28.0f), widgets, "transport", nullptr);
        const auto result = vm.frame(input, backend);
        REQUIRE_MESSAGE(result.ok(), result.error.message);
        ImGui::End();
        gui.end_frame();
        return widgets;
    };
    auto has_combo = [](const std::vector<caliper_ui::UiWidgetRect>& widgets) {
        for (const auto& w : widgets)
            if (w.kind == "combo") return true;
        return false;
    };
    CHECK_FALSE(has_combo(widgets_of(true, false)));
    CHECK(has_combo(widgets_of(false, false)));
    CHECK(has_combo(widgets_of(false, true)));
}

TEST_CASE("ui_gestures: the Class-Axis Projection holds no cloud of the old run when the step numbers restart") {
    ClassSeparationPiece piece(kClassAxesPiece);
    piece.frame();
    piece.frame();
    REQUIRE(piece.scene.points > 0);
    // A new run starts in the same session: the latest step falls from 12 to 3, and its data is not there yet.
    piece.latest = 3;
    piece.cursor_step = 3;
    piece.with_data = false;
    piece.frame();
    CHECK(piece.scene.points == 0);
}

TEST_CASE("ui_gestures: the Test Digit Inspector holds no image of the old run when the step numbers restart") {
    ClassSeparationPiece piece(kDigitInspectorPiece);
    piece.frame();
    piece.frame();
    REQUIRE(piece.has_widget("image", ""));
    piece.latest = 3;
    piece.cursor_step = 3;
    piece.with_data = false;
    piece.frame();
    CHECK_FALSE(piece.has_widget("image", ""));
}

TEST_CASE("ui_gestures: the Class-Axis Projection draws with no step in its frame") {
    ClassSeparationPiece piece(kClassAxesPiece);
    piece.has_step = false;
    piece.frame();
    piece.frame();
    CHECK(piece.scene.points > 0);
}

TEST_CASE("ui_gestures: the trail of a new digit waits for its own tensor and never shows the old trail") {
    ClassSeparationPiece piece(kClassAxesPiece);
    piece.click("checkbox", "Trail");
    piece.frame();
    REQUIRE(piece.scene.lines > 0);
    // The served trajectory still shows digit 3 for two frames after digit 4 is selected.
    piece.select(4, 2);
    piece.frame();
    CHECK(piece.scene.lines == 0);
    piece.frame();
    CHECK(piece.scene.lines == 0);
    piece.frame();
    CHECK(piece.scene.lines > 0);
}

TEST_CASE("ui_gestures: the Test Digit Inspector shows no image until the tensor of the new digit is served") {
    ClassSeparationPiece piece(kDigitInspectorPiece);
    piece.frame();
    piece.frame();
    REQUIRE(piece.has_widget("image", ""));
    piece.select(4, 2);
    piece.frame();
    CHECK_FALSE(piece.has_widget("image", ""));
    piece.frame();
    CHECK_FALSE(piece.has_widget("image", ""));
    piece.frame();
    CHECK(piece.has_widget("image", ""));
}

TEST_CASE("ui_gestures: Reset Axes turns Grand Tour Rotation off") {
    ClassSeparationPiece piece(kClassAxesPiece);
    piece.tour = true;
    piece.click("small_button", "Reset Axes");
    CHECK(piece.wrote("grand_tour_rotation", false));
}

TEST_CASE("ui_gestures: Grand Tour Rotation slows on a hovered handle, pauses while it is held and goes on after the release") {
    ClassSeparationPiece piece(kClassAxesPiece);
    piece.tour = true;
    piece.frame();
    piece.frame();
    // The handle of class 0 sits at world (0, sqrt(0.2)), which this scene maps to (300, 200 - 200 sqrt(0.2)).
    float ox = 0.0f, oy = 0.0f;
    for (const auto& w : piece.widgets)
        if (w.kind == "scene") {
            ox = w.rect[0];
            oy = w.rect[1];
        }
    REQUIRE(oy > 0.0f);
    auto step_delta = [&]() {
        const double before = piece.scene.points_sum;
        piece.frame();
        return std::abs(piece.scene.points_sum - before);
    };
    // Free rotation: the pointer is away.
    step_delta();
    const double free_delta = step_delta();
    REQUIRE(free_delta > 0.0);
    // The pointer is on the handle: the reference slows the step to 0.2 times. This proves that the pointer lands on it.
    piece.mouse_x = ox + 300.0f;
    piece.mouse_y = oy + 200.0f - 200.0f * 0.4472136f;
    piece.frame();
    step_delta();
    const double hover_delta = step_delta();
    // The reference scales the step size by 0.2. The 90 rotations of one frame compose, so the ratio of the measured
    // steps deviates from 0.2 in the second order of the angles. The angle of each rotation is at most
    // dt * 0.02 * 1.5 pi = 1.6e-3 rad. The measured ratio is 0.2008, a deviation of 0.0008. The test allows 0.005, six
    // times that, which still tells 0.2 from 0.19 and 0.21 (a deviation of 0.01).
    CHECK(std::abs(hover_delta / free_delta - 0.2) < 0.005);
    // The handle is held: the rotation pauses.
    piece.mouse_down = true;
    piece.frame();
    step_delta();
    const double held_delta = step_delta();
    CHECK(held_delta == 0.0);
    // The release with the pointer away: the rotation goes on.
    piece.mouse_down = false;
    piece.mouse_x = -50.0f;
    piece.mouse_y = -50.0f;
    piece.frame();
    step_delta();
    CHECK(step_delta() > 0.0);
}

TEST_CASE("ui_gestures: going back to the first digit before the second digit's tensor arrives shows the first digit's trail") {
    ClassSeparationPiece piece(kClassAxesPiece);
    piece.click("checkbox", "Trail");
    piece.frame();
    REQUIRE(piece.scene.lines > 0);            // digit 3 shows its trail
    piece.select(4, 100);                      // digit 4 is picked, and its tensor does not arrive
    piece.frame();
    CHECK(piece.scene.lines == 0);
    piece.select(3, 0);                        // digit 3 is picked again before it arrives
    piece.frame();
    piece.frame();
    CHECK(piece.scene.lines > 0);              // at a held cursor, nothing else changes, and the trail must show
}

TEST_CASE("ui_gestures: going back to the first digit before the second digit's tensor arrives shows the first digit's image") {
    ClassSeparationPiece piece(kDigitInspectorPiece);
    piece.frame();
    piece.frame();
    REQUIRE(piece.has_widget("image", ""));
    piece.select(4, 100);
    piece.frame();
    CHECK_FALSE(piece.has_widget("image", ""));
    piece.select(3, 0);
    piece.frame();
    piece.frame();
    CHECK(piece.has_widget("image", ""));
}

TEST_CASE("ui_gestures: a return to the first digit does not keep the trail of the digit that was selected in between") {
    ClassSeparationPiece piece(kClassAxesPiece);
    piece.click("checkbox", "Trail");
    piece.frame();
    REQUIRE(piece.scene.lines > 0);
    const double first = piece.scene.lines_sum;     // the trail of digit 3
    piece.select(4, 100);                           // digit 4 is picked, and the host lags
    piece.frame();
    CHECK(piece.scene.lines == 0);
    piece.override_digit = 4;                       // the host now serves the tensor of digit 4 ...
    piece.select(3, 0);                             // ... while digit 3 is selected again
    piece.frame();
    piece.frame();
    CHECK(piece.scene.lines > 0);
    CHECK(piece.scene.lines_sum == first);          // digit 3 shows its own kept trail, not the tensor of digit 4
}

TEST_CASE("ui_gestures: the Class-Axis Projection ring radius comes from the view size alone across drags, spaces and window resizes") {
    class PanZoomScene final : public caliper_ui::UiSceneProvider {
    public:
        ImVec2 rect_min{0.0f, 0.0f};
        ImVec2 rect_max{0.0f, 0.0f};
        ImVec2 size{1.0f, 1.0f};
        double center_x = 0.0;
        double center_y = 0.0;
        double half_h = 1.5;
        double half_w = 1.5;
        int points = 0;
        double points_sum = 0.0;
        std::array<std::pair<double, double>, 10> axes_world{};
        bool have_axes = false;

        BeginResult begin_viewport(
            std::string_view,
            std::string_view,
            ImVec2 rmin,
            ImVec2 rmax,
            const caliper_ui::UiSceneOpts& opts,
            const caliper_ui::UiCanvasInput& canvas_input,
            const caliper_ui::UiLookColors&) override {
            rect_min = rmin;
            rect_max = rmax;
            size = ImVec2(std::max(1.0f, rmax.x - rmin.x), std::max(1.0f, rmax.y - rmin.y));
            center_x = opts.center_x.value_or(0.0);
            center_y = opts.center_y.value_or(0.0);
            half_h = (opts.half_height.has_value() && *opts.half_height > 0.0) ? *opts.half_height : 1.5;
            half_w = half_h * (static_cast<double>(size.x) / static_cast<double>(size.y));
            BeginResult res;
            res.ok = true;
            res.input.canvas = canvas_input;
            return res;
        }

        void stage_points(std::string_view id, const caliper_ui::UiScenePoints& pts) override {
            if (id != "digits") return;
            ++points;
            points_sum = 0.0;
            for (std::size_t i = 0; i < pts.count; ++i)
                points_sum += static_cast<double>(pts.xs[i]) + 3.0 * static_cast<double>(pts.ys[i]);
        }

        void stage_lines(std::string_view id, const caliper_ui::UiSceneLines& lines) override {
            if (id != "axes" || lines.count != 20) return;
            for (std::size_t c = 0; c < 10; ++c)
                axes_world[c] = {static_cast<double>(lines.xs[c * 2 + 1]), static_cast<double>(lines.ys[c * 2 + 1])};
            have_axes = true;
        }

        std::pair<float, float> world_to_pixels(double x, double y, double) const override {
            const double nx = (x - center_x) / half_w;
            const double ny = (y - center_y) / half_h;
            return {
                static_cast<float>((nx + 1.0) * 0.5 * static_cast<double>(size.x)),
                static_cast<float>((1.0 - ny) * 0.5 * static_cast<double>(size.y)),
            };
        }

        std::tuple<double, double, double> pixels_to_world(float px, float py, double z) const override {
            const double nx = (2.0 * static_cast<double>(px) / static_cast<double>(size.x)) - 1.0;
            const double ny = 1.0 - (2.0 * static_cast<double>(py) / static_cast<double>(size.y));
            return {center_x + nx * half_w, center_y + ny * half_h, z};
        }

        caliper_ui::UiSceneInput finish_viewport(ImDrawList*) override { return {}; }
        void abort_viewport() override {}
    };

    struct DrawVertex {
        ImVec2 pos;
        ImU32 col;
    };

    struct RingStats {
        std::size_t count = 0;
        double mean_r = 0.0;
        double min_r = 0.0;
        double max_r = 0.0;
        unsigned quadrants = 0;
    };

    namespace fs = std::filesystem;
    std::ifstream in(fs::path(CALIPER_TEST_SOURCE_ROOT) / kClassAxesPiece, std::ios::binary);
    REQUIRE_MESSAGE(in.good(), kClassAxesPiece);
    std::ostringstream text;
    text << in.rdbuf();

    HeadlessImGui gui;
    caliper_ui::UiVm vm;
    REQUIRE_MESSAGE(vm.load(text.str()), vm.diagnostic().code << ": " << vm.diagnostic().message);

    PanZoomScene scene;
    const caliper_ui::UiLookColors look = caliper_ui::sternbild_ui_look();
    // Luau resolves theme.* imports at load time before a frame backend is bound, so canvas overlays
    // draw with the default UiThemeTokens colors.
    const caliper_ui::UiThemeTokens theme_defaults;
    const ImU32 unit_col = (theme_defaults.rule & ~IM_COL32_A_MASK) | (static_cast<ImU32>(155) << IM_COL32_A_SHIFT);
    const ImU32 inner_col = (theme_defaults.rule_faint & ~IM_COL32_A_MASK) | (static_cast<ImU32>(115) << IM_COL32_A_SHIFT);
    REQUIRE(unit_col != inner_col);

    auto make_tensor = [](std::vector<std::int64_t> shape, std::vector<double> values) {
        caliper_ui::UiTensorData t;
        t.shape = std::move(shape);
        t.dtype = "f32";
        t.values = std::move(values);
        return t;
    };

    std::vector<DrawVertex> vertices;
    float win_w = 900.0f;
    float win_h = 600.0f;
    float mouse_x = -50.0f;
    float mouse_y = -50.0f;
    bool mouse_down = false;
    std::string projection_space = "probs";
    bool large_logits = false;
    int step = 10;

    auto frame = [&]() {
        std::vector<double> labels(512), logits(5120, large_logits ? -8.0 : -2.0);
        for (int i = 0; i < 512; ++i) {
            labels[static_cast<std::size_t>(i)] = i % 10;
            logits[static_cast<std::size_t>(i * 10 + i % 10)] = large_logits ? 24.0 : 4.0;
        }
        caliper_ui::UiFrameInput input;
        input.panel_id = "class_axes_ring_test";
        input.width = win_w;
        input.height = win_h;
        input.step = step;
        input.dt = 1.0f / 60.0f;
        input.states["selected_digit"] = 3;
        input.states["grand_tour_rotation"] = false;
        input.states["projection_space"] = projection_space;
        input.tensors["labels"] = make_tensor({512}, std::move(labels));
        input.tensors["logits"] = make_tensor({512, 10}, std::move(logits));
        input.bound_sources.push_back({"probe_logits", "logits", caliper::SourceState::ready, step});
        input.cursor.step = step;
        input.cursor.first = 10;
        input.cursor.latest = 12;
        input.cursor.live = false;
        input.cursor.has_history = true;
        input.cursor.steps = {10, 12};

        ImGui::GetIO().DisplaySize = ImVec2(win_w, win_h);
        gui.step_input(mouse_x, mouse_y, mouse_down);
        ImGui::SetNextWindowPos(ImVec2(0.0f, 0.0f), ImGuiCond_Always);
        ImGui::SetNextWindowSize(ImVec2(win_w, win_h), ImGuiCond_Always);
        ImGui::Begin("##class_axes_ring_test", nullptr, ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_NoMove);
        std::vector<caliper_ui::UiWidgetRect> widgets;
        caliper_ui::ImGuiUiBackend backend(
            look, ImVec2(0.0f, 0.0f), ImVec2(win_w, win_h), widgets, "class_axes_ring_test", &scene);
        scene.points = 0;
        scene.have_axes = false;
        const auto result = vm.frame(input, backend);
        REQUIRE_MESSAGE(result.ok(), result.error.message);
        vertices.clear();
        const ImDrawList* dl = ImGui::GetWindowDrawList();
        vertices.reserve(static_cast<std::size_t>(dl->VtxBuffer.Size));
        for (const ImDrawVert& v : dl->VtxBuffer)
            vertices.push_back(DrawVertex{v.pos, v.col});
        ImGui::End();
        gui.end_frame();
    };

    auto measure_ring = [&](ImU32 col, double min_radius_filter) -> RingStats {
        const double ox = static_cast<double>(scene.rect_min.x) + static_cast<double>(scene.size.x) * 0.5;
        const double oy = static_cast<double>(scene.rect_min.y) + static_cast<double>(scene.size.y) * 0.5;
        RingStats stats;
        double sum_r = 0.0;
        for (const DrawVertex& v : vertices) {
            if (v.col != col) continue;
            if (v.pos.x < scene.rect_min.x - 1.0f || v.pos.x > scene.rect_max.x + 1.0f ||
                v.pos.y < scene.rect_min.y - 1.0f || v.pos.y > scene.rect_max.y + 1.0f) {
                continue;
            }
            const double dx = static_cast<double>(v.pos.x) - ox;
            const double dy = static_cast<double>(v.pos.y) - oy;
            const double r = std::hypot(dx, dy);
            if (r <= min_radius_filter) continue;
            if (stats.count == 0) {
                stats.min_r = r;
                stats.max_r = r;
            } else {
                stats.min_r = std::min(stats.min_r, r);
                stats.max_r = std::max(stats.max_r, r);
            }
            sum_r += r;
            ++stats.count;
            if (dx > 0.0 && dy > 0.0) stats.quadrants |= 1u;
            if (dx < 0.0 && dy > 0.0) stats.quadrants |= 2u;
            if (dx < 0.0 && dy < 0.0) stats.quadrants |= 4u;
            if (dx > 0.0 && dy < 0.0) stats.quadrants |= 8u;
        }
        if (stats.count > 0) stats.mean_r = sum_r / static_cast<double>(stats.count);
        return stats;
    };

    auto check_rings = [&](std::string_view phase) -> std::pair<double, double> {
        CAPTURE(phase);
        CAPTURE(win_w);
        CAPTURE(win_h);
        CAPTURE(scene.size.x);
        CAPTURE(scene.size.y);
        const double expected_unit =
            std::max(std::min(static_cast<double>(scene.size.x), static_cast<double>(scene.size.y)) * 0.5 - 16.0, 1.0);
        const double expected_inner = std::sqrt(0.2) * expected_unit;
        const RingStats unit = measure_ring(unit_col, 10.0);
        const RingStats inner = measure_ring(inner_col, 1.0);
        REQUIRE(unit.count >= 72u);
        REQUIRE(inner.count >= 72u);
        CHECK(unit.quadrants == 0xFu);
        CHECK(inner.quadrants == 0xFu);
        // Each circle segment is a 1 px stroke with butt caps (0.5 px inset), so core vertices lie within 1 px.
        CHECK(std::abs(unit.mean_r - expected_unit) < 0.5);
        CHECK(std::abs(unit.min_r - expected_unit) < 1.0);
        CHECK(std::abs(unit.max_r - expected_unit) < 1.0);
        CHECK(std::abs(inner.mean_r - expected_inner) < 0.5);
        CHECK(std::abs(inner.min_r - expected_inner) < 1.0);
        CHECK(std::abs(inner.max_r - expected_inner) < 1.0);
        return {unit.mean_r, inner.mean_r};
    };

    auto handle_screen_pos = [&](std::size_t cls) -> std::pair<float, float> {
        REQUIRE(scene.have_axes);
        const auto [lx, ly] = scene.world_to_pixels(scene.axes_world[cls].first, scene.axes_world[cls].second, 0.0);
        return {scene.rect_min.x + lx, scene.rect_min.y + ly};
    };

    // 1. Before drag at 900x600: ring radii match the view size alone.
    frame();
    frame();
    REQUIRE(scene.points > 0);
    const auto [unit_before, inner_before] = check_rings("before_drag_900x600");
    const double sum_before = scene.points_sum;
    const double ox0 = static_cast<double>(scene.rect_min.x) + static_cast<double>(scene.size.x) * 0.5;
    const double oy0 = static_cast<double>(scene.rect_min.y) + static_cast<double>(scene.size.y) * 0.5;
    const double ring0 =
        std::min(static_cast<double>(scene.size.x), static_cast<double>(scene.size.y)) * 0.5 - 16.0;

    // 2. Drag class 0 handle outward near r = 0.92 and release: cloud rotates, rings do not change.
    mouse_x = static_cast<float>(ox0);
    mouse_y = static_cast<float>(oy0 - std::sqrt(0.2) * ring0);
    frame();
    mouse_down = true;
    frame();
    check_rings("drag_outward_press");
    mouse_y = static_cast<float>(oy0 - 0.92 * ring0);
    frame();
    frame();
    CHECK(scene.points_sum != sum_before);
    const auto [unit_held, inner_held] = check_rings("drag_outward_held");
    CHECK(std::abs(unit_held - unit_before) < 0.25);
    CHECK(std::abs(inner_held - inner_before) < 0.25);
    mouse_down = false;
    mouse_x = -50.0f;
    mouse_y = -50.0f;
    frame();
    frame();
    const double sum_after_outward = scene.points_sum;
    CHECK(sum_after_outward != sum_before);
    const auto [unit_after, inner_after] = check_rings("drag_outward_release");
    CHECK(std::abs(unit_after - unit_before) < 0.25);
    CHECK(std::abs(inner_after - inner_before) < 0.25);

    // 3. Drag class 2 handle inward and switch to logits with large values ([-8, +24]): rings do not change.
    const auto [h2x, h2y] = handle_screen_pos(2);
    mouse_x = h2x;
    mouse_y = h2y;
    frame();
    mouse_down = true;
    frame();
    mouse_x = static_cast<float>(ox0 + 0.12 * ring0);
    mouse_y = static_cast<float>(oy0);
    frame();
    frame();
    CHECK(scene.points_sum != sum_after_outward);
    check_rings("drag_inward_held");
    mouse_down = false;
    mouse_x = -50.0f;
    mouse_y = -50.0f;
    frame();
    frame();
    const auto [unit_inward, inner_inward] = check_rings("drag_inward_release");
    CHECK(std::abs(unit_inward - unit_before) < 0.25);
    CHECK(std::abs(inner_inward - inner_before) < 0.25);

    projection_space = "logits";
    large_logits = true;
    step = 12;
    frame();
    frame();
    const auto [unit_logits, inner_logits] = check_rings("large_logits_900x600");
    CHECK(std::abs(unit_logits - unit_before) < 0.25);
    CHECK(std::abs(inner_logits - inner_before) < 0.25);

    projection_space = "probs";
    large_logits = false;
    step = 10;
    frame();
    frame();

    // 4. Resize across wide, compact, and narrow/tall windows, dragging again at each size.
    ImVec2 prev_size = scene.size;
    struct ResizeCase {
        float w;
        float h;
        double target_wx;
        double target_wy;
    };
    const std::array<ResizeCase, 3> sizes{{
        {1440.0f, 900.0f, 0.55, 0.55},
        {760.0f, 480.0f, -0.60, 0.45},
        {420.0f, 760.0f, 0.35, -0.75},
    }};
    for (const ResizeCase& rc : sizes) {
        win_w = rc.w;
        win_h = rc.h;
        mouse_x = -50.0f;
        mouse_y = -50.0f;
        mouse_down = false;
        frame();
        frame();
        CHECK((scene.size.x != prev_size.x || scene.size.y != prev_size.y));
        if (rc.w < rc.h) REQUIRE(scene.size.x < scene.size.y);
        const auto [unit_resized, inner_resized] = check_rings("after_resize");

        const double ox = static_cast<double>(scene.rect_min.x) + static_cast<double>(scene.size.x) * 0.5;
        const double oy = static_cast<double>(scene.rect_min.y) + static_cast<double>(scene.size.y) * 0.5;
        const double ring =
            std::min(static_cast<double>(scene.size.x), static_cast<double>(scene.size.y)) * 0.5 - 16.0;
        const double sum_before_resize_drag = scene.points_sum;
        const auto [hx, hy] = handle_screen_pos(0);
        mouse_x = hx;
        mouse_y = hy;
        frame();
        mouse_down = true;
        frame();
        mouse_x = static_cast<float>(ox + rc.target_wx * ring);
        mouse_y = static_cast<float>(oy - rc.target_wy * ring);
        frame();
        frame();
        CHECK(scene.points_sum != sum_before_resize_drag);
        const auto [unit_rheld, inner_rheld] = check_rings("after_resize_drag_held");
        CHECK(std::abs(unit_rheld - unit_resized) < 0.25);
        CHECK(std::abs(inner_rheld - inner_resized) < 0.25);
        mouse_down = false;
        mouse_x = -50.0f;
        mouse_y = -50.0f;
        frame();
        frame();
        const auto [unit_rrel, inner_rrel] = check_rings("after_resize_drag_release");
        CHECK(std::abs(unit_rrel - unit_resized) < 0.25);
        CHECK(std::abs(inner_rrel - inner_resized) < 0.25);

        prev_size = scene.size;
    }
}
