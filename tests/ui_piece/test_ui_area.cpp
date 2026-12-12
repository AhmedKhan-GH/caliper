#include <doctest/doctest.h>

#include "caliper_codes.gen.h"
#include "ui_piece/ui_imgui.h"
#include "ui_piece/ui_imgui_internal.h"
#include "ui_piece/ui_limits.h"
#include "ui_piece/ui_vm.h"

#include <imgui.h>
#include <imgui_internal.h>
#include <implot.h>

#include <chrono>
#include <cmath>
#include <cstdint>
#include <map>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace {

struct HeadlessImGui {
    ImGuiContext* imgui = nullptr;
    ImPlotContext* implot = nullptr;

    HeadlessImGui(float w = 960.0f, float h = 640.0f) {
        imgui = ImGui::CreateContext();
        implot = ImPlot::CreateContext();
        ImGuiIO& io = ImGui::GetIO();
        io.IniFilename = nullptr;
        io.LogFilename = nullptr;
        io.DisplaySize = ImVec2(w, h);
        io.DeltaTime = 1.0f / 60.0f;
        io.ConfigErrorRecoveryEnableAssert = false;
        io.ConfigErrorRecoveryEnableTooltip = false;
        io.ConfigErrorRecoveryEnableDebugLog = false;

        unsigned char* pixels = nullptr;
        int tw = 0;
        int th = 0;
        io.Fonts->GetTexDataAsRGBA32(&pixels, &tw, &th);
        io.Fonts->SetTexID(static_cast<ImTextureID>(1));
    }

    ~HeadlessImGui() {
        if (ImGui::GetCurrentContext() && ImGui::GetCurrentContext()->WithinFrameScope)
            ImGui::EndFrame();
        ImPlot::DestroyContext(implot);
        ImGui::DestroyContext(imgui);
    }
};

struct ImGuiErrorCounter {
    int count = 0;
    std::string first_message;

    ImGuiErrorCounter() {
        ImGuiContext& g = *ImGui::GetCurrentContext();
        g.ErrorCallback = [](ImGuiContext*, void* user, const char* msg) {
            auto* self = static_cast<ImGuiErrorCounter*>(user);
            if (self->count++ == 0)
                self->first_message = msg ? msg : "";
        };
        g.ErrorCallbackUserData = this;
    }

    ~ImGuiErrorCounter() {
        ImGuiContext& g = *ImGui::GetCurrentContext();
        g.ErrorCallback = nullptr;
        g.ErrorCallbackUserData = nullptr;
    }
};

struct PanelStepResult {
    caliper_ui::UiPanelDrawOutput out;
    ImVec2 body_scroll_max{0.0f, 0.0f};
    std::vector<std::string> draw_list_names;
};

PanelStepResult run_panel_frame(
    caliper_ui::UiPanelHost& host,
    const caliper_ui::UiFrameInput& input,
    float w,
    float h,
    ImVec2 mouse_pos = ImVec2(-FLT_MAX, -FLT_MAX),
    bool mouse_down = false) {
    ImGuiIO& io = ImGui::GetIO();
    io.DisplaySize = ImVec2(w, h);
    io.DeltaTime = 1.0f / 60.0f;
    io.AddFocusEvent(true);
    io.AddMousePosEvent(mouse_pos.x, mouse_pos.y);
    io.AddMouseButtonEvent(0, mouse_down);

    ImGui::NewFrame();
    ImGui::SetNextWindowPos(ImVec2(0.0f, 0.0f));
    ImGui::SetNextWindowSize(ImVec2(w, h));
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(0.0f, 0.0f));
    ImGui::Begin(
        "##area_test_host",
        nullptr,
        ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_NoSavedSettings | ImGuiWindowFlags_NoMove);

    caliper_ui::UiLookColors look;
    PanelStepResult res;
    res.out = host.draw(ImVec2(0.0f, 0.0f), ImVec2(w, h), input, look);

    {
        caliper_ui::UiPieceContextScope piece(host);
        // Inspect ##ui_piece_body ScrollMax before ending the host window.
        ImGuiContext* g = ImGui::GetCurrentContext();
        for (int i = 0; i < g->Windows.Size; ++i) {
            ImGuiWindow* win = g->Windows[i];
            if (win && win->Name && std::string_view(win->Name).find("##ui_piece_body") != std::string_view::npos) {
                res.body_scroll_max = win->ScrollMax;
                break;
            }
        }

    }

    ImGui::End();
    ImGui::PopStyleVar();
    ImGui::Render();

    if (ImDrawData* dd = ImGui::GetDrawData()) {
        for (int i = 0; i < dd->CmdListsCount; ++i) {
            if (const ImDrawList* dl = dd->CmdLists[i]; dl && dl->_OwnerName) {
                res.draw_list_names.emplace_back(dl->_OwnerName);
            }
        }
    }
    return res;
}

int find_draw_index_containing(const std::vector<std::string>& names, std::string_view needle) {
    for (std::size_t i = 0; i < names.size(); ++i) {
        if (names[i].find(needle) != std::string::npos)
            return static_cast<int>(i);
    }
    return -1;
}

nlohmann::json find_state_write(const std::vector<caliper_ui::UiStateWrite>& writes, std::string_view id) {
    nlohmann::json out = nullptr;
    for (const auto& w : writes) {
        if (w.id == id)
            out = w.value;
    }
    return out;
}

}  // namespace

TEST_CASE("ui_area: strict type checking, option validation, scope guards, and depth cap") {
    // 1. Valid 6-arg and 7-arg overloads type-check in --!strict mode.
    {
        const std::string valid = R"luau(
--!strict
return {
    draw = function(_ctx: UiContext): ()
        ui.area("bg", 0, 0, 1, 1, function()
            local aw, ah = ui.avail_size()
            canvas.begin("c", aw, ah)
            canvas.rect_filled(0, 0, aw, ah, theme.ground)
            canvas.finish()
        end)
        ui.area("inset", 0.56, 0.04, 0.41, 0.46, {
            order = 10,
            bg = theme.with_alpha(theme.plate, 235),
            border = true,
            padding = 8,
            scroll = false,
            interactive = true,
        }, function()
            ui.text("Inset")
        end)
        ui.area("nil_opts", 0, 0, 0.5, 0.5, nil, function()
            ui.text("Nil opts")
        end)
    end,
}
)luau";
        const caliper_ui::UiCheckResult res = caliper_ui::check_and_compile_ui_piece(valid);
        INFO("diag=" << res.diagnostic.code << ": " << res.diagnostic.message);
        CHECK(res.ok());
    }

    // 2. Wrong field type in AreaOpts is rejected by the strict Luau type checker.
    {
        const std::string bad_opt = R"luau(
--!strict
return {
    draw = function(_ctx: UiContext): ()
        ui.area("bad", 0, 0, 0.5, 0.5, { order = "not_a_number" }, function()
            ui.text("x")
        end)
    end,
}
)luau";
        const caliper_ui::UiCheckResult res = caliper_ui::check_and_compile_ui_piece(bad_opt);
        CHECK_FALSE(res.ok());
        CHECK(res.diagnostic.code == caliper_codes::kPieceUiTypeError);
    }

    // 3. Runtime validation: negative dimensions, NaN, negative padding, and depth > kAreaDepthMax.
    HeadlessImGui ctx;
    ImGuiErrorCounter errors;

    auto expect_runtime_error = [&](const std::string& src, std::string_view expected_substr) {
        caliper_ui::UiPanelHost host;
        caliper_ui::UiFrameLimits lim;
        lim.max_frame_ms = 200.0;
        host.set_piece("area_err", "h", src, lim);
        caliper_ui::UiFrameInput inp;
        const auto res = run_panel_frame(host, inp, 640.0f, 400.0f);
        CHECK(res.out.error_card);
        CHECK(res.out.error.code == caliper_codes::kProgramUiError);
        INFO("msg=" << res.out.error.message);
        CHECK(res.out.error.message.find(expected_substr) != std::string::npos);
        CHECK(errors.count == 0);
    };

    expect_runtime_error(R"luau(
--!strict
return {
    draw = function(_ctx: UiContext): ()
        ui.area("neg", 0, 0, -0.2, 0.5, function() end)
    end,
}
)luau", "non-negative");

    expect_runtime_error(R"luau(
--!strict
return {
    draw = function(_ctx: UiContext): ()
        ui.area("nan", 0 / 0, 0, 0.5, 0.5, function() end)
    end,
}
)luau", "finite");

    expect_runtime_error(R"luau(
--!strict
return {
    draw = function(_ctx: UiContext): ()
        ui.area("pad", 0, 0, 0.5, 0.5, { padding = -2 }, function() end)
    end,
}
)luau", "padding");

    expect_runtime_error(R"luau(
--!strict
return {
    draw = function(_ctx: UiContext): ()
        local bad_opts: any = { bogus = true }
        ui.area("unk", 0, 0, 0.5, 0.5, bad_opts, function() end)
    end,
}
)luau", "unknown area option");

    // Scope guards: reject ui.area inside canvas.begin, plot.begin, and scene.begin.
    expect_runtime_error(R"luau(
--!strict
return {
    draw = function(_ctx: UiContext): ()
        canvas.begin("c", 200, 120)
        ui.area("inside_canvas", 0, 0, 0.5, 0.5, function() end)
        canvas.finish()
    end,
}
)luau", "canvas.begin");

    expect_runtime_error(R"luau(
--!strict
return {
    draw = function(_ctx: UiContext): ()
        if plot.begin("p", { height = 120 }) then
            ui.area("inside_plot", 0, 0, 0.5, 0.5, function() end)
            plot.finish()
        end
    end,
}
)luau", "plot.begin");

    expect_runtime_error(R"luau(
--!strict
return {
    draw = function(_ctx: UiContext): ()
        if scene.begin("s", 200, 120) then
            ui.area("inside_scene", 0, 0, 0.5, 0.5, function() end)
            scene.finish()
        end
    end,
}
)luau", "scene.begin");

    // The configured depth succeeds, and one additional area raises an error.
    {
        const std::string depth_src = R"luau(
--!strict
local function nest(n: number): ()
    if n <= 0 then
        ui.text("leaf")
        return
    end
    ui.area("lvl_" .. tostring(n), 0.02, 0.02, 0.96, 0.96, function()
        nest(n - 1)
    end)
end
return {
    draw = function(_ctx: UiContext): ()
        local raw = state.get("depth")
        local d = if type(raw) == "number" then raw else 8
        nest(d)
    end,
}
)luau";
        caliper_ui::UiPanelHost host;
        caliper_ui::UiFrameLimits lim;
        lim.max_frame_ms = 200.0;
        host.set_piece("area_depth", "h", depth_src, lim);

        caliper_ui::UiFrameInput inp8;
        inp8.states = {{"depth", static_cast<int>(caliper_ui::limits::kAreaDepthMax)}};
        const auto ok_res = run_panel_frame(host, inp8, 640.0f, 400.0f);
        CHECK_FALSE(ok_res.out.error_card);
        CHECK(errors.count == 0);

        caliper_ui::UiFrameInput inp9;
        inp9.states = {{"depth", static_cast<int>(caliper_ui::limits::kAreaDepthMax + 1)}};
        const auto fail_res = run_panel_frame(host, inp9, 640.0f, 400.0f);
        CHECK(fail_res.out.kept_last_good_frame);
        CHECK(fail_res.out.error.code == caliper_codes::kProgramUiOverLimits);
        CHECK(fail_res.out.guard_usage.at("area_depth").used == caliper_ui::limits::kAreaDepthMax + 1);
        const auto persistent = run_panel_frame(host, inp9, 640.0f, 400.0f);
        CHECK(persistent.out.error_card);
        CHECK(fail_res.out.error.message.find("depth") != std::string::npos);
        CHECK(errors.count == 0);
    }
}

TEST_CASE("ui_area: fractional placement, zero-size clamp, padding, and zero scrollbar leakage") {
    HeadlessImGui ctx;
    ImGuiErrorCounter errors;

    const std::string src = R"luau(
--!strict
return {
    draw = function(_ctx: UiContext): ()
        ui.area("full", 0, 0, 1, 1, { order = 0 }, function()
            local aw, ah = ui.avail_size()
            state.set("full_w", aw)
            state.set("full_h", ah)
            canvas.begin("bg_canvas", aw, ah)
            canvas.rect_filled(0, 0, aw, ah, theme.deep)
            canvas.finish()
        end)
        ui.area("padded", 0.5, 0.1, 0.4, 0.5, { order = 5, padding = 10, bg = theme.plate, border = true }, function()
            local aw, ah = ui.avail_size()
            state.set("pad_w", aw)
            state.set("pad_h", ah)
            ui.text("Padded area")
        end)
        ui.area("tiny", 0.1, 0.1, 0.0, 0.0, { order = 1 }, function()
            local aw, ah = ui.avail_size()
            state.set("tiny_w", aw)
            state.set("tiny_h", ah)
        end)
        ui.area("huge_opts", 0.1, 0.1, 0.4, 0.4, { order = 1e308, padding = 1e308, border = true }, function()
            local aw, ah = ui.avail_size()
            state.set("huge_w", aw)
            state.set("huge_h", ah)
        end)
    end,
}
)luau";

    caliper_ui::UiPanelHost host;
    caliper_ui::UiFrameLimits lim;
    lim.max_frame_ms = 200.0;
    host.set_piece("area_geom", "h", src, lim);

    caliper_ui::UiFrameInput inp;
    // Run at two window sizes (640x400 and 1280x720) with two frames each so ScrollMax settles.
    for (int f = 0; f < 2; ++f) {
        const auto res = run_panel_frame(host, inp, 640.0f, 400.0f);
        REQUIRE_FALSE(res.out.error_card);
        CHECK(res.body_scroll_max.x == doctest::Approx(0.0f));
        CHECK(res.body_scroll_max.y == doctest::Approx(0.0f));
        CHECK(find_state_write(res.out.state_writes, "full_w").get<double>() == doctest::Approx(640.0));
        CHECK(find_state_write(res.out.state_writes, "full_h").get<double>() == doctest::Approx(400.0));
        // 0.4 * 640 = 256 -> minus 2*10 padding = 236; 0.5 * 400 = 200 -> minus 20 = 180.
        CHECK(find_state_write(res.out.state_writes, "pad_w").get<double>() == doctest::Approx(236.0));
        CHECK(find_state_write(res.out.state_writes, "pad_h").get<double>() == doctest::Approx(180.0));
        // Zero-size area clamps to >= 1 px (ImGui hard min 4 px) rather than BeginChild auto-fill (640x400).
        const double tiny_w = find_state_write(res.out.state_writes, "tiny_w").get<double>();
        const double tiny_h = find_state_write(res.out.state_writes, "tiny_h").get<double>();
        CHECK(tiny_w >= 1.0);
        CHECK(tiny_w <= 8.0);
        CHECK(tiny_h >= 1.0);
        CHECK(tiny_h <= 8.0);
        // Huge padding (1e308) clamps to finite 1024 px instead of overflowing float to +inf.
        CHECK(std::isfinite(find_state_write(res.out.state_writes, "huge_w").get<double>()));
        CHECK(std::isfinite(find_state_write(res.out.state_writes, "huge_h").get<double>()));
    }

    for (int f = 0; f < 2; ++f) {
        const auto res = run_panel_frame(host, inp, 1280.0f, 720.0f);
        REQUIRE_FALSE(res.out.error_card);
        CHECK(res.body_scroll_max.x == doctest::Approx(0.0f));
        CHECK(res.body_scroll_max.y == doctest::Approx(0.0f));
        CHECK(find_state_write(res.out.state_writes, "full_w").get<double>() == doctest::Approx(1280.0));
        CHECK(find_state_write(res.out.state_writes, "full_h").get<double>() == doctest::Approx(720.0));
        // 0.4 * 1280 = 512 -> minus 20 = 492; 0.5 * 720 = 360 -> minus 20 = 340.
        CHECK(find_state_write(res.out.state_writes, "pad_w").get<double>() == doctest::Approx(492.0));
        CHECK(find_state_write(res.out.state_writes, "pad_h").get<double>() == doctest::Approx(340.0));
    }
    CHECK(errors.count == 0);
}

TEST_CASE("ui_area: explicit order controls both draw order and hit testing, and interactive=false passes clicks through") {
    HeadlessImGui ctx;
    ImGuiErrorCounter errors;

    const std::string src = R"luau(
--!strict
return {
    draw = function(_ctx: UiContext): ()
        local raw = state.get("swap")
        local swap = (raw == true)
        local order_a = if swap then 1 else 10
        local order_b = if swap then 20 else 1

        ui.area("area_A", 0.2, 0.2, 0.5, 0.5, { order = order_a, bg = theme.plate, border = true }, function()
            local aw, ah = ui.avail_size()
            if ui.button("btn_A", aw, ah) then
                state.set("clicked", "A")
            end
        end)

        ui.area("area_B", 0.2, 0.2, 0.5, 0.5, { order = order_b, bg = theme.deep, border = true }, function()
            local aw, ah = ui.avail_size()
            if ui.button("btn_B", aw, ah) then
                state.set("clicked", "B")
            end
        end)

        ui.area("area_HUD", 0.2, 0.2, 0.5, 0.5, { order = 100, interactive = false }, function()
            ui.text("HUD overlay")
        end)
    end,
}
)luau";

    caliper_ui::UiPanelHost host;
    caliper_ui::UiFrameLimits lim;
    lim.max_frame_ms = 200.0;
    host.set_piece("area_zorder", "h", src, lim);

    const ImVec2 center(640.0f * 0.45f, 400.0f * 0.45f);
    caliper_ui::UiFrameInput inp;
    inp.states = {{"swap", false}};

    // Warmup frame to populate ImGui window list with sorted BeginOrderWithinParent.
    auto r0 = run_panel_frame(host, inp, 640.0f, 400.0f, center, false);
    REQUIRE_FALSE(r0.out.error_card);
    const int idx_b0 = find_draw_index_containing(r0.draw_list_names, "##area_area_B");
    const int idx_a0 = find_draw_index_containing(r0.draw_list_names, "##area_area_A");
    const int idx_h0 = find_draw_index_containing(r0.draw_list_names, "##area_area_HUD");
    REQUIRE(idx_b0 >= 0);
    REQUIRE(idx_a0 >= 0);
    REQUIRE(idx_h0 >= 0);
    CHECK(idx_b0 < idx_a0);
    CHECK(idx_a0 < idx_h0);

    // Click passes through HUD(order=100, interactive=false) and hits A(order=10), not B(order=1).
    (void)run_panel_frame(host, inp, 640.0f, 400.0f, center, false);
    (void)run_panel_frame(host, inp, 640.0f, 400.0f, center, true);
    auto r_click_a = run_panel_frame(host, inp, 640.0f, 400.0f, center, false);
    CHECK(find_state_write(r_click_a.out.state_writes, "clicked") == "A");

    // Now swap orders: A=1, B=20. Draw indices flip and clicks hit B.
    inp.states = {{"swap", true}};
    auto r1 = run_panel_frame(host, inp, 640.0f, 400.0f, center, false);
    REQUIRE_FALSE(r1.out.error_card);
    const int idx_a1 = find_draw_index_containing(r1.draw_list_names, "##area_area_A");
    const int idx_b1 = find_draw_index_containing(r1.draw_list_names, "##area_area_B");
    const int idx_h1 = find_draw_index_containing(r1.draw_list_names, "##area_area_HUD");
    CHECK(idx_a1 < idx_b1);
    CHECK(idx_b1 < idx_h1);

    (void)run_panel_frame(host, inp, 640.0f, 400.0f, center, false);
    (void)run_panel_frame(host, inp, 640.0f, 400.0f, center, true);
    auto r_click_b = run_panel_frame(host, inp, 640.0f, 400.0f, center, false);
    CHECK(find_state_write(r_click_b.out.state_writes, "clicked") == "B");
    CHECK(errors.count == 0);
}

TEST_CASE("ui_area: inset scene and nested plot over full-panel canvas isolate pointer input and text regions") {
    HeadlessImGui ctx;
    ImGuiErrorCounter errors;

    const std::string src = R"luau(
--!strict
return {
    draw = function(_ctx: UiContext): ()
        ui.area("bg", 0, 0, 1, 1, { order = 0 }, function()
            local aw, ah = ui.avail_size()
            local inp = canvas.begin("bg_canvas", aw, ah)
            canvas.rect_filled(0, 0, aw, ah, theme.deep)
            canvas.rect_filled(20, 20, aw * 0.45, ah - 40, theme.plate, { id = "bg_left" })
            canvas.rect_filled(aw * 0.50, 20, aw * 0.45, ah - 40, theme.plate, { id = "bg_right" })
            -- Text placed under the inset region on purpose to verify per-area overlap isolation.
            canvas.text(aw * 0.60, ah * 0.12, "Background Label", theme.secondary)
            local hit = canvas.finish()
            state.set("bg_hovered", inp.hovered)
            state.set("bg_hit", hit or "")
        end)

        ui.area("inset_scene", 0.56, 0.04, 0.41, 0.44, {
            order = 10,
            bg = theme.with_alpha(theme.plate, 235),
            border = true,
            padding = 6,
        }, function()
            ui.text("Inset Scene")
            local aw, ah = ui.avail_size()
            if scene.begin("mini_scene", aw, math.max(40, ah), { camera = "pan_zoom" }) then
                scene.points("pts", { xs = { -0.5, 0.5 }, ys = { -0.3, 0.4 }, size = 6 })
                local sinp = scene.finish()
                state.set("scene_hovered", sinp.hovered)
            end
        end)

        ui.area("inset_outer", 0.56, 0.52, 0.41, 0.44, {
            order = 10,
            bg = theme.with_alpha(theme.plate, 235),
            border = true,
            padding = 4,
        }, function()
            ui.area("inset_inner", 0.0, 0.0, 1.0, 1.0, { padding = 4 }, function()
                local aw, ah = ui.avail_size()
                if plot.begin("Inset Plot", { width = aw, height = math.max(60, ah) }) then
                    plot.line("y", { 0.0, 1.0, 2.0 }, { 0.2, 0.8, 0.5 })
                    state.set("plot_hovered", plot.hovered())
                    plot.finish()
                end
            end)
        end)
    end,
}
)luau";

    caliper_ui::UiPanelHost host;
    caliper_ui::UiFrameLimits lim;
    lim.max_frame_ms = 200.0;
    host.set_piece("area_inset", "h", src, lim);

    caliper_ui::UiFrameInput inp;
    const float w = 800.0f;
    const float h = 500.0f;

    // Warmup frame.
    auto rw = run_panel_frame(host, inp, w, h);
    REQUIRE_FALSE(rw.out.error_card);
    CHECK(rw.out.clipped_text.empty());
    CHECK(rw.out.overlapping_text.empty());

    // Hover over inset scene: scene receives hover, base canvas does not.
    const ImVec2 pt_scene(w * 0.75f, h * 0.28f);
    (void)run_panel_frame(host, inp, w, h, pt_scene, false);
    auto r_scene = run_panel_frame(host, inp, w, h, pt_scene, false);
    CHECK(find_state_write(r_scene.out.state_writes, "scene_hovered") == true);
    CHECK(find_state_write(r_scene.out.state_writes, "bg_hovered") == false);
    CHECK(find_state_write(r_scene.out.state_writes, "bg_hit") == "");

    // Hover over base canvas left region: base canvas receives hover and hit="bg_left".
    const ImVec2 pt_left(w * 0.20f, h * 0.50f);
    (void)run_panel_frame(host, inp, w, h, pt_left, false);
    auto r_left = run_panel_frame(host, inp, w, h, pt_left, false);
    CHECK(find_state_write(r_left.out.state_writes, "bg_hovered") == true);
    CHECK(find_state_write(r_left.out.state_writes, "bg_hit") == "bg_left");
    CHECK(find_state_write(r_left.out.state_writes, "scene_hovered") == false);

    // Hover over nested inset plot (needs 2 frames at point due to ImPlot AllowOverlap transition).
    const ImVec2 pt_plot(w * 0.76f, h * 0.75f);
    (void)run_panel_frame(host, inp, w, h, pt_plot, false);
    auto r_plot = run_panel_frame(host, inp, w, h, pt_plot, false);
    CHECK(find_state_write(r_plot.out.state_writes, "plot_hovered") == true);
    CHECK(find_state_write(r_plot.out.state_writes, "bg_hovered") == false);

    CHECK(errors.count == 0);
}

TEST_CASE("ui_area: UiCheckpoint recovers cleanly from faults across nested area, plot, scene, and canvas scopes") {
    HeadlessImGui ctx;
    ImGuiErrorCounter errors;

    const std::string fault_src = R"luau(
--!strict
return {
    draw = function(_ctx: UiContext): ()
        local mode = state.get("fault_mode")
        if mode == "direct" then
            ui.area("a", 0.1, 0.1, 0.6, 0.6, { bg = theme.plate, border = true }, function(): ()
                ui.text("Before fault")
                error("boom_direct")
            end)
        elseif mode == "plot" then
            ui.area("a", 0.1, 0.1, 0.6, 0.6, function(): ()
                if plot.begin("P", { height = 120 }) then
                    error("boom_plot")
                end
            end)
        elseif mode == "scene" then
            ui.area("a", 0.1, 0.1, 0.6, 0.6, function(): ()
                if scene.begin("S", 200, 120) then
                    error("boom_scene")
                end
            end)
        elseif mode == "canvas" then
            ui.area("a", 0.1, 0.1, 0.6, 0.6, function(): ()
                canvas.begin("C", 200, 120)
                canvas.rect_filled(0, 0, 100, 50, theme.accent)
                error("boom_canvas")
            end)
        elseif mode == "nested3" then
            ui.area("a1", 0.05, 0.05, 0.9, 0.9, function(): ()
                ui.area("a2", 0.05, 0.05, 0.9, 0.9, function(): ()
                    ui.area("a3", 0.05, 0.05, 0.9, 0.9, function(): ()
                        error("boom_nested3")
                    end)
                end)
            end)
        elseif mode == "unclosed_plot" then
            ui.area("a", 0.1, 0.1, 0.6, 0.6, function(): ()
                plot.begin("Unclosed", { height = 100 })
            end)
        else
            ui.area("ok", 0, 0, 1, 1, function(): ()
                ui.text("Recovered cleanly")
            end)
        end
    end,
}
)luau";

    const std::string recovery_src = R"luau(
--!strict
return {
    draw = function(_ctx: UiContext): ()
        ui.area("ok", 0, 0, 1, 1, function()
            ui.text("Healthy frame after fault")
        end)
    end,
}
)luau";

    const char* modes[] = {"direct", "plot", "scene", "canvas", "nested3", "unclosed_plot"};
    for (const char* mode : modes) {
        CAPTURE(mode);
        caliper_ui::UiPanelHost host;
        caliper_ui::UiFrameLimits lim;
        lim.max_frame_ms = 200.0;
        host.set_piece(std::string("area_fault_") + mode, "h1", fault_src, lim);

        caliper_ui::UiFrameInput inp;
        inp.states = {{"fault_mode", mode}};
        const auto fault_res = run_panel_frame(host, inp, 640.0f, 400.0f);
        INFO("fault_err=" << fault_res.out.error.code << ": " << fault_res.out.error.message);
        CHECK(fault_res.out.error_card);
        CHECK(fault_res.out.error.code == caliper_codes::kProgramUiError);
        CHECK(errors.count == 0);

        // Reload healthy piece and draw a recovery frame on the same ImGui/ImPlot context.
        host.set_piece(std::string("area_ok_") + mode, "h2", recovery_src, lim);
        caliper_ui::UiFrameInput ok_inp;
        const auto ok_res = run_panel_frame(host, ok_inp, 640.0f, 400.0f);
        CHECK_FALSE(ok_res.out.error_card);
        CHECK(errors.count == 0);
    }
}

TEST_CASE("ui_area: static AST lint traverses ui.area callbacks for both overloads") {
    // 1. Canvas + scene inside 6-arg and 7-arg ui.area set geometric view signals cleanly.
    {
        const std::string src = R"luau(
--!strict
return {
    draw = function(_ctx: UiContext): ()
        ui.area("bg", 0, 0, 1, 1, function()
            local aw, ah = ui.avail_size()
            canvas.begin("c", aw, ah)
            canvas.rect_filled(0, 0, aw, ah, theme.deep)
            canvas.finish()
        end)
        ui.area("inset", 0.56, 0.04, 0.41, 0.46, { order = 10, border = true }, function()
            local raw = state.get("selected_id")
            if scene.begin("s", 200, 160) then
                scene.points("p", { xs = { 0, 1 }, ys = { 0, if type(raw) == "number" then raw else 1 } })
                scene.finish()
            end
        end)
    end,
}
)luau";
        const caliper_ui::UiPieceAnalysis analysis = caliper_ui::analyze_ui_piece(src);
        CHECK(analysis.has_visual_output);
        CHECK(analysis.has_geometric_view);
        CHECK(analysis.has_custom_geometry);
        CHECK(analysis.lint.empty());
    }

    // 2. Three unconditional plots inside ui.area callbacks trigger chart-stack lint identically to ui.group.
    {
        const std::string stacked_plots = R"luau(
--!strict
return {
    draw = function(_ctx: UiContext): ()
        ui.area("p1", 0.0, 0.0, 1.0, 0.33, { order = 1 }, function()
            if plot.begin("One") then plot.line("a", { 1, 2 }) plot.finish() end
        end)
        ui.area("p2", 0.0, 0.33, 1.0, 0.33, function()
            if plot.begin("Two") then plot.line("b", { 1, 2 }) plot.finish() end
        end)
        ui.area("p3", 0.0, 0.66, 1.0, 0.34, { order = 2 }, function()
            if plot.begin("Three") then plot.line("c", { 1, 2 }) plot.finish() end
        end)
    end,
}
)luau";
        const caliper_ui::UiPieceAnalysis analysis = caliper_ui::analyze_ui_piece(stacked_plots);
        CHECK(analysis.max_simultaneous_plots == 3);
        bool saw_chart_stack = false;
        for (const auto& f : analysis.lint) {
            if (f.code == caliper_codes::kPieceUiLintStockChartStack)
                saw_chart_stack = true;
        }
        CHECK(saw_chart_stack);
    }
}

TEST_CASE("ui_area: host GPU time in scene.finish does not starve subsequent inset ui.area script budget") {
    HeadlessImGui ctx;
    ImGuiErrorCounter errors;

    struct SlowGpuSceneProvider final : caliper_ui::UiSceneProvider {
        BeginResult begin_viewport(
            std::string_view,
            std::string_view,
            ImVec2,
            ImVec2,
            const caliper_ui::UiSceneOpts&,
            const caliper_ui::UiCanvasInput&,
            const caliper_ui::UiLookColors&) override {
            BeginResult r;
            r.ok = true;
            return r;
        }
        void stage_points(std::string_view, const caliper_ui::UiScenePoints&) override {}
        void stage_lines(std::string_view, const caliper_ui::UiSceneLines&) override {}
        std::pair<float, float> world_to_pixels(double, double, double) const override { return {0.0f, 0.0f}; }
        std::tuple<double, double, double> pixels_to_world(float, float, double) const override { return {0.0, 0.0, 0.0}; }
        caliper_ui::UiSceneInput finish_viewport(ImDrawList*) override {
            std::this_thread::sleep_for(std::chrono::milliseconds(28));
            return {};
        }
        void abort_viewport() override {}
    } slow_gpu;

    const std::string src = R"luau(
--!strict
return {
    draw = function(_ctx: UiContext): ()
        ui.area("inset_scene", 0.56, 0.04, 0.41, 0.44, { order = 10 }, function()
            if scene.begin("s", 160, 120) then
                scene.points("pts", { xs = { 0.0 }, ys = { 0.0 } })
                scene.finish()
            end
        end)
        ui.area("inset_plot", 0.56, 0.52, 0.41, 0.44, { order = 10 }, function()
            if plot.begin("P", { width = 160, height = 120 }) then
                local xs: { number } = {}
                local ys: { number } = {}
                for i = 1, 200 do
                    xs[i] = i
                    ys[i] = math.sin(i * 0.1)
                end
                plot.line("s", xs, ys)
                plot.finish()
            end
        end)
    end,
}
)luau";

    caliper_ui::UiPanelHost host;
    host.set_scene_provider(&slow_gpu);
    caliper_ui::UiFrameLimits lim;
    lim.max_frame_ms = 16.0;
    host.set_piece("cold_gpu_inset", "h", src, lim);

    caliper_ui::UiFrameInput inp;
    auto res = run_panel_frame(host, inp, 800.0f, 500.0f);
    CHECK_FALSE(res.out.error_card);
    CHECK(res.out.error.ok());
    CHECK(errors.count == 0);
}
