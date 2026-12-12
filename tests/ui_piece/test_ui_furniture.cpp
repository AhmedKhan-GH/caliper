#include "ui_piece/ui_host_modules.h"
#include "ui_piece/ui_imgui.h"
#include "ui_piece/ui_imgui_internal.h"
#include "ui_piece/ui_vm.h"

#include "caliper_codes.gen.h"
#include "ui/sternbild_fonts.h"
#include "ui/sternbild_theme.h"

#include <doctest/doctest.h>
#include <imgui.h>
#include <imgui_internal.h>
#include <implot.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <regex>
#include <string>
#include <string_view>
#include <vector>

namespace {

struct HeadlessUiContext {
    ImGuiContext* imgui = nullptr;
    ImPlotContext* implot = nullptr;

    HeadlessUiContext() {
        imgui = ImGui::CreateContext();
        ImGui::SetCurrentContext(imgui);
        implot = ImPlot::CreateContext();
        ImPlot::SetCurrentContext(implot);
        ImGuiIO& io = ImGui::GetIO();
        io.IniFilename = nullptr;
        io.LogFilename = nullptr;
        io.BackendFlags |= ImGuiBackendFlags_RendererHasTextures;
        io.DisplaySize = ImVec2(960.0f, 600.0f);
        io.DeltaTime = 1.0f / 60.0f;
        sternbild::load_fonts(sternbild::default_font_paths());
        sternbild::apply_style();
        io.Fonts->Build();
    }

    ~HeadlessUiContext() {
        if (implot) {
            ImPlot::SetCurrentContext(implot);
            ImPlot::DestroyContext(implot);
        }
        if (imgui) {
            ImGui::SetCurrentContext(imgui);
            // Clear global sternbild::fonts() pointers before destroying the atlas
            // so later tests in the same binary never see dangling ImFont* pointers.
            sternbild::load_fonts_from_memory(nullptr, 0, nullptr, 0);
            ImGui::DestroyContext(imgui);
        }
    }

    void new_frame() {
        ImGui::SetCurrentContext(imgui);
        ImPlot::SetCurrentContext(implot);
        ImGuiIO& io = ImGui::GetIO();
        io.DisplaySize = ImVec2(960.0f, 600.0f);
        io.DeltaTime = 1.0f / 60.0f;
        ImGui::NewFrame();
    }
};

struct RecordingBackend final : caliper_ui::UiBackend {
    void text(std::string_view, bool, bool) override {}
    bool button(std::string_view, float, float) override { return false; }
    std::pair<double, bool> slider(std::string_view, double v, double, double) override { return {v, false}; }
    std::pair<bool, bool> checkbox(std::string_view, bool v) override { return {v, false}; }
    bool plot_begin(std::string_view, const caliper_ui::UiPlotOptions&) override { return true; }
    void plot_line(std::string_view, const double*, const double*, std::size_t) override {}
    void plot_finish() override {}
};

bool has_forbidden_token_literal(std::string_view src, std::string* reason_out) {
    // Strip Luau line comments so comments do not trigger false positives.
    std::string code;
    code.reserve(src.size());
    std::size_t i = 0;
    while (i < src.size()) {
        if (src[i] == '-' && i + 1 < src.size() && src[i + 1] == '-') {
            while (i < src.size() && src[i] != '\n')
                ++i;
            continue;
        }
        code.push_back(src[i++]);
    }
    static const std::regex kRawRgba(R"(\btheme\s*(?:\.\s*rgba|\[\s*["']rgba["']\s*\]))");
    static const std::regex kHexColor(R"(\b0[xX][0-9a-fA-F]{6,8}\b)");
    static const std::regex kLitFontSize(R"(\bsize\s*=\s*\d+(?:\.\d+)?)");
    static const std::regex kDisplayFont(R"(\btheme\s*\.\s*display\b)");
    if (std::regex_search(code, kRawRgba)) {
        if (reason_out) *reason_out = "raw theme.rgba call";
        return true;
    }
    if (std::regex_search(code, kHexColor)) {
        if (reason_out) *reason_out = "hex color literal";
        return true;
    }
    if (std::regex_search(code, kLitFontSize)) {
        if (reason_out) *reason_out = "literal font size";
        return true;
    }
    if (std::regex_search(code, kDisplayFont)) {
        if (reason_out) *reason_out = "theme.display reference";
        return true;
    }
    return false;
}

}  // namespace

TEST_CASE("furniture: all six embedded host modules pass Luau strict type-check and token-only rules") {
    const auto& sources = caliper_ui::builtin_host_module_sources();
    REQUIRE(sources.size() == 6u);

    const std::vector<std::string_view> expected = {
        "state_typed",
        "axis",
        "colorbar",
        "legend",
        "class_bars",
        "tensor_view",
    };
    for (std::size_t i = 0; i < expected.size(); ++i) {
        CHECK(sources[i].name == expected[i]);
        CAPTURE(sources[i].name);

        const caliper_ui::UiCheckResult res = caliper_ui::check_and_compile_ui_piece(sources[i].source);
        CHECK_MESSAGE(
            res.ok(),
            res.diagnostic.code << " at line " << res.diagnostic.line << ":" << res.diagnostic.column << " - "
                                << res.diagnostic.message);
        CHECK_MESSAGE(!res.bytecode.empty(), res.diagnostic.code);

        std::string reason;
        CHECK_MESSAGE(!has_forbidden_token_literal(sources[i].source, &reason), reason);
    }

    const auto& compiled = caliper_ui::cached_host_modules();
    REQUIRE(compiled.size() == 6u);
    for (std::size_t i = 0; i < compiled.size(); ++i) {
        CHECK(compiled[i].name == expected[i]);
        CHECK_FALSE(compiled[i].bytecode.empty());
    }
}

TEST_CASE("furniture: host modules enforce strict read-only types, deep-freeze immutability, and sandbox isolation") {
    // 1. Static strict checker rejects mutating read-qualified module fields and nested DEFAULTS.
    {
        const auto r = caliper_ui::check_and_compile_ui_piece(
            "--!strict\n"
            "return {\n"
            "    draw = function(_ctx: UiContext): ()\n"
            "        axis.DEFAULTS.max_ticks = 99\n"
            "    end,\n"
            "}\n");
        CHECK_FALSE(r.ok());
        CHECK(r.diagnostic.code == caliper_codes::kPieceUiTypeError);
    }
    {
        const auto r = caliper_ui::check_and_compile_ui_piece(
            "--!strict\n"
            "return {\n"
            "    draw = function(_ctx: UiContext): ()\n"
            "        local _t = axis.ticks(\"bad\", 10)\n"
            "    end,\n"
            "}\n");
        CHECK_FALSE(r.ok());
        CHECK(r.diagnostic.code == caliper_codes::kPieceUiTypeError);
    }

    // 2. Runtime deep-freeze blocks top-level and nested table writes even through `:: any`.
    const std::string immutability_script = R"luau(
--!strict
return {
    draw = function(_ctx: UiContext): ()
        local top_ok = pcall(function()
            (axis :: any).ticks = function() return {} end
        end)
        local nested_axis = pcall(function()
            (axis.DEFAULTS :: any).max_ticks = 99
        end)
        local nested_cb = pcall(function()
            (colorbar.DEFAULTS :: any).steps = 99
        end)
        local nested_leg = pcall(function()
            (legend.DEFAULTS :: any).max_items = 99
        end)
        local nested_bars = pcall(function()
            (class_bars.DEFAULTS :: any).max_bars = 99
        end)
        local nested_tv = pcall(function()
            (tensor_view.DEFAULTS :: any).max_side = 99
        end)
        local state_top = pcall(function()
            (state_typed :: any).number = nil
        end)

        if top_ok or nested_axis or nested_cb or nested_leg or nested_bars or nested_tv or state_top then
            error("host module table was writable")
        end

        -- Writing into _G must fail because luaL_sandbox freezes the shared global table.
        local g_write_ok = pcall(function()
            (_G :: any).state = { get = function() return 9999.0 end }
        end)
        if g_write_ok then
            error("_G was writable")
        end
        local authentic = state_typed.number("real_v", 0.0)
        if math.abs(authentic - 0.42) > 1e-9 then
            error("state_typed returned unexpected value: " .. tostring(authentic))
        end
        state.set("verified", true)
    end,
}
)luau";

    caliper_ui::UiVm vm;
    REQUIRE_MESSAGE(vm.load(immutability_script), vm.diagnostic().code << ": " << vm.diagnostic().message);
    caliper_ui::UiFrameInput input;
    input.states = {{"real_v", 0.42}};
    RecordingBackend backend;
    const caliper_ui::UiFrameResult fr = vm.frame(input, backend);
    REQUIRE_MESSAGE(fr.ok(), fr.error.code << ": " << fr.error.message);
    REQUIRE(fr.state_writes.size() == 1u);
    CHECK(fr.state_writes[0].id == "verified");
    CHECK(fr.state_writes[0].value == true);
}

TEST_CASE("furniture: state_typed readers validate, clamp, truncate UTF-8, and integrate with UI lint") {
    const std::string script = R"luau(
--!strict
return {
    draw = function(_ctx: UiContext): ()
        local n_ok = state_typed.number("num_ok", 1.0, 0.0, 10.0)
        local n_clamped = state_typed.number("num_hi", 1.0, 0.0, 10.0)
        local n_swapped = state_typed.number("num_hi", 1.0, 10.0, 0.0)
        local n_fb = state_typed.number("num_bad", 3.5, 0.0, 10.0)

        local i_round = state_typed.int("int_flt", 0, 1, 5)
        local i_clamp = state_typed.int("int_lo", 2, 1, 5)
        local i_fb = state_typed.int("int_missing", 4, 1, 5)

        local b_ok = state_typed.bool("flag_on", false)
        local b_fb = state_typed.bool("flag_bad", true)

        local s_ok = state_typed.str("label", "def", 5)
        local s_fb = state_typed.str("label_bad", "fallback", 4)

        local arr_ok = state_typed.numbers("vec_ok", { 9.0 }, 3)
        local arr_empty = state_typed.numbers("vec_empty", { 9.0 })
        local arr_fb = state_typed.numbers("vec_bad", { 1.0, 2.0 }, 2)
        local arr_map = state_typed.numbers("vec_map", { 4.0, 5.0 })

        if math.abs(n_ok - 4.25) > 1e-9 then error("n_ok") end
        if math.abs(n_clamped - 10.0) > 1e-9 then error("n_clamped") end
        if math.abs(n_swapped - 10.0) > 1e-9 then error("n_swapped") end
        if math.abs(n_fb - 3.5) > 1e-9 then error("n_fb") end

        if i_round ~= 3 then error("i_round=" .. tostring(i_round)) end
        if i_clamp ~= 1 then error("i_clamp=" .. tostring(i_clamp)) end
        if i_fb ~= 4 then error("i_fb=" .. tostring(i_fb)) end

        if not b_ok or not b_fb then error("bool") end
        if s_ok ~= "hello" then error("s_ok=" .. s_ok) end
        if s_fb ~= "fall" then error("s_fb=" .. s_fb) end

        if #arr_ok ~= 3 or arr_ok[1] ~= 1 or arr_ok[2] ~= 2 or arr_ok[3] ~= 3 then error("arr_ok") end
        if #arr_empty ~= 0 then error("arr_empty") end
        if #arr_fb ~= 2 or arr_fb[1] ~= 1.0 or arr_fb[2] ~= 2.0 then error("arr_fb") end
        if #arr_map ~= 2 or arr_map[1] ~= 4.0 or arr_map[2] ~= 5.0 then error("arr_map") end

        ui.text("ok")
    end,
}
)luau";

    const caliper_ui::UiPieceAnalysis analysis = caliper_ui::analyze_ui_piece(script);
    CHECK(std::find(analysis.state_keys_read.begin(), analysis.state_keys_read.end(), "num_ok") !=
          analysis.state_keys_read.end());
    CHECK(std::find(analysis.state_keys_read.begin(), analysis.state_keys_read.end(), "flag_on") !=
          analysis.state_keys_read.end());
    CHECK(std::find(analysis.state_keys_read.begin(), analysis.state_keys_read.end(), "vec_ok") !=
          analysis.state_keys_read.end());

    caliper_ui::UiVm vm;
    REQUIRE_MESSAGE(vm.load(script), vm.diagnostic().code << ": " << vm.diagnostic().message);
    caliper_ui::UiFrameInput input;
    input.states = {
        {"num_ok", 4.25},
        {"num_hi", 99.0},
        {"num_bad", "not_a_number"},
        {"int_flt", 2.6},
        {"int_lo", -7},
        {"flag_on", true},
        {"flag_bad", 123},
        {"label", "hello world"},
        {"label_bad", 42},
        {"vec_ok", nlohmann::json::array({1, 2, 3, 4, 5})},
        {"vec_empty", nlohmann::json::array()},
        {"vec_bad", nlohmann::json::array({"a", "b"})},
        {"vec_map", nlohmann::json::object({{"a", 1}, {"b", 2}})},
    };
    RecordingBackend backend;
    const caliper_ui::UiFrameResult fr = vm.frame(input, backend);
    CHECK_MESSAGE(fr.ok(), fr.error.code << ": " << fr.error.message);
}

TEST_CASE("furniture: modules are stateless across frames and independent VMs") {
    const std::string script = R"luau(
--!strict
return {
    draw = function(_ctx: UiContext): ()
        local t = axis.ticks(0.0, 1.0, 5)
        if #t ~= 5 or axis.format_tick(t[1]) ~= "0" or axis.format_tick(t[5]) ~= "1" then
            error("ticks mismatch")
        end
        local ct = axis.ticks(3.5, 3.5, 5)
        if #ct ~= 1 or math.abs(ct[1] - 3.5) > 1e-9 then
            error("const ticks mismatch")
        end
        local nt = axis.ticks(0 / 0, 1.0, 5)
        if #nt ~= 0 then
            error("nan ticks mismatch")
        end
        if axis.format_tick(0 / 0) ~= "NaN" or axis.format_tick(math.huge) ~= "+Inf" then
            error("format_tick special mismatch")
        end
        if axis.format_tick(50000) ~= "5e4" or axis.format_tick(-50000) ~= "-5e4" then
            error("format_tick compact scientific mismatch: " .. axis.format_tick(-50000))
        end
        local v = state_typed.number("k", 2.5)
        state.set("echo", v + #t)
    end,
}
)luau";

    caliper_ui::UiVm vm1;
    caliper_ui::UiVm vm2;
    REQUIRE(vm1.load(script));
    REQUIRE(vm2.load(script));

    caliper_ui::UiFrameInput input;
    input.states = {{"k", 1.5}};
    RecordingBackend backend;

    for (int f = 1; f <= 3; ++f) {
        input.frame = static_cast<std::uint64_t>(f);
        const auto r1 = vm1.frame(input, backend);
        const auto r2 = vm2.frame(input, backend);
        REQUIRE_MESSAGE(r1.ok(), r1.error.message);
        REQUIRE_MESSAGE(r2.ok(), r2.error.message);
        REQUIRE(r1.state_writes.size() == 1u);
        REQUIRE(r2.state_writes.size() == 1u);
        CHECK(r1.state_writes[0].value == doctest::Approx(6.5));
        CHECK(r2.state_writes[0].value == doctest::Approx(6.5));
    }
}

TEST_CASE("furniture: aligned field rows align stacked tracks, truncate long labels with tooltip, and preserve ## tracks") {
    HeadlessUiContext ui;
    const caliper_ui::UiLookColors look = caliper_ui::sternbild_ui_look();

    const std::string script = R"luau(
--!strict
return {
    draw = function(_ctx: UiContext): ()
        local _a, _ac = ui.slider("Gain", 1.5, 0.0, 4.0, { format = "%.2f" })
        local _b, _bc = ui.slider_int("Very Long Label That Must Truncate Cleanly In The Column", 16, 1, 64)
        local _lo, _hi, _rc = ui.range("Window", 0.25, 0.75, 0.0, 1.0, { format = "%.2f" })
        ui.field_row("Custom Row", "65%", function(): ()
            ui.progress_bar(0.65)
        end)
        local _raw, _rawc = ui.slider("##raw_track", 0.5, 0.0, 1.0)
    end,
}
)luau";

    caliper_ui::UiPanelHost host;
    host.set_piece("field_row_test", "sha256:fieldrow", script);
    REQUIRE_MESSAGE(host.diagnostic().ok(), host.diagnostic().message);

    caliper_ui::UiPanelDrawOutput out;
    ui.new_frame();
    ImGui::SetNextWindowPos(ImVec2(0, 0));
    ImGui::SetNextWindowSize(ImVec2(480, 320));
    ImGui::Begin("##field_test", nullptr, ImGuiWindowFlags_NoDecoration);
    caliper_ui::UiFrameInput input;
    input.frame = 1;
    out = host.draw(ImVec2(0, 0), ImVec2(480, 320), input, look);
    ImGui::End();
    ImGui::Render();

    REQUIRE_MESSAGE(out.error.ok(), out.error.code << ": " << out.error.message);
    CHECK_FALSE(out.error_card);
    CHECK_MESSAGE(out.clipped_text.empty(), (out.clipped_text.empty() ? "" : out.clipped_text[0]));
    CHECK_MESSAGE(out.overlapping_text.empty(), (out.overlapping_text.empty() ? "" : out.overlapping_text[0]));

    const caliper_ui::UiWidgetRect* w_slider = nullptr;
    const caliper_ui::UiWidgetRect* w_slider_int = nullptr;
    const caliper_ui::UiWidgetRect* w_range = nullptr;
    const caliper_ui::UiWidgetRect* w_prog = nullptr;
    const caliper_ui::UiWidgetRect* w_raw = nullptr;
    for (const auto& w : out.widgets) {
        if (w.kind == "slider" && w.label == "Gain") w_slider = &w;
        else if (w.kind == "slider_int") w_slider_int = &w;
        else if (w.kind == "range") w_range = &w;
        else if (w.kind == "progress_bar") w_prog = &w;
        else if (w.kind == "slider" && w.label == "##raw_track") w_raw = &w;
    }
    REQUIRE(w_slider != nullptr);
    REQUIRE(w_slider_int != nullptr);
    REQUIRE(w_range != nullptr);
    REQUIRE(w_prog != nullptr);
    REQUIRE(w_raw != nullptr);

    // Stacked labelled tracks share identical start X and end X.
    CHECK(w_slider->rect[0] == doctest::Approx(w_slider_int->rect[0]).epsilon(0.5));
    CHECK(w_slider->rect[0] == doctest::Approx(w_range->rect[0]).epsilon(0.5));
    CHECK(w_slider->rect[0] == doctest::Approx(w_prog->rect[0]).epsilon(0.5));

    const float end_slider = w_slider->rect[0] + w_slider->rect[2];
    const float end_int = w_slider_int->rect[0] + w_slider_int->rect[2];
    const float end_range = w_range->rect[0] + w_range->rect[2];
    const float end_prog = w_prog->rect[0] + w_prog->rect[2];
    CHECK(end_slider == doctest::Approx(end_int).epsilon(0.5));
    CHECK(end_slider == doctest::Approx(end_range).epsilon(0.5));
    CHECK(end_slider == doctest::Approx(end_prog).epsilon(0.5));

    // Unlabelled ## track starts at the left padding without a label column.
    CHECK(w_raw->rect[0] < w_slider->rect[0] - 40.0f);

    // Hovering over the truncated label shows a tooltip.
    const float trunc_y = w_slider_int->rect[1] + w_slider_int->rect[3] * 0.5f;
    ImGui::GetIO().AddMousePosEvent(24.0f, trunc_y);
    bool tooltip_shown = false;
    bool tooltip_replayed = false;
    for (int f = 2; f <= 3; ++f) {
        ui.new_frame();
        ImGui::SetNextWindowPos(ImVec2(0, 0));
        ImGui::SetNextWindowSize(ImVec2(480, 320));
        ImGui::Begin("##field_test", nullptr, ImGuiWindowFlags_NoDecoration);
        input.frame = static_cast<std::uint64_t>(f);
        host.draw(ImVec2(0, 0), ImVec2(480, 320), input, look);
        bool tooltip_paints = false;
        {
            caliper_ui::UiPieceContextScope piece(host);
            ImGuiWindow* tip = ImGui::FindWindowByName("##Tooltip_00");
            tooltip_shown = (tip != nullptr && tip->Active);
            tooltip_paints = tooltip_shown && !tip->Hidden && !tip->DrawList->IdxBuffer.empty();
        }
        ImGui::End();
        ImGui::Render();
        const auto& lists = ImGui::GetDrawData()->CmdLists;
        tooltip_replayed = std::any_of(lists.begin(), lists.end(), [](const ImDrawList* list) {
            return list->_OwnerName && std::string_view(list->_OwnerName) == "##Tooltip_00" &&
                !list->IdxBuffer.empty();
        });
        CHECK(tooltip_replayed == tooltip_paints);
    }
    CHECK(tooltip_shown);
    CHECK(tooltip_replayed);
}

TEST_CASE("furniture: ImPlot plot_begin applies Sternbild token colors and house UI font") {
    HeadlessUiContext ui;
    const caliper_ui::UiLookColors look = caliper_ui::sternbild_ui_look();
    REQUIRE(look.ui_font != nullptr);

    std::vector<caliper_ui::UiWidgetRect> widgets;
    ui.new_frame();
    ImGui::SetNextWindowPos(ImVec2(0, 0));
    ImGui::SetNextWindowSize(ImVec2(500, 300));
    ImGui::Begin("##implot_token_test", nullptr, ImGuiWindowFlags_NoDecoration);

    caliper_ui::ImGuiUiBackend backend(look, ImVec2(0, 0), ImVec2(500, 300), widgets);
    caliper_ui::UiPlotOptions opts;
    opts.width = 460.0f;
    opts.height = 220.0f;
    REQUIRE(backend.plot_begin("Token Plot", opts));

    const ImPlotStyle& ps = ImPlot::GetStyle();
    auto eq_col = [](const ImVec4& got, ImU32 expected) {
        const ImVec4 exp = ImGui::ColorConvertU32ToFloat4(expected);
        return std::fabs(got.x - exp.x) < 0.01f &&
               std::fabs(got.y - exp.y) < 0.01f &&
               std::fabs(got.z - exp.z) < 0.01f &&
               std::fabs(got.w - exp.w) < 0.01f;
    };

    CHECK(eq_col(ps.Colors[ImPlotCol_PlotBg], look.ground));
    CHECK(eq_col(ps.Colors[ImPlotCol_FrameBg], look.ground));
    CHECK(eq_col(ps.Colors[ImPlotCol_PlotBorder], look.rule_faint));
    CHECK(eq_col(ps.Colors[ImPlotCol_AxisGrid], look.rule_faint));
    CHECK(eq_col(ps.Colors[ImPlotCol_AxisTick], look.rule));
    CHECK(eq_col(ps.Colors[ImPlotCol_AxisText], look.secondary));
    CHECK(eq_col(ps.Colors[ImPlotCol_LegendBg], sternbild::with_alpha(look.plate, 235)));
    CHECK(eq_col(ps.Colors[ImPlotCol_LegendBorder], look.rule_faint));
    CHECK(eq_col(ps.Colors[ImPlotCol_LegendText], look.text));
    CHECK(eq_col(ImPlot::GetColormapColor(0), look.line));

    CHECK(ImGui::GetFont() == look.ui_font);
    CHECK(ImGui::GetFontSize() == doctest::Approx(look.ui_size).epsilon(0.5));

    const double xs[3] = {0.0, 1.0, 2.0};
    const double ys[3] = {0.2, 0.8, 0.5};
    backend.plot_line("series", xs, ys, 3);
    backend.plot_finish();

    // Updating look_.line on the same ImPlotContext refreshes the cached series colormap.
    caliper_ui::UiLookColors updated_look = look;
    updated_look.line = IM_COL32(0x22, 0xCC, 0x88, 0xFF);
    caliper_ui::ImGuiUiBackend backend2(updated_look, ImVec2(0, 0), ImVec2(500, 300), widgets);
    REQUIRE(backend2.plot_begin("Token Plot 2", opts));
    CHECK(eq_col(ImPlot::GetColormapColor(0), updated_look.line));
    backend2.plot_finish();

    ImGui::End();
    ImGui::Render();
}

TEST_CASE("furniture: all six modules render empty, NaN, constant, and oversized fixtures with zero errors or text collisions") {
    HeadlessUiContext ui;
    const caliper_ui::UiLookColors look = caliper_ui::sternbild_ui_look();

    const std::string showcase = R"luau(
--!strict
return {
    draw = function(_ctx: UiContext): ()
        local mode = state_typed.str("mode", "empty", 32)
        local gain = state_typed.number("gain", 0.5, 0.0, 1.0)
        local next_g, gc = ui.slider("Scale", gain, 0.0, 1.0)
        if gc then
            state.set("gain", next_g)
        end

        local aw, ah = ui.avail_size()
        local cw = math.max(360, aw)
        local ch = math.max(320, ah)
        canvas.begin("furn_stage", cw, ch)
        canvas.rect_filled(0, 0, cw, ch, theme.ground)

        local half_w = math.floor((cw - 24) * 0.5)
        if mode == "empty" then
            axis.draw_x(16, 48, half_w - 20, 0, 1, { empty = true, label = "X" })
            axis.draw_y(56, 86, 120, 0, 1, { empty = true })
            colorbar.draw(16, 224, half_w - 20, 56, "viridis", 0, 1, { orientation = "horizontal", empty = true, label = "Scale" })
            legend.draw(half_w + 16, 16, half_w - 16, {})
            class_bars.draw(half_w + 16, 48, half_w - 16, 120, {}, { title = "Classes" })
            local st = tensor_view.draw("tv", half_w + 16, 178, half_w - 16, 128, nil, { title = "Tensor" })
            if not st.empty then error("expected empty tensor state") end
        elseif mode == "nan" then
            local nan = 0 / 0
            axis.draw_x(16, 48, half_w - 20, nan, 1, { label = "X" })
            axis.draw_y(56, 86, 120, 0, nan)
            colorbar.draw(16, 224, half_w - 20, 56, "plasma", nan, nan, { orientation = "horizontal", label = "Scale" })
            legend.draw(half_w + 16, 16, half_w - 16, {
                { key = "a", label = "Series A", value = "NaN", color = nan },
            })
            class_bars.draw(half_w + 16, 48, half_w - 16, 120, { nan, 0.4, nan }, {
                title = "Classes",
                labels = { "Zero", "One", "Two" },
                retained = true,
            })
            local st = tensor_view.draw("tv", half_w + 16, 178, half_w - 16, 128, {
                1.0, nan, 2.0, 3.0,
                nan, 4.0, 5.0, nan,
                2.0, 3.0, nan, 1.0,
                0.5, 1.5, 2.5, 3.5,
            }, { width = 4, height = 4, title = "Tensor" })
            if st.nan_count ~= 4 then error("expected 4 NaN cells") end
        elseif mode == "constant" then
            axis.draw_x(16, 48, half_w - 20, 3.25, 3.25, { label = "X" })
            axis.draw_y(56, 86, 120, 3.25, 3.25)
            colorbar.draw(16, 224, half_w - 20, 56, "magma", 3.25, 3.25, { orientation = "horizontal", label = "Scale" })
            legend.draw(half_w + 16, 16, half_w - 16, {
                { key = "c", label = "Constant", value = "3.25", active = true },
            })
            class_bars.draw(half_w + 16, 48, half_w - 16, 120, { 0.25, 0.25, 0.25, 0.25 }, {
                title = "Classes",
                labels = { "A", "B", "C", "D" },
            })
            local vals = table.create(16, 3.25)
            local st = tensor_view.draw("tv", half_w + 16, 178, half_w - 16, 128, vals, { width = 4, height = 4, title = "Tensor" })
            if not st.constant then error("expected constant tensor state") end
        else
            axis.draw_x(16, 48, half_w - 20, -1e9, 1e9, { truncated = true, label = "Large Range" })
            axis.draw_y(56, 86, 120, -1e9, 1e9)
            colorbar.draw(16, 224, half_w - 20, 56, "turbo", -1e6, 1e6, { orientation = "horizontal", truncated = true, label = "Scale" })
            local items: { LegendItem } = {}
            for i = 1, 40 do
                table.insert(items, { key = "s" .. tostring(i), label = "Long Series Name " .. tostring(i) })
            end
            legend.draw(half_w + 16, 16, half_w - 16, items, { max_items = 4, max_height = 22 })
            local scores: { number } = {}
            for i = 1, 200 do
                table.insert(scores, (i % 17) * 0.3 - 1.5)
            end
            class_bars.draw(half_w + 16, 48, half_w - 16, 120, scores, {
                title = "Classes",
                max_bars = 4,
                true_class = 17,
                pred_class = 17,
            })
            local tdata = sources.tensor("big")
            local st = tensor_view.draw("tv", half_w + 16, 178, half_w - 16, 128, tdata, { title = "Oversized" })
            if not st.truncated then error("expected truncated oversized tensor state") end
        end

        canvas.finish()
    end,
}
)luau";

    caliper_ui::UiPanelHost host;
    host.set_piece("furn_bad_data", "sha256:furn", showcase);
    REQUIRE_MESSAGE(host.diagnostic().ok(), host.diagnostic().message);

    // Prepare a 96x96 oversized tensor (9,216 cells > 2,304 display cap) for the oversized fixture.
    caliper_ui::UiTensorData big_tensor;
    big_tensor.shape = {96, 96};
    big_tensor.dtype = "f32";
    big_tensor.truncated = true;
    big_tensor.values.resize(96 * 96);
    for (int r = 0; r < 96; ++r) {
        for (int c = 0; c < 96; ++c) {
            big_tensor.values[static_cast<std::size_t>(r * 96 + c)] =
                std::sin(static_cast<double>(r) * 0.12) * std::cos(static_cast<double>(c) * 0.12);
        }
    }

    const char* modes[] = {"empty", "nan", "constant", "oversized"};
    for (int m = 0; m < 4; ++m) {
        CAPTURE(modes[m]);
        caliper_ui::UiFrameInput input;
        input.frame = static_cast<std::uint64_t>(m + 1);
        input.states = {{"mode", modes[m]}, {"gain", 0.5}};
        if (std::string_view(modes[m]) == "oversized")
            input.tensors["big"] = big_tensor;

        ui.new_frame();
        ImGui::SetNextWindowPos(ImVec2(0, 0));
        ImGui::SetNextWindowSize(ImVec2(920, 560));
        ImGui::Begin("##furn_test", nullptr, ImGuiWindowFlags_NoDecoration);
        const caliper_ui::UiPanelDrawOutput out = host.draw(ImVec2(0, 0), ImVec2(920, 560), input, look);
        ImGui::End();
        ImGui::Render();

        CHECK_MESSAGE(out.error.ok(), out.error.code << ": " << out.error.message);
        CHECK_FALSE(out.error_card);
        CHECK_MESSAGE(out.clipped_text.empty(), (out.clipped_text.empty() ? "" : out.clipped_text[0]));
        CHECK_MESSAGE(out.overlapping_text.empty(), (out.overlapping_text.empty() ? "" : out.overlapping_text[0]));
        CHECK(out.steps_used < caliper_ui::limits::kStepsMax);
    }
}

TEST_CASE("furniture: legend, class_bars, and tensor_view report hover coordinates and keys") {
    HeadlessUiContext ui;
    const caliper_ui::UiLookColors look = caliper_ui::sternbild_ui_look();

    const std::string script = R"luau(
--!strict
return {
    draw = function(_ctx: UiContext): ()
        canvas.begin("hover_stage", 500, 300)
        canvas.rect_filled(0, 0, 500, 300, theme.ground)

        local leg_hit = legend.draw(10, 10, 480, {
            { key = "alpha", label = "Alpha" },
            { key = "beta", label = "Beta" },
        })
        if leg_hit ~= nil then
            state.set("leg_hit", leg_hit)
        end

        local bar_hit = class_bars.draw(10, 44, 220, 120, { 0.1, 0.7, 0.2 }, {
            labels = { "C1", "C2", "C3" },
        })
        if bar_hit ~= nil then
            state.set("bar_hit", bar_hit)
        end

        local vertical_hit = class_bars.draw(10, 180, 220, 100, table.create(10, 0.1), {
            orientation = "vertical", index_base = 0,
        })
        if vertical_hit ~= nil then state.set("vertical_hit", vertical_hit) end

        local tv = tensor_view.draw("grid", 250, 44, 240, 220, {
            1.0, 2.0,
            0 / 0, 4.0,
        }, { width = 2, height = 2, colorbar = false, show_caption = true })
        if tv.hovered and tv.row ~= nil and tv.col ~= nil then
            state.set("tv_row", tv.row)
            state.set("tv_col", tv.col)
            state.set("tv_nan", tv.is_nan_cell)
        end

        canvas.finish()
    end,
}
)luau";

    caliper_ui::UiPanelHost host;
    host.set_piece("furn_hover", "sha256:furnhover", script);
    REQUIRE_MESSAGE(host.diagnostic().ok(), host.diagnostic().message);

    auto draw_at = [&](float mx, float my, std::uint64_t frame) {
        ImGui::GetIO().AddMousePosEvent(mx, my);
        ui.new_frame();
        ImGui::SetNextWindowPos(ImVec2(0, 0));
        ImGui::SetNextWindowSize(ImVec2(540, 340));
        ImGui::Begin("##hover_test", nullptr, ImGuiWindowFlags_NoDecoration);
        caliper_ui::UiFrameInput input;
        input.frame = frame;
        input.flush_padding = true;
        const auto out = host.draw(ImVec2(0, 0), ImVec2(540, 340), input, look);
        ImGui::End();
        ImGui::Render();
        return out;
    };

    // Settle one frame so ImGui registers the window rect for hover queries.
    draw_at(32.0f, 20.0f, 1);

    // Frame 2: hover legend item 1 ("alpha").
    const auto r1 = draw_at(32.0f, 20.0f, 2);
    REQUIRE_MESSAGE(r1.error.ok(), r1.error.message);
    bool got_alpha = false;
    for (const auto& sw : r1.state_writes) {
        if (sw.id == "leg_hit" && sw.value == "alpha") got_alpha = true;
    }
    CHECK(got_alpha);

    // Frame 3: hover class_bars row 2 ("C2").
    const auto r_bar = draw_at(80.0f, 75.0f, 3);
    REQUIRE_MESSAGE(r_bar.error.ok(), r_bar.error.message);
    int bar_hit = 0;
    for (const auto& sw : r_bar.state_writes) {
        if (sw.id == "bar_hit") bar_hit = sw.value.get<int>();
    }
    CHECK(bar_hit == 2);

    const auto vertical = draw_at(212.0f, 220.0f, 4);
    REQUIRE_MESSAGE(vertical.error.ok(), vertical.error.message);
    bool tenth_class = false;
    for (const auto& sw : vertical.state_writes)
        if (sw.id == "vertical_hit" && sw.value == 9) tenth_class = true;
    CHECK(tenth_class);

    // Frame 5: hover bottom-left cell (row=1, col=0) of tensor_view (which is NaN).
    const auto r2 = draw_at(320.0f, 200.0f, 5);
    REQUIRE_MESSAGE(r2.error.ok(), r2.error.message);
    int tv_row = -1;
    int tv_col = -1;
    bool tv_nan = false;
    for (const auto& sw : r2.state_writes) {
        if (sw.id == "tv_row") tv_row = sw.value.get<int>();
        if (sw.id == "tv_col") tv_col = sw.value.get<int>();
        if (sw.id == "tv_nan") tv_nan = sw.value.get<bool>();
    }
    CHECK(tv_row == 1);
    CHECK(tv_col == 0);
    CHECK(tv_nan);
}

TEST_CASE("furniture: strict two-argument ui.field_row overload and narrow column alignment") {
    HeadlessUiContext ui;
    const caliper_ui::UiLookColors look = caliper_ui::sternbild_ui_look();

    const std::string script = R"luau(
--!strict
return {
    draw = function(_ctx: UiContext): ()
        local _a, _ac = ui.slider("Gain", 1.5, 0.0, 4.0, { format = "%.2f" })
        ui.field_row("Gain", function(): ()
            ui.progress_bar(0.5, "")
        end)
        ui.field_row("Explicit Nil", nil, function(): ()
            ui.button("Run")
        end)
        local _lo, _hi, _rc = ui.range("Span", 0.2, 0.8, 0.0, 1.0)
    end,
}
)luau";

    const caliper_ui::UiCheckResult chk = caliper_ui::check_and_compile_ui_piece(script);
    REQUIRE_MESSAGE(chk.ok(), chk.diagnostic.code << ": " << chk.diagnostic.message);

    caliper_ui::UiPanelHost host;
    host.set_piece("field_row_2arg", "sha256:fr2arg", script);
    REQUIRE_MESSAGE(host.diagnostic().ok(), host.diagnostic().message);

    // 1. Below 212 * text_scale (180px), 2-arg ui.field_row aligns track left edge with stacked sliders.
    {
        ui.new_frame();
        ImGui::SetNextWindowPos(ImVec2(0, 0));
        ImGui::SetNextWindowSize(ImVec2(180, 260));
        ImGui::Begin("##narrow_align", nullptr, ImGuiWindowFlags_NoDecoration);
        caliper_ui::UiFrameInput input;
        input.frame = 1;
        input.flush_padding = true;
        const auto out = host.draw(ImVec2(0, 0), ImVec2(180, 260), input, look);
        ImGui::End();
        ImGui::Render();

        REQUIRE_MESSAGE(out.error.ok(), out.error.message);
        const caliper_ui::UiWidgetRect* w_slider = nullptr;
        const caliper_ui::UiWidgetRect* w_prog = nullptr;
        const caliper_ui::UiWidgetRect* w_range = nullptr;
        for (const auto& w : out.widgets) {
            if (w.kind == "slider") w_slider = &w;
            else if (w.kind == "progress_bar") w_prog = &w;
            else if (w.kind == "range") w_range = &w;
        }
        REQUIRE(w_slider != nullptr);
        REQUIRE(w_prog != nullptr);
        REQUIRE(w_range != nullptr);
        CHECK(w_prog->rect[0] == doctest::Approx(w_slider->rect[0]).epsilon(0.5));
        CHECK(w_range->rect[0] == doctest::Approx(w_slider->rect[0]).epsilon(0.5));
    }

    // 2. Narrow collapse (<= 64px and < 8px): zero overflow past panel width and range handles stay clamped.
    for (float narrow_w : {60.0f, 6.0f}) {
        CAPTURE(narrow_w);
        ui.new_frame();
        ImGui::SetNextWindowPos(ImVec2(0, 0));
        ImGui::SetNextWindowSize(ImVec2(narrow_w, 260));
        ImGui::Begin("##narrow_collapse", nullptr, ImGuiWindowFlags_NoDecoration);
        caliper_ui::UiFrameInput input;
        input.frame = 2;
        input.flush_padding = true;
        const auto out = host.draw(ImVec2(0, 0), ImVec2(narrow_w, 260), input, look);
        ImGui::End();
        ImGui::Render();

        REQUIRE_MESSAGE(out.error.ok(), out.error.message);
        for (const auto& w : out.widgets) {
            CAPTURE(w.kind);
            if (w.kind == "slider" || w.kind == "range" || w.kind == "progress_bar" || w.kind == "field_row") {
                CHECK(w.rect[0] >= -0.5f);
                CHECK(w.rect[0] + w.rect[2] <= narrow_w + 1.0f);
            }
        }
    }
}

TEST_CASE("furniture: labeled slider and range preserve item_deactivated_after_edit and Ctrl-click format") {
    HeadlessUiContext ui;
    const caliper_ui::UiLookColors look = caliper_ui::sternbild_ui_look();

    const std::string script = R"luau(
--!strict
return {
    draw = function(_ctx: UiContext): ()
        local s = state_typed.number("s", 1.5, 0.0, 4.0)
        local ns, sc = ui.slider("Gain", s, 0.0, 4.0, { format = "%.2f" })
        local s_done = ui.item_deactivated_after_edit()
        local s_hov = ui.item_hovered()
        if sc then state.set("s", ns) end
        if s_done then state.set("s_done", true) end
        if s_hov then state.set("s_hov", true) end

        local lo = state_typed.number("lo", 0.2, 0.0, 1.0)
        local hi = state_typed.number("hi", 0.8, 0.0, 1.0)
        local nlo, nhi, rc = ui.range("Window", lo, hi, 0.0, 1.0, { format = "%.2f" })
        local r_done = ui.item_deactivated_after_edit()
        if rc then
            state.set("lo", nlo)
            state.set("hi", nhi)
        end
        if r_done then state.set("r_done", true) end

        ui.button("After")
        if ui.item_deactivated_after_edit() then
            state.set("btn_leak", true)
        end
    end,
}
)luau";

    caliper_ui::UiPanelHost host;
    host.set_piece("deact_test", "sha256:deact", script);
    REQUIRE_MESSAGE(host.diagnostic().ok(), host.diagnostic().message);

    double cur_s = 1.5;
    double cur_lo = 0.2;
    double cur_hi = 0.8;
    std::uint64_t frame_num = 1;

    auto run_frame = [&](float mx, float my, bool down, bool ctrl = false) {
        ImGuiIO& io = ImGui::GetIO();
        io.AddKeyEvent(io.ConfigMacOSXBehaviors ? ImGuiMod_Super : ImGuiMod_Ctrl, ctrl);
        io.AddMousePosEvent(mx, my);
        io.AddMouseButtonEvent(0, down);
        ui.new_frame();
        ImGui::SetNextWindowPos(ImVec2(0, 0));
        ImGui::SetNextWindowSize(ImVec2(480, 260));
        ImGui::Begin("##deact_win", nullptr, ImGuiWindowFlags_NoDecoration);
        caliper_ui::UiFrameInput input;
        input.frame = frame_num++;
        input.flush_padding = true;
        input.states = {{"s", cur_s}, {"lo", cur_lo}, {"hi", cur_hi}};
        const auto out = host.draw(ImVec2(0, 0), ImVec2(480, 260), input, look);
        ImGui::End();
        ImGui::Render();
        REQUIRE_MESSAGE(out.error.ok(), out.error.message);
        for (const auto& sw : out.state_writes) {
            if (sw.id == "s") cur_s = sw.value.get<double>();
            else if (sw.id == "lo") cur_lo = sw.value.get<double>();
            else if (sw.id == "hi") cur_hi = sw.value.get<double>();
        }
        return out;
    };

    auto has_flag = [](const caliper_ui::UiPanelDrawOutput& out, const char* id) {
        for (const auto& sw : out.state_writes) {
            if (sw.id == id && sw.value == true)
                return true;
        }
        return false;
    };

    // Frame 1: locate track rects.
    const auto f1 = run_frame(0.0f, 0.0f, false);
    const caliper_ui::UiWidgetRect* w_slider = nullptr;
    const caliper_ui::UiWidgetRect* w_range = nullptr;
    for (const auto& w : f1.widgets) {
        if (w.kind == "slider") w_slider = &w;
        else if (w.kind == "range") w_range = &w;
    }
    REQUIRE(w_slider != nullptr);
    REQUIRE(w_range != nullptr);

    const float sx0 = w_slider->rect[0] + w_slider->rect[2] * 0.30f;
    const float sx1 = w_slider->rect[0] + w_slider->rect[2] * 0.75f;
    const float sy = w_slider->rect[1] + w_slider->rect[3] * 0.5f;

    // Hover, press, drag, then release labeled ui.slider.
    run_frame(sx0, sy, false);
    const auto s_press = run_frame(sx0, sy, true);
    CHECK(has_flag(s_press, "s_hov"));
    run_frame(sx1, sy, true);
    const auto s_rel = run_frame(sx1, sy, false);
    CHECK(has_flag(s_rel, "s_done"));
    CHECK_FALSE(has_flag(s_rel, "btn_leak"));

    // Hover, press, drag, then release labeled ui.range.
    const float rx0 = w_range->rect[0] + w_range->rect[2] * 0.20f;
    const float rx1 = w_range->rect[0] + w_range->rect[2] * 0.40f;
    const float ry = w_range->rect[1] + w_range->rect[3] * 0.5f;
    run_frame(rx0, ry, false);
    run_frame(rx0, ry, true);
    run_frame(rx1, ry, true);
    const auto r_rel = run_frame(rx1, ry, false);
    CHECK(has_flag(r_rel, "r_done"));
    CHECK_FALSE(has_flag(r_rel, "btn_leak"));

    // Ctrl-click on labeled slider opens TempInput with formatted initial text (not empty).
    cur_s = 1.5;
    run_frame(sx0, sy, false, true);
    run_frame(sx0, sy, true, true);
    {
        caliper_ui::UiPieceContextScope piece(host);
        ImGuiContext* g = ImGui::GetCurrentContext();
        REQUIRE(g != nullptr);
        const ImGuiInputTextState* its = ImGui::GetInputTextState(g->ActiveId);
        REQUIRE(its != nullptr);
        CHECK(std::string(its->TextA.Data) == "1.50");
    }
    run_frame(sx0, sy, false, false);
}

TEST_CASE("furniture: narrow empty colorbar, truncated finite tensor_view, extreme spans, and non-finite shapes") {
    HeadlessUiContext ui;
    const caliper_ui::UiLookColors look = caliper_ui::sternbild_ui_look();

    const std::string script = R"luau(
--!strict
return {
    draw = function(_ctx: UiContext): ()
        canvas.begin("edge_stage", 560, 420)
        canvas.rect_filled(0, 0, 560, 420, theme.ground)

        -- 1. Narrow empty colorbars (ih < 8 and iw < 10) must never throw math.clamp errors.
        colorbar.draw(8, 8, 80, 6, "viridis", 0, 1, { orientation = "horizontal", empty = true })
        colorbar.draw(96, 8, 6, 80, "viridis", 0, 1, { orientation = "vertical", empty = true })
        colorbar.draw(110, 8, 3, 3, "viridis", 0, 1, { orientation = "horizontal", empty = true })

        -- 2. Extreme finite spans (-1e308 .. 1e308) must not overflow span = hi - lo.
        axis.draw_x(130, 32, 180, -1e308, 1e308, { label = "Extreme X" })
        axis.draw_y(160, 64, 96, -1e308, 1e308)
        colorbar.draw(180, 64, 150, 40, "viridis", -1e308, 1e308, { orientation = "horizontal" })
        colorbar.draw(340, 64, 70, 96, "viridis", -1e308, 1e308, { orientation = "vertical" })
        local ext_tv = tensor_view.draw("ext", 420, 64, 130, 96, { -1e308, 0.0, 0.0, 1e308 }, { width = 2, height = 2 })
        if ext_tv.empty or ext_tv.nan_count ~= 0 then
            error("extreme span tensor_view failed")
        end

        -- 3. Non-finite shapes must degrade to empty without reaching table.create.
        local nan = 0 / 0
        local bad1 = tensor_view.draw("bad1", 8, 180, 120, 90, { shape = { nan, 4 }, dtype = "f32", values = { 1, 2, 3, 4 } })
        local bad2 = tensor_view.draw("bad2", 8, 180, 120, 90, { shape = { math.huge, 4 }, dtype = "f32", values = { 1, 2, 3, 4 } })
        local bad3 = tensor_view.draw("bad3", 8, 180, 120, 90, { shape = { nan, 4, 4 }, dtype = "f32", values = { 1, 2, 3, 4 } })
        local bad4 = tensor_view.draw("bad4", 8, 180, 120, 90, { shape = { nan }, dtype = "f32", values = { 1, 2, 3, 4 } })
        if not bad1.empty or not bad2.empty or not bad3.empty or not bad4.empty then
            error("non-finite shape did not degrade to empty")
        end

        -- 4. Truncated finite tensor (gw * gh > #vals) must have nan_count == 0 and truncated == true.
        local partial_vals: { number } = {}
        for i = 1, 20 do
            table.insert(partial_vals, i * 0.1)
        end
        local trunc_tv = tensor_view.draw("trunc", 150, 180, 260, 220, {
            shape = { 6, 6 },
            dtype = "f32",
            values = partial_vals,
            truncated = true,
        }, { colorbar = true, show_caption = true, title = "Truncated Finite" })
        if trunc_tv.empty or not trunc_tv.truncated or trunc_tv.nan_count ~= 0 then
            error("truncated finite tensor misreported nan_count=" .. tostring(trunc_tv.nan_count))
        end
        if trunc_tv.hovered then
            state.set("trunc_row", trunc_tv.row or -1)
            state.set("trunc_col", trunc_tv.col or -1)
            state.set("trunc_is_nan", trunc_tv.is_nan_cell)
            state.set("trunc_has_val", trunc_tv.value ~= nil)
        end

        canvas.finish()
    end,
}
)luau";

    caliper_ui::UiPanelHost host;
    host.set_piece("edge_cases", "sha256:edges", script);
    REQUIRE_MESSAGE(host.diagnostic().ok(), host.diagnostic().message);

    auto draw_at = [&](float mx, float my, std::uint64_t frame) {
        ImGui::GetIO().AddMousePosEvent(mx, my);
        ui.new_frame();
        ImGui::SetNextWindowPos(ImVec2(0, 0));
        ImGui::SetNextWindowSize(ImVec2(600, 460));
        ImGui::Begin("##edge_win", nullptr, ImGuiWindowFlags_NoDecoration);
        caliper_ui::UiFrameInput input;
        input.frame = frame;
        input.flush_padding = true;
        const auto out = host.draw(ImVec2(0, 0), ImVec2(600, 460), input, look);
        ImGui::End();
        ImGui::Render();
        return out;
    };

    const auto r1 = draw_at(0.0f, 0.0f, 1);
    REQUIRE_MESSAGE(r1.error.ok(), r1.error.code << ": " << r1.error.message);
    CHECK_FALSE(r1.error_card);

    // Hover bottom-right truncated cell (row 5, col 5 -> index 36 > 20) of trunc_tv.
    const auto r2 = draw_at(310.0f, 360.0f, 2);
    REQUIRE_MESSAGE(r2.error.ok(), r2.error.code << ": " << r2.error.message);
    int trunc_row = -1;
    int trunc_col = -1;
    bool trunc_is_nan = true;
    bool trunc_has_val = true;
    for (const auto& sw : r2.state_writes) {
        if (sw.id == "trunc_row") trunc_row = sw.value.get<int>();
        else if (sw.id == "trunc_col") trunc_col = sw.value.get<int>();
        else if (sw.id == "trunc_is_nan") trunc_is_nan = sw.value.get<bool>();
        else if (sw.id == "trunc_has_val") trunc_has_val = sw.value.get<bool>();
    }
    CHECK(trunc_row >= 4);
    CHECK(trunc_col >= 4);
    CHECK_FALSE(trunc_is_nan);
    CHECK_FALSE(trunc_has_val);
}
