#include <doctest/doctest.h>

#include "caliper_codes.gen.h"
#include "ui_piece/ui_imgui.h"
#include "ui_piece/ui_limits.h"
#include "ui_piece/ui_vm.h"

#include <imgui.h>
#include <imgui_internal.h>
#include <implot.h>
#include <implot_internal.h>

#include <cmath>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace {

struct RecordedCall {
    std::string kind;
    std::string label;
    bool muted = false;
    bool mono = false;
    double value = 0.0;
    bool bool_value = false;
    std::vector<double> xs;
    std::vector<double> ys;
    caliper_ui::UiPlotOptions plot_opts;
};

class RecordingBackend final : public caliper_ui::UiBackend {
public:
    bool next_button_click = false;
    bool next_slider_changed = false;
    double next_slider_value = 0.0;
    bool next_checkbox_changed = false;
    bool next_checkbox_value = false;

    std::vector<RecordedCall> calls;

    void text(std::string_view content, bool muted, bool mono) override {
        RecordedCall c;
        c.kind = "text";
        c.label = std::string(content);
        c.muted = muted;
        c.mono = mono;
        calls.push_back(std::move(c));
    }

    bool button(std::string_view label, float width, float height) override {
        RecordedCall c;
        c.kind = "button";
        c.label = std::string(label);
        c.xs = {width, height};
        calls.push_back(std::move(c));
        return next_button_click;
    }

    std::pair<double, bool> slider(
        std::string_view label,
        double value,
        double min_v,
        double max_v) override {
        RecordedCall c;
        c.kind = "slider";
        c.label = std::string(label);
        c.value = value;
        c.xs = {min_v, max_v};
        calls.push_back(std::move(c));
        if (next_slider_changed)
            return {next_slider_value, true};
        return {value, false};
    }

    std::pair<bool, bool> checkbox(std::string_view label, bool value) override {
        RecordedCall c;
        c.kind = "checkbox";
        c.label = std::string(label);
        c.bool_value = value;
        calls.push_back(std::move(c));
        if (next_checkbox_changed)
            return {next_checkbox_value, true};
        return {value, false};
    }

    bool plot_begin(std::string_view title, const caliper_ui::UiPlotOptions& opts) override {
        RecordedCall c;
        c.kind = "plot_begin";
        c.label = std::string(title);
        c.plot_opts = opts;
        calls.push_back(std::move(c));
        return true;
    }

    void plot_line(
        std::string_view label,
        const double* xs,
        const double* ys,
        std::size_t count) override {
        RecordedCall c;
        c.kind = "plot_line";
        c.label = std::string(label);
        if (xs && count > 0)
            c.xs.assign(xs, xs + count);
        if (ys && count > 0)
            c.ys.assign(ys, ys + count);
        calls.push_back(std::move(c));
    }

    void plot_finish() override {
        RecordedCall c;
        c.kind = "plot_finish";
        calls.push_back(std::move(c));
    }
};

struct HeadlessImGui {
    ImGuiContext* imgui = nullptr;
    ImPlotContext* implot = nullptr;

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

        unsigned char* pixels = nullptr;
        int w = 0;
        int h = 0;
        io.Fonts->GetTexDataAsRGBA32(&pixels, &w, &h);
        io.Fonts->SetTexID(static_cast<ImTextureID>(1));
    }

    ~HeadlessImGui() {
        if (ImGui::GetCurrentContext() && ImGui::GetCurrentContext()->WithinFrameScope)
            ImGui::EndFrame();
        ImPlot::DestroyContext(implot);
        ImGui::DestroyContext(imgui);
    }

    void new_frame() { ImGui::NewFrame(); }

    void end_frame() {
        ImGui::EndFrame();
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

}  // namespace

TEST_CASE("ui_piece: valid strict script exercises all widgets, plots, state, params, and series") {
    const std::string source = R"luau(
--!strict
local draw_count: number = 0

return {
    draw = function(ctx: UiContext): ()
        draw_count += 1
        ui.text(string.format("frame=%d draws=%d", ctx.frame, draw_count))
        ui.text_muted(ctx.viewer_only and "viewer" or "interactive")
        local step_val = ctx.step or 0
        ui.text_mono(string.format("step=%d", step_val))

        local gain_param = params.get("gain") or 1.0
        local raw_alpha = state.get("alpha")
        local alpha: number = if type(raw_alpha) == "number" then raw_alpha else gain_param
        local next_alpha, alpha_changed = ui.slider("Alpha", alpha, 0.0, 2.0)
        if alpha_changed then
            state.set("alpha", next_alpha)
        end

        local raw_flag = state.get("enabled")
        local enabled: boolean = if type(raw_flag) == "boolean" then raw_flag else false
        local next_flag, flag_changed = ui.checkbox("Enabled", enabled)
        if flag_changed then
            state.set("enabled", next_flag)
        end

        if ui.button("Apply", 120, 24) then
            local updated = state.get("alpha")
            state.set("applied_alpha", if type(updated) == "number" then updated else alpha)
        end

        -- Standalone 1-array plot.line (auto-wrapped in plot_begin/plot_finish)
        plot.line("AutoLine", { 1.0, 2.0, 3.0 })

        -- Explicit plot.begin / plot.line (2-array) / plot.finish using sources.series
        local s = sources.series("signal")
        if s and plot.begin("Signal", { height = 200, x_label = "step", y_label = "val" }) then
            plot.line("series_a", s.x, s.y)
            plot.finish()
        end
    end,
}
)luau";

    const caliper_ui::UiCheckResult checked = caliper_ui::check_and_compile_ui_piece(source);
    CHECK_MESSAGE(checked.ok(), checked.diagnostic.code << ": " << checked.diagnostic.message);
    CHECK_FALSE(checked.bytecode.empty());

    caliper_ui::UiVm vm;
    REQUIRE(vm.load(source));
    CHECK(vm.ready());
    CHECK(vm.current_memory_bytes() > 0);

    RecordingBackend backend;
    backend.next_slider_changed = true;
    backend.next_slider_value = 0.75;
    backend.next_checkbox_changed = true;
    backend.next_checkbox_value = true;
    backend.next_button_click = true;

    caliper_ui::UiFrameInput input;
    input.width = 480.0f;
    input.height = 360.0f;
    input.dt = 1.0f / 60.0f;
    input.frame = 7;
    input.step = 42;
    input.viewer_only = false;
    input.params["gain"] = 0.25;
    input.states = nlohmann::json::object({{"enabled", false}});
    input.series["signal"] = caliper_ui::UiSeriesData{{10.0, 20.0}, {0.5, 1.5}};

    const caliper_ui::UiFrameResult res = vm.frame(input, backend);
    REQUIRE_MESSAGE(res.ok(), res.error.code << ": " << res.error.message);
    CHECK(res.steps_used > 0);
    CHECK(res.widgets_drawn == 8);
    CHECK(res.plot_points_drawn == 5);

    // Three state writes: alpha -> 0.75, enabled -> true, applied_alpha -> 0.75 (in-frame read-back).
    REQUIRE(res.state_writes.size() == 3);
    CHECK(res.state_writes[0].id == "alpha");
    CHECK(res.state_writes[0].value.get<double>() == doctest::Approx(0.75));
    CHECK(res.state_writes[1].id == "enabled");
    CHECK(res.state_writes[1].value.get<bool>() == true);
    CHECK(res.state_writes[2].id == "applied_alpha");
    CHECK(res.state_writes[2].value.get<double>() == doctest::Approx(0.75));

    // Verify backend call sequence including auto-wrapped plot.line and explicit plot.begin/finish.
    REQUIRE(backend.calls.size() == 12);
    CHECK(backend.calls[0].kind == "text");
    CHECK(backend.calls[0].label == "frame=7 draws=1");
    CHECK_FALSE(backend.calls[0].muted);
    CHECK_FALSE(backend.calls[0].mono);

    CHECK(backend.calls[1].kind == "text");
    CHECK(backend.calls[1].label == "interactive");
    CHECK(backend.calls[1].muted);

    CHECK(backend.calls[2].kind == "text");
    CHECK(backend.calls[2].label == "step=42");
    CHECK(backend.calls[2].mono);

    CHECK(backend.calls[3].kind == "slider");
    CHECK(backend.calls[3].value == doctest::Approx(0.25));

    CHECK(backend.calls[4].kind == "checkbox");
    CHECK(backend.calls[4].bool_value == false);

    CHECK(backend.calls[5].kind == "button");
    CHECK(backend.calls[5].label == "Apply");

    // Standalone plot.line auto-wrapped with 0..n-1 x coordinates.
    CHECK(backend.calls[6].kind == "plot_begin");
    CHECK(backend.calls[6].label == "AutoLine");
    CHECK(backend.calls[7].kind == "plot_line");
    CHECK(backend.calls[7].xs == std::vector<double>({0.0, 1.0, 2.0}));
    CHECK(backend.calls[7].ys == std::vector<double>({1.0, 2.0, 3.0}));
    CHECK(backend.calls[8].kind == "plot_finish");

    // Explicit plot.begin / plot.line / plot.finish with series.
    CHECK(backend.calls[9].kind == "plot_begin");
    CHECK(backend.calls[9].label == "Signal");
    CHECK(backend.calls[9].plot_opts.height == doctest::Approx(200.0f));
    CHECK(backend.calls[9].plot_opts.x_label == "step");
    CHECK(backend.calls[9].plot_opts.y_label == "val");
    CHECK(backend.calls[10].kind == "plot_line");
    CHECK(backend.calls[10].xs == std::vector<double>({10.0, 20.0}));
    CHECK(backend.calls[10].ys == std::vector<double>({0.5, 1.5}));
    CHECK(backend.calls[11].kind == "plot_finish");

    // Second frame confirms module-local state persists across frames.
    backend.calls.clear();
    backend.next_slider_changed = false;
    backend.next_checkbox_changed = false;
    backend.next_button_click = false;
    input.frame = 8;
    const caliper_ui::UiFrameResult res2 = vm.frame(input, backend);
    REQUIRE(res2.ok());
    CHECK(backend.calls[0].label == "frame=8 draws=2");
}

TEST_CASE("ui_piece: static type-check refuses type errors with exact 1-based line and column") {
    SUBCASE("passing string to ui.slider numeric argument") {
        const std::string src =
            "--!strict\n"
            "return {\n"
            "    draw = function(ctx: UiContext): ()\n"
            "        local _v, _c = ui.slider(\"Gain\", \"bad\", 0, 1)\n"
            "    end,\n"
            "}\n";
        const caliper_ui::UiCheckResult res = caliper_ui::check_and_compile_ui_piece(src);
        CHECK_FALSE(res.ok());
        CHECK(res.diagnostic.code == caliper_codes::kPieceUiTypeError);
        CHECK(res.diagnostic.line == 4);
        CHECK(res.diagnostic.column == 42);
        CHECK_FALSE(res.diagnostic.message.empty());
    }

    SUBCASE("calling unknown method ui.nonexistent()") {
        const std::string src =
            "return {\n"
            "    draw = function(ctx: UiContext): ()\n"
            "        ui.nonexistent()\n"
            "    end,\n"
            "}\n";
        const caliper_ui::UiCheckResult res = caliper_ui::check_and_compile_ui_piece(src);
        CHECK_FALSE(res.ok());
        CHECK(res.diagnostic.code == caliper_codes::kPieceUiTypeError);
        CHECK(res.diagnostic.line == 3);
        CHECK(res.diagnostic.column == 9);
        CHECK_FALSE(res.diagnostic.message.empty());
    }
}

TEST_CASE("ui_piece: parse, directive, type function, require, and sandbox global isolation") {
    SUBCASE("syntax error") {
        const std::string src =
            "return {\n"
            "    draw = function(ctx: UiContext): ()\n"
            "        local x = (\n"
            "    end,\n"
            "}\n";
        const caliper_ui::UiCheckResult res = caliper_ui::check_and_compile_ui_piece(src);
        CHECK_FALSE(res.ok());
        CHECK(res.diagnostic.code == caliper_codes::kPieceUiParseError);
        CHECK(res.diagnostic.line >= 3);
    }

    SUBCASE("--!nocheck rejected") {
        const std::string src =
            "--!nocheck\n"
            "return { draw = function(ctx) end }\n";
        const caliper_ui::UiCheckResult res = caliper_ui::check_and_compile_ui_piece(src);
        CHECK_FALSE(res.ok());
        CHECK(res.diagnostic.code == caliper_codes::kPieceUiParseError);
        CHECK(res.diagnostic.line == 1);
    }

    SUBCASE("--!nonstrict rejected") {
        const std::string src =
            "--!nonstrict\n"
            "return { draw = function(ctx: UiContext): () end }\n";
        const caliper_ui::UiCheckResult res = caliper_ui::check_and_compile_ui_piece(src);
        CHECK_FALSE(res.ok());
        CHECK(res.diagnostic.code == caliper_codes::kPieceUiParseError);
        CHECK(res.diagnostic.line == 1);
    }

    SUBCASE("type function rejected") {
        const std::string src =
            "type function Evil(t)\n"
            "    return t\n"
            "end\n"
            "return { draw = function(ctx: UiContext): () end }\n";
        const caliper_ui::UiCheckResult res = caliper_ui::check_and_compile_ui_piece(src);
        CHECK_FALSE(res.ok());
        CHECK(res.diagnostic.code == caliper_codes::kPieceUiParseError);
        CHECK(res.diagnostic.line == 1);
    }

    SUBCASE("require rejected") {
        const std::string src =
            "local m = require(\"foo\")\n"
            "return { draw = function(ctx: UiContext): () local _ = m end }\n";
        const caliper_ui::UiCheckResult res = caliper_ui::check_and_compile_ui_piece(src);
        CHECK_FALSE(res.ok());
        const bool expected =
            res.diagnostic.code == caliper_codes::kPieceUiTypeError ||
            res.diagnostic.code == caliper_codes::kPieceUiParseError;
        CHECK(expected);
    }

    SUBCASE("source exceeding 64 KiB rejected") {
        std::string big(caliper_ui::limits::kSourceBytesMax + 1, ' ');
        const caliper_ui::UiCheckResult res = caliper_ui::check_and_compile_ui_piece(big);
        CHECK_FALSE(res.ok());
        CHECK(res.diagnostic.code == caliper_codes::kPieceUiParseError);
    }

    SUBCASE("forbidden globals absent at runtime and safe libs frozen") {
        const std::string src = R"luau(
return {
    draw = function(ctx: UiContext): ()
        local g: any = _G
        local forbidden = {
            "io", "os", "debug", "coroutine", "print",
            "getfenv", "setfenv", "loadstring", "gcinfo", "newproxy", "require"
        }
        for _, name in ipairs(forbidden) do
            if g[name] ~= nil then
                error("forbidden global present: " .. name)
            end
        end
        if not table.isfrozen(math) then
            error("math library is not frozen")
        end
        if not table.isfrozen(ui) then
            error("ui table is not frozen")
        end
        ui.text("sandbox ok")
    end,
}
)luau";
        caliper_ui::UiVm vm;
        REQUIRE_MESSAGE(vm.load(src), vm.diagnostic().code << ": " << vm.diagnostic().message);
        RecordingBackend backend;
        caliper_ui::UiFrameInput input;
        const caliper_ui::UiFrameResult res = vm.frame(input, backend);
        REQUIRE_MESSAGE(res.ok(), res.error.code << ": " << res.error.message);
        REQUIRE(backend.calls.size() == 1);
        CHECK(backend.calls[0].label == "sandbox ok");
    }
}

TEST_CASE("ui_piece: per-frame step budget and anti-pcall escape") {
    SUBCASE("plain infinite loop stops with program.ui_over_steps") {
        const std::string src = R"luau(
return {
    draw = function(ctx: UiContext): ()
        while true do
        end
    end,
}
)luau";
        caliper_ui::UiVm vm;
        caliper_ui::UiFrameLimits lim;
        lim.max_steps = 5000;
        lim.max_frame_ms = 5000.0;
        REQUIRE(vm.load(src, lim));

        RecordingBackend backend;
        caliper_ui::UiFrameInput input;
        const caliper_ui::UiFrameResult res = vm.frame(input, backend);
        CHECK_FALSE(res.ok());
        CHECK(res.error.code == caliper_codes::kProgramUiOverSteps);
        CHECK(res.steps_used > lim.max_steps);
    }

    SUBCASE("pcall loop cannot escape latched step limit") {
        const std::string src = R"luau(
return {
    draw = function(ctx: UiContext): ()
        while true do
            pcall(function()
                while true do
                end
            end)
        end
    end,
}
)luau";
        caliper_ui::UiVm vm;
        caliper_ui::UiFrameLimits lim;
        lim.max_steps = 5000;
        lim.max_frame_ms = 5000.0;
        REQUIRE(vm.load(src, lim));

        RecordingBackend backend;
        caliper_ui::UiFrameInput input;
        const caliper_ui::UiFrameResult res = vm.frame(input, backend);
        CHECK_FALSE(res.ok());
        CHECK(res.error.code == caliper_codes::kProgramUiOverSteps);
    }

    SUBCASE("widget cap stops with program.ui_over_limits") {
        const std::string src = R"luau(
return {
    draw = function(ctx: UiContext): ()
        for i = 1, 20 do
            ui.text("item")
        end
    end,
}
)luau";
        caliper_ui::UiVm vm;
        caliper_ui::UiFrameLimits lim;
        lim.max_widgets = 5;
        REQUIRE(vm.load(src, lim));

        RecordingBackend backend;
        caliper_ui::UiFrameInput input;
        const caliper_ui::UiFrameResult res = vm.frame(input, backend);
        CHECK_FALSE(res.ok());
        CHECK(res.error.code == caliper_codes::kProgramUiOverLimits);
    }

    SUBCASE("plot point cap and command cap stop with program.ui_over_limits") {
        const std::string plot_src = R"luau(
return {
    draw = function(ctx: UiContext): ()
        plot.line("TooMany", { 1, 2, 3, 4, 5, 6 })
    end,
}
)luau";
        caliper_ui::UiVm vm_plot;
        caliper_ui::UiFrameLimits lim_plot;
        lim_plot.max_plot_points = 4;
        REQUIRE(vm_plot.load(plot_src, lim_plot));
        RecordingBackend backend;
        caliper_ui::UiFrameInput input;
        const caliper_ui::UiFrameResult r_plot = vm_plot.frame(input, backend);
        CHECK_FALSE(r_plot.ok());
        CHECK(r_plot.error.code == caliper_codes::kProgramUiOverLimits);

        const std::string cmd_src = R"luau(
return {
    draw = function(ctx: UiContext): ()
        state.set("a", 1)
        state.set("b", 2)
        state.set("c", 3)
    end,
}
)luau";
        caliper_ui::UiVm vm_cmd;
        caliper_ui::UiFrameLimits lim_cmd;
        lim_cmd.max_commands = 2;
        REQUIRE(vm_cmd.load(cmd_src, lim_cmd));
        const caliper_ui::UiFrameResult r_cmd = vm_cmd.frame(input, backend);
        CHECK_FALSE(r_cmd.ok());
        CHECK(r_cmd.error.code == caliper_codes::kProgramUiOverLimits);
    }

    SUBCASE("wall-clock watchdog stops with program.ui_over_time") {
        const std::string src = R"luau(
return {
    draw = function(ctx: UiContext): ()
        local acc: number = 0
        while true do
            acc += 1
        end
    end,
}
)luau";
        caliper_ui::UiVm vm;
        caliper_ui::UiFrameLimits lim;
        lim.max_steps = 1000000000ULL;
        lim.max_frame_ms = 2.0;
        REQUIRE(vm.load(src, lim));

        RecordingBackend backend;
        caliper_ui::UiFrameInput input;
        const caliper_ui::UiFrameResult res = vm.frame(input, backend);
        CHECK_FALSE(res.ok());
        CHECK(res.error.code == caliper_codes::kProgramUiOverTime);
    }

    SUBCASE("missing draw export fails load with program.ui_error") {
        const std::string src = "return { not_draw = 1 }\n";
        caliper_ui::UiVm vm;
        CHECK_FALSE(vm.load(src));
        CHECK_FALSE(vm.ready());
        CHECK(vm.diagnostic().code == caliper_codes::kProgramUiError);
    }
}

TEST_CASE("ui_piece: memory cap triggers program.ui_over_memory with zero leaked bytes") {
    const std::string src = R"luau(
return {
    draw = function(ctx: UiContext): ()
        local t: { string } = {}
        while true do
            t[#t + 1] = string.rep("x", 65536)
        end
    end,
}
)luau";

    caliper_ui::UiVm vm;
    caliper_ui::UiFrameLimits lim;
    lim.max_memory_bytes = 2 * 1024 * 1024;
    lim.max_steps = 500000;
    lim.max_frame_ms = 5000.0;

    REQUIRE_MESSAGE(vm.load(src, lim), vm.diagnostic().code << ": " << vm.diagnostic().message);

    RecordingBackend backend;
    caliper_ui::UiFrameInput input;
    const caliper_ui::UiFrameResult res = vm.frame(input, backend);
    CHECK_FALSE(res.ok());
    CHECK(res.error.code == caliper_codes::kProgramUiOverMemory);
    CHECK(vm.peak_memory_bytes() <= lim.max_memory_bytes);

    // Reloading with an invalid source closes the Lua VM first without allocating a new one;
    // budgeted_alloc must account down to exactly 0 bytes.
    CHECK_FALSE(vm.load("--!nocheck\nreturn {}"));
    CHECK(vm.current_memory_bytes() == 0);
}

TEST_CASE("ui_piece: UiPanelHost recovers mid-plot fault via UiCheckpoint and draws error card") {
    HeadlessImGui ui;
    ImGuiErrorCounter errors;

    caliper_ui::UiPanelHost host;
    const caliper_ui::UiLookColors look = caliper_ui::sternbild_ui_look();

    SUBCASE("valid UI piece renders widgets and records widget rects") {
        const std::string ok_src = R"luau(
return {
    draw = function(ctx: UiContext): ()
        ui.text("Header")
        local _clicked = ui.button("Run", 100, 24)
        local _v, _c = ui.slider("Scale", 0.5, 0.0, 1.0)
        local _b, _bc = ui.checkbox("Active", true)
        if plot.begin("Loss", { height = 160 }) then
            plot.line("train", { 0.0, 1.0, 2.0 }, { 1.0, 0.5, 0.25 })
            plot.finish()
        end
    end,
}
)luau";
        host.set_piece("prog_ok", "sha256:ok", ok_src);
        CHECK(host.diagnostic().ok());

        ui.new_frame();
        ImGui::SetNextWindowPos(ImVec2(0.0f, 0.0f));
        ImGui::SetNextWindowSize(ImVec2(600.0f, 480.0f));
        ImGui::Begin("Panel Host");
        caliper_ui::UiFrameInput input;
        input.frame = 1;
        const caliper_ui::UiPanelDrawOutput out =
            host.draw(ImVec2(10.0f, 30.0f), ImVec2(580.0f, 460.0f), input, look);
        ImGui::End();
        ui.end_frame();

        CHECK_FALSE(out.error_card);
        CHECK(out.error.ok());
        CHECK(out.frames == 1);
        CHECK(out.widgets.size() == 4);
        CHECK(out.widgets[0].kind == "button");
        CHECK(out.widgets[1].kind == "slider");
        CHECK(out.widgets[2].kind == "checkbox");
        CHECK(out.widgets[3].kind == "plot");
        CHECK_MESSAGE(errors.count == 0, errors.first_message);
    }

    SUBCASE("error mid-BeginPlot unwinds ImPlot and ImGui cleanly and renders error card") {
        const std::string broken_src = R"luau(
return {
    draw = function(ctx: UiContext): ()
        if plot.begin("Broken", { height = 180 }) then
            plot.line("s", { 1.0, 2.0 })
            error("boom")
        end
    end,
}
)luau";
        host.set_piece("prog_broken", "sha256:broken", broken_src);
        REQUIRE(host.diagnostic().ok());

        ui.new_frame();
        ImGui::SetNextWindowPos(ImVec2(0.0f, 0.0f));
        ImGui::SetNextWindowSize(ImVec2(600.0f, 480.0f));
        ImGui::Begin("Panel Host");

        caliper_ui::UiFrameInput input;
        input.frame = 1;
        const caliper_ui::UiPanelDrawOutput out =
            host.draw(ImVec2(10.0f, 30.0f), ImVec2(580.0f, 460.0f), input, look);

        ImDrawList* dl = ImGui::GetWindowDrawList();
        const int vtx_count = dl ? dl->VtxBuffer.Size : 0;

        ImGui::End();
        ui.end_frame();

        CHECK(out.error_card);
        CHECK(out.error.code == caliper_codes::kProgramUiError);
        CHECK(out.error.line == 6);
        CHECK(vtx_count > 0);
        CHECK(ui.implot->CurrentPlot == nullptr);
        CHECK(ui.implot->ColorModifiers.Size == 0);
        CHECK(ui.implot->StyleModifiers.Size == 0);
        CHECK_MESSAGE(errors.count == 0, errors.first_message);

        // Next frame runs cleanly on the same ImGui and ImPlot contexts.
        ui.new_frame();
        ImGui::SetNextWindowPos(ImVec2(0.0f, 0.0f));
        ImGui::SetNextWindowSize(ImVec2(600.0f, 480.0f));
        ImGui::Begin("Next Frame");
        static const double xs[] = {0.0, 1.0};
        if (ImPlot::BeginPlot("AfterRecovery", ImVec2(300.0f, 160.0f))) {
            ImPlot::PlotLine("ok", xs, xs, 2);
            ImPlot::EndPlot();
        }
        ImGui::End();
        ui.end_frame();
        CHECK_MESSAGE(errors.count == 0, errors.first_message);
    }

    SUBCASE("refused piece renders error card without loading VM") {
        caliper_ui::UiDiagnostic refusal;
        refusal.code = caliper_codes::kProgramNeedsReview;
        refusal.message = "Foreign UI piece requires review before execution.";
        host.set_refused("prog_foreign", refusal);

        ui.new_frame();
        ImGui::SetNextWindowPos(ImVec2(0.0f, 0.0f));
        ImGui::SetNextWindowSize(ImVec2(600.0f, 480.0f));
        ImGui::Begin("Panel Host");
        caliper_ui::UiFrameInput input;
        const caliper_ui::UiPanelDrawOutput out =
            host.draw(ImVec2(10.0f, 30.0f), ImVec2(580.0f, 460.0f), input, look);
        ImDrawList* dl = ImGui::GetWindowDrawList();
        const int vtx_count = dl ? dl->VtxBuffer.Size : 0;
        ImGui::End();
        ui.end_frame();

        CHECK(out.error_card);
        CHECK(out.error.code == caliper_codes::kProgramNeedsReview);
        CHECK(vtx_count > 0);
        CHECK_MESSAGE(errors.count == 0, errors.first_message);
    }
}

TEST_CASE("ui_piece: v1 layout and controls render cleanly and reject unsafe slider formats") {
    HeadlessImGui ui;
    ImGuiErrorCounter errors;

    caliper_ui::UiPanelHost host;
    const caliper_ui::UiLookColors look = caliper_ui::sternbild_ui_look();

    SUBCASE("all layout helpers and interactive controls render with recorded widget rects") {
        const std::string src = R"luau(
--!strict
return {
    draw = function(ctx: UiContext): ()
        local aw, ah = ui.avail_size()
        ui.text_muted(string.format("avail=%.0fx%.0f", aw, ah))

        ui.row(function(): ()
            local _sb = ui.small_button("Step")
            local _t, _tc = ui.toggle("Live", true)
            ui.tooltip("Toggle live updates")
        end)

        ui.text("Left")
        ui.same_line(0, 8)
        ui.text_muted("Right")
        ui.separator()
        ui.spacing()
        ui.dummy(12, 4)

        ui.column(function(): ()
            ui.text("In column")
        end)
        ui.group(function(): ()
            ui.text("In group")
        end)
        ui.indent(12, function(): ()
            ui.text_muted("Indented")
        end)

        local _sl, _slc = ui.slider("LogScale", 1.0, 0.1, 100.0, { logarithmic = true, format = "%.2f" })
        local _si, _sic = ui.slider_int("Buckets", 16, 4, 64)
        local _lo, _hi, _rc = ui.range("Window", 0.2, 0.8, 0.0, 1.0, { format = "%.2f" })
        local _txt, _txc = ui.input_text("Filter", "alpha", { hint = "filter", max_length = 64 })
        local _cb, _cbc = ui.combo("Mode", 1, { "Linear", "Log", "Sqrt" })
        local _sg, _sgc = ui.segmented("Split", 2, { "Train", "Val", "Test" })
        ui.progress_bar(0.65, "65%")

        local tab_idx, _tabc = ui.tabs("QuickTabs", { "Summary", "Detail" }, 1)
        if tab_idx < 1 or tab_idx > 2 then
            error("unexpected tab index")
        end

        if ui.begin_tab_bar("ManualTabs") then
            if ui.begin_tab_item("First") then
                ui.text("Tab one")
                ui.end_tab_item()
            end
            if ui.begin_tab_item("Second") then
                ui.text("Tab two")
                ui.end_tab_item()
            end
            ui.end_tab_bar()
        end

        if ui.collapsing_header("Metrics Table", true) then
            if ui.begin_table("Metrics", 2, { borders = true, row_bg = true, resizable = true, scroll_y = true, height = 64 }) then
                ui.table_setup_column("Name", 120)
                ui.table_setup_column("Value")
                ui.table_headers_row()
                ui.table_next_row()
                if ui.table_next_column() then
                    local _sel = ui.selectable("loss", true)
                end
                if ui.table_next_column() then
                    ui.text_mono("0.125")
                end
                ui.end_table()
            end
        end

        ui.scroll("LogScroll", 260, 48, function(): ()
            ui.text_muted("Scrollable row")
        end)
    end,
}
)luau";

        host.set_piece("prog_controls", "sha256:controls", src);
        REQUIRE_MESSAGE(host.diagnostic().ok(), host.diagnostic().code << ": " << host.diagnostic().message);

        ui.new_frame();
        ImGui::SetNextWindowPos(ImVec2(0.0f, 0.0f));
        ImGui::SetNextWindowSize(ImVec2(900.0f, 620.0f));
        ImGui::Begin("Panel Host");
        caliper_ui::UiFrameInput input;
        input.frame = 1;
        const caliper_ui::UiPanelDrawOutput out =
            host.draw(ImVec2(10.0f, 30.0f), ImVec2(890.0f, 610.0f), input, look);
        ImGui::End();
        ImGui::Render();

        CHECK_FALSE(out.error_card);
        CHECK_MESSAGE(out.error.ok(), out.error.code << ": " << out.error.message);
        CHECK_MESSAGE(errors.count == 0, errors.first_message);

        const ImDrawData* dd = ImGui::GetDrawData();
        REQUIRE(dd != nullptr);
        CHECK(dd->TotalVtxCount > 0);

        int body_vtx_count = 0;
        for (int i = 0; i < dd->CmdLists.Size; ++i) {
            const ImDrawList* dl = dd->CmdLists[i];
            if (dl && dl->_OwnerName &&
                std::string_view(dl->_OwnerName).find("##ui_piece_body") != std::string_view::npos) {
                body_vtx_count += dl->VtxBuffer.Size;
            }
        }
        CHECK(body_vtx_count > 0);

        auto has_widget = [&](std::string_view kind) -> bool {
            for (const auto& w : out.widgets) {
                if (w.kind == kind && w.rect[2] > 0.0f && w.rect[3] > 0.0f)
                    return true;
            }
            return false;
        };
        CHECK(has_widget("toggle"));
        CHECK(has_widget("slider_int"));
        CHECK(has_widget("range"));
        CHECK(has_widget("input_text"));
        CHECK(has_widget("combo"));
        CHECK(has_widget("segmented"));
        CHECK(has_widget("tabs"));
    }

    SUBCASE("unsafe slider format strings fail cleanly at runtime with program.ui_error") {
        const char* kBadFormats[] = {"%s", "%n"};
        for (const char* fmt : kBadFormats) {
            const std::string src =
                "--!strict\n"
                "return {\n"
                "    draw = function(ctx: UiContext): ()\n"
                "        local _v, _c = ui.slider(\"Bad\", 0.5, 0.0, 1.0, { format = \"" +
                std::string(fmt) +
                "\" })\n"
                "    end,\n"
                "}\n";
            host.set_piece(std::string("prog_bad_fmt_") + fmt, std::string("sha256:bad_fmt_") + fmt, src);
            REQUIRE_MESSAGE(host.diagnostic().ok(), host.diagnostic().code << ": " << host.diagnostic().message);

            ui.new_frame();
            ImGui::SetNextWindowPos(ImVec2(0.0f, 0.0f));
            ImGui::SetNextWindowSize(ImVec2(600.0f, 480.0f));
            ImGui::Begin("Panel Host");
            caliper_ui::UiFrameInput input;
            input.frame = 1;
            const caliper_ui::UiPanelDrawOutput out =
                host.draw(ImVec2(10.0f, 30.0f), ImVec2(580.0f, 460.0f), input, look);
            ImGui::End();
            ui.end_frame();

            CHECK(out.error_card);
            CHECK(out.error.code == caliper_codes::kProgramUiError);
            CHECK_MESSAGE(errors.count == 0, errors.first_message);
        }
    }
}

TEST_CASE("ui_piece: ImPlot series, clipped 2-D canvas, and theme tokens and colormaps") {
    HeadlessImGui ui;
    ImGuiErrorCounter errors;

    caliper_ui::UiPanelHost host;
    const caliper_ui::UiLookColors look = caliper_ui::sternbild_ui_look();

    SUBCASE("all ImPlot series, clipped canvas primitives, and theme tokens/colormaps succeed") {
        const std::string src = R"luau(
--!strict
return {
    draw = function(ctx: UiContext): ()
        -- Verify all 17 theme color tokens and all 7 theme metric tokens.
        local color_tokens: { number } = {
            theme.ground,
            theme.deep,
            theme.plate,
            theme.plate_hover,
            theme.rule,
            theme.rule_faint,
            theme.text,
            theme.secondary,
            theme.faint,
            theme.accent,
            theme.line,
            theme.flat_point,
            theme.warning,
            theme.status_error,
            theme.error_text,
            theme.status_run,
            theme.status_wait,
        }
        for i = 1, #color_tokens do
            if color_tokens[i] == 0 then
                error("zero theme color token at index " .. tostring(i))
            end
        end

        local metric_tokens: { number } = {
            theme.ui_size,
            theme.small_size,
            theme.mono_size,
            theme.text_scale,
            theme.row_height,
            theme.pad,
            theme.gap,
        }
        for i = 1, #metric_tokens do
            if metric_tokens[i] <= 0 then
                error("non-positive theme metric token at index " .. tostring(i))
            end
        end

        local rgba_alpha = theme.rgba(64, 128, 192, 200)
        local rgba_opaque = theme.rgba(64, 128, 192)
        local faded = theme.with_alpha(theme.accent, 128)
        if rgba_alpha == 0 or rgba_opaque == 0 or faded == 0 or faded == theme.accent then
            error("unexpected theme color helper result")
        end

        local colormaps: { string } = {
            "viridis", "magma", "rdbu", "greys",
            "cividis", "inferno", "plasma", "turbo",
            "twilight", "coolwarm", "batlow", "vik",
            "roma", "oslo", "lajolla", "berlin",
        }
        for i = 1, #colormaps do
            local c0 = theme.colormap(colormaps[i], 0.0)
            local c1 = theme.colormap(colormaps[i], 0.5)
            local c2 = theme.colormap(colormaps[i], 1.0)
            if c0 == 0 or c1 == 0 or c2 == 0 then
                error("zero colormap sample for " .. colormaps[i])
            end
        end

        local xs: { number } = { 0.0, 1.0, 2.0, 3.0 }
        local ys: { number } = { 1.0, 2.2, 1.4, 2.8 }
        local ys_lo: { number } = { 0.6, 1.6, 1.0, 2.2 }
        local ys_hi: { number } = { 1.4, 2.8, 1.8, 3.4 }
        local bars1: { number } = { 0.5, 1.2, 0.9, 1.6 }
        local vcuts: { number } = { 1.0, 2.5 }

        if plot.begin("FullPlot", {
            height = 200,
            x_label = "x",
            y_label = "y",
            x_min = -0.5,
            x_max = 3.5,
            y_min = 0.0,
            y_max = 4.0,
            legend = true,
        }) then
            plot.line("line", xs, ys, { color = theme.accent, line_weight = 2.0 })
            plot.scatter("pts", xs, ys, { color = theme.warning, marker = "circle", marker_size = 4.0 })
            plot.bars("bars1", bars1, { color = theme.status_run, bar_size = 0.5 })
            plot.bars("bars2", xs, bars1, { color = theme.status_wait, bar_size = 0.3 })
            plot.shaded("shade_ref", xs, ys, 0.0, { fill_color = theme.accent, fill_alpha = 0.2 })
            plot.shaded("shade_band", xs, ys_lo, ys_hi, { fill_color = theme.status_run, fill_alpha = 0.25 })
            plot.vline("vcuts", vcuts, { color = theme.rule })
            plot.hline("href", 1.5, { color = theme.secondary })
            local _hov = plot.hovered()
            local _mx, _my = plot.mouse_pos()
            plot.finish()
        end

        local rect = canvas.reserve("pad", 180, 90)
        canvas.rect_filled(rect.x, rect.y, rect.w, rect.h, theme.deep)
        canvas.rect(rect.x, rect.y, rect.w, rect.h, theme.rule, 1.0)
        canvas.line(rect.x + 4, rect.y + 4, rect.x + rect.w - 4, rect.y + rect.h - 4, theme.accent, 1.5)
        canvas.circle(rect.x + 45, rect.y + 45, 18, theme.warning, 1.5)
        canvas.circle_filled(rect.x + 120, rect.y + 45, 14, theme.with_alpha(theme.status_run, 192))

        local poly_pairs: { { number } } = {
            { rect.x + 10, rect.y + 70 },
            { rect.x + 50, rect.y + 20 },
            { rect.x + 90, rect.y + 75 },
        }
        canvas.polyline(poly_pairs, theme.line, true, 1.5)

        local poly_flat: { number } = {
            rect.x + 95, rect.y + 20,
            rect.x + 140, rect.y + 65,
            rect.x + 170, rect.y + 25,
        }
        canvas.polyline(poly_flat, theme.colormap("viridis", 0.7), false, 1.2)

        canvas.text(rect.x + 6, rect.y + 6, "clipped", theme.text, false)
        canvas.text(rect.x + 6, rect.y + 24, "mono", theme.secondary, true)

        -- Submit geometry far outside panel bounds to verify strict clip rect clamping.
        canvas.rect_filled(-500, -500, 5500, 5500, rgba_alpha)
        canvas.line(-500, -500, 5000, 5000, theme.status_error, 2.0)
        canvas.circle_filled(5000, 5000, 200, theme.warning)
    end,
}
)luau";

        const ImVec2 content_min(20.0f, 40.0f);
        const ImVec2 content_max(760.0f, 560.0f);

        host.set_piece("prog_graphics", "sha256:graphics", src);
        REQUIRE_MESSAGE(host.diagnostic().ok(), host.diagnostic().code << ": " << host.diagnostic().message);

        ui.new_frame();
        ImGui::SetNextWindowPos(ImVec2(0.0f, 0.0f));
        ImGui::SetNextWindowSize(ImVec2(820.0f, 600.0f));
        ImGui::Begin("Panel Host");
        caliper_ui::UiFrameInput input;
        input.frame = 1;
        const caliper_ui::UiPanelDrawOutput out = host.draw(content_min, content_max, input, look);
        ImGui::End();
        ImGui::Render();

        CHECK_FALSE(out.error_card);
        CHECK_MESSAGE(out.error.ok(), out.error.code << ": " << out.error.message);
        CHECK(out.plot_points_drawn > 0);
        CHECK(out.canvas_primitives_drawn >= 12);
        CHECK_MESSAGE(errors.count == 0, errors.first_message);

        const ImDrawData* dd = ImGui::GetDrawData();
        REQUIRE(dd != nullptr);
        int body_lists = 0;
        int checked_cmds = 0;
        for (int i = 0; i < dd->CmdLists.Size; ++i) {
            const ImDrawList* dl = dd->CmdLists[i];
            if (!dl || !dl->_OwnerName ||
                std::string_view(dl->_OwnerName).find("##ui_piece_body") == std::string_view::npos) {
                continue;
            }
            ++body_lists;
            CHECK(dl->VtxBuffer.Size > 0);
            for (int ci = 0; ci < dl->CmdBuffer.Size; ++ci) {
                const ImDrawCmd& cmd = dl->CmdBuffer[ci];
                if (cmd.ElemCount == 0)
                    continue;
                ++checked_cmds;
                CHECK(cmd.ClipRect.x >= content_min.x - 1e-3f);
                CHECK(cmd.ClipRect.y >= content_min.y - 1e-3f);
                CHECK(cmd.ClipRect.z <= content_max.x + 1e-3f);
                CHECK(cmd.ClipRect.w <= content_max.y + 1e-3f);
            }
        }
        CHECK(body_lists > 0);
        CHECK(checked_cmds > 0);
    }

    SUBCASE("mutating readonly theme triggers program.ui_error") {
        const std::string src = R"luau(
--!strict
return {
    draw = function(ctx: UiContext): ()
        theme.accent = 0
    end,
}
)luau";
        host.set_piece("prog_theme_mut", "sha256:theme_mut", src);
        REQUIRE_MESSAGE(host.diagnostic().ok(), host.diagnostic().code << ": " << host.diagnostic().message);

        ui.new_frame();
        ImGui::SetNextWindowPos(ImVec2(0.0f, 0.0f));
        ImGui::SetNextWindowSize(ImVec2(600.0f, 480.0f));
        ImGui::Begin("Panel Host");
        caliper_ui::UiFrameInput input;
        const caliper_ui::UiPanelDrawOutput out =
            host.draw(ImVec2(10.0f, 30.0f), ImVec2(580.0f, 460.0f), input, look);
        ImGui::End();
        ui.end_frame();

        CHECK(out.error_card);
        CHECK(out.error.code == caliper_codes::kProgramUiError);
        CHECK_MESSAGE(errors.count == 0, errors.first_message);
    }

    SUBCASE("unknown colormap triggers program.ui_error") {
        const std::string src = R"luau(
--!strict
return {
    draw = function(ctx: UiContext): ()
        local _c = theme.colormap("rainbow", 0.5)
    end,
}
)luau";
        host.set_piece("prog_bad_cmap", "sha256:bad_cmap", src);
        REQUIRE_MESSAGE(host.diagnostic().ok(), host.diagnostic().code << ": " << host.diagnostic().message);

        ui.new_frame();
        ImGui::SetNextWindowPos(ImVec2(0.0f, 0.0f));
        ImGui::SetNextWindowSize(ImVec2(600.0f, 480.0f));
        ImGui::Begin("Panel Host");
        caliper_ui::UiFrameInput input;
        const caliper_ui::UiPanelDrawOutput out =
            host.draw(ImVec2(10.0f, 30.0f), ImVec2(580.0f, 460.0f), input, look);
        ImGui::End();
        ui.end_frame();

        CHECK(out.error_card);
        CHECK(out.error.code == caliper_codes::kProgramUiError);
        CHECK_MESSAGE(errors.count == 0, errors.first_message);
    }

    SUBCASE("canvas draw before canvas.reserve triggers program.ui_error") {
        const std::string src = R"luau(
--!strict
return {
    draw = function(ctx: UiContext): ()
        canvas.line(0, 0, 20, 20, theme.accent, 1.0)
    end,
}
)luau";
        host.set_piece("prog_no_reserve", "sha256:no_reserve", src);
        REQUIRE_MESSAGE(host.diagnostic().ok(), host.diagnostic().code << ": " << host.diagnostic().message);

        ui.new_frame();
        ImGui::SetNextWindowPos(ImVec2(0.0f, 0.0f));
        ImGui::SetNextWindowSize(ImVec2(600.0f, 480.0f));
        ImGui::Begin("Panel Host");
        caliper_ui::UiFrameInput input;
        const caliper_ui::UiPanelDrawOutput out =
            host.draw(ImVec2(10.0f, 30.0f), ImVec2(580.0f, 460.0f), input, look);
        ImGui::End();
        ui.end_frame();

        CHECK(out.error_card);
        CHECK(out.error.code == caliper_codes::kProgramUiError);
        CHECK_MESSAGE(errors.count == 0, errors.first_message);
    }

    SUBCASE("canvas primitive cap overflow triggers program.ui_over_limits") {
        const std::string src =
            "--!strict\n"
            "return {\n"
            "    draw = function(ctx: UiContext): ()\n"
            "        local r = canvas.reserve(\"flood\", 120, 40)\n"
            "        for _i = 1, " +
            std::to_string(caliper_ui::limits::kCanvasPrimitivesMax + 1) +
            " do\n"
            "            canvas.rect_filled(r.x, r.y, 2, 2, theme.accent)\n"
            "        end\n"
            "    end,\n"
            "}\n";
        caliper_ui::UiFrameLimits lim;
        lim.max_frame_ms = 5000.0;
        host.set_piece("prog_canvas_cap", "sha256:canvas_cap", src, lim);
        REQUIRE_MESSAGE(host.diagnostic().ok(), host.diagnostic().code << ": " << host.diagnostic().message);

        ui.new_frame();
        ImGui::SetNextWindowPos(ImVec2(0.0f, 0.0f));
        ImGui::SetNextWindowSize(ImVec2(600.0f, 480.0f));
        ImGui::Begin("Panel Host");
        caliper_ui::UiFrameInput input;
        const caliper_ui::UiPanelDrawOutput out =
            host.draw(ImVec2(10.0f, 30.0f), ImVec2(580.0f, 460.0f), input, look);
        ImGui::End();
        ui.end_frame();

        CHECK(out.error_card);
        CHECK(out.error.code == caliper_codes::kProgramUiOverLimits);
        CHECK_MESSAGE(errors.count == 0, errors.first_message);
    }
}

TEST_CASE("ui_piece: mid-scope faults unwind cleanly via UiCheckpoint") {
    HeadlessImGui ui;
    ImGuiErrorCounter errors;

    const caliper_ui::UiLookColors look = caliper_ui::sternbild_ui_look();

    struct FaultCase {
        const char* name;
        const char* source;
    };

    const FaultCase cases[] = {
        {
            "row",
            R"luau(
--!strict
return {
    draw = function(ctx: UiContext): ()
        ui.row(function(): ()
            ui.text("before")
            error("boom")
        end)
    end,
}
)luau",
        },
        {
            "scroll",
            R"luau(
--!strict
return {
    draw = function(ctx: UiContext): ()
        ui.scroll("sc_fault", 240, 100, function(): ()
            ui.text("inside scroll")
            error("boom")
        end)
    end,
}
)luau",
        },
        {
            "table",
            R"luau(
--!strict
return {
    draw = function(ctx: UiContext): ()
        if ui.begin_table("tbl_fault", 2, { borders = true }) then
            ui.table_next_row()
            ui.table_next_column()
            ui.text("cell")
            error("boom")
        end
    end,
}
)luau",
        },
        {
            "tab_bar_and_item",
            R"luau(
--!strict
return {
    draw = function(ctx: UiContext): ()
        if ui.begin_tab_bar("tb_fault") then
            if ui.begin_tab_item("TabA") then
                ui.text("inside tab")
                error("boom")
            end
        end
    end,
}
)luau",
        },
        {
            "canvas_and_plot",
            R"luau(
--!strict
return {
    draw = function(ctx: UiContext): ()
        local r = canvas.reserve("c_fault", 160, 60)
        canvas.rect_filled(r.x, r.y, r.w, r.h, theme.plate)
        if plot.begin("p_fault", { height = 140 }) then
            plot.line("s", { 1.0, 2.0, 3.0 })
            error("boom")
        end
    end,
}
)luau",
        },
    };

    for (const FaultCase& fc : cases) {
        CAPTURE(fc.name);
        caliper_ui::UiPanelHost host;
        host.set_piece(std::string("prog_fault_") + fc.name, std::string("sha256:fault_") + fc.name, fc.source);
        REQUIRE_MESSAGE(host.diagnostic().ok(), host.diagnostic().code << ": " << host.diagnostic().message);

        ui.new_frame();
        ImGui::SetNextWindowPos(ImVec2(0.0f, 0.0f));
        ImGui::SetNextWindowSize(ImVec2(600.0f, 480.0f));
        ImGui::Begin("Panel Host");
        caliper_ui::UiFrameInput input;
        input.frame = 1;
        const caliper_ui::UiPanelDrawOutput out =
            host.draw(ImVec2(10.0f, 30.0f), ImVec2(580.0f, 460.0f), input, look);
        ImGui::End();
        ui.end_frame();

        CHECK(out.error_card);
        CHECK(out.error.code == caliper_codes::kProgramUiError);
        CHECK(ui.implot->CurrentPlot == nullptr);
        CHECK(ui.implot->ColorModifiers.Size == 0);
        CHECK(ui.implot->StyleModifiers.Size == 0);
        CHECK_MESSAGE(errors.count == 0, errors.first_message);

        // Verify the shared ImGui and ImPlot contexts remain healthy on the next frame.
        ui.new_frame();
        ImGui::SetNextWindowPos(ImVec2(0.0f, 0.0f));
        ImGui::SetNextWindowSize(ImVec2(600.0f, 480.0f));
        ImGui::Begin("Recovery Check");
        static const double xs[] = {0.0, 1.0};
        if (ImPlot::BeginPlot("RecoveredPlot", ImVec2(280.0f, 140.0f))) {
            ImPlot::PlotLine("ok", xs, xs, 2);
            ImPlot::EndPlot();
        }
        ImGui::End();
        ui.end_frame();
        CHECK_MESSAGE(errors.count == 0, errors.first_message);
    }
}

TEST_CASE("ui_piece: sources.tensor, sources.table, and sources.resource expose typed snapshots") {
    const std::string src = R"luau(
--!strict
return {
    draw = function(_ctx: UiContext): ()
        local missing_t = sources.tensor("absent")
        if missing_t ~= nil then
            error("expected nil for absent tensor")
        end
        local t = sources.tensor("weights")
        if t == nil then
            error("expected weights tensor")
        end
        if #t.shape ~= 2 or t.shape[1] ~= 2 or t.shape[2] ~= 3 then
            error("unexpected tensor shape")
        end
        if t.dtype ~= "f32" or #t.values ~= 6 or t.values[1] ~= 1.5 or t.values[6] ~= 6.5 then
            error("unexpected tensor values")
        end
        if t.truncated ~= true then
            error("expected tensor truncated flag")
        end

        local missing_tb = sources.table("absent")
        if missing_tb ~= nil then
            error("expected nil for absent table")
        end
        local tb = sources.table("metrics")
        if tb == nil then
            error("expected metrics table")
        end
        if #tb.columns ~= 4 or tb.columns[1] ~= "step" or tb.columns[3] ~= "tag" then
            error("unexpected table columns")
        end
        if #tb.rows ~= 2 or tb.total_rows ~= 10 or tb.truncated ~= true then
            error("unexpected table row counts")
        end
        if tb.rows[1][1] ~= 0 or tb.rows[1][2] ~= 1.25 or tb.rows[1][3] ~= "train" or tb.rows[1][4] ~= true then
            error("unexpected table row 1 values")
        end
        if tb.rows[2][1] ~= 1 or tb.rows[2][3] ~= "val" or tb.rows[2][4] ~= false then
            error("unexpected table row 2 values")
        end

        local missing_r = sources.resource("absent")
        if missing_r ~= nil then
            error("expected nil for absent resource")
        end
        local rf = sources.resource("features")
        if rf == nil then
            error("expected features resource")
        end
        if rf.step ~= 42 or rf.count ~= 2 or rf.stride ~= 8 or #rf.fields ~= 2 or rf.fields[2] ~= "score" then
            error("unexpected structured resource metadata")
        end
        if rf.values[1].id ~= 7 or rf.values[1].score ~= 0.9 or rf.values[2].id ~= 11 then
            error("unexpected structured resource values")
        end

        local rn = sources.resource("norms")
        if rn == nil then
            error("expected norms scalar resource")
        end
        if rn.step ~= 42 or rn.count ~= 3 or rn.stride ~= 4 or #rn.fields ~= 0 then
            error("unexpected scalar resource metadata")
        end
        if rn.values[1] ~= 0.25 or rn.values[2] ~= 0.5 or rn.values[3] ~= 0.75 or rn.truncated ~= true then
            error("unexpected scalar resource values")
        end

        ui.text("sources ok")
    end,
}
)luau";

    caliper_ui::UiVm vm;
    REQUIRE_MESSAGE(vm.load(src), vm.diagnostic().code << ": " << vm.diagnostic().message);

    caliper_ui::UiFrameInput input;
    input.panel_id = "inspector";
    input.tensors["weights"] = caliper_ui::UiTensorData{
        {2, 3},
        "f32",
        {1.5, 2.5, 3.5, 4.5, 5.5, 6.5},
        true,
    };
    input.tables["metrics"] = caliper_ui::UiTableData{
        {"step", "loss", "tag", "ok"},
        nlohmann::json::array({
            nlohmann::json::array({0, 1.25, "train", true}),
            nlohmann::json::array({1, 0.75, "val", false}),
        }),
        10,
        true,
    };
    input.resources["features"] = caliper_ui::UiResourceData{
        42,
        2,
        8,
        0,
        0,
        {"id", "score"},
        nlohmann::json::array({
            nlohmann::json::object({{"id", 7}, {"score", 0.9}}),
            nlohmann::json::object({{"id", 11}, {"score", 0.4}}),
        }),
        false,
    };
    input.resources["norms"] = caliper_ui::UiResourceData{
        42,
        3,
        4,
        0,
        0,
        {},
        nlohmann::json::array({0.25, 0.5, 0.75}),
        true,
    };

    RecordingBackend backend;
    const caliper_ui::UiFrameResult res = vm.frame(input, backend);
    REQUIRE_MESSAGE(res.ok(), res.error.code << ": " << res.error.message);
    REQUIRE(backend.calls.size() == 1);
    CHECK(backend.calls[0].label == "sources ok");
}

TEST_CASE("ui_piece: picks.selection, picks.hovered, and picks.select read, update, and clear picks") {
    caliper_ui::UiFrameInput base_input;
    base_input.panel_id = "inspector";
    base_input.selections = nlohmann::json::object({
        {"inspector", {{"entity", "inspector"}, {"index", 2}, {"value", 0.5}}},
        {"other_panel", {{"entity", "cloud"}, {"index", 9}, {"fields", {{"score", 0.8}}}}},
    });
    base_input.hovered = nlohmann::json::object({{"entity", "cloud"}, {"index", 4}, {"x", 1.25}, {"y", -0.5}});

    SUBCASE("reads current selection, named panel selection, hovered hit, and selects numeric index") {
        const std::string src = R"luau(
--!strict
return {
    draw = function(_ctx: UiContext): ()
        local cur = picks.selection()
        if cur == nil or cur.index ~= 2 or cur.value ~= 0.5 then
            error("unexpected current selection")
        end
        local other = picks.selection("other_panel")
        if other == nil or other.index ~= 9 or other.fields == nil or other.fields.score ~= 0.8 then
            error("unexpected other_panel selection")
        end
        local hov = picks.hovered()
        if hov == nil or hov.index ~= 4 or hov.x ~= 1.25 then
            error("unexpected hovered pick")
        end
        picks.select(3)
        local after = picks.selection()
        if after == nil or after.index ~= 3 then
            error("expected in-frame selection update")
        end
        ui.text("pick num ok")
    end,
}
)luau";
        caliper_ui::UiVm vm;
        REQUIRE_MESSAGE(vm.load(src), vm.diagnostic().code << ": " << vm.diagnostic().message);
        RecordingBackend backend;
        const caliper_ui::UiFrameResult res = vm.frame(base_input, backend);
        REQUIRE_MESSAGE(res.ok(), res.error.code << ": " << res.error.message);
        REQUIRE(res.pick_write.has_value());
        CHECK_FALSE(res.pick_write->clear);
        CHECK(res.pick_write->fields["index"] == 3);
        CHECK(res.pick_write->fields["value"].get<double>() == doctest::Approx(3.0));
    }

    SUBCASE("picks.select table target carries index, value, and custom fields") {
        const std::string src = R"luau(
--!strict
return {
    draw = function(_ctx: UiContext): ()
        picks.select({ index = 5, value = 0.75, fields = { score = 0.75 } })
        ui.text("pick table ok")
    end,
}
)luau";
        caliper_ui::UiVm vm;
        REQUIRE_MESSAGE(vm.load(src), vm.diagnostic().code << ": " << vm.diagnostic().message);
        RecordingBackend backend;
        const caliper_ui::UiFrameResult res = vm.frame(base_input, backend);
        REQUIRE_MESSAGE(res.ok(), res.error.code << ": " << res.error.message);
        REQUIRE(res.pick_write.has_value());
        CHECK_FALSE(res.pick_write->clear);
        CHECK(res.pick_write->fields["index"] == 5);
        CHECK(res.pick_write->fields["value"].get<double>() == doctest::Approx(0.75));
        CHECK(res.pick_write->fields["fields"]["score"].get<double>() == doctest::Approx(0.75));
    }

    SUBCASE("picks.select(nil) clears selection") {
        const std::string src = R"luau(
--!strict
return {
    draw = function(_ctx: UiContext): ()
        picks.select(nil)
        if picks.selection() ~= nil then
            error("expected selection to be cleared in-frame")
        end
        ui.text("pick clear ok")
    end,
}
)luau";
        caliper_ui::UiVm vm;
        REQUIRE_MESSAGE(vm.load(src), vm.diagnostic().code << ": " << vm.diagnostic().message);
        RecordingBackend backend;
        const caliper_ui::UiFrameResult res = vm.frame(base_input, backend);
        REQUIRE_MESSAGE(res.ok(), res.error.code << ": " << res.error.message);
        REQUIRE(res.pick_write.has_value());
        CHECK(res.pick_write->clear);
    }
}

TEST_CASE("ui_piece: cmd.run queues commands, enforces caps and validation, and suppresses in viewer mode") {
    const std::string run_src = R"luau(
--!strict
return {
    draw = function(_ctx: UiContext): ()
        cmd.run("run.pause", { op = "pause" })
        cmd.run("run.set_param", { name = "lr", value = 0.001 })
        ui.text("cmd ok")
    end,
}
)luau";

    SUBCASE("interactive mode populates outbound commands with exact names and JSON args") {
        caliper_ui::UiVm vm;
        REQUIRE_MESSAGE(vm.load(run_src), vm.diagnostic().code << ": " << vm.diagnostic().message);
        RecordingBackend backend;
        caliper_ui::UiFrameInput input;
        input.viewer_only = false;
        const caliper_ui::UiFrameResult res = vm.frame(input, backend);
        REQUIRE_MESSAGE(res.ok(), res.error.code << ": " << res.error.message);
        REQUIRE(res.commands.size() == 2);
        CHECK(res.commands_queued == 2);
        CHECK(res.commands[0].name == "run.pause");
        CHECK(res.commands[0].args == nlohmann::json::object({{"op", "pause"}}));
        CHECK(res.commands[1].name == "run.set_param");
        CHECK(res.commands[1].args["name"] == "lr");
        CHECK(res.commands[1].args["value"].get<double>() == doctest::Approx(0.001));
    }

    SUBCASE("viewer_only mode suppresses outbound commands completely") {
        caliper_ui::UiVm vm;
        REQUIRE_MESSAGE(vm.load(run_src), vm.diagnostic().code << ": " << vm.diagnostic().message);
        RecordingBackend backend;
        caliper_ui::UiFrameInput input;
        input.viewer_only = true;
        const caliper_ui::UiFrameResult res = vm.frame(input, backend);
        REQUIRE_MESSAGE(res.ok(), res.error.code << ": " << res.error.message);
        CHECK(res.commands.empty());
        CHECK(res.commands_queued == 0);
    }

    SUBCASE("exceeding 8 commands in one frame trips program.ui_over_limits") {
        const std::string over_src = R"luau(
--!strict
return {
    draw = function(_ctx: UiContext): ()
        for _i = 1, 9 do
            cmd.run("run.pause", { op = "pause" })
        end
    end,
}
)luau";
        caliper_ui::UiVm vm;
        REQUIRE_MESSAGE(vm.load(over_src), vm.diagnostic().code << ": " << vm.diagnostic().message);
        RecordingBackend backend;
        caliper_ui::UiFrameInput input;
        input.viewer_only = false;
        const caliper_ui::UiFrameResult res = vm.frame(input, backend);
        CHECK_FALSE(res.ok());
        CHECK(res.error.code == caliper_codes::kProgramUiOverLimits);
    }

    SUBCASE("invalid command names and non-serializable args trip program.ui_error") {
        const char* bad_sources[] = {
            "--!strict\nreturn {\n    draw = function(_ctx: UiContext): ()\n        cmd.run(\"bad\", {})\n    end,\n}\n",
            "--!strict\nreturn {\n    draw = function(_ctx: UiContext): ()\n        cmd.run(\"\", {})\n    end,\n}\n",
            "--!strict\nreturn {\n    draw = function(_ctx: UiContext): ()\n        cmd.run(\"run.pause\", { fn = function() end })\n    end,\n}\n",
        };
        for (const char* bad_src : bad_sources) {
            caliper_ui::UiVm vm;
            REQUIRE_MESSAGE(vm.load(bad_src), vm.diagnostic().code << ": " << vm.diagnostic().message);
            RecordingBackend backend;
            caliper_ui::UiFrameInput input;
            input.viewer_only = false;
            const caliper_ui::UiFrameResult res = vm.frame(input, backend);
            CHECK_FALSE(res.ok());
            CHECK(res.error.code == caliper_codes::kProgramUiError);
        }
    }
}

TEST_CASE("ui_piece: UiPanelHost::set_foreign_review renders Sternbild review card and approve button gate") {
    HeadlessImGui ui;
    ImGuiErrorCounter errors;
    const caliper_ui::UiLookColors look = caliper_ui::sternbild_ui_look();

    auto make_info = [](bool allow_approve) {
        caliper_ui::UiForeignReviewInfo info;
        info.program_id = "foreign_inspector";
        info.piece_pin = "loss_inspector@1";
        info.piece_from = "inline";
        info.piece_hash = "sha256:" + std::string(64, 'a');
        info.origin = "external blueprint";
        info.frame_ms = 4.0;
        info.limits_summary = "4.0 ms frame, 8 MiB heap, 100,000 steps";
        info.source_preview = "--!strict\nreturn { draw = function(_ctx: UiContext): () ui.text(\"hi\") end }\n";
        info.allow_approve = allow_approve;
        return info;
    };

    auto has_approve_button = [](const std::vector<caliper_ui::UiWidgetRect>& widgets) -> bool {
        for (const auto& w : widgets) {
            if (w.kind == "button" && w.label == "Approve piece" && w.rect[2] > 0.0f && w.rect[3] > 0.0f)
                return true;
        }
        return false;
    };

    SUBCASE("allow_approve = true records Approve piece button rect") {
        caliper_ui::UiPanelHost host;
        host.set_foreign_review(make_info(true));

        ui.new_frame();
        ImGui::SetNextWindowPos(ImVec2(0.0f, 0.0f));
        ImGui::SetNextWindowSize(ImVec2(720.0f, 520.0f));
        ImGui::Begin("Foreign Review Host");
        caliper_ui::UiFrameInput input;
        const caliper_ui::UiPanelDrawOutput out =
            host.draw(ImVec2(12.0f, 32.0f), ImVec2(700.0f, 500.0f), input, look);
        ImGui::End();
        ui.end_frame();

        CHECK(out.error_card);
        CHECK(out.error.code == caliper_codes::kProgramNeedsReview);
        CHECK_FALSE(out.foreign_approved);
        CHECK(has_approve_button(out.widgets));
        CHECK_MESSAGE(errors.count == 0, errors.first_message);
    }

    SUBCASE("allow_approve = false omits Approve piece button") {
        caliper_ui::UiPanelHost host;
        host.set_foreign_review(make_info(false));

        ui.new_frame();
        ImGui::SetNextWindowPos(ImVec2(0.0f, 0.0f));
        ImGui::SetNextWindowSize(ImVec2(720.0f, 520.0f));
        ImGui::Begin("Foreign Review Host ReadOnly");
        caliper_ui::UiFrameInput input;
        const caliper_ui::UiPanelDrawOutput out =
            host.draw(ImVec2(12.0f, 32.0f), ImVec2(700.0f, 500.0f), input, look);
        ImGui::End();
        ui.end_frame();

        CHECK(out.error_card);
        CHECK(out.error.code == caliper_codes::kProgramNeedsReview);
        CHECK_FALSE(out.foreign_approved);
        CHECK_FALSE(has_approve_button(out.widgets));
        CHECK_MESSAGE(errors.count == 0, errors.first_message);
    }
}
