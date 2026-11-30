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
