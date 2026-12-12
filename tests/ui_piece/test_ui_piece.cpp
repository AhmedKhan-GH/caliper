#include "test_clock.h"
#include <doctest/doctest.h>

#include "caliper_codes.gen.h"
#include "ui/ui_recovery.h"
#include "ui_piece/ui_imgui.h"
#include "ui_piece/ui_imgui_internal.h"
#include "ui_piece/ui_limits.h"
#include "ui_piece/ui_vector.h"
#include "ui_piece/ui_vm.h"

#include <imgui.h>
#include <imgui_internal.h>
#include <implot.h>
#include <implot_internal.h>

#include <array>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <set>
#include <sstream>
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

class RecordingBackend : public caliper_ui::UiBackend {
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
        ScopedUiClock clock(1);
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
    lim.max_steps = 500000;
    lim.max_frame_ms = 5000.0;

    REQUIRE_MESSAGE(vm.load(src, lim), vm.diagnostic().code << ": " << vm.diagnostic().message);
    const std::size_t loaded_heap = vm.current_memory_bytes();
    MESSAGE("Memory cap loaded heap: " << loaded_heap << " bytes");
    // Keep the allocation budget independent of the resident host modules.
    lim.max_memory_bytes = loaded_heap + 2 * 1024 * 1024;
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

TEST_CASE("ui_piece: bounded-heap GC reclaims transient source tensors and scratch arrays across frames") {
    const std::string src = R"luau(
--!strict
local live_state: { number } = table.create(131072, 0.25)
local scratch: { number } = {}

return {
    draw = function(ctx: UiContext): ()
        local chunk = sources.tensor("chunk")
        if chunk == nil or #chunk.values ~= 50176 then
            error("expected 50176-element chunk tensor")
        end

        local next_scratch: { number } = {}
        for i = 1, 12544 do
            next_scratch[i] = chunk.values[i] + ctx.frame
        end
        scratch = next_scratch

        local idx = (ctx.frame % 131072) + 1
        live_state[idx] = scratch[1] + chunk.values[50176]
        ui.text(string.format("frame=%d val=%.2f", ctx.frame, live_state[idx]))
    end,
}
)luau";

    caliper_ui::UiVm vm;
    caliper_ui::UiFrameLimits lim;
    lim.max_memory_bytes = caliper_ui::limits::kMemoryBytesMax;
    lim.max_frame_ms = 5000.0;

    REQUIRE_MESSAGE(vm.load(src, lim), vm.diagnostic().code << ": " << vm.diagnostic().message);
    CHECK(vm.current_memory_bytes() >= 2 * 1024 * 1024);

    caliper_ui::UiFrameInput input;
    input.width = 480.0f;
    input.height = 360.0f;
    input.dt = 1.0f / 60.0f;
    caliper_ui::UiTensorData chunk;
    chunk.shape = {64, 28, 28};
    chunk.dtype = "f32";
    chunk.values.assign(50176, 0.5);
    input.tensors["chunk"] = std::move(chunk);

    RecordingBackend backend;
    for (int f = 1; f <= 120; ++f) {
        backend.calls.clear();
        input.frame = static_cast<std::uint64_t>(f);
        const caliper_ui::UiFrameResult res = vm.frame(input, backend);
        REQUIRE_MESSAGE(res.ok(), "frame " << f << ": " << res.error.code << ": " << res.error.message);
        CHECK(res.memory_bytes <= caliper_ui::limits::kMemoryBytesMax);
        CHECK(res.peak_memory_bytes <= caliper_ui::limits::kMemoryBytesMax);
        REQUIRE(backend.calls.size() == 1);
    }

    CHECK(vm.peak_memory_bytes() <= caliper_ui::limits::kMemoryBytesMax);
    CHECK(vm.current_memory_bytes() < caliper_ui::limits::kMemoryBytesMax / 2);
    CHECK(vm.current_memory_bytes() >= 2 * 1024 * 1024);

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
        CHECK(out.error.message.find("Valid names: viridis, magma, rdbu, greys") != std::string::npos);
        CHECK(out.error.message.find("berlin") != std::string::npos);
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
        lim.max_steps = 500000;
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
        if t.generation ~= 42 then
            error("unexpected tensor generation")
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
        42,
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

    SUBCASE("exceeding kCommandsPerFrameMax commands in one frame trips program.ui_over_limits") {
        const std::string over_src =
            "--!strict\nreturn {\n    draw = function(_ctx: UiContext): ()\n"
            "        for _i = 1, " +
            std::to_string(caliper_ui::limits::kCommandsPerFrameMax + 1) +
            " do\n            cmd.run(\"run.pause\", { op = \"pause\" })\n        end\n    end,\n}\n";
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

    SUBCASE("flat 1-D numeric arrays up to 16384 succeed and larger or non-numeric containers fail") {
        const std::string mnist_src = R"luau(
--!strict
return {
    draw = function(_ctx: UiContext): ()
        local pixels: { number } = table.create(784, 0)
        for i = 1, 784 do
            pixels[i] = (i - 1) / 784.0
        end
        cmd.run("run.eval", { shape = { 1, 1, 28, 28 }, values = pixels })
    end,
}
)luau";
        {
            caliper_ui::UiVm vm;
            REQUIRE_MESSAGE(vm.load(mnist_src), vm.diagnostic().code << ": " << vm.diagnostic().message);
            RecordingBackend backend;
            caliper_ui::UiFrameInput input;
            input.viewer_only = false;
            const caliper_ui::UiFrameResult res = vm.frame(input, backend);
            REQUIRE_MESSAGE(res.ok(), res.error.code << ": " << res.error.message);
            REQUIRE(res.commands.size() == 1);
            CHECK(res.commands[0].name == "run.eval");
            CHECK(res.commands[0].args["shape"] == nlohmann::json::array({1, 1, 28, 28}));
            REQUIRE(res.commands[0].args["values"].is_array());
            REQUIRE(res.commands[0].args["values"].size() == 784);
            CHECK(res.commands[0].args["values"][0].get<double>() == doctest::Approx(0.0));
            CHECK(res.commands[0].args["values"][783].get<double>() == doctest::Approx(783.0 / 784.0));
        }

        const std::string max_src = R"luau(
--!strict
return {
    draw = function(_ctx: UiContext): ()
        local pixels: { number } = table.create(16384, 0.25)
        pixels[1] = 0.0
        pixels[16384] = 1.0
        cmd.run("run.eval", { shape = { 1, 1, 128, 128 }, values = pixels })
    end,
}
)luau";
        {
            caliper_ui::UiVm vm;
            REQUIRE_MESSAGE(vm.load(max_src), vm.diagnostic().code << ": " << vm.diagnostic().message);
            RecordingBackend backend;
            caliper_ui::UiFrameInput input;
            input.viewer_only = false;
            const caliper_ui::UiFrameResult res = vm.frame(input, backend);
            REQUIRE_MESSAGE(res.ok(), res.error.code << ": " << res.error.message);
            REQUIRE(res.commands.size() == 1);
            CHECK(res.commands[0].args["shape"] == nlohmann::json::array({1, 1, 128, 128}));
            REQUIRE(res.commands[0].args["values"].size() == 16384);
            CHECK(res.commands[0].args["values"][0].get<double>() == doctest::Approx(0.0));
            CHECK(res.commands[0].args["values"][16383].get<double>() == doctest::Approx(1.0));
        }

        const char* rejected_sources[] = {
            // 16,385 numeric elements exceed kCmdArrayValuesMax (16,384).
            R"luau(
--!strict
return {
    draw = function(_ctx: UiContext): ()
        local pixels: { number } = table.create(16385, 0.5)
        cmd.run("run.eval", { values = pixels })
    end,
}
)luau",
            // Two large numeric arrays in one cmd.run exceed the 16,640 total scalar cap.
            R"luau(
--!strict
return {
    draw = function(_ctx: UiContext): ()
        local a: { number } = table.create(10000, 0.5)
        local b: { number } = table.create(10000, 0.5)
        cmd.run("run.eval", { a = a, b = b })
    end,
}
)luau",
            // 257-key string dictionary still exceeds kCmdArgsMaxContainerEntries (256).
            R"luau(
--!strict
return {
    draw = function(_ctx: UiContext): ()
        local dict: { [string]: number } = {}
        for i = 1, 257 do
            dict["k" .. tostring(i)] = i
        end
        cmd.run("run.eval", dict)
    end,
}
)luau",
            // 257-element non-numeric array still exceeds kCmdArgsMaxContainerEntries (256).
            R"luau(
--!strict
return {
    draw = function(_ctx: UiContext): ()
        local labels: { string } = table.create(257, "x")
        cmd.run("run.eval", { labels = labels })
    end,
}
)luau",
        };
        for (const char* bad_src : rejected_sources) {
            caliper_ui::UiVm vm;
            caliper_ui::UiFrameLimits cap_lim;
            cap_lim.max_cmd_array_values = 16384;
            REQUIRE_MESSAGE(vm.load(bad_src, cap_lim), vm.diagnostic().code << ": " << vm.diagnostic().message);
            RecordingBackend backend;
            caliper_ui::UiFrameInput input;
            input.viewer_only = false;
            const caliper_ui::UiFrameResult res = vm.frame(input, backend);
            CHECK_FALSE(res.ok());
            CHECK(res.error.code == (bad_src == rejected_sources[0] || bad_src == rejected_sources[1]
                ? caliper_codes::kProgramUiOverLimits : caliper_codes::kProgramUiError));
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

TEST_CASE("ui_piece: strict type checking of canvas input, plot interaction/heatmap, and image APIs") {
    SUBCASE("all new signatures pass strict type checking including 1- and 2-return canvas.reserve") {
        const std::string src = R"luau(
--!strict
return {
    draw = function(_ctx: UiContext): ()
        local r1 = canvas.reserve("c1", 100, 50)
        canvas.rect(r1.x, r1.y, r1.w, r1.h, theme.rule)

        local r2, inp = canvas.reserve("c2", 120, 60)
        local inp2 = canvas.input()
        local _h: boolean = inp.hovered and inp2.active
        local _mx: number = inp.x + inp.y + inp.dx + inp.dy + inp.drag_x + inp.drag_y + inp.wheel + inp.wheel_x
        local _primary: boolean = inp.down or inp.clicked or inp.double_clicked or inp.released
        if inp.clicked or inp.double_clicked or inp.down or inp.released then
            _primary = true
        end
        local _btn: boolean = inp.buttons_down.left or inp.buttons_clicked.right or inp.buttons_double_clicked.middle or inp.buttons_released.left
        local _mod: boolean = inp.mods.ctrl or inp.mods.shift or inp.mods.alt or inp.mods.super
        local _unused = { _h, _mx, _primary, _btn, _mod }

        local arr_vals: { number } = { 0.0, 0.5, 1.0, 0.25 }
        canvas.image(r2.x, r2.y, 40, 40, arr_vals, 2, 2, { colormap = "viridis", min = 0.0, max = 1.0, border = true })

        local t = sources.tensor("img")
        if t ~= nil then
            canvas.image(r2.x, r2.y, 40, 40, t, { colormap = "greys", border = false })
            local img_inp: ImageInput = ui.image("img_tensor", t, { width = 64, height = 64, colormap = "magma" })
            local _tx: number? = img_inp.tex_x
            local _ty: number? = img_inp.tex_y
            local _ib: boolean = img_inp.clicked or img_inp.double_clicked or img_inp.down or img_inp.released
            local _im: boolean = img_inp.buttons_clicked.left or img_inp.buttons_double_clicked.right or img_inp.buttons_down.middle or img_inp.buttons_released.left
            local _ = { _tx, _ty, _ib, _im }
        end

        local img_inp2: ImageInput = ui.image("img_arr", arr_vals, 2, 2, { width = 32, height = 32 })
        local _ih: boolean = img_inp2.hovered and img_inp2.clicked
        local _ = _ih

        if plot.begin("Interact", { height = 200, x_min = 0, x_max = 10, y_min = 0, y_max = 10 }) then
            plot.heatmap("h_arr", arr_vals, 2, 2, {
                colormap = "viridis",
                scale_min = 0.0,
                scale_max = 1.0,
                label_format = "%.1f",
                x_min = 0.0,
                x_max = 2.0,
                y_min = 0.0,
                y_max = 2.0,
                col_major = false,
            })
            if t ~= nil then
                plot.heatmap("h_ten", t, { colormap = "rdbu" })
            end

            local _c0, _cx0, _cy0 = plot.clicked()
            local _c1, _cx1, _cy1 = plot.clicked("right")
            local _c2, _cx2, _cy2 = plot.clicked(2)
            local _dc, _dcx, _dcy = plot.double_clicked("left")

            local _lx, _lxc = plot.drag_line_x("line_x", 2.0, { color = theme.accent, thickness = 2.0, no_fit = true })
            local _ly, _lyc = plot.drag_line_y(7, 3.0, { no_inputs = false, delayed = false })
            local _px, _py, _pc = plot.drag_point("pt", 4.0, 5.0, { size = 5.0 })
            local _rx1, _ry1, _rx2, _ry2, _rc = plot.drag_rect("rc", 1.0, 1.0, 3.0, 3.0)

            local sx, sy = plot.plot_to_pixels(5.0, 5.0)
            local _ox, _oy = plot.pixels_to_plot(sx, sy)
            local lim: PlotLimits = plot.limits()
            local _span = (lim.x_max - lim.x_min) + (lim.y_max - lim.y_min)

            plot.draw_line(sx, sy, sx + 10, sy + 10, theme.accent, 1.5)
            plot.draw_rect(sx, sy, 20, -15, theme.rule, 1.0)
            plot.draw_rect_filled(sx, sy, -10, 10, theme.plate)
            plot.draw_circle(sx, sy, 8, theme.warning, 1.0)
            plot.draw_circle_filled(sx, sy, 4, theme.status_run)
            plot.draw_text(sx, sy, "pt", theme.text, true)

            local _keep = { _c0, _cx0, _cy0, _c1, _cx1, _cy1, _c2, _cx2, _cy2, _dc, _dcx, _dcy,
                            _lx, _lxc, _ly, _lyc, _px, _py, _pc, _rx1, _ry1, _rx2, _ry2, _rc, _ox, _oy, _span }
            plot.finish()
        end
    end,
}
)luau";
        const caliper_ui::UiCheckResult checked = caliper_ui::check_and_compile_ui_piece(src);
        CHECK_MESSAGE(checked.ok(), checked.diagnostic.code << ": " << checked.diagnostic.message);
        CHECK_FALSE(checked.bytecode.empty());
    }

    SUBCASE("invalid argument types are rejected by strict checker") {
        const std::string bad_drag_id = R"luau(
--!strict
return {
    draw = function(_ctx: UiContext): ()
        if plot.begin("P") then
            local _x, _c = plot.drag_line_x(true, 1.0)
            plot.finish()
        end
    end,
}
)luau";
        const caliper_ui::UiCheckResult res1 = caliper_ui::check_and_compile_ui_piece(bad_drag_id);
        CHECK_FALSE(res1.ok());
        CHECK(res1.diagnostic.code == caliper_codes::kPieceUiTypeError);

        const std::string bad_p2p = R"luau(
--!strict
return {
    draw = function(_ctx: UiContext): ()
        local _x, _y = plot.plot_to_pixels("bad", 1.0)
    end,
}
)luau";
        const caliper_ui::UiCheckResult res2 = caliper_ui::check_and_compile_ui_piece(bad_p2p);
        CHECK_FALSE(res2.ok());
        CHECK(res2.diagnostic.code == caliper_codes::kPieceUiTypeError);
    }

    SUBCASE("indexing primary mouse-button booleans like inp.clicked.left is rejected by strict checker") {
        const char* const bad_canvas_fields[] = {
            "inp.clicked.left",
            "inp.double_clicked.left",
            "inp.down.left",
            "inp.released.left",
        };
        for (const char* expr : bad_canvas_fields) {
            CAPTURE(expr);
            const std::string src =
                "--!strict\n"
                "return {\n"
                "    draw = function(_ctx: UiContext): ()\n"
                "        local _r, inp = canvas.reserve(\"c\", 80, 40)\n"
                "        if " + std::string(expr) + " then\n"
                "            ui.text(\"clicked\")\n"
                "        end\n"
                "    end,\n"
                "}\n";
            const caliper_ui::UiCheckResult res = caliper_ui::check_and_compile_ui_piece(src);
            CHECK_FALSE(res.ok());
            CHECK(res.diagnostic.code == caliper_codes::kPieceUiTypeError);
        }

        const char* const bad_image_fields[] = {
            "img_inp.clicked.left",
            "img_inp.double_clicked.left",
            "img_inp.down.left",
            "img_inp.released.left",
        };
        for (const char* expr : bad_image_fields) {
            CAPTURE(expr);
            const std::string src =
                "--!strict\n"
                "return {\n"
                "    draw = function(_ctx: UiContext): ()\n"
                "        local img_inp = ui.image(\"img\", { 0.0, 1.0, 1.0, 0.0 }, 2, 2)\n"
                "        if " + std::string(expr) + " then\n"
                "            ui.text(\"clicked\")\n"
                "        end\n"
                "    end,\n"
                "}\n";
            const caliper_ui::UiCheckResult res = caliper_ui::check_and_compile_ui_piece(src);
            CHECK_FALSE(res.ok());
            CHECK(res.diagnostic.code == caliper_codes::kPieceUiTypeError);
        }
    }
}

TEST_CASE("ui_piece: canvas scope creation is refused inside plot.begin/plot.finish while drawing works") {
    struct CanvasCallCase {
        const char* name;
        const char* call_stmt;
    };

    const CanvasCallCase refused_cases[] = {
        {"begin", "local _i = canvas.begin(\"nested\", 40, 40)"},
        {"finish", "local _h = canvas.finish()"},
        {"reserve", "local _r, _i = canvas.reserve(\"nested\", 40, 40)"},
    };

    for (const CanvasCallCase& tc : refused_cases) {
        CAPTURE(tc.name);
        // Reserve a canvas before plot.begin so canvas_reserved is true, proving the
        // inside-plot scope-creation guard fires even after an earlier canvas.reserve.
        const std::string src =
            "--!strict\n"
            "return {\n"
            "    draw = function(_ctx: UiContext): ()\n"
            "        local _pre = canvas.reserve(\"pre\", 40, 20)\n"
            "        if plot.begin(\"NoCanvas\") then\n"
            "            " +
            std::string(tc.call_stmt) +
            "\n"
            "            plot.finish()\n"
            "        end\n"
            "    end,\n"
            "}\n";
        caliper_ui::UiVm vm;
        REQUIRE_MESSAGE(vm.load(src), vm.diagnostic().code << ": " << vm.diagnostic().message);
        RecordingBackend backend;
        caliper_ui::UiFrameInput input;
        const caliper_ui::UiFrameResult res = vm.frame(input, backend);
        CHECK_FALSE(res.ok());
        CHECK(res.error.code == caliper_codes::kProgramUiError);
        CHECK(res.error.message.find("inside plot.begin/plot.finish") != std::string::npos);
    }

    const CanvasCallCase allowed_cases[] = {
        {"hit", "local _h = canvas.hit()"},
        {"input", "local _i = canvas.input()"},
        {"local_pointer", "local _lp = canvas.local_pointer()"},
        {"push_pop_transform", "canvas.push_transform(); canvas.pop_transform()"},
        {"reset_transform", "canvas.reset_transform()"},
        {"translate", "canvas.translate(1, 2)"},
        {"rotate", "canvas.rotate(0.5)"},
        {"scale", "canvas.scale(2.0)"},
        {"to_local", "local _x, _y = canvas.to_local(1, 2)"},
        {"to_screen", "local _x, _y = canvas.to_screen(1, 2)"},
        {"set_get_space", "canvas.set_space(\"plot\"); local _sp = canvas.get_space()"},
        {"with_space", "canvas.with_space(\"plot\", function(): () canvas.circle_filled(1, 2, 0.2, theme.accent) end)"},
        {"begin_path", "canvas.begin_path()"},
        {"move_to", "canvas.move_to(0, 0)"},
        {"line_to", "canvas.line_to(10, 10)"},
        {"quad_to", "canvas.quad_to(5, 0, 10, 10)"},
        {"cubic_to", "canvas.cubic_to(3, 0, 7, 10, 10, 10)"},
        {"arc", "canvas.arc(5, 5, 4, 0, 3.14)"},
        {"close_path", "canvas.close_path()"},
        {"fill", "canvas.begin_path(); canvas.move_to(0, 0); canvas.line_to(10, 0); canvas.line_to(5, 10); canvas.close_path(); canvas.fill(theme.accent)"},
        {"stroke", "canvas.begin_path(); canvas.move_to(0, 0); canvas.line_to(10, 10); canvas.stroke(theme.accent, 1.5)"},
        {"polygon", "canvas.polygon({ 0, 0, 10, 0, 5, 10 }, theme.accent)"},
        {"polyline", "canvas.polyline({ 0, 0, 10, 10 }, theme.accent)"},
        {"line", "canvas.line(0, 0, 10, 10, theme.accent)"},
        {"bezier_cubic", "canvas.bezier_cubic(0, 0, 3, 2, 7, 2, 10, 0, theme.accent)"},
        {"bezier_quad", "canvas.bezier_quad(0, 0, 5, 4, 10, 0, theme.accent)"},
        {"rect", "canvas.rect(0, 0, 10, 10, theme.accent)"},
        {"rect_filled", "canvas.rect_filled(0, 0, 10, 10, theme.accent)"},
        {"rounded_rect", "canvas.rounded_rect(0, 0, 10, 10, 2, theme.accent)"},
        {"rounded_rect_filled", "canvas.rounded_rect_filled(0, 0, 10, 10, 2, theme.accent)"},
        {"circle", "canvas.circle(5, 5, 4, theme.accent)"},
        {"circle_filled", "canvas.circle_filled(5, 5, 4, theme.accent)"},
        {"ellipse", "canvas.ellipse(5, 5, 4, 3, theme.accent)"},
        {"ellipse_filled", "canvas.ellipse_filled(5, 5, 4, 3, theme.accent)"},
        {"text", "canvas.text(0, 0, \"hi\", theme.text)"},
        {"text_size", "local _w, _h = canvas.text_size(\"hi\")"},
        {"image", "canvas.image(0, 0, 10, 10, { 0, 1, 1, 0 }, 2, 2)"},
    };

    for (const CanvasCallCase& tc : allowed_cases) {
        CAPTURE(tc.name);
        const std::string src =
            "--!strict\n"
            "return {\n"
            "    draw = function(_ctx: UiContext): ()\n"
            "        if plot.begin(\"PlotCanvas\") then\n"
            "            " +
            std::string(tc.call_stmt) +
            "\n"
            "            plot.finish()\n"
            "        end\n"
            "    end,\n"
            "}\n";
        caliper_ui::UiVm vm;
        REQUIRE_MESSAGE(vm.load(src), vm.diagnostic().code << ": " << vm.diagnostic().message);
        RecordingBackend backend;
        caliper_ui::UiFrameInput input;
        const caliper_ui::UiFrameResult res = vm.frame(input, backend);
        CHECK_MESSAGE(res.ok(), res.error.code << ": " << res.error.message);
    }

    SUBCASE("canvas.input before canvas.reserve fails cleanly") {
        const std::string src = R"luau(
--!strict
return {
    draw = function(_ctx: UiContext): ()
        local _inp = canvas.input()
    end,
}
)luau";
        caliper_ui::UiVm vm;
        REQUIRE_MESSAGE(vm.load(src), vm.diagnostic().code << ": " << vm.diagnostic().message);
        RecordingBackend backend;
        caliper_ui::UiFrameInput input;
        const caliper_ui::UiFrameResult res = vm.frame(input, backend);
        CHECK_FALSE(res.ok());
        CHECK(res.error.code == caliper_codes::kProgramUiError);
    }
}

TEST_CASE("ui_piece: canvas.reserve and canvas.input handle hover, drag, clicks, double-click, wheel ownership, and mods") {
    HeadlessImGui ui;
    ImGuiErrorCounter errors;
    const caliper_ui::UiLookColors look = caliper_ui::sternbild_ui_look();

    const std::string src = R"luau(
--!strict
return {
    draw = function(_ctx: UiContext): ()
        local r, inp = canvas.reserve("pad", 200, 120)
        local inp2 = canvas.input()
        if not table.isfrozen(inp) or not table.isfrozen(inp.buttons_down) or
           not table.isfrozen(inp.buttons_clicked) or not table.isfrozen(inp.buttons_double_clicked) or
           not table.isfrozen(inp.buttons_released) or not table.isfrozen(inp.mods) then
            error("CanvasInput tables must be readonly")
        end
        if type(inp.down) ~= "boolean" or type(inp.clicked) ~= "boolean" or
           type(inp.double_clicked) ~= "boolean" or type(inp.released) ~= "boolean" then
            error("CanvasInput primary mouse fields must be booleans")
        end
        if inp2.hovered ~= inp.hovered or inp2.active ~= inp.active or inp2.x ~= inp.x or inp2.y ~= inp.y or
           inp2.clicked ~= inp.clicked or inp2.down ~= inp.down or
           inp2.double_clicked ~= inp.double_clicked or inp2.released ~= inp.released then
            error("canvas.input() diverged from canvas.reserve second return value")
        end
        canvas.rect_filled(r.x, r.y, r.w, r.h, theme.deep)
        local b_down = 0
        if inp.down then b_down = 1 end
        local b_clicked = 0
        if inp.clicked then b_clicked = 1 end
        local b_dbl = 0
        if inp.double_clicked then b_dbl = 1 end
        local b_rel = 0
        if inp.released then b_rel = 1 end
        state.set("snap", {
            inp.hovered and 1 or 0,
            inp.active and 1 or 0,
            inp.x,
            inp.y,
            inp.dx,
            inp.dy,
            inp.drag_x,
            inp.drag_y,
            inp.wheel,
            inp.wheel_x,
            inp.buttons_down.left and 1 or 0,
            inp.buttons_down.right and 1 or 0,
            inp.buttons_down.middle and 1 or 0,
            inp.buttons_clicked.left and 1 or 0,
            inp.buttons_clicked.right and 1 or 0,
            inp.buttons_clicked.middle and 1 or 0,
            inp.buttons_double_clicked.left and 1 or 0,
            inp.buttons_double_clicked.right and 1 or 0,
            inp.buttons_double_clicked.middle and 1 or 0,
            inp.buttons_released.left and 1 or 0,
            inp.buttons_released.right and 1 or 0,
            inp.buttons_released.middle and 1 or 0,
            inp.mods.ctrl and 1 or 0,
            inp.mods.shift and 1 or 0,
            inp.mods.alt and 1 or 0,
            inp.mods.super and 1 or 0,
            b_down,
            b_clicked,
            b_dbl,
            b_rel,
        })
    end,
}
)luau";

    caliper_ui::UiPanelHost host;
    host.set_piece("prog_canvas_inp", "sha256:canvas_inp", src);
    REQUIRE_MESSAGE(host.diagnostic().ok(), host.diagnostic().code << ": " << host.diagnostic().message);

    std::uint64_t frame_num = 0;
    auto run_frame = [&]() -> caliper_ui::UiPanelDrawOutput {
        ui.new_frame();
        ImGui::SetNextWindowPos(ImVec2(0.0f, 0.0f));
        ImGui::SetNextWindowSize(ImVec2(640.0f, 480.0f));
        ImGui::Begin("Canvas Host");
        caliper_ui::UiFrameInput input;
        input.frame = ++frame_num;
        const caliper_ui::UiPanelDrawOutput out =
            host.draw(ImVec2(20.0f, 40.0f), ImVec2(600.0f, 440.0f), input, look);
        ImGui::End();
        ui.end_frame();
        REQUIRE_MESSAGE(out.error.ok(), out.error.code << ": " << out.error.message);
        REQUIRE_FALSE(out.state_writes.empty());
        return out;
    };

    auto snap_at = [](const caliper_ui::UiPanelDrawOutput& out, std::size_t idx) -> double {
        REQUIRE(out.state_writes.size() == 1);
        REQUIRE(out.state_writes[0].value.is_array());
        REQUIRE(idx < out.state_writes[0].value.size());
        return out.state_writes[0].value[idx].get<double>();
    };

    ImGuiIO& io = ImGui::GetIO();

    // Frame 1: cursor outside canvas to obtain canvas rect.
    io.AddMousePosEvent(5.0f, 5.0f);
    const auto f1 = run_frame();
    REQUIRE(f1.widgets.size() == 1);
    REQUIRE(f1.widgets[0].kind == "canvas");
    const float rx = f1.widgets[0].rect[0];
    const float ry = f1.widgets[0].rect[1];
    const float rw = f1.widgets[0].rect[2];
    const float rh = f1.widgets[0].rect[3];
    CHECK(snap_at(f1, 0) == 0.0);   // hovered
    CHECK(snap_at(f1, 1) == 0.0);   // active
    CHECK(snap_at(f1, 26) == 0.0);  // down (idle -> false)
    CHECK(snap_at(f1, 27) == 0.0);  // clicked (idle -> false)
    CHECK(snap_at(f1, 28) == 0.0);  // double_clicked (idle -> false)
    CHECK(snap_at(f1, 29) == 0.0);  // released (idle -> false)

    // Frame 2: hover at local (50, 40).
    const float cx = rx + 50.0f;
    const float cy = ry + 40.0f;
    io.AddMousePosEvent(cx, cy);
    const auto f2 = run_frame();
    CHECK(snap_at(f2, 0) == 1.0);   // hovered
    CHECK(snap_at(f2, 1) == 0.0);   // active
    CHECK(snap_at(f2, 2) == doctest::Approx(50.0));
    CHECK(snap_at(f2, 3) == doctest::Approx(40.0));
    CHECK(snap_at(f2, 26) == 0.0);  // down (idle -> false)
    CHECK(snap_at(f2, 27) == 0.0);  // clicked (idle -> false)
    CHECK(snap_at(f2, 28) == 0.0);  // double_clicked (idle -> false)
    CHECK(snap_at(f2, 29) == 0.0);  // released (idle -> false)

    // Frame 2b: verify all 4 modifier keys report accurately while hovering (separate from
    // Left press because macOS ConfigMacOSXBehaviors swaps Ctrl/Super and aliases Super+Left -> Right).
    io.AddKeyEvent(ImGuiMod_Ctrl, true);
    io.AddKeyEvent(ImGuiMod_Shift, true);
    io.AddKeyEvent(ImGuiMod_Alt, true);
    io.AddKeyEvent(ImGuiMod_Super, true);
    const auto f2_mods = run_frame();
    CHECK(snap_at(f2_mods, 0) == 1.0);   // hovered
    CHECK(snap_at(f2_mods, 22) == 1.0);  // ctrl
    CHECK(snap_at(f2_mods, 23) == 1.0);  // shift
    CHECK(snap_at(f2_mods, 24) == 1.0);  // alt
    CHECK(snap_at(f2_mods, 25) == 1.0);  // super

    // Release Ctrl and Super before testing Left-button drag across all platforms.
    io.AddKeyEvent(ImGuiMod_Ctrl, false);
    io.AddKeyEvent(ImGuiMod_Super, false);
    run_frame();

    // Frame 3: press left button with Shift/Alt held.
    io.AddMouseButtonEvent(ImGuiMouseButton_Left, true);
    const auto f3 = run_frame();
    CHECK(snap_at(f3, 0) == 1.0);   // hovered
    CHECK(snap_at(f3, 1) == 1.0);   // active
    CHECK(snap_at(f3, 10) == 1.0);  // buttons_down.left
    CHECK(snap_at(f3, 26) == 1.0);  // down
    CHECK(snap_at(f3, 27) == 0.0);  // clicked
    CHECK(snap_at(f3, 22) == 0.0);  // ctrl
    CHECK(snap_at(f3, 23) == 1.0);  // shift
    CHECK(snap_at(f3, 24) == 1.0);  // alt
    CHECK(snap_at(f3, 25) == 0.0);  // super

    // Frame 4: drag +20, +15 while still inside canvas.
    io.AddMousePosEvent(cx + 20.0f, cy + 15.0f);
    const auto f4 = run_frame();
    CHECK(snap_at(f4, 0) == 1.0);   // hovered
    CHECK(snap_at(f4, 1) == 1.0);   // active
    CHECK(snap_at(f4, 4) == doctest::Approx(20.0));  // dx
    CHECK(snap_at(f4, 5) == doctest::Approx(15.0));  // dy
    CHECK(snap_at(f4, 6) == doctest::Approx(20.0));  // drag_x
    CHECK(snap_at(f4, 7) == doctest::Approx(15.0));  // drag_y

    // Frame 5: drag outside canvas bounds -> hovered=false, active=true, down=true.
    const float out_x = rx + rw + 60.0f;
    const float out_y = ry + rh + 50.0f;
    io.AddMousePosEvent(out_x, out_y);
    const auto f5 = run_frame();
    CHECK(snap_at(f5, 0) == 0.0);   // hovered
    CHECK(snap_at(f5, 1) == 1.0);   // active
    CHECK(snap_at(f5, 10) == 1.0);  // buttons_down.left
    CHECK(snap_at(f5, 26) == 1.0);  // down
    CHECK(snap_at(f5, 6) == doctest::Approx(out_x - cx));
    CHECK(snap_at(f5, 7) == doctest::Approx(out_y - cy));

    // Frame 6: release outside canvas -> active=false, released=true, clicked=false.
    io.AddMouseButtonEvent(ImGuiMouseButton_Left, false);
    io.AddKeyEvent(ImGuiMod_Ctrl, false);
    io.AddKeyEvent(ImGuiMod_Shift, false);
    io.AddKeyEvent(ImGuiMod_Alt, false);
    io.AddKeyEvent(ImGuiMod_Super, false);
    const auto f6 = run_frame();
    CHECK(snap_at(f6, 0) == 0.0);   // hovered
    CHECK(snap_at(f6, 1) == 0.0);   // active
    CHECK(snap_at(f6, 13) == 0.0);  // buttons_clicked.left == false
    CHECK(snap_at(f6, 19) == 1.0);  // buttons_released.left == true
    CHECK(snap_at(f6, 26) == 0.0);  // down == false
    CHECK(snap_at(f6, 27) == 0.0);  // clicked == false
    CHECK(snap_at(f6, 29) == 1.0);  // released == true

    // Clean left, right, and middle clicks inside canvas (at a distinct point > MouseDoubleClickMaxDist
    // from the prior drag start so the first left press starts a fresh click sequence).
    io.AddMousePosEvent(cx + 30.0f, cy + 20.0f);
    run_frame();  // settle hover

    // Left click (and follow immediately with a 2nd press for double-click).
    io.AddMouseButtonEvent(ImGuiMouseButton_Left, true);
    const auto fl_down = run_frame();
    CHECK(snap_at(fl_down, 1) == 1.0);
    CHECK(snap_at(fl_down, 10) == 1.0);  // buttons_down.left
    CHECK(snap_at(fl_down, 26) == 1.0);  // down
    CHECK(snap_at(fl_down, 27) == 0.0);  // clicked

    io.AddMouseButtonEvent(ImGuiMouseButton_Left, false);
    const auto fl_up = run_frame();
    CHECK(snap_at(fl_up, 13) == 1.0);  // buttons_clicked.left
    CHECK(snap_at(fl_up, 19) == 1.0);  // buttons_released.left
    CHECK(snap_at(fl_up, 27) == 1.0);  // clicked
    CHECK(snap_at(fl_up, 29) == 1.0);  // released

    io.AddMouseButtonEvent(ImGuiMouseButton_Left, true);
    const auto fl_dbl = run_frame();
    CHECK(snap_at(fl_dbl, 16) == 1.0);  // buttons_double_clicked.left
    CHECK(snap_at(fl_dbl, 28) == 1.0);  // double_clicked
    io.AddMouseButtonEvent(ImGuiMouseButton_Left, false);
    run_frame();

    // Right click: buttons_*.right fires, primary (left) booleans stay false.
    io.AddMouseButtonEvent(ImGuiMouseButton_Right, true);
    const auto fr_down = run_frame();
    CHECK(snap_at(fr_down, 11) == 1.0);  // buttons_down.right
    CHECK(snap_at(fr_down, 26) == 0.0);  // down (left) stays false
    io.AddMouseButtonEvent(ImGuiMouseButton_Right, false);
    const auto fr_up = run_frame();
    CHECK(snap_at(fr_up, 14) == 1.0);  // buttons_clicked.right
    CHECK(snap_at(fr_up, 20) == 1.0);  // buttons_released.right
    CHECK(snap_at(fr_up, 27) == 0.0);  // clicked (left) stays false
    CHECK(snap_at(fr_up, 29) == 0.0);  // released (left) stays false

    // Middle click: buttons_*.middle fires, primary (left) booleans stay false.
    io.AddMouseButtonEvent(ImGuiMouseButton_Middle, true);
    const auto fm_down = run_frame();
    CHECK(snap_at(fm_down, 12) == 1.0);  // buttons_down.middle
    CHECK(snap_at(fm_down, 26) == 0.0);  // down (left) stays false
    io.AddMouseButtonEvent(ImGuiMouseButton_Middle, false);
    const auto fm_up = run_frame();
    CHECK(snap_at(fm_up, 15) == 1.0);  // buttons_clicked.middle
    CHECK(snap_at(fm_up, 21) == 1.0);  // buttons_released.middle
    CHECK(snap_at(fm_up, 27) == 0.0);  // clicked (left) stays false
    CHECK(snap_at(fm_up, 29) == 0.0);  // released (left) stays false

    CHECK_MESSAGE(errors.count == 0, errors.first_message);

    SUBCASE("canvas claims mouse wheel ownership inside ui.scroll so scroll Y stays 0") {
        const std::string scroll_src = R"luau(
--!strict
return {
    draw = function(_ctx: UiContext): ()
        ui.scroll("WheelScroll", 300, 120, function(): ()
            local r, inp = canvas.reserve("wheel_canvas", 240, 90)
            canvas.rect_filled(r.x, r.y, r.w, r.h, theme.deep)
            ui.dummy(240, 400)
            state.set("w", { r.y, inp.hovered and 1 or 0, inp.wheel, inp.wheel_x })
        end)
    end,
}
)luau";
        caliper_ui::UiPanelHost shost;
        shost.set_piece("prog_wheel_scroll", "sha256:wheel_scroll", scroll_src);
        REQUIRE_MESSAGE(shost.diagnostic().ok(), shost.diagnostic().code << ": " << shost.diagnostic().message);

        auto run_scroll_frame = [&]() -> caliper_ui::UiPanelDrawOutput {
            ui.new_frame();
            ImGui::SetNextWindowPos(ImVec2(0.0f, 0.0f));
            ImGui::SetNextWindowSize(ImVec2(640.0f, 480.0f));
            ImGui::Begin("Scroll Wheel Host");
            caliper_ui::UiFrameInput input;
            input.frame = ++frame_num;
            const caliper_ui::UiPanelDrawOutput out =
                shost.draw(ImVec2(20.0f, 40.0f), ImVec2(600.0f, 440.0f), input, look);
            ImGui::End();
            ui.end_frame();
            REQUIRE_MESSAGE(out.error.ok(), out.error.code << ": " << out.error.message);
            return out;
        };

        // Frame 1: discover canvas rect.
        io.AddMousePosEvent(5.0f, 5.0f);
        const auto sf1 = run_scroll_frame();
        REQUIRE(sf1.widgets.size() == 1);
        const float scx = sf1.widgets[0].rect[0] + 40.0f;
        const float scy = sf1.widgets[0].rect[1] + 40.0f;
        const double initial_ry = sf1.state_writes[0].value[0].get<double>();

        // Frame 2: hover canvas so SetItemKeyOwner claims wheel for next frame.
        io.AddMousePosEvent(scx, scy);
        const auto sf2 = run_scroll_frame();
        CHECK(sf2.state_writes[0].value[1].get<double>() == 1.0);

        // Frame 3: send wheel event while hovered -> canvas gets wheel and scroll stays at y=0.
        io.AddMouseWheelEvent(0.5f, -2.0f);
        const auto sf3 = run_scroll_frame();
        CHECK(sf3.state_writes[0].value[1].get<double>() == 1.0);
        CHECK(sf3.state_writes[0].value[2].get<double>() == doctest::Approx(-2.0));
        CHECK(sf3.state_writes[0].value[3].get<double>() == doctest::Approx(0.5));
        CHECK(sf3.state_writes[0].value[0].get<double>() == doctest::Approx(initial_ry));

        // Frame 4: verify child window scroll Y remained 0 after the wheel frame.
        const auto sf4 = run_scroll_frame();
        CHECK(sf4.state_writes[0].value[0].get<double>() == doctest::Approx(initial_ry));
        CHECK_MESSAGE(errors.count == 0, errors.first_message);
    }
}

TEST_CASE("ui_piece: plot interaction, drag tools, coordinate conversion, limits, and plot draw list") {
    HeadlessImGui ui;
    ImGuiErrorCounter errors;
    const caliper_ui::UiLookColors look = caliper_ui::sternbild_ui_look();

    const std::string src = R"luau(
--!strict
local lx_val: number = 2.0
local ly_val: number = 8.0
local pt_x: number = 3.0
local pt_y: number = 3.0
local rx1: number = 6.0
local ry1: number = 1.0
local rx2: number = 9.0
local ry2: number = 4.0

return {
    draw = function(_ctx: UiContext): ()
        -- Outside plot, query APIs return safe defaults.
        local oc, ox, oy = plot.clicked()
        local odc, _, _ = plot.double_clicked()
        local opx, opy = plot.plot_to_pixels(1.0, 2.0)
        local oqx, oqy = plot.pixels_to_plot(10.0, 20.0)
        local olim = plot.limits()
        if oc or odc or ox ~= 0 or oy ~= 0 or opx ~= 0 or opy ~= 0 or oqx ~= 0 or oqy ~= 0 or olim.x_max ~= 1 then
            error("unexpected outside-plot query defaults")
        end

        if plot.begin("InteractivePlot", {
            width = 360,
            height = 240,
            x_min = 0.0,
            x_max = 10.0,
            y_min = 0.0,
            y_max = 10.0,
            legend = false,
        }) then
            plot.line("ref", { 0.0, 10.0 }, { 0.0, 10.0 })

            local lim = plot.limits()
            if not table.isfrozen(lim) then
                error("plot.limits table must be readonly")
            end

            local p5x, p5y = plot.plot_to_pixels(5.0, 5.0)
            local rt_x, rt_y = plot.pixels_to_plot(p5x, p5y)
            local p2x, p2y = plot.plot_to_pixels(2.0, 5.0)
            local p7x, p7y = plot.plot_to_pixels(7.0, 5.0)
            local p3x, p3y = plot.plot_to_pixels(3.0, 3.0)
            local p8x, p8y = plot.plot_to_pixels(8.0, 7.0)
            local p4x, p4y = plot.plot_to_pixels(4.0, 6.0)
            local ply_x, ply_y = plot.plot_to_pixels(5.0, 8.0)

            -- Draw custom overlay primitives including negative w/h rect.
            plot.draw_line(p2x, p2y, p7x, p7y, theme.accent, 1.5)
            plot.draw_rect(p7x, p7y, p2x - p7x, -20.0, theme.rule, 1.0)
            plot.draw_rect_filled(p7x, p7y, -12.0, -12.0, theme.with_alpha(theme.accent, 96))
            plot.draw_circle(p5x, p5y, 10.0, theme.warning, 1.5)
            plot.draw_circle_filled(p5x, p5y, 4.0, theme.status_run)
            plot.draw_text(p5x + 6, p5y - 6, "center", theme.text, true)

            local next_lx, lx_ch = plot.drag_line_x("vline_a", lx_val, { color = theme.accent, thickness = 2.0, no_fit = true })
            if lx_ch then lx_val = next_lx end
            local next_ly, ly_ch = plot.drag_line_y(11, ly_val, { thickness = 2.0, no_fit = true })
            if ly_ch then ly_val = next_ly end
            local next_px, next_py, pt_ch = plot.drag_point("pt_a", pt_x, pt_y, { size = 6.0, no_fit = true })
            if pt_ch then pt_x = next_px; pt_y = next_py end
            local nrx1, nry1, nrx2, nry2, rc_ch = plot.drag_rect("rc_a", rx1, ry1, rx2, ry2, { no_fit = true })
            if rc_ch then rx1 = nrx1; ry1 = nry1; rx2 = nrx2; ry2 = nry2 end

            local cl, clx, cly = plot.clicked("left")
            local cr, crx, cry = plot.clicked("right")
            local dcl, dclx, dcly = plot.double_clicked(0)

            state.set("plot_snap", {
                lim.x_min, lim.x_max, lim.y_min, lim.y_max,
                rt_x, rt_y,
                p2x, p2y, p7x, p7y,
                p3x, p3y, p8x, p8y,
                p4x, p4y, ply_x, ply_y,
                lx_val, lx_ch and 1 or 0,
                ly_val, ly_ch and 1 or 0,
                pt_x, pt_y, pt_ch and 1 or 0,
                rc_ch and 1 or 0,
                cl and 1 or 0, clx, cly,
                cr and 1 or 0, crx, cry,
                dcl and 1 or 0, dclx, dcly,
            })

            plot.finish()
        end
    end,
}
)luau";

    caliper_ui::UiPanelHost host;
    host.set_piece("prog_plot_interact", "sha256:plot_interact", src);
    REQUIRE_MESSAGE(host.diagnostic().ok(), host.diagnostic().code << ": " << host.diagnostic().message);

    std::uint64_t frame_num = 0;
    auto run_frame = [&]() -> caliper_ui::UiPanelDrawOutput {
        ui.new_frame();
        ImGui::SetNextWindowPos(ImVec2(0.0f, 0.0f));
        ImGui::SetNextWindowSize(ImVec2(640.0f, 480.0f));
        ImGui::Begin("Plot Host");
        caliper_ui::UiFrameInput input;
        input.frame = ++frame_num;
        const caliper_ui::UiPanelDrawOutput out =
            host.draw(ImVec2(20.0f, 40.0f), ImVec2(600.0f, 440.0f), input, look);
        ImGui::End();
        ui.end_frame();
        REQUIRE_MESSAGE(out.error.ok(), out.error.code << ": " << out.error.message);
        REQUIRE(out.state_writes.size() == 1);
        return out;
    };

    auto v = [](const caliper_ui::UiPanelDrawOutput& out, std::size_t idx) -> double {
        return out.state_writes[0].value[idx].get<double>();
    };

    ImGuiIO& io = ImGui::GetIO();
    io.AddMousePosEvent(5.0f, 5.0f);
    const auto f1 = run_frame();

    // Verify limits and plot_to_pixels <-> pixels_to_plot round-trip + draw primitives.
    CHECK(f1.canvas_primitives_drawn == 6);
    CHECK(v(f1, 0) == doctest::Approx(0.0));
    CHECK(v(f1, 1) == doctest::Approx(10.0));
    CHECK(v(f1, 2) == doctest::Approx(0.0));
    CHECK(v(f1, 3) == doctest::Approx(10.0));
    CHECK(v(f1, 4) == doctest::Approx(5.0).epsilon(1e-3));
    CHECK(v(f1, 5) == doctest::Approx(5.0).epsilon(1e-3));

    const float p2x = static_cast<float>(v(f1, 6));
    const float p2y = static_cast<float>(v(f1, 7));
    const float p7x = static_cast<float>(v(f1, 8));
    const float p3x = static_cast<float>(v(f1, 10));
    const float p3y = static_cast<float>(v(f1, 11));
    const float p8x = static_cast<float>(v(f1, 12));
    const float p8y = static_cast<float>(v(f1, 13));
    const float p4x = static_cast<float>(v(f1, 14));
    const float p4y = static_cast<float>(v(f1, 15));

    // Click inside empty plot space at (4.0, 6.0): left click + double-click + right click.
    io.AddMousePosEvent(p4x, p4y);
    run_frame();  // hover plot

    io.AddMouseButtonEvent(ImGuiMouseButton_Left, true);
    run_frame();
    io.AddMouseButtonEvent(ImGuiMouseButton_Left, false);
    const auto fc_left = run_frame();
    CHECK(v(fc_left, 26) == 1.0);  // plot.clicked("left")
    CHECK(v(fc_left, 27) == doctest::Approx(4.0).epsilon(0.15));
    CHECK(v(fc_left, 28) == doctest::Approx(6.0).epsilon(0.15));

    // Double-click at (4.0, 6.0).
    io.AddMouseButtonEvent(ImGuiMouseButton_Left, true);
    const auto fdc_left = run_frame();
    CHECK(v(fdc_left, 32) == 1.0);  // plot.double_clicked(0)
    CHECK(v(fdc_left, 33) == doctest::Approx(4.0).epsilon(0.15));
    CHECK(v(fdc_left, 34) == doctest::Approx(6.0).epsilon(0.15));
    io.AddMouseButtonEvent(ImGuiMouseButton_Left, false);
    run_frame();

    // Right click at (4.0, 6.0).
    io.AddMouseButtonEvent(ImGuiMouseButton_Right, true);
    run_frame();
    io.AddMouseButtonEvent(ImGuiMouseButton_Right, false);
    const auto fc_right = run_frame();
    CHECK(v(fc_right, 29) == 1.0);  // plot.clicked("right")
    CHECK(v(fc_right, 30) == doctest::Approx(4.0).epsilon(0.15));
    CHECK(v(fc_right, 31) == doctest::Approx(6.0).epsilon(0.15));

    // Drag drag_line_x from x=2.0 to x=7.0 -> changed == true, lx_val ~= 7.0, plot.clicked suppressed.
    io.AddMousePosEvent(p2x, p2y);
    run_frame();
    io.AddMouseButtonEvent(ImGuiMouseButton_Left, true);
    run_frame();
    io.AddMousePosEvent(p7x, p2y);
    const auto fdrag_lx = run_frame();
    CHECK(v(fdrag_lx, 19) == 1.0);  // lx_ch
    CHECK(v(fdrag_lx, 18) == doctest::Approx(7.0).epsilon(0.2));
    io.AddMouseButtonEvent(ImGuiMouseButton_Left, false);
    const auto fdrag_lx_rel = run_frame();
    CHECK(v(fdrag_lx_rel, 26) == 0.0);  // plot.clicked suppressed on tool release

    // Drag drag_point from (3.0, 3.0) to (8.0, 7.0) -> changed == true, pt ~= (8.0, 7.0).
    io.AddMousePosEvent(p3x, p3y);
    run_frame();
    io.AddMouseButtonEvent(ImGuiMouseButton_Left, true);
    run_frame();
    io.AddMousePosEvent(p8x, p8y);
    const auto fdrag_pt = run_frame();
    CHECK(v(fdrag_pt, 24) == 1.0);  // pt_ch
    CHECK(v(fdrag_pt, 22) == doctest::Approx(8.0).epsilon(0.2));
    CHECK(v(fdrag_pt, 23) == doctest::Approx(7.0).epsilon(0.2));
    io.AddMouseButtonEvent(ImGuiMouseButton_Left, false);
    run_frame();

    CHECK_MESSAGE(errors.count == 0, errors.first_message);

    SUBCASE("plot drag tools and plot.draw_* outside plot.begin fail with program.ui_error") {
        const char* bad_calls[] = {
            "local _x, _c = plot.drag_line_x(\"a\", 1.0)",
            "local _y, _c = plot.drag_line_y(\"a\", 1.0)",
            "local _x, _y, _c = plot.drag_point(\"a\", 1.0, 2.0)",
            "local _a, _b, _c, _d, _e = plot.drag_rect(\"a\", 0, 0, 1, 1)",
            "plot.draw_line(0, 0, 10, 10, theme.accent)",
            "plot.draw_rect(0, 0, 10, 10, theme.accent)",
            "plot.draw_rect_filled(0, 0, 10, 10, theme.accent)",
            "plot.draw_circle(5, 5, 4, theme.accent)",
            "plot.draw_circle_filled(5, 5, 4, theme.accent)",
            "plot.draw_text(5, 5, \"x\", theme.text)",
        };
        for (const char* stmt : bad_calls) {
            const std::string bad_src =
                "--!strict\nreturn {\n    draw = function(_ctx: UiContext): ()\n        " +
                std::string(stmt) + "\n    end,\n}\n";
            caliper_ui::UiVm vm;
            REQUIRE_MESSAGE(vm.load(bad_src), vm.diagnostic().code << ": " << vm.diagnostic().message);
            RecordingBackend backend;
            caliper_ui::UiFrameInput input;
            const caliper_ui::UiFrameResult res = vm.frame(input, backend);
            CHECK_FALSE(res.ok());
            CHECK(res.error.code == caliper_codes::kProgramUiError);
        }
    }
}

TEST_CASE("ui_piece: plot.heatmap supports TensorData, arrays, colormaps, validation, and cell caps") {
    HeadlessImGui ui;
    ImGuiErrorCounter errors;
    const caliper_ui::UiLookColors look = caliper_ui::sternbild_ui_look();

    SUBCASE("renders 10x10 TensorData and raw array heatmaps with magma and rdbu colormaps") {
        const std::string src = R"luau(
--!strict
return {
    draw = function(_ctx: UiContext): ()
        local t = sources.tensor("mat")
        if t == nil then
            error("missing mat tensor")
        end
        -- Standalone TensorData heatmap (auto-opened plot) with magma colormap.
        plot.heatmap("TensorMap", t, { colormap = "magma", scale_min = 0.0, scale_max = 99.0 })

        -- Explicit plot with array heatmap, rdbu colormap, labels, and col_major.
        local vals: { number } = {}
        for i = 1, 16 do
            vals[i] = (i - 8.5) / 8.0
        end
        if plot.begin("ArrayMap", { height = 180, x_min = 0, x_max = 4, y_min = 0, y_max = 4 }) then
            plot.heatmap("grid", vals, 4, 4, {
                colormap = "rdbu",
                scale_min = -1.0,
                scale_max = 1.0,
                label_format = "%.1f",
                col_major = true,
            })
            plot.finish()
        end
    end,
}
)luau";

        caliper_ui::UiPanelHost host;
        host.set_piece("prog_heatmap", "sha256:heatmap", src);
        REQUIRE_MESSAGE(host.diagnostic().ok(), host.diagnostic().code << ": " << host.diagnostic().message);

        caliper_ui::UiTensorData mat;
        mat.shape = {10, 10};
        mat.dtype = "f32";
        mat.values.resize(100);
        for (int i = 0; i < 100; ++i)
            mat.values[static_cast<std::size_t>(i)] = static_cast<double>(i);

        ui.new_frame();
        ImGui::SetNextWindowPos(ImVec2(0.0f, 0.0f));
        ImGui::SetNextWindowSize(ImVec2(720.0f, 520.0f));
        ImGui::Begin("Heatmap Host");
        caliper_ui::UiFrameInput input;
        input.frame = 1;
        input.tensors["mat"] = std::move(mat);
        const caliper_ui::UiPanelDrawOutput out =
            host.draw(ImVec2(10.0f, 30.0f), ImVec2(700.0f, 500.0f), input, look);
        ImGui::End();
        ImGui::Render();

        CHECK_FALSE(out.error_card);
        CHECK_MESSAGE(out.error.ok(), out.error.code << ": " << out.error.message);
        CHECK(out.plot_points_drawn == 116);
        CHECK(ImGui::GetDrawData() != nullptr);
        CHECK(ImGui::GetDrawData()->TotalVtxCount > 0);
        CHECK_MESSAGE(errors.count == 0, errors.first_message);
    }

    SUBCASE("unknown colormap and unsafe label_format fail cleanly with program.ui_error") {
        const char* bad_sources[] = {
            "--!strict\nreturn {\n    draw = function(_ctx: UiContext): ()\n"
            "        plot.heatmap(\"bad_cmap\", { 1, 2, 3, 4 }, 2, 2, { colormap = \"rainbow\" })\n"
            "    end,\n}\n",
            "--!strict\nreturn {\n    draw = function(_ctx: UiContext): ()\n"
            "        plot.heatmap(\"bad_fmt_s\", { 1, 2, 3, 4 }, 2, 2, { label_format = \"%s\" })\n"
            "    end,\n}\n",
            "--!strict\nreturn {\n    draw = function(_ctx: UiContext): ()\n"
            "        plot.heatmap(\"bad_fmt_n\", { 1, 2, 3, 4 }, 2, 2, { label_format = \"%n\" })\n"
            "    end,\n}\n",
            "--!strict\nreturn {\n    draw = function(_ctx: UiContext): ()\n"
            "        plot.heatmap(\"bad_fmt_d\", { 1, 2, 3, 4 }, 2, 2, { label_format = \"%d\" })\n"
            "    end,\n}\n",
        };
        for (const char* bad_src : bad_sources) {
            caliper_ui::UiVm vm;
            REQUIRE_MESSAGE(vm.load(bad_src), vm.diagnostic().code << ": " << vm.diagnostic().message);
            RecordingBackend backend;
            caliper_ui::UiFrameInput input;
            const caliper_ui::UiFrameResult res = vm.frame(input, backend);
            CHECK_FALSE(res.ok());
            CHECK(res.error.code == caliper_codes::kProgramUiError);
        }
    }

    SUBCASE("exceeding kHeatmapCellsMax triggers program.ui_over_limits") {
        const std::string over_src = R"luau(
--!strict
return {
    draw = function(_ctx: UiContext): ()
        local t = sources.tensor("huge")
        if t ~= nil then
            plot.heatmap("Huge", t)
        end
    end,
}
)luau";
        caliper_ui::UiVm vm;
        caliper_ui::UiFrameLimits lim;
        lim.max_frame_ms = 5000.0;
        lim.max_heatmap_cells = 64;
        REQUIRE_MESSAGE(vm.load(over_src, lim), vm.diagnostic().code << ": " << vm.diagnostic().message);

        RecordingBackend backend;
        caliper_ui::UiFrameInput input;
        caliper_ui::UiTensorData huge;
        huge.shape = {9, 8};  // 72 > 64
        huge.dtype = "f32";
        huge.values.assign(72, 1.0);
        input.tensors["huge"] = std::move(huge);

        const caliper_ui::UiFrameResult res = vm.frame(input, backend);
        CHECK_FALSE(res.ok());
        CHECK(res.error.code == caliper_codes::kProgramUiOverLimits);
    }
}

TEST_CASE("ui_piece: ui.image and canvas.image render small tensors, report tex_x/tex_y, and enforce pixel caps") {
    HeadlessImGui ui;
    ImGuiErrorCounter errors;
    const caliper_ui::UiLookColors look = caliper_ui::sternbild_ui_look();

    SUBCASE("rasterizes [28,28], [1,28,28], [4,4,3], [3,4,4], and [3,6,6] CHW cleanly and tracks tex_x/tex_y") {
        const std::string src = R"luau(
--!strict
return {
    draw = function(_ctx: UiContext): ()
        local t28 = sources.tensor("t28")
        local t128 = sources.tensor("t128")
        local thwc = sources.tensor("thwc")
        local t344 = sources.tensor("t344")
        local tchw = sources.tensor("tchw")
        if not t28 or not t128 or not thwc or not t344 or not tchw then
            error("missing image tensors")
        end

        local inp = ui.image("digit", t28, { width = 112, height = 112, colormap = "greys", min = 0.0, max = 1.0 })
        if not table.isfrozen(inp) or not table.isfrozen(inp.buttons_down) or
           not table.isfrozen(inp.buttons_clicked) or not table.isfrozen(inp.buttons_double_clicked) or
           not table.isfrozen(inp.buttons_released) or not table.isfrozen(inp.mods) then
            error("ImageInput tables must be readonly")
        end
        if type(inp.down) ~= "boolean" or type(inp.clicked) ~= "boolean" or
           type(inp.double_clicked) ~= "boolean" or type(inp.released) ~= "boolean" then
            error("ImageInput primary mouse fields must be booleans")
        end
        local _i2 = ui.image("digit_1hw", t128, { width = 56, height = 56, colormap = "viridis" })
        local _i3 = ui.image("rgb_hwc", thwc, { width = 32, height = 32 })
        local _i4 = ui.image("t_344", t344, { width = 32, height = 24 })
        local _i5 = ui.image("rgb_chw", tchw, { width = 36, height = 36 })

        local r = canvas.reserve("img_canvas", 140, 80)
        canvas.image(r.x + 4, r.y + 4, 48, 48, t28, { colormap = "magma", border = true })
        canvas.image(r.x + 60, r.y + 4, 48, 48, tchw, { border = false })
        canvas.image(r.x + 112, r.y + 4, 24, 24, { 0.0, 0.5, 0.5, 1.0 }, 2, 2, { colormap = "viridis" })

        local b_down = 0
        if inp.down then b_down = 1 end
        local b_clicked = 0
        if inp.clicked then b_clicked = 1 end
        local b_dbl = 0
        if inp.double_clicked then b_dbl = 1 end
        local b_rel = 0
        if inp.released then b_rel = 1 end
        state.set("img_hover", {
            inp.hovered and 1 or 0,
            inp.tex_x ~= nil and inp.tex_x or -1,
            inp.tex_y ~= nil and inp.tex_y or -1,
            b_down,
            b_clicked,
            b_dbl,
            b_rel,
            inp.buttons_down.left and 1 or 0,
            inp.buttons_clicked.left and 1 or 0,
            inp.buttons_double_clicked.left and 1 or 0,
            inp.buttons_released.left and 1 or 0,
            inp.buttons_clicked.right and 1 or 0,
            inp.buttons_clicked.middle and 1 or 0,
        })
    end,
}
)luau";

        caliper_ui::UiPanelHost host;
        caliper_ui::UiFrameLimits lim;
        lim.max_frame_ms = 5000.0;
        host.set_piece("prog_images", "sha256:images", src, lim);
        REQUIRE_MESSAGE(host.diagnostic().ok(), host.diagnostic().code << ": " << host.diagnostic().message);

        caliper_ui::UiFrameInput base_input;
        {
            caliper_ui::UiTensorData t28;
            t28.shape = {28, 28};
            t28.dtype = "f32";
            t28.values.resize(28 * 28);
            for (int r = 0; r < 28; ++r) {
                for (int c = 0; c < 28; ++c)
                    t28.values[static_cast<std::size_t>(r * 28 + c)] = static_cast<double>(c) / 27.0;
            }
            caliper_ui::UiTensorData t128 = t28;
            t128.shape = {1, 28, 28};
            base_input.tensors["t28"] = std::move(t28);
            base_input.tensors["t128"] = std::move(t128);

            caliper_ui::UiTensorData thwc;
            thwc.shape = {4, 4, 3};
            thwc.dtype = "f32";
            thwc.values.assign(4 * 4 * 3, 0.5);
            base_input.tensors["thwc"] = std::move(thwc);

            caliper_ui::UiTensorData t344;
            t344.shape = {3, 4, 4};
            t344.dtype = "f32";
            t344.values.assign(3 * 4 * 4, 0.75);
            base_input.tensors["t344"] = std::move(t344);

            caliper_ui::UiTensorData tchw;
            tchw.shape = {3, 6, 6};
            tchw.dtype = "f32";
            tchw.values.assign(3 * 6 * 6, 0.25);
            base_input.tensors["tchw"] = std::move(tchw);
        }

        std::uint64_t frame_num = 0;
        auto run_frame = [&]() -> caliper_ui::UiPanelDrawOutput {
            ui.new_frame();
            ImGui::SetNextWindowPos(ImVec2(0.0f, 0.0f));
            ImGui::SetNextWindowSize(ImVec2(720.0f, 520.0f));
            ImGui::Begin("Image Host");
            caliper_ui::UiFrameInput input = base_input;
            input.frame = ++frame_num;
            const caliper_ui::UiPanelDrawOutput out =
                host.draw(ImVec2(10.0f, 30.0f), ImVec2(700.0f, 500.0f), input, look);
            ImGui::End();
            ImGui::Render();
            REQUIRE_MESSAGE(out.error.ok(), out.error.code << ": " << out.error.message);
            return out;
        };

        ImGuiIO& io = ImGui::GetIO();

        // Frame 1: not hovered -> tex_x and tex_y are nil (reported as -1).
        io.AddMousePosEvent(5.0f, 5.0f);
        const auto f1 = run_frame();
        REQUIRE(!f1.widgets.empty());
        CHECK(f1.widgets[0].kind == "image");
        CHECK(f1.widgets[0].label == "digit");
        CHECK(f1.widgets[0].rect[2] == doctest::Approx(112.0f));
        CHECK(f1.widgets[0].rect[3] == doctest::Approx(112.0f));
        CHECK(f1.state_writes[0].value[0].get<double>() == 0.0);
        CHECK(f1.state_writes[0].value[1].get<double>() == -1.0);
        CHECK(f1.state_writes[0].value[2].get<double>() == -1.0);
        CHECK(f1.state_writes[0].value[3].get<double>() == 0.0);  // down (idle -> false)
        CHECK(f1.state_writes[0].value[4].get<double>() == 0.0);  // clicked (idle -> false)
        CHECK(f1.state_writes[0].value[5].get<double>() == 0.0);  // double_clicked (idle -> false)
        CHECK(f1.state_writes[0].value[6].get<double>() == 0.0);  // released (idle -> false)
        CHECK(ImGui::GetDrawData() != nullptr);
        CHECK(ImGui::GetDrawData()->TotalVtxCount > 0);

        // Frame 2: hover over texel (10, 15) inside the 112x112 (4x scaled) 28x28 image.
        const float ix = f1.widgets[0].rect[0] + 10.0f * 4.0f + 2.0f;
        const float iy = f1.widgets[0].rect[1] + 15.0f * 4.0f + 2.0f;
        io.AddMousePosEvent(ix, iy);
        const auto f2 = run_frame();
        CHECK(f2.state_writes[0].value[0].get<double>() == 1.0);
        CHECK(f2.state_writes[0].value[1].get<double>() == 10.0);
        CHECK(f2.state_writes[0].value[2].get<double>() == 15.0);
        CHECK(f2.state_writes[0].value[3].get<double>() == 0.0);  // down (idle -> false)
        CHECK(f2.state_writes[0].value[4].get<double>() == 0.0);  // clicked (idle -> false)
        CHECK(f2.state_writes[0].value[5].get<double>() == 0.0);  // double_clicked (idle -> false)
        CHECK(f2.state_writes[0].value[6].get<double>() == 0.0);  // released (idle -> false)

        // Frame 3-5: left press, release (click), and second press (double-click) on ImageInput.
        io.AddMouseButtonEvent(ImGuiMouseButton_Left, true);
        const auto f3 = run_frame();
        REQUIRE(!f3.state_writes.empty());
        CHECK(f3.state_writes[0].value[3].get<double>() == 1.0);  // down
        CHECK(f3.state_writes[0].value[4].get<double>() == 0.0);  // clicked
        CHECK(f3.state_writes[0].value[7].get<double>() == 1.0);  // buttons_down.left

        io.AddMouseButtonEvent(ImGuiMouseButton_Left, false);
        const auto f4 = run_frame();
        REQUIRE(!f4.state_writes.empty());
        CHECK(f4.state_writes[0].value[4].get<double>() == 1.0);  // clicked
        CHECK(f4.state_writes[0].value[6].get<double>() == 1.0);  // released
        CHECK(f4.state_writes[0].value[8].get<double>() == 1.0);  // buttons_clicked.left
        CHECK(f4.state_writes[0].value[10].get<double>() == 1.0);  // buttons_released.left

        io.AddMouseButtonEvent(ImGuiMouseButton_Left, true);
        const auto f5 = run_frame();
        REQUIRE(!f5.state_writes.empty());
        CHECK(f5.state_writes[0].value[5].get<double>() == 1.0);  // double_clicked
        CHECK(f5.state_writes[0].value[9].get<double>() == 1.0);  // buttons_double_clicked.left
        io.AddMouseButtonEvent(ImGuiMouseButton_Left, false);
        run_frame();

        // Right click: buttons_clicked.right triggers while primary booleans stay false.
        io.AddMouseButtonEvent(ImGuiMouseButton_Right, true);
        const auto f_right_down = run_frame();
        REQUIRE(!f_right_down.state_writes.empty());
        CHECK(f_right_down.state_writes[0].value[3].get<double>() == 0.0);  // down (left) stays false
        io.AddMouseButtonEvent(ImGuiMouseButton_Right, false);
        const auto f_right = run_frame();
        REQUIRE(!f_right.state_writes.empty());
        CHECK(f_right.state_writes[0].value[4].get<double>() == 0.0);   // clicked (left) stays false
        CHECK(f_right.state_writes[0].value[6].get<double>() == 0.0);   // released (left) stays false
        CHECK(f_right.state_writes[0].value[11].get<double>() == 1.0);  // buttons_clicked.right

        // Middle click: buttons_clicked.middle triggers while primary booleans stay false.
        io.AddMouseButtonEvent(ImGuiMouseButton_Middle, true);
        const auto f_mid_down = run_frame();
        REQUIRE(!f_mid_down.state_writes.empty());
        CHECK(f_mid_down.state_writes[0].value[3].get<double>() == 0.0);  // down (left) stays false
        io.AddMouseButtonEvent(ImGuiMouseButton_Middle, false);
        const auto f_mid = run_frame();
        REQUIRE(!f_mid.state_writes.empty());
        CHECK(f_mid.state_writes[0].value[4].get<double>() == 0.0);   // clicked (left) stays false
        CHECK(f_mid.state_writes[0].value[6].get<double>() == 0.0);   // released (left) stays false
        CHECK(f_mid.state_writes[0].value[12].get<double>() == 1.0);  // buttons_clicked.middle

        CHECK_MESSAGE(errors.count == 0, errors.first_message);
    }

    SUBCASE("rasterizer produces exact RGBA8 pixels for scalar, HWC RGB, CHW RGB, and NaN inputs") {
        struct ImageCaptureBackend final : public RecordingBackend {
            struct Captured {
                int w = 0;
                int h = 0;
                std::vector<std::uint32_t> rgba;
            };
            std::vector<Captured> images;

            caliper_ui::UiCanvasInput image(
                std::string_view /*id*/,
                int img_w,
                int img_h,
                const std::uint32_t* rgba_pixels,
                float /*disp_w*/,
                float /*disp_h*/,
                bool /*border*/) override {
                Captured c;
                c.w = img_w;
                c.h = img_h;
                if (rgba_pixels && img_w > 0 && img_h > 0) {
                    c.rgba.assign(
                        rgba_pixels,
                        rgba_pixels + static_cast<std::size_t>(img_w) * static_cast<std::size_t>(img_h));
                }
                images.push_back(std::move(c));
                return caliper_ui::UiCanvasInput{};
            }
        };

        const std::string src = R"luau(
--!strict
return {
    draw = function(_ctx: UiContext): ()
        local hwc = sources.tensor("hwc")
        local chw = sources.tensor("chw")
        local sc = sources.tensor("sc")
        if hwc and chw and sc then
            local _a = ui.image("hwc", hwc)
            local _b = ui.image("chw", chw)
            local _c = ui.image("sc", sc, { colormap = "greys", min = 0.0, max = 10.0 })
        end
    end,
}
)luau";
        caliper_ui::UiVm vm;
        REQUIRE_MESSAGE(vm.load(src), vm.diagnostic().code << ": " << vm.diagnostic().message);

        caliper_ui::UiFrameInput in;
        // 2x2x3 HWC RGB in [0, 1]: pixel 0 = red, pixel 1 = green, pixel 2 = blue, pixel 3 = white.
        in.tensors["hwc"] = caliper_ui::UiTensorData{
            {2, 2, 3},
            "f32",
            {
                1.0, 0.0, 0.0,
                0.0, 1.0, 0.0,
                0.0, 0.0, 1.0,
                1.0, 1.0, 1.0,
            },
            false,
        };
        // 3x2x5 CHW RGB in [0, 255] (W=5 > 4): plane 0 = R, plane 1 = G, plane 2 = B.
        {
            caliper_ui::UiTensorData chw;
            chw.shape = {3, 2, 5};
            chw.dtype = "f32";
            chw.values.assign(3 * 2 * 5, 0.0);
            // Pixel 0: (200, 100, 50)
            chw.values[0] = 200.0;
            chw.values[10] = 100.0;
            chw.values[20] = 50.0;
            in.tensors["chw"] = std::move(chw);
        }
        // 1x3 scalar greys with [0, 10]: 0.0 -> 0, 10.0 -> 255, NaN -> 0.
        in.tensors["sc"] = caliper_ui::UiTensorData{
            {1, 3},
            "f32",
            {0.0, 10.0, std::numeric_limits<double>::quiet_NaN()},
            false,
        };

        ImageCaptureBackend backend;
        const caliper_ui::UiFrameResult res = vm.frame(in, backend);
        REQUIRE_MESSAGE(res.ok(), res.error.code << ": " << res.error.message);
        REQUIRE(backend.images.size() == 3);

        CHECK(backend.images[0].w == 2);
        CHECK(backend.images[0].h == 2);
        CHECK(backend.images[0].rgba[0] == 0xff0000ffu);  // R=255, G=0, B=0, A=255
        CHECK(backend.images[0].rgba[1] == 0xff00ff00u);  // R=0, G=255, B=0, A=255
        CHECK(backend.images[0].rgba[2] == 0xffff0000u);  // R=0, G=0, B=255, A=255
        CHECK(backend.images[0].rgba[3] == 0xffffffffu);  // R=255, G=255, B=255, A=255

        CHECK(backend.images[1].w == 5);
        CHECK(backend.images[1].h == 2);
        CHECK(backend.images[1].rgba[0] == (200u | (100u << 8) | (50u << 16) | (255u << 24)));

        CHECK(backend.images[2].w == 3);
        CHECK(backend.images[2].h == 1);
        CHECK(backend.images[2].rgba[0] == 0xff000000u);
        CHECK(backend.images[2].rgba[1] == 0xffffffffu);
        CHECK(backend.images[2].rgba[2] == 0xff000000u);
    }

    SUBCASE("kImagePixelsMax cap (16,384) accepts 128x128 and refuses >16,384 pixels") {
        const std::string src = R"luau(
--!strict
return {
    draw = function(_ctx: UiContext): ()
        local t = sources.tensor("img")
        if t ~= nil then
            local _inp = ui.image("cap_img", t)
        end
    end,
}
)luau";
        caliper_ui::UiVm vm;
        caliper_ui::UiFrameLimits lim;
        lim.max_frame_ms = 5000.0;
        lim.max_image_pixels = 16384;
        REQUIRE_MESSAGE(vm.load(src, lim), vm.diagnostic().code << ": " << vm.diagnostic().message);

        RecordingBackend backend;

        // Exactly 128x128 = 16,384 pixels succeeds.
        caliper_ui::UiFrameInput ok_in;
        caliper_ui::UiTensorData exact_img;
        exact_img.shape = {128, 128};
        exact_img.dtype = "f32";
        exact_img.values.assign(128 * 128, 0.5);
        ok_in.tensors["img"] = std::move(exact_img);
        const caliper_ui::UiFrameResult ok_res = vm.frame(ok_in, backend);
        CHECK_MESSAGE(ok_res.ok(), ok_res.error.code << ": " << ok_res.error.message);

        // 129x128 = 16,512 > 16,384 pixels fails with program.ui_over_limits.
        caliper_ui::UiFrameInput over_in;
        caliper_ui::UiTensorData big_img;
        big_img.shape = {129, 128};
        big_img.dtype = "f32";
        big_img.values.assign(129 * 128, 0.5);
        over_in.tensors["img"] = std::move(big_img);
        const caliper_ui::UiFrameResult over_res = vm.frame(over_in, backend);
        CHECK_FALSE(over_res.ok());
        CHECK(over_res.error.code == caliper_codes::kProgramUiOverLimits);
    }
}

TEST_CASE("ui_piece: cursor module exposes read-only CursorInfo, strict typing, intra-frame updates, and viewer_only writes") {
    SUBCASE("cursor.get returns read-only CursorInfo with steps capped at kResourceElementsMax") {
        const std::string src = R"luau(
--!strict
return {
    draw = function(_ctx: UiContext): ()
        local c: CursorInfo = cursor.get()
        if not table.isfrozen(c) or not table.isfrozen(c.steps) then
            error("CursorInfo and steps must be readonly")
        end
        if not table.isfrozen(cursor) then
            error("cursor module table must be readonly")
        end
        state.set("snap", {
            c.step,
            c.first,
            c.latest,
            c.live and 1 or 0,
            c.playing and 1 or 0,
            c.speed,
            c.has_history and 1 or 0,
            #c.steps,
            c.steps[1],
            c.steps[#c.steps],
        })
    end,
}
)luau";
        caliper_ui::UiVm vm;
        caliper_ui::UiFrameLimits lim;
        lim.max_resource_elements = 4096;
        REQUIRE_MESSAGE(vm.load(src, lim), vm.diagnostic().code << ": " << vm.diagnostic().message);

        caliper_ui::UiFrameInput in;
        in.cursor.step = 4200;
        in.cursor.first = 1;
        in.cursor.latest = 5000;
        in.cursor.live = false;
        in.cursor.playing = true;
        in.cursor.speed = 25.0;
        in.cursor.has_history = true;
        in.cursor.steps.reserve(5000);
        for (std::int64_t s = 1; s <= 5000; ++s)
            in.cursor.steps.push_back(s);

        RecordingBackend backend;
        const caliper_ui::UiFrameResult res = vm.frame(in, backend);
        REQUIRE_MESSAGE(res.ok(), res.error.code << ": " << res.error.message);
        REQUIRE(res.state_writes.size() == 1);
        const auto& arr = res.state_writes[0].value;
        REQUIRE(arr.size() == 10);
        CHECK(arr[0].get<double>() == 4200.0);
        CHECK(arr[1].get<double>() == 1.0);
        CHECK(arr[2].get<double>() == 5000.0);
        CHECK(arr[3].get<double>() == 0.0);
        CHECK(arr[4].get<double>() == 1.0);
        CHECK(arr[5].get<double>() == 25.0);
        CHECK(arr[6].get<double>() == 1.0);
        CHECK(arr[7].get<double>() == 4096.0);
        // Keeps the newest max_resource_elements entries (5000 - 4096 + 1 = 905 .. 5000).
        CHECK(arr[8].get<double>() == static_cast<double>(5000 - 4096 + 1));
        CHECK(arr[9].get<double>() == 5000.0);
    }

    SUBCASE("--!strict static checking accepts valid cursor overloads and rejects bad types and unknown keys") {
        const std::string good_src = R"luau(
--!strict
return {
    draw = function(_ctx: UiContext): ()
        local c: CursorInfo = cursor.get()
        local _s: number = c.step
        local _h: boolean = c.has_history
        local _arr: { number } = c.steps
        cursor.set(20)
        local opts: CursorSetOpts = { step = 20, live = false, playing = false, speed = 5.0 }
        cursor.set(opts)
        cursor.set({ live = true })
        cursor.step(-1)
        cursor.follow()
    end,
}
)luau";
        const caliper_ui::UiCheckResult ok = caliper_ui::check_and_compile_ui_piece(good_src);
        CHECK_MESSAGE(ok.ok(), ok.diagnostic.code << ": " << ok.diagnostic.message);

        const char* bad_type_sources[] = {
            "--!strict\nreturn {\n    draw = function(_ctx: UiContext): ()\n        cursor.set(\"bad\")\n    end,\n}\n",
            "--!strict\nreturn {\n    draw = function(_ctx: UiContext): ()\n        cursor.set({ step = \"bad\" })\n    end,\n}\n",
            "--!strict\nreturn {\n    draw = function(_ctx: UiContext): ()\n        cursor.set({ live = 1 })\n    end,\n}\n",
            "--!strict\nreturn {\n    draw = function(_ctx: UiContext): ()\n        local _bad = cursor.get().bogus\n    end,\n}\n",
            "--!strict\nreturn {\n    draw = function(_ctx: UiContext): ()\n        cursor.step(\"bad\")\n    end,\n}\n",
            "--!strict\nreturn {\n    draw = function(_ctx: UiContext): ()\n        cursor.follow(1)\n    end,\n}\n",
        };
        for (const char* bad_src : bad_type_sources) {
            const caliper_ui::UiCheckResult res = caliper_ui::check_and_compile_ui_piece(bad_src);
            const std::string src_str(bad_src);
            CAPTURE(src_str);
            CHECK_FALSE(res.ok());
            CHECK(res.diagnostic.code == caliper_codes::kPieceUiTypeError);
        }

        const char* bad_runtime_sources[] = {
            "--!strict\nreturn {\n    draw = function(_ctx: UiContext): ()\n        cursor.set(0 / 0)\n    end,\n}\n",
            "--!strict\nreturn {\n    draw = function(_ctx: UiContext): ()\n        cursor.set(math.huge)\n    end,\n}\n",
            "--!strict\nreturn {\n    draw = function(_ctx: UiContext): ()\n        cursor.set({ speed = 0 })\n    end,\n}\n",
            "--!strict\nreturn {\n    draw = function(_ctx: UiContext): ()\n        cursor.set({ speed = -2 })\n    end,\n}\n",
            "--!strict\nreturn {\n    draw = function(_ctx: UiContext): ()\n        cursor.set({ step = 0 / 0 })\n    end,\n}\n",
            "--!strict\nreturn {\n    draw = function(_ctx: UiContext): ()\n        cursor.set({ bogus = 1 })\n    end,\n}\n",
            "--!strict\nreturn {\n    draw = function(_ctx: UiContext): ()\n        cursor.step(0 / 0)\n    end,\n}\n",
            "--!strict\nreturn {\n    draw = function(_ctx: UiContext): ()\n        (cursor :: any).get = nil\n    end,\n}\n",
        };
        for (const char* bad_src : bad_runtime_sources) {
            caliper_ui::UiVm vm;
            REQUIRE_MESSAGE(vm.load(bad_src), vm.diagnostic().code << ": " << vm.diagnostic().message);
            RecordingBackend backend;
            caliper_ui::UiFrameInput in;
            const caliper_ui::UiFrameResult res = vm.frame(in, backend);
            const std::string src_str(bad_src);
            CAPTURE(src_str);
            CHECK_FALSE(res.ok());
            CHECK(res.error.code == caliper_codes::kProgramUiError);
        }
    }

    SUBCASE("intra-frame consistency updates cursor.get immediately and works in viewer_only mode") {
        const std::string src = R"luau(
--!strict
return {
    draw = function(_ctx: UiContext): ()
        local c0 = cursor.get()
        cursor.set(22)
        local c1 = cursor.get()
        cursor.step(-1)
        local c2 = cursor.get()
        cursor.set({ step = 30, playing = true, speed = 25 })
        local c3 = cursor.get()
        cursor.follow()
        local c4 = cursor.get()
        cursor.step(0) -- no-op: should not enqueue a write
        state.set("trace", {
            c0.step, c0.live and 1 or 0,
            c1.step, c1.live and 1 or 0, c1.playing and 1 or 0,
            c2.step, c2.live and 1 or 0,
            c3.step, c3.live and 1 or 0, c3.playing and 1 or 0, c3.speed,
            c4.step, c4.live and 1 or 0, c4.playing and 1 or 0,
        })
    end,
}
)luau";
        caliper_ui::UiVm vm;
        REQUIRE_MESSAGE(vm.load(src), vm.diagnostic().code << ": " << vm.diagnostic().message);

        for (bool viewer_only : {false, true}) {
            CAPTURE(viewer_only);
            caliper_ui::UiFrameInput in;
            in.viewer_only = viewer_only;
            in.cursor.step = 40;
            in.cursor.first = 10;
            in.cursor.latest = 40;
            in.cursor.live = true;
            in.cursor.playing = false;
            in.cursor.speed = 10.0;
            in.cursor.has_history = true;
            in.cursor.steps = {10, 20, 30, 40};

            RecordingBackend backend;
            const caliper_ui::UiFrameResult res = vm.frame(in, backend);
            REQUIRE_MESSAGE(res.ok(), res.error.code << ": " << res.error.message);
            REQUIRE(res.state_writes.size() == 1);
            const auto& t = res.state_writes[0].value;
            REQUIRE(t.size() == 14);
            // c0: live at 40
            CHECK(t[0].get<double>() == 40.0);
            CHECK(t[1].get<double>() == 1.0);
            // c1: after cursor.set(22) -> snapped to 20, held, not playing
            CHECK(t[2].get<double>() == 20.0);
            CHECK(t[3].get<double>() == 0.0);
            CHECK(t[4].get<double>() == 0.0);
            // c2: after cursor.step(-1) -> 10, held
            CHECK(t[5].get<double>() == 10.0);
            CHECK(t[6].get<double>() == 0.0);
            // c3: after cursor.set({ step = 30, playing = true, speed = 25 })
            CHECK(t[7].get<double>() == 30.0);
            CHECK(t[8].get<double>() == 0.0);
            CHECK(t[9].get<double>() == 1.0);
            CHECK(t[10].get<double>() == 25.0);
            // c4: after cursor.follow() -> live at 40, not playing
            CHECK(t[11].get<double>() == 40.0);
            CHECK(t[12].get<double>() == 1.0);
            CHECK(t[13].get<double>() == 0.0);

            // Multiple cursor.* writes in one frame coalesce into a single effective write.
            REQUIRE(res.cursor_writes.size() == 1);
            CHECK(res.cursor_writes[0].kind == caliper_ui::UiCursorWrite::Kind::set);
            CHECK_FALSE(res.cursor_writes[0].step.has_value());
            CHECK(res.cursor_writes[0].live == std::optional<bool>{true});
            CHECK(res.cursor_writes[0].playing == std::optional<bool>{false});
            CHECK(res.cursor_writes[0].speed == std::optional<double>{25.0});
        }

        // Verify UiPanelHost::draw forwards coalesced cursor_writes as well.
        HeadlessImGui ui;
        const caliper_ui::UiLookColors look = caliper_ui::sternbild_ui_look();
        caliper_ui::UiPanelHost host;
        host.set_piece("prog_cursor", "sha256:cursor_fwd", src);
        REQUIRE_MESSAGE(host.diagnostic().ok(), host.diagnostic().code << ": " << host.diagnostic().message);

        ui.new_frame();
        ImGui::SetNextWindowPos(ImVec2(0.0f, 0.0f));
        ImGui::SetNextWindowSize(ImVec2(400.0f, 300.0f));
        ImGui::Begin("Cursor Host");
        caliper_ui::UiFrameInput in;
        in.viewer_only = true;
        in.cursor.step = 40;
        in.cursor.first = 10;
        in.cursor.latest = 40;
        in.cursor.live = true;
        in.cursor.has_history = true;
        in.cursor.steps = {10, 20, 30, 40};
        const caliper_ui::UiPanelDrawOutput out =
            host.draw(ImVec2(10.0f, 30.0f), ImVec2(390.0f, 290.0f), in, look);
        ImGui::End();
        ui.end_frame();
        REQUIRE_MESSAGE(out.error.ok(), out.error.code << ": " << out.error.message);
        CHECK(out.cursor_writes.size() == 1);
    }

    SUBCASE("cursor writes do not consume kCommandsPerFrameMax and coalesce 1000 loop calls") {
        // (a) cursor.set / cursor.step / cursor.follow + kCommandsPerFrameMax cmd.run calls in the same frame succeed.
        {
            const std::string src =
                "--!strict\nreturn {\n    draw = function(_ctx: UiContext): ()\n"
                "        cursor.set(10)\n        cursor.step(1)\n"
                "        cursor.set({ playing = true, speed = 20 })\n        cursor.follow()\n"
                "        for i = 1, " +
                std::to_string(caliper_ui::limits::kCommandsPerFrameMax) +
                " do\n            cmd.run(\"session.ping\", { idx = i })\n        end\n    end,\n}\n";
            caliper_ui::UiVm vm;
            REQUIRE_MESSAGE(vm.load(src), vm.diagnostic().code << ": " << vm.diagnostic().message);

            caliper_ui::UiFrameInput in;
            in.viewer_only = false;
            in.cursor.step = 40;
            in.cursor.first = 10;
            in.cursor.latest = 40;
            in.cursor.live = true;
            in.cursor.has_history = true;
            in.cursor.steps = {10, 20, 30, 40};

            RecordingBackend backend;
            const caliper_ui::UiFrameResult res = vm.frame(in, backend);
            REQUIRE_MESSAGE(res.ok(), res.error.code << ": " << res.error.message);
            CHECK(res.commands.size() == caliper_ui::limits::kCommandsPerFrameMax);
            REQUIRE(res.cursor_writes.size() == 1);
            CHECK(res.cursor_writes[0].live == std::optional<bool>{true});
            CHECK(res.cursor_writes[0].playing == std::optional<bool>{false});
            CHECK(res.cursor_writes[0].speed == std::optional<double>{20.0});
        }

        // (b) 1,000 cursor.set calls in one frame coalesce to O(1) host storage and land on final step.
        {
            const std::string src = R"luau(
--!strict
return {
    draw = function(_ctx: UiContext): ()
        for i = 1, 999 do
            cursor.set(10 + ((i % 4) * 10))
        end
        cursor.set(20)
        local final_cur = cursor.get()
        state.set("final_step", final_cur.step)
        state.set("final_live", final_cur.live)
    end,
}
)luau";
            caliper_ui::UiVm vm;
            REQUIRE_MESSAGE(vm.load(src), vm.diagnostic().code << ": " << vm.diagnostic().message);

            caliper_ui::UiFrameInput in;
            in.cursor.step = 40;
            in.cursor.first = 10;
            in.cursor.latest = 40;
            in.cursor.live = true;
            in.cursor.has_history = true;
            in.cursor.steps = {10, 20, 30, 40};

            RecordingBackend backend;
            const caliper_ui::UiFrameResult res = vm.frame(in, backend);
            REQUIRE_MESSAGE(res.ok(), res.error.code << ": " << res.error.message);
            CHECK(res.peak_memory_bytes < caliper_ui::limits::kMemoryBytesMax);
            REQUIRE(res.cursor_writes.size() == 1);
            CHECK(res.cursor_writes[0].kind == caliper_ui::UiCursorWrite::Kind::set);
            CHECK(res.cursor_writes[0].step == std::optional<std::int64_t>{20});
            CHECK(res.cursor_writes[0].live == std::optional<bool>{false});
            CHECK(res.cursor_writes[0].playing == std::optional<bool>{false});
            REQUIRE(res.state_writes.size() == 2);
            CHECK(res.state_writes[0].value.get<double>() == 20.0);
            CHECK(res.state_writes[1].value.get<bool>() == false);
        }

        // (c) Empty history ignores hold/step mutations without detaching live.
        {
            const std::string src = R"luau(
--!strict
return {
    draw = function(_ctx: UiContext): ()
        cursor.set(10)
        cursor.step(-1)
        cursor.set({ playing = true })
        local cur = cursor.get()
        state.set("empty_live", cur.live)
        state.set("empty_playing", cur.playing)
        state.set("empty_step", cur.step)
    end,
}
)luau";
            caliper_ui::UiVm vm;
            REQUIRE_MESSAGE(vm.load(src), vm.diagnostic().code << ": " << vm.diagnostic().message);

            caliper_ui::UiFrameInput in;
            in.cursor.step = 0;
            in.cursor.first = 0;
            in.cursor.latest = 0;
            in.cursor.live = true;
            in.cursor.playing = false;
            in.cursor.has_history = false;
            in.cursor.steps = {};

            RecordingBackend backend;
            const caliper_ui::UiFrameResult res = vm.frame(in, backend);
            REQUIRE_MESSAGE(res.ok(), res.error.code << ": " << res.error.message);
            CHECK(res.cursor_writes.empty());
            REQUIRE(res.state_writes.size() == 3);
            CHECK(res.state_writes[0].value.get<bool>() == true);
            CHECK(res.state_writes[1].value.get<bool>() == false);
            CHECK(res.state_writes[2].value.get<double>() == 0.0);
        }
    }
}

TEST_CASE("ui_piece: scene.* ABI typechecking, scope rules, limits, fallback math, provider wiring, and error unwind") {
    SUBCASE("strict typechecking accepts full scene.* API and rejects type mismatches") {
        const std::string good_src = R"luau(
--!strict
return {
    draw = function(_ctx: UiContext): ()
        local opts: SceneOpts = {
            camera = "pan_zoom",
            interactive = true,
            y_down = false,
            center_x = 0.0,
            center_y = 0.0,
            half_height = 2.0,
            lock_view = false,
            axes = false,
            labels = true,
            scale_bar = false,
        }
        if scene.begin("vp", 300, 200, opts) then
            local r: CanvasRect = scene.rect()
            local inp0: SceneInput = scene.input()
            local p: ScenePointsOpts = {
                xs = { 0.0, 1.0 },
                ys = { 0.0, 1.0 },
                zs = { 0.0, 0.5 },
                colors = { theme.accent, theme.warning },
                size = 6.0,
            }
            scene.points("pts", p)
            local l: SceneLinesOpts = {
                xs = { 0.0, 1.0 },
                ys = { 0.0, 1.0 },
                color = theme.line,
                width = 2.0,
                strip = true,
            }
            scene.lines("path", l)
            local px, py = scene.world_to_pixels(0.5, 0.5, 0.0)
            local wx, wy, wz = scene.pixels_to_world(px, py, 0.0)
            scene.draw_line(0, 0, px, py, theme.accent, 1.5)
            scene.draw_rect(px, py, math.min(10, r.w), math.min(10, r.h), theme.rule, 1.0)
            scene.draw_rect_filled(px, py, 4, 4, theme.plate)
            scene.draw_circle(px, py, 8, theme.warning, 1.0)
            scene.draw_circle_filled(px, py, 3, theme.status_run)
            scene.draw_text(px, py, string.format("%.1f %.1f %.1f", wx, wy, wz), theme.text, true)
            local inp1: SceneInput = scene.finish()
            if inp0.hovered and inp1.pick and inp1.pick.entity then
                state.set("picked", inp1.pick.entity)
            end
        end
    end,
}
)luau";
        const auto ok_res = caliper_ui::check_and_compile_ui_piece(good_src);
        CHECK_MESSAGE(ok_res.ok(), ok_res.diagnostic.code << ": " << ok_res.diagnostic.message);

        const std::string bad_type_src = R"luau(
--!strict
return {
    draw = function(_ctx: UiContext): ()
        scene.begin(123, 200, 200)
    end,
}
)luau";
        const auto bad_res = caliper_ui::check_and_compile_ui_piece(bad_type_src);
        CHECK_FALSE(bad_res.ok());
        CHECK(bad_res.diagnostic.code == caliper_codes::kPieceUiTypeError);
    }

    SUBCASE("scene.* outside scene.begin and invalid nesting fail cleanly") {
        const char* outside_calls[] = {
            "scene.points(\"p\", { xs = { 0 }, ys = { 0 } })",
            "scene.lines(\"l\", { xs = { 0, 1 }, ys = { 0, 1 } })",
            "local _r = scene.rect()",
            "local _i = scene.input()",
            "local _px, _py = scene.world_to_pixels(0, 0)",
            "local _wx, _wy, _wz = scene.pixels_to_world(0, 0)",
            "scene.draw_line(0, 0, 10, 10, theme.accent)",
            "scene.draw_rect(0, 0, 10, 10, theme.accent)",
            "scene.draw_rect_filled(0, 0, 10, 10, theme.accent)",
            "scene.draw_circle(5, 5, 4, theme.accent)",
            "scene.draw_circle_filled(5, 5, 4, theme.accent)",
            "scene.draw_text(5, 5, \"hi\", theme.text)",
            "local _i = scene.finish()",
        };
        for (const char* stmt : outside_calls) {
            CAPTURE(stmt);
            const std::string src =
                "--!strict\nreturn {\n    draw = function(_ctx: UiContext): ()\n        " +
                std::string(stmt) + "\n    end,\n}\n";
            caliper_ui::UiVm vm;
            REQUIRE_MESSAGE(vm.load(src), vm.diagnostic().code << ": " << vm.diagnostic().message);
            RecordingBackend backend;
            const auto res = vm.frame(caliper_ui::UiFrameInput{}, backend);
            CHECK_FALSE(res.ok());
            CHECK(res.error.code == caliper_codes::kProgramUiError);
        }

        const char* nesting_cases[] = {
            "if scene.begin(\"a\", 100, 100) then scene.begin(\"b\", 100, 100) end",
            "if plot.begin(\"p\") then scene.begin(\"a\", 100, 100) end",
            "if scene.begin(\"a\", 100, 100) then plot.begin(\"p\") end",
            "if scene.begin(\"a\", 100, 100) then canvas.begin(\"c\", 50, 50) end",
            "if scene.begin(\"a\", 100, 100) then canvas.reserve(\"c\", 50, 50) end",
            "local _i = canvas.begin(\"c\", 50, 50); scene.begin(\"a\", 100, 100)",
            "if scene.begin(\"a\", 100, 100) then ui.begin_table(\"t\", 2) end",
        };
        for (const char* stmt : nesting_cases) {
            CAPTURE(stmt);
            const std::string src =
                "--!strict\nreturn {\n    draw = function(_ctx: UiContext): ()\n        " +
                std::string(stmt) + "\n    end,\n}\n";
            caliper_ui::UiVm vm;
            REQUIRE_MESSAGE(vm.load(src), vm.diagnostic().code << ": " << vm.diagnostic().message);
            RecordingBackend backend;
            const auto res = vm.frame(caliper_ui::UiFrameInput{}, backend);
            CHECK_FALSE(res.ok());
            CHECK(res.error.code == caliper_codes::kProgramUiError);
        }

        // Legacy canvas.reserve followed by scene.begin cleanly closes the reserved canvas first.
        {
            const std::string src = R"luau(
--!strict
return {
    draw = function(_ctx: UiContext): ()
        local _r, _i = canvas.reserve("c", 50, 50)
        canvas.rect_filled(0, 0, 10, 10, theme.accent)
        if scene.begin("s", 100, 100) then
            scene.draw_line(0, 0, 10, 10, theme.accent)
            scene.finish()
        end
    end,
}
)luau";
            caliper_ui::UiVm vm;
            REQUIRE_MESSAGE(vm.load(src), vm.diagnostic().code << ": " << vm.diagnostic().message);
            RecordingBackend backend;
            const auto res = vm.frame(caliper_ui::UiFrameInput{}, backend);
            CHECK_MESSAGE(res.ok(), res.error.code << ": " << res.error.message);
        }
    }

    SUBCASE("enforces kSceneViewsMax, kScenePointsMax, mismatched lengths, and non-finite inputs") {
        CHECK(caliper_ui::limits::kSceneViewsMax == 32);
        CHECK(caliper_ui::limits::kScenePointsMax == 1048576);

        // Exceeding kSceneViewsMax = 32 fails with program.ui_over_limits.
        {
            const std::string src =
                "--!strict\nreturn {\n    draw = function(_ctx: UiContext): ()\n"
                "        for i = 1, " +
                std::to_string(caliper_ui::limits::kSceneViewsMax + 1) +
                " do\n            if scene.begin(\"v\" .. tostring(i), 80, 80) then\n"
                "                scene.finish()\n            end\n        end\n    end,\n}\n";
            caliper_ui::UiVm vm;
            REQUIRE(vm.load(src));
            RecordingBackend backend;
            const auto res = vm.frame(caliper_ui::UiFrameInput{}, backend);
            CHECK_FALSE(res.ok());
            CHECK(res.error.code == caliper_codes::kProgramUiOverLimits);
        }

        // Exceeding max_scene_points fails with program.ui_over_limits.
        {
            const std::string src = R"luau(
--!strict
return {
    draw = function(_ctx: UiContext): ()
        local xs: { number } = {}
        local ys: { number } = {}
        for i = 1, 17 do
            xs[i] = i
            ys[i] = i
        end
        if scene.begin("v", 100, 100) then
            scene.points("pts", { xs = xs, ys = ys })
            scene.finish()
        end
    end,
}
)luau";
            caliper_ui::UiFrameLimits lim;
            lim.max_scene_points = 16;
            caliper_ui::UiVm vm;
            REQUIRE(vm.load(src, lim));
            RecordingBackend backend;
            const auto res = vm.frame(caliper_ui::UiFrameInput{}, backend);
            CHECK_FALSE(res.ok());
            CHECK(res.error.code == caliper_codes::kProgramUiOverLimits);
        }

        // Cumulative per-frame max_scene_points across multiple scene.points + scene.lines calls.
        {
            const std::string over_src = R"luau(
--!strict
return {
    draw = function(_ctx: UiContext): ()
        local pxs: { number } = {}
        local pys: { number } = {}
        for i = 1, 10 do
            pxs[i] = i
            pys[i] = i
        end
        local lxs: { number } = {}
        local lys: { number } = {}
        for i = 1, 7 do
            lxs[i] = i
            lys[i] = -i
        end
        if scene.begin("v", 100, 100) then
            scene.points("pts", { xs = pxs, ys = pys })
            scene.lines("seg", { xs = lxs, ys = lys, strip = true })
            scene.finish()
        end
    end,
}
)luau";
            caliper_ui::UiFrameLimits lim;
            lim.max_scene_points = 16;
            caliper_ui::UiVm vm;
            REQUIRE(vm.load(over_src, lim));
            RecordingBackend backend;
            const auto res = vm.frame(caliper_ui::UiFrameInput{}, backend);
            CHECK_FALSE(res.ok());
            CHECK(res.error.code == caliper_codes::kProgramUiOverLimits);
        }

        // Exactly at per-frame max_scene_points across points + lines succeeds across frames.
        {
            const std::string exact_src = R"luau(
--!strict
return {
    draw = function(_ctx: UiContext): ()
        local pxs: { number } = {}
        local pys: { number } = {}
        for i = 1, 10 do
            pxs[i] = i
            pys[i] = i
        end
        local lxs: { number } = {}
        local lys: { number } = {}
        for i = 1, 6 do
            lxs[i] = i
            lys[i] = -i
        end
        if scene.begin("v", 100, 100) then
            scene.points("pts", { xs = pxs, ys = pys })
            scene.lines("seg", { xs = lxs, ys = lys, strip = true })
            scene.finish()
        end
    end,
}
)luau";
            caliper_ui::UiFrameLimits lim;
            lim.max_scene_points = 16;
            caliper_ui::UiVm vm;
            REQUIRE(vm.load(exact_src, lim));
            RecordingBackend backend;
            const auto r1 = vm.frame(caliper_ui::UiFrameInput{}, backend);
            CHECK_MESSAGE(r1.ok(), r1.error.code << ": " << r1.error.message);
            const auto r2 = vm.frame(caliper_ui::UiFrameInput{}, backend);
            CHECK_MESSAGE(r2.ok(), r2.error.code << ": " << r2.error.message);
        }

        // Mismatched array lengths and NaN fail with program.ui_error.
        const char* bad_batches[] = {
            "scene.points(\"p\", { xs = { 0, 1 }, ys = { 0 } })",
            "scene.points(\"p\", { xs = { 0, 1 }, ys = { 0, 1 }, zs = { 0 } })",
            "scene.points(\"p\", { xs = { 0, 1 }, ys = { 0, 1 }, colors = { theme.accent } })",
            "scene.points(\"p\", { xs = { 0, 1 }, ys = { 0, 1 }, radii = { 1.0 } })",
            "scene.points(\"p\", { xs = { 0 / 0 }, ys = { 1.0 } })",
            "scene.lines(\"l\", { xs = { 0, 1 }, ys = { 0 } })",
            "scene.lines(\"l\", { xs = { 0, 1 }, ys = { 0, 1 / 0 } })",
        };
        for (const char* stmt : bad_batches) {
            CAPTURE(stmt);
            const std::string src =
                "--!strict\nreturn {\n    draw = function(_ctx: UiContext): ()\n"
                "        if scene.begin(\"v\", 100, 100) then\n            " +
                std::string(stmt) +
                "\n            scene.finish()\n        end\n    end,\n}\n";
            caliper_ui::UiVm vm;
            REQUIRE_MESSAGE(vm.load(src), vm.diagnostic().code << ": " << vm.diagnostic().message);
            RecordingBackend backend;
            const auto res = vm.frame(caliper_ui::UiFrameInput{}, backend);
            CHECK_FALSE(res.ok());
            CHECK(res.error.code == caliper_codes::kProgramUiError);
        }
    }

    SUBCASE("CPU fallback ortho round-trip, mock UiSceneProvider, frozen PickData, and error unwind") {
        HeadlessImGui ui;
        ImGuiErrorCounter errors;
        const caliper_ui::UiLookColors look = caliper_ui::sternbild_ui_look();

        // 1. CPU-only fallback: verify +y UP (y_down=false) and +y DOWN (y_down=true) viewport-local round-trips
        //    with non-zero viewport origin below header widgets.
        {
            const std::string src = R"luau(
--!strict
return {
    draw = function(_ctx: UiContext): ()
        ui.text("Header above viewport")
        ui.button("Top Action", 100, 24)
        if scene.begin("up", 200, 100, { center_x = 1.0, center_y = -0.5, half_height = 2.0, y_down = false }) then
            local r = scene.rect()
            local cx, cy = scene.world_to_pixels(1.0, -0.5)
            local tx, ty = scene.world_to_pixels(1.0, 1.5)
            local wx, wy, wz = scene.pixels_to_world(tx, ty, 3.25)
            scene.draw_circle_filled(cx, cy, 4.0, theme.accent)
            local inp = scene.finish()
            if not table.isfrozen(r) or not table.isfrozen(inp) then
                error("scene rect and input must be frozen")
            end
            state.set("up_check", { cx - (r.w * 0.5), cy - (r.h * 0.5), ty, wx, wy, wz, r.x, r.y })
        end
        if scene.begin("down", 200, 100, { center_x = 0.0, center_y = 0.0, half_height = 1.0, y_down = true }) then
            local r = scene.rect()
            local bx, by = scene.world_to_pixels(0.0, 1.0)
            local wx, wy, _ = scene.pixels_to_world(bx, by)
            scene.finish()
            state.set("down_check", { by - r.h, wx, wy })
        end
    end,
}
)luau";
            caliper_ui::UiPanelHost host;
            host.set_piece("prog_scene_cpu", "sha256:scene_cpu", src);
            REQUIRE_MESSAGE(host.diagnostic().ok(), host.diagnostic().message);

            ui.new_frame();
            ImGui::SetNextWindowPos(ImVec2(0.0f, 0.0f));
            ImGui::SetNextWindowSize(ImVec2(500.0f, 400.0f));
            ImGui::Begin("Scene CPU Host");
            caliper_ui::UiFrameInput in;
            in.panel_id = "ui_cpu";
            in.frame = 1;
            const auto out = host.draw(ImVec2(10.0f, 10.0f), ImVec2(480.0f, 380.0f), in, look);
            ImGui::End();
            ui.end_frame();

            REQUIRE_MESSAGE(out.error.ok(), out.error.code << ": " << out.error.message);
            CHECK(out.scene_views_drawn == 2);
            CHECK(out.canvas_primitives_drawn == 1);
            REQUIRE(out.state_writes.size() == 2);
            const auto& up = out.state_writes[0].value;
            CHECK(up[0].get<double>() == doctest::Approx(0.0).epsilon(1e-3));
            CHECK(up[1].get<double>() == doctest::Approx(0.0).epsilon(1e-3));
            CHECK(up[2].get<double>() == doctest::Approx(0.0).epsilon(1e-3));
            CHECK(up[3].get<double>() == doctest::Approx(1.0).epsilon(1e-3));
            CHECK(up[4].get<double>() == doctest::Approx(1.5).epsilon(1e-3));
            CHECK(up[5].get<double>() == doctest::Approx(3.25).epsilon(1e-3));
            CHECK(up[6].get<double>() >= 10.0);
            CHECK(up[7].get<double>() > 40.0);
            const auto& dn = out.state_writes[1].value;
            CHECK(dn[0].get<double>() == doctest::Approx(0.0).epsilon(1e-3));
            CHECK(dn[1].get<double>() == doctest::Approx(0.0).epsilon(1e-3));
            CHECK(dn[2].get<double>() == doctest::Approx(1.0).epsilon(1e-3));
            CHECK_MESSAGE(errors.count == 0, errors.first_message);
        }

        // 2. Mock UiSceneProvider + frozen PickData + mid-scene error unwind.
        struct MockSceneProvider final : caliper_ui::UiSceneProvider {
            int begins = 0;
            int points_calls = 0;
            int lines_calls = 0;
            int finishes = 0;
            int aborts = 0;
            std::string last_panel;
            std::string last_viewport;
            std::size_t last_points_n = 0;
            std::size_t last_lines_n = 0;
            caliper_ui::UiSceneInput next_input;

            BeginResult begin_viewport(
                std::string_view panel_id,
                std::string_view viewport_id,
                ImVec2 /*rmin*/,
                ImVec2 /*rmax*/,
                const caliper_ui::UiSceneOpts& /*opts*/,
                const caliper_ui::UiCanvasInput& canvas_input,
                const caliper_ui::UiLookColors& /*look*/) override {
                ++begins;
                last_panel = std::string(panel_id);
                last_viewport = std::string(viewport_id);
                next_input.canvas = canvas_input;
                return {true, next_input};
            }
            void stage_points(std::string_view /*part_id*/, const caliper_ui::UiScenePoints& pts) override {
                ++points_calls;
                last_points_n = pts.count;
            }
            void stage_lines(std::string_view /*part_id*/, const caliper_ui::UiSceneLines& lines) override {
                ++lines_calls;
                last_lines_n = lines.count;
            }
            std::pair<float, float> world_to_pixels(double x, double y, double /*z*/) const override {
                return {static_cast<float>(x * 10.0 + 50.0), static_cast<float>(y * 10.0 + 60.0)};
            }
            std::tuple<double, double, double> pixels_to_world(float px, float py, double z) const override {
                return {(static_cast<double>(px) - 50.0) / 10.0, (static_cast<double>(py) - 60.0) / 10.0, z};
            }
            caliper_ui::UiSceneInput finish_viewport(ImDrawList* dl) override {
                ++finishes;
                if (dl)
                    dl->AddRectFilled(ImVec2(10.0f, 10.0f), ImVec2(20.0f, 20.0f), 0xff223344u);
                return next_input;
            }
            void abort_viewport() override { ++aborts; }
        };

        {
            MockSceneProvider provider;
            caliper_ui::UiPickData pk;
            pk.entity = "samples";
            pk.index = 7;
            pk.x = 0.25;
            pk.y = -0.75;
            pk.fields["score"] = 0.95;
            provider.next_input.pick = pk;

            const std::string src = R"luau(
--!strict
return {
    draw = function(_ctx: UiContext): ()
        if scene.begin("vp_main", 220, 160) then
            scene.points("samples", { xs = { 0, 1, 2 }, ys = { 0, 1, 0 }, size = 5 })
            scene.lines("edges", { xs = { 0, 1 }, ys = { 0, 1 }, strip = true, width = 2 })
            local px, py = scene.world_to_pixels(2, 3)
            scene.draw_circle_filled(px, py, 3, theme.accent)
            local inp = scene.finish()
            if not inp.pick or not table.isfrozen(inp.pick) then
                error("expected frozen pick")
            end
            if not inp.pick.fields or not table.isfrozen(inp.pick.fields) then
                error("expected frozen pick.fields")
            end
            state.set("pick_entity", inp.pick.entity or "")
            state.set("pick_idx", inp.pick.index or -1)
            state.set("pick_score", inp.pick.fields["score"] or -1)
        end
    end,
}
)luau";
            caliper_ui::UiPanelHost host;
            host.set_scene_provider(&provider);
            host.set_piece("prog_scene_mock", "sha256:scene_mock", src);
            REQUIRE_MESSAGE(host.diagnostic().ok(), host.diagnostic().message);

            ui.new_frame();
            ImGui::SetNextWindowPos(ImVec2(0.0f, 0.0f));
            ImGui::SetNextWindowSize(ImVec2(500.0f, 400.0f));
            ImGui::Begin("Scene Mock Host");
            caliper_ui::UiFrameInput in;
            in.panel_id = "ui_mock";
            in.frame = 1;
            const auto out = host.draw(ImVec2(10.0f, 10.0f), ImVec2(480.0f, 380.0f), in, look);
            ImGui::End();
            ui.end_frame();

            REQUIRE_MESSAGE(out.error.ok(), out.error.code << ": " << out.error.message);
            CHECK(provider.begins == 1);
            CHECK(provider.points_calls == 1);
            CHECK(provider.lines_calls == 1);
            CHECK(provider.finishes == 1);
            CHECK(provider.aborts == 0);
            CHECK(provider.last_panel == "ui_mock");
            CHECK(provider.last_viewport == "vp_main");
            CHECK(provider.last_points_n == 3);
            CHECK(provider.last_lines_n == 2);
            REQUIRE(out.state_writes.size() == 3);
            CHECK(out.state_writes[0].value.get<std::string>() == "samples");
            CHECK(out.state_writes[1].value.get<double>() == 7.0);
            CHECK(out.state_writes[2].value.get<double>() == doctest::Approx(0.95));
            CHECK_MESSAGE(errors.count == 0, errors.first_message);
        }

        // 3. Mid-scene runtime error unwinds ImDrawListSplitter, clip rect, and provider cleanly.
        {
            MockSceneProvider provider;
            const std::string err_src = R"luau(
--!strict
return {
    draw = function(_ctx: UiContext): ()
        if scene.begin("vp_err", 200, 150) then
            scene.draw_line(10, 10, 50, 50, theme.accent, 2.0)
            error("boom mid-scene")
        end
    end,
}
)luau";
            caliper_ui::UiPanelHost host;
            host.set_scene_provider(&provider);
            host.set_piece("prog_scene_err", "sha256:scene_err", err_src);
            REQUIRE_MESSAGE(host.diagnostic().ok(), host.diagnostic().message);

            ui.new_frame();
            ImGui::SetNextWindowPos(ImVec2(0.0f, 0.0f));
            ImGui::SetNextWindowSize(ImVec2(500.0f, 400.0f));
            ImGui::Begin("Scene Err Host");
            caliper_ui::UiFrameInput in;
            in.panel_id = "ui_err";
            in.frame = 1;
            const auto out = host.draw(ImVec2(10.0f, 10.0f), ImVec2(480.0f, 380.0f), in, look);
            ImGui::End();
            ui.end_frame();

            CHECK_FALSE(out.error.ok());
            CHECK(out.error.code == caliper_codes::kProgramUiError);
            CHECK(out.error_card);
            CHECK(provider.begins == 1);
            CHECK(provider.finishes == 0);
            CHECK(provider.aborts == 1);
            CHECK_FALSE(caliper_host::UiCheckpoint::in_scene());
            CHECK_MESSAGE(errors.count == 0, errors.first_message);
        }

        // 4. ui.begin_table inside scene.begin raises a clean Luau error and unwinds splitter/provider cleanly.
        {
            MockSceneProvider provider;
            const std::string tbl_src = R"luau(
--!strict
return {
    draw = function(_ctx: UiContext): ()
        if scene.begin("vp_tbl", 200, 150) then
            if ui.begin_table("bad_tbl", 2) then
                ui.end_table()
            end
            scene.finish()
        end
    end,
}
)luau";
            caliper_ui::UiPanelHost host;
            host.set_scene_provider(&provider);
            host.set_piece("prog_scene_tbl", "sha256:scene_tbl", tbl_src);
            REQUIRE_MESSAGE(host.diagnostic().ok(), host.diagnostic().message);

            ui.new_frame();
            ImGui::SetNextWindowPos(ImVec2(0.0f, 0.0f));
            ImGui::SetNextWindowSize(ImVec2(500.0f, 400.0f));
            ImGui::Begin("Scene Table Guard Host");
            caliper_ui::UiFrameInput in;
            in.panel_id = "ui_tbl_err";
            in.frame = 1;
            const auto out = host.draw(ImVec2(10.0f, 10.0f), ImVec2(480.0f, 380.0f), in, look);
            ImGui::End();
            ui.end_frame();

            CHECK_FALSE(out.error.ok());
            CHECK(out.error.code == caliper_codes::kProgramUiError);
            CHECK(out.error.message.find("begin_table") != std::string::npos);
            CHECK(out.error_card);
            CHECK(provider.begins == 1);
            CHECK(provider.finishes == 0);
            CHECK(provider.aborts == 1);
            CHECK_FALSE(caliper_host::UiCheckpoint::in_scene());
            CHECK_MESSAGE(errors.count == 0, errors.first_message);
        }
    }
}

namespace {

// Headless UiBackend backed by caliper_ui::VectorSurface with ImDrawList* == nullptr
// so pure UiVm tests exercise analytical hit-testing, affine transforms, local_pointer,
// and path/transform limits without creating a Dear ImGui context or window.
class HeadlessVectorBackend final : public RecordingBackend {
public:
    caliper_ui::UiCanvasInput next_input{};
    ImVec2 canvas_origin{100.0f, 50.0f};
    std::size_t last_triangles = 0;
    std::size_t last_primitives = 0;

    void set_limits(const caliper_ui::VectorLimits& vl) { surface_.set_limits(vl); }

    static caliper_ui::FillOptions to_fill(const caliper_ui::UiCanvasFillOptions& o) {
        caliper_ui::FillOptions out;
        out.rule = (o.rule == caliper_ui::UiCanvasFillRule::EvenOdd)
            ? caliper_ui::FillRule::EvenOdd
            : caliper_ui::FillRule::NonZero;
        out.id = o.id;
        out.hit_padding = o.hit_padding;
        return out;
    }

    static caliper_ui::StrokeOptions to_stroke(const caliper_ui::UiCanvasStrokeOptions& o) {
        caliper_ui::StrokeOptions out;
        switch (o.join) {
            case caliper_ui::UiCanvasLineJoin::Round: out.join = caliper_ui::LineJoin::Round; break;
            case caliper_ui::UiCanvasLineJoin::Bevel: out.join = caliper_ui::LineJoin::Bevel; break;
            case caliper_ui::UiCanvasLineJoin::Miter:
            default: out.join = caliper_ui::LineJoin::Miter; break;
        }
        switch (o.cap) {
            case caliper_ui::UiCanvasLineCap::Round: out.cap = caliper_ui::LineCap::Round; break;
            case caliper_ui::UiCanvasLineCap::Square: out.cap = caliper_ui::LineCap::Square; break;
            case caliper_ui::UiCanvasLineCap::Butt:
            default: out.cap = caliper_ui::LineCap::Butt; break;
        }
        out.miter_limit = o.miter_limit;
        out.screen_space_width = o.screen_space;
        out.id = o.id;
        out.hit_padding = o.hit_padding;
        return out;
    }

    static caliper_ui::TextOptions to_text(const caliper_ui::UiCanvasTextOptions& o) {
        caliper_ui::TextOptions out;
        out.font = nullptr;
        out.font_size = o.size > 0.0f ? o.size : (o.mono ? 13.0f : 15.0f);
        out.align_x = o.align_x;
        out.align_y = o.align_y;
        out.id = o.id;
        return out;
    }

    bool consume_err(std::string* err_out) {
        if (!surface_.has_error())
            return true;
        if (err_out)
            *err_out = surface_.last_error();
        surface_.clear_error();
        return false;
    }

    caliper_ui::VectorPointerScreen make_ptr() const {
        caliper_ui::VectorPointerScreen p;
        p.hovered = next_input.hovered;
        p.active = next_input.active;
        p.screen_pos = ImVec2(canvas_origin.x + next_input.x, canvas_origin.y + next_input.y);
        p.screen_delta = ImVec2(next_input.dx, next_input.dy);
        p.screen_press_origin = ImVec2(canvas_origin.x + next_input.origin_x, canvas_origin.y + next_input.origin_y);
        p.down = next_input.down.left;
        p.pressed = next_input.pressed.left;
        p.released = next_input.released.left;
        p.clicked = next_input.clicked.left;
        p.double_clicked = next_input.double_clicked.left;
        p.hit_enabled = next_input.hovered || next_input.active;
        return p;
    }

    caliper_ui::UiCanvasInput canvas_begin(std::string_view /*id*/, float w, float h) override {
        const ImVec2 clip_min = canvas_origin;
        const ImVec2 clip_max(canvas_origin.x + std::max(1.0f, w), canvas_origin.y + std::max(1.0f, h));
        surface_.begin(nullptr, clip_min, clip_max, canvas_origin, make_ptr());
        return next_input;
    }

    caliper_ui::UiCanvasRect canvas_reserve(std::string_view /*id*/, float w, float h) override {
        const float ew = std::max(1.0f, w);
        const float eh = std::max(1.0f, h);
        const ImVec2 clip_min = canvas_origin;
        const ImVec2 clip_max(canvas_origin.x + ew, canvas_origin.y + eh);
        surface_.begin(nullptr, clip_min, clip_max, ImVec2(0.0f, 0.0f), make_ptr());
        return caliper_ui::UiCanvasRect{canvas_origin.x, canvas_origin.y, ew, eh};
    }

    std::string canvas_finish() override {
        last_triangles = surface_.triangles_emitted();
        last_primitives = surface_.primitives_emitted();
        return surface_.finish();
    }

    void canvas_unwind() override { surface_.unwind(); }
    std::string canvas_hit() const override { return surface_.live_hit_id(); }
    caliper_ui::UiCanvasInput canvas_input() const override { return next_input; }

    caliper_ui::UiCanvasLocalPointer canvas_local_pointer() const override {
        const caliper_ui::VectorLocalPointer v = surface_.local_pointer();
        caliper_ui::UiCanvasLocalPointer o;
        o.hovered = v.hovered;
        o.active = v.active;
        o.x = v.x;
        o.y = v.y;
        o.dx = v.dx;
        o.dy = v.dy;
        o.origin_x = v.origin_x;
        o.origin_y = v.origin_y;
        o.drag_x = v.drag_x;
        o.drag_y = v.drag_y;
        o.down = v.down;
        o.pressed = v.pressed;
        o.dragging = v.dragging;
        o.released = v.released;
        o.clicked = v.clicked;
        o.double_clicked = v.double_clicked;
        return o;
    }

    bool canvas_push_transform(std::string* err) override {
        surface_.clear_error();
        return surface_.push_transform() ? true : consume_err(err);
    }
    bool canvas_pop_transform(std::string* err) override {
        surface_.clear_error();
        return surface_.pop_transform() ? true : consume_err(err);
    }
    void canvas_reset_transform() override { surface_.reset_transform(); }
    bool canvas_translate(float dx, float dy, std::string* err) override {
        surface_.clear_error();
        surface_.translate(dx, dy);
        return consume_err(err);
    }
    bool canvas_rotate(float r, std::string* err) override {
        surface_.clear_error();
        surface_.rotate(r);
        return consume_err(err);
    }
    bool canvas_scale(float sx, float sy, std::string* err) override {
        surface_.clear_error();
        surface_.scale(sx, sy);
        return consume_err(err);
    }
    std::pair<float, float> canvas_to_local(float sx, float sy) const override {
        const ImVec2 p = surface_.to_local(sx, sy);
        return {p.x, p.y};
    }
    std::pair<float, float> canvas_to_screen(float lx, float ly) const override {
        const ImVec2 p = surface_.to_screen(lx, ly);
        return {p.x, p.y};
    }

    void canvas_begin_path() override { surface_.begin_path(); }
    bool canvas_move_to(float x, float y, std::string* err) override {
        surface_.clear_error();
        return surface_.move_to(x, y) ? true : consume_err(err);
    }
    bool canvas_line_to(float x, float y, std::string* err) override {
        surface_.clear_error();
        return surface_.line_to(x, y) ? true : consume_err(err);
    }
    bool canvas_quad_to(float cx, float cy, float x, float y, std::string* err) override {
        surface_.clear_error();
        return surface_.quad_to(cx, cy, x, y) ? true : consume_err(err);
    }
    bool canvas_cubic_to(
        float c1x, float c1y, float c2x, float c2y, float x, float y, std::string* err) override {
        surface_.clear_error();
        return surface_.cubic_to(c1x, c1y, c2x, c2y, x, y) ? true : consume_err(err);
    }
    bool canvas_arc(
        float cx, float cy, float r, float a0, float a1, bool ccw, std::string* err) override {
        surface_.clear_error();
        return surface_.arc_to(cx, cy, r, a0, a1, ccw) ? true : consume_err(err);
    }
    void canvas_close_path() override { (void)surface_.close_path(); }
    bool canvas_fill(
        std::uint32_t col, const caliper_ui::UiCanvasFillOptions& opts, std::string* err) override {
        surface_.clear_error();
        (void)surface_.fill(col, to_fill(opts));
        return consume_err(err);
    }
    bool canvas_stroke(
        std::uint32_t col, float w, const caliper_ui::UiCanvasStrokeOptions& opts, std::string* err) override {
        surface_.clear_error();
        (void)surface_.stroke(col, w, to_stroke(opts));
        return consume_err(err);
    }
    bool canvas_polygon(
        const std::pair<float, float>* pts,
        std::size_t count,
        std::uint32_t col,
        const caliper_ui::UiCanvasFillOptions& opts,
        std::string* err) override {
        std::vector<ImVec2> v;
        v.reserve(count);
        for (std::size_t i = 0; i < count; ++i)
            v.emplace_back(pts[i].first, pts[i].second);
        surface_.clear_error();
        (void)surface_.polygon_filled(v, col, to_fill(opts));
        return consume_err(err);
    }
    bool canvas_polyline_ex(
        const std::pair<float, float>* pts,
        std::size_t count,
        std::uint32_t col,
        bool closed,
        float w,
        const caliper_ui::UiCanvasStrokeOptions& opts,
        bool /*has_opts*/,
        std::string* err) override {
        std::vector<ImVec2> v;
        v.reserve(count);
        for (std::size_t i = 0; i < count; ++i)
            v.emplace_back(pts[i].first, pts[i].second);
        surface_.clear_error();
        (void)surface_.polyline_stroked(v, closed, col, w, to_stroke(opts));
        return consume_err(err);
    }
    bool canvas_line_ex(
        float x1, float y1, float x2, float y2,
        std::uint32_t col, float w, const caliper_ui::UiCanvasStrokeOptions& opts,
        bool /*has_opts*/, std::string* err) override {
        surface_.clear_error();
        (void)surface_.line(x1, y1, x2, y2, col, w, to_stroke(opts));
        return consume_err(err);
    }
    bool canvas_bezier_cubic(
        float x0, float y0, float c1x, float c1y, float c2x, float c2y, float x3, float y3,
        std::uint32_t col, float w, const caliper_ui::UiCanvasStrokeOptions& opts, std::string* err) override {
        surface_.clear_error();
        (void)surface_.bezier_cubic(x0, y0, c1x, c1y, c2x, c2y, x3, y3, col, w, to_stroke(opts));
        return consume_err(err);
    }
    bool canvas_bezier_quad(
        float x0, float y0, float cx, float cy, float x2, float y2,
        std::uint32_t col, float w, const caliper_ui::UiCanvasStrokeOptions& opts, std::string* err) override {
        surface_.clear_error();
        (void)surface_.bezier_quad(x0, y0, cx, cy, x2, y2, col, w, to_stroke(opts));
        return consume_err(err);
    }
    bool canvas_rect_ex(
        float x, float y, float w, float h,
        std::uint32_t col, float thickness, const caliper_ui::UiCanvasStrokeOptions& opts,
        bool /*has_opts*/, std::string* err) override {
        surface_.clear_error();
        (void)surface_.rect_stroked(x, y, w, h, col, thickness, to_stroke(opts));
        return consume_err(err);
    }
    bool canvas_rect_filled_ex(
        float x, float y, float w, float h,
        std::uint32_t col, const caliper_ui::UiCanvasFillOptions& opts,
        bool /*has_opts*/, std::string* err) override {
        surface_.clear_error();
        (void)surface_.rect_filled(x, y, w, h, col, to_fill(opts));
        return consume_err(err);
    }
    bool canvas_rounded_rect(
        float x, float y, float w, float h, float r,
        std::uint32_t col, float thickness, const caliper_ui::UiCanvasStrokeOptions& opts, std::string* err) override {
        surface_.clear_error();
        (void)surface_.rounded_rect_stroked(x, y, w, h, r, col, thickness, to_stroke(opts));
        return consume_err(err);
    }
    bool canvas_rounded_rect_filled(
        float x, float y, float w, float h, float r,
        std::uint32_t col, const caliper_ui::UiCanvasFillOptions& opts, std::string* err) override {
        surface_.clear_error();
        (void)surface_.rounded_rect_filled(x, y, w, h, r, col, to_fill(opts));
        return consume_err(err);
    }
    bool canvas_circle_ex(
        float cx, float cy, float r,
        std::uint32_t col, float thickness, const caliper_ui::UiCanvasStrokeOptions& opts,
        bool /*has_opts*/, std::string* err) override {
        surface_.clear_error();
        (void)surface_.circle_stroked(cx, cy, r, col, thickness, to_stroke(opts));
        return consume_err(err);
    }
    bool canvas_circle_filled_ex(
        float cx, float cy, float r,
        std::uint32_t col, const caliper_ui::UiCanvasFillOptions& opts,
        bool /*has_opts*/, std::string* err) override {
        surface_.clear_error();
        (void)surface_.circle_filled(cx, cy, r, col, to_fill(opts));
        return consume_err(err);
    }
    bool canvas_ellipse(
        float cx, float cy, float rx, float ry,
        std::uint32_t col, float thickness, const caliper_ui::UiCanvasStrokeOptions& opts, std::string* err) override {
        surface_.clear_error();
        (void)surface_.ellipse_stroked(cx, cy, rx, ry, col, thickness, to_stroke(opts));
        return consume_err(err);
    }
    bool canvas_ellipse_filled(
        float cx, float cy, float rx, float ry,
        std::uint32_t col, const caliper_ui::UiCanvasFillOptions& opts, std::string* err) override {
        surface_.clear_error();
        (void)surface_.ellipse_filled(cx, cy, rx, ry, col, to_fill(opts));
        return consume_err(err);
    }
    bool canvas_text_ex(
        float x, float y, std::string_view text,
        std::uint32_t col, const caliper_ui::UiCanvasTextOptions& opts,
        bool /*has_table_opts*/, std::string* err) override {
        surface_.clear_error();
        (void)surface_.draw_text(x, y, text, col, to_text(opts));
        return consume_err(err);
    }
    std::pair<float, float> canvas_text_size(
        std::string_view text, const caliper_ui::UiCanvasTextOptions& opts) const override {
        const ImVec2 sz = surface_.measure_text(text, to_text(opts));
        return {sz.x, sz.y};
    }

private:
    caliper_ui::VectorSurface surface_;
};

}  // namespace

TEST_CASE("ui_piece: 2-D vector canvas strict Luau type declarations and option checks") {
    SUBCASE("all new canvas.* functions, option tables, CanvasInput extensions, and CanvasLocalPointer pass --!strict") {
        const std::string src = R"luau(
--!strict
return {
    draw = function(_ctx: UiContext): ()
        local w0, h0 = canvas.text_size("pre-measure")
        local w1, h1 = canvas.text_size("mono", true)
        local text_opts: CanvasTextOpts = { mono = true, size = 16, align_x = 0.5, align_y = 0.5, id = "lbl" }
        local w2, h2 = canvas.text_size("opts", text_opts)
        local _sum: number = w0 + h0 + w1 + h1 + w2 + h2

        local inp: CanvasInput = canvas.begin("vec_strict", 320, 200)
        local _ox: number = inp.origin_x
        local _oy: number = inp.origin_y
        local _pr: boolean = inp.pressed
        local _dr: boolean = inp.dragging
        local _bp: boolean = inp.buttons_pressed.left or inp.buttons_pressed.right or inp.buttons_pressed.middle
        local _ht: string? = inp.hit
        local _ = _ox + _oy + (if _pr or _dr or _bp or _ht ~= nil then 1 else 0)

        local lp: CanvasLocalPointer = canvas.local_pointer()
        local _lp_ok: boolean = lp.hovered or lp.active or lp.down or lp.pressed or lp.dragging or lp.released or lp.clicked or lp.double_clicked
        local _lp_n: number = lp.x + lp.y + lp.dx + lp.dy + lp.origin_x + lp.origin_y + lp.drag_x + lp.drag_y
        local _2 = _lp_n + (if _lp_ok then 1 else 0)

        canvas.push_transform()
        canvas.translate(10, 20)
        canvas.rotate(0.25)
        canvas.scale(1.5)
        canvas.scale(1.2, 0.8)
        local sx, sy = canvas.to_screen(5, 6)
        local lx, ly = canvas.to_local(sx, sy)
        local _3 = lx + ly
        canvas.reset_transform()
        canvas.pop_transform()

        local fopts: FillOpts = { rule = "evenodd", id = "path_fill", hit_padding = 2.0 }
        local sopts: StrokeOpts = {
            join = "round",
            cap = "square",
            miter_limit = 6.0,
            screen_space = true,
            id = "path_stroke",
            hit_padding = 1.5,
        }

        canvas.begin_path()
        canvas.move_to(10, 10)
        canvas.line_to(90, 10)
        canvas.quad_to(110, 40, 90, 80)
        canvas.cubic_to(60, 100, 30, 60, 10, 80)
        canvas.arc(50, 50, 12, 0, 3.14159)
        canvas.arc(50, 50, 12, 0, 3.14159, true)
        canvas.close_path()
        canvas.fill(theme.accent, fopts)
        canvas.stroke(theme.line, 2.5, sopts)

        canvas.polygon({ { 0, 0 }, { 40, 0 }, { 20, 30 } }, theme.plate, { rule = "nonzero", id = "poly" })
        canvas.polygon({ 0, 0, 40, 0, 20, 30 }, theme.plate)
        canvas.polyline({ { 0, 0 }, { 20, 20 } }, theme.line, false, 2.0, { join = "bevel", cap = "butt" })
        canvas.polyline({ 0, 0, 20, 20 }, theme.line, true, 1.5, sopts)
        canvas.line(0, 0, 50, 50, theme.accent, 2.0, sopts)
        canvas.bezier_cubic(0, 0, 10, 20, 30, 20, 40, 0, theme.warning, 2.0, sopts)
        canvas.bezier_quad(0, 0, 20, 30, 40, 0, theme.status_run, 2.0, sopts)
        canvas.rect(4, 4, 40, 20, theme.rule, 1.0, sopts)
        canvas.rect_filled(4, 4, 40, 20, theme.deep, fopts)
        canvas.rounded_rect(10, 10, 60, 30, 6, theme.rule, 1.5, sopts)
        canvas.rounded_rect_filled(10, 10, 60, 30, 6, theme.plate, fopts)
        canvas.circle(50, 50, 15, theme.accent, 2.0, sopts)
        canvas.circle_filled(50, 50, 15, theme.accent, fopts)
        canvas.ellipse(80, 60, 24, 12, theme.line, 1.5, sopts)
        canvas.ellipse_filled(80, 60, 24, 12, theme.plate, fopts)
        canvas.text(10, 10, "legacy bool", theme.text, true)
        canvas.text(20, 30, "styled", theme.text, text_opts)
        canvas.image(0, 0, 16, 16, { 0, 1, 1, 0 }, 2, 2, { colormap = "viridis" })

        local mid_hit: string? = canvas.hit()
        local end_hit: string? = canvas.finish()
        local _4 = if mid_hit ~= nil or end_hit ~= nil then 1 else 0
    end,
}
)luau";
        const caliper_ui::UiCheckResult res = caliper_ui::check_and_compile_ui_piece(src);
        CHECK_MESSAGE(res.ok(), res.diagnostic.code << ": " << res.diagnostic.message);
    }

    SUBCASE("mismatched field types in FillOpts, StrokeOpts, and CanvasTextOpts fail strict type check") {
        const char* bad_sources[] = {
            "--!strict\nreturn { draw = function(_ctx: UiContext): ()\n"
            "    canvas.begin(\"c\", 100, 100)\n"
            "    canvas.rect_filled(0, 0, 10, 10, theme.accent, { rule = 123 })\n"
            "    canvas.finish()\nend }\n",
            "--!strict\nreturn { draw = function(_ctx: UiContext): ()\n"
            "    canvas.begin(\"c\", 100, 100)\n"
            "    canvas.line(0, 0, 10, 10, theme.accent, 2.0, { join = 42 })\n"
            "    canvas.finish()\nend }\n",
            "--!strict\nreturn { draw = function(_ctx: UiContext): ()\n"
            "    canvas.begin(\"c\", 100, 100)\n"
            "    canvas.text(0, 0, \"hi\", theme.text, { size = \"large\" })\n"
            "    canvas.finish()\nend }\n",
            "--!strict\nreturn { draw = function(_ctx: UiContext): ()\n"
            "    canvas.begin(\"c\", 100, 100)\n"
            "    canvas.scale(\"two\")\n"
            "    canvas.finish()\nend }\n",
        };
        for (const char* src : bad_sources) {
            const caliper_ui::UiCheckResult res = caliper_ui::check_and_compile_ui_piece(src);
            CHECK_FALSE(res.ok());
            CHECK(res.diagnostic.code == caliper_codes::kPieceUiTypeError);
        }
    }
}

TEST_CASE("ui_piece: headless VectorSurface hit-testing, evenodd holes, transforms, error isolation, and limits") {
    SUBCASE("painter-order hit-testing, evenodd hole exclusion, transforms, and failed-frame cache isolation") {
        const std::string src = R"luau(
--!strict
return {
    draw = function(_ctx: UiContext): ()
        local mode_raw = state.get("mode")
        local mode: number = if type(mode_raw) == "number" then mode_raw else 0

        local inp = canvas.begin("vec", 300, 200)
        state.set("cached_hit", inp.hit or "none")

        -- Background filled rect
        canvas.rect_filled(10, 10, 180, 140, theme.plate, { id = "bg" })
        local h_after_bg = canvas.hit()
        state.set("after_bg", h_after_bg or "none")

        -- Holed path with evenodd vs nonzero: outer [30..130, 30..130], inner hole [60..100, 60..100]
        canvas.begin_path()
        canvas.move_to(30, 30)
        canvas.line_to(130, 30)
        canvas.line_to(130, 130)
        canvas.line_to(30, 130)
        canvas.close_path()
        canvas.move_to(60, 60)
        canvas.line_to(100, 60)
        canvas.line_to(100, 100)
        canvas.line_to(60, 100)
        canvas.close_path()
        local rule = if mode == 1 then "nonzero" else "evenodd"
        canvas.fill(theme.accent, { rule = rule, id = "donut" })

        -- Overlapping front shape inside nested transform: translate(150, 80) + scale(2) -> local (0, 0) = canvas (150, 80), r=10 -> r=20
        canvas.push_transform()
        canvas.translate(150, 80)
        canvas.scale(2.0)
        local lp = canvas.local_pointer()
        state.set("lp_xy", { lp.x, lp.y, lp.origin_x, lp.origin_y, lp.drag_x, lp.drag_y })
        local sx, sy = canvas.to_screen(5, -3)
        local lx, ly = canvas.to_local(sx, sy)
        state.set("roundtrip", { sx, sy, lx, ly })
        canvas.circle_filled(0, 0, 10, theme.warning, { id = "front" })
        canvas.pop_transform()

        -- Curves and stroke joins/caps
        canvas.bezier_cubic(10, 160, 60, 130, 120, 190, 180, 160, theme.line, 4.0, { cap = "round", join = "round", id = "cubic" })
        canvas.bezier_quad(190, 160, 230, 120, 280, 160, theme.status_run, 3.0, { cap = "square", join = "bevel", id = "quad" })
        canvas.rounded_rect_filled(200, 20, 70, 40, 8, theme.deep, { id = "rrect" })
        canvas.rounded_rect(200, 20, 70, 40, 8, theme.rule, 1.5, { join = "miter", miter_limit = 4.0 })
        canvas.ellipse_filled(240, 100, 30, 18, theme.plate_hover, { id = "oval" })
        canvas.ellipse(240, 100, 30, 18, theme.line, 1.0)
        canvas.text(240, 100, "OVAL", theme.text, { mono = true, size = 14, align_x = 0.5, align_y = 0.5, id = "oval_txt" })

        local final_hit = canvas.finish()
        state.set("final_hit", final_hit or "none")

        if mode == 99 then
            error("simulated post-finish fault")
        end
    end,
}
)luau";

        caliper_ui::UiVm vm;
        REQUIRE_MESSAGE(vm.load(src), vm.diagnostic().code << ": " << vm.diagnostic().message);

        HeadlessVectorBackend backend;
        backend.canvas_origin = ImVec2(100.0f, 50.0f);

        auto find_state = [](const caliper_ui::UiFrameResult& r, const char* id) -> nlohmann::json {
            for (const auto& w : r.state_writes) {
                if (w.id == id)
                    return w.value;
            }
            return nullptr;
        };

        // Frame 1: Pointer at canvas (80, 80) = inside inner hole of "donut" -> evenodd misses "donut", hits "bg"!
        backend.next_input = caliper_ui::UiCanvasInput{};
        backend.next_input.hovered = true;
        backend.next_input.x = 80.0f;
        backend.next_input.y = 80.0f;
        backend.next_input.origin_x = 70.0f;
        backend.next_input.origin_y = 60.0f;

        caliper_ui::UiFrameInput in1;
        in1.frame = 1;
        const auto r1 = vm.frame(in1, backend);
        REQUIRE_MESSAGE(r1.ok(), r1.error.code << ": " << r1.error.message);
        CHECK(backend.last_triangles > 0);
        CHECK(find_state(r1, "cached_hit") == "none");
        CHECK(find_state(r1, "after_bg") == "bg");
        CHECK(find_state(r1, "final_hit") == "bg");
        CHECK(vm.last_canvas_hit("vec") == "bg");

        // Verify local_pointer under translate(150, 80) + scale(2.0):
        // canvas (80, 80) -> local ((80 - 150)/2, (80 - 80)/2) = (-35, 0)
        // origin (70, 60) -> local ((70 - 150)/2, (60 - 80)/2) = (-40, -10) -> drag = (+5, +10)
        const auto lp1 = find_state(r1, "lp_xy");
        REQUIRE(lp1.is_array());
        CHECK(lp1[0].get<double>() == doctest::Approx(-35.0));
        CHECK(lp1[1].get<double>() == doctest::Approx(0.0));
        CHECK(lp1[2].get<double>() == doctest::Approx(-40.0));
        CHECK(lp1[3].get<double>() == doctest::Approx(-10.0));
        CHECK(lp1[4].get<double>() == doctest::Approx(5.0));
        CHECK(lp1[5].get<double>() == doctest::Approx(10.0));

        // Verify to_screen / to_local roundtrip: local (5, -3) -> screen (100+150+10, 50+80-6) = (260, 124)
        const auto rt1 = find_state(r1, "roundtrip");
        REQUIRE(rt1.is_array());
        CHECK(rt1[0].get<double>() == doctest::Approx(260.0));
        CHECK(rt1[1].get<double>() == doctest::Approx(124.0));
        CHECK(rt1[2].get<double>() == doctest::Approx(5.0));
        CHECK(rt1[3].get<double>() == doctest::Approx(-3.0));

        // Frame 2: Same point (80, 80) with mode=1 ("nonzero") -> both CW loops give winding 2 != 0 -> hits "donut"!
        // Also sees Frame 1's cached_hit == "bg".
        caliper_ui::UiFrameInput in2;
        in2.frame = 2;
        in2.states["mode"] = 1;
        const auto r2 = vm.frame(in2, backend);
        REQUIRE_MESSAGE(r2.ok(), r2.error.code << ": " << r2.error.message);
        CHECK(find_state(r2, "cached_hit") == "bg");
        CHECK(find_state(r2, "final_hit") == "donut");
        CHECK(vm.last_canvas_hit("vec") == "donut");

        // Frame 3: Pointer at (155, 80) where "bg" and transformed "front" overlap -> painter's order hits "front"!
        backend.next_input.x = 155.0f;
        backend.next_input.y = 80.0f;
        caliper_ui::UiFrameInput in3;
        in3.frame = 3;
        const auto r3 = vm.frame(in3, backend);
        REQUIRE_MESSAGE(r3.ok(), r3.error.code << ": " << r3.error.message);
        CHECK(find_state(r3, "cached_hit") == "donut");
        CHECK(find_state(r3, "after_bg") == "bg");
        CHECK(find_state(r3, "final_hit") == "front");
        CHECK(vm.last_canvas_hit("vec") == "front");

        // Frame 4: Move to "rrect" at (220, 35) and throw after canvas.finish() -> failed frame MUST NOT corrupt last_canvas_hit!
        backend.next_input.x = 220.0f;
        backend.next_input.y = 35.0f;
        caliper_ui::UiFrameInput in4;
        in4.frame = 4;
        in4.states["mode"] = 99;
        const auto r4 = vm.frame(in4, backend);
        CHECK_FALSE(r4.ok());
        CHECK(r4.error.code == caliper_codes::kProgramUiError);
        CHECK(vm.last_canvas_hit("vec") == "front");
    }

    SUBCASE("invalid option strings, transform depth/underflow, subpath/point limits, and unstarted canvas errors") {
        struct ErrorCase {
            const char* name;
            const char* body;
            const char* expected_substr;
        };

        const ErrorCase cases[] = {
            {"bad_fill_rule",
             "canvas.begin(\"c\", 100, 100); canvas.rect_filled(0, 0, 10, 10, theme.accent, { rule = \"winding\" })",
             "FillOpts.rule"},
            {"unknown_fill_key",
             "canvas.begin(\"c\", 100, 100); canvas.rect_filled(0, 0, 10, 10, theme.accent, { fill_rule = \"evenodd\" })",
             "unknown canvas FillOpts key"},
            {"bad_stroke_join",
             "canvas.begin(\"c\", 100, 100); canvas.line(0, 0, 10, 10, theme.accent, 2.0, { join = \"sharp\" })",
             "StrokeOpts.join"},
            {"unknown_stroke_key",
             "canvas.begin(\"c\", 100, 100); canvas.line(0, 0, 10, 10, theme.accent, 2.0, { line_cap = \"round\" })",
             "unknown canvas StrokeOpts key"},
            {"bad_stroke_cap",
             "canvas.begin(\"c\", 100, 100); canvas.line(0, 0, 10, 10, theme.accent, 2.0, { cap = \"flat\" })",
             "StrokeOpts.cap"},
            {"unknown_text_key",
             "canvas.begin(\"c\", 100, 100); canvas.text(0, 0, \"hi\", theme.text, { weight = 700 })",
             "unknown canvas CanvasTextOpts key"},
            {"negative_hit_padding",
             "canvas.begin(\"c\", 100, 100); canvas.rect_filled(0, 0, 10, 10, theme.accent, { hit_padding = -2 })",
             "hit_padding"},
            {"negative_arc_radius",
             "canvas.begin(\"c\", 100, 100); canvas.arc(10, 10, -5, 0, 3.14)",
             "non-negative"},
            {"pop_transform_underflow",
             "canvas.begin(\"c\", 100, 100); canvas.pop_transform()",
             "underflow"},
            {"push_transform_overflow",
             "canvas.begin(\"c\", 100, 100); for _i = 1, 65 do canvas.push_transform() end",
             "64"},
            {"subpath_overflow",
             "canvas.begin(\"c\", 100, 100); canvas.begin_path(); for i = 1, 257 do canvas.move_to(i, 0) end",
             "256"},
            {"path_points_overflow",
             "canvas.begin(\"c\", 100, 100); canvas.begin_path(); canvas.move_to(0, 0); for i = 1, 16385 do canvas.line_to(i % 100, i % 50) end",
             "16384"},
            {"before_begin_hit",
             "local _h = canvas.hit()",
             "canvas.begin or canvas.reserve"},
            {"before_begin_local_pointer",
             "local _lp = canvas.local_pointer()",
             "canvas.begin or canvas.reserve"},
            {"after_finish_draw",
             "canvas.begin(\"c\", 100, 100); canvas.finish(); canvas.rect_filled(0, 0, 10, 10, theme.accent)",
             "canvas.begin or canvas.reserve"},
        };

        for (const ErrorCase& tc : cases) {
            CAPTURE(tc.name);
            const std::string src =
                "--!strict\nreturn {\n    draw = function(_ctx: UiContext): ()\n        " +
                std::string(tc.body) + "\n    end,\n}\n";
            caliper_ui::UiVm vm;
            caliper_ui::UiFrameLimits lim;
            lim.max_steps = 200000;
            lim.max_frame_ms = 5000.0;
            lim.max_vector_transform_depth = 64;
            lim.max_vector_subpaths = 256;
            lim.max_vector_path_points = 16384;
            REQUIRE_MESSAGE(vm.load(src, lim), vm.diagnostic().code << ": " << vm.diagnostic().message);
            HeadlessVectorBackend backend;
            caliper_ui::VectorLimits vl;
            vl.max_transform_depth = 64;
            vl.max_subpaths = 256;
            vl.max_path_points = 16384;
            backend.set_limits(vl);
            caliper_ui::UiFrameInput in;
            const auto res = vm.frame(in, backend);
            CHECK_FALSE(res.ok());
            CHECK(res.error.code == (std::string(tc.name) == "push_transform_overflow"
                ? caliper_codes::kProgramUiOverLimits : caliper_codes::kProgramUiError));
            CHECK_MESSAGE(
                res.error.message.find(tc.expected_substr) != std::string::npos,
                "actual message: " << res.error.message);
        }
    }
}

TEST_CASE("ui_piece: ImGuiUiBackend canvas.begin local_pointer drag, text metrics, unwind, and 20k/65k limits") {
    HeadlessImGui ui;
    ImGuiErrorCounter errors;
    const caliper_ui::UiLookColors look = caliper_ui::sternbild_ui_look();

    SUBCASE("canvas.begin local coordinates, transformed local_pointer drag/release delta, and hit caching") {
        const std::string src = R"luau(
--!strict
return {
    draw = function(_ctx: UiContext): ()
        local tw_ui, th_ui = canvas.text_size("Hello", false)
        local tw_big, th_big = canvas.text_size("Hello", { mono = true, size = 24 })
        if tw_ui <= 0 or th_ui <= 0 or th_big <= th_ui then
            error("unexpected canvas.text_size metrics")
        end

        local inp = canvas.begin("vec_drag", 260, 160)
        canvas.rect_filled(0, 0, 260, 160, theme.deep)

        canvas.push_transform()
        canvas.translate(40, 20)
        canvas.scale(2.0, 2.0)
        local lp = canvas.local_pointer()
        canvas.circle_filled(25, 25, 12, theme.accent, { id = "knob" })
        canvas.text(25, 25, "K", theme.text, { mono = true, size = 12, align_x = 0.5, align_y = 0.5 })
        canvas.pop_transform()

        -- Also exercise canvas.image under canvas.begin and under rotation
        canvas.image(180, 10, 24, 24, { 0, 1, 1, 0 }, 2, 2, { colormap = "viridis", border = true })
        canvas.push_transform()
        canvas.translate(210, 100)
        canvas.rotate(0.4)
        canvas.image(-10, -10, 20, 20, { 1, 0, 0, 1 }, 2, 2, { colormap = "magma", border = true })
        canvas.pop_transform()

        local end_hit = canvas.finish()
        state.set("hit_prev", inp.hit or "none")
        state.set("hit_end", end_hit or "none")
        state.set("ptr", {
            inp.pressed and 1 or 0,
            inp.dragging and 1 or 0,
            inp.released and 1 or 0,
            inp.origin_x,
            inp.origin_y,
            inp.drag_x,
            inp.drag_y,
            lp.pressed and 1 or 0,
            lp.dragging and 1 or 0,
            lp.released and 1 or 0,
            lp.x,
            lp.y,
            lp.origin_x,
            lp.origin_y,
            lp.drag_x,
            lp.drag_y,
            inp.buttons_pressed.left and 1 or 0,
        })
    end,
}
)luau";

        caliper_ui::UiPanelHost host;
        host.set_piece("prog_vec_drag", "sha256:vec_drag", src);
        REQUIRE_MESSAGE(host.diagnostic().ok(), host.diagnostic().code << ": " << host.diagnostic().message);

        std::uint64_t frame_num = 0;
        auto run_frame = [&]() -> caliper_ui::UiPanelDrawOutput {
            ui.new_frame();
            ImGui::SetNextWindowPos(ImVec2(0.0f, 0.0f));
            ImGui::SetNextWindowSize(ImVec2(640.0f, 480.0f));
            ImGui::Begin("Vector Drag Host");
            caliper_ui::UiFrameInput input;
            input.frame = ++frame_num;
            const caliper_ui::UiPanelDrawOutput out =
                host.draw(ImVec2(20.0f, 30.0f), ImVec2(600.0f, 440.0f), input, look);
            ImGui::End();
            ui.end_frame();
            REQUIRE_MESSAGE(out.error.ok(), out.error.code << ": " << out.error.message);
            return out;
        };

        auto get_state = [](const caliper_ui::UiPanelDrawOutput& out, const char* id) -> nlohmann::json {
            for (const auto& w : out.state_writes) {
                if (w.id == id)
                    return w.value;
            }
            return nullptr;
        };

        ImGuiIO& io = ImGui::GetIO();
        // Frame 1: park mouse away to obtain canvas origin.
        io.AddMousePosEvent(-FLT_MAX, -FLT_MAX);
        const auto f1 = run_frame();
        REQUIRE(f1.widgets.size() == 1);
        const float rx = f1.widgets[0].rect[0];
        const float ry = f1.widgets[0].rect[1];
        CHECK(get_state(f1, "hit_end") == "none");

        // Knob center in local coords (25, 25) -> under translate(40, 20) + scale(2) -> canvas (90, 70).
        const float kx = rx + 90.0f;
        const float ky = ry + 70.0f;

        // Frame 2: hover over knob -> hit_end == "knob", hit_prev == "none".
        io.AddMousePosEvent(kx, ky);
        const auto f2 = run_frame();
        CHECK(get_state(f2, "hit_prev") == "none");
        CHECK(get_state(f2, "hit_end") == "knob");

        // Frame 3: press left on knob -> hit_prev == "knob", pressed == 1, dragging == 1, origin == (90, 70) / local (25, 25).
        io.AddMouseButtonEvent(ImGuiMouseButton_Left, true);
        const auto f3 = run_frame();
        CHECK(get_state(f3, "hit_prev") == "knob");
        const auto p3 = get_state(f3, "ptr");
        CHECK(p3[0].get<double>() == 1.0);   // inp.pressed
        CHECK(p3[1].get<double>() == 1.0);   // inp.dragging
        CHECK(p3[2].get<double>() == 0.0);   // inp.released
        CHECK(p3[3].get<double>() == doctest::Approx(90.0));  // inp.origin_x
        CHECK(p3[4].get<double>() == doctest::Approx(70.0));  // inp.origin_y
        CHECK(p3[7].get<double>() == 1.0);   // lp.pressed
        CHECK(p3[8].get<double>() == 1.0);   // lp.dragging
        CHECK(p3[10].get<double>() == doctest::Approx(25.0)); // lp.x
        CHECK(p3[11].get<double>() == doctest::Approx(25.0)); // lp.y
        CHECK(p3[16].get<double>() == 1.0);  // buttons_pressed.left

        // Frame 4: drag +40, +20 screen px -> +20, +10 local units!
        io.AddMousePosEvent(kx + 40.0f, ky + 20.0f);
        const auto f4 = run_frame();
        const auto p4 = get_state(f4, "ptr");
        CHECK(p4[0].get<double>() == 0.0);   // inp.pressed false after press frame
        CHECK(p4[1].get<double>() == 1.0);   // inp.dragging
        CHECK(p4[5].get<double>() == doctest::Approx(40.0));  // inp.drag_x
        CHECK(p4[6].get<double>() == doctest::Approx(20.0));  // inp.drag_y
        CHECK(p4[10].get<double>() == doctest::Approx(45.0)); // lp.x
        CHECK(p4[11].get<double>() == doctest::Approx(35.0)); // lp.y
        CHECK(p4[14].get<double>() == doctest::Approx(20.0)); // lp.drag_x
        CHECK(p4[15].get<double>() == doctest::Approx(10.0)); // lp.drag_y

        // Frame 5: release -> inp.released == 1, dragging == 0, AND origin/drag deltas are PRESERVED!
        io.AddMouseButtonEvent(ImGuiMouseButton_Left, false);
        const auto f5 = run_frame();
        const auto p5 = get_state(f5, "ptr");
        CHECK(p5[1].get<double>() == 0.0);   // inp.dragging false
        CHECK(p5[2].get<double>() == 1.0);   // inp.released true
        CHECK(p5[3].get<double>() == doctest::Approx(90.0));  // inp.origin_x preserved
        CHECK(p5[4].get<double>() == doctest::Approx(70.0));  // inp.origin_y preserved
        CHECK(p5[5].get<double>() == doctest::Approx(40.0));  // inp.drag_x preserved
        CHECK(p5[6].get<double>() == doctest::Approx(20.0));  // inp.drag_y preserved
        CHECK(p5[9].get<double>() == 1.0);   // lp.released true
        CHECK(p5[12].get<double>() == doctest::Approx(25.0)); // lp.origin_x preserved
        CHECK(p5[13].get<double>() == doctest::Approx(25.0)); // lp.origin_y preserved
        CHECK(p5[14].get<double>() == doctest::Approx(20.0)); // lp.drag_x preserved
        CHECK(p5[15].get<double>() == doctest::Approx(10.0)); // lp.drag_y preserved

        CHECK_MESSAGE(errors.count == 0, errors.first_message);
    }

    SUBCASE("fault mid-canvas.begin unwinds ImDrawList clip stack cleanly with zero ImGui errors") {
        const std::string src = R"luau(
--!strict
return {
    draw = function(_ctx: UiContext): ()
        canvas.begin("fault_vec", 200, 120)
        canvas.push_transform()
        canvas.translate(20, 20)
        canvas.rect_filled(0, 0, 50, 50, theme.accent, { id = "box" })
        error("mid-vector fault")
    end,
}
)luau";
        caliper_ui::UiPanelHost host;
        host.set_piece("prog_vec_fault", "sha256:vec_fault", src);
        REQUIRE_MESSAGE(host.diagnostic().ok(), host.diagnostic().code << ": " << host.diagnostic().message);

        ui.new_frame();
        ImGui::SetNextWindowPos(ImVec2(0.0f, 0.0f));
        ImGui::SetNextWindowSize(ImVec2(600.0f, 480.0f));
        ImGui::Begin("Vector Fault Host");
        caliper_ui::UiFrameInput input;
        const caliper_ui::UiPanelDrawOutput out =
            host.draw(ImVec2(10.0f, 30.0f), ImVec2(580.0f, 460.0f), input, look);
        ImGui::End();
        ui.end_frame();

        CHECK(out.error_card);
        CHECK(out.error.code == caliper_codes::kProgramUiError);
        CHECK_MESSAGE(errors.count == 0, errors.first_message);
    }

    SUBCASE("20,000 vector primitives succeed in one frame and 65,537 trips program.ui_over_limits") {
        const std::string ok_20k_src = R"luau(
--!strict
return {
    draw = function(_ctx: UiContext): ()
        canvas.begin("stress_20k", 300, 200)
        for i = 0, 19999 do
            local x = (i % 100) * 3
            local y = math.floor(i / 100)
            canvas.rect_filled(x, y, 2, 1, theme.accent)
        end
        canvas.finish()
    end,
}
)luau";
        caliper_ui::UiFrameLimits lim_20k;
        lim_20k.max_frame_ms = 0.0;
        lim_20k.max_vector_subpaths = 20000;
        caliper_ui::UiPanelHost host_20k;
        host_20k.set_piece("prog_vec_20k", "sha256:vec_20k", ok_20k_src, lim_20k);
        REQUIRE_MESSAGE(host_20k.diagnostic().ok(), host_20k.diagnostic().code << ": " << host_20k.diagnostic().message);

        ui.new_frame();
        ImGui::SetNextWindowPos(ImVec2(0.0f, 0.0f));
        ImGui::SetNextWindowSize(ImVec2(640.0f, 480.0f));
        ImGui::Begin("Vector 20k Host");
        caliper_ui::UiFrameInput input;
        const caliper_ui::UiPanelDrawOutput out_20k =
            host_20k.draw(ImVec2(10.0f, 30.0f), ImVec2(600.0f, 460.0f), input, look);
        ImGui::End();
        ImGui::Render();

        CHECK_FALSE(out_20k.error_card);
        CHECK_MESSAGE(out_20k.error.ok(), out_20k.error.code << ": " << out_20k.error.message);
        CHECK(out_20k.canvas_primitives_drawn == 20000);
        CHECK(ImGui::GetDrawData() != nullptr);
        CHECK(ImGui::GetDrawData()->TotalVtxCount > 0);
        CHECK_MESSAGE(errors.count == 0, errors.first_message);

        // Exceeding kCanvasPrimitivesMax trips program.ui_over_limits cleanly.
        const std::string over_65k_src =
            "--!strict\nreturn {\n    draw = function(_ctx: UiContext): ()\n"
            "        canvas.begin(\"stress_cap\", 300, 200)\n"
            "        for i = 1, " +
            std::to_string(caliper_ui::limits::kCanvasPrimitivesMax + 1) +
            " do\n            canvas.rect_filled(i % 200, 0, 2, 2, theme.accent)\n"
            "        end\n        canvas.finish()\n    end,\n}\n";
        caliper_ui::UiFrameLimits lim_65k;
        lim_65k.max_steps = 500000;
        lim_65k.max_frame_ms = 5000.0;
        caliper_ui::UiPanelHost host_65k;
        host_65k.set_piece("prog_vec_65k", "sha256:vec_65k", over_65k_src, lim_65k);
        REQUIRE_MESSAGE(host_65k.diagnostic().ok(), host_65k.diagnostic().code << ": " << host_65k.diagnostic().message);

        ui.new_frame();
        ImGui::SetNextWindowPos(ImVec2(0.0f, 0.0f));
        ImGui::SetNextWindowSize(ImVec2(640.0f, 480.0f));
        ImGui::Begin("Vector 65k Host");
        const caliper_ui::UiPanelDrawOutput out_65k =
            host_65k.draw(ImVec2(10.0f, 30.0f), ImVec2(600.0f, 460.0f), input, look);
        ImGui::End();
        ui.end_frame();

        CHECK(out_65k.error_card);
        CHECK(out_65k.error.code == caliper_codes::kProgramUiOverLimits);
        CHECK_MESSAGE(errors.count == 0, errors.first_message);
    }
}

TEST_CASE("ui_piece: PR 3 review regressions (painter order, scope guards, float bounds, winding, release delta, points)") {
    HeadlessImGui ui;
    ImGuiErrorCounter errors;
    const caliper_ui::UiLookColors look = caliper_ui::sternbild_ui_look();

    auto inspect_draw_order = [](ImDrawData* dd, ImU32 bg_col, ImU32 fg_col) {
        struct OrderStats {
            int bg_tris = 0;
            int fg_tris = 0;
            std::size_t max_bg_seq = 0;
            std::size_t min_fg_seq = std::numeric_limits<std::size_t>::max();
            bool found_same_list = false;
        } stats;
        REQUIRE(dd != nullptr);
        for (int n = 0; n < dd->CmdListsCount; ++n) {
            const ImDrawList* dl = dd->CmdLists[n];
            int bg = 0;
            int fg = 0;
            std::size_t max_bg = 0;
            std::size_t min_fg = std::numeric_limits<std::size_t>::max();
            std::size_t seq = 0;
            for (int ci = 0; ci < dl->CmdBuffer.Size; ++ci) {
                const ImDrawCmd& cmd = dl->CmdBuffer[ci];
                for (unsigned int e = 0; e + 2 < cmd.ElemCount; e += 3) {
                    const ImDrawVert& v0 = dl->VtxBuffer[cmd.VtxOffset + dl->IdxBuffer[cmd.IdxOffset + e + 0]];
                    const ImDrawVert& v1 = dl->VtxBuffer[cmd.VtxOffset + dl->IdxBuffer[cmd.IdxOffset + e + 1]];
                    const ImDrawVert& v2 = dl->VtxBuffer[cmd.VtxOffset + dl->IdxBuffer[cmd.IdxOffset + e + 2]];
                    if (v0.col == bg_col || v1.col == bg_col || v2.col == bg_col) {
                        ++bg;
                        max_bg = seq;
                    }
                    if (v0.col == fg_col || v1.col == fg_col || v2.col == fg_col) {
                        ++fg;
                        if (seq < min_fg)
                            min_fg = seq;
                    }
                    ++seq;
                }
            }
            if (bg > 0 && fg > 0) {
                stats.bg_tris = bg;
                stats.fg_tris = fg;
                stats.max_bg_seq = max_bg;
                stats.min_fg_seq = min_fg;
                stats.found_same_list = true;
                break;
            }
        }
        return stats;
    };

    SUBCASE("F1: VectorSurface::flush keeps surface active and preserves painter order before canvas.image and legacy calls") {
        // 1a. canvas.begin -> canvas.rect_filled -> canvas.image -> canvas.finish (no intervening canvas.text)
        std::uint32_t img_col = 0;
        REQUIRE(caliper_ui::evaluate_ui_colormap("viridis", 1.0, &img_col));
        const ImU32 bg_col = IM_COL32(17, 34, 51, 255);

        const std::string src_img = R"luau(
--!strict
return {
    draw = function(_ctx: UiContext): ()
        canvas.begin("order_img", 160, 120)
        canvas.rect_filled(0, 0, 160, 120, theme.rgba(17, 34, 51, 255))
        canvas.image(20, 20, 60, 60, { 1, 1, 1, 1 }, 2, 2, { colormap = "viridis", min = 0.0, max = 1.0, border = false })
        canvas.finish()
    end,
}
)luau";
        caliper_ui::UiPanelHost host_img;
        host_img.set_piece("prog_order_img", "sha256:order_img", src_img);
        REQUIRE_MESSAGE(host_img.diagnostic().ok(), host_img.diagnostic().message);

        ui.new_frame();
        ImGui::SetNextWindowPos(ImVec2(0.0f, 0.0f));
        ImGui::SetNextWindowSize(ImVec2(400.0f, 300.0f));
        ImGui::Begin("Order Image Host");
        caliper_ui::UiFrameInput in_img;
        const auto out_img = host_img.draw(ImVec2(10.0f, 30.0f), ImVec2(380.0f, 280.0f), in_img, look);
        ImGui::End();
        ImGui::Render();

        REQUIRE_MESSAGE(out_img.error.ok(), out_img.error.message);
        const auto st_img = inspect_draw_order(ImGui::GetDrawData(), bg_col, static_cast<ImU32>(img_col));
        CHECK(st_img.found_same_list);
        CHECK(st_img.bg_tris > 0);
        CHECK(st_img.fg_tris > 0);
        CHECK(st_img.max_bg_seq < st_img.min_fg_seq);

        // 1b. canvas.reserve -> canvas.rounded_rect_filled (VectorSurface) -> canvas.line (legacy ImDrawList)
        const ImU32 fg_line_col = IM_COL32(220, 80, 40, 255);
        const std::string src_legacy = R"luau(
--!strict
return {
    draw = function(_ctx: UiContext): ()
        local r = canvas.reserve("order_legacy", 160, 120)
        canvas.rounded_rect_filled(r.x, r.y, r.w, r.h, 8, theme.rgba(17, 34, 51, 255))
        canvas.line(r.x + 10, r.y + 10, r.x + 120, r.y + 90, theme.rgba(220, 80, 40, 255), 3.0)
    end,
}
)luau";
        caliper_ui::UiPanelHost host_legacy;
        host_legacy.set_piece("prog_order_legacy", "sha256:order_legacy", src_legacy);
        REQUIRE_MESSAGE(host_legacy.diagnostic().ok(), host_legacy.diagnostic().message);

        ui.new_frame();
        ImGui::SetNextWindowPos(ImVec2(0.0f, 0.0f));
        ImGui::SetNextWindowSize(ImVec2(400.0f, 300.0f));
        ImGui::Begin("Order Legacy Host");
        caliper_ui::UiFrameInput in_leg;
        const auto out_leg = host_legacy.draw(ImVec2(10.0f, 30.0f), ImVec2(380.0f, 280.0f), in_leg, look);
        ImGui::End();
        ImGui::Render();

        REQUIRE_MESSAGE(out_leg.error.ok(), out_leg.error.message);
        const auto st_leg = inspect_draw_order(ImGui::GetDrawData(), bg_col, fg_line_col);
        CHECK(st_leg.found_same_list);
        CHECK(st_leg.bg_tris > 0);
        CHECK(st_leg.fg_tris > 0);
        CHECK(st_leg.max_bg_seq < st_leg.min_fg_seq);
        CHECK_MESSAGE(errors.count == 0, errors.first_message);
    }

    SUBCASE("F2: canvas.begin rejects non-tooltip ui.* and plot.begin, allows ui.tooltip, and canvas.reserve syncs closure") {
        auto run_both_backends = [&](const std::string& src, bool expect_ok, const char* expected_substr) {
            // HeadlessVectorBackend
            {
                caliper_ui::UiVm vm;
                REQUIRE_MESSAGE(vm.load(src), vm.diagnostic().code << ": " << vm.diagnostic().message);
                HeadlessVectorBackend backend;
                caliper_ui::UiFrameInput in;
                const auto res = vm.frame(in, backend);
                if (expect_ok) {
                    CHECK_MESSAGE(res.ok(), res.error.code << ": " << res.error.message);
                } else {
                    CHECK_FALSE(res.ok());
                    CHECK(res.error.code == caliper_codes::kProgramUiError);
                    CHECK_MESSAGE(
                        res.error.message.find(expected_substr) != std::string::npos,
                        "headless actual: " << res.error.message);
                }
            }
            // ImGuiUiBackend via UiPanelHost
            {
                caliper_ui::UiPanelHost host;
                host.set_piece("prog_f2", "sha256:f2", src);
                REQUIRE_MESSAGE(host.diagnostic().ok(), host.diagnostic().message);

                ui.new_frame();
                ImGui::SetNextWindowPos(ImVec2(0.0f, 0.0f));
                ImGui::SetNextWindowSize(ImVec2(480.0f, 360.0f));
                ImGui::Begin("F2 Host");
                caliper_ui::UiFrameInput in;
                const auto out = host.draw(ImVec2(10.0f, 30.0f), ImVec2(460.0f, 340.0f), in, look);
                ImGui::End();
                ui.end_frame();

                if (expect_ok) {
                    CHECK_FALSE(out.error_card);
                    CHECK_MESSAGE(out.error.ok(), out.error.code << ": " << out.error.message);
                } else {
                    CHECK(out.error_card);
                    CHECK(out.error.code == caliper_codes::kProgramUiError);
                    CHECK_MESSAGE(
                        out.error.message.find(expected_substr) != std::string::npos,
                        "imgui actual: " << out.error.message);
                }
            }
        };

        // canvas.begin -> ui.text refused
        run_both_backends(
            "--!strict\nreturn { draw = function(_ctx: UiContext): ()\n"
            "    canvas.begin(\"c\", 120, 80)\n"
            "    ui.text(\"interleaved\")\n"
            "    canvas.finish()\nend }\n",
            /*expect_ok=*/false,
            "call canvas.finish() before calling ui.* or plot.*");

        // canvas.begin -> plot.begin refused
        run_both_backends(
            "--!strict\nreturn { draw = function(_ctx: UiContext): ()\n"
            "    canvas.begin(\"c\", 120, 80)\n"
            "    if plot.begin(\"p\") then plot.finish() end\n"
            "    canvas.finish()\nend }\n",
            /*expect_ok=*/false,
            "call canvas.finish() before calling ui.* or plot.*");

        // canvas.begin -> ui.tooltip -> canvas.rect_filled -> canvas.finish succeeds
        run_both_backends(
            "--!strict\nreturn { draw = function(_ctx: UiContext): ()\n"
            "    canvas.begin(\"c\", 120, 80)\n"
            "    ui.tooltip(\"inside canvas\")\n"
            "    canvas.rect_filled(0, 0, 50, 50, theme.accent)\n"
            "    canvas.finish()\nend }\n",
            /*expect_ok=*/true,
            "");

        // canvas.reserve -> canvas.rect_filled -> ui.text -> canvas.rect_filled refused on both backends
        run_both_backends(
            "--!strict\nreturn { draw = function(_ctx: UiContext): ()\n"
            "    local r = canvas.reserve(\"c\", 120, 80)\n"
            "    canvas.rect_filled(r.x, r.y, 40, 40, theme.accent)\n"
            "    ui.text(\"closes legacy canvas\")\n"
            "    canvas.rect_filled(r.x, r.y, 20, 20, theme.line)\nend }\n",
            /*expect_ok=*/false,
            "canvas.begin or canvas.reserve must be called before drawing");

        // canvas.begin left open across ui.scroll exit refused on both backends
        run_both_backends(
            "--!strict\nreturn { draw = function(_ctx: UiContext): ()\n"
            "    ui.scroll(\"s\", 200, 100, function(): ()\n"
            "        canvas.begin(\"c\", 120, 80)\n"
            "        canvas.rect_filled(0, 0, 40, 40, theme.accent)\n"
            "    end)\nend }\n",
            /*expect_ok=*/false,
            "call canvas.finish() before calling ui.* or plot.*");

        // canvas.reserve inside ui.scroll closes on scroll exit, so later draw fails cleanly on both backends
        run_both_backends(
            "--!strict\nreturn { draw = function(_ctx: UiContext): ()\n"
            "    ui.scroll(\"s\", 200, 100, function(): ()\n"
            "        local r = canvas.reserve(\"c\", 120, 80)\n"
            "        canvas.rect_filled(r.x, r.y, 40, 40, theme.accent)\n"
            "    end)\n"
            "    canvas.rect_filled(0, 0, 20, 20, theme.line)\nend }\n",
            /*expect_ok=*/false,
            "canvas.begin or canvas.reserve must be called before drawing");

        // Direct ImGuiUiBackend check: closed vector surface returns false with error instead of silently dropping
        {
            ui.new_frame();
            ImGui::SetNextWindowPos(ImVec2(0.0f, 0.0f));
            ImGui::SetNextWindowSize(ImVec2(400.0f, 300.0f));
            ImGui::Begin("F2 Direct Backend");
            std::vector<caliper_ui::UiWidgetRect> widgets;
            caliper_ui::ImGuiUiBackend backend(look, ImVec2(10.0f, 30.0f), ImVec2(380.0f, 280.0f), widgets);
            (void)backend.canvas_begin("direct", 120.0f, 80.0f);
            backend.finish_open_canvas_for_imgui();
            std::string err;
            const bool ok = backend.canvas_rect_filled_ex(
                0.0f, 0.0f, 20.0f, 20.0f, 0xffffffffu, caliper_ui::UiCanvasFillOptions{}, true, &err);
            CHECK_FALSE(ok);
            CHECK_FALSE(err.empty());
            ImGui::End();
            ui.end_frame();
        }
        CHECK_MESSAGE(errors.count == 0, errors.first_message);
    }

    SUBCASE("F3 & F7: float overflow, NaN/Inf, oversized dimensions, odd flat arrays, and record point tables fail cleanly") {
        struct BadCase {
            const char* name;
            const char* body;
        };
        const BadCase cases[] = {
            {"begin_1e300", "canvas.begin(\"c\", 1e300, 100)"},
            {"begin_neg1e300", "canvas.begin(\"c\", -1e300, 100)"},
            {"begin_nan", "canvas.begin(\"c\", 0/0, 100)"},
            {"begin_inf", "canvas.begin(\"c\", 1/0, 100)"},
            {"begin_oversized_w", "canvas.begin(\"c\", 1e6, 100)"},
            {"begin_zero_w", "canvas.begin(\"c\", 0, 100)"},
            {"reserve_oversized_h", "local _r = canvas.reserve(\"c\", 100, 20000)"},
            {"reserve_1e300", "local _r = canvas.reserve(\"c\", 100, 1e300)"},
            {"translate_1e300", "canvas.begin(\"c\", 100, 100); canvas.translate(1e300, 0)"},
            {"translate_neg1e300", "canvas.begin(\"c\", 100, 100); canvas.translate(0, -1e300)"},
            {"translate_nan", "canvas.begin(\"c\", 100, 100); canvas.translate(0/0, 0)"},
            {"translate_inf", "canvas.begin(\"c\", 100, 100); canvas.translate(1/0, 0)"},
            {"rect_filled_1e300", "canvas.begin(\"c\", 100, 100); canvas.rect_filled(1e300, 0, 10, 10, theme.accent)"},
            {"fill_opts_hit_padding_1e300", "canvas.begin(\"c\", 100, 100); canvas.rect_filled(0, 0, 10, 10, theme.accent, { hit_padding = 1e300 })"},
            {"stroke_opts_miter_1e300", "canvas.begin(\"c\", 100, 100); canvas.line(0, 0, 10, 10, theme.accent, 2, { miter_limit = 1e300 })"},
            {"stroke_opts_pad_1e300", "canvas.begin(\"c\", 100, 100); canvas.line(0, 0, 10, 10, theme.accent, 2, { hit_padding = 1e300 })"},
            {"text_opts_size_1e300", "canvas.begin(\"c\", 100, 100); canvas.text(0, 0, \"hi\", theme.text, { size = 1e300 })"},
            {"text_opts_align_1e300", "canvas.begin(\"c\", 100, 100); canvas.text(0, 0, \"hi\", theme.text, { align_x = 1e300 })"},
            {"points_pair_1e300", "canvas.begin(\"c\", 100, 100); canvas.polygon({ { 0, 0 }, { 1e300, 10 }, { 10, 20 } }, theme.accent)"},
            {"points_flat_1e300", "canvas.begin(\"c\", 100, 100); canvas.polygon({ 0, 0, 1e300, 10, 10, 20 }, theme.accent)"},
            {"points_flat_odd", "canvas.begin(\"c\", 100, 100); canvas.polygon({ 10, 20, 30 }, theme.accent)"},
            {"points_flat_odd_nan", "canvas.begin(\"c\", 100, 100); canvas.polyline({ 10, 20, 0/0 }, theme.accent)"},
            {"points_record_table", "canvas.begin(\"c\", 100, 100); local bad: any = { x = 10, y = 20 }; canvas.polygon(bad, theme.accent)"},
        };

        for (const BadCase& tc : cases) {
            CAPTURE(tc.name);
            const std::string src =
                "--!strict\nreturn {\n    draw = function(_ctx: UiContext): ()\n        " +
                std::string(tc.body) + "\n    end,\n}\n";
            caliper_ui::UiVm vm;
            REQUIRE_MESSAGE(vm.load(src), vm.diagnostic().code << ": " << vm.diagnostic().message);
            HeadlessVectorBackend backend;
            caliper_ui::UiFrameInput in;
            const auto res = vm.frame(in, backend);
            CHECK_FALSE(res.ok());
            CHECK(res.error.code == caliper_codes::kProgramUiError);
        }
    }

    SUBCASE("F5: reflected canvas.image emits clockwise screen-space quads") {
        std::uint32_t img_col = 0;
        REQUIRE(caliper_ui::evaluate_ui_colormap("viridis", 1.0, &img_col));
        const ImU32 expected_col = static_cast<ImU32>(img_col);

        const std::string src = R"luau(
--!strict
return {
    draw = function(_ctx: UiContext): ()
        canvas.begin("reflect_img", 200, 120)
        canvas.push_transform()
        canvas.translate(100, 20)
        canvas.scale(-1.0, 1.0)
        canvas.image(0, 0, 40, 40, { 1, 1, 1, 1 }, 2, 2, { colormap = "viridis", min = 0.0, max = 1.0, border = false })
        canvas.pop_transform()
        canvas.finish()
    end,
}
)luau";
        caliper_ui::UiPanelHost host;
        host.set_piece("prog_reflect", "sha256:reflect", src);
        REQUIRE_MESSAGE(host.diagnostic().ok(), host.diagnostic().message);

        ui.new_frame();
        ImGui::SetNextWindowPos(ImVec2(0.0f, 0.0f));
        ImGui::SetNextWindowSize(ImVec2(400.0f, 300.0f));
        ImGui::Begin("Reflect Host");
        caliper_ui::UiFrameInput in;
        const auto out = host.draw(ImVec2(10.0f, 30.0f), ImVec2(380.0f, 280.0f), in, look);
        ImGui::End();
        ImGui::Render();

        REQUIRE_MESSAGE(out.error.ok(), out.error.message);
        ImDrawData* dd = ImGui::GetDrawData();
        REQUIRE(dd != nullptr);
        int solid_img_tris = 0;
        for (int n = 0; n < dd->CmdListsCount; ++n) {
            const ImDrawList* dl = dd->CmdLists[n];
            for (int ci = 0; ci < dl->CmdBuffer.Size; ++ci) {
                const ImDrawCmd& cmd = dl->CmdBuffer[ci];
                for (unsigned int e = 0; e + 2 < cmd.ElemCount; e += 3) {
                    const ImDrawVert& v0 = dl->VtxBuffer[cmd.VtxOffset + dl->IdxBuffer[cmd.IdxOffset + e + 0]];
                    const ImDrawVert& v1 = dl->VtxBuffer[cmd.VtxOffset + dl->IdxBuffer[cmd.IdxOffset + e + 1]];
                    const ImDrawVert& v2 = dl->VtxBuffer[cmd.VtxOffset + dl->IdxBuffer[cmd.IdxOffset + e + 2]];
                    if (v0.col == expected_col && v1.col == expected_col && v2.col == expected_col) {
                        const float area2 =
                            (v1.pos.x - v0.pos.x) * (v2.pos.y - v0.pos.y) -
                            (v1.pos.y - v0.pos.y) * (v2.pos.x - v0.pos.x);
                        CHECK(area2 > 0.0f);
                        ++solid_img_tris;
                    }
                }
            }
        }
        CHECK(solid_img_tris > 0);
        CHECK_MESSAGE(errors.count == 0, errors.first_message);
    }

    SUBCASE("F6: outside-canvas release frame preserves inp.dx/dy and local_pointer dx/dy") {
        const std::string src = R"luau(
--!strict
return {
    draw = function(_ctx: UiContext): ()
        local inp = canvas.begin("outside_rel", 120, 80)
        canvas.push_transform()
        canvas.scale(2.0, 2.0)
        local lp = canvas.local_pointer()
        canvas.rect_filled(0, 0, 60, 40, theme.deep)
        canvas.pop_transform()
        canvas.finish()
        state.set("delta", {
            inp.hovered and 1 or 0,
            inp.active and 1 or 0,
            inp.released and 1 or 0,
            inp.dx,
            inp.dy,
            lp.dx,
            lp.dy,
        })
    end,
}
)luau";
        caliper_ui::UiPanelHost host;
        host.set_piece("prog_out_rel", "sha256:out_rel", src);
        REQUIRE_MESSAGE(host.diagnostic().ok(), host.diagnostic().message);

        std::uint64_t frame_num = 0;
        auto run_frame = [&]() {
            ui.new_frame();
            ImGui::SetNextWindowPos(ImVec2(0.0f, 0.0f));
            ImGui::SetNextWindowSize(ImVec2(640.0f, 480.0f));
            ImGui::Begin("Outside Release Host");
            caliper_ui::UiFrameInput input;
            input.frame = ++frame_num;
            const auto out = host.draw(ImVec2(20.0f, 30.0f), ImVec2(600.0f, 440.0f), input, look);
            ImGui::End();
            ui.end_frame();
            REQUIRE_MESSAGE(out.error.ok(), out.error.message);
            return out;
        };
        auto get_state = [](const caliper_ui::UiPanelDrawOutput& out, const char* id) -> nlohmann::json {
            for (const auto& w : out.state_writes) {
                if (w.id == id)
                    return w.value;
            }
            return nullptr;
        };

        ImGuiIO& io = ImGui::GetIO();
        io.AddMousePosEvent(-FLT_MAX, -FLT_MAX);
        const auto f1 = run_frame();
        REQUIRE(f1.widgets.size() == 1);
        const float rx = f1.widgets[0].rect[0];
        const float ry = f1.widgets[0].rect[1];

        // Hover and press inside canvas
        io.AddMousePosEvent(rx + 40.0f, ry + 30.0f);
        (void)run_frame();
        io.AddMouseButtonEvent(ImGuiMouseButton_Left, true);
        (void)run_frame();

        // Drag outside canvas bounds (canvas is 120x80)
        io.AddMousePosEvent(rx + 200.0f, ry + 150.0f);
        (void)run_frame();

        // Move +16, +8 and release on the same frame while outside canvas
        io.AddMousePosEvent(rx + 216.0f, ry + 158.0f);
        io.AddMouseButtonEvent(ImGuiMouseButton_Left, false);
        const auto f_rel = run_frame();
        const auto d = get_state(f_rel, "delta");
        REQUIRE(d.is_array());
        CHECK(d[0].get<double>() == 0.0);  // hovered == false
        CHECK(d[1].get<double>() == 0.0);  // active == false
        CHECK(d[2].get<double>() == 1.0);  // released == true
        CHECK(d[3].get<double>() == doctest::Approx(16.0));
        CHECK(d[4].get<double>() == doctest::Approx(8.0));
        CHECK(d[5].get<double>() == doctest::Approx(8.0));  // scaled by 1/2
        CHECK(d[6].get<double>() == doctest::Approx(4.0));  // scaled by 1/2
        CHECK_MESSAGE(errors.count == 0, errors.first_message);
    }
}

namespace {

std::string sha256_hex_str(std::string_view data) {
    static constexpr std::array<std::uint32_t, 64> kRound = {
        0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
        0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
        0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
        0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
        0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
        0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
        0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
        0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u,
    };
    auto rotr = [](std::uint32_t x, unsigned n) -> std::uint32_t {
        return (x >> n) | (x << (32u - n));
    };

    std::array<std::uint32_t, 8> h = {
        0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
        0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u,
    };

    std::vector<std::uint8_t> msg(data.size());
    for (std::size_t i = 0; i < data.size(); ++i)
        msg[i] = static_cast<std::uint8_t>(data[i]);
    const std::uint64_t bit_len = static_cast<std::uint64_t>(data.size()) * 8u;
    msg.push_back(0x80u);
    while ((msg.size() % 64u) != 56u)
        msg.push_back(0u);
    for (int shift = 56; shift >= 0; shift -= 8)
        msg.push_back(static_cast<std::uint8_t>((bit_len >> shift) & 0xffu));

    std::array<std::uint32_t, 64> w{};
    for (std::size_t chunk = 0; chunk < msg.size(); chunk += 64u) {
        for (std::size_t i = 0; i < 16u; ++i) {
            const std::size_t p = chunk + i * 4u;
            w[i] = (static_cast<std::uint32_t>(msg[p]) << 24u) |
                   (static_cast<std::uint32_t>(msg[p + 1]) << 16u) |
                   (static_cast<std::uint32_t>(msg[p + 2]) << 8u) |
                   static_cast<std::uint32_t>(msg[p + 3]);
        }
        for (std::size_t i = 16u; i < 64u; ++i) {
            const std::uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
            const std::uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        std::uint32_t a = h[0], b = h[1], c = h[2], d = h[3];
        std::uint32_t e = h[4], f = h[5], g = h[6], k = h[7];
        for (std::size_t i = 0; i < 64u; ++i) {
            const std::uint32_t s1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            const std::uint32_t ch = (e & f) ^ ((~e) & g);
            const std::uint32_t t1 = k + s1 + ch + kRound[i] + w[i];
            const std::uint32_t s0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            const std::uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            const std::uint32_t t2 = s0 + maj;
            k = g;
            g = f;
            f = e;
            e = d + t1;
            d = c;
            c = b;
            b = a;
            a = t1 + t2;
        }
        h[0] += a;
        h[1] += b;
        h[2] += c;
        h[3] += d;
        h[4] += e;
        h[5] += f;
        h[6] += g;
        h[7] += k;
    }

    static constexpr char kHex[] = "0123456789abcdef";
    std::string out;
    out.reserve(64);
    for (std::uint32_t word : h) {
        for (int shift = 28; shift >= 0; shift -= 4)
            out.push_back(kHex[(word >> shift) & 0xfu]);
    }
    return out;
}

std::string normalize_lf(std::string_view text) {
    std::string out;
    out.reserve(text.size());
    for (std::size_t i = 0; i < text.size(); ++i) {
        if (text[i] == '\r') {
            if (i + 1 < text.size() && text[i + 1] == '\n')
                ++i;
            out.push_back('\n');
        } else {
            out.push_back(text[i]);
        }
    }
    return out;
}

std::string read_text_file(const std::filesystem::path& path) {
    std::ifstream fh(path, std::ios::binary);
    if (!fh)
        return {};
    std::ostringstream ss;
    ss << fh.rdbuf();
    return ss.str();
}

std::string trim_ascii(std::string_view s) {
    std::size_t lo = 0;
    while (lo < s.size() && (s[lo] == ' ' || s[lo] == '\t' || s[lo] == '\r' || s[lo] == '\n'))
        ++lo;
    std::size_t hi = s.size();
    while (hi > lo && (s[hi - 1] == ' ' || s[hi - 1] == '\t' || s[hi - 1] == '\r' || s[hi - 1] == '\n'))
        --hi;
    return std::string(s.substr(lo, hi - lo));
}

bool extract_quoted_field(std::string_view body, std::string_view key, std::string* value_out) {
    std::size_t pos = 0;
    while (pos < body.size()) {
        const std::size_t found = body.find(key, pos);
        if (found == std::string_view::npos)
            return false;
        const bool boundary_ok = found == 0 ||
                                 (!std::isalnum(static_cast<unsigned char>(body[found - 1])) &&
                                  body[found - 1] != '_');
        std::size_t cur = found + key.size();
        while (cur < body.size() && (body[cur] == ' ' || body[cur] == '\t'))
            ++cur;
        if (boundary_ok && cur < body.size() && body[cur] == '=') {
            ++cur;
            while (cur < body.size() && (body[cur] == ' ' || body[cur] == '\t'))
                ++cur;
            if (cur < body.size() && body[cur] == '"') {
                ++cur;
                std::string val;
                while (cur < body.size() && body[cur] != '"') {
                    if (body[cur] == '\\' && cur + 1 < body.size()) {
                        ++cur;
                        if (body[cur] == 'n')
                            val.push_back('\n');
                        else if (body[cur] == 't')
                            val.push_back('\t');
                        else
                            val.push_back(body[cur]);
                    } else {
                        val.push_back(body[cur]);
                    }
                    ++cur;
                }
                if (cur < body.size() && body[cur] == '"') {
                    *value_out = std::move(val);
                    return true;
                }
            }
        }
        pos = found + 1;
    }
    return false;
}

bool extract_number_field(std::string_view body, std::string_view key, double* value_out) {
    std::size_t pos = 0;
    while (pos < body.size()) {
        const std::size_t found = body.find(key, pos);
        if (found == std::string_view::npos)
            return false;
        const bool boundary_ok = found == 0 ||
                                 (!std::isalnum(static_cast<unsigned char>(body[found - 1])) &&
                                  body[found - 1] != '_');
        std::size_t cur = found + key.size();
        while (cur < body.size() && (body[cur] == ' ' || body[cur] == '\t'))
            ++cur;
        if (boundary_ok && cur < body.size() && body[cur] == '=') {
            ++cur;
            while (cur < body.size() && (body[cur] == ' ' || body[cur] == '\t'))
                ++cur;
            std::size_t end = cur;
            while (end < body.size() &&
                   (std::isdigit(static_cast<unsigned char>(body[end])) || body[end] == '.' || body[end] == '-'))
                ++end;
            if (end > cur) {
                const std::string tok(body.substr(cur, end - cur));
                char* stop = nullptr;
                const double v = std::strtod(tok.c_str(), &stop);
                if (stop && *stop == '\0') {
                    *value_out = v;
                    return true;
                }
            }
        }
        pos = found + 1;
    }
    return false;
}

struct ParsedBlueprintPiecePin {
    std::string from;
    std::string name;
    std::string hash;
    int version = 0;
};

std::vector<ParsedBlueprintPiecePin> parse_blueprint_piece_pins(const std::string& blueprint_toml) {
    std::vector<ParsedBlueprintPiecePin> out;
    std::istringstream lines(blueprint_toml);
    std::string line;
    while (std::getline(lines, line)) {
        const std::string trimmed = trim_ascii(line);
        if (trimmed.rfind("piece", 0) != 0)
            continue;
        const std::size_t open = trimmed.find('{');
        const std::size_t close = trimmed.rfind('}');
        if (open == std::string::npos || close == std::string::npos || close <= open)
            continue;
        const std::string_view inner(trimmed.data() + open + 1, close - open - 1);
        ParsedBlueprintPiecePin pin;
        double ver = 0.0;
        const bool ok_from = extract_quoted_field(inner, "from", &pin.from);
        const bool ok_name = extract_quoted_field(inner, "name", &pin.name);
        const bool ok_hash = extract_quoted_field(inner, "hash", &pin.hash);
        const bool ok_ver = extract_number_field(inner, "version", &ver);
        if (ok_from && ok_name && ok_hash && ok_ver) {
            pin.version = static_cast<int>(std::llround(ver));
            out.push_back(std::move(pin));
        }
    }
    return out;
}

std::string compute_ui_piece_hash(
    const std::string& piece_toml,
    const std::string& ui_luau,
    std::string* manifest_name_out,
    int* manifest_version_out,
    std::string* manifest_hash_out) {
    std::string name;
    std::string description;
    std::string declared_hash;
    double version_d = 0.0;
    double frame_ms = 0.0;
    const bool has_name = extract_quoted_field(piece_toml, "name", &name);
    const bool has_ver = extract_number_field(piece_toml, "version", &version_d);
    const bool has_desc = extract_quoted_field(piece_toml, "description", &description);
    const bool has_hash = extract_quoted_field(piece_toml, "hash", &declared_hash);
    const bool has_ui_section = piece_toml.find("[ui]") != std::string::npos;
    const bool has_frame_ms = has_ui_section && extract_number_field(piece_toml, "frame_ms", &frame_ms);

    if (manifest_name_out && has_name)
        *manifest_name_out = name;
    if (manifest_version_out && has_ver)
        *manifest_version_out = static_cast<int>(std::llround(version_d));
    if (manifest_hash_out && has_hash)
        *manifest_hash_out = declared_hash;

    nlohmann::json manifest = nlohmann::json::object();
    manifest["name"] = name;
    manifest["version"] = static_cast<std::uint64_t>(std::llround(version_d));
    if (has_desc && !description.empty())
        manifest["description"] = description;
    if (has_ui_section) {
        nlohmann::json ui_obj = nlohmann::json::object();
        if (has_frame_ms) {
            const double rounded = std::round(frame_ms);
            if (std::fabs(frame_ms - rounded) < 1e-9)
                ui_obj["frame_ms"] = static_cast<std::int64_t>(rounded);
            else
                ui_obj["frame_ms"] = frame_ms;
        }
        manifest["ui"] = std::move(ui_obj);
    }

    const std::string body = normalize_lf(ui_luau);
    const std::string payload =
        "caliper-piece/1\n" + manifest.dump() + "\n--- ui.luau " + std::to_string(body.size()) + "\n" + body;
    return "sha256:" + sha256_hex_str(payload);
}

}  // namespace

TEST_CASE("ui_piece: examples/mnist Class Separation, Stroke Evidence, Decision Boundary, Digit Occlusion, and Spatial Robustness instruments and workspace pieces compile and render headlessly") {
    namespace fs = std::filesystem;
    auto find_repo_root = []() -> fs::path {
        const fs::path file_path(__FILE__);
        if (file_path.is_absolute())
            return (file_path.parent_path() / ".." / "..").lexically_normal();
        fs::path cur = fs::current_path();
        for (int depth = 0; depth < 6; ++depth) {
            const fs::path via_file = (cur / file_path).parent_path().parent_path().parent_path().lexically_normal();
            if (fs::is_regular_file(via_file / "examples" / "mnist" / "instruments" / "stroke_evidence" / "stroke_evidence.blueprint.toml"))
                return via_file;
            if (fs::is_regular_file(cur / "examples" / "mnist" / "instruments" / "stroke_evidence" / "stroke_evidence.blueprint.toml"))
                return cur;
            if (!cur.has_parent_path() || cur.parent_path() == cur)
                break;
            cur = cur.parent_path();
        }
        return (file_path.parent_path() / ".." / "..").lexically_normal();
    };
    const fs::path repo_root = find_repo_root();
    const fs::path mnist_dir = repo_root / "examples" / "mnist";
    const fs::path pieces_root = mnist_dir / "pieces";
    const fs::path class_separation_dir = mnist_dir / "instruments" / "class_separation";
    const fs::path stroke_evidence_dir = mnist_dir / "instruments" / "stroke_evidence";
    const fs::path decision_boundary_dir = mnist_dir / "instruments" / "decision_boundary";

    struct InstrumentCheck {
        const char* id;
        fs::path manifest_path;
        fs::path blueprint_path;
        const char* blueprint_filename;
        std::size_t expected_piece_count;
    };
    const InstrumentCheck instruments[] = {
        {
            "class_separation",
            class_separation_dir / "class_separation.caliper.toml",
            class_separation_dir / "class_separation.blueprint.toml",
            "class_separation.blueprint.toml",
            2u,
        },
        {
            "stroke_evidence",
            stroke_evidence_dir / "stroke_evidence.caliper.toml",
            stroke_evidence_dir / "stroke_evidence.blueprint.toml",
            "stroke_evidence.blueprint.toml",
            5u,
        },
        {
            "decision_boundary",
            decision_boundary_dir / "decision_boundary.caliper.toml",
            decision_boundary_dir / "decision_boundary.blueprint.toml",
            "decision_boundary.blueprint.toml",
            2u,
        },
        {"digit_occlusion", mnist_dir / "instruments/digit_occlusion/digit_occlusion.caliper.toml",
         mnist_dir / "instruments/digit_occlusion/digit_occlusion.blueprint.toml", "digit_occlusion.blueprint.toml", 2u},
        {"spatial_robustness", mnist_dir / "instruments/spatial_robustness/spatial_robustness.caliper.toml",
         mnist_dir / "instruments/spatial_robustness/spatial_robustness.blueprint.toml", "spatial_robustness.blueprint.toml", 3u},
    };

    std::set<std::string> verified_pieces;
    std::set<fs::path> versions;

    for (const InstrumentCheck& inst : instruments) {
        CAPTURE(inst.id);
        REQUIRE_MESSAGE(fs::is_regular_file(inst.manifest_path), inst.manifest_path.string());
        REQUIRE_MESSAGE(fs::is_regular_file(inst.blueprint_path), inst.blueprint_path.string());

        const std::string manifest_toml = read_text_file(inst.manifest_path);
        const std::string blueprint_toml = read_text_file(inst.blueprint_path);
        REQUIRE_FALSE(manifest_toml.empty());
        REQUIRE_FALSE(blueprint_toml.empty());

        std::string kind_val;
        std::string blueprint_val;
        REQUIRE(extract_quoted_field(manifest_toml, "kind", &kind_val));
        REQUIRE(extract_quoted_field(manifest_toml, "blueprint", &blueprint_val));
        CHECK(kind_val == "blueprint");
        CHECK(blueprint_val == inst.blueprint_filename);

        const std::vector<ParsedBlueprintPiecePin> pins = parse_blueprint_piece_pins(blueprint_toml);
        REQUIRE(pins.size() == inst.expected_piece_count);

        for (const ParsedBlueprintPiecePin& pin : pins) {
            CAPTURE(pin.name);
            CHECK(pin.from == "workspace");
            REQUIRE(pin.version > 0);
            CHECK(pin.hash.rfind("sha256:", 0) == 0);
            CHECK(pin.hash.size() == 71u);

            const fs::path piece_dir = pieces_root / pin.name / std::to_string(pin.version);
            const fs::path piece_toml_path = piece_dir / "piece.toml";
            const fs::path ui_luau_path = piece_dir / "ui.luau";
            REQUIRE_MESSAGE(fs::is_regular_file(piece_toml_path), piece_toml_path.string());
            REQUIRE_MESSAGE(fs::is_regular_file(ui_luau_path), ui_luau_path.string());

            const std::string piece_toml = read_text_file(piece_toml_path);
            const std::string ui_luau = read_text_file(ui_luau_path);
            REQUIRE_FALSE(piece_toml.empty());
            REQUIRE_FALSE(ui_luau.empty());

            std::string manifest_name;
            int manifest_version = 0;
            std::string manifest_hash;
            const std::string computed_hash = compute_ui_piece_hash(
                piece_toml, ui_luau, &manifest_name, &manifest_version, &manifest_hash);
            CHECK(manifest_name == pin.name);
            CHECK(manifest_version == pin.version);
            CHECK(manifest_hash == computed_hash);
            CHECK(pin.hash == computed_hash);

            verified_pieces.insert(pin.name);
            versions.insert(piece_dir);
        }
    }

    // Check that the instruments use every bundled piece and each pinned version renders a
    // clean headless initial frame on both HeadlessVectorBackend and HeadlessImGui.
    std::set<std::string> disk_pieces;
    REQUIRE(fs::is_directory(pieces_root));
    for (const fs::directory_entry& entry : fs::directory_iterator(pieces_root)) {
        if (!entry.is_directory())
            continue;
        disk_pieces.insert(entry.path().filename().string());
    }
    const std::set<std::string> expected_pieces = {
        "conv_layer_maps",
        "dense_layer_response",
        "digit_draw_pad",
        "mnist_class_axes",
        "mnist_digit_inspector",
        "mnist_probe_scores",
        "mnist_transform_probe",
        "morph_boundary_stage",
        "morph_digit_selector",
        "pool_and_channel_detail",
        "robustness_chart",
        "spatial_robustness",
        "stroke_evidence",
    };
    CHECK(disk_pieces == expected_pieces);
    CHECK(disk_pieces == verified_pieces);

    const caliper_ui::UiLookColors look = caliper_ui::sternbild_ui_look();

    auto make_tensor = [](std::vector<std::int64_t> shape, std::vector<double> values) {
        caliper_ui::UiTensorData t;
        t.shape = std::move(shape);
        t.dtype = "f32";
        t.values = std::move(values);
        return t;
    };

    auto build_probe_bank = [&]() {
        std::vector<double> bank(280u * 224u, 0.0);
        for (int digit = 0; digit < 10; ++digit) {
            for (int ex = 0; ex < 8; ++ex) {
                const double cx = 7.0 + static_cast<double>(ex) * 2.0;
                const double cy = 7.0 + static_cast<double>(digit) * 1.5;
                for (int py = 0; py < 28; ++py) {
                    const int row = (digit * 28 + py) * 224 + ex * 28;
                    for (int px = 0; px < 28; ++px) {
                        const double dx = static_cast<double>(px) - cx;
                        const double dy = static_cast<double>(py) - cy;
                        const double d2 = dx * dx + dy * dy;
                        bank[static_cast<std::size_t>(row + px)] = std::exp(-d2 / 28.0);
                    }
                }
            }
        }
        return make_tensor({280, 224}, std::move(bank));
    };

    auto build_probe_meta = [&]() {
        std::vector<double> meta(80u * 4u, 0.0);
        for (int slot = 0; slot < 80; ++slot) {
            const int true_cls = slot / 8;
            const bool wrong = (slot % 8 == 7);
            const int pred_cls = wrong ? ((true_cls + 1) % 10) : true_cls;
            const std::size_t base = static_cast<std::size_t>(slot) * 4u;
            meta[base + 0u] = static_cast<double>(true_cls);
            meta[base + 1u] = static_cast<double>(pred_cls);
            meta[base + 2u] = wrong ? 0.44 : 0.96;
            meta[base + 3u] = static_cast<double>(slot * 11 + 3);
        }
        return make_tensor({80, 4}, std::move(meta));
    };

    auto build_populated_input = [&](const std::string& piece_name, std::uint64_t frame_num) {
        caliper_ui::UiFrameInput in;
        in.width = 940.0f;
        in.height = 620.0f;
        in.dt = 1.0f / 60.0f;
        in.frame = frame_num;
        in.step = 80;

        auto make_pattern = [](std::size_t n, double freq, bool relu_only) {
            std::vector<double> vals(n, 0.0);
            for (std::size_t i = 0; i < n; ++i) {
                const double v = std::sin(static_cast<double>(i) * freq) * 1.4;
                vals[i] = (relu_only && v < 0.0) ? 0.0 : v;
            }
            return vals;
        };

        if (piece_name == "digit_draw_pad") {
            std::vector<double> ev_in(784u, -0.1307 / 0.3081);
            for (int py = 0; py < 28; ++py) {
                for (int px = 0; px < 28; ++px) {
                    const double dx = static_cast<double>(px) - 14.0;
                    const double dy = static_cast<double>(py) - 14.0;
                    const double ink = std::exp(-(dx * dx + dy * dy) / 24.0);
                    ev_in[static_cast<std::size_t>(py * 28 + px)] = (ink - 0.1307) / 0.3081;
                }
            }
            in.tensors["eval_input"] = make_tensor({1, 1, 28, 28}, std::move(ev_in));
            in.tensors["eval_probs"] = make_tensor(
                {1, 10}, {0.01, 0.02, 0.03, 0.01, 0.72, 0.02, 0.03, 0.06, 0.02, 0.08});
            in.states = nlohmann::json{{"stamp_digit", -1}};
        } else if (piece_name == "conv_layer_maps") {
            in.tensors["eval_conv1"] = make_tensor({1, 32, 26, 26}, make_pattern(32u * 26u * 26u, 0.031, false));
            in.tensors["eval_conv2"] = make_tensor({1, 64, 24, 24}, make_pattern(64u * 24u * 24u, 0.023, false));
            in.tensors["eval_probs"] = make_tensor(
                {1, 10}, {0.01, 0.02, 0.03, 0.01, 0.72, 0.02, 0.03, 0.06, 0.02, 0.08});
            in.states = nlohmann::json{
                {"act_mode", "relu"},
                {"sort_mode", "index"},
                {"colormap", "magma"},
                {"selected_layer", "conv1"},
                {"selected_channel", 3},
            };
        } else if (piece_name == "pool_and_channel_detail") {
            in.tensors["conv1_filters"] = make_tensor({32, 1, 3, 3}, make_pattern(32u * 9u, 0.37, false));
            in.tensors["eval_conv1"] = make_tensor({1, 32, 26, 26}, make_pattern(32u * 26u * 26u, 0.031, false));
            in.tensors["eval_conv2"] = make_tensor({1, 64, 24, 24}, make_pattern(64u * 24u * 24u, 0.023, false));
            in.tensors["eval_pool1"] = make_tensor({1, 64, 12, 12}, make_pattern(64u * 12u * 12u, 0.047, true));
            in.tensors["eval_probs"] = make_tensor(
                {1, 10}, {0.01, 0.02, 0.03, 0.01, 0.72, 0.02, 0.03, 0.06, 0.02, 0.08});
            in.states = nlohmann::json{
                {"selected_layer", "conv1"},
                {"selected_channel", 2},
                {"act_mode", "relu"},
                {"sort_mode", "index"},
                {"colormap", "magma"},
            };
        } else if (piece_name == "dense_layer_response") {
            in.tensors["eval_conv1"] = make_tensor({1, 32, 26, 26}, make_pattern(32u * 26u * 26u, 0.031, true));
            in.tensors["eval_conv2"] = make_tensor({1, 64, 24, 24}, make_pattern(64u * 24u * 24u, 0.023, true));
            in.tensors["eval_pool1"] = make_tensor({1, 64, 12, 12}, make_pattern(64u * 12u * 12u, 0.047, true));
            in.tensors["eval_fc1"] = make_tensor({1, 128}, make_pattern(128u, 0.21, true));
            in.tensors["eval_fc1_pre"] = make_tensor({1, 128}, make_pattern(128u, 0.21, false));
            in.tensors["eval_fc2"] = make_tensor(
                {1, 10}, {-1.8, -0.5, 0.3, -2.1, 4.2, -0.8, 0.1, 1.5, -1.2, 2.4});
            in.tensors["eval_probs"] = make_tensor(
                {1, 10}, {0.01, 0.02, 0.03, 0.01, 0.72, 0.02, 0.03, 0.06, 0.02, 0.08});
            in.states = nlohmann::json{
                {"act_mode", "relu"},
                {"colormap", "magma"},
                {"selected_layer", "conv1"},
            };
        } else if (piece_name == "morph_digit_selector") {
            in.tensors["bank"] = build_probe_bank();
            in.tensors["meta"] = build_probe_meta();
            in.series["acc"] = caliper_ui::UiSeriesData{{1.0, 2.0, 3.0}, {0.82, 0.91, 0.97}};
            in.series["loss"] = caliper_ui::UiSeriesData{{1.0, 2.0, 3.0}, {0.55, 0.24, 0.09}};
            in.states = nlohmann::json{
                {"digit_a", 32},
                {"digit_b", 72},
                {"morph_mode", "linear"},
                {"flip_alpha", 0.48},
                {"flip_from", 4},
                {"flip_to", 9},
                {"flip_prob", 0.49},
                {"flip_slope", 3.8},
                {"flip_count", 1},
            };
        } else if (piece_name == "morph_boundary_stage") {
            in.tensors["bank"] = build_probe_bank();
            in.tensors["meta"] = build_probe_meta();
            in.states = nlohmann::json{
                {"digit_a", 32},
                {"digit_b", 72},
                {"morph_mode", "linear"},
                {"morph_alpha", 0.48},
                {"rescan_seq", 0},
                {"plot_mode", 1},
                {"zoom_flip", false},
            };
        } else if (piece_name == "mnist_class_axes" || piece_name == "mnist_digit_inspector") {
            std::vector<double> labels(512u, 0.0);
            std::vector<double> logits(512u * 10u, -2.0);
            for (std::size_t i = 0; i < 512u; ++i) {
                const std::size_t true_cls = i % 10u;
                labels[i] = static_cast<double>(true_cls);
                const std::size_t pred_cls = (i % 25u == 0u) ? ((true_cls + 1u) % 10u) : true_cls;
                for (std::size_t c = 0; c < 10u; ++c) {
                    const double base = (c == pred_cls) ? 4.2 : ((c == true_cls) ? 1.8 : -2.2);
                    logits[i * 10u + c] = base + 0.1 * std::sin(static_cast<double>(i + c));
                }
            }
            std::vector<double> traj(12u * 10u, -1.5);
            for (std::size_t s = 0; s < 12u; ++s) {
                const double t = static_cast<double>(s) / 11.0;
                for (std::size_t c = 0; c < 10u; ++c) {
                    traj[s * 10u + c] = (c == 6u) ? (4.0 * t) : ((c == 5u) ? (1.2 - 0.5 * t) : (-2.0 * t));
                }
            }
            in.tensors["labels"] = make_tensor({512}, std::move(labels));
            in.tensors["logits"] = make_tensor({512, 10}, std::move(logits));
            in.tensors["trajectory"] = make_tensor({12, 10}, std::move(traj));
            in.cursor.step = 80;
            in.cursor.first = 2;
            in.cursor.latest = 80;
            in.cursor.live = false;
            in.cursor.playing = false;
            in.cursor.speed = 25.0;
            in.cursor.has_history = true;
            in.cursor.steps = {2, 10, 20, 40, 60, 80};
            in.states = nlohmann::json{
                {"selected_digit", 25},
                {"projection_space", "probs"},
            };
            if (piece_name == "mnist_digit_inspector") {
                std::vector<double> top_half(392u, 0.0);
                std::vector<double> bot_half(392u, 0.0);
                for (int py = 0; py < 28; ++py) {
                    for (int px = 0; px < 28; ++px) {
                        const double dx = static_cast<double>(px) - 14.0;
                        const double dy = static_cast<double>(py) - 14.0;
                        const double val = std::exp(-(dx * dx + dy * dy) / 36.0);
                        if (py < 14)
                            top_half[static_cast<std::size_t>(py * 28 + px)] = val;
                        else
                            bot_half[static_cast<std::size_t>((py - 14) * 28 + px)] = val;
                    }
                }
                in.tensors["image_top"] = make_tensor({392}, std::move(top_half));
                in.tensors["image_bot"] = make_tensor({392}, std::move(bot_half));
                in.series["accuracy"] = caliper_ui::UiSeriesData{
                    {2.0, 20.0, 40.0, 80.0},
                    {0.32, 0.78, 0.91, 0.96},
                };
                in.series["loss"] = caliper_ui::UiSeriesData{
                    {2.0, 20.0, 40.0, 80.0},
                    {2.15, 0.68, 0.28, 0.12},
                };
            }
        }
        if (piece_name == "mnist_probe_scores") {
            for (int page = 0; page < 8; ++page)
                in.tensors["images_" + std::to_string(page)] =
                    make_tensor({64, 784}, std::vector<double>(64 * 784, 0.3));
            in.tensors["labels"] = make_tensor({512}, std::vector<double>(512, 3.0));
            in.tensors["eval_reply"] = make_tensor({1, 12}, std::vector<double>(12, 0.0));
            in.tensors["eval_reply"].generation = 1;
            // The landscape has published the scores of digit 0, so the class bars draw.
            in.states["sr_digit"] = 0;
            for (int c = 0; c < 10; ++c) in.states["sr_score_" + std::to_string(c)] = c == 3 ? 0.91 : 0.01;
        }
        if (piece_name == "robustness_chart") {
            for (const char* name : {"natural", "random", "worst"})
                in.series[name] = caliper_ui::UiSeriesData{{2.0, 4.0, 6.0}, {0.98, 0.97, 0.99}};
        }
        if (piece_name == "spatial_robustness") {
            in.tensors["draws"] = make_tensor({512, 50}, std::vector<double>(512u * 50u, 0.0));
            for (int page = 0; page < 8; ++page)
                in.tensors["images_" + std::to_string(page)] =
                    make_tensor({64, 784}, std::vector<double>(64 * 784, 0.3));
            in.tensors["labels"] = make_tensor({512}, std::vector<double>(512, 3.0));
            // An earlier reply of another request, which the piece ignores.
            in.tensors["eval_reply"] = make_tensor({776, 12}, std::vector<double>(776u * 12u, 0.0));
            in.tensors["eval_reply"].generation = 1;
        }
        if (piece_name == "mnist_transform_probe") {
            for (int page = 0; page < 8; ++page)
                in.tensors["images_" + std::to_string(page)] =
                    make_tensor({64, 784}, std::vector<double>(64 * 784, 0.25));
            in.tensors["labels"] = make_tensor({2}, {7, 4});
        }
        return in;
    };

    for (const auto& version : versions) {
        const std::string piece_name = version.parent_path().filename().string();
        CAPTURE(version);
        const fs::path piece_toml_path = version / "piece.toml";
        const fs::path ui_luau_path = version / "ui.luau";
        REQUIRE_MESSAGE(fs::is_regular_file(piece_toml_path), piece_toml_path.string());
        REQUIRE_MESSAGE(fs::is_regular_file(ui_luau_path), ui_luau_path.string());
        const std::string piece_toml = read_text_file(piece_toml_path);
        const std::string source = read_text_file(ui_luau_path);
        REQUIRE_FALSE(source.empty());
        CHECK(source.rfind("--!strict", 0) == 0);

        caliper_ui::UiFrameLimits lim;
        double declared_frame_ms = 0.0;
        if (extract_number_field(piece_toml, "frame_ms", &declared_frame_ms) && declared_frame_ms > 0.0)
            lim.max_frame_ms = declared_frame_ms;

        const caliper_ui::UiCheckResult checked = caliper_ui::check_and_compile_ui_piece(source);
        REQUIRE_MESSAGE(checked.ok(), checked.diagnostic.code << ": " << checked.diagnostic.message);
        CHECK_FALSE(checked.bytecode.empty());

        caliper_ui::UiVm vm;
        REQUIRE_MESSAGE(vm.load(source, lim), vm.diagnostic().code << ": " << vm.diagnostic().message);
        CHECK(vm.ready());
        CHECK(vm.diagnostic().ok());

        HeadlessVectorBackend backend;
        caliper_ui::UiFrameInput cold_input;
        cold_input.width = 480.0f;
        cold_input.height = 640.0f;
        cold_input.dt = 1.0f / 60.0f;
        cold_input.frame = 1;
        cold_input.step = 80;
        const caliper_ui::UiFrameResult cold_res = vm.frame(cold_input, backend);
        CHECK_MESSAGE(cold_res.ok(), cold_res.error.code << ": " << cold_res.error.message);

        const caliper_ui::UiFrameInput pop_input = build_populated_input(piece_name, 2);
        const caliper_ui::UiFrameResult pop_res = vm.frame(pop_input, backend);
        CHECK_MESSAGE(pop_res.ok(), pop_res.error.code << ": " << pop_res.error.message);

        HeadlessImGui ui;
        ImGuiErrorCounter errors;
        caliper_ui::UiPanelHost host;
        host.set_piece("mnist_" + piece_name, "sha256:" + piece_name, source, lim);
        REQUIRE_MESSAGE(host.diagnostic().ok(), host.diagnostic().code << ": " << host.diagnostic().message);

        auto draw_host_frame = [&](const caliper_ui::UiFrameInput& frame_in) {
            ui.new_frame();
            ImGui::SetNextWindowPos(ImVec2(0.0f, 0.0f));
            ImGui::SetNextWindowSize(ImVec2(960.0f, 640.0f));
            ImGui::Begin(("MNIST " + piece_name).c_str());
            const caliper_ui::UiPanelDrawOutput frame_out =
                host.draw(ImVec2(10.0f, 30.0f), ImVec2(940.0f, 620.0f), frame_in, look);
            ImGui::End();
            ui.end_frame();
            return frame_out;
        };

        // Frame 1: cold start with empty tensors.
        const caliper_ui::UiPanelDrawOutput cold_out = draw_host_frame(cold_input);
        CHECK_FALSE(cold_out.error_card);
        CHECK_MESSAGE(cold_out.error.ok(), cold_out.error.code << ": " << cold_out.error.message);

        // Frame 2: populated synthetic tensors exercising data-driven canvas/ImPlot draw loops.
        const caliper_ui::UiPanelDrawOutput pop_out = draw_host_frame(pop_input);
        CHECK_FALSE(pop_out.error_card);
        CHECK_MESSAGE(pop_out.error.ok(), pop_out.error.code << ": " << pop_out.error.message);
        // A piece that draws only from a scores reply sends its request in the populated frame. The next frame
        // answers it with the tag of the request, as the run does, and the primitive check reads that frame.
        caliper_ui::UiFrameInput answered_input = pop_input;
        // The landscape comes in chunks of up-down shifts, one request each. Every request is answered in the frame
        // after it was sent, until none is left, and the last frame is the one with the whole volume.
        std::vector<caliper_ui::UiCommandCall> waiting = pop_out.commands;
        bool awaits_reply = false;
        caliper_ui::UiPanelDrawOutput answered_out;
        for (int round = 0; round < 8; ++round) {
            const caliper_ui::UiCommandCall* request = nullptr;
            for (const auto& call : waiting) {
                if (call.name == "run.eval" && call.args.value("reply", std::string("full")) == "scores" &&
                    call.args.value("key", std::string()) == "landscape")
                    request = &call;
            }
            if (request == nullptr) break;
            awaits_reply = true;
            const auto& affine = request->args.at("expand").at("affine");
            const std::size_t rows = 1u + affine.at("dx").size() * affine.at("dy").size() * affine.at("angles").size();
            std::vector<double> reply(rows * 12u, -3.0);
            for (std::size_t r = 0; r < rows; ++r) {
                reply[r * 12u] = request->args.at("tag").get<double>();
                reply[r * 12u + 1u] = 80.0;
                reply[r * 12u + 2u + 3u] = -0.1;
            }
            answered_input.frame += 1;
            answered_input.tensors["eval_reply"] = make_tensor({static_cast<std::int64_t>(rows), 12}, std::move(reply));
            answered_input.tensors["eval_reply"].generation = 2u + static_cast<std::uint64_t>(round);
            answered_out = draw_host_frame(answered_input);
            CHECK_FALSE(answered_out.error_card);
            waiting = answered_out.commands;
        }
        if (awaits_reply) {
            CHECK(answered_out.canvas_primitives_drawn > 0u);
        } else if (piece_name == "robustness_chart") {
            // The chart draws only a plot.
            CHECK(pop_out.plot_points_drawn > 0u);
        } else {
            CHECK(pop_out.canvas_primitives_drawn > 0u);
        }

        // Exercise morph_boundary_stage coarse sweep ingestion, all three ImPlot trajectory modes,
        // and zero-flip boundary state publishing.
        if (piece_name == "morph_boundary_stage") {
            auto run_coarse_batch = [&](caliper_ui::UiFrameInput frame_in, bool trigger_flip, bool expect_retained_curve = false) {
                // Frame A: submit coarse batch via run.eval.
                frame_in.frame += 1;
                const caliper_ui::UiPanelDrawOutput submit_out = draw_host_frame(frame_in);
                REQUIRE_FALSE(submit_out.error_card);
                REQUIRE_MESSAGE(submit_out.error.ok(), submit_out.error.code << ": " << submit_out.error.message);
                if (expect_retained_curve) {
                    CHECK(submit_out.plot_points_drawn > 0u);
                } else {
                    CHECK(submit_out.plot_points_drawn == 0u);
                }
                REQUIRE(submit_out.commands.size() == 1u);
                REQUIRE(submit_out.commands[0].name == "run.eval");
                const nlohmann::json& cmd_vals = submit_out.commands[0].args.at("values");
                REQUIRE(cmd_vals.size() == 16u * 784u);
                std::vector<double> eval_in_vals;
                eval_in_vals.reserve(cmd_vals.size());
                for (const auto& v : cmd_vals)
                    eval_in_vals.push_back(v.get<double>());

                // Frame B: rebuild filmstrip.
                frame_in.frame += 1;
                const caliper_ui::UiPanelDrawOutput film_out = draw_host_frame(frame_in);
                REQUIRE_FALSE(film_out.error_card);
                REQUIRE_MESSAGE(film_out.error.ok(), film_out.error.code << ": " << film_out.error.message);

                // Frame C: ingest coarse batch reply (16 items) and draw full ImPlot curves.
                std::vector<double> probs(16u * 10u, 0.01);
                std::vector<double> logits(16u * 10u, -4.0);
                std::vector<double> fc1(16u * 128u, 0.0);
                for (std::size_t b = 0; b < 16u; ++b) {
                    const double t = (b == 0u) ? 0.48 : static_cast<double>(b - 1u) / 14.0;
                    const double p_b = trigger_flip ? t : 0.05;
                    const double p_a = 1.0 - p_b;
                    probs[b * 10u + 4u] = p_a * 0.92;
                    probs[b * 10u + 9u] = p_b * 0.92;
                    logits[b * 10u + 4u] = std::log(probs[b * 10u + 4u] + 1e-6);
                    logits[b * 10u + 9u] = std::log(probs[b * 10u + 9u] + 1e-6);
                    for (std::size_t j = 0; j < 128u; ++j) {
                        fc1[b * 128u + j] = (1.0 - t) * std::sin(static_cast<double>(j) * 0.1) +
                                            t * std::cos(static_cast<double>(j) * 0.1);
                    }
                }
                std::vector<double> paired(16u * 795u);
                for (std::size_t b = 0; b < 16u; ++b) {
                    paired[b * 795u] = 100;
                    std::copy_n(eval_in_vals.begin() + b * 784u, 784u, paired.begin() + b * 795u + 1u);
                    std::copy_n(probs.begin() + b * 10u, 10u, paired.begin() + b * 795u + 785u);
                }
                frame_in.tensors["eval_result"] = make_tensor({16, 795}, std::move(paired));
                frame_in.tensors["eval_probs"] = make_tensor({16, 10}, std::move(probs));
                frame_in.tensors["eval_output"] = make_tensor({16, 10}, std::move(logits));
                frame_in.tensors["eval_fc1"] = make_tensor({16, 128}, std::move(fc1));
                frame_in.frame += 1;
                return draw_host_frame(frame_in);
            };

            const caliper_ui::UiPanelDrawOutput flip_out = run_coarse_batch(pop_input, true);
            CHECK_FALSE(flip_out.error_card);
            CHECK_MESSAGE(flip_out.error.ok(), flip_out.error.code << ": " << flip_out.error.message);
            CHECK(flip_out.plot_points_drawn > 0u);

            // Render Logits & Margin and fc1 Drift ImPlot views over the populated sweep samples.
            for (int pm = 2; pm <= 3; ++pm) {
                caliper_ui::UiFrameInput mode_in = pop_input;
                mode_in.frame = static_cast<std::uint64_t>(5 + pm);
                mode_in.states["plot_mode"] = pm;
                const caliper_ui::UiPanelDrawOutput mode_out = draw_host_frame(mode_in);
                CHECK_FALSE(mode_out.error_card);
                CHECK_MESSAGE(mode_out.error.ok(), mode_out.error.code << ": " << mode_out.error.message);
                CHECK(mode_out.plot_points_drawn > 0u);
            }

            // Switch to a same-class pair with zero flips and verify the previous complete curve
            // stays on screen during the recompute until the new sweep writes flip_alpha == -0.25.
            caliper_ui::UiFrameInput no_flip_in = pop_input;
            no_flip_in.frame = 10;
            no_flip_in.states["digit_b"] = 33;
            const caliper_ui::UiPanelDrawOutput pair_out = draw_host_frame(no_flip_in);
            CHECK_FALSE(pair_out.error_card);
            CHECK_MESSAGE(pair_out.error.ok(), pair_out.error.code << ": " << pair_out.error.message);
            CHECK(pair_out.plot_points_drawn > 0u);
            CHECK(pair_out.commands.empty());

            // The refinement of the previous pair answers after the pair change. The new sweep starts
            // in that frame while keeping the previous complete curve on screen.
            REQUIRE(flip_out.commands.size() == 1u);
            REQUIRE(flip_out.commands[0].name == "run.eval");
            const auto& refinement = flip_out.commands[0].args.at("values");
            constexpr std::size_t refinement_rows = 28;
            REQUIRE(refinement.size() == refinement_rows * 784u);
            std::vector<double> retired_reply(refinement_rows * 795u, 0.0);
            for (std::size_t row = 0; row < refinement_rows; ++row) {
                const std::size_t base = row * 795u;
                retired_reply[base] = 100;
                const auto first = refinement.begin() + row * 784u;
                std::transform(first, first + 784u, retired_reply.begin() + base + 1u,
                               [](const auto& value) { return value.template get<double>(); });
                retired_reply[base + 785u + 4u] = 1.0;
            }
            no_flip_in.tensors["eval_result"] = make_tensor({refinement_rows, 795}, std::move(retired_reply));

            const caliper_ui::UiPanelDrawOutput no_flip_out = run_coarse_batch(no_flip_in, false, true);
            CHECK_FALSE(no_flip_out.error_card);
            CHECK_MESSAGE(no_flip_out.error.ok(), no_flip_out.error.code << ": " << no_flip_out.error.message);
            bool saw_no_flip_alpha = false;
            for (const caliper_ui::UiStateWrite& sw : no_flip_out.state_writes) {
                if (sw.id == "flip_alpha" && sw.value.is_number() &&
                    std::fabs(sw.value.get<double>() - (-0.25)) < 1e-6) {
                    saw_no_flip_alpha = true;
                }
            }
            CHECK(saw_no_flip_alpha);
        }

        CHECK_MESSAGE(errors.count == 0, errors.first_message);
    }
}

TEST_CASE("ui_lint: Class Separation, Stroke Evidence, and Decision Boundary pieces pass with zero findings while mnist_dashboard pieces are flagged") {
    namespace fs = std::filesystem;
    auto find_repo_root = []() -> fs::path {
        const fs::path file_path(__FILE__);
        if (file_path.is_absolute())
            return (file_path.parent_path() / ".." / "..").lexically_normal();
        fs::path cur = fs::current_path();
        for (int depth = 0; depth < 6; ++depth) {
            const fs::path via_file = (cur / file_path).parent_path().parent_path().parent_path().lexically_normal();
            if (fs::is_regular_file(via_file / "examples" / "mnist" / "instruments" / "stroke_evidence" / "stroke_evidence.blueprint.toml"))
                return via_file;
            if (fs::is_regular_file(cur / "examples" / "mnist" / "instruments" / "stroke_evidence" / "stroke_evidence.blueprint.toml"))
                return cur;
            if (!cur.has_parent_path() || cur.parent_path() == cur)
                break;
            cur = cur.parent_path();
        }
        return (file_path.parent_path() / ".." / "..").lexically_normal();
    };
    auto read_all = [](const fs::path& p) -> std::string {
        std::ifstream in(p, std::ios::binary);
        REQUIRE_MESSAGE(in.good(), p.string());
        std::ostringstream ss;
        ss << in.rdbuf();
        return ss.str();
    };
    auto lint_codes = [](const std::vector<caliper_ui::UiLintFinding>& findings) -> std::set<std::string> {
        std::set<std::string> codes;
        for (const auto& f : findings) {
            CHECK_FALSE(f.source.empty());
            CHECK(f.message.find(f.source) != std::string::npos);
            CHECK(f.line >= 1);
            CHECK(f.column >= 1);
            codes.insert(f.code);
        }
        return codes;
    };

    const fs::path repo_root = find_repo_root();

    // These MNIST workspace pieces compile without lint warnings.
    struct LintPiece {
        const char* name;
        const char* version;
    };
    const LintPiece kGoodPieces[] = {
        {"mnist_class_axes", "1"},
        {"mnist_class_axes", "4"},
        {"mnist_class_axes", "5"},
        {"mnist_digit_inspector", "1"},
        {"digit_draw_pad", "1"},
        {"conv_layer_maps", "1"},
        {"pool_and_channel_detail", "1"},
        {"dense_layer_response", "1"},
        {"morph_boundary_stage", "3"},
        {"morph_boundary_stage", "4"},
        {"morph_boundary_stage", "5"},
        {"morph_digit_selector", "2"},
        {"morph_digit_selector", "3"},
        {"mnist_transform_probe", "5"},
        {"mnist_transform_probe", "6"},
        {"mnist_transform_probe", "7"},
        {"mnist_transform_probe", "8"},
        {"mnist_probe_scores", "1"},
        {"mnist_probe_scores", "3"},
        {"mnist_probe_scores", "4"},
        {"spatial_robustness", "1"},
        {"spatial_robustness", "2"},
        {"robustness_chart", "1"},
        {"digit_draw_pad", "4"},
        {"conv_layer_maps", "2"},
        {"pool_and_channel_detail", "2"},
        {"dense_layer_response", "2"},
        {"stroke_evidence", "1"},
        {"digit_draw_pad", "5"},
        {"stroke_evidence", "2"},
        {"conv_layer_maps", "3"},
        {"pool_and_channel_detail", "3"},
        {"dense_layer_response", "3"},
        {"digit_draw_pad", "6"},
        {"stroke_evidence", "3"},
    };
    for (const LintPiece& piece : kGoodPieces) {
        const char* name = piece.name;
        CAPTURE(std::string(name));
        const std::string src = read_all(repo_root / "examples" / "mnist" / "pieces" / name / piece.version / "ui.luau");
        const caliper_ui::UiCheckResult res = caliper_ui::check_and_compile_ui_piece(src);
        REQUIRE_MESSAGE(res.ok(), res.diagnostic.code << ": " << res.diagnostic.message);
        CHECK_FALSE(res.bytecode.empty());
        const std::string first_msg =
            res.lint.empty() ? std::string() : (res.lint[0].code + ": " + res.lint[0].message);
        CHECK_MESSAGE(res.lint.empty(), first_msg);
        const caliper_ui::UiPieceAnalysis direct = caliper_ui::analyze_ui_piece(src);
        CHECK(direct.lint.empty());
        if (std::string_view(name) == "mnist_class_axes" ||
            std::string_view(name) == "digit_draw_pad" ||
            std::string_view(name) == "morph_boundary_stage") {
            CHECK(res.analysis.has_continuous_gesture);
        }
    }

    // Old M9 dashboard: mnist_training_control emits stock_chart_stack + button_panel (while ok() stays true).
    {
        const std::string src = read_all(
            repo_root / "tests" / "fixtures" / "mnist_dashboard" / "pieces" / "mnist_training_control" / "1" / "ui.luau");
        const caliper_ui::UiCheckResult res = caliper_ui::check_and_compile_ui_piece(src);
        REQUIRE_MESSAGE(res.ok(), res.diagnostic.code << ": " << res.diagnostic.message);
        CHECK_FALSE(res.bytecode.empty());
        const std::set<std::string> codes = lint_codes(res.lint);
        CHECK(codes == std::set<std::string>{
                           caliper_codes::kPieceUiLintStockChartStack,
                           caliper_codes::kPieceUiLintButtonPanel,
                           caliper_codes::kPieceUiLintRawColor,
                           caliper_codes::kPieceUiLintRawSpacing,
                       });
        CHECK_FALSE(res.analysis.has_continuous_gesture);
        CHECK(res.analysis.slider_written_states == std::vector<std::string>{"lr"});
    }

    // Old M9 dashboard: mnist_probe_digits emits discrete_filter_table (while ok() stays true).
    {
        const std::string src = read_all(
            repo_root / "tests" / "fixtures" / "mnist_dashboard" / "pieces" / "mnist_probe_digits" / "1" / "ui.luau");
        const caliper_ui::UiCheckResult res = caliper_ui::check_and_compile_ui_piece(src);
        REQUIRE_MESSAGE(res.ok(), res.diagnostic.code << ": " << res.diagnostic.message);
        CHECK_FALSE(res.bytecode.empty());
        const std::set<std::string> codes = lint_codes(res.lint);
        CHECK(codes == std::set<std::string>{caliper_codes::kPieceUiLintDiscreteFilterTable,
                                              caliper_codes::kPieceUiLintRawSpacing});
        CHECK_FALSE(res.analysis.has_continuous_gesture);
    }
}

TEST_CASE("ui_lint: synthetic cases cover empty panel, unreadable text, chart stacks, button decks, and filter tables") {
    auto codes_of = [](std::string_view src) -> std::set<std::string> {
        const caliper_ui::UiCheckResult res = caliper_ui::check_and_compile_ui_piece(src);
        REQUIRE_MESSAGE(res.ok(), res.diagnostic.code << ": " << res.diagnostic.message);
        std::set<std::string> out;
        for (const auto& f : res.lint) {
            CHECK_FALSE(f.source.empty());
            CHECK(f.message.find(f.source) != std::string::npos);
            out.insert(f.code);
        }
        return out;
    };

    // 1. Empty panel (only query call ui.avail_size).
    CHECK(codes_of(R"luau(
--!strict
return {
    draw = function(_ctx: UiContext): ()
        local _w, _h = ui.avail_size()
    end,
}
)luau") == std::set<std::string>{caliper_codes::kPieceUiLintEmptyPanel});

    // 2. Unreadable text: size < 9.0 (including <= 0) flagged with ISO 9241-303 source; size = 90 and size = 12 pass.
    for (const std::string bad_size : {"6.0", "0.0", "-4.0", "8.99"}) {
        CAPTURE(bad_size);
        const std::string src = R"luau(
--!strict
return {
    draw = function(_ctx: UiContext): ()
        canvas.begin("c", 120, 80)
        canvas.text(4, 4, "tiny", theme.text, { size = )luau" +
                                bad_size + R"luau( })
        canvas.finish()
    end,
}
)luau";
        const caliper_ui::UiCheckResult tiny_res = caliper_ui::check_and_compile_ui_piece(src);
        REQUIRE_MESSAGE(tiny_res.ok(), tiny_res.diagnostic.code << ": " << tiny_res.diagnostic.message);
        REQUIRE(tiny_res.lint.size() == 1u);
        CHECK(tiny_res.lint[0].code == caliper_codes::kPieceUiLintUnreadableText);
        CHECK(tiny_res.lint[0].source == "ISO 9241-303:2011; docs/agents/instrument-design.md#layout-and-readability");
        CHECK(tiny_res.lint[0].message.find(tiny_res.lint[0].source) != std::string::npos);
        CHECK(tiny_res.lint[0].message.find("Text font size " + bad_size + " px is below the 9.0 px minimum") !=
              std::string::npos);
    }

    {
        const caliper_ui::UiCheckResult huge_res = caliper_ui::check_and_compile_ui_piece(R"luau(
--!strict
return {
    draw = function(_ctx: UiContext): ()
        canvas.begin("c", 360, 240)
        canvas.text(4, 4, "huge", theme.text, { size = 90 })
        canvas.finish()
    end,
}
)luau");
        REQUIRE_MESSAGE(huge_res.ok(), huge_res.diagnostic.code << ": " << huge_res.diagnostic.message);
        CHECK(huge_res.lint.empty());
    }

    // scene.points size = 7.5 and plot.bars bar_size = 0.65 must NEVER trigger unreadable_text.
    CHECK(codes_of(R"luau(
--!strict
return {
    draw = function(_ctx: UiContext): ()
        local xs: { number } = { 0, 1, 2 }
        local ys: { number } = { 1, 2, 3 }
        if scene.begin("s", 200, 160) then
            scene.points("pts", { xs = xs, ys = ys, size = 7.5 })
            scene.finish()
        end
        if plot.begin("Bars", { height = 140 }) then
            plot.bars("b", xs, ys, { bar_size = 0.65 })
            plot.finish()
        end
        canvas.begin("c", 120, 40)
        canvas.text(4, 4, "ok", theme.text, { size = 12 })
        canvas.finish()
    end,
}
)luau").empty());

    // Also verify analyze_ui_piece ignores `size = 0.65` on plot.bars even if written as `size`.
    {
        const caliper_ui::UiPieceAnalysis a = caliper_ui::analyze_ui_piece(R"luau(
return {
    draw = function(_ctx)
        if plot.begin("Bars") then
            plot.bars("b", { 1, 2 }, { 3, 4 }, { size = 0.65 })
            plot.finish()
        end
    end,
}
)luau");
        CHECK(a.lint.empty());
    }

    // 3. Stock chart stack: 3 simultaneous plots flagged; 3 mutually exclusive branches pass; drag_line_x passes.
    CHECK(codes_of(R"luau(
--!strict
return {
    draw = function(_ctx: UiContext): ()
        if plot.begin("A") then plot.finish() end
        if plot.begin("B") then plot.finish() end
        if plot.begin("C") then plot.finish() end
    end,
}
)luau") == std::set<std::string>{caliper_codes::kPieceUiLintStockChartStack});

    CHECK(codes_of(R"luau(
--!strict
local tab = 1
return {
    draw = function(_ctx: UiContext): ()
        if tab == 1 then
            if plot.begin("A") then plot.finish() end
        elseif tab == 2 then
            if plot.begin("B") then plot.finish() end
        else
            if plot.begin("C") then plot.finish() end
        end
    end,
}
)luau").empty());

    CHECK(codes_of(R"luau(
--!strict
local x = 0.5
return {
    draw = function(_ctx: UiContext): ()
        if plot.begin("A") then
            local nx, ch = plot.drag_line_x(1, x)
            if ch then x = nx end
            plot.finish()
        end
        if plot.begin("B") then plot.finish() end
        if plot.begin("C") then plot.finish() end
    end,
}
)luau").empty());

    // 4. Button panel: fader bank without view, looped buttons without view, and run.eval exemption.
    CHECK(codes_of(R"luau(
--!strict
local a, b, c = 0.1, 0.2, 0.3
return {
    draw = function(_ctx: UiContext): ()
        a = ui.slider("A", a, 0, 1)
        b = ui.slider("B", b, 0, 1)
        c = ui.slider("C", c, 0, 1)
    end,
}
)luau") == std::set<std::string>{caliper_codes::kPieceUiLintButtonPanel});

    CHECK(codes_of(R"luau(
--!strict
return {
    draw = function(_ctx: UiContext): ()
        for i = 1, 6 do
            if ui.button("Preset " .. tostring(i)) then
                state.set("preset", i)
            end
        end
    end,
}
)luau") == std::set<std::string>{caliper_codes::kPieceUiLintButtonPanel});

    CHECK(codes_of(R"luau(
--!strict
return {
    draw = function(_ctx: UiContext): ()
        canvas.begin("pad", 120, 120)
        canvas.rect_filled(0, 0, 120, 120, theme.deep)
        canvas.finish()
        cmd.run("run.eval", { values = { 1, 2 } })
        cmd.run("run.eval", { values = { 3, 4 } })
        cmd.run("run.eval", { values = { 5, 6 } })
    end,
}
)luau").empty());

    // 5. Discrete filter table: flagged without geometry/continuous control; passes when slider present.
    CHECK(codes_of(R"luau(
--!strict
return {
    draw = function(_ctx: UiContext): ()
        if ui.begin_table("tbl", 2) then
            ui.table_next_row()
            ui.table_next_column()
            ui.selectable("Row 1", false)
            ui.end_table()
        end
    end,
}
)luau") == std::set<std::string>{caliper_codes::kPieceUiLintDiscreteFilterTable});

    CHECK(codes_of(R"luau(
--!strict
local t = 0.5
return {
    draw = function(_ctx: UiContext): ()
        t = ui.slider("Threshold", t, 0, 1)
        if ui.begin_table("tbl", 2) then
            ui.table_next_row()
            ui.table_next_column()
            ui.selectable("Row 1", false)
            ui.end_table()
        end
    end,
}
)luau").empty());

    // 6. Module export forms: `local M = {}; function M.draw(...) end; return M`,
    //    `M.draw = function(...) end`, `return { ["draw"] = fn }`, and indirect export fallback.
    CHECK(codes_of(R"luau(
--!strict
local M = {}
function M.draw(_ctx: UiContext): ()
    if plot.begin("A") then plot.finish() end
    if plot.begin("B") then plot.finish() end
    if plot.begin("C") then plot.finish() end
end
return M
)luau") == std::set<std::string>{caliper_codes::kPieceUiLintStockChartStack});

    CHECK(codes_of(R"luau(
--!strict
local M = {}
M.draw = function(_ctx: UiContext): ()
    if plot.begin("A") then plot.finish() end
    if plot.begin("B") then plot.finish() end
    if plot.begin("C") then plot.finish() end
end
return M
)luau") == std::set<std::string>{caliper_codes::kPieceUiLintStockChartStack});

    CHECK(codes_of(R"luau(
--!strict
local function draw_fn(_ctx: UiContext): ()
    if plot.begin("A") then plot.finish() end
    if plot.begin("B") then plot.finish() end
    if plot.begin("C") then plot.finish() end
end
return { ["draw"] = draw_fn }
)luau") == std::set<std::string>{caliper_codes::kPieceUiLintStockChartStack});

    {
        // Fallback when exported_draw cannot be resolved directly from the return expression.
        const caliper_ui::UiPieceAnalysis indirect = caliper_ui::analyze_ui_piece(R"luau(
local function make_module()
    local function hidden_draw(_ctx)
        if plot.begin("A") then plot.finish() end
        if plot.begin("B") then plot.finish() end
        if plot.begin("C") then plot.finish() end
    end
    return { draw = hidden_draw }
end
return make_module()
)luau");
        CHECK(indirect.max_simultaneous_plots == 3u);
        REQUIRE(indirect.lint.size() == 1u);
        CHECK(indirect.lint[0].code == caliper_codes::kPieceUiLintStockChartStack);
    }

    // 7. Memoized PlotPathAnalyzer counts a 25-level diamond helper call DAG (2^25 paths).
    {
        std::ostringstream dag;
        dag << "--!strict\n";
        dag << "local function f25(): ()\n"
            << "    if plot.begin(\"Leaf\") then plot.finish() end\n"
            << "end\n";
        for (int level = 24; level >= 1; --level) {
            dag << "local function f" << level << "(): ()\n"
                << "    f" << (level + 1) << "()\n"
                << "    f" << (level + 1) << "()\n"
                << "end\n";
        }
        dag << "return {\n"
            << "    draw = function(_ctx: UiContext): ()\n"
            << "        f1()\n"
            << "        f1()\n"
            << "    end,\n"
            << "}\n";
        const std::string dag_src = dag.str();
        const caliper_ui::UiPieceAnalysis analysis = caliper_ui::analyze_ui_piece(dag_src);
        CHECK(analysis.max_simultaneous_plots == (std::size_t{1} << 25));
        bool saw_stack = false;
        for (const auto& f : analysis.lint) {
            if (f.code == caliper_codes::kPieceUiLintStockChartStack) saw_stack = true;
        }
        CHECK(saw_stack);
    }

    // 8. Baked static numeric data tables: 64-number and 128-number tables pass;
    //    129-number and 200-number flat/nested tables emit piece.ui_lint_baked_data once at the outer table.
    {
        auto make_flat_table_script = [](std::size_t n) -> std::string {
            std::ostringstream os;
            os << "--!strict\n"
               << "local DATA: { number } = { ";
            for (std::size_t i = 0; i < n; ++i) {
                if (i > 0) os << ", ";
                if (i % 2 == 0) {
                    os << "-" << i << ".25";
                } else {
                    os << i << ".5";
                }
            }
            os << " }\n"
               << "return {\n"
               << "    draw = function(_ctx: UiContext): ()\n"
               << "        canvas.begin(\"c\", 120, 80)\n"
               << "        canvas.text(4, 4, tostring(#DATA), theme.text)\n"
               << "        canvas.finish()\n"
               << "    end,\n"
               << "}\n";
            return os.str();
        };

        // 64-number palette table passes.
        CHECK(codes_of(make_flat_table_script(64)).empty());

        // Exact cap (128 numbers) passes.
        CHECK(codes_of(make_flat_table_script(128)).empty());

        // 129 numbers triggers piece.ui_lint_baked_data once.
        {
            const caliper_ui::UiCheckResult res = caliper_ui::check_and_compile_ui_piece(make_flat_table_script(129));
            REQUIRE_MESSAGE(res.ok(), res.diagnostic.code << ": " << res.diagnostic.message);
            REQUIRE(res.lint.size() == 1u);
            CHECK(res.lint[0].code == caliper_codes::kPieceUiLintBakedData);
            CHECK(res.lint[0].source == "docs/agents/instrument-design.md#real-tensors-and-published-methods");
            CHECK(res.lint[0].message.find("129 numeric constants (max 128)") != std::string::npos);
            CHECK(res.lint[0].message.find(res.lint[0].source) != std::string::npos);
        }

        // 200-number flat table triggers piece.ui_lint_baked_data once with exact message.
        {
            const caliper_ui::UiCheckResult res = caliper_ui::check_and_compile_ui_piece(make_flat_table_script(200));
            REQUIRE_MESSAGE(res.ok(), res.diagnostic.code << ": " << res.diagnostic.message);
            REQUIRE(res.lint.size() == 1u);
            CHECK(res.lint[0].code == caliper_codes::kPieceUiLintBakedData);
            CHECK(res.lint[0].line == 2);
            CHECK(res.lint[0].message ==
                  "Piece embeds a table literal with 200 numeric constants (max 128); read live tensors through "
                  "sources.tensor or a WGSL bridge and compute evaluations dynamically with cmd.run(\"run.eval\", ...) "
                  "instead of baking static snapshots (source: "
                  "docs/agents/instrument-design.md#real-tensors-and-published-methods).");
        }

        // 200-number nested table (10 rows x 20 numbers) reports once at the outermost table.
        {
            std::ostringstream os;
            os << "--!strict\n"
               << "local GRID: { { number } } = {\n";
            for (int r = 0; r < 10; ++r) {
                os << "    { ";
                for (int c = 0; c < 20; ++c) {
                    if (c > 0) os << ", ";
                    os << (c % 2 == 0 ? "-" : "") << (r * 20 + c) << ".1";
                }
                os << " },\n";
            }
            os << "}\n"
               << "return {\n"
               << "    draw = function(_ctx: UiContext): ()\n"
               << "        canvas.begin(\"c\", 120, 80)\n"
               << "        canvas.text(4, 4, tostring(#GRID), theme.text)\n"
               << "        canvas.finish()\n"
               << "    end,\n"
               << "}\n";
            const caliper_ui::UiCheckResult res = caliper_ui::check_and_compile_ui_piece(os.str());
            REQUIRE_MESSAGE(res.ok(), res.diagnostic.code << ": " << res.diagnostic.message);
            REQUIRE(res.lint.size() == 1u);
            CHECK(res.lint[0].code == caliper_codes::kPieceUiLintBakedData);
            CHECK(res.lint[0].line == 2);
            CHECK(res.lint[0].message.find("200 numeric constants (max 128)") != std::string::npos);
        }

        // Nested tables where inner tables each exceed 128 still report only once at the enclosing table.
        {
            std::ostringstream os;
            os << "--!strict\n"
               << "local SNAP = {\n"
               << "    a = { ";
            for (int i = 0; i < 150; ++i) os << (i > 0 ? ", " : "") << i;
            os << " },\n"
               << "    b = { ";
            for (int i = 0; i < 150; ++i) os << (i > 0 ? ", " : "") << "-" << i;
            os << " },\n"
               << "}\n"
               << "return {\n"
               << "    draw = function(_ctx: UiContext): ()\n"
               << "        canvas.begin(\"c\", 120, 80)\n"
               << "        canvas.text(4, 4, tostring(#SNAP.a), theme.text)\n"
               << "        canvas.finish()\n"
               << "    end,\n"
               << "}\n";
            const caliper_ui::UiCheckResult res = caliper_ui::check_and_compile_ui_piece(os.str());
            REQUIRE_MESSAGE(res.ok(), res.diagnostic.code << ": " << res.diagnostic.message);
            REQUIRE(res.lint.size() == 1u);
            CHECK(res.lint[0].code == caliper_codes::kPieceUiLintBakedData);
            CHECK(res.lint[0].line == 2);
            CHECK(res.lint[0].message.find("300 numeric constants (max 128)") != std::string::npos);
        }

        // Code inside `return { draw = function(...) ... end }` does not count toward the export table,
        // while a baked table declared inside `draw` is still caught.
        {
            std::ostringstream os;
            os << "--!strict\n"
               << "return {\n"
               << "    draw = function(_ctx: UiContext): ()\n"
               << "        canvas.begin(\"c\", 200, 200)\n";
            for (int i = 0; i < 40; ++i) {
                os << "        canvas.rect(" << i << ", " << i << ", 10, 10, theme.accent, 1.0)\n";
            }
            os << "        canvas.finish()\n"
               << "    end,\n"
               << "}\n";
            CHECK(codes_of(os.str()).empty());
        }
        {
            std::ostringstream os;
            os << "--!strict\n"
               << "return {\n"
               << "    draw = function(_ctx: UiContext): ()\n"
               << "        local baked: { number } = { ";
            for (int i = 0; i < 160; ++i) os << (i > 0 ? ", " : "") << i << ".0";
            os << " }\n"
               << "        canvas.begin(\"c\", 120, 80)\n"
               << "        canvas.text(4, 4, tostring(#baked), theme.text)\n"
               << "        canvas.finish()\n"
               << "    end,\n"
               << "}\n";
            const caliper_ui::UiCheckResult res = caliper_ui::check_and_compile_ui_piece(os.str());
            REQUIRE_MESSAGE(res.ok(), res.diagnostic.code << ": " << res.diagnostic.message);
            REQUIRE(res.lint.size() == 1u);
            CHECK(res.lint[0].code == caliper_codes::kPieceUiLintBakedData);
            CHECK(res.lint[0].line == 4);
            CHECK(res.lint[0].message.find("160 numeric constants (max 128)") != std::string::npos);
        }
    }
}

TEST_CASE("ui_piece: M15 props, flush_padding, Sternbild theme tokens, control helpers, and scalar array state.set") {
    SUBCASE("ctx.props is nil when unset and deeply frozen when set") {
        const std::string src = R"luau(
--!strict
return {
    draw = function(ctx: UiContext): ()
        if ctx.props == nil then
            ui.text("no_props")
            return
        end
        local p = ctx.props
        ui.text(tostring(p.title) .. ":" .. tostring(p.nested.count))
    end,
}
)luau";
        caliper_ui::UiVm vm;
        REQUIRE(vm.load(src));
        RecordingBackend backend;

        caliper_ui::UiFrameInput in_nil;
        in_nil.width = 200.0f;
        in_nil.height = 40.0f;
        const caliper_ui::UiFrameResult r_nil = vm.frame(in_nil, backend);
        REQUIRE(r_nil.ok());
        REQUIRE(backend.calls.size() == 1);
        CHECK(backend.calls[0].label == "no_props");

        backend.calls.clear();
        caliper_ui::UiFrameInput in_props;
        in_props.width = 200.0f;
        in_props.height = 40.0f;
        in_props.props = nlohmann::json{{"title", "Gain"}, {"nested", {{"count", 3}}}};
        const caliper_ui::UiFrameResult r_props = vm.frame(in_props, backend);
        REQUIRE(r_props.ok());
        REQUIRE(backend.calls.size() == 1);
        CHECK(backend.calls[0].label == "Gain:3");

        // Mutating frozen ctx.props fails at runtime.
        const std::string mutate_src = R"luau(
--!strict
return {
    draw = function(ctx: UiContext): ()
        if ctx.props ~= nil then
            (ctx.props :: any).title = "mutated"
        end
    end,
}
)luau";
        caliper_ui::UiVm mut_vm;
        REQUIRE(mut_vm.load(mutate_src));
        const caliper_ui::UiFrameResult r_mut = mut_vm.frame(in_props, backend);
        CHECK_FALSE(r_mut.ok());
        CHECK(r_mut.error.code == caliper_codes::kProgramUiError);
    }

    SUBCASE("theme focus, space_1..3, rule_width, and series_color tokens") {
        const std::string src = R"luau(
--!strict
return {
    draw = function(_ctx: UiContext): ()
        local f: number = theme.focus
        local s1: number = theme.space_1
        local s2: number = theme.space_2
        local s3: number = theme.space_3
        local rw: number = theme.rule_width
        local c1: number = theme.series_color(1)
        local c5: number = theme.series_color(5)
        local c6: number = theme.series_color(6)
        local c22: number = theme.series_color(22)
        if f <= 0 or s1 <= 0 or s2 <= s1 or s3 <= s2 or rw <= 0 then
            error("bad theme metrics")
        end
        if c1 == c5 or c6 ~= c22 then
            error("bad series_color wrap")
        end
        ui.text(string.format("%.0f:%.0f:%.0f:%.0f", s1, s2, s3, rw))
    end,
}
)luau";
        HeadlessImGui imgui;
        imgui.new_frame();
        ImGui::SetNextWindowPos(ImVec2(0, 0));
        ImGui::SetNextWindowSize(ImVec2(400, 100));
        ImGui::Begin("##theme_tokens_test");
        caliper_ui::UiPanelHost host;
        host.set_piece("tokens", "sha256:test", src);
        caliper_ui::UiFrameInput input;
        input.width = 400.0f;
        input.height = 100.0f;
        caliper_ui::UiLookColors look = caliper_ui::sternbild_ui_look();
        look.text_scale = 2.0f;
        const caliper_ui::UiPanelDrawOutput out = host.draw(ImVec2(0, 0), ImVec2(400, 100), input, look);
        ImGui::End();
        imgui.end_frame();
        CHECK_MESSAGE(out.error.ok(), out.error.message);
        CHECK_FALSE(out.error_card);
    }

    SUBCASE("ui.disabled unwinds cleanly on runtime error and flush_padding renders edge-to-edge") {
        const std::string err_src = R"luau(
--!strict
return {
    draw = function(_ctx: UiContext): ()
        ui.disabled(true, function(): ()
            ui.text("inside")
            error("boom inside disabled")
        end)
    end,
}
)luau";
        HeadlessImGui imgui;
        ImGuiErrorCounter errors;
        imgui.new_frame();
        ImGui::SetNextWindowPos(ImVec2(0, 0));
        ImGui::SetNextWindowSize(ImVec2(400, 60));
        ImGui::Begin("##disabled_unwind");
        caliper_ui::UiPanelHost host;
        host.set_piece("disabled_err", "sha256:err", err_src);
        caliper_ui::UiFrameInput in;
        in.width = 400.0f;
        in.height = 30.0f;
        in.flush_padding = true;
        const caliper_ui::UiPanelDrawOutput out =
            host.draw(ImVec2(0, 0), ImVec2(400, 30), in, caliper_ui::sternbild_ui_look());
        ImGui::End();
        imgui.end_frame();
        CHECK(out.error_card);
        CHECK(out.error.code == caliper_codes::kProgramUiError);
        CHECK_MESSAGE(errors.count == 0, errors.first_message);

        // Flush padding + control helpers: set_cursor_pos, set_next_width, text_width,
        // frame_height, text_line_height, item_hovered, item_deactivated_after_edit, slider_int opts.
        const std::string ok_src = R"luau(
--!strict
return {
    draw = function(ctx: UiContext): ()
        local fh: number = ui.frame_height()
        local lh: number = ui.text_line_height()
        local tw: number = ui.text_width("Gain")
        local tmw: number = ui.text_width("Gain", true)
        if fh <= 0 or lh <= 0 or tw <= 0 or tmw <= 0 then
            error("bad layout metrics")
        end
        ui.set_cursor_pos(0, math.floor((ctx.height - lh) * 0.5))
        ui.text_muted("Gain")
        ui.set_cursor_pos(80, math.floor((ctx.height - fh) * 0.5))
        ui.set_next_width(ctx.width - 80)
        ui.disabled(false, function(): ()
            local _v, _ch = ui.slider_int("##i", 4, 0, 12, { format = "%d" })
            local _hov: boolean = ui.item_hovered(true)
            local _done: boolean = ui.item_deactivated_after_edit()
        end)
    end,
}
)luau";
        imgui.new_frame();
        ImGui::SetNextWindowPos(ImVec2(0, 0));
        ImGui::SetNextWindowSize(ImVec2(400, 60));
        ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(0.0f, 0.0f));
        ImGui::Begin("##flush_ok", nullptr, ImGuiWindowFlags_NoDecoration);
        ImGui::PopStyleVar();
        caliper_ui::UiPanelHost ok_host;
        ok_host.set_piece("flush_ok", "sha256:ok", ok_src);
        const caliper_ui::UiPanelDrawOutput ok_out =
            ok_host.draw(ImVec2(0, 0), ImVec2(400, 30), in, caliper_ui::sternbild_ui_look());
        ImGui::End();
        imgui.end_frame();
        CHECK_MESSAGE(ok_out.error.ok(), ok_out.error.message);
        CHECK_MESSAGE(ok_out.clipped_text.empty(), (ok_out.clipped_text.empty() ? std::string() : ok_out.clipped_text.front()));
        CHECK_MESSAGE(ok_out.overlapping_text.empty(),
                      (ok_out.overlapping_text.empty() ? std::string() : ok_out.overlapping_text.front()));
        REQUIRE(ok_out.widgets.size() == 1);
        CHECK(ok_out.widgets[0].kind == "slider_int");
        CHECK(ok_out.widgets[0].rect[0] == doctest::Approx(80.0f));
        CHECK(ok_out.widgets[0].rect[2] == doctest::Approx(320.0f));
        CHECK_MESSAGE(errors.count == 0, errors.first_message);
    }

    SUBCASE("state.set accepts string, boolean, and mixed scalar arrays") {
        const std::string src = R"luau(
--!strict
return {
    draw = function(_ctx: UiContext): ()
        local nums: { number } = { 1, 2.5 }
        local strs: { string } = { "a", "b" }
        local bools: { boolean } = { true, false }
        local mixed: { number | string | boolean } = { "x", 3, true }
        state.set("nums", nums)
        state.set("strs", strs)
        state.set("bools", bools)
        state.set("mixed", mixed)
        ui.text("ok")
    end,
}
)luau";
        caliper_ui::UiVm vm;
        REQUIRE(vm.load(src));
        RecordingBackend backend;
        caliper_ui::UiFrameInput in;
        const caliper_ui::UiFrameResult res = vm.frame(in, backend);
        REQUIRE_MESSAGE(res.ok(), res.error.message);
        REQUIRE(res.state_writes.size() == 4);
        CHECK(res.state_writes[0].value == nlohmann::json::array({1.0, 2.5}));
        CHECK(res.state_writes[1].value == nlohmann::json::array({"a", "b"}));
        CHECK(res.state_writes[2].value == nlohmann::json::array({true, false}));
        CHECK(res.state_writes[3].value == nlohmann::json::array({"x", 3.0, true}));
    }
}

namespace {

void set_evaluation_id(caliper_ui::UiFrameInput& input, const std::string& slot,
                       std::string id, std::string parent = {}) {
    auto it = std::find_if(input.bound_sources.begin(), input.bound_sources.end(),
                           [&](const auto& source) { return source.slot == slot; });
    caliper::BoundSource status{slot, slot, caliper::SourceState::ready, {}, true, false,
                                std::move(id), std::move(parent)};
    if (it == input.bound_sources.end()) input.bound_sources.push_back(std::move(status));
    else *it = std::move(status);
}

void set_evaluation_id(caliper_ui::UiFrameInput& input, const std::string& slot,
                       const caliper_ui::UiFrameResult& frame) {
    REQUIRE(frame.commands.size() == 1);
    const auto& cmd = frame.commands.front();
    REQUIRE(cmd.evaluation_id.size() == 32);
    set_evaluation_id(input, slot, cmd.evaluation_id, cmd.parent_evaluation);
}

caliper_ui::UiTensorData mnist_classification_reply(
    const caliper_ui::UiFrameResult& request, std::int64_t step, int predicted, double confidence,
    std::uint64_t generation) {
    REQUIRE(request.commands.size() == 1);
    const auto& command = request.commands.front();
    REQUIRE(command.name == "run.eval");
    const auto& bytes = *command.buffers.at("values");
    REQUIRE(bytes.size() == 784 * sizeof(float));

    // live:eval.classification packs the model step, input pixels, and class scores.
    std::vector<double> values(795, 0.0);
    values[0] = static_cast<double>(step);
    for (std::size_t i = 0; i < 784; ++i) {
        float value;
        std::memcpy(&value, bytes.data() + i * sizeof(float), sizeof(float));
        values[i + 1] = value;
    }
    values[785 + predicted] = confidence;
    values[785 + (predicted + 1) % 10] = 1.0 - confidence;
    return {{1, 795}, "f32", std::move(values), false, generation};
}

}  // namespace

TEST_CASE("ui_piece: MNIST Draw rejects delayed replies and shows retained history") {
    const auto path = std::filesystem::path(CALIPER_TEST_SOURCE_ROOT)
        / "examples/mnist/pieces/digit_draw_pad/4/ui.luau";
    caliper_ui::UiVm vm;
    REQUIRE_MESSAGE(vm.load(read_text_file(path)), vm.diagnostic().message);

    struct DrawBackend final : RecordingBackend {
        std::vector<std::string> labels;
        std::vector<std::string> digits;
        std::vector<std::uint32_t> ink;
        std::string active_canvas;
        bool loading = false;

        void progress_bar(float, std::optional<std::string_view>) override { loading = true; }

        std::pair<float, float> avail_size() override { return {180, 580}; }

        caliper_ui::UiCanvasInput canvas_begin(std::string_view id, float w, float h) override {
            active_canvas = id;
            return RecordingBackend::canvas_begin(id, w, h);
        }

        void canvas_text(float, float, std::string_view text, std::uint32_t, bool) override {
            labels.emplace_back(text);
            if (active_canvas == "probs_bars" && text.size() == 1) digits.emplace_back(text);
        }

        void canvas_image(float, float, float, float, int w, int h, const std::uint32_t* rgba, bool) override {
            if (w == 28 && h == 28) ink.assign(rgba, rgba + w * h);
        }
    } backend;

    caliper_ui::UiFrameInput input;
    input.width = 480;
    input.height = 620;
    input.step = 12;
    auto frame = [&]() {
        backend.loading = false;
        backend.labels.clear();
        backend.digits.clear();
        backend.ink.clear();
        ++input.frame;
        auto out = vm.frame(input, backend);
        REQUIRE_MESSAGE(out.ok(), out.error.message);
        for (const auto& write : out.state_writes) input.states[write.id] = write.value;
        return out;
    };
    auto displays_confidence = [&](std::string_view text) {
        // The prediction is right-aligned to five characters before the percent sign.
        // Match its complete label so that a margin cannot look like a prediction.
        std::string label = " ";
        label += text;
        return std::find(backend.labels.begin(), backend.labels.end(), label) != backend.labels.end();
    };

    input.states["stamp_digit"] = 3;
    const auto old_call = frame();
    auto older = mnist_classification_reply(old_call, 12, 3, 0.75, 1);
    const auto old_ink = backend.ink;

    input.states["stamp_digit"] = 7;
    CHECK(frame().commands.empty());
    const auto edited_ink = backend.ink;
    REQUIRE(edited_ink.size() == 784);
    REQUIRE(edited_ink != old_ink);

    input.dt = 0.5f;
    input.tensors["eval_input"] = {{1, 1, 28, 28}, "f32", {older.values.begin() + 1, older.values.begin() + 785}};
    input.tensors["eval_probs"] = {{1, 10}, "f32", {older.values.begin() + 785, older.values.end()}};
    input.tensors["eval_result"] = older;
    set_evaluation_id(input, "eval_result", old_call);
    const auto current_call = frame();  // The earlier reply drains, then only the latest input goes out.
    auto current = mnist_classification_reply(current_call, 12, 7, 0.875, 2);
    CHECK(backend.loading);
    CHECK(backend.ink == edited_ink);
    CHECK_FALSE(displays_confidence("75.0%"));

    input.tensors["eval_result"] = current;
    set_evaluation_id(input, "eval_result", current_call);
    frame();
    CHECK_FALSE(backend.loading);
    CHECK(displays_confidence("87.5%"));
    CHECK(backend.digits == std::vector<std::string>{"0", "1", "2", "3", "4", "5", "6", "7", "8", "9"});

    input.cursor.live = false;
    input.cursor.step = 12;
    input.cursor.has_history = true;
    input.tensors["eval_result"] = older;
    set_evaluation_id(input, "eval_result", old_call);
    CHECK(frame().commands.empty());
    CHECK_FALSE(backend.loading);
    CHECK(displays_confidence("75.0%"));
    CHECK(backend.ink == old_ink);

    input.cursor.live = true;
    input.tensors["eval_result"] = current;
    set_evaluation_id(input, "eval_result", current_call);
    frame();
    CHECK(displays_confidence("87.5%"));
    CHECK(backend.ink == edited_ink);

    older.generation = 3;
    input.tensors["eval_result"] = older;
    set_evaluation_id(input, "eval_result", old_call);
    frame();
    CHECK(backend.ink == edited_ink);
    CHECK(displays_confidence("87.5%"));
    CHECK(std::find(backend.labels.begin(), backend.labels.end(), "margin +75.0%") != backend.labels.end());
    CHECK_FALSE(displays_confidence("75.0%"));

    // A repeated stamp at the same paused step needs a fresh reply with its own ID.
    input.states["stamp_digit"] = 7;
    const auto repeated_call = frame();
    auto repeated = mnist_classification_reply(repeated_call, 12, 7, 0.625, 5);
    REQUIRE(repeated_call.commands.front().evaluation_id != current_call.commands.front().evaluation_id);
    CHECK(std::equal(repeated.values.begin(), repeated.values.begin() + 785, current.values.begin()));
    current.generation = 4;
    input.tensors["eval_result"] = current;
    set_evaluation_id(input, "eval_result", current_call);
    frame();
    CHECK(backend.loading);
    CHECK_FALSE(displays_confidence("87.5%"));

    input.tensors["eval_result"] = std::move(repeated);
    set_evaluation_id(input, "eval_result", repeated_call);
    frame();
    CHECK(displays_confidence("62.5%"));
}

TEST_CASE("ui_piece: Draw Clear removes every result of the old ink in the same frame") {
    const auto path = std::filesystem::path(CALIPER_TEST_SOURCE_ROOT)
        / "examples/mnist/pieces/digit_draw_pad/4/ui.luau";
    caliper_ui::UiVm vm;
    REQUIRE_MESSAGE(vm.load(read_text_file(path)), vm.diagnostic().message);

    struct ClearBackend final : RecordingBackend {
        std::vector<std::string> labels;
        bool click_clear = false;
        bool button(std::string_view label, float, float) override { return click_clear && label == "Clear"; }
        void progress_bar(float, std::optional<std::string_view>) override {}
        void canvas_text(float, float, std::string_view text, std::uint32_t, bool) override {
            labels.emplace_back(text);
        }
    } backend;

    caliper_ui::UiFrameInput input;
    input.width = 480;
    input.height = 620;
    input.step = 12;
    auto frame = [&]() {
        backend.labels.clear();
        ++input.frame;
        auto out = vm.frame(input, backend);
        REQUIRE_MESSAGE(out.ok(), out.error.message);
        for (const auto& write : out.state_writes) input.states[write.id] = write.value;
        return out;
    };
    auto displays = [&](std::string_view text) {
        return std::any_of(backend.labels.begin(), backend.labels.end(),
                           [&](const std::string& label) { return label.find(text) != std::string::npos; });
    };

    input.states["stamp_digit"] = 3;
    auto request = frame();
    auto reply = mnist_classification_reply(request, 12, 3, 0.75, 1);
    input.tensors["eval_result"] = reply;
    set_evaluation_id(input, "eval_result", request);
    frame();
    CHECK(displays("75.0%"));
    CHECK(input.states.at("draw_evaluation") != "");

    // Clear: no request for the blank canvas, and the old prediction goes in the same frame.
    backend.click_clear = true;
    auto cleared = frame();
    backend.click_clear = false;
    CHECK(cleared.commands.empty());
    CHECK_FALSE(displays("75.0%"));
    CHECK(displays("Awaiting eval"));
    CHECK(input.states.at("draw_evaluation") == "");

    // A reply of the old ink that arrives after Clear is dropped.
    reply.generation = 2;
    input.tensors["eval_result"] = reply;
    frame();
    CHECK_FALSE(displays("75.0%"));
    CHECK(input.states.at("draw_evaluation") == "");

    // Reopening the pad cannot adopt this cleared reply as new live ink.
    caliper_ui::UiVm reopened;
    REQUIRE_MESSAGE(reopened.load(read_text_file(path)), reopened.diagnostic().message);
    backend.labels.clear();
    const auto after_reopen = reopened.frame(input, backend);
    REQUIRE_MESSAGE(after_reopen.ok(), after_reopen.error.message);
    CHECK(after_reopen.commands.empty());
    CHECK_FALSE(displays("75.0%"));
    CHECK(displays("Awaiting eval"));
}

TEST_CASE("ui_piece: Draw stamp replaces the input, so the results of the old input leave at once") {
    const auto path = std::filesystem::path(CALIPER_TEST_SOURCE_ROOT)
        / "examples/mnist/pieces/digit_draw_pad/4/ui.luau";
    caliper_ui::UiVm vm;
    REQUIRE_MESSAGE(vm.load(read_text_file(path)), vm.diagnostic().message);
    struct StampBackend final : RecordingBackend {
        bool stamp = false;
        std::vector<std::string> labels;
        bool small_button(std::string_view label) override { return stamp && label == "3"; }
        void canvas_text(float, float, std::string_view label, std::uint32_t, bool) override {
            labels.emplace_back(label);
        }
    } backend;
    caliper_ui::UiFrameInput input;
    input.width = 480;
    input.height = 620;
    input.step = 12;
    auto frame = [&]() {
        backend.labels.clear();
        ++input.frame;
        auto out = vm.frame(input, backend);
        REQUIRE_MESSAGE(out.ok(), out.error.message);
        for (const auto& write : out.state_writes) input.states[write.id] = write.value;
        return out;
    };
    input.states["stamp_digit"] = 3;
    const auto first_call = frame();
    input.tensors["eval_result"] = mnist_classification_reply(first_call, 12, 3, 0.75, 1);
    set_evaluation_id(input, "eval_result", first_call);
    frame();
    CHECK(input.states.at("draw_evaluation") == first_call.commands.front().evaluation_id);
    backend.stamp = true;
    const auto replaced = frame();
    REQUIRE(replaced.commands.size() == 1);
    CHECK(replaced.commands.front().evaluation_id != first_call.commands.front().evaluation_id);
    CHECK(*replaced.commands.front().buffers.at("values") == *first_call.commands.front().buffers.at("values"));
    CHECK(input.states.at("draw_evaluation") == "");
    CHECK(std::find(backend.labels.begin(), backend.labels.end(), "Awaiting eval") != backend.labels.end());
    CHECK(std::none_of(backend.labels.begin(), backend.labels.end(),
                       [](const auto& text) { return text.find("75.0%") != std::string::npos; }));
}

TEST_CASE("ui_piece: Draw layer panels show only the result of the ink that the pad sent") {
    struct Panel { const char* piece; const char* version; std::vector<std::pair<const char*, std::int64_t>> sources; };
    const Panel panels[] = {
        {"conv_layer_maps", "2", {{"eval_conv1", 21632}, {"eval_conv2", 36864}, {"eval_probs", 10}}},
        {"pool_and_channel_detail", "2", {{"eval_pool1", 9216}, {"eval_conv1", 21632}, {"eval_conv2", 36864},
                                            {"conv1_filters", 288}, {"eval_probs", 10}}},
        {"dense_layer_response", "2", {{"eval_conv1", 21632}, {"eval_conv2", 36864}, {"eval_pool1", 9216},
                                         {"eval_fc1", 128}, {"eval_fc1_pre", 128}, {"eval_fc2", 10}, {"eval_probs", 10}}},
    };
    const std::string accepted(32, 'a');
    const std::string late(32, 'b');
    for (const Panel& panel : panels) {
        CAPTURE(panel.piece);
        const auto path = std::filesystem::path(CALIPER_TEST_SOURCE_ROOT)
            / "examples/mnist/pieces" / panel.piece / panel.version / "ui.luau";
        caliper_ui::UiVm vm;
        REQUIRE_MESSAGE(vm.load(read_text_file(path)), vm.diagnostic().message);
        struct TextBackend final : RecordingBackend {
            std::vector<std::string> labels;
            void text(std::string_view t, bool, bool) override { labels.emplace_back(t); }
            void canvas_text(float, float, std::string_view t, std::uint32_t, bool) override { labels.emplace_back(t); }
        } backend;
        caliper_ui::UiFrameInput input;
        input.width = 900;
        input.height = 500;
        std::vector<double> row(795, 0.0);
        for (int i = 1; i <= 784; ++i) row[i] = (i % 7) * 0.1 - 0.1307;
        for (int c = 0; c < 10; ++c) row[785 + c] = c == 4 ? 0.9 : 0.1 / 9;
        input.tensors["eval_result"] = {{1, 795}, "f32", row};
        set_evaluation_id(input, "eval_result", accepted);
        for (const auto& [name, count] : panel.sources) {
            std::vector<double> values(static_cast<std::size_t>(count));
            for (std::size_t i = 0; i < values.size(); ++i) values[i] = std::sin(0.3 * static_cast<double>(i)) + 1.0;
            input.tensors[name] = {{count}, "f32", values};
            set_evaluation_id(input, name, accepted);
        }
        auto frame = [&]() {
            backend.labels.clear();
            ++input.frame;
            auto out = vm.frame(input, backend);
            REQUIRE_MESSAGE(out.ok(), out.error.message);
        };
        auto waiting = [&]() {
            return std::any_of(backend.labels.begin(), backend.labels.end(),
                               [](const std::string& t) { return t.find("waiting") != std::string::npos; });
        };
        // The pad sent no such input, so nothing shows.
        input.states["draw_evaluation"] = "";
        frame();
        CHECK(waiting());
        input.states["draw_evaluation"] = late;
        frame();
        CHECK(waiting());
        // The pad sent this input, so its result shows.
        input.states["draw_evaluation"] = accepted;
        frame();
        CHECK_FALSE(waiting());
        // A same-input unaccepted activation cannot replace the cached complete result.
        for (const auto& [name, _] : panel.sources) set_evaluation_id(input, name, late);
        set_evaluation_id(input, "eval_result", late);
        frame();
        CHECK_FALSE(waiting());
        input.states["draw_evaluation"] = "";
        frame();
        CHECK(waiting());
    }
}

namespace {

// The clean row and one row for each square origin.
caliper_ui::UiTensorData occlusion_reply(int size, double tag, std::int64_t step,
                                         int predicted, std::uint64_t generation) {
    const int side = 29 - size;
    const int rows = 1 + side * side;
    std::vector<double> values(static_cast<std::size_t>(rows) * 12, 0.0);
    for (int row = 0; row < rows; ++row) {
        const std::size_t base = static_cast<std::size_t>(row) * 12;
        values[base] = tag;
        values[base + 1] = static_cast<double>(step);
        const double keep = row == 0 ? 0.9 : 0.9 - 0.5 * row / rows;
        for (int c = 0; c < 10; ++c)
            values[base + 2 + c] = std::log(c == predicted ? keep : (1.0 - keep) / 9.0);
    }
    return {{static_cast<std::int64_t>(rows), 12}, "f32", std::move(values), false, generation};
}

caliper_ui::UiTensorData scores_reply_for(
    const caliper_ui::UiCommandCall& command, std::int64_t step, int predicted, std::uint64_t generation) {
    const int size = command.args.at("expand").at("occlude").at("size").get<int>();
    return occlusion_reply(size, command.args.at("tag").get<double>(), step, predicted, generation);
}

}  // namespace

TEST_CASE("ui_piece: Stroke Evidence sends its own keyed scores request for the input that the pad counts") {
    const auto path = std::filesystem::path(CALIPER_TEST_SOURCE_ROOT)
        / "examples/mnist/pieces/stroke_evidence/1/ui.luau";
    caliper_ui::UiVm vm;
    REQUIRE_MESSAGE(vm.load(read_text_file(path)), vm.diagnostic().message);
    struct EvidenceBackend final : RecordingBackend {
        std::vector<std::string> labels;
        std::vector<int> image_sides;
        void canvas_text(float, float, std::string_view t, std::uint32_t, bool) override { labels.emplace_back(t); }
        void canvas_image(float, float, float, float, int w, int h, const std::uint32_t*, bool) override {
            if (w == h) image_sides.push_back(w);
        }
    } backend;
    caliper_ui::UiFrameInput input;
    input.width = 480;
    input.height = 620;
    input.cursor.live = true;
    input.cursor.latest = 12;
    auto frame = [&]() {
        backend.labels.clear();
        backend.image_sides.clear();
        ++input.frame;
        auto out = vm.frame(input, backend);
        REQUIRE_MESSAGE(out.ok(), out.error.message);
        for (const auto& write : out.state_writes) input.states[write.id] = write.value;
        return out;
    };
    auto shows = [&](std::string_view text) {
        return std::any_of(backend.labels.begin(), backend.labels.end(),
                           [&](const std::string& label) { return label.find(text) != std::string::npos; });
    };
    // The full evaluation that the layer panels show: step, the normalized input, ten probabilities.
    std::vector<double> row(795, 0.0);
    for (int i = 1; i <= 784; ++i) row[i] = (i % 7) * 0.1 - 0.1307;
    row[0] = 12;
    const std::string first_input(32, 'a');
    const std::string second_input(32, 'b');
    set_evaluation_id(input, "eval_result", first_input);
    input.tensors["eval_result"] = {{1, 795}, "f32", row, false, 1};

    // The pad counts nothing yet: no request, and the empty state shows.
    input.states["draw_evaluation"] = "";
    CHECK(frame().commands.empty());
    CHECK(shows("Draw a digit"));
    // The pad counts this input: one scores request goes out under the key, and the panel waits for it.
    input.states["draw_evaluation"] = first_input;
    auto request = frame();
    REQUIRE(request.commands.size() == 1);
    const auto& command = request.commands.front();
    CHECK(command.args.at("reply") == "scores");
    CHECK(command.parent_evaluation == first_input);
    CHECK(command.args.at("key") == "evidence");
    CHECK(command.args.at("expand").at("occlude").at("size") == 6);
    CHECK(shows("Waiting for evidence"));
    CHECK(frame().commands.empty()); // one request in flight
    // A reply with another tag is refused, and the matching reply shows the whole map at once.
    auto wrong = scores_reply_for(command, 12, 3, 2);
    for (std::size_t r = 0; r < wrong.values.size(); r += 12) wrong.values[r] += 1;
    input.tensors["eval_reply"] = wrong;
    set_evaluation_id(input, "eval_reply", second_input, first_input);
    frame();
    CHECK(shows("Waiting for evidence"));
    input.tensors["eval_reply"] = scores_reply_for(command, 12, 3, 3);
    set_evaluation_id(input, "eval_reply", request);
    frame();
    CHECK(shows("Step 12"));
    CHECK(std::count(backend.image_sides.begin(), backend.image_sides.end(), 23) >= 1);
    // The accepted map stays visible and marked while another stroke awaits its full reply.
    input.states["draw_updating"] = true;
    CHECK(frame().commands.empty());
    CHECK(shows("Step 12"));
    CHECK(shows("Updating"));
    // A fresh full reply at the same stamp needs a new evidence receipt even for the same pixels.
    input.states["draw_updating"] = false;
    input.states["draw_evaluation"] = second_input;
    set_evaluation_id(input, "eval_result", second_input);
    auto next = frame();
    REQUIRE(next.commands.size() == 1);
    CHECK(next.commands.front().parent_evaluation == second_input);
    CHECK(shows("Waiting for evidence"));
    CHECK_FALSE(shows("Step 12"));
    // Clear removes the map at once, and a reply that arrives later is refused.
    input.states["draw_evaluation"] = "";
    frame();
    CHECK_FALSE(shows("Step 12"));
    CHECK(shows("Draw a digit"));
    input.tensors["eval_reply"] = scores_reply_for(next.commands.front(), 13, 3, 4);
    set_evaluation_id(input, "eval_reply", next);
    frame();
    CHECK_FALSE(shows("Step 13"));
    CHECK(shows("Draw a digit"));
}

TEST_CASE("ui_piece: Draw pad keeps prediction banner and bars during a continuous stroke with Updating") {
    const auto path = std::filesystem::path(CALIPER_TEST_SOURCE_ROOT)
        / "examples/mnist/pieces/digit_draw_pad/4/ui.luau";
    caliper_ui::UiVm vm;
    REQUIRE_MESSAGE(vm.load(read_text_file(path)), vm.diagnostic().message);

    struct StrokeBackend final : RecordingBackend {
        std::string active_canvas;
        caliper_ui::UiCanvasInput pad_input;
        std::vector<std::string> labels;
        bool loading = false;
        bool bars_drawn = false;
        bool click_clear = false;

        caliper_ui::UiCanvasInput canvas_begin(std::string_view id, float, float) override {
            active_canvas = std::string(id);
            if (id == "probs_bars") bars_drawn = true;
            return active_canvas == "digit_pad" ? pad_input : caliper_ui::UiCanvasInput{};
        }

        caliper_ui::UiCanvasInput canvas_input() const override {
            return active_canvas == "digit_pad" ? pad_input : caliper_ui::UiCanvasInput{};
        }

        caliper_ui::UiCanvasLocalPointer canvas_local_pointer() const override {
            caliper_ui::UiCanvasLocalPointer lp;
            if (active_canvas == "digit_pad") {
                lp.hovered = pad_input.hovered;
                lp.active = pad_input.active;
                lp.x = pad_input.x;
                lp.y = pad_input.y;
                lp.dx = pad_input.dx;
                lp.dy = pad_input.dy;
            }
            return lp;
        }

        bool button(std::string_view label, float, float) override { return click_clear && label == "Clear"; }
        void progress_bar(float, std::optional<std::string_view>) override { loading = true; }
        void canvas_text(float, float, std::string_view text, std::uint32_t, bool) override {
            labels.emplace_back(text);
        }
    } backend;

    caliper_ui::UiFrameInput input;
    input.width = 480;
    input.height = 620;
    input.step = 12;
    input.cursor.live = true;
    input.cursor.latest = 12;

    auto frame = [&]() {
        backend.loading = false;
        backend.bars_drawn = false;
        backend.labels.clear();
        ++input.frame;
        auto out = vm.frame(input, backend);
        REQUIRE_MESSAGE(out.ok(), out.error.message);
        for (const auto& write : out.state_writes) input.states[write.id] = write.value;
        return out;
    };
    auto displays = [&](std::string_view text) {
        return std::any_of(backend.labels.begin(), backend.labels.end(), [&](const std::string& label) {
            return label.find(text) != std::string::npos;
        });
    };

    // Dab 1: press on the pad and supply its reply.
    backend.pad_input = {};
    backend.pad_input.hovered = true;
    backend.pad_input.active = true;
    backend.pad_input.x = 70.0f;
    backend.pad_input.y = 70.0f;
    backend.pad_input.down.left = true;
    backend.pad_input.pressed.left = true;
    auto dab1_out = frame();
    REQUIRE(dab1_out.commands.size() == 1);
    auto dab1_reply = mnist_classification_reply(dab1_out, 12, 3, 0.75, 1);

    // Reply 1 arrives while pointer stays down at the same position.
    backend.pad_input.pressed.left = false;
    input.tensors["eval_result"] = dab1_reply;
    set_evaluation_id(input, "eval_result", dab1_out);
    frame();
    CHECK_FALSE(backend.loading);
    CHECK(backend.bars_drawn);
    CHECK(displays("75.0%"));
    CHECK_FALSE(displays("Updating"));

    // Dab 2: continue the drag to a new pixel, sending a second eval.
    backend.pad_input.x = 120.0f;
    backend.pad_input.y = 120.0f;
    backend.pad_input.dx = 50.0f;
    backend.pad_input.dy = 50.0f;
    auto dab2_out = frame();
    REQUIRE(dab2_out.commands.size() == 1);
    auto dab2_reply = mnist_classification_reply(dab2_out, 12, 8, 0.85, 2);

    // Before dab 2's reply arrives, dab 1's banner and bars stay visible with Updating.
    backend.pad_input.dx = 0.0f;
    backend.pad_input.dy = 0.0f;
    frame();
    CHECK_FALSE(backend.loading);
    CHECK(backend.bars_drawn);
    CHECK(displays("75.0%"));
    CHECK_FALSE(displays("Awaiting eval"));
    CHECK(displays("Updating"));

    // Dab 2's reply arrives: banner updates and Updating clears.
    input.tensors["eval_result"] = dab2_reply;
    set_evaluation_id(input, "eval_result", dab2_out);
    frame();
    CHECK_FALSE(backend.loading);
    CHECK(backend.bars_drawn);
    CHECK(displays("85.0%"));
    CHECK_FALSE(displays("Updating"));

    // Release the drag.
    backend.pad_input.down.left = false;
    backend.pad_input.released.left = true;
    frame();
    backend.pad_input = {};

    // Stamp replaces the input and clears old results in the same frame.
    input.states["stamp_digit"] = 5;
    auto stamp_out = frame();
    REQUIRE(stamp_out.commands.size() == 1);
    CHECK(backend.loading);
    CHECK_FALSE(backend.bars_drawn);
    CHECK_FALSE(displays("85.0%"));
    CHECK(displays("Awaiting eval"));
    CHECK_FALSE(displays("Updating"));

    input.tensors["eval_result"] = mnist_classification_reply(stamp_out, 12, 5, 0.92, 3);
    set_evaluation_id(input, "eval_result", stamp_out);
    frame();
    CHECK(displays("92.0%"));

    // Clear removes the result without sending an eval.
    backend.click_clear = true;
    auto cleared = frame();
    backend.click_clear = false;
    CHECK(cleared.commands.empty());
    CHECK_FALSE(displays("92.0%"));
    CHECK(displays("Awaiting eval"));
    CHECK_FALSE(displays("Updating"));
    CHECK(input.states.at("draw_evaluation") == "");

    // A held cursor can still inspect the stored result after live ink is cleared.
    input.cursor.live = false;
    frame();
    CHECK(displays("92.0%"));
    input.cursor.live = true;
    frame();
    CHECK_FALSE(displays("92.0%"));
    CHECK(input.states.at("draw_evaluation") == "");
}

TEST_CASE("ui_piece: dense_layer_response resets fc2 flow card to p 0% after Clear") {
    const auto path = std::filesystem::path(CALIPER_TEST_SOURCE_ROOT)
        / "examples/mnist/pieces/dense_layer_response/2/ui.luau";
    caliper_ui::UiVm vm;
    REQUIRE_MESSAGE(vm.load(read_text_file(path)), vm.diagnostic().message);

    struct FlowBackend final : RecordingBackend {
        std::vector<std::string> labels;
        void text(std::string_view t, bool, bool) override { labels.emplace_back(t); }
        void canvas_text(float, float, std::string_view t, std::uint32_t, bool) override { labels.emplace_back(t); }
    } backend;

    caliper_ui::UiFrameInput input;
    input.width = 900;
    input.height = 500;
    std::vector<double> row(795, 0.0);
    for (int i = 1; i <= 784; ++i) row[i] = (i % 7) * 0.1 - 0.1307;
    input.tensors["eval_result"] = {{1, 795}, "f32", row};
    input.tensors["eval_conv1"] = {{21632}, "f32", std::vector<double>(21632, 0.5)};
    input.tensors["eval_conv2"] = {{36864}, "f32", std::vector<double>(36864, 0.5)};
    input.tensors["eval_pool1"] = {{9216}, "f32", std::vector<double>(9216, 0.5)};
    input.tensors["eval_fc1"] = {{128}, "f32", std::vector<double>(128, 0.5)};
    input.tensors["eval_fc1_pre"] = {{128}, "f32", std::vector<double>(128, 0.5)};
    input.tensors["eval_fc2"] = {{10}, "f32", {-1.0, 0.2, 0.5, 3.1, -0.4, 0.1, -0.8, 0.7, -0.2, 0.0}};
    input.tensors["eval_probs"] = {{10}, "f32", {0.02, 0.03, 0.05, 0.34, 0.04, 0.06, 0.02, 0.20, 0.12, 0.12}};

    auto frame = [&]() {
        backend.labels.clear();
        ++input.frame;
        auto out = vm.frame(input, backend);
        REQUIRE_MESSAGE(out.ok(), out.error.message);
    };
    auto shows = [&](std::string_view exact) {
        return std::any_of(backend.labels.begin(), backend.labels.end(),
                           [&](const std::string& label) { return label == exact; });
    };

    const std::string accepted(32, 'a');
    input.states["draw_evaluation"] = accepted;
    for (const auto& [slot, _] : input.tensors) set_evaluation_id(input, slot, accepted);
    frame();
    CHECK(shows("p 34%"));

    // Clear empties draw_evaluation: fc2 flow card must immediately reset to p 0%.
    input.states["draw_evaluation"] = "";
    frame();
    CHECK_FALSE(shows("p 34%"));
    CHECK(shows("p 0%"));
}

TEST_CASE("ui_piece: dense_layer_response keeps the complete evaluation until all new sources arrive") {
    const auto path = std::filesystem::path(CALIPER_TEST_SOURCE_ROOT)
        / "examples/mnist/pieces/dense_layer_response/3/ui.luau";
    caliper_ui::UiVm vm;
    REQUIRE_MESSAGE(vm.load(read_text_file(path)), vm.diagnostic().message);

    struct FlowBackend final : RecordingBackend {
        std::vector<std::string> labels;
        void text(std::string_view t, bool, bool) override { labels.emplace_back(t); }
        void canvas_text(float, float, std::string_view t, std::uint32_t, bool) override { labels.emplace_back(t); }
    } backend;

    caliper_ui::UiFrameInput input;
    input.width = 900;
    input.height = 500;
    std::vector<double> row(795, 0.0);
    for (int i = 1; i <= 784; ++i) row[i] = (i % 7) * 0.1 - 0.1307;
    input.tensors["eval_result"] = {{1, 795}, "f32", row};
    input.tensors["eval_conv1"] = {{21632}, "f32", std::vector<double>(21632, 0.5)};
    input.tensors["eval_conv2"] = {{36864}, "f32", std::vector<double>(36864, 0.5)};
    input.tensors["eval_pool1"] = {{9216}, "f32", std::vector<double>(9216, 0.5)};
    input.tensors["eval_fc1"] = {{128}, "f32", std::vector<double>(128, 0.5)};
    input.tensors["eval_fc1_pre"] = {{128}, "f32", std::vector<double>(128, 0.5)};
    input.tensors["eval_fc2"] = {{10}, "f32", {-1.0, 0.2, 0.5, 3.1, -0.4, 0.1, -0.8, 0.7, -0.2, 0.0}};
    input.tensors["eval_probs"] = {{10}, "f32", {0.02, 0.03, 0.05, 0.34, 0.04, 0.06, 0.02, 0.20, 0.12, 0.12}};

    auto frame = [&]() {
        backend.labels.clear();
        ++input.frame;
        auto out = vm.frame(input, backend);
        REQUIRE_MESSAGE(out.ok(), out.error.message);
    };
    auto shows = [&](std::string_view exact) {
        return std::any_of(backend.labels.begin(), backend.labels.end(),
                           [&](const std::string& label) { return label == exact; });
    };

    const std::string accepted(32, 'a');
    input.states["draw_evaluation"] = accepted;
    for (const auto& [slot, _] : input.tensors) set_evaluation_id(input, slot, accepted);
    frame();
    CHECK(shows("p 34%"));

    // A new prediction arrives before its activations. The old complete set stays visible.
    const std::string newer(32, 'b');
    input.states["draw_evaluation"] = newer;
    input.tensors["eval_probs"].values = {0.02, 0.03, 0.05, 0.74, 0.04, 0.06, 0.02, 0.00, 0.02, 0.02};
    set_evaluation_id(input, "eval_probs", newer);
    frame();
    CHECK(shows("p 34%"));
    CHECK_FALSE(shows("p 74%"));

    for (const auto& [slot, _] : input.tensors) set_evaluation_id(input, slot, newer);
    frame();
    CHECK_FALSE(shows("p 34%"));
    CHECK(shows("p 74%"));

    // Clear empties draw_evaluation and removes the complete set.
    input.states["draw_evaluation"] = "";
    frame();
    CHECK_FALSE(shows("p 74%"));
    CHECK(shows("p 0%"));
}

TEST_CASE("ui_piece: activation panels keep complete maps while the next evaluation arrives") {
    const auto root = std::filesystem::path(CALIPER_TEST_SOURCE_ROOT) / "examples/mnist/pieces";
    for (const auto* piece : {"conv_layer_maps/3/ui.luau", "pool_and_channel_detail/3/ui.luau"}) {
        caliper_ui::UiVm vm;
        REQUIRE_MESSAGE(vm.load(read_text_file(root / piece)), vm.diagnostic().message);
        struct ImageBackend final : RecordingBackend {
            int images = 0;
            void canvas_image(float, float, float, float, int, int, const std::uint32_t*, bool) override { ++images; }
        } backend;
        caliper_ui::UiFrameInput input;
        input.width = 900;
        input.height = 620;
        input.cursor.live = true;
        input.tensors["eval_conv1"] = {{21632}, "f32", std::vector<double>(21632, 0.5)};
        input.tensors["eval_conv2"] = {{36864}, "f32", std::vector<double>(36864, 0.5)};
        input.tensors["eval_pool1"] = {{9216}, "f32", std::vector<double>(9216, 0.5)};
        input.tensors["eval_probs"] = {{10}, "f32", std::vector<double>(10, 0.1)};
        const std::string first(32, 'a'), second(32, 'b');
        input.states["draw_evaluation"] = first;
        for (const auto& [slot, _] : input.tensors) set_evaluation_id(input, slot, first);
        auto frame = [&]() {
            backend.images = 0;
            ++input.frame;
            auto out = vm.frame(input, backend);
            REQUIRE_MESSAGE(out.ok(), out.error.message);
            return backend.images;
        };
        const int complete_images = frame();
        REQUIRE(complete_images > 0);
        input.states["draw_evaluation"] = second;
        set_evaluation_id(input, "eval_probs", second);
        CHECK(frame() == complete_images);
        for (const auto& [slot, _] : input.tensors) set_evaluation_id(input, slot, second);
        CHECK(frame() == complete_images);
        input.states["draw_evaluation"] = "";
        CHECK(frame() < complete_images);
    }
}

TEST_CASE("ui_piece: pool mosaic rebuilds for each complete evaluation") {
    const auto path = std::filesystem::path(CALIPER_TEST_SOURCE_ROOT)
        / "examples/mnist/pieces/pool_and_channel_detail/3/ui.luau";
    caliper_ui::UiVm vm;
    REQUIRE_MESSAGE(vm.load(read_text_file(path)), vm.diagnostic().message);
    struct Backend final : RecordingBackend {
        std::vector<std::vector<std::uint32_t>> images;
        void canvas_image(float, float, float, float, int w, int h, const std::uint32_t* rgba, bool) override {
            if (rgba && w > 0 && h > 0) images.emplace_back(rgba, rgba + w * h);
        }
    } backend;
    caliper_ui::UiFrameInput in;
    in.width = 900;
    in.height = 620;
    in.cursor.live = true;
    in.tensors["eval_conv1"] = {{21632}, "f32", std::vector<double>(21632, 0.5)};
    in.tensors["eval_conv2"] = {{36864}, "f32", std::vector<double>(36864, 0.5)};
    in.tensors["eval_pool1"] = {{9216}, "f32", std::vector<double>(9216, 0.0)};
    in.tensors["eval_probs"] = {{10}, "f32", std::vector<double>(10, 0.1)};
    in.tensors["eval_pool1"].values[0] = 1.0;
    auto frame = [&]() {
        backend.images.clear();
        ++in.frame;
        auto out = vm.frame(in, backend);
        REQUIRE_MESSAGE(out.ok(), out.error.message);
        return backend.images;
    };
    const std::string first(32, 'a'), second(32, 'b');
    in.states["draw_evaluation"] = first;
    for (const auto& [slot, _] : in.tensors) set_evaluation_id(in, slot, first);
    auto before = frame();
    REQUIRE_FALSE(before.empty());
    in.tensors["eval_pool1"].values[0] = 0.0;
    in.tensors["eval_pool1"].values[1] = 1.0;
    in.states["draw_evaluation"] = second;
    for (const auto& [slot, _] : in.tensors) set_evaluation_id(in, slot, second);
    auto after = frame();
    REQUIRE(before.size() == after.size());
    CHECK(before != after);
}

TEST_CASE("ui_piece: Stroke Evidence clamps colour-bar labels inside scale canvas at 1 px") {
    const auto path = std::filesystem::path(CALIPER_TEST_SOURCE_ROOT)
        / "examples/mnist/pieces/stroke_evidence/1/ui.luau";
    caliper_ui::UiVm vm;
    REQUIRE_MESSAGE(vm.load(read_text_file(path)), vm.diagnostic().message);

    struct ScaleBackend final : RecordingBackend {
        std::string active_canvas;
        float scale_h = 0.0f;
        struct TextDraw { float y; float half_h; std::string text; };
        std::vector<TextDraw> scale_texts;
        std::vector<float> scale_rect_y;

        caliper_ui::UiCanvasLocalPointer canvas_local_pointer() const override {
            caliper_ui::UiCanvasLocalPointer pointer{};
            pointer.hovered = active_canvas == "evidence";
            pointer.x = 1.0f;
            pointer.y = 1.0f;
            return pointer;
        }
        void canvas_rect(float, float y, float, float, std::uint32_t, float) override {
            if (active_canvas == "scale") scale_rect_y.push_back(y);
        }

        caliper_ui::UiCanvasInput canvas_begin(std::string_view id, float, float h) override {
            active_canvas = std::string(id);
            if (id == "scale") scale_h = h;
            return {};
        }

        bool canvas_text_ex(
            float, float y, std::string_view text, std::uint32_t,
            const caliper_ui::UiCanvasTextOptions& opts, bool, std::string*) override {
            if (active_canvas == "scale") {
                const auto [tw, th] = canvas_text_size(text, opts);
                (void)tw;
                scale_texts.push_back({y, th * 0.5f, std::string(text)});
            }
            return true;
        }
    } backend;

    caliper_ui::UiFrameInput input;
    input.width = 480;
    input.height = 620;
    input.cursor.live = true;
    input.cursor.latest = 12;
    input.states["square_size"] = 1;

    std::vector<double> row(795, 0.0);
    row[0] = 12;
    for (int i = 1; i <= 784; ++i) row[i] = (i % 7) * 0.1 - 0.1307;
    input.tensors["eval_result"] = {{1, 795}, "f32", row, false, 1};
    const std::string accepted(32, 'a');
    input.states["draw_evaluation"] = accepted;
    for (const auto& [slot, _] : input.tensors) set_evaluation_id(input, slot, accepted);

    auto frame = [&]() {
        backend.scale_texts.clear();
        backend.scale_rect_y.clear();
        ++input.frame;
        auto out = vm.frame(input, backend);
        REQUIRE_MESSAGE(out.ok(), out.error.message);
        for (const auto& write : out.state_writes) input.states[write.id] = write.value;
        return out;
    };

    auto req = frame();
    REQUIRE(req.commands.size() == 1);
    CHECK(req.commands.front().args.at("expand").at("occlude").at("size") == 1);

    input.tensors["eval_reply"] = scores_reply_for(req.commands.front(), 12, 3, 2);
    set_evaluation_id(input, "eval_reply", req);
    frame();
    REQUIRE(backend.scale_h > 0.0f);
    REQUIRE(backend.scale_texts.size() == 2);
    REQUIRE(backend.scale_rect_y.size() >= 2);
    CHECK(backend.scale_rect_y[0] >= backend.scale_rect_y[1]);
    for (const auto& td : backend.scale_texts) {
        CHECK(td.y - td.half_h >= -0.01f);
        CHECK(td.y + td.half_h <= backend.scale_h + 0.01f);
    }
    CHECK(backend.scale_texts[1].y >= backend.scale_texts[0].y + backend.scale_texts[0].half_h * 2.0f - 0.01f);
}

TEST_CASE("ui_piece: Draw pad and Stroke Evidence in a frozen view send nothing and show the stored result") {
    const auto root = std::filesystem::path(CALIPER_TEST_SOURCE_ROOT) / "examples/mnist/pieces";
    const char* kReadOnly = "Read-only view: model evaluation is unavailable.";
    auto has_text = [](const RecordingBackend& backend, std::string_view needle) {
        return std::any_of(backend.calls.begin(), backend.calls.end(), [&](const auto& call) {
            return call.label.find(needle) != std::string::npos;
        });
    };
    // The pad.
    {
        caliper_ui::UiVm vm;
        REQUIRE_MESSAGE(vm.load(read_text_file(root / "digit_draw_pad/4/ui.luau")), vm.diagnostic().message);
        struct PadBackend final : RecordingBackend {
            std::vector<std::string> labels;
            bool click_clear = false;
            bool button(std::string_view label, float, float) override { return click_clear && label == "Clear"; }
            void progress_bar(float, std::optional<std::string_view> text) override {
                if (text) labels.emplace_back(*text);
            }
            void canvas_text(float, float, std::string_view t, std::uint32_t, bool) override { labels.emplace_back(t); }
        } backend;
        caliper_ui::UiFrameInput input;
        input.width = 480;
        input.height = 620;
        input.step = 12;
        input.can_evaluate = false;
        auto frame = [&]() {
            backend.labels.clear();
            backend.calls.clear();
            ++input.frame;
            auto out = vm.frame(input, backend);
            REQUIRE_MESSAGE(out.ok(), out.error.message);
            for (const auto& write : out.state_writes) input.states[write.id] = write.value;
            return out;
        };
        auto shows = [&](std::string_view text) {
            return std::any_of(backend.labels.begin(), backend.labels.end(),
                               [&](const std::string& label) { return label.find(text) != std::string::npos; });
        };
        // No stored result: the line, no waiting text, and a stamp or Clear sends nothing.
        input.states["stamp_digit"] = 3;
        backend.click_clear = true;
        auto out = frame();
        backend.click_clear = false;
        CHECK(out.commands.empty());
        CHECK(has_text(backend, kReadOnly));
        CHECK_FALSE(shows("Awaiting eval"));
        CHECK_FALSE(shows("Waiting for probabilities"));
        CHECK(input.states.count("draw_evaluation") == 0);
        // A stored result: its prediction shows with the note, and still nothing is sent.
        std::vector<double> stored(795, 0.0);
        stored[0] = 12;
        stored[785 + 3] = 0.75;
        stored[785 + 4] = 0.25;
        input.tensors["eval_result"] = {{1, 795}, "f32", stored, false, 1};
        out = frame();
        CHECK(out.commands.empty());
        CHECK(shows("75.0%"));
        CHECK(has_text(backend, kReadOnly));
        CHECK(input.states.count("draw_evaluation") == 0);
    }
    // Frozen layer panels show the read-only notice without waiting text.
    for (const auto* piece : {"conv_layer_maps/2/ui.luau", "pool_and_channel_detail/2/ui.luau", "dense_layer_response/2/ui.luau"}) {
        caliper_ui::UiVm vm;
        REQUIRE_MESSAGE(vm.load(read_text_file(root / piece)), vm.diagnostic().message);
        RecordingBackend backend;
        caliper_ui::UiFrameInput input;
        input.width = 900;
        input.height = 620;
        input.can_evaluate = false;
        auto out = vm.frame(input, backend);
        REQUIRE_MESSAGE(out.ok(), out.error.message);
        CHECK(has_text(backend, kReadOnly));
        CHECK_FALSE(has_text(backend, "waiting"));
    }
    // Stroke Evidence.
    {
        caliper_ui::UiVm vm;
        REQUIRE_MESSAGE(vm.load(read_text_file(root / "stroke_evidence/1/ui.luau")), vm.diagnostic().message);
        struct EvBackend final : RecordingBackend {
            std::vector<std::string> labels;
            void canvas_text(float, float, std::string_view t, std::uint32_t, bool) override { labels.emplace_back(t); }
        } backend;
        caliper_ui::UiFrameInput input;
        input.width = 480;
        input.height = 620;
        input.can_evaluate = false;
        std::vector<double> row(795, 0.0);
        row[0] = 12;
        input.tensors["eval_result"] = {{1, 795}, "f32", row, false, 1};
        input.states["draw_evaluation"] = "";
        auto frame = [&]() {
            backend.labels.clear();
            ++input.frame;
            auto out = vm.frame(input, backend);
            REQUIRE_MESSAGE(out.ok(), out.error.message);
            return out;
        };
        auto shows = [&](std::string_view text) {
            return std::any_of(backend.labels.begin(), backend.labels.end(),
                               [&](const std::string& label) { return label.find(text) != std::string::npos; });
        };
        // No stored reply: the line where the map would be, no request, no waiting text.
        CHECK(frame().commands.empty());
        CHECK(shows("Read-only view:")); // the note wraps to the width of the map
        CHECK_FALSE(shows("Waiting for evidence"));
        CHECK_FALSE(shows("Draw a digit"));
        // A stored reply shows as it is, without the pad counting any input, and never as Updating.
        caliper_ui::UiCommandCall stored;
        stored.args = {{"tag", 5}, {"expand", {{"occlude", {{"size", 6}}}}}};
        input.tensors["eval_reply"] = scores_reply_for(stored, 12, 3, 2);
        const std::string source_id(32, 'a');
        set_evaluation_id(input, "eval_result", source_id);
        set_evaluation_id(input, "eval_reply", std::string(32, 'b'), source_id);
        CHECK(frame().commands.empty());
        CHECK(shows("Step 12"));
        CHECK_FALSE(shows("Updating"));
    }
}

TEST_CASE("ui_piece: digit_draw_pad@5 streams replies during continuous drag and keeps result across Stamp") {
    const auto path = std::filesystem::path(CALIPER_TEST_SOURCE_ROOT)
        / "examples/mnist/pieces/digit_draw_pad/5/ui.luau";
    caliper_ui::UiVm vm;
    REQUIRE_MESSAGE(vm.load(read_text_file(path)), vm.diagnostic().message);

    struct LivePadBackend final : RecordingBackend {
        std::string active_canvas;
        caliper_ui::UiCanvasInput pad_input;
        std::vector<std::string> labels;
        bool loading = false;
        bool bars_drawn = false;
        bool click_clear = false;

        caliper_ui::UiCanvasInput canvas_begin(std::string_view id, float, float) override {
            active_canvas = std::string(id);
            if (id == "probs_bars") bars_drawn = true;
            return active_canvas == "digit_pad" ? pad_input : caliper_ui::UiCanvasInput{};
        }

        caliper_ui::UiCanvasInput canvas_input() const override {
            return active_canvas == "digit_pad" ? pad_input : caliper_ui::UiCanvasInput{};
        }

        caliper_ui::UiCanvasLocalPointer canvas_local_pointer() const override {
            caliper_ui::UiCanvasLocalPointer lp;
            if (active_canvas == "digit_pad") {
                lp.hovered = pad_input.hovered;
                lp.active = pad_input.active;
                lp.x = pad_input.x;
                lp.y = pad_input.y;
                lp.dx = pad_input.dx;
                lp.dy = pad_input.dy;
            }
            return lp;
        }

        bool button(std::string_view label, float, float) override { return click_clear && label == "Clear"; }
        void progress_bar(float, std::optional<std::string_view>) override { loading = true; }
        void canvas_text(float, float, std::string_view text, std::uint32_t, bool) override {
            labels.emplace_back(text);
        }
    } backend;

    caliper_ui::UiFrameInput input;
    input.width = 480;
    input.height = 620;
    input.step = 12;
    input.cursor.live = true;
    input.cursor.latest = 12;

    auto frame = [&]() {
        backend.loading = false;
        backend.bars_drawn = false;
        backend.labels.clear();
        ++input.frame;
        auto out = vm.frame(input, backend);
        REQUIRE_MESSAGE(out.ok(), out.error.message);
        for (const auto& write : out.state_writes) input.states[write.id] = write.value;
        return out;
    };
    auto displays = [&](std::string_view text) {
        return std::any_of(backend.labels.begin(), backend.labels.end(), [&](const std::string& label) {
            return label.find(text) != std::string::npos;
        });
    };

    // Frame 1: press on the pad and dispatch request 1.
    backend.pad_input = {};
    backend.pad_input.hovered = true;
    backend.pad_input.active = true;
    backend.pad_input.x = 50.0f;
    backend.pad_input.y = 50.0f;
    backend.pad_input.down.left = true;
    backend.pad_input.pressed.left = true;
    auto req1 = frame();
    REQUIRE(req1.commands.size() == 1);
    const std::string req1_id = req1.commands.front().evaluation_id;

    // Frame 2: pen moves while request 1 is still in flight; strictly one request stays in flight.
    backend.pad_input.pressed.left = false;
    backend.pad_input.x = 90.0f;
    backend.pad_input.y = 50.0f;
    backend.pad_input.dx = 40.0f;
    backend.pad_input.dy = 0.0f;
    CHECK(frame().commands.empty());

    // Frame 3: pen keeps moving (queued == true) on the exact frame reply 1 arrives.
    // digit_draw_pad@5 accepts reply 1 immediately and dispatches request 2 with the newest ink in the same frame.
    backend.pad_input.x = 130.0f;
    backend.pad_input.y = 50.0f;
    backend.pad_input.dx = 40.0f;
    backend.pad_input.dy = 0.0f;
    input.tensors["eval_result"] = mnist_classification_reply(req1, 12, 1, 0.68, 1);
    set_evaluation_id(input, "eval_result", req1);
    auto req2 = frame();
    REQUIRE(req2.commands.size() == 1);
    const std::string req2_id = req2.commands.front().evaluation_id;
    CHECK(req2_id != req1_id);
    CHECK(input.states.at("draw_evaluation") == req1_id);
    CHECK(input.states.at("draw_updating") == true);
    CHECK_FALSE(backend.loading);
    CHECK(backend.bars_drawn);
    CHECK(displays("68.0%"));
    CHECK(displays("Updating"));

    // Frame 4: pen continues diagonal leg while request 2 is in flight; request 1 remains visible without blanking.
    backend.pad_input.x = 110.0f;
    backend.pad_input.y = 95.0f;
    backend.pad_input.dx = -20.0f;
    backend.pad_input.dy = 45.0f;
    CHECK(frame().commands.empty());
    CHECK(input.states.at("draw_evaluation") == req1_id);
    CHECK(displays("68.0%"));
    CHECK(displays("Updating"));

    // Frame 5: pen keeps moving as reply 2 arrives; banner, bars, and draw_evaluation advance and request 3 launches.
    backend.pad_input.x = 90.0f;
    backend.pad_input.y = 140.0f;
    backend.pad_input.dx = -20.0f;
    backend.pad_input.dy = 45.0f;
    input.tensors["eval_result"] = mnist_classification_reply(req2, 12, 7, 0.81, 2);
    set_evaluation_id(input, "eval_result", req2);
    auto req3 = frame();
    REQUIRE(req3.commands.size() == 1);
    const std::string req3_id = req3.commands.front().evaluation_id;
    CHECK(input.states.at("draw_evaluation") == req2_id);
    CHECK(input.states.at("draw_updating") == true);
    CHECK(displays("81.0%"));
    CHECK(displays("Updating"));

    // Frame 6: pen lifts and reply 3 lands; Updating clears cleanly.
    backend.pad_input.down.left = false;
    backend.pad_input.released.left = true;
    backend.pad_input.dx = 0.0f;
    backend.pad_input.dy = 0.0f;
    input.tensors["eval_result"] = mnist_classification_reply(req3, 12, 7, 0.94, 3);
    set_evaluation_id(input, "eval_result", req3);
    CHECK(frame().commands.empty());
    CHECK(input.states.at("draw_evaluation") == req3_id);
    CHECK(input.states.at("draw_updating") == false);
    CHECK(displays("94.0%"));
    CHECK_FALSE(displays("Updating"));
    backend.pad_input = {};
    CHECK(frame().commands.empty()); // Complete the release before the next press.

    // Start a fresh dab (request 4 in flight), then trigger Stamp 5 before reply 4 returns.
    // Stamp keeps req3 visible with Updating, rejects stale reply 4 via input_epoch, and dispatches Stamp 5.
    backend.pad_input.hovered = true;
    backend.pad_input.active = true;
    backend.pad_input.x = 40.0f;
    backend.pad_input.y = 110.0f;
    backend.pad_input.down.left = true;
    backend.pad_input.pressed.left = true;
    auto req4 = frame();
    REQUIRE(req4.commands.size() == 1);
    backend.pad_input = {};

    input.states["stamp_digit"] = 5;
    CHECK(frame().commands.empty()); // strictly one request in flight until req4 returns
    CHECK_FALSE(backend.loading);
    CHECK(backend.bars_drawn);
    CHECK(input.states.at("draw_evaluation") == req3_id);
    CHECK(input.states.at("draw_updating") == true);
    CHECK(displays("94.0%"));
    CHECK(displays("Updating"));

    // Pre-stamp reply 4 lands: rejected because pending_epoch != input_epoch; Stamp 5 dispatches in the same frame.
    input.tensors["eval_result"] = mnist_classification_reply(req4, 12, 2, 0.73, 4);
    set_evaluation_id(input, "eval_result", req4);
    auto stamp_req = frame();
    REQUIRE(stamp_req.commands.size() == 1);
    const std::string stamp_id = stamp_req.commands.front().evaluation_id;
    CHECK(input.states.at("draw_evaluation") == req3_id);
    CHECK_FALSE(displays("73.0%"));
    CHECK(displays("94.0%"));
    CHECK(displays("Updating"));

    // Stamp 5 reply lands and swaps cleanly.
    input.tensors["eval_result"] = mnist_classification_reply(stamp_req, 12, 5, 0.91, 5);
    set_evaluation_id(input, "eval_result", stamp_req);
    CHECK(frame().commands.empty());
    CHECK(input.states.at("draw_evaluation") == stamp_id);
    CHECK(input.states.at("draw_updating") == false);
    CHECK(displays("91.0%"));
    CHECK_FALSE(displays("Updating"));

    // Idle Stamp 3 dispatches in the same frame while keeping 91.0% visible with Updating (no blanking).
    input.states["stamp_digit"] = 3;
    auto stamp3_req = frame();
    REQUIRE(stamp3_req.commands.size() == 1);
    CHECK_FALSE(backend.loading);
    CHECK(backend.bars_drawn);
    CHECK(input.states.at("draw_evaluation") == stamp_id);
    CHECK(input.states.at("draw_updating") == true);
    CHECK(displays("91.0%"));
    CHECK(displays("Updating"));

    // Clear resets immediately in the same frame and rejects the stale in-flight stamp3 reply.
    backend.click_clear = true;
    CHECK(frame().commands.empty());
    backend.click_clear = false;
    CHECK(input.states.at("draw_evaluation") == "");
    CHECK(input.states.at("draw_updating") == false);
    CHECK_FALSE(displays("91.0%"));
    CHECK(displays("Awaiting eval"));

    input.tensors["eval_result"] = mnist_classification_reply(stamp3_req, 12, 3, 0.89, 6);
    set_evaluation_id(input, "eval_result", stamp3_req);
    CHECK(frame().commands.empty());
    CHECK(input.states.at("draw_evaluation") == "");
    CHECK_FALSE(displays("89.0%"));
}

TEST_CASE("ui_piece: paired stroke evaluation waits for matching occlusion and queues size changes") {
    const auto root = std::filesystem::path(CALIPER_TEST_SOURCE_ROOT) / "examples/mnist/pieces";
    caliper_ui::UiVm pad;
    REQUIRE_MESSAGE(pad.load(read_text_file(root / "digit_draw_pad/6/ui.luau")), pad.diagnostic().message);
    RecordingBackend backend;
    caliper_ui::UiFrameInput in;
    in.width = 480;
    in.height = 620;
    in.cursor.live = true;
    in.states["square_size"] = 6;
    in.states["stamp_digit"] = 3;
    in.states["draw_barrier_enabled"] = true;
    in.props["visible_ui_pieces"] = {{"conv_layers", "conv_layer_maps@3"},
                                     {"pool_inspector", "pool_and_channel_detail@3"},
                                     {"dense_layers", "dense_layer_response@3"},
                                     {"evidence", "stroke_evidence@3"}};
    auto frame = [&]() {
        ++in.frame;
        auto out = pad.frame(in, backend);
        REQUIRE_MESSAGE(out.ok(), out.error.message);
        for (const auto& write : out.state_writes) in.states[write.id] = write.value;
        return out;
    };
    auto first = frame();
    REQUIRE(first.commands.size() == 1);
    CHECK(first.commands.front().args.at("expand").at("occlude").at("size") == 6);
    CHECK_FALSE(first.commands.front().args.contains("tag"));
    in.tensors["eval_result"] = mnist_classification_reply(first, 12, 3, 0.9, 1);
    set_evaluation_id(in, "eval_result", first);
    CHECK(frame().commands.empty());
    CHECK(in.states.value("draw_evaluation", "") == "");
    in.tensors["eval_reply"] = occlusion_reply(6, 0, 12, 3, 1);
    set_evaluation_id(in, "eval_reply", std::string(32, 'f'));
    CHECK(frame().commands.empty());
    CHECK(in.states.value("draw_evaluation", "") == "");
    const auto current_ink = in.tensors.at("eval_result");
    in.cursor.live = false;
    in.states["square_size"] = 3;
    std::fill_n(in.tensors.at("eval_result").values.begin() + 1, 784, 0.5);
    CHECK(frame().commands.empty());
    in.cursor.live = true;
    in.tensors["eval_result"] = current_ink;
    set_evaluation_id(in, "eval_reply", first);
    CHECK(frame().commands.empty());
    const auto& first_id = first.commands.front().evaluation_id;
    in.states["draw_presented_conv_layers"] = first_id;
    in.states["draw_presented_pool_inspector"] = first_id;
    in.states["draw_presented_dense_layers"] = first_id;
    CHECK(frame().commands.empty());
    in.states["draw_presented_evidence"] = first_id;
    auto second = frame();
    REQUIRE(second.commands.size() == 1);
    CHECK(second.commands.front().args.at("expand").at("occlude").at("size") == 3);
    CHECK(*first.commands.front().buffers.at("values") == *second.commands.front().buffers.at("values"));
    CHECK(in.states.value("draw_evaluation", "") == first.commands.front().evaluation_id);
    in.tensors["eval_result"] = mnist_classification_reply(second, 13, 3, 0.8, 2);
    set_evaluation_id(in, "eval_result", second);
    in.tensors["eval_reply"] = occlusion_reply(3, 0, 13, 3, 2);
    set_evaluation_id(in, "eval_reply", second);
    CHECK(frame().commands.empty());
    const auto& second_id = second.commands.front().evaluation_id;
    CHECK(in.states.value("draw_evaluation", "") == second_id);

    // A hidden or removed panel cannot hold the visible panels' next request.
    in.props["visible_ui_pieces"].erase("evidence");
    in.states["draw_presented_conv_layers"] = second_id;
    in.states["draw_presented_pool_inspector"] = second_id;
    in.states["draw_presented_dense_layers"] = second_id;
    in.states["square_size"] = 2;
    auto third = frame();
    REQUIRE(third.commands.size() == 1);
    CHECK(third.commands.front().args.at("expand").at("occlude").at("size") == 6);
}

TEST_CASE("ui_piece: paired pad waits for its reply or terminal refusal") {
    const auto path = std::filesystem::path(CALIPER_TEST_SOURCE_ROOT)
        / "examples/mnist/pieces/digit_draw_pad/6/ui.luau";
    caliper_ui::UiVm vm;
    REQUIRE_MESSAGE(vm.load(read_text_file(path)), vm.diagnostic().message);
    RecordingBackend backend;
    caliper_ui::UiFrameInput in;
    in.width = 480;
    in.height = 620;
    in.cursor.live = true;
    in.states["stamp_digit"] = 3;
    auto frame = [&]() {
        ++in.frame;
        auto out = vm.frame(in, backend);
        REQUIRE_MESSAGE(out.ok(), out.error.message);
        for (const auto& write : out.state_writes) in.states[write.id] = write.value;
        return out;
    };
    auto first = frame();
    REQUIRE(first.commands.size() == 1);
    in.states["stamp_digit"] = 5;
    in.dt = 2.0; // Exceeds the former one-second local retry.
    CHECK(frame().commands.empty());
    in.failed_evaluation = std::string(32, 'f');
    CHECK(frame().commands.empty());
    in.failed_evaluation = first.commands.front().evaluation_id;
    auto second = frame();
    REQUIRE(second.commands.size() == 1);
    CHECK(second.commands.front().evaluation_id != first.commands.front().evaluation_id);
    in.failed_evaluation = second.commands.front().evaluation_id;
    auto retry = frame();
    REQUIRE(retry.commands.size() == 1);
    CHECK(*retry.commands.front().buffers.at("values") == *second.commands.front().buffers.at("values"));
    CHECK(frame().commands.empty());
    in.failed_evaluation = retry.commands.front().evaluation_id;
    CHECK(frame().commands.empty());
    CHECK(frame().commands.empty());
}

TEST_CASE("ui_piece: paired stroke evidence only displays matching evaluation tensors") {
    const auto path = std::filesystem::path(CALIPER_TEST_SOURCE_ROOT)
        / "examples/mnist/pieces/stroke_evidence/3/ui.luau";
    caliper_ui::UiVm vm;
    REQUIRE_MESSAGE(vm.load(read_text_file(path)), vm.diagnostic().message);
    struct Backend final : RecordingBackend {
        std::vector<std::string> labels;
        void canvas_text(float, float, std::string_view t, std::uint32_t, bool) override { labels.emplace_back(t); }
    } backend;
    caliper_ui::UiFrameInput in;
    in.width = 480;
    in.height = 620;
    in.cursor.live = true;
    const std::string first(32, 'a'), second(32, 'b');
    caliper_ui::UiCommandCall req;
    req.args = {{"tag", 0}, {"expand", {{"occlude", {{"size", 6}}}}}};
    std::vector<double> row(795, 0.0);
    in.tensors["eval_result"] = {{1, 795}, "f32", row};
    in.tensors["eval_reply"] = scores_reply_for(req, 12, 3, 1);
    in.states["draw_evaluation"] = first;
    set_evaluation_id(in, "eval_result", first);
    set_evaluation_id(in, "eval_reply", first);
    auto frame = [&]() {
        backend.labels.clear();
        ++in.frame;
        auto out = vm.frame(in, backend);
        REQUIRE_MESSAGE(out.ok(), out.error.message);
        CHECK(out.commands.empty());
    };
    auto shows = [&](std::string_view text) {
        return std::any_of(backend.labels.begin(), backend.labels.end(),
                           [&](const std::string& label) { return label.find(text) != std::string::npos; });
    };
    frame();
    CHECK(shows("Step 12"));
    in.states["draw_evaluation"] = second;
    set_evaluation_id(in, "eval_result", second);
    frame();
    CHECK(shows("Step 12"));
    in.tensors["eval_reply"] = scores_reply_for(req, 13, 4, 2);
    set_evaluation_id(in, "eval_reply", second);
    frame();
    CHECK(shows("Step 13"));
    in.states["draw_evaluation"] = "";
    frame();
    CHECK(shows("Draw a digit"));

    // The old scores lane only supplies a retained view whose parent matches the ink.
    in.cursor.live = false;
    in.tensors.erase("eval_reply");
    set_evaluation_id(in, "eval_reply", "");
    in.tensors["eval_reply_legacy"] = scores_reply_for(req, 14, 4, 3);
    set_evaluation_id(in, "eval_reply_legacy", std::string(32, 'c'), first);
    frame();
    CHECK_FALSE(shows("Step 14"));
    set_evaluation_id(in, "eval_reply_legacy", std::string(32, 'c'), second);
    frame();
    CHECK(shows("Step 14"));
}

TEST_CASE("ui_piece: stroke_evidence@2 accepts replies during moving strokes and keeps map across square changes") {
    const auto path = std::filesystem::path(CALIPER_TEST_SOURCE_ROOT)
        / "examples/mnist/pieces/stroke_evidence/2/ui.luau";
    caliper_ui::UiVm vm;
    REQUIRE_MESSAGE(vm.load(read_text_file(path)), vm.diagnostic().message);

    struct LiveEvidenceBackend final : RecordingBackend {
        std::vector<std::string> labels;
        std::vector<int> image_sides;
        int square_choice = 4; // 6 px
        bool fire_square_change = false;

        std::pair<int, bool> segmented(std::string_view label, int current, const std::vector<std::string>&) override {
            if (label == "Square" && fire_square_change) {
                fire_square_change = false;
                return {square_choice, true};
            }
            return {current, false};
        }

        void canvas_text(float, float, std::string_view t, std::uint32_t, bool) override { labels.emplace_back(t); }
        void canvas_image(float, float, float, float, int w, int h, const std::uint32_t*, bool) override {
            if (w == h) image_sides.push_back(w);
        }
    } backend;

    caliper_ui::UiFrameInput input;
    input.width = 480;
    input.height = 620;
    input.cursor.live = true;
    input.cursor.latest = 12;

    auto frame = [&]() {
        backend.labels.clear();
        backend.image_sides.clear();
        ++input.frame;
        auto out = vm.frame(input, backend);
        REQUIRE_MESSAGE(out.ok(), out.error.message);
        for (const auto& write : out.state_writes) input.states[write.id] = write.value;
        return out;
    };
    auto shows = [&](std::string_view text) {
        return std::any_of(backend.labels.begin(), backend.labels.end(),
                           [&](const std::string& label) { return label.find(text) != std::string::npos; });
    };

    std::vector<double> row(795, 0.0);
    for (int i = 1; i <= 784; ++i) row[i] = (i % 7) * 0.1 - 0.1307;
    row[0] = 12;
    const std::string full1(32, 'a');
    const std::string full2(32, 'b');
    const std::string full3(32, 'c');

    // Empty state before first draw.
    input.states["draw_evaluation"] = "";
    input.states["draw_updating"] = false;
    CHECK(frame().commands.empty());
    CHECK(shows("Draw a digit"));

    // First accepted stroke evaluation dispatches ev1; first load shows Waiting for evidence.
    input.states["draw_evaluation"] = full1;
    input.states["draw_updating"] = true;
    input.tensors["eval_result"] = {{1, 795}, "f32", row, false, 1};
    set_evaluation_id(input, "eval_result", full1);
    auto ev1 = frame();
    REQUIRE(ev1.commands.size() == 1);
    CHECK(ev1.commands.front().parent_evaluation == full1);
    CHECK(ev1.commands.front().args.at("expand").at("occlude").at("size") == 6);
    CHECK(shows("Waiting for evidence"));

    // While ev1 is in flight, draw_evaluation advances to full2 (the exact continuous-drawing race).
    input.states["draw_evaluation"] = full2;
    set_evaluation_id(input, "eval_result", full2);
    CHECK(frame().commands.empty());

    // ev1 (parent full1) lands while draw_evaluation is already full2:
    // stroke_evidence@2 accepts ev1, draws its 23x23 map with Updating, and dispatches ev2 for full2 in the same frame.
    input.tensors["eval_reply"] = scores_reply_for(ev1.commands.front(), 12, 7, 2);
    set_evaluation_id(input, "eval_reply", ev1);
    auto ev2 = frame();
    REQUIRE(ev2.commands.size() == 1);
    CHECK(ev2.commands.front().parent_evaluation == full2);
    CHECK(shows("Step 12"));
    CHECK(shows("Updating"));
    CHECK_FALSE(shows("Waiting for evidence"));
    CHECK(std::count(backend.image_sides.begin(), backend.image_sides.end(), 23) >= 1);

    // draw_evaluation advances again to full3 while ev2 is in flight: ev1 stays visible without blanking.
    input.states["draw_evaluation"] = full3;
    set_evaluation_id(input, "eval_result", full3);
    CHECK(frame().commands.empty());
    CHECK(shows("Step 12"));
    CHECK(shows("Updating"));
    CHECK_FALSE(shows("Waiting for evidence"));

    // ev2 (parent full2, Step 13) lands while draw_evaluation is full3: map updates to Step 13 and ev3 dispatches.
    input.tensors["eval_reply"] = scores_reply_for(ev2.commands.front(), 13, 7, 3);
    set_evaluation_id(input, "eval_reply", ev2);
    auto ev3 = frame();
    REQUIRE(ev3.commands.size() == 1);
    CHECK(ev3.commands.front().parent_evaluation == full3);
    CHECK(shows("Step 13"));
    CHECK(shows("Updating"));

    // Pen stops and ev3 lands: Step 14 shows and Updating clears.
    input.states["draw_updating"] = false;
    input.tensors["eval_reply"] = scores_reply_for(ev3.commands.front(), 14, 7, 4);
    set_evaluation_id(input, "eval_reply", ev3);
    CHECK(frame().commands.empty());
    CHECK(shows("Step 14"));
    CHECK_FALSE(shows("Updating"));

    // Changing Square size to 3 px keeps Step 14 visible with Updating and dispatches 3 px in the same frame.
    backend.square_choice = 2; // 3 px
    backend.fire_square_change = true;
    auto ev_3px = frame();
    REQUIRE(ev_3px.commands.size() == 1);
    CHECK(input.states.at("square_size") == 3);
    CHECK(ev_3px.commands.front().args.at("expand").at("occlude").at("size") == 3);
    CHECK(shows("Step 14"));
    CHECK(shows("Updating"));
    CHECK_FALSE(shows("Waiting for evidence"));

    // 3 px reply arrives: swaps to 26x26 map and clears Updating.
    input.tensors["eval_reply"] = scores_reply_for(ev_3px.commands.front(), 15, 7, 5);
    set_evaluation_id(input, "eval_reply", ev_3px);
    CHECK(frame().commands.empty());
    CHECK(shows("Step 15"));
    CHECK_FALSE(shows("Updating"));
    CHECK(std::count(backend.image_sides.begin(), backend.image_sides.end(), 26) >= 1);

    // Run change clears any prior run's map even before draw_evaluation empties.
    input.run = "run-2";
    const std::string full_run2(32, 'd');
    input.states["draw_evaluation"] = full_run2;
    set_evaluation_id(input, "eval_result", full_run2);
    auto ev_run2 = frame();
    REQUIRE(ev_run2.commands.size() == 1);
    CHECK_FALSE(shows("Step 15"));
    CHECK(shows("Waiting for evidence"));

    // Clear resets immediately to Draw a digit.
    input.states["draw_evaluation"] = "";
    CHECK(frame().commands.empty());
    CHECK_FALSE(shows("Step 15"));
    CHECK(shows("Draw a digit"));
}

TEST_CASE("ui_piece: MNIST occlusion map labels its range and recolors the same scores") {
    const auto path = std::filesystem::path(CALIPER_TEST_SOURCE_ROOT)
        / "examples/mnist/pieces/mnist_transform_probe/5/ui.luau";
    caliper_ui::UiVm vm;
    REQUIRE_MESSAGE(vm.load(read_text_file(path)), vm.diagnostic().message);

    struct MapBackend final : RecordingBackend {
        std::vector<std::string> labels;
        std::vector<std::uint32_t> colors;
        int palette = 1;
        int map_mode = 1;

        std::pair<int, bool> combo(std::string_view label, int current, const std::vector<std::string>&) override {
            if (label == "Colormap") return {palette, palette != current};
            return {current, false};
        }

        std::pair<int, bool> segmented(std::string_view label, int current, const std::vector<std::string>&) override {
            if (label == "Map") return {map_mode, map_mode != current};
            return {current, false};
        }

        void canvas_text(float, float, std::string_view text, std::uint32_t, bool) override {
            labels.emplace_back(text);
        }

        void canvas_image(float, float, float, float, int w, int h, const std::uint32_t* rgba, bool) override {
            if (w != 28 || h != 28) colors.assign(rgba, rgba + w * h);
        }
    } backend;

    caliper_ui::UiFrameInput input;
    input.width = 640;
    input.height = 600;
    input.step = 12;
    input.cursor.step = input.cursor.latest = 12;
    input.states = {{"cover_index", 3}};
    for (int page = 0; page < 8; ++page)
        input.tensors["images_" + std::to_string(page)] = {{64, 784}, "f32", std::vector<double>(64 * 784, 0.25)};
    input.tensors["labels"] = {{1}, "f32", {7}};

    auto frame = [&]() {
        backend.labels.clear();
        backend.colors.clear();
        ++input.frame;
        auto out = vm.frame(input, backend);
        REQUIRE_MESSAGE(out.ok(), out.error.message);
        for (const auto& write : out.state_writes) input.states[write.id] = write.value;
        return out;
    };
    auto displays = [&](std::string_view label) {
        return std::any_of(backend.labels.begin(), backend.labels.end(), [&](const auto& entry) { return entry == label; });
    };
    auto color_at = [](std::string_view name, double position) {
        std::uint32_t color = 0;
        REQUIRE(caliper_ui::evaluate_ui_colormap(name, position, &color));
        return color;
    };
    auto request = frame();
    std::uint64_t generation = 0;
    constexpr int positions = 23 * 23;
    for (int sent = 0; sent < positions;) {
        REQUIRE(request.commands.size() == 1);
        const auto& bytes = *request.commands[0].buffers.at("values");
        const std::size_t rows = bytes.size() / (784 * sizeof(float));
        REQUIRE(rows == static_cast<std::size_t>(std::min(32, positions - sent)));
        std::vector<double> values(rows * 795, 0.0);
        for (std::size_t row = 0; row < rows; ++row) {
            const std::size_t offset = row * 795;
            values[offset] = 12;
            for (std::size_t pixel = 0; pixel < 784; ++pixel) {
                float value;
                std::memcpy(&value, bytes.data() + (row * 784 + pixel) * sizeof(float), sizeof(float));
                values[offset + 1 + pixel] = value;
            }
            const double probability = (sent + row) % 2 == 0 ? 0.984375 : 0.98828125;
            values[offset + 785 + 7] = probability;
            values[offset + 785 + 8] = 1.0 - probability;
        }
        sent += static_cast<int>(rows);
        input.tensors["eval_result"] = {{static_cast<std::int64_t>(rows), 795}, "f32", std::move(values), false,
                                        ++generation};
        request = frame();
        if (sent < positions) CHECK(backend.colors.empty());
    }
    CHECK(input.states.at("completed") == positions);
    CHECK(displays("0.984375"));
    CHECK(displays("0.98828125"));
    REQUIRE(backend.colors.size() == positions);
    const auto viridis = backend.colors;
    const std::set<std::uint32_t> viridis_ends{color_at("viridis", 0.0), color_at("viridis", 1.0)};
    CHECK(std::set<std::uint32_t>(viridis.begin(), viridis.end()) == viridis_ends);

    backend.palette = 3;
    CHECK(frame().commands.empty());
    CHECK(backend.colors != viridis);
    CHECK(displays("0.984375"));
    CHECK(displays("0.98828125"));

    input.states["cover_index"] = 4;
    input.step = input.cursor.step = input.cursor.latest = 13;
    auto uniform = mnist_classification_reply(frame(), 13, 7, 0.875, generation + 1);
    CHECK(backend.colors.empty());
    CHECK_FALSE(displays("0.984375"));
    input.tensors["eval_result"] = std::move(uniform);
    frame();
    REQUIRE(backend.colors.size() == 1);
    CHECK(backend.colors.front() == color_at("magma", 0.5));
    CHECK(std::count(backend.labels.begin(), backend.labels.end(), "0.875") == 2);
    CHECK(input.states.at("score_step") == 13);

    backend.map_mode = 2;
    CHECK(frame().commands.empty());
    CHECK(displays("0"));
    CHECK(displays("2.5"));
    CHECK(displays("5"));
    CHECK(displays("7.5"));
    const auto top_class = backend.colors;
    REQUIRE(top_class.size() == 1);
    CHECK(top_class.front() == color_at("turbo", 7.0 / 9.0));
    backend.palette = 1;
    CHECK(frame().commands.empty());
    CHECK(backend.colors == top_class);
}

TEST_CASE("ui_piece: MNIST probe rejects an older model step after the cover scan restarts") {
    const auto path = std::filesystem::path(CALIPER_TEST_SOURCE_ROOT)
        / "examples/mnist/pieces/mnist_transform_probe/5/ui.luau";
    caliper_ui::UiVm vm;
    REQUIRE_MESSAGE(vm.load(read_text_file(path)), vm.diagnostic().message);
    HeadlessVectorBackend backend;
    caliper_ui::UiFrameInput input;
    input.width = 640;
    input.height = 600;
    // The 28-pixel cover has one position and replaces all input pixels with the mean.
    input.states = {{"probe_method", "occlusion"}, {"cover_index", 4}};
    for (int page = 0; page < 8; ++page)
        input.tensors["images_" + std::to_string(page)] =
            {{64, 784}, "f32", std::vector<double>(64 * 784, 0.25)};
    input.tensors["labels"] = {{1}, "f32", {7}};

    auto model_update = [&](std::int64_t step, std::uint64_t generation) {
        input.step = step;
        input.cursor.step = input.cursor.latest = step;
        input.cursor.has_history = true;
        input.tensors["loss"] = {{}, "f32", {0.5}, false, generation};
        input.series["loss"] = {{static_cast<double>(step - 1)}, {0.5}};
    };
    auto frame = [&]() {
        ++input.frame;
        auto out = vm.frame(input, backend);
        REQUIRE_MESSAGE(out.ok(), out.error.message);
        for (const auto& write : out.state_writes) input.states[write.id] = write.value;
        return out;
    };

    model_update(12, 41);
    input.tensors["eval_result"] = mnist_classification_reply(frame(), 12, 7, 0.75, 1);
    frame();
    REQUIRE(input.states.at("completed") == 1);

    model_update(13, 42);
    auto current = mnist_classification_reply(frame(), 13, 7, 0.875, 3);
    REQUIRE(input.states.at("completed") == 0);

    auto& older = input.tensors.at("eval_result");
    REQUIRE(std::equal(older.values.begin() + 1, older.values.begin() + 785, current.values.begin() + 1));
    // A later publication can carry the same cover input from the previous step.
    older.generation = 2;
    frame();
    CHECK(input.states.at("completed") == 0);
    CHECK(input.states.at("retained") == true);

    input.tensors["eval_result"] = std::move(current);
    frame();
    CHECK(input.states.at("completed") == 1);
    CHECK(input.states.at("score_step") == 13);
    CHECK(input.states.at("score_7").get<double>() == doctest::Approx(0.875));

    input.cursor.live = false;
    input.step = 400;
    input.cursor.step = input.cursor.latest = 400;
    input.series["loss"] = {{399, 400}, {0.5, 0.4}};
    auto final = mnist_classification_reply(frame(), 400, 7, 0.625, 51);
    CHECK(input.states.at("scan_step") == 400);
    input.tensors["eval_result"] = std::move(final);
    frame();
    CHECK(input.states.at("completed") == 1);
    CHECK(input.states.at("score_step") == 400);
}

TEST_CASE("ui_piece: the occlusion probe retains labels and rejects stale replies") {
    const auto path = std::filesystem::path(CALIPER_TEST_SOURCE_ROOT)
        / "examples/mnist/pieces/mnist_transform_probe/5/ui.luau";
    const std::string source = read_text_file(path);
    REQUIRE_FALSE(source.empty());
    const auto checked = caliper_ui::check_and_compile_ui_piece(source);
    REQUIRE_MESSAGE(checked.ok(), checked.diagnostic.message);
    // The shift scan has its own cases in test_probe_scan.cpp.
    for (const bool shift : {false}) {
        CAPTURE(shift);
        caliper_ui::UiVm vm;
        REQUIRE_MESSAGE(vm.load(source), vm.diagnostic().message);
        HeadlessVectorBackend backend;
        caliper_ui::UiFrameInput input;
        input.width = 640;
        input.height = 600;
        input.step = 12;
        input.states = {{"probe_method", shift ? "shift" : "occlusion"}, {"probe_digit", 0},
                        {"probe_x", shift ? 0 : 11}, {"probe_y", shift ? 0 : 11}, {"cover_index", 3}};
        std::vector<double> images(2 * 784, 0.0);
        // Distinct off-center impulses let the test identify integer translations without interpolation.
        images[9 * 28 + 8] = 1;
        images[784 + 18 * 28 + 17] = 0.75;
        for (int page = 0; page < 8; ++page)
            input.tensors["images_" + std::to_string(page)] =
                {{64, 784}, "f32", std::vector<double>(64 * 784, 0.0)};
        std::copy(images.begin(), images.end(), input.tensors["images_0"].values.begin());
        input.tensors["labels"] = {{2}, "f32", {7, 4}};
        auto frame = [&]() {
            ++input.frame;
            const auto out = vm.frame(input, backend);
            REQUIRE_MESSAGE(out.ok(), out.error.message);
            for (const auto& write : out.state_writes) input.states[write.id] = write.value;
            return out;
        };
        auto submit = frame();
        REQUIRE(submit.commands.size() == 1);
        REQUIRE(submit.commands[0].name == "run.eval");
        const auto& bytes = *submit.commands[0].buffers.at("values");
        const std::size_t n = bytes.size() / (784 * sizeof(float));
        REQUIRE(n == (shift ? 18 : 32));
        std::vector<double> normalized(n * 784);
        for (std::size_t i = 0; i < normalized.size(); ++i) {
            float value;
            std::memcpy(&value, bytes.data() + i * sizeof(float), sizeof(float));
            normalized[i] = value;
        }
        if (!shift) {
            CHECK(normalized[11 * 28 + 11] == 0.0);
            CHECK(normalized[16 * 28 + 16] == 0.0);
            CHECK(normalized[17 * 28 + 17] == doctest::Approx(-0.1307 / 0.3081));
        }
        std::vector<double> probabilities(n * 10, 0.0);
        for (std::size_t row = 0; row < n; ++row) {
            int brightest = 0;
            for (int i = 1; i < 784; ++i)
                if (normalized[row * 784 + i] > normalized[row * 784 + brightest]) brightest = i;
            const bool second_digit = brightest / 28 >= 17;
            const bool down_shift = brightest / 28 == 10 && brightest % 28 == 8;
            const int top = second_digit || down_shift ? 4 : 3;
            probabilities[row * 10 + top] = 0.8;
            probabilities[row * 10 + 7] = 0.2;
        }
        std::vector<double> paired(n * 795);
        for (std::size_t row = 0; row < n; ++row) {
            paired[row * 795] = 12;
            std::copy_n(normalized.begin() + row * 784, 784, paired.begin() + row * 795 + 1);
            std::copy_n(probabilities.begin() + row * 10, 10, paired.begin() + row * 795 + 785);
        }
        input.tensors["eval_result"] = {{static_cast<int64_t>(n), 795}, "f32", paired, false, 0};
        frame();
        CHECK(input.states["completed"] == 0); // Old versions cannot satisfy a new request.
        input.tensors["eval_result"].generation = 1;
        input.tensors["eval_result"].values[784] += 1;
        frame();
        CHECK(input.states["completed"] == 0); // Another control's input cannot become this probe's result.
        input.tensors["eval_result"].values = paired;
        frame();
        CHECK(input.states["completed"] == n);
        CHECK(input.states["true_class"] == 7); // The baseline prediction is deliberately wrong.
        CHECK(input.states["score_7"].get<double>() == doctest::Approx(0.2));
        if (shift) {
            CHECK(input.states["complete_digits"] == 2);
            CHECK(input.states["top1_change"].get<double>() == doctest::Approx(0.5));
            CHECK(input.states["consistency"].get<double>() == doctest::Approx(73.0 / 81.0));
        }
        input.states["probe_x"] = shift ? 1 : 0;
        frame();
        if (!shift) CHECK(input.states["retained"] == true);
        input.step = 13;
        frame();
        CHECK(input.states["completed"] == 0);
        CHECK(input.states["retained"] == true);
    }
}

TEST_CASE("ui_piece: Digit Occlusion v6 removes 28 px cover, supports live rectangular resize, preserves complete map during scan, and matches direct evaluation") {
    const auto probe_path = std::filesystem::path(CALIPER_TEST_SOURCE_ROOT)
        / "examples/mnist/pieces/mnist_transform_probe/6/ui.luau";
    const auto scores_path = std::filesystem::path(CALIPER_TEST_SOURCE_ROOT)
        / "examples/mnist/pieces/mnist_probe_scores/3/ui.luau";
    const std::string probe_source = read_text_file(probe_path);
    const std::string scores_source = read_text_file(scores_path);

    const auto checked_probe = caliper_ui::check_and_compile_ui_piece(probe_source);
    REQUIRE_MESSAGE(checked_probe.ok(), checked_probe.diagnostic.message);
    CHECK(checked_probe.lint.empty());
    const auto checked_scores = caliper_ui::check_and_compile_ui_piece(scores_source);
    REQUIRE_MESSAGE(checked_scores.ok(), checked_scores.diagnostic.message);
    CHECK(checked_scores.lint.empty());

    caliper_ui::UiVm vm;
    REQUIRE_MESSAGE(vm.load(probe_source), vm.diagnostic().message);

    struct AdjustableOcclusionBackend final : RecordingBackend {
        caliper_ui::VectorSurface surface;
        caliper_ui::UiCanvasInput next_input{};
        float last_canvas_w = 640.0f;
        float last_canvas_h = 520.0f;
        float digit_top = 0.0f;
        float digit_size = 0.0f;
        std::vector<std::string> labels;
        std::vector<std::string> cover_items;
        int last_cover_seg = 0;
        int override_cover_seg = 0;
        std::vector<std::uint32_t> colors;
        int map_w = 0;
        int map_h = 0;

        std::pair<float, float> avail_size() override { return {640.0f, 520.0f}; }

        caliper_ui::VectorPointerScreen make_ptr() const {
            caliper_ui::VectorPointerScreen p;
            p.hovered = next_input.hovered;
            p.active = next_input.active;
            p.screen_pos = ImVec2(next_input.x, next_input.y);
            p.screen_delta = ImVec2(next_input.dx, next_input.dy);
            p.screen_press_origin = ImVec2(next_input.origin_x, next_input.origin_y);
            p.down = next_input.down.left;
            p.pressed = next_input.pressed.left;
            p.released = next_input.released.left;
            p.clicked = next_input.clicked.left;
            p.double_clicked = next_input.double_clicked.left;
            p.hit_enabled = next_input.hovered || next_input.active;
            return p;
        }

        caliper_ui::UiCanvasInput canvas_begin(std::string_view, float w, float h) override {
            last_canvas_w = std::max(1.0f, w);
            last_canvas_h = std::max(1.0f, h);
            surface.begin(nullptr, ImVec2(0.0f, 0.0f), ImVec2(last_canvas_w, last_canvas_h),
                          ImVec2(0.0f, 0.0f), make_ptr());
            return next_input;
        }
        std::string canvas_finish() override { return surface.finish(); }
        void canvas_unwind() override { surface.unwind(); }
        std::string canvas_hit() const override { return surface.live_hit_id(); }
        caliper_ui::UiCanvasInput canvas_input() const override { return next_input; }
        bool canvas_push_transform(std::string*) override { return surface.push_transform(); }
        bool canvas_pop_transform(std::string*) override { return surface.pop_transform(); }
        void canvas_reset_transform() override { surface.reset_transform(); }
        bool canvas_translate(float dx, float dy, std::string*) override {
            surface.translate(dx, dy);
            return true;
        }
        bool canvas_scale(float sx, float sy, std::string*) override {
            surface.scale(sx, sy);
            return true;
        }
        std::pair<float, float> canvas_to_local(float sx, float sy) const override {
            const ImVec2 p = surface.to_local(sx, sy);
            return {p.x, p.y};
        }
        std::pair<float, float> canvas_to_screen(float lx, float ly) const override {
            const ImVec2 p = surface.to_screen(lx, ly);
            return {p.x, p.y};
        }
        caliper_ui::UiGesturePointer gesture_pointer() const override {
            caliper_ui::UiGesturePointer ptr;
            ptr.valid = true;
            ptr.hovered = next_input.hovered;
            ptr.surface_active = next_input.active;
            ptr.local_x = next_input.x;
            ptr.local_y = next_input.y;
            ptr.screen_x = next_input.x;
            ptr.screen_y = next_input.y;
            ptr.surface_w = last_canvas_w;
            ptr.surface_h = last_canvas_h;
            ptr.left_down = next_input.down.left;
            ptr.left_pressed = next_input.pressed.left;
            ptr.left_released = next_input.released.left;
            return ptr;
        }

        std::pair<int, bool> segmented(std::string_view label, int current,
                                       const std::vector<std::string>& items) override {
            if (label == "Cover") {
                cover_items = items;
                last_cover_seg = current;
                if (override_cover_seg > 0) {
                    const int pick = override_cover_seg;
                    override_cover_seg = 0;
                    return {pick, pick != current};
                }
            }
            return {current, false};
        }

        void canvas_text(float, float, std::string_view text, std::uint32_t, bool) override {
            labels.emplace_back(text);
        }

        void canvas_image(float, float y, float disp_w, float, int w, int h,
                          const std::uint32_t* rgba, bool) override {
            if (w == 28 && h == 28) {
                digit_top = y;
                digit_size = disp_w;
            } else {
                map_w = w;
                map_h = h;
                colors.assign(rgba, rgba + static_cast<std::size_t>(w) * static_cast<std::size_t>(h));
            }
        }
    } backend;

    // Non-uniform 28x28 digit so every (x, y) occlusion yields a distinct occluded input.
    std::vector<double> digit_pixels(784, 0.0);
    for (int row = 0; row < 28; ++row) {
        for (int col = 0; col < 28; ++col) {
            digit_pixels[static_cast<std::size_t>(row * 28 + col)] =
                static_cast<double>((row * 29 + col * 17 + 13) % 251) / 255.0;
        }
    }
    auto direct_eval = [](const float* norm784) {
        std::array<double, 10> logits{};
        double max_logit = -std::numeric_limits<double>::infinity();
        for (int c = 0; c < 10; ++c) {
            double acc = 0.0;
            for (int i = 0; i < 784; ++i) {
                acc += static_cast<double>(norm784[i]) *
                       std::cos(static_cast<double>((i + 1) * (c + 1)) * 0.037);
            }
            logits[static_cast<std::size_t>(c)] = acc / 64.0;
            max_logit = std::max(max_logit, logits[static_cast<std::size_t>(c)]);
        }
        std::array<double, 10> probs{};
        double sum = 0.0;
        for (int c = 0; c < 10; ++c) {
            probs[static_cast<std::size_t>(c)] = std::exp(logits[static_cast<std::size_t>(c)] - max_logit);
            sum += probs[static_cast<std::size_t>(c)];
        }
        for (double& p : probs) p /= sum;
        return probs;
    };
    auto direct_occlusion = [&](int cw, int ch, int x, int y) {
        std::array<float, 784> norm{};
        for (int row = 0; row < 28; ++row) {
            for (int col = 0; col < 28; ++col) {
                double v = digit_pixels[static_cast<std::size_t>(row * 28 + col)];
                if (col >= x && col < x + cw && row >= y && row < y + ch) v = 0.1307;
                norm[static_cast<std::size_t>(row * 28 + col)] = static_cast<float>((v - 0.1307) / 0.3081);
            }
        }
        return direct_eval(norm.data());
    };

    caliper_ui::UiFrameInput input;
    input.width = 640;
    input.height = 600;
    input.step = 12;
    input.cursor.step = input.cursor.latest = 12;
    input.states = {{"cover_index", 3}, {"cover_width", 6}, {"cover_height", 6}, {"probe_x", 11}, {"probe_y", 11}};
    for (int page = 0; page < 8; ++page) {
        std::vector<double> page_vals(64 * 784, 0.0);
        if (page == 0) std::copy(digit_pixels.begin(), digit_pixels.end(), page_vals.begin());
        input.tensors["images_" + std::to_string(page)] = {{64, 784}, "f32", std::move(page_vals)};
    }
    input.tensors["labels"] = {{1}, "f32", {7}};

    auto frame = [&]() {
        backend.labels.clear();
        backend.colors.clear();
        backend.map_w = 0;
        backend.map_h = 0;
        ++input.frame;
        auto out = vm.frame(input, backend);
        REQUIRE_MESSAGE(out.ok(), out.error.message);
        for (const auto& write : out.state_writes) input.states[write.id] = write.value;
        return out;
    };
    auto displays = [&](std::string_view label) {
        return std::any_of(backend.labels.begin(), backend.labels.end(),
                           [&](const auto& entry) { return entry == label; });
    };
    std::uint64_t generation = 0;
    auto answer_eval = [&](const caliper_ui::UiCommandCall& cmd) {
        REQUIRE(cmd.name == "run.eval");
        const auto& bytes = *cmd.buffers.at("values");
        const std::size_t rows = bytes.size() / (784 * sizeof(float));
        REQUIRE(rows > 0);
        std::vector<double> values(rows * 795, 0.0);
        std::array<float, 784> row_in{};
        for (std::size_t r = 0; r < rows; ++r) {
            const std::size_t off = r * 795;
            values[off] = 12.0;
            std::memcpy(row_in.data(), bytes.data() + r * 784 * sizeof(float), 784 * sizeof(float));
            for (std::size_t i = 0; i < 784; ++i) values[off + 1 + i] = static_cast<double>(row_in[i]);
            const auto probs = direct_eval(row_in.data());
            for (int c = 0; c < 10; ++c) values[off + 785 + static_cast<std::size_t>(c)] = probs[static_cast<std::size_t>(c)];
        }
        input.tensors["eval_result"] = {{static_cast<std::int64_t>(rows), 795}, "f32", std::move(values), false,
                                        ++generation};
        return static_cast<int>(rows);
    };

    // 1. Verify the 28 px cover is removed and complete the initial 6x6 (23x23 = 529) scan.
    auto req = frame();
    CHECK(backend.cover_items == std::vector<std::string>{"3 px: conv1", "5 px: conv2", "6 px: pool", "Free"});
    CHECK(std::find(backend.cover_items.begin(), backend.cover_items.end(), "28 px: dense") == backend.cover_items.end());
    CHECK(backend.last_cover_seg == 3);
    CHECK(backend.colors.empty());

    constexpr int initial_total = 23 * 23;
    for (int sent = 0; sent < initial_total;) {
        REQUIRE(req.commands.size() == 1);
        sent += answer_eval(req.commands[0]);
        req = frame();
        if (sent < initial_total) CHECK(backend.colors.empty());
    }
    CHECK(input.states.at("completed") == initial_total);
    REQUIRE(backend.map_w == 23);
    REQUIRE(backend.map_h == 23);
    REQUIRE(backend.colors.size() == initial_total);
    const auto initial_colors = backend.colors;
    const auto initial_labels = backend.labels;
    REQUIRE(backend.digit_size > 0.0f);

    // 2. Resize the cover from 6x6 to a 7x4 rectangle by dragging the bottom-right corner handle.
    const float cell = backend.digit_size / 28.0f;
    const float start_x = 17.0f * cell;
    const float start_y = backend.digit_top + 17.0f * cell;
    const float end_x = 18.0f * cell;
    const float end_y = backend.digit_top + 15.0f * cell;

    backend.next_input = {};
    backend.next_input.hovered = true;
    backend.next_input.active = true;
    backend.next_input.x = start_x;
    backend.next_input.y = start_y;
    backend.next_input.down.left = true;
    backend.next_input.pressed.left = true;
    frame();

    backend.next_input.x = end_x;
    backend.next_input.y = end_y;
    backend.next_input.pressed.left = false;
    backend.next_input.dragging = true;
    auto rect_req = frame();
    CHECK(input.states.at("cover_width") == 7);
    CHECK(input.states.at("cover_height") == 4);
    CHECK(input.states.at("cover_index") == 0);
    CHECK(input.states.at("completed") == 0);
    CHECK(backend.map_w == 23);
    CHECK(backend.map_h == 23);
    CHECK(backend.colors == initial_colors);
    CHECK(displays("0/550"));
    REQUIRE(rect_req.commands.size() == 1);

    backend.next_input.down.left = false;
    backend.next_input.dragging = false;
    backend.next_input.released.left = true;
    backend.next_input.active = false;
    auto release_out = frame();
    CHECK(release_out.commands.empty());
    CHECK(backend.last_cover_seg == 4);
    CHECK(backend.colors == initial_colors);
    backend.next_input = {};

    // 3. Drive all 22x25 = 550 positions of the 7x4 rectangular scan.
    constexpr int rect_w = 22;
    constexpr int rect_h = 25;
    constexpr int rect_total = rect_w * rect_h;
    const auto expected_cursor = direct_occlusion(7, 4, 11, 11);
    const int expected_cursor_case = 11 * rect_w + 11 + 1;

    caliper_ui::UiCommandCall pending_cmd = rect_req.commands[0];
    int rect_sent = 0;
    int batch_num = 0;
    while (rect_sent < rect_total) {
        ++batch_num;
        rect_sent += answer_eval(pending_cmd);
        auto out = frame();
        if (batch_num == 1) {
            // Single-position cursor probe updates immediately on batch 1.
            CHECK(input.states.at("retained") == false);
            CHECK(input.states.at("score_case") == expected_cursor_case);
            for (int c = 0; c < 10; ++c) {
                CHECK(input.states.at("score_" + std::to_string(c)).get<double>() ==
                      doctest::Approx(expected_cursor[static_cast<std::size_t>(c)]).epsilon(1e-6));
            }
        }
        if (rect_sent < rect_total) {
            // Previous complete 23x23 map remains on screen with zero blanking and no partial map.
            CHECK(backend.map_w == 23);
            CHECK(backend.map_h == 23);
            CHECK(backend.colors == initial_colors);
            CHECK(displays(std::to_string(rect_sent) + "/550"));
            // Range labels of the previous complete scan stay intact while the new scan computes.
            for (const auto& lbl : initial_labels) {
                if (lbl.rfind("0.", 0) == 0) CHECK(displays(lbl));
            }
            REQUIRE(out.commands.size() == 1);
            pending_cmd = out.commands[0];
        } else {
            // Final batch swaps the full 22x25 map in one frame and clears the progress indicator.
            CHECK(input.states.at("completed") == rect_total);
            CHECK(backend.map_w == rect_w);
            CHECK(backend.map_h == rect_h);
            REQUIRE(backend.colors.size() == rect_total);
            CHECK_FALSE(displays("550/550"));
            CHECK(out.commands.empty());
        }
    }

    // 4. Verify the full 22x25 rectangular map against direct evaluation at every position.
    std::vector<double> expected_true_p(rect_total, 0.0);
    double low = std::numeric_limits<double>::infinity();
    double high = -std::numeric_limits<double>::infinity();
    for (int y = 0; y < rect_h; ++y) {
        for (int x = 0; x < rect_w; ++x) {
            const auto probs = direct_occlusion(7, 4, x, y);
            const double p = probs[7];
            expected_true_p[static_cast<std::size_t>(y * rect_w + x)] = p;
            low = std::min(low, p);
            high = std::max(high, p);
        }
    }
    REQUIRE(high > low);
    for (int idx = 0; idx < rect_total; ++idx) {
        const double norm = (expected_true_p[static_cast<std::size_t>(idx)] - low) / (high - low);
        std::uint32_t expected_color = 0;
        REQUIRE(caliper_ui::evaluate_ui_colormap("viridis", norm, &expected_color));
        CHECK(backend.colors[static_cast<std::size_t>(idx)] == expected_color);
    }
    // Also verify published scores match direct evaluation for sampled cells across the rectangular grid.
    for (const auto [sx, sy] : {std::pair{0, 0}, std::pair{rect_w - 1, 0}, std::pair{0, rect_h - 1},
                                std::pair{rect_w - 1, rect_h - 1}, std::pair{13, 7}}) {
        input.states["probe_x"] = sx;
        input.states["probe_y"] = sy;
        CHECK(frame().commands.empty());
        const auto probs = direct_occlusion(7, 4, sx, sy);
        CHECK(input.states.at("retained") == false);
        CHECK(input.states.at("score_case") == sy * rect_w + sx + 1);
        for (int c = 0; c < 10; ++c) {
            CHECK(input.states.at("score_" + std::to_string(c)).get<double>() ==
                  doctest::Approx(probs[static_cast<std::size_t>(c)]).epsilon(1e-6));
        }
    }

    // 5. Verify 28x28 is clamped to 27x27, presets snap cleanly, and scores v3 shows W x H.
    input.states["cover_width"] = 28;
    input.states["cover_height"] = 28;
    frame();
    CHECK(input.states.at("cover_width") == 27);
    CHECK(input.states.at("cover_height") == 27);
    CHECK(input.states.at("cover_index") == 0);

    backend.override_cover_seg = 1;
    frame();
    CHECK(input.states.at("cover_width") == 3);
    CHECK(input.states.at("cover_height") == 3);
    CHECK(input.states.at("cover_index") == 1);

    input.states["cover_index"] = 2;
    frame();
    CHECK(input.states.at("cover_width") == 5);
    CHECK(input.states.at("cover_height") == 5);
    CHECK(input.states.at("cover_index") == 2);

    // Dragging the corner handle past the right edge of the 28x28 digit keeps the press-time anchor without multi-frame drift.
    input.states["probe_x"] = 11;
    input.states["probe_y"] = 11;
    frame();
    backend.next_input = {};
    backend.next_input.hovered = true;
    backend.next_input.active = true;
    backend.next_input.x = 16.0f * cell;
    backend.next_input.y = backend.digit_top + 16.0f * cell;
    backend.next_input.down.left = true;
    backend.next_input.pressed.left = true;
    frame();
    for (int hold = 0; hold < 4; ++hold) {
        backend.next_input.x = 30.0f * cell;
        backend.next_input.y = backend.digit_top + 18.0f * cell;
        backend.next_input.pressed.left = false;
        backend.next_input.dragging = true;
        frame();
        CHECK(input.states.at("probe_x") == 9);
        CHECK(input.states.at("probe_y") == 11);
        CHECK(input.states.at("cover_width") == 19);
        CHECK(input.states.at("cover_height") == 7);
    }
    backend.next_input.down.left = false;
    backend.next_input.dragging = false;
    backend.next_input.released.left = true;
    backend.next_input.active = false;
    frame();
    backend.next_input = {};

    // A tall 1x27 cover at the right edge (x = 27, y = 0) never captures pointer drags over response_map.
    input.states["cover_width"] = 1;
    input.states["cover_height"] = 27;
    input.states["probe_x"] = 27;
    input.states["probe_y"] = 0;
    frame();
    REQUIRE(input.states.at("probe_x") == 27);
    REQUIRE(input.states.at("probe_y") == 0);
    const float map_press_x = backend.digit_size + 24.0f;
    const float map_press_y = backend.digit_top + 13.5f * cell;
    backend.next_input.hovered = true;
    backend.next_input.active = true;
    backend.next_input.x = map_press_x;
    backend.next_input.y = map_press_y;
    backend.next_input.down.left = true;
    backend.next_input.pressed.left = true;
    frame();
    backend.next_input.x = map_press_x - 6.0f * cell;
    backend.next_input.y = map_press_y + 2.0f * cell;
    backend.next_input.pressed.left = false;
    backend.next_input.dragging = true;
    frame();
    CHECK(input.states.at("probe_x") == 27);
    CHECK(input.states.at("probe_y") == 0);
    backend.next_input = {};

    caliper_ui::UiVm scores_vm;
    REQUIRE_MESSAGE(scores_vm.load(scores_source), scores_vm.diagnostic().message);
    RecordingBackend scores_backend;
    caliper_ui::UiFrameInput scores_in;
    scores_in.width = 320;
    scores_in.height = 600;
    scores_in.states = {{"probe_method", "occlusion"}, {"probe_digit", 0}, {"true_class", 7},
                        {"probe_x", 11}, {"probe_y", 11}, {"cover_width", 7}, {"cover_height", 4}};
    REQUIRE_MESSAGE(scores_vm.frame(scores_in, scores_backend).ok(), "mnist_probe_scores v3 frame failed");
    auto scores_has = [&](std::string_view needle) {
        return std::any_of(scores_backend.calls.begin(), scores_backend.calls.end(),
                           [&](const RecordedCall& c) { return c.kind == "text" && c.label == needle; });
    };
    CHECK(scores_has("Cover 7 x 4 px  /  Origin (+11, +11)"));
    CHECK(scores_has("Window: 3, 5, 6 px or free W x H."));
}

TEST_CASE("ui_piece: Digit Occlusion v7 draws categorical predicted-class map without color bar and lists present classes") {
    const auto probe_path = std::filesystem::path(CALIPER_TEST_SOURCE_ROOT)
        / "examples/mnist/pieces/mnist_transform_probe/7/ui.luau";
    const std::string probe_source = read_text_file(probe_path);

    const auto checked_probe = caliper_ui::check_and_compile_ui_piece(probe_source);
    REQUIRE_MESSAGE(checked_probe.ok(), checked_probe.diagnostic.message);
    CHECK(checked_probe.lint.empty());

    caliper_ui::UiVm vm;
    REQUIRE_MESSAGE(vm.load(probe_source), vm.diagnostic().message);

    struct RectDraw {
        float x = 0.0f;
        float y = 0.0f;
        float w = 0.0f;
        float h = 0.0f;
        std::uint32_t color = 0;
    };
    struct LineDraw {
        float x1 = 0.0f;
        float y1 = 0.0f;
        float x2 = 0.0f;
        float y2 = 0.0f;
        std::uint32_t color = 0;
    };
    struct TextDraw {
        float x = 0.0f;
        float y = 0.0f;
        std::string text;
        std::uint32_t color = 0;
        caliper_ui::UiCanvasTextOptions opts{};
    };
    struct ImageDraw {
        float x = 0.0f;
        float y = 0.0f;
        float disp_w = 0.0f;
        float disp_h = 0.0f;
        int w = 0;
        int h = 0;
    };

    struct CategoricalBackend final : RecordingBackend {
        caliper_ui::VectorSurface surface;
        caliper_ui::UiCanvasInput next_input{};
        float avail_w = 640.0f;
        float avail_h = 520.0f;
        float last_canvas_w = 640.0f;
        float last_canvas_h = 520.0f;
        int override_map_seg = 0;
        std::vector<std::string> combo_labels;
        std::vector<std::string> tooltips;
        std::vector<RectDraw> filled_rects;
        std::vector<RectDraw> stroke_rects;
        std::vector<LineDraw> lines;
        std::vector<TextDraw> texts;
        std::vector<ImageDraw> images;

        void clear_frame() {
            combo_labels.clear();
            tooltips.clear();
            filled_rects.clear();
            stroke_rects.clear();
            lines.clear();
            texts.clear();
            images.clear();
        }

        std::pair<float, float> avail_size() override { return {avail_w, avail_h}; }

        caliper_ui::VectorPointerScreen make_ptr() const {
            caliper_ui::VectorPointerScreen p;
            p.hovered = next_input.hovered;
            p.active = next_input.active;
            p.screen_pos = ImVec2(next_input.x, next_input.y);
            p.screen_delta = ImVec2(next_input.dx, next_input.dy);
            p.screen_press_origin = ImVec2(next_input.origin_x, next_input.origin_y);
            p.down = next_input.down.left;
            p.pressed = next_input.pressed.left;
            p.released = next_input.released.left;
            p.clicked = next_input.clicked.left;
            p.double_clicked = next_input.double_clicked.left;
            p.hit_enabled = next_input.hovered || next_input.active;
            return p;
        }

        caliper_ui::UiCanvasInput canvas_begin(std::string_view, float w, float h) override {
            last_canvas_w = std::max(1.0f, w);
            last_canvas_h = std::max(1.0f, h);
            surface.begin(nullptr, ImVec2(0.0f, 0.0f), ImVec2(last_canvas_w, last_canvas_h),
                          ImVec2(0.0f, 0.0f), make_ptr());
            return next_input;
        }
        std::string canvas_finish() override { return surface.finish(); }
        void canvas_unwind() override { surface.unwind(); }
        std::string canvas_hit() const override { return surface.live_hit_id(); }
        caliper_ui::UiCanvasInput canvas_input() const override { return next_input; }
        bool canvas_push_transform(std::string*) override { return surface.push_transform(); }
        bool canvas_pop_transform(std::string*) override { return surface.pop_transform(); }
        void canvas_reset_transform() override { surface.reset_transform(); }
        bool canvas_translate(float dx, float dy, std::string*) override {
            surface.translate(dx, dy);
            return true;
        }
        bool canvas_scale(float sx, float sy, std::string*) override {
            surface.scale(sx, sy);
            return true;
        }
        std::pair<float, float> canvas_to_local(float sx, float sy) const override {
            const ImVec2 p = surface.to_local(sx, sy);
            return {p.x, p.y};
        }
        std::pair<float, float> canvas_to_screen(float lx, float ly) const override {
            const ImVec2 p = surface.to_screen(lx, ly);
            return {p.x, p.y};
        }
        caliper_ui::UiGesturePointer gesture_pointer() const override {
            caliper_ui::UiGesturePointer ptr;
            ptr.valid = true;
            ptr.hovered = next_input.hovered;
            ptr.surface_active = next_input.active;
            ptr.local_x = next_input.x;
            ptr.local_y = next_input.y;
            ptr.screen_x = next_input.x;
            ptr.screen_y = next_input.y;
            ptr.surface_w = last_canvas_w;
            ptr.surface_h = last_canvas_h;
            ptr.left_down = next_input.down.left;
            ptr.left_pressed = next_input.pressed.left;
            ptr.left_released = next_input.released.left;
            return ptr;
        }

        std::pair<int, bool> segmented(std::string_view label, int current,
                                       const std::vector<std::string>&) override {
            if (label == "Map" && override_map_seg > 0) {
                const int pick = override_map_seg;
                override_map_seg = 0;
                return {pick, pick != current};
            }
            return {current, false};
        }

        std::pair<int, bool> combo(std::string_view label, int current,
                                   const std::vector<std::string>& items) override {
            combo_labels.emplace_back(label);
            if (items.empty()) return {1, false};
            return {std::max(1, std::min(static_cast<int>(items.size()), current)), false};
        }

        void tooltip(std::string_view text) override { tooltips.emplace_back(text); }

        void canvas_rect_filled(float x, float y, float w, float h, std::uint32_t color) override {
            filled_rects.push_back({x, y, w, h, color});
        }
        void canvas_rect(float x, float y, float w, float h, std::uint32_t color, float) override {
            stroke_rects.push_back({x, y, w, h, color});
        }
        void canvas_line(float x1, float y1, float x2, float y2, std::uint32_t color, float) override {
            lines.push_back({x1, y1, x2, y2, color});
        }
        void canvas_text(float x, float y, std::string_view text, std::uint32_t color, bool mono) override {
            caliper_ui::UiCanvasTextOptions o{};
            o.mono = mono;
            texts.push_back({x, y, std::string(text), color, o});
        }
        bool canvas_text_ex(float x, float y, std::string_view text, std::uint32_t color,
                            const caliper_ui::UiCanvasTextOptions& opts, bool, std::string*) override {
            texts.push_back({x, y, std::string(text), color, opts});
            return true;
        }
        void canvas_image(float x, float y, float disp_w, float disp_h, int w, int h,
                          const std::uint32_t*, bool) override {
            images.push_back({x, y, disp_w, disp_h, w, h});
        }
    } backend;

    auto with_alpha = [](std::uint32_t color, std::uint32_t alpha) -> std::uint32_t {
        return (color & 0x00ffffffu) | ((alpha & 0xffu) << 24);
    };

    // Uniform 0.9 digit so the occluded cover (fill 0.1307 -> normalized 0.0) reveals exact (cx, cy).
    caliper_ui::UiFrameInput input;
    input.width = 640.0f;
    input.height = 520.0f;
    input.step = 12;
    input.cursor.step = input.cursor.latest = 12;
    // 24x24 cover yields a 5x5 = 25-cell grid that finishes in a single 32-row eval batch.
    input.states = {{"cover_index", 0}, {"cover_width", 24}, {"cover_height", 24}, {"probe_x", 0}, {"probe_y", 0}};
    for (int page = 0; page < 8; ++page) {
        std::vector<double> page_vals(64 * 784, 0.9);
        input.tensors["images_" + std::to_string(page)] = {{64, 784}, "f32", std::move(page_vals)};
    }
    input.tensors["labels"] = {{1}, "f32", {7}};

    auto frame = [&]() {
        backend.clear_frame();
        ++input.frame;
        auto out = vm.frame(input, backend);
        REQUIRE_MESSAGE(out.ok(), out.error.message);
        for (const auto& write : out.state_writes) input.states[write.id] = write.value;
        return out;
    };
    auto has_text = [&](std::string_view needle) {
        return std::any_of(backend.texts.begin(), backend.texts.end(),
                           [&](const TextDraw& t) { return t.text == needle; });
    };
    std::uint64_t generation = 0;
    auto answer_eval_with = [&](const caliper_ui::UiCommandCall& cmd, double step_num, auto&& probs_for_cell) {
        REQUIRE(cmd.name == "run.eval");
        const auto& bytes = *cmd.buffers.at("values");
        const std::size_t rows = bytes.size() / (784 * sizeof(float));
        REQUIRE(rows > 0);
        std::vector<double> values(rows * 795, 0.0);
        std::array<float, 784> row_in{};
        for (std::size_t r = 0; r < rows; ++r) {
            const std::size_t off = r * 795;
            values[off] = step_num;
            std::memcpy(row_in.data(), bytes.data() + r * 784 * sizeof(float), 784 * sizeof(float));
            int cx = -1;
            int cy = -1;
            for (int i = 0; i < 784; ++i) {
                values[off + 1 + static_cast<std::size_t>(i)] = static_cast<double>(row_in[static_cast<std::size_t>(i)]);
                if (cx < 0 && std::abs(row_in[static_cast<std::size_t>(i)]) < 1e-4f) {
                    cx = i % 28;
                    cy = i / 28;
                }
            }
            REQUIRE(cx >= 0);
            REQUIRE(cy >= 0);
            const std::array<double, 10> probs = probs_for_cell(cx, cy);
            for (int c = 0; c < 10; ++c) {
                values[off + 785 + static_cast<std::size_t>(c)] = probs[static_cast<std::size_t>(c)];
            }
        }
        input.tensors["eval_result"] = {{static_cast<std::int64_t>(rows), 795}, "f32", std::move(values), false,
                                        ++generation};
    };

    // True class 7 with 4 flips: isolated (1,1)->3, horizontal patch (3,2)&(4,2)->9, adjacent (3,3)->3.
    auto flip_model = [](int cx, int cy) {
        std::array<double, 10> p{};
        p.fill(0.01);
        if ((cx == 1 && cy == 1) || (cx == 3 && cy == 3)) {
            p[3] = 0.72;
            p[7] = 0.20;
        } else if ((cx == 3 && cy == 2) || (cx == 4 && cy == 2)) {
            p[9] = 0.78;
            p[7] = 0.14;
        } else {
            const double true_p = 0.85 - 0.01 * static_cast<double>(cx) - 0.005 * static_cast<double>(cy);
            const double rest = (1.0 - true_p) / 9.0;
            p.fill(rest);
            p[7] = true_p;
        }
        return p;
    };

    // 1. Complete the 5x5 scan in probability mode (map_mode == 1) and verify colorbar + Colormap combo are drawn.
    auto req = frame();
    REQUIRE(req.commands.size() == 1);
    answer_eval_with(req.commands[0], 12.0, flip_model);
    auto done_prob = frame();
    CHECK(done_prob.commands.empty());
    CHECK(input.states.at("completed") == 25);

    const caliper_ui::UiThemeTokens tok = backend.theme_tokens();
    REQUIRE(backend.images.size() == 2u);
    CHECK(backend.images[0].w == 28);
    CHECK(backend.images[0].h == 28);
    CHECK(backend.images[1].w == 5);
    CHECK(backend.images[1].h == 5);
    const float map_top = backend.images[0].y;
    const float map_size = backend.images[0].disp_w;
    const float second_x = map_size + tok.space_3;
    const float scale_y = map_top + map_size + tok.space_2;

    CHECK(std::find(backend.combo_labels.begin(), backend.combo_labels.end(), "Colormap") != backend.combo_labels.end());
    CHECK(has_text("Correct-Class Probability"));
    CHECK(has_text("0.14"));
    CHECK(has_text("0.85"));
    const int prob_scale_strips = static_cast<int>(std::count_if(
        backend.filled_rects.begin(), backend.filled_rects.end(),
        [&](const RectDraw& r) { return r.y >= scale_y - 0.5f && r.x >= second_x - 0.5f; }));
    CHECK(prob_scale_strips == 32);

    // 2. Switch to Top Class (map_mode == 2): no color bar, no Colormap combo, categorical cells + flip outlines + key.
    backend.override_map_seg = 2;
    auto cat_out = frame();
    CHECK(cat_out.commands.empty());
    CHECK(backend.combo_labels.empty());
    CHECK(has_text("Predicted Class"));
    CHECK_FALSE(has_text("Correct-Class Probability"));
    CHECK_FALSE(has_text("0.14"));
    CHECK_FALSE(has_text("0.85"));
    CHECK_FALSE(has_text("2.5"));
    CHECK_FALSE(has_text("5.0"));
    CHECK_FALSE(has_text("7.5"));

    // Only the 28x28 covered digit uses canvas.image; no continuous heatmap image is rendered.
    REQUIRE(backend.images.size() == 1u);
    CHECK(backend.images[0].w == 28);
    CHECK(backend.images[0].h == 28);

    // Compute exact grid geometry (square 5x5 inside (second_x + pad, map_top + pad, size - 2*pad)).
    const float pad = tok.space_2;
    const float inner = std::max(1.0f, map_size - 2.0f * pad);
    const float draw_side = std::max(1.0f, std::floor(inner));
    const float dx = std::floor(second_x + pad + (inner - draw_side) * 0.5f);
    const float dy = std::floor(map_top + pad + (inner - draw_side) * 0.5f);

    // Verify all 25 categorical cells use Class Separation series colors (muted true class, full flipped class).
    const std::uint32_t col_true_muted = with_alpha(caliper_ui::evaluate_ui_series_color(8), 110);
    const std::uint32_t col_flip_3 = caliper_ui::evaluate_ui_series_color(4);
    const std::uint32_t col_flip_9 = caliper_ui::evaluate_ui_series_color(10);
    std::vector<RectDraw> cell_rects;
    for (const RectDraw& r : backend.filled_rects) {
        if (r.x >= dx - 0.5f && r.x + r.w <= dx + draw_side + 0.5f &&
            r.y >= dy - 0.5f && r.y + r.h <= dy + draw_side + 0.5f) {
            cell_rects.push_back(r);
        }
    }
    REQUIRE(cell_rects.size() == 25u);
    for (int row = 0; row < 5; ++row) {
        for (int col = 0; col < 5; ++col) {
            const RectDraw& cell_r = cell_rects[static_cast<std::size_t>(row * 5 + col)];
            std::uint32_t expected_col = col_true_muted;
            if ((col == 1 && row == 1) || (col == 3 && row == 3)) expected_col = col_flip_3;
            else if ((col == 3 && row == 2) || (col == 4 && row == 2)) expected_col = col_flip_9;
            CAPTURE(col);
            CAPTURE(row);
            CHECK(cell_r.color == expected_col);
        }
    }

    // Verify flip outlines: 4 edges around (1,1), 6 outer + 1 separating edge around (3,2)/(4,2) & (3,3) = 13 total.
    CHECK(backend.lines.size() == 13u);
    for (const LineDraw& ln : backend.lines) {
        CHECK(ln.color == tok.text);
        CHECK(ln.y1 <= map_top + map_size + 0.5f);
        CHECK(ln.y2 <= map_top + map_size + 0.5f);
    }
    // No interior vertical seam between same-class flipped neighbors (3,2) and (4,2).
    const float seam_x = std::floor(dx + (4.0f * draw_side) / 5.0f);
    const float row2_y0 = std::floor(dy + (2.0f * draw_side) / 5.0f);
    const float row2_y1 = std::floor(dy + (3.0f * draw_side) / 5.0f);
    const bool has_interior_seam = std::any_of(backend.lines.begin(), backend.lines.end(), [&](const LineDraw& ln) {
        return std::abs(ln.x1 - seam_x) < 0.5f && std::abs(ln.x2 - seam_x) < 0.5f &&
               std::abs(ln.y1 - row2_y0) < 0.5f && std::abs(ln.y2 - row2_y1) < 0.5f;
    });
    CHECK_FALSE(has_interior_seam);

    // Verify scale band has exactly 10 swatches (no colorbar gradient strips) and lists present classes.
    std::vector<RectDraw> swatches;
    for (const RectDraw& r : backend.filled_rects) {
        if (r.y >= scale_y - 0.5f) swatches.push_back(r);
    }
    REQUIRE(swatches.size() == 10u);
    std::sort(swatches.begin(), swatches.end(), [](const RectDraw& a, const RectDraw& b) { return a.x < b.x; });
    const std::set<int> expected_present = {3, 7, 9};
    for (int c = 0; c < 10; ++c) {
        const bool is_present = expected_present.count(c) > 0;
        const std::uint32_t base = caliper_ui::evaluate_ui_series_color(static_cast<std::size_t>(c + 1));
        const std::uint32_t want_fill = is_present ? base : with_alpha(base, 34);
        CAPTURE(c);
        CHECK(swatches[static_cast<std::size_t>(c)].w == doctest::Approx(tok.space_2));
        CHECK(swatches[static_cast<std::size_t>(c)].h == doctest::Approx(tok.space_2));
        CHECK(swatches[static_cast<std::size_t>(c)].color == want_fill);
        const std::string digit_lbl = std::to_string(c);
        const auto it = std::find_if(backend.texts.begin(), backend.texts.end(), [&](const TextDraw& t) {
            return t.y >= scale_y - 0.5f && t.y < scale_y + tok.row_height && t.text == digit_lbl;
        });
        REQUIRE(it != backend.texts.end());
        CHECK(it->color == (is_present ? tok.text : tok.faint));
    }
    CHECK(has_text("Present: 3, 7, 9"));
    CHECK(has_text("Flips: 4"));

    // 3. Hover over flipped cell (1,1) and true-class cell (0,0), then click flipped cell (3,2).
    const float cell11_x = dx + (1.5f * draw_side) / 5.0f;
    const float cell11_y = dy + (1.5f * draw_side) / 5.0f;
    backend.next_input = {};
    backend.next_input.hovered = true;
    backend.next_input.x = cell11_x;
    backend.next_input.y = cell11_y;
    frame();
    REQUIRE(backend.tooltips.size() == 1u);
    CHECK(backend.tooltips[0].find("(+1, +1)") != std::string::npos);
    CHECK(backend.tooltips[0].find("P(7)=0.200") != std::string::npos);
    CHECK(backend.tooltips[0].find("top=3 (flip)") != std::string::npos);

    backend.next_input.x = dx + (0.5f * draw_side) / 5.0f;
    backend.next_input.y = dy + (0.5f * draw_side) / 5.0f;
    frame();
    REQUIRE(backend.tooltips.size() == 1u);
    CHECK(backend.tooltips[0].find("(+0, +0)") != std::string::npos);
    CHECK(backend.tooltips[0].find("top=7") != std::string::npos);
    CHECK(backend.tooltips[0].find("(flip)") == std::string::npos);

    backend.next_input.x = dx + (3.5f * draw_side) / 5.0f;
    backend.next_input.y = dy + (2.5f * draw_side) / 5.0f;
    backend.next_input.clicked.left = true;
    frame();
    CHECK(input.states.at("probe_x") == 3);
    CHECK(input.states.at("probe_y") == 2);
    backend.next_input = {};

    // 4. Re-scan with uniform class 7 predictions and verify the key updates to Present: 7 and Flips: 0.
    input.step = 13;
    input.cursor.step = input.cursor.latest = 13;
    auto uniform_req = frame();
    REQUIRE(uniform_req.commands.size() == 1);
    answer_eval_with(uniform_req.commands[0], 13.0, [](int, int) {
        std::array<double, 10> p{};
        p.fill(0.1 / 9.0);
        p[7] = 0.9;
        return p;
    });
    auto uniform_done = frame();
    CHECK(uniform_done.commands.empty());
    CHECK(has_text("Present: 7"));
    CHECK(has_text("Flips: 0"));
    CHECK(backend.lines.empty());

    // 4b. Verify ten-swatch key bounds, swatch-vs-label separation, and Present/Flips visibility
    //     with all 10 classes present across narrow and wide panels (including min = [42, 25] -> 336x450).
    auto all_ten_eval = [](int cx, int cy) {
        std::array<double, 10> p{};
        p.fill(0.01);
        const int cls = (cy * 5 + cx) % 10;
        p[static_cast<std::size_t>(cls)] = 0.91;
        return p;
    };
    input.step = 14;
    input.cursor.step = input.cursor.latest = 14;
    auto ten_req = frame();
    REQUIRE(ten_req.commands.size() == 1u);
    answer_eval_with(ten_req.commands[0], 14.0, all_ten_eval);
    const std::pair<float, float> key_panels[] = {
        {336.0f, 450.0f},
        {636.0f, 490.0f},
        {636.0f, 560.0f},
        {960.0f, 860.0f},
    };
    for (const auto& [pw, ph] : key_panels) {
        CAPTURE(pw);
        CAPTURE(ph);
        const float controls_px = tok.row_height * 4.0f + tok.space_2 * 3.0f + tok.space_1;
        const float method_px = tok.row_height * 3.0f + tok.space_2;
        const float geom_h = std::max(1.0f, ph - controls_px - method_px);
        backend.avail_w = pw;
        backend.avail_h = geom_h;
        input.width = pw;
        input.height = ph;
        auto ten_out = frame();
        CHECK(ten_out.commands.empty());

        const float sz = std::max(1.0f, std::min((pw - tok.space_3) * 0.5f,
                                                 geom_h - tok.row_height * 3.0f - tok.space_2));
        const float key_x0 = sz + tok.space_3;
        const float key_x1 = key_x0 + sz;
        const float key_y0 = tok.row_height + sz + tok.space_2;

        std::vector<RectDraw> key_swatches;
        for (const RectDraw& r : backend.filled_rects) {
            if (r.y >= key_y0 - 0.5f) {
                key_swatches.push_back(r);
                CHECK(r.x >= key_x0 - 0.5f);
                CHECK(r.x + r.w <= key_x1 + 0.5f);
                CHECK(r.y + r.h <= geom_h + 0.5f);
            }
        }
        REQUIRE(key_swatches.size() == 10u);

        struct Box {
            float x0, y0, x1, y1;
            std::string label;
        };
        std::vector<Box> key_text_boxes;
        bool saw_present_all_ten = false;
        bool saw_flips_23 = false;
        for (const TextDraw& t : backend.texts) {
            if (t.y < key_y0 - 0.5f && t.x < key_x0 - 0.5f) continue;
            if (t.y < tok.row_height - 0.5f) continue;
            const auto [tw, th] = backend.canvas_text_size(t.text, t.opts);
            const float tx0 = t.x - tw * t.opts.align_x;
            const float ty0 = t.y - th * t.opts.align_y;
            const float tx1 = tx0 + tw;
            const float ty1 = ty0 + th;
            CAPTURE(t.text);
            CHECK(tx0 >= key_x0 - 0.5f);
            CHECK(tx1 <= key_x1 + 0.5f);
            CHECK(ty0 >= key_y0 - 0.5f);
            CHECK(ty1 <= geom_h + 0.5f);
            for (const RectDraw& sw_r : key_swatches) {
                const bool overlaps_swatch = tx0 < sw_r.x + sw_r.w - 0.1f && tx1 > sw_r.x + 0.1f &&
                                             ty0 < sw_r.y + sw_r.h - 0.1f && ty1 > sw_r.y + 0.1f;
                CHECK_FALSE(overlaps_swatch);
            }
            for (const Box& prev : key_text_boxes) {
                const bool overlaps_text = tx0 < prev.x1 - 0.1f && tx1 > prev.x0 + 0.1f &&
                                           ty0 < prev.y1 - 0.1f && ty1 > prev.y0 + 0.1f;
                CAPTURE(prev.label);
                CHECK_FALSE(overlaps_text);
            }
            key_text_boxes.push_back({tx0, ty0, tx1, ty1, t.text});
            if (t.text.rfind("Present:", 0) == 0) {
                bool has_all = true;
                for (char d = '0'; d <= '9'; ++d) {
                    if (t.text.find(d) == std::string::npos) has_all = false;
                }
                if (has_all) saw_present_all_ten = true;
            }
            if (t.text == "Flips: 23") saw_flips_23 = true;
        }
        CHECK(saw_present_all_ten);
        CHECK(saw_flips_23);
    }
    backend.avail_w = 640.0f;
    backend.avail_h = 520.0f;
    input.width = 640.0f;
    input.height = 520.0f;

    // 5. Verify zero clipped_text and zero overlapping_text in UiPanelHost across 336x450 (min = [42, 25]),
    //    960x600 (scales 1.0 and 1.25), and 1440x900 (scales 1.0 and 1.25) for subset and all 10 classes.
    HeadlessImGui ui;
    ImGuiErrorCounter errors;
    const caliper_ui::UiLookColors base_look = caliper_ui::sternbild_ui_look();
    struct LayoutCase {
        float win_w;
        float win_h;
        float panel_w;
        float panel_h;
        float text_scale;
        bool all_ten_classes;
    };
    const LayoutCase layout_cases[] = {
        {960.0f, 600.0f, 336.0f, 450.0f, 1.0f, false},
        {960.0f, 600.0f, 336.0f, 450.0f, 1.0f, true},
        {960.0f, 600.0f, 636.0f, 490.0f, 1.0f, false},
        {960.0f, 600.0f, 636.0f, 490.0f, 1.0f, true},
        {960.0f, 600.0f, 636.0f, 490.0f, 1.25f, false},
        {960.0f, 600.0f, 636.0f, 490.0f, 1.25f, true},
        {960.0f, 600.0f, 636.0f, 560.0f, 1.0f, false},
        {960.0f, 600.0f, 636.0f, 560.0f, 1.0f, true},
        {1440.0f, 900.0f, 960.0f, 860.0f, 1.0f, false},
        {1440.0f, 900.0f, 960.0f, 860.0f, 1.0f, true},
        {1440.0f, 900.0f, 960.0f, 860.0f, 1.25f, false},
        {1440.0f, 900.0f, 960.0f, 860.0f, 1.25f, true},
    };
    for (const LayoutCase& lc : layout_cases) {
        CAPTURE(lc.win_w);
        CAPTURE(lc.win_h);
        CAPTURE(lc.panel_w);
        CAPTURE(lc.panel_h);
        CAPTURE(lc.text_scale);
        CAPTURE(lc.all_ten_classes);

        caliper_ui::UiLookColors look = base_look;
        look.ui_size *= lc.text_scale;
        look.small_size *= lc.text_scale;
        look.mono_size *= lc.text_scale;
        look.text_scale = lc.text_scale;

        caliper_ui::UiPanelHost host;
        host.set_piece("occlusion_v7_layout", "sha256:occlusion_v7_layout", probe_source);
        REQUIRE_MESSAGE(host.diagnostic().ok(), host.diagnostic().message);

        caliper_ui::UiFrameInput hin = input;
        hin.width = lc.panel_w;
        hin.height = lc.panel_h;
        hin.dt = 1.0f / 60.0f;
        hin.step = 20;
        hin.cursor.step = hin.cursor.latest = 20;
        hin.cursor.live = true;
        hin.series["loss"] = {{19.0}, {0.12}};
        hin.tensors["eval_result"] = {{1, 795}, "f32", std::vector<double>(795, 0.0), false, 0};
        hin.frame = 0;

        ImGuiIO& io = ImGui::GetIO();
        io.DisplaySize = ImVec2(lc.win_w, lc.win_h);
        io.MousePos = ImVec2(-1.0f, -1.0f);
        io.MouseDown[0] = false;

        auto draw_host = [&]() {
            ui.new_frame();
            ImGui::SetNextWindowPos(ImVec2(0.0f, 0.0f));
            ImGui::SetNextWindowSize(ImVec2(lc.panel_w, lc.panel_h));
            ImGui::Begin("Occlusion V7 Layout", nullptr,
                         ImGuiWindowFlags_NoTitleBar | ImGuiWindowFlags_NoResize |
                             ImGuiWindowFlags_NoMove | ImGuiWindowFlags_NoScrollbar);
            ++hin.frame;
            const auto out = host.draw(ImVec2(0.0f, 0.0f), ImVec2(lc.panel_w, lc.panel_h), hin, look);
            ImGui::End();
            ImGui::Render();
            REQUIRE_MESSAGE(out.error.ok(), out.error.message);
            REQUIRE_FALSE(out.error_card);
            REQUIRE_MESSAGE(!out.empty_state, out.source_gate.missing);
            for (const auto& write : out.state_writes) hin.states[write.id] = write.value;
            return out;
        };

        auto first = draw_host();
        REQUIRE(first.commands.size() == 1u);
        auto all_ten_model = [](int cx, int cy) {
            std::array<double, 10> p{};
            p.fill(0.01);
            const int cls = (cy * 5 + cx) % 10;
            p[static_cast<std::size_t>(cls)] = 0.91;
            return p;
        };
        if (lc.all_ten_classes) {
            const auto& bytes = *first.commands[0].buffers.at("values");
            const std::size_t rows = bytes.size() / (784 * sizeof(float));
            std::vector<double> values(rows * 795, 0.0);
            std::array<float, 784> row_in{};
            for (std::size_t r = 0; r < rows; ++r) {
                const std::size_t off = r * 795;
                values[off] = 20.0;
                std::memcpy(row_in.data(), bytes.data() + r * 784 * sizeof(float), 784 * sizeof(float));
                int cx = -1, cy = -1;
                for (int i = 0; i < 784; ++i) {
                    values[off + 1 + static_cast<std::size_t>(i)] = static_cast<double>(row_in[static_cast<std::size_t>(i)]);
                    if (cx < 0 && std::abs(row_in[static_cast<std::size_t>(i)]) < 1e-4f) {
                        cx = i % 28;
                        cy = i / 28;
                    }
                }
                const auto probs = all_ten_model(cx, cy);
                for (int c = 0; c < 10; ++c) values[off + 785 + static_cast<std::size_t>(c)] = probs[static_cast<std::size_t>(c)];
            }
            hin.tensors["eval_result"] = {{static_cast<std::int64_t>(rows), 795}, "f32", std::move(values), false, ++generation};
        } else {
            const auto& bytes = *first.commands[0].buffers.at("values");
            const std::size_t rows = bytes.size() / (784 * sizeof(float));
            std::vector<double> values(rows * 795, 0.0);
            std::array<float, 784> row_in{};
            for (std::size_t r = 0; r < rows; ++r) {
                const std::size_t off = r * 795;
                values[off] = 20.0;
                std::memcpy(row_in.data(), bytes.data() + r * 784 * sizeof(float), 784 * sizeof(float));
                int cx = -1, cy = -1;
                for (int i = 0; i < 784; ++i) {
                    values[off + 1 + static_cast<std::size_t>(i)] = static_cast<double>(row_in[static_cast<std::size_t>(i)]);
                    if (cx < 0 && std::abs(row_in[static_cast<std::size_t>(i)]) < 1e-4f) {
                        cx = i % 28;
                        cy = i / 28;
                    }
                }
                const auto probs = flip_model(cx, cy);
                for (int c = 0; c < 10; ++c) values[off + 785 + static_cast<std::size_t>(c)] = probs[static_cast<std::size_t>(c)];
            }
            hin.tensors["eval_result"] = {{static_cast<std::int64_t>(rows), 795}, "f32", std::move(values), false, ++generation};
        }

        const auto prob_frame = draw_host();
        CHECK(hin.states.at("completed") == 25);
        const bool prob_has_colormap = std::any_of(prob_frame.widgets.begin(), prob_frame.widgets.end(),
                                                   [](const auto& w) { return w.kind == "combo" && w.label == "Colormap"; });
        CHECK(prob_has_colormap);
        CHECK_MESSAGE(prob_frame.clipped_text.empty(),
                      (prob_frame.clipped_text.empty() ? std::string() : prob_frame.clipped_text.front()));
        CHECK_MESSAGE(prob_frame.overlapping_text.empty(),
                      (prob_frame.overlapping_text.empty() ? std::string() : prob_frame.overlapping_text.front()));

        // Click the right half ("Top Class") of the "Map" segmented strip.
        const auto map_seg = std::find_if(prob_frame.widgets.begin(), prob_frame.widgets.end(),
                                          [](const auto& w) { return w.kind == "segmented" && w.label == "Map"; });
        REQUIRE(map_seg != prob_frame.widgets.end());
        io.MousePos = ImVec2(map_seg->rect[0] + map_seg->rect[2] * 0.80f,
                             map_seg->rect[1] + map_seg->rect[3] * 0.50f);
        draw_host();
        io.MouseDown[0] = true;
        draw_host();
        io.MouseDown[0] = false;
        draw_host();
        io.MousePos = ImVec2(-1.0f, -1.0f);
        const auto cat_frame = draw_host();
        const bool has_colormap_combo = std::any_of(cat_frame.widgets.begin(), cat_frame.widgets.end(),
                                                    [](const auto& w) { return w.kind == "combo" && w.label == "Colormap"; });
        CHECK_FALSE(has_colormap_combo);
        CHECK_MESSAGE(cat_frame.clipped_text.empty(),
                      (cat_frame.clipped_text.empty() ? std::string() : cat_frame.clipped_text.front()));
        CHECK_MESSAGE(cat_frame.overlapping_text.empty(),
                      (cat_frame.overlapping_text.empty() ? std::string() : cat_frame.overlapping_text.front()));

        // Trigger an in-flight 529-position rescan (completed < total while shown_map stays visible)
        // and verify zero clip or overlap with the "N/529" counter in both Top Class and True-Class P modes.
        hin.step = 21;
        hin.cursor.step = hin.cursor.latest = 21;
        hin.series["loss"] = {{20.0}, {0.11}};
        hin.states["cover_width"] = 6;
        hin.states["cover_height"] = 6;
        const auto cat_rescan_start = draw_host();
        REQUIRE(cat_rescan_start.commands.size() == 1u);
        {
            // Deliver one 32-row batch so completed == 32 (< 529) for multi-digit progress text ("32/529").
            const auto& bytes = *cat_rescan_start.commands[0].buffers.at("values");
            const std::size_t rows = bytes.size() / (784 * sizeof(float));
            std::vector<double> values(rows * 795, 0.0);
            for (std::size_t r = 0; r < rows; ++r) {
                const std::size_t off = r * 795;
                values[off] = 21.0;
                std::array<float, 784> row_in{};
                std::memcpy(row_in.data(), bytes.data() + r * 784 * sizeof(float), 784 * sizeof(float));
                for (int i = 0; i < 784; ++i) {
                    values[off + 1 + static_cast<std::size_t>(i)] = static_cast<double>(row_in[static_cast<std::size_t>(i)]);
                }
                values[off + 785 + 7] = 0.9;
            }
            hin.tensors["eval_result"] = {{static_cast<std::int64_t>(rows), 795}, "f32", std::move(values), false, ++generation};
        }
        const auto cat_rescan = draw_host();
        CHECK(hin.states.at("completed") == 32);
        CHECK_MESSAGE(cat_rescan.clipped_text.empty(),
                      (cat_rescan.clipped_text.empty() ? std::string() : cat_rescan.clipped_text.front()));
        CHECK_MESSAGE(cat_rescan.overlapping_text.empty(),
                      (cat_rescan.overlapping_text.empty() ? std::string() : cat_rescan.overlapping_text.front()));

        // Switch back to True-Class P while the 32/529 rescan is in flight and check layout there too.
        const auto cat_map_seg = std::find_if(cat_rescan.widgets.begin(), cat_rescan.widgets.end(),
                                              [](const auto& w) { return w.kind == "segmented" && w.label == "Map"; });
        REQUIRE(cat_map_seg != cat_rescan.widgets.end());
        io.MousePos = ImVec2(cat_map_seg->rect[0] + cat_map_seg->rect[2] * 0.20f,
                             cat_map_seg->rect[1] + cat_map_seg->rect[3] * 0.50f);
        draw_host();
        io.MouseDown[0] = true;
        draw_host();
        io.MouseDown[0] = false;
        draw_host();
        io.MousePos = ImVec2(-1.0f, -1.0f);
        const auto prob_rescan = draw_host();
        CHECK(hin.states.at("completed") == 32);
        CHECK_MESSAGE(prob_rescan.clipped_text.empty(),
                      (prob_rescan.clipped_text.empty() ? std::string() : prob_rescan.clipped_text.front()));
        CHECK_MESSAGE(prob_rescan.overlapping_text.empty(),
                      (prob_rescan.overlapping_text.empty() ? std::string() : prob_rescan.overlapping_text.front()));
    }
    CHECK_MESSAGE(errors.count == 0, errors.first_message);
}

TEST_CASE("ui_lint: interface tokens distinguish style from data and geometry") {
    auto count = [](std::string_view code, std::string_view source) {
        const auto result = caliper_ui::analyze_ui_piece(source);
        return std::count_if(result.lint.begin(), result.lint.end(),
                             [&](const auto& finding) { return finding.code == code; });
    };
    const char* raw_color = caliper_codes::kPieceUiLintRawColor;
    for (const char* source : {
             "return {draw=function() canvas.rect_filled(0,0,50,40,0x000000) end}",
             "local c=0x102030ff return {draw=function() canvas.text(0,0,'x',c) end}",
             "return {draw=function() plot.line('x',{1,2},{color=0xff0000}) end}",
             "return {draw=function() ui.area('a',0,0,1,1,{bg=0x123456},function() end) end}",
             "return {draw=function() canvas.fill(theme.rgba(12,34,56,255)) end}",
             "return {draw=function() canvas.fill(4294967295) end}",
             "return {draw=function() canvas.fill(4.294967295e9) end}",
             "return {draw=function() canvas.fill(0) end}"}) {
        CAPTURE(source);
        CHECK(count(raw_color, source) > 0);
    }
    CHECK(count(raw_color, R"(
        local data = {0x123456, 0xabcdef}
        return {draw=function()
            canvas.rect_filled(0,0,50,40,theme.with_alpha(theme.accent,128))
            canvas.fill(theme.series_color(2))
            canvas.fill(theme.colormap("viridis",0.5))
            canvas.fill(theme.rgba(data[1],data[2],data[1]))
        end}
    )") == 0);
    CHECK(count(raw_color, R"(
        local color = 4294967295
        local alias = color
        color = theme.accent
        alias = theme.text
        return {draw=function() canvas.fill(color) canvas.fill(alias) end}
    )") == 0);
    const char* raw_spacing = caliper_codes::kPieceUiLintRawSpacing;
    for (const char* source : {
             "return {draw=function() ui.indent(12,function() ui.text('x') end) end}",
             "local gap=8 return {draw=function() ui.same_line(0,gap) end}",
             "return {draw=function() ui.dummy(0,12) end}",
             "return {draw=function() ui.area('a',0,0,1,1,{padding=12},function() end) end}"}) {
        CAPTURE(source);
        CHECK(count(raw_spacing, source) == 1);
    }
    CHECK(count(raw_spacing, R"(
        local gap = 8
        local alias = gap
        gap = theme.gap
        if state.get("compact") then alias = theme.space_1 end
        return {draw=function() ui.same_line(0,gap) ui.same_line(0,alias) end}
    )") == 0);
    CHECK(count(raw_spacing, R"(
        return {draw=function()
            ui.same_line(0,0)
            ui.same_line(0,theme.gap)
            ui.dummy(96,96)
            ui.dummy(0,theme.space_2)
            ui.area("a",0,0,1,1,{padding=theme.pad},function() ui.text("x") end)
        end}
    )") == 0);
}

TEST_CASE("ui_lint: manual handle state is distinct from host gestures and freehand strokes") {
    auto manual = [](std::string_view source) {
        const auto result = caliper_ui::analyze_ui_piece(source);
        return std::count_if(result.lint.begin(), result.lint.end(), [](const auto& finding) {
            return finding.code == caliper_codes::kPieceUiLintManualDrag;
        });
    };
    CHECK(manual(R"(
        local dragging = false
        return {draw=function()
            local p=canvas.input()
            if p.pressed and p.hit == "handle" then dragging=true end
            if dragging and p.down then state.set("x",p.x) end
            if p.released then dragging=false end
        end}
    )") == 1);
    CHECK(manual(R"(
        return {draw=function()
            local p=canvas.local_pointer()
            if p.pressed and canvas.hit() == "probe" then state.set("active_drag",true) end
            if state.get("active_drag") and p.down then state.set("probe_x",p.x) end
            if p.released then state.set("active_drag",false) end
        end}
    )") == 1);
    CHECK(manual(R"(
        local active_drag=false
        return {draw=function()
            local p=canvas.local_pointer()
            local dx=p.x-50
            local dy=p.y-50
            if p.pressed and dx*dx+dy*dy<100 then active_drag=true end
            if active_drag and p.down then state.set("x",p.x) end
            if p.released then active_drag=false end
        end}
    )") == 1);
    CHECK(manual(R"(
        local active = nil
        return {draw=function()
            local p=canvas.input()
            if p.pressed and p.hit ~= nil then active=p.hit end
            if active ~= nil and p.down then state.set("x",p.x) end
            if p.released then active=nil end
        end}
    )") == 1);
    CHECK(manual(R"(
        local active = false
        return {draw=function()
            local p=canvas.input()
            if p.pressed and p.hit == "handle" then active=true end
            if active and p.down then state.set("x",p.x) end
            if p.released then active=false end
        end}
    )") == 1);
    CHECK(manual(R"(
        local dragging=false
        local pixels={}
        local last_x=0
        return {draw=function()
            local p=canvas.local_pointer()
            if p.pressed and p.x>=0 and p.x<28 and p.y>=0 and p.y<28 then dragging=true end
            if dragging and p.down then
                pixels[math.floor(p.y)*28+math.floor(p.x)+1]=1
                last_x=p.x
            end
            if p.released then dragging=false end
            canvas.image(0,0,100,100,pixels,28,28)
        end}
    )") == 0);
    CHECK(manual(R"(
        local active=false
        local points={}
        local last_x=0
        return {draw=function()
            local p=canvas.input()
            if p.pressed and p.hit == "drawing_surface" then active=true end
            if active and p.down then
                last_x=p.x
                table.insert(points,{last_x,p.y})
            end
            if p.released then active=false end
        end}
    )") == 0);
    CHECK(manual(R"(
        local dragging=false
        local pixels={}
        return {draw=function()
            local p=canvas.local_pointer()
            if p.down and (dragging or p.hovered) then
                dragging=true
                pixels[math.floor(p.y)*28+math.floor(p.x)+1]=1
            elseif p.released then dragging=false end
            canvas.image(0,0,100,100,pixels,28,28)
        end}
    )") == 0);
    CHECK(manual(R"(
        return {draw=function()
            local x,y,dragging=canvas.drag("handle",0,0)
            if dragging.changed then state.set("x",x) end
            canvas.brush("region")
            canvas.lasso("points")
        end}
    )") == 0);
}

namespace {

struct DisabledDraw {
    std::set<ImU32> colors;     // every vertex colour that the frame drew
    bool tooltip = false;       // a tooltip window was active
    bool error_card = false;
    int imgui_errors = 0;
    bool stacks_restored = false;
};

// One piece with a disabled button, drawn for three frames with the pointer on the button when `hover`.
DisabledDraw draw_disabled_button(const std::string& src, bool control_chrome, bool hover) {
    DisabledDraw out;
    HeadlessImGui imgui;
    ImGuiErrorCounter errors;
    ImGuiContext& g = *ImGui::GetCurrentContext();
    const float alpha = g.Style.DisabledAlpha;
    caliper_ui::UiPanelHost host;
    host.set_piece("disabled_tokens", "sha256:disabled_tokens", src);
    const caliper_ui::UiLookColors look = caliper_ui::sternbild_ui_look();
    for (int frame = 0; frame < 3; ++frame) {
        if (hover) ImGui::GetIO().AddMousePosEvent(60.0f, 14.0f);
        imgui.new_frame();
        const int colors_before = g.ColorStack.Size, vars_before = g.StyleVarStack.Size;
        ImGui::SetNextWindowPos(ImVec2(0, 0));
        ImGui::SetNextWindowSize(ImVec2(400, 60));
        ImGui::Begin("##disabled_tokens", nullptr, ImGuiWindowFlags_NoDecoration);
        caliper_ui::UiFrameInput in;
        in.width = 400.0f;
        in.height = 30.0f;
        in.flush_padding = true;
        in.control_chrome = control_chrome;
        const caliper_ui::UiPanelDrawOutput drawn = host.draw(ImVec2(0, 0), ImVec2(400, 30), in, look);
        out.error_card = drawn.error_card;
        out.colors.clear();
        out.tooltip = false;
        for (ImGuiWindow* window : g.Windows) {
            if (window->Active && std::string(window->Name).rfind("##Tooltip", 0) == 0) out.tooltip = true;
            for (const ImDrawVert& v : window->DrawList->VtxBuffer) out.colors.insert(v.col);
        }
        ImGui::End();
        out.stacks_restored = g.ColorStack.Size == colors_before && g.StyleVarStack.Size == vars_before &&
                              g.Style.DisabledAlpha == alpha;
        imgui.end_frame();
    }
    out.imgui_errors = errors.count;
    return out;
}

}  // namespace

TEST_CASE("ui.disabled in the control chrome draws the chrome's disabled tokens and keeps the hover reason") {
    const std::string src = R"luau(
--!strict
return {
    draw = function(_ctx: UiContext): ()
        ui.disabled(true, function(): ()
            local _p: boolean = ui.button("Pause###b", 200, 24)
        end)
        if ui.item_hovered(true) then
            ui.tooltip("No script is attached.")
        end
    end,
}
)luau";
    const caliper_ui::UiLookColors look = caliper_ui::sternbild_ui_look();
    const DisabledDraw chrome = draw_disabled_button(src, true, true);
    CHECK_FALSE(chrome.error_card);
    CHECK(chrome.imgui_errors == 0);
    CHECK(chrome.stacks_restored);
    CHECK(chrome.colors.count(look.faint) > 0);        // the label
    CHECK(chrome.colors.count(look.rule_faint) > 0);   // the border
    CHECK(chrome.tooltip);                             // the reason shows on hover while disabled
    // Outside the chrome, a disabled block keeps the alpha look and the label is not the faint token.
    const DisabledDraw panel = draw_disabled_button(src, false, false);
    CHECK(panel.imgui_errors == 0);
    CHECK(panel.colors.count(look.faint) == 0);
    CHECK_FALSE(panel.tooltip);
}

TEST_CASE("ui.disabled in the control chrome restores the style stacks when its body raises") {
    const std::string src = R"luau(
--!strict
return {
    draw = function(_ctx: UiContext): ()
        ui.disabled(true, function(): ()
            local _p: boolean = ui.button("Pause###b", 200, 24)
            error("boom inside disabled")
        end)
    end,
}
)luau";
    const DisabledDraw out = draw_disabled_button(src, true, false);
    CHECK(out.error_card);
    CHECK(out.imgui_errors == 0);
    CHECK(out.stacks_restored);
}

TEST_CASE("ui_piece: ctx.run_state follows the run through each state and is nil without a run") {
    const std::string source = R"luau(
--!strict
return {
    draw = function(ctx: UiContext): ()
        ui.text(ctx.run_state or "nil")
    end,
}
)luau";
    caliper_ui::UiVm vm;
    REQUIRE(vm.load(source));

    const auto shown = [&](const std::optional<std::string>& run_state, bool viewer_only) {
        RecordingBackend backend;
        caliper_ui::UiFrameInput input;
        input.width = 200.0f;
        input.height = 100.0f;
        input.viewer_only = viewer_only;
        input.run_state = run_state;
        const caliper_ui::UiFrameResult res = vm.frame(input, backend);
        REQUIRE_MESSAGE(res.ok(), res.error.code << ": " << res.error.message);
        REQUIRE(backend.calls.size() == 1);
        return backend.calls[0].label;
    };

    // A run that starts, pauses, resumes, steps, finishes and detaches.
    CHECK(shown(std::nullopt, false) == "nil");
    CHECK(shown("none", false) == "none");
    CHECK(shown("running", false) == "running");
    CHECK(shown("pausing", false) == "pausing");
    CHECK(shown("paused", false) == "paused");
    CHECK(shown("stepping", false) == "stepping");
    CHECK(shown("running", false) == "running");
    CHECK(shown("finished", false) == "finished");
    CHECK(shown(std::nullopt, false) == "nil");
    // The viewer mode of Caliper Web reads the same values.
    CHECK(shown("paused", true) == "paused");
    CHECK(shown(std::nullopt, true) == "nil");
}

// A guard: this test passes without the run state change too. It stops a later change from making the field affect a piece that ignores it.
TEST_CASE("ui_piece: guard, a piece that does not read ctx.run_state is unaffected by it") {
    const std::string source = R"luau(
--!strict
return {
    draw = function(ctx: UiContext): ()
        ui.text(string.format("step=%d", ctx.step or 0))
    end,
}
)luau";
    caliper_ui::UiVm vm;
    REQUIRE(vm.load(source));
    for (const std::optional<std::string> run_state : {std::optional<std::string>(), std::optional<std::string>("paused")}) {
        RecordingBackend backend;
        caliper_ui::UiFrameInput input;
        input.width = 200.0f;
        input.height = 100.0f;
        input.step = 5;
        input.run_state = run_state;
        const caliper_ui::UiFrameResult res = vm.frame(input, backend);
        REQUIRE(res.ok());
        REQUIRE(backend.calls.size() == 1);
        CHECK(backend.calls[0].label == "step=5");
    }
}

TEST_CASE("ui.disabled in the control chrome draws a disabled slider without the plate fill and the accent grab") {
    const std::string src = R"luau(
--!strict
return {
    draw = function(_ctx: UiContext): ()
        ui.disabled(true, function(): ()
            local _v, _ch = ui.slider_int("##disabled_slider", 4, 0, 12, { format = "%d" })
        end)
    end,
}
)luau";
    const caliper_ui::UiLookColors look = caliper_ui::sternbild_ui_look();
    const DisabledDraw chrome = draw_disabled_button(src, true, false);
    CHECK_FALSE(chrome.error_card);
    CHECK(chrome.imgui_errors == 0);
    CHECK(chrome.stacks_restored);
    CHECK(chrome.colors.count(look.plate) == 0);    // no plate fill
    CHECK(chrome.colors.count(look.accent) == 0);   // no accent grab
    CHECK(chrome.colors.count(look.rule_faint) > 0);
    // Outside the chrome the slider keeps its plate and its accent grab at the alpha look.
    const DisabledDraw panel = draw_disabled_button(src, false, false);
    CHECK(panel.imgui_errors == 0);
}

TEST_CASE("mnist_transform_probe v8: live training step increments never abort an in-flight scan and swap the complete map in one frame") {
    const auto probe_path = std::filesystem::path(CALIPER_TEST_SOURCE_ROOT)
        / "examples/mnist/pieces/mnist_transform_probe/8/ui.luau";
    const std::string probe_source = read_text_file(probe_path);
    const auto checked_probe = caliper_ui::check_and_compile_ui_piece(probe_source);
    REQUIRE_MESSAGE(checked_probe.ok(), checked_probe.diagnostic.message);
    CHECK(checked_probe.lint.empty());

    caliper_ui::UiVm vm;
    REQUIRE_MESSAGE(vm.load(probe_source), vm.diagnostic().message);

    struct LiveProbeBackend final : RecordingBackend {
        caliper_ui::VectorSurface surface;
        caliper_ui::UiCanvasInput next_input;
        float last_canvas_w = 1.0f;
        float last_canvas_h = 1.0f;
        float digit_top = 0.0f;
        float digit_size = 0.0f;
        std::vector<std::string> texts;
        std::vector<std::uint32_t> rect_colors;
        int map_images = 0;
        std::vector<std::uint32_t> last_map_rgba;
        int map_w = 0;
        int map_h = 0;

        void clear_frame() {
            calls.clear();
            texts.clear();
            rect_colors.clear();
            map_images = 0;
        }
        std::pair<float, float> avail_size() override { return {640.0f, 520.0f}; }
        bool area_begin(std::string_view, float, float, float, float, const caliper_ui::UiAreaOptions&) override {
            return true;
        }
        void area_end() override {}
        caliper_ui::VectorPointerScreen make_ptr() const {
            caliper_ui::VectorPointerScreen p;
            p.hovered = next_input.hovered;
            p.active = next_input.active;
            p.screen_pos = ImVec2(next_input.x, next_input.y);
            p.screen_delta = ImVec2(next_input.dx, next_input.dy);
            p.screen_press_origin = ImVec2(next_input.origin_x, next_input.origin_y);
            p.down = next_input.down.left;
            p.pressed = next_input.pressed.left;
            p.released = next_input.released.left;
            p.clicked = next_input.clicked.left;
            p.double_clicked = next_input.double_clicked.left;
            p.hit_enabled = next_input.hovered || next_input.active;
            return p;
        }
        caliper_ui::UiCanvasInput canvas_begin(std::string_view, float w, float h) override {
            last_canvas_w = std::max(1.0f, w);
            last_canvas_h = std::max(1.0f, h);
            surface.begin(nullptr, ImVec2(0.0f, 0.0f), ImVec2(last_canvas_w, last_canvas_h),
                          ImVec2(0.0f, 0.0f), make_ptr());
            return next_input;
        }
        std::string canvas_finish() override { return surface.finish(); }
        void canvas_unwind() override { surface.unwind(); }
        std::string canvas_hit() const override { return surface.live_hit_id(); }
        caliper_ui::UiCanvasInput canvas_input() const override { return next_input; }
        bool canvas_push_transform(std::string*) override { return surface.push_transform(); }
        bool canvas_pop_transform(std::string*) override { return surface.pop_transform(); }
        void canvas_reset_transform() override { surface.reset_transform(); }
        bool canvas_translate(float dx, float dy, std::string*) override {
            surface.translate(dx, dy);
            return true;
        }
        bool canvas_scale(float sx, float sy, std::string*) override {
            surface.scale(sx, sy);
            return true;
        }
        std::pair<float, float> canvas_to_local(float sx, float sy) const override {
            const ImVec2 p = surface.to_local(sx, sy);
            return {p.x, p.y};
        }
        std::pair<float, float> canvas_to_screen(float lx, float ly) const override {
            const ImVec2 p = surface.to_screen(lx, ly);
            return {p.x, p.y};
        }
        caliper_ui::UiGesturePointer gesture_pointer() const override {
            caliper_ui::UiGesturePointer ptr;
            ptr.valid = true;
            ptr.hovered = next_input.hovered;
            ptr.surface_active = next_input.active;
            ptr.local_x = next_input.x;
            ptr.local_y = next_input.y;
            ptr.screen_x = next_input.x;
            ptr.screen_y = next_input.y;
            ptr.surface_w = last_canvas_w;
            ptr.surface_h = last_canvas_h;
            ptr.left_down = next_input.down.left;
            ptr.left_pressed = next_input.pressed.left;
            ptr.left_released = next_input.released.left;
            return ptr;
        }
        void canvas_rect_filled(float, float, float, float, std::uint32_t color) override {
            rect_colors.push_back(color);
        }
        void canvas_text(float, float, std::string_view text, std::uint32_t, bool) override {
            texts.emplace_back(text);
        }
        bool canvas_text_ex(float, float, std::string_view text, std::uint32_t,
                            const caliper_ui::UiCanvasTextOptions&, bool, std::string*) override {
            texts.emplace_back(text);
            return true;
        }
        void canvas_image(float, float y, float disp_w, float, int w, int h, const std::uint32_t* rgba, bool) override {
            if (w == 28 && h == 28) {
                digit_top = y;
                digit_size = disp_w;
            } else {
                ++map_images;
                map_w = w;
                map_h = h;
                last_map_rgba.assign(rgba, rgba + static_cast<std::size_t>(w * h));
            }
        }
    } backend;

    caliper_ui::UiFrameInput input;
    input.width = 640.0f;
    input.height = 520.0f;
    input.dt = 1.0f / 60.0f;
    input.run_state = "running";
    input.step = 100;
    input.cursor.live = true;
    input.cursor.step = 100;
    input.cursor.latest = 100;
    input.series["loss"] = {{99.0}, {0.25}};
    // 6x6 cover gives 23x23 = 529 positions across 17 batches of up to 32 rows.
    input.states = {{"cover_index", 3}, {"cover_width", 6}, {"cover_height", 6}, {"probe_digit", 0}, {"probe_x", 11}, {"probe_y", 11}};
    for (int page = 0; page < 8; ++page) {
        std::vector<double> vals(64 * 784, 0.2);
        if (page == 0) {
            for (int i = 0; i < 784; ++i) vals[static_cast<std::size_t>(i)] = (i % 28 == 14) ? 0.9 : 0.1;
            for (int i = 0; i < 784; ++i) vals[784u + static_cast<std::size_t>(i)] = (i / 28 == 14) ? 0.95 : 0.05;
        }
        input.tensors["images_" + std::to_string(page)] = {{64, 784}, "f32", std::move(vals)};
    }
    input.tensors["labels"] = {{2}, "f32", {3.0, 8.0}};

    std::uint64_t gen = 0;
    auto answer = [&](const caliper_ui::UiCommandCall& cmd, std::int64_t step, double true_prob, int true_cls) {
        const auto& bytes = *cmd.buffers.at("values");
        const std::size_t rows = bytes.size() / (784u * sizeof(float));
        std::vector<double> paired(rows * 795u, 0.0);
        for (std::size_t r = 0; r < rows; ++r) {
            const std::size_t base = r * 795u;
            paired[base] = static_cast<double>(step);
            for (std::size_t i = 0; i < 784u; ++i) {
                float f = 0.0f;
                std::memcpy(&f, bytes.data() + (r * 784u + i) * sizeof(float), sizeof(float));
                paired[base + 1u + i] = static_cast<double>(f);
            }
            const double vary = std::clamp(true_prob - 0.25 * (static_cast<double>(r) / 32.0), 0.05, 0.95);
            const double rem = (1.0 - vary) / 9.0;
            for (int c = 0; c < 10; ++c)
                paired[base + 785u + static_cast<std::size_t>(c)] = (c == true_cls) ? vary : rem;
        }
        caliper_ui::UiTensorData td;
        td.shape = {static_cast<std::int64_t>(rows), 795};
        td.dtype = "f32";
        td.values = std::move(paired);
        td.generation = ++gen;
        input.tensors["eval_result"] = std::move(td);
    };

    auto step_frame = [&]() {
        backend.clear_frame();
        ++input.frame;
        const auto out = vm.frame(input, backend);
        REQUIRE_MESSAGE(out.ok(), out.error.message);
        for (const auto& w : out.state_writes) input.states[w.id] = w.value;
        return out;
    };

    // Complete initial 17-batch scan for digit 0 at step 100.
    for (int b = 0; b < 18; ++b) {
        const auto out = step_frame();
        if (input.states.value("completed", 0) == 529) break;
        REQUIRE(out.commands.size() == 1u);
        answer(out.commands[0], 100, 0.90, 3);
    }
    REQUIRE(input.states.at("completed").get<int>() == 529);
    REQUIRE(backend.map_images == 1);
    REQUIRE(backend.map_w == 23);
    REQUIRE(backend.map_h == 23);
    const auto digit0_map_rgba = backend.last_map_rgba;
    const std::size_t settled_rects = backend.rect_colors.size();

    // Switch to probe_digit = 1 with a 10x10 cover (19x19 = 361 positions, 12 batches) while live training
    // advances model_step on EVERY single batch frame. The scan must never reset completed to 0 mid-scan,
    // must keep digit 0's 23x23 complete map on screen across all 12 in-flight frames, and must swap to the
    // 19x19 complete map in one frame on completion.
    input.states["probe_digit"] = 1;
    input.states["cover_width"] = 10;
    input.states["cover_height"] = 10;
    input.states["cover_index"] = 0;

    int prev_completed = -1;
    bool swapped = false;
    for (int b = 0; b < 14; ++b) {
        const std::int64_t cur_step = 101 + b;
        input.step = cur_step;
        input.cursor.step = cur_step;
        input.cursor.latest = cur_step;
        input.series["loss"] = {{static_cast<double>(cur_step - 1)}, {0.20}};

        const auto out = step_frame();
        const int comp = input.states.at("completed").get<int>();
        CHECK(comp >= prev_completed);
        prev_completed = comp;
        REQUIRE(backend.map_images == 1);
        if (comp < 361) {
            CHECK(backend.map_w == 23);
            CHECK(backend.map_h == 23);
            CHECK(backend.last_map_rgba == digit0_map_rgba);
            CHECK(backend.rect_colors.size() == settled_rects + 2u);
            CHECK(std::any_of(backend.texts.begin(), backend.texts.end(),
                              [](const std::string& t) { return t.find("/361") != std::string::npos; }));
            REQUIRE(out.commands.size() == 1u);
            answer(out.commands[0], cur_step, 0.60, 8);
        } else {
            CHECK(comp == 361);
            CHECK(backend.map_w == 19);
            CHECK(backend.map_h == 19);
            CHECK(backend.rect_colors.size() == settled_rects);
            swapped = true;
            break;
        }
    }
    CHECK(swapped);

    // Test mid-scan detach followed by reattach at BOTH a lower step (20) and a higher step (180):
    // partial detached batches must be discarded without mixing runs or stalling, while keeping the last
    // complete shown_map on screen throughout.
    for (const std::int64_t reattach_step : {std::int64_t{20}, std::int64_t{180}}) {
        CAPTURE(reattach_step);
        // Start a 22x22 cover scan (7x7 = 49 cells, 2 batches) or 20x20 cover scan (9x9 = 81 cells, 3 batches).
        input.states["cover_width"] = (reattach_step == 20) ? 22 : 20;
        input.states["cover_height"] = (reattach_step == 20) ? 22 : 20;
        const int expected_w = (reattach_step == 20) ? 7 : 9;
        const int expected_total = expected_w * expected_w;

        // Answer batch 1 at step 120 so 32 partial cells exist before detach.
        input.step = 120;
        input.cursor.step = 120;
        input.cursor.latest = 120;
        input.series["loss"] = {{119.0}, {0.15}};
        auto partial_out = step_frame();
        REQUIRE(partial_out.commands.size() == 1u);
        answer(partial_out.commands[0], 120, 0.25, 8);
        partial_out = step_frame();
        REQUIRE(input.states.at("completed").get<int>() == 32);

        // Detach mid-scan: drops partial scan, sends nothing, hides recompute bar, and keeps prior complete map.
        const auto prior_rgba = backend.last_map_rgba;
        const int prior_w = backend.map_w;
        input.run_state.reset();
        const auto detached_out = step_frame();
        CHECK(detached_out.commands.empty());
        CHECK(input.states.at("completed").get<int>() == 0);
        CHECK(input.states.at("retained").get<bool>());
        CHECK(backend.map_w == prior_w);
        CHECK(backend.last_map_rgba == prior_rgba);
        CHECK(backend.rect_colors.size() == settled_rects);

        // Reattach directly in "paused" at reattach_step (without passing through "none"):
        // must re-evaluate all positions cleanly on reattach_step with zero stall and zero mixed cells.
        input.run_state = "paused";
        input.step = reattach_step;
        input.cursor.step = reattach_step;
        input.cursor.latest = reattach_step;
        input.series["loss"] = {{static_cast<double>(reattach_step - 1)}, {0.12}};
        bool reattach_done = false;
        for (int b = 0; b < 6; ++b) {
            const auto out = step_frame();
            const int comp = input.states.at("completed").get<int>();
            if (comp < expected_total) {
                CHECK(backend.map_w == prior_w);
                CHECK(backend.last_map_rgba == prior_rgba);
                REQUIRE(out.commands.size() == 1u);
                answer(out.commands[0], reattach_step, 0.85, 8);
            } else {
                CHECK(comp == expected_total);
                CHECK(backend.map_w == expected_w);
                CHECK(input.states.at("scan_step").get<int>() == reattach_step);
                CHECK(input.states.at("score_step").get<int>() == reattach_step);
                CHECK(out.commands.empty());
                reattach_done = true;
                break;
            }
        }
        CHECK(reattach_done);
    }

    // Run restart via run_state = "none" while cursor.latest still holds the prior run's high step (180),
    // including a corner-handle cover resize from 20x20 to 19x19 (10x10 = 100 cells) during "none":
    // must clear shown_map without latching scan_min_step = 180 or sending a stale batch, and must complete
    // cleanly once the new run emits step 0 in "running".
    input.cursor.live = true;
    input.run_state = "none";
    const auto none_out = step_frame();
    CHECK(none_out.commands.empty());
    CHECK(backend.map_images == 0);
    CHECK(input.states.at("completed").get<int>() == 0);
    REQUIRE(backend.digit_size > 0.0f);

    const float cell = backend.digit_size / 28.0f;
    const int px_now = input.states.at("probe_x").get<int>();
    const int py_now = input.states.at("probe_y").get<int>();
    const float corner_x0 = static_cast<float>(px_now + 20) * cell;
    const float corner_y0 = backend.digit_top + static_cast<float>(py_now + 20) * cell;
    const float corner_x1 = static_cast<float>(px_now + 19) * cell;
    const float corner_y1 = backend.digit_top + static_cast<float>(py_now + 19) * cell;

    backend.next_input = {};
    backend.next_input.hovered = true;
    backend.next_input.active = true;
    backend.next_input.x = corner_x0;
    backend.next_input.y = corner_y0;
    backend.next_input.down.left = true;
    backend.next_input.pressed.left = true;
    CHECK(step_frame().commands.empty());

    backend.next_input.x = corner_x1;
    backend.next_input.y = corner_y1;
    backend.next_input.pressed.left = false;
    backend.next_input.dragging = true;
    CHECK(step_frame().commands.empty());
    REQUIRE(input.states.at("cover_width").get<int>() == 19);
    REQUIRE(input.states.at("cover_height").get<int>() == 19);

    backend.next_input.down.left = false;
    backend.next_input.dragging = false;
    backend.next_input.released.left = true;
    backend.next_input.active = false;
    CHECK(step_frame().commands.empty());
    backend.next_input = {};
    REQUIRE(input.states.at("cover_width").get<int>() == 19);
    REQUIRE(input.states.at("cover_height").get<int>() == 19);

    input.run_state = "running";
    input.step = 0;
    input.cursor.step = 0;
    input.cursor.latest = 0;
    input.series["loss"] = {{0.0}, {2.30}};
    bool restart_done = false;
    for (int b = 0; b < 6; ++b) {
        const auto out = step_frame();
        const int comp = input.states.at("completed").get<int>();
        if (comp < 100) {
            REQUIRE(out.commands.size() == 1u);
            answer(out.commands[0], 0, 0.70, 8);
        } else {
            CHECK(comp == 100);
            CHECK(backend.map_images == 1);
            CHECK(backend.map_w == 10);
            CHECK(input.states.at("scan_step").get<int>() == 0);
            CHECK(input.states.at("score_step").get<int>() == 0);
            restart_done = true;
            break;
        }
    }
    REQUIRE(restart_done);
    const auto step0_rgba = backend.last_map_rgba;

    // In-attachment live step reset (StepHistory::new_epoch without "none" or nil) mid-scan:
    // advance to step 300, answer batch 1 (32/100 partial cells), then reset cursor.latest to step 1
    // while run_state stays "running". Must retain step0_rgba without blanking and finish all 100 cells at step 1.
    input.step = 300;
    input.cursor.step = 300;
    input.cursor.latest = 300;
    input.series["loss"] = {{299.0}, {0.08}};
    auto step300_out = step_frame();
    REQUIRE(step300_out.commands.size() == 1u);
    answer(step300_out.commands[0], 300, 0.30, 8);
    step300_out = step_frame();
    REQUIRE(input.states.at("completed").get<int>() == 32);
    CHECK(backend.last_map_rgba == step0_rgba);

    input.step = 1;
    input.cursor.step = 1;
    input.cursor.latest = 1;
    input.series["loss"] = {{0.0}, {2.10}};
    bool epoch_reset_done = false;
    for (int b = 0; b < 6; ++b) {
        const auto out = step_frame();
        const int comp = input.states.at("completed").get<int>();
        if (comp < 100) {
            CHECK(backend.map_images == 1);
            CHECK(backend.last_map_rgba == step0_rgba);
            REQUIRE(out.commands.size() == 1u);
            answer(out.commands[0], 1, 0.92, 0);
        } else {
            CHECK(comp == 100);
            CHECK(backend.map_images == 1);
            CHECK(backend.map_w == 10);
            CHECK(backend.last_map_rgba != step0_rgba);
            CHECK(input.states.at("scan_step").get<int>() == 1);
            CHECK(input.states.at("score_step").get<int>() == 1);
            epoch_reset_done = true;
            break;
        }
    }
    CHECK(epoch_reset_done);
}
