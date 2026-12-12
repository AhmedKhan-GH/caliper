#include "caliper_codes.gen.h"
#include "ui/sternbild_theme.h"
#include "ui_piece/ui_imgui.h"
#include "ui_piece/ui_imgui_internal.h"
#include "ui_piece/ui_limits.h"
#include "ui_piece/ui_vm.h"

#include <Luau/Common.h>
#include <doctest/doctest.h>
#include <imgui.h>
#include <imgui_internal.h>
#include <implot.h>
#include <lua.h>
#include <lualib.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <string>
#include "test_clock.h"
#include <vector>

LUAU_DYNAMIC_FASTFLAG(LuauGcHeapShrinkFix)

namespace {

struct HeadlessImGui {
    ImGuiContext* imgui_ctx = nullptr;
    ImPlotContext* implot_ctx = nullptr;

    explicit HeadlessImGui(bool renderer_has_textures = false) {
        imgui_ctx = ImGui::CreateContext();
        ImGui::SetCurrentContext(imgui_ctx);
        ImGuiIO& io = ImGui::GetIO();
        io.DisplaySize = ImVec2(800.0f, 600.0f);
        io.DeltaTime = 1.0f / 60.0f;
        io.IniFilename = nullptr;
        io.Fonts->AddFontDefault();
        if (renderer_has_textures) {
            io.BackendFlags |= ImGuiBackendFlags_RendererHasTextures;
        } else {
            io.Fonts->Build();
        }
        implot_ctx = ImPlot::CreateContext();
        ImPlot::SetCurrentContext(implot_ctx);
    }

    ~HeadlessImGui() {
        if (implot_ctx)
            ImPlot::DestroyContext(implot_ctx);
        if (imgui_ctx)
            ImGui::DestroyContext(imgui_ctx);
    }

    void new_frame() {
        ImGuiIO& io = ImGui::GetIO();
        io.DisplaySize = ImVec2(800.0f, 600.0f);
        io.DeltaTime = 1.0f / 60.0f;
        ImGui::NewFrame();
    }

    void end_frame() {
        ImGui::Render();
        for (ImTextureData* texture : ImGui::GetPlatformIO().Textures) {
            if (texture->Status == ImTextureStatus_WantCreate || texture->Status == ImTextureStatus_WantUpdates) {
                texture->SetTexID(static_cast<ImTextureID>(reinterpret_cast<std::uintptr_t>(texture)));
                texture->SetStatus(ImTextureStatus_OK);
            }
        }
    }
};

struct ImGuiErrorCounter {
    ImGuiContext* ctx = nullptr;
    ImGuiErrorCallback prev_cb = nullptr;
    void* prev_ud = nullptr;
    bool prev_assert = true;
    int count = 0;
    std::string first_message;

    ImGuiErrorCounter() {
        ctx = ImGui::GetCurrentContext();
        if (ctx) {
            prev_cb = ctx->ErrorCallback;
            prev_ud = ctx->ErrorCallbackUserData;
            prev_assert = ctx->IO.ConfigErrorRecoveryEnableAssert;
            ctx->IO.ConfigErrorRecoveryEnableAssert = false;
            ctx->ErrorCallback = &on_error;
            ctx->ErrorCallbackUserData = this;
        }
    }

    ~ImGuiErrorCounter() {
        if (ctx) {
            ctx->ErrorCallback = prev_cb;
            ctx->ErrorCallbackUserData = prev_ud;
            ctx->IO.ConfigErrorRecoveryEnableAssert = prev_assert;
        }
    }

    static void on_error(ImGuiContext*, void* ud, const char* msg) {
        auto* self = static_cast<ImGuiErrorCounter*>(ud);
        if (!self)
            return;
        ++self->count;
        if (self->first_message.empty() && msg)
            self->first_message = msg;
    }
};

bool draw_data_has_color(const ImDrawData* dd, ImU32 color) {
    if (!dd)
        return false;
    for (int i = 0; i < dd->CmdListsCount; ++i) {
        const ImDrawList* dl = dd->CmdLists[i];
        if (!dl)
            continue;
        for (int v = 0; v < dl->VtxBuffer.Size; ++v) {
            if (dl->VtxBuffer[v].col == color)
                return true;
        }
    }
    return false;
}

bool draw_data_has_color_near(const ImDrawData* dd, ImU32 color, float min_x, float min_y) {
    if (!dd)
        return false;
    for (int i = 0; i < dd->CmdListsCount; ++i) {
        const ImDrawList* dl = dd->CmdLists[i];
        if (!dl)
            continue;
        for (int v = 0; v < dl->VtxBuffer.Size; ++v) {
            const ImDrawVert& vert = dl->VtxBuffer[v];
            if (vert.col == color && vert.pos.x >= min_x && vert.pos.y >= min_y)
                return true;
        }
    }
    return false;
}

struct VisibleColorOrder {
    bool found = false;
    std::size_t first_tri = 0;
    std::size_t last_tri = 0;
};

VisibleColorOrder draw_data_visible_color_order(const ImDrawData* dd, ImU32 color) {
    VisibleColorOrder res;
    if (!dd)
        return res;
    std::size_t seq = 0;
    for (int i = 0; i < dd->CmdListsCount; ++i) {
        const ImDrawList* dl = dd->CmdLists[i];
        if (!dl)
            continue;
        for (int c = 0; c < dl->CmdBuffer.Size; ++c) {
            const ImDrawCmd& cmd = dl->CmdBuffer[c];
            if (cmd.UserCallback != nullptr || cmd.ElemCount == 0)
                continue;
            for (unsigned int k = 0; k + 2 < cmd.ElemCount; k += 3) {
                ++seq;
                const ImDrawVert& v0 = dl->VtxBuffer[cmd.VtxOffset + dl->IdxBuffer[cmd.IdxOffset + k]];
                const ImDrawVert& v1 = dl->VtxBuffer[cmd.VtxOffset + dl->IdxBuffer[cmd.IdxOffset + k + 1]];
                const ImDrawVert& v2 = dl->VtxBuffer[cmd.VtxOffset + dl->IdxBuffer[cmd.IdxOffset + k + 2]];
                if (v0.col != color || v1.col != color || v2.col != color)
                    continue;
                const float x0 = std::max(cmd.ClipRect.x, std::min({v0.pos.x, v1.pos.x, v2.pos.x}));
                const float y0 = std::max(cmd.ClipRect.y, std::min({v0.pos.y, v1.pos.y, v2.pos.y}));
                const float x1 = std::min(cmd.ClipRect.z, std::max({v0.pos.x, v1.pos.x, v2.pos.x}));
                const float y1 = std::min(cmd.ClipRect.w, std::max({v0.pos.y, v1.pos.y, v2.pos.y}));
                if (x1 <= x0 || y1 <= y0)
                    continue;
                if (!res.found)
                    res.first_tri = seq;
                res.last_tri = seq;
                res.found = true;
            }
        }
    }
    return res;
}

}  // namespace

TEST_CASE("ui_piece: runaway guard unwinds partial draw, keeps last good frame, retries after GC, and shows error card on persistent fault") {
    HeadlessImGui ui;
    ImGuiErrorCounter errors;
    const caliper_ui::UiLookColors look = caliper_ui::sternbild_ui_look();

    SUBCASE("transient single-frame guard spike unwinds partial output, holds relocated last good frame, and recovers next frame") {
        const std::string src = R"luau(
--!strict
return {
    draw = function(ctx: UiContext): ()
        if ctx.frame == 2 then
            canvas.begin("bad", 200, 120)
            canvas.rect_filled(10, 10, 80, 40, 0xFF0000FF)
            -- Trip per-frame step guard mid-canvas on frame 2 only.
            local s = 0
            for i = 1, 50000 do
                s += i
            end
            canvas.finish()
            return
        end
        canvas.begin("good", 200, 120)
        canvas.rect_filled(12, 14, 60, 30, 0xFF228844)
        canvas.finish()
        ui.text("Healthy frame " .. tostring(ctx.frame))
    end,
}
)luau";

        caliper_ui::UiFrameLimits lim;
        lim.max_steps = 5000;
        lim.max_frame_ms = 100.0;

        caliper_ui::UiPanelHost host;
        host.set_piece("prog_transient_spike", "sha256:transient_spike", src, lim);
        REQUIRE_MESSAGE(host.diagnostic().ok(), host.diagnostic().code << ": " << host.diagnostic().message);

        // Frame 1: healthy, populates last good frame cache.
        ui.new_frame();
        ImGui::SetNextWindowPos(ImVec2(0.0f, 0.0f));
        ImGui::SetNextWindowSize(ImVec2(640.0f, 480.0f));
        ImGui::Begin("Recovery Host");
        caliper_ui::UiFrameInput in1;
        in1.panel_id = "p_rec";
        in1.frame = 1;
        const auto out1 = host.draw(ImVec2(20.0f, 30.0f), ImVec2(320.0f, 260.0f), in1, look);
        ImGui::End();
        ui.end_frame();

        CHECK_MESSAGE(out1.error.ok(), out1.error.code << ": " << out1.error.message);
        CHECK_FALSE(out1.error_card);
        CHECK_FALSE(out1.kept_last_good_frame);
        CHECK(draw_data_has_color(ImGui::GetDrawData(), 0xFF228844u));

        // Frame 2: shifts panel origin and trips step guard mid-canvas.
        // Expect: bogus red rect unwound, GC runs, relocated green last-good frame held, zero error card.
        ui.new_frame();
        ImGui::SetNextWindowPos(ImVec2(0.0f, 0.0f));
        ImGui::SetNextWindowSize(ImVec2(640.0f, 480.0f));
        ImGui::Begin("Recovery Host");
        caliper_ui::UiFrameInput in2;
        in2.panel_id = "p_rec";
        in2.frame = 2;
        const auto out2 = host.draw(ImVec2(120.0f, 90.0f), ImVec2(420.0f, 320.0f), in2, look);
        ImGui::End();
        ui.end_frame();

        CHECK_FALSE(out2.retried_after_gc);
        CHECK(out2.kept_last_good_frame);
        CHECK_FALSE(out2.error_card);
        CHECK(out2.error.code == caliper_codes::kProgramUiOverSteps);
        CHECK_FALSE(draw_data_has_color(ImGui::GetDrawData(), 0xFF0000FFu));
        CHECK(draw_data_has_color_near(ImGui::GetDrawData(), 0xFF228844u, 120.0f, 90.0f));

        // Frame 3: healthy again, resumes live drawing with zero error card.
        ui.new_frame();
        ImGui::SetNextWindowPos(ImVec2(0.0f, 0.0f));
        ImGui::SetNextWindowSize(ImVec2(640.0f, 480.0f));
        ImGui::Begin("Recovery Host");
        caliper_ui::UiFrameInput in3;
        in3.panel_id = "p_rec";
        in3.frame = 3;
        const auto out3 = host.draw(ImVec2(120.0f, 90.0f), ImVec2(420.0f, 320.0f), in3, look);
        ImGui::End();
        ui.end_frame();

        CHECK_MESSAGE(out3.error.ok(), out3.error.code << ": " << out3.error.message);
        CHECK_FALSE(out3.error_card);
        CHECK_FALSE(out3.kept_last_good_frame);
        CHECK(draw_data_has_color_near(ImGui::GetDrawData(), 0xFF228844u, 120.0f, 90.0f));
        CHECK_MESSAGE(errors.count == 0, errors.first_message);
    }

    SUBCASE("post-GC retry restores memory-limited content") {
        // Allow 768 KiB above the loaded VM heap, which includes the host modules.
        // One 32,768-slot array (512 KiB) fits, but two arrays exceed the cap before GC.
        // UiPanelHost collects dead_junk after frame 2, then retries on frame 3.
        const std::string src = R"luau(
--!strict
local dead_junk: { number }? = nil
return {
    draw = function(ctx: UiContext): ()
        if ctx.frame == 1 then
            dead_junk = table.create(32768, 1.0)
            ui.text("Warmup")
            return
        end
        dead_junk = nil
        local burst = table.create(32768, 2.0)
        ui.text("Recovered " .. tostring(#burst))
    end,
}
)luau";

        caliper_ui::UiFrameLimits lim;
        lim.max_frame_ms = 100.0;

        caliper_ui::UiPanelHost host;
        host.set_piece("prog_gc_recover", "sha256:gc_recover", src, lim);
        REQUIRE_MESSAGE(host.diagnostic().ok(), host.diagnostic().code << ": " << host.diagnostic().message);
        const std::size_t loaded_heap = host.current_memory_bytes();
        MESSAGE("GC recovery loaded heap: " << loaded_heap << " bytes");
        lim.max_memory_bytes = loaded_heap + 768 * 1024;
        host.set_piece("prog_gc_recover", "sha256:gc_recover", src, lim);
        REQUIRE_MESSAGE(host.diagnostic().ok(), host.diagnostic().code << ": " << host.diagnostic().message);

        // Frame 1: builds stash under budget.
        ui.new_frame();
        ImGui::SetNextWindowPos(ImVec2(0.0f, 0.0f));
        ImGui::SetNextWindowSize(ImVec2(480.0f, 360.0f));
        ImGui::Begin("GC Recover Host");
        caliper_ui::UiFrameInput in1;
        in1.frame = 1;
        const auto out1 = host.draw(ImVec2(10.0f, 20.0f), ImVec2(450.0f, 320.0f), in1, look);
        ImGui::End();
        ui.end_frame();
        REQUIRE_MESSAGE(out1.error.ok(), out1.error.code << ": " << out1.error.message);
        CHECK_FALSE(out1.retried_after_gc);

        // Frame 2: trips the memory guard, collects dead_junk, and holds the last good frame.
        ui.new_frame();
        ImGui::SetNextWindowPos(ImVec2(0.0f, 0.0f));
        ImGui::SetNextWindowSize(ImVec2(480.0f, 360.0f));
        ImGui::Begin("GC Recover Host");
        caliper_ui::UiFrameInput in2;
        in2.frame = 2;
        auto out2 = host.draw(ImVec2(10.0f, 20.0f), ImVec2(450.0f, 320.0f), in2, look);
        ImGui::End();
        ui.end_frame();

        CHECK(out2.error.code == caliper_codes::kProgramUiOverMemory);
        CHECK(out2.kept_last_good_frame);
        CHECK_FALSE(out2.error_card);
        CHECK_FALSE(out2.retried_after_gc);
        // Frame 3: retries after collection and restores the content.
        ui.new_frame();
        ImGui::SetNextWindowPos(ImVec2(0, 0));
        ImGui::SetNextWindowSize(ImVec2(480, 360));
        ImGui::Begin("Deferred Memory Retry");
        in2.frame = 3;
        out2 = host.draw(ImVec2(10, 20), ImVec2(450, 320), in2, look);
        ImGui::End();
        ui.end_frame();

        CHECK_MESSAGE(out2.error.ok(), out2.error.code << ": " << out2.error.message);
        CHECK_FALSE(out2.error_card);
        CHECK(out2.retried_after_gc);
        CHECK(out2.recovered_after_gc);
        CHECK_FALSE(out2.kept_last_good_frame);
        CHECK_MESSAGE(errors.count == 0, errors.first_message);
    }

    SUBCASE("persistent runaway shows error card after holding last good frame and post-GC retry") {
        const std::string src = R"luau(
--!strict
return {
    draw = function(ctx: UiContext): ()
        if ctx.frame >= 2 then
            while true do
            end
        end
        canvas.begin("ok", 180, 80)
        canvas.rect_filled(4, 4, 40, 20, 0xFF3377AA)
        canvas.finish()
    end,
}
)luau";

        caliper_ui::UiFrameLimits lim;
        lim.max_steps = 4000;
        lim.max_frame_ms = 100.0;

        caliper_ui::UiPanelHost host;
        host.set_piece("prog_persistent", "sha256:persistent", src, lim);
        REQUIRE_MESSAGE(host.diagnostic().ok(), host.diagnostic().code << ": " << host.diagnostic().message);

        // Frame 1: good frame.
        ui.new_frame();
        ImGui::SetNextWindowPos(ImVec2(0.0f, 0.0f));
        ImGui::SetNextWindowSize(ImVec2(480.0f, 360.0f));
        ImGui::Begin("Persistent Host");
        caliper_ui::UiFrameInput in1;
        in1.frame = 1;
        const auto out1 = host.draw(ImVec2(10.0f, 20.0f), ImVec2(450.0f, 320.0f), in1, look);
        ImGui::End();
        ui.end_frame();
        CHECK(out1.error.ok());
        CHECK_FALSE(out1.error_card);

        // Frame 2: first runaway breach keeps the last good frame and collects.
        ui.new_frame();
        ImGui::SetNextWindowPos(ImVec2(0.0f, 0.0f));
        ImGui::SetNextWindowSize(ImVec2(480.0f, 360.0f));
        ImGui::Begin("Persistent Host");
        caliper_ui::UiFrameInput in2;
        in2.frame = 2;
        const auto out2 = host.draw(ImVec2(10.0f, 20.0f), ImVec2(450.0f, 320.0f), in2, look);
        ImGui::End();
        ui.end_frame();
        CHECK_FALSE(out2.retried_after_gc);
        CHECK(out2.kept_last_good_frame);
        CHECK_FALSE(out2.error_card);
        CHECK(out2.error.code == caliper_codes::kProgramUiOverSteps);

        // Frame 3: still runaway after post-GC retry -> shows error card and latches.
        ui.new_frame();
        ImGui::SetNextWindowPos(ImVec2(0.0f, 0.0f));
        ImGui::SetNextWindowSize(ImVec2(480.0f, 360.0f));
        ImGui::Begin("Persistent Host");
        caliper_ui::UiFrameInput in3;
        in3.frame = 3;
        const auto out3 = host.draw(ImVec2(10.0f, 20.0f), ImVec2(450.0f, 320.0f), in3, look);
        ImGui::End();
        ui.end_frame();
        CHECK(out3.retried_after_gc);
        CHECK_FALSE(out3.kept_last_good_frame);
        CHECK(out3.error_card);
        CHECK(out3.error.code == caliper_codes::kProgramUiOverSteps);
        CHECK_MESSAGE(errors.count == 0, errors.first_message);
    }

    SUBCASE("frame between 16 ms quality rule and 100 ms guard keeps drawing and shows slow-frame mark") {
        // Default limits must separate the 16 ms quality budget from the 100 ms runaway guard.
        const caliper_ui::UiFrameLimits defaults;
        CHECK(defaults.quality_frame_ms == doctest::Approx(16.0));
        CHECK(defaults.max_frame_ms == doctest::Approx(100.0));

        ScopedUiClock clock(10);
        const std::string slow_src = R"luau(
return { draw = function(_ctx: UiContext): ()
    ui.text("Slow frame")
end }
)luau";

        caliper_ui::UiFrameLimits lim;
        // Keep the default 100 ms runaway guard and 16 ms quality rule, then adapt loop if needed.
        lim.quality_frame_ms = 16.0;
        lim.max_frame_ms = 100.0;

        caliper_ui::UiPanelHost host;
        host.set_piece("prog_slow_ok", "sha256:slow_ok", slow_src, lim);
        REQUIRE_MESSAGE(host.diagnostic().ok(), host.diagnostic().code << ": " << host.diagnostic().message);

        ui.new_frame();
        ImGui::SetNextWindowPos(ImVec2(0.0f, 0.0f));
        ImGui::SetNextWindowSize(ImVec2(480.0f, 360.0f));
        ImGui::Begin("Slow Frame Host");
        caliper_ui::UiFrameInput in;
        in.frame = 1;
        auto out = host.draw(ImVec2(10.0f, 20.0f), ImVec2(450.0f, 320.0f), in, look);
        ImGui::End();
        ui.end_frame();

        CHECK_MESSAGE(out.error.ok(), out.error.code << ": " << out.error.message);
        CHECK_FALSE(out.error_card);
        CHECK(out.slow_frame);
        CHECK(out.frame_ms < 100.0);
        CHECK(out.overlapping_text.empty());
        CHECK(draw_data_has_color(ImGui::GetDrawData(), sternbild::col::warning));
        CHECK_MESSAGE(errors.count == 0, errors.first_message);
    }

    SUBCASE("slow-frame mark draws inside child_dl after a full-panel opaque canvas.rect_filled") {
        ScopedUiClock clock(1);
        const std::string src = R"luau(
--!strict
return {
    draw = function(ctx: UiContext): ()
        canvas.begin("opaque_bg", ctx.width, ctx.height)
        canvas.rect_filled(0, 0, ctx.width, ctx.height, 0xFF223344)
        canvas.finish()
    end,
}
)luau";

        caliper_ui::UiFrameLimits lim;
        lim.quality_frame_ms = 0.001;
        lim.max_frame_ms = 100.0;

        caliper_ui::UiPanelHost host;
        host.set_piece("prog_slow_zorder", "sha256:slow_zorder", src, lim);
        REQUIRE_MESSAGE(host.diagnostic().ok(), host.diagnostic().code << ": " << host.diagnostic().message);

        ui.new_frame();
        ImGui::SetNextWindowPos(ImVec2(0.0f, 0.0f));
        ImGui::SetNextWindowSize(ImVec2(480.0f, 360.0f));
        ImGui::Begin("Slow Mark ZOrder Host");
        caliper_ui::UiFrameInput in;
        in.panel_id = "p_slow_z";
        in.frame = 1;
        in.flush_padding = true;
        const auto out = host.draw(ImVec2(16.0f, 24.0f), ImVec2(416.0f, 324.0f), in, look);
        ImGui::End();
        ui.end_frame();

        CHECK_MESSAGE(out.error.ok(), out.error.code << ": " << out.error.message);
        CHECK(out.slow_frame);
        const ImDrawData* dd = ImGui::GetDrawData();
        REQUIRE(dd != nullptr);

        // Locate the child draw list containing the full-panel opaque canvas rect (0xFF223344)
        // and verify the warning-colored slow-frame mark appears in that same child draw list
        // strictly AFTER the opaque canvas vertices (never behind it in the parent draw list).
        int child_dl_idx = -1;
        int last_canvas_vtx = -1;
        int first_warn_vtx = -1;
        bool warn_in_other_dl = false;
        for (int i = 0; i < dd->CmdListsCount; ++i) {
            const ImDrawList* dl = dd->CmdLists[i];
            if (!dl)
                continue;
            int local_canvas_last = -1;
            int local_warn_first = -1;
            for (int v = 0; v < dl->VtxBuffer.Size; ++v) {
                if (dl->VtxBuffer[v].col == 0xFF223344u)
                    local_canvas_last = v;
                if (dl->VtxBuffer[v].col == sternbild::col::warning && local_warn_first < 0)
                    local_warn_first = v;
            }
            if (local_canvas_last >= 0) {
                child_dl_idx = i;
                last_canvas_vtx = local_canvas_last;
                first_warn_vtx = local_warn_first;
            } else if (local_warn_first >= 0) {
                warn_in_other_dl = true;
            }
        }
        CHECK(child_dl_idx >= 0);
        CHECK(last_canvas_vtx >= 0);
        CHECK(first_warn_vtx > last_canvas_vtx);
        CHECK_FALSE(warn_in_other_dl);
        CHECK_MESSAGE(errors.count == 0, errors.first_message);
    }

    SUBCASE("scrolled child content survives deferred GC recovery") {
        const std::string src = R"luau(
--!strict
local dead_junk: { number }? = nil
return {
    draw = function(ctx: UiContext): ()
        if ctx.frame == 1 then
            dead_junk = table.create(32768, 1.0)
            ui.text("Warmup")
            return
        end
        ui.scroll("scroll_box", 280, 120, function(): ()
            canvas.begin("sc_canvas", 240, 60)
            canvas.rect_filled(4, 4, 80, 30, 0xFF44CC88)
            canvas.finish()
            dead_junk = nil
            local burst = table.create(32768, 2.0)
            ui.text("Scrolled recovered " .. tostring(#burst))
        end)
        if ui.begin_table("scroll_tbl", 1, { scroll_y = true, height = 60 }) then
            ui.table_setup_column("Col", 0)
            ui.table_next_row()
            ui.table_next_column()
            canvas.begin("tbl_canvas", 120, 24)
            canvas.rect_filled(2, 2, 40, 16, 0xFF8844CC)
            canvas.finish()
            ui.end_table()
        end
    end,
}
)luau";

        caliper_ui::UiFrameLimits lim;
        lim.max_frame_ms = 100.0;

        caliper_ui::UiPanelHost host;
        host.set_piece("prog_scroll_gc", "sha256:scroll_gc", src, lim);
        REQUIRE_MESSAGE(host.diagnostic().ok(), host.diagnostic().code << ": " << host.diagnostic().message);
        const std::size_t loaded_heap = host.current_memory_bytes();
        MESSAGE("Scrolled GC recovery loaded heap: " << loaded_heap << " bytes");
        // One 512 KiB array fits above the module baseline, but two arrays exceed the cap.
        lim.max_memory_bytes = loaded_heap + 768 * 1024;
        host.set_piece("prog_scroll_gc", "sha256:scroll_gc", src, lim);
        REQUIRE_MESSAGE(host.diagnostic().ok(), host.diagnostic().code << ": " << host.diagnostic().message);

        ui.new_frame();
        ImGui::SetNextWindowPos(ImVec2(0.0f, 0.0f));
        ImGui::SetNextWindowSize(ImVec2(480.0f, 360.0f));
        ImGui::Begin("Scroll GC Host");
        caliper_ui::UiFrameInput in1;
        in1.frame = 1;
        const auto out1 = host.draw(ImVec2(10.0f, 20.0f), ImVec2(450.0f, 320.0f), in1, look);
        ImGui::End();
        ui.end_frame();
        REQUIRE_MESSAGE(out1.error.ok(), out1.error.code << ": " << out1.error.message);
        CHECK_FALSE(out1.retried_after_gc);

        // Frame 2: trips the memory guard inside ui.scroll, restores child window state, and collects garbage.
        ui.new_frame();
        ImGui::SetNextWindowPos(ImVec2(0.0f, 0.0f));
        ImGui::SetNextWindowSize(ImVec2(480.0f, 360.0f));
        ImGui::Begin("Scroll GC Host");
        caliper_ui::UiFrameInput in2;
        in2.frame = 2;
        auto out2 = host.draw(ImVec2(10.0f, 20.0f), ImVec2(450.0f, 320.0f), in2, look);
        ImGui::End();
        ui.end_frame();

        CHECK(out2.error.code == caliper_codes::kProgramUiOverMemory);
        CHECK(out2.kept_last_good_frame);
        CHECK_FALSE(out2.error_card);
        CHECK_FALSE(out2.retried_after_gc);
        // Frame 3: retries ui.scroll after collection and restores the content.
        ui.new_frame();
        ImGui::SetNextWindowPos(ImVec2(0, 0));
        ImGui::SetNextWindowSize(ImVec2(480, 360));
        ImGui::Begin("Deferred Memory Retry");
        in2.frame = 3;
        out2 = host.draw(ImVec2(10, 20), ImVec2(450, 320), in2, look);
        ImGui::End();
        ui.end_frame();

        CHECK_MESSAGE(out2.error.ok(), out2.error.code << ": " << out2.error.message);
        CHECK(out2.retried_after_gc);
        CHECK(out2.recovered_after_gc);
        CHECK_FALSE(out2.error_card);
        CHECK(draw_data_has_color(ImGui::GetDrawData(), 0xFF44CC88u));
        CHECK(draw_data_has_color(ImGui::GetDrawData(), 0xFF8844CCu));
        CHECK_MESSAGE(errors.count == 0, errors.first_message);
    }

    SUBCASE("persistent program.ui_over_time bounds retries to 1 per frame with cache and <=2 without cache") {
        ScopedUiClock clock(20);
        // Case A: with a cached last good frame, Frame 2 runs 1 attempt and holds the cache,
        // Frame 3 runs 1 deferred post-GC retry and shows the error card (never 4 attempts).
        {
            const std::string src = R"luau(
--!strict
return {
    draw = function(ctx: UiContext): ()
        if ctx.frame >= 2 then
            while true do
            end
        end
        canvas.begin("ok", 180, 80)
        canvas.rect_filled(4, 4, 40, 20, 0xFF3377AA)
        canvas.finish()
    end,
}
)luau";

            caliper_ui::UiFrameLimits lim;
            lim.max_steps = 100'000'000;
            lim.max_frame_ms = 12.0;

            caliper_ui::UiPanelHost host;
            host.set_piece("prog_timeout_cached", "sha256:timeout_cached", src, lim);
            REQUIRE_MESSAGE(host.diagnostic().ok(), host.diagnostic().code << ": " << host.diagnostic().message);

            ui.new_frame();
            ImGui::SetNextWindowPos(ImVec2(0.0f, 0.0f));
            ImGui::SetNextWindowSize(ImVec2(480.0f, 360.0f));
            ImGui::Begin("Timeout Cached Host");
            caliper_ui::UiFrameInput in1;
            in1.frame = 1;
            const auto out1 = host.draw(ImVec2(10.0f, 20.0f), ImVec2(450.0f, 320.0f), in1, look);
            ImGui::End();
            ui.end_frame();
            REQUIRE(out1.error.ok());

            // Frame 2: single timeout attempt -> holds cached last good frame without same-frame retry.
            ui.new_frame();
            ImGui::SetNextWindowPos(ImVec2(0.0f, 0.0f));
            ImGui::SetNextWindowSize(ImVec2(480.0f, 360.0f));
            ImGui::Begin("Timeout Cached Host");
            caliper_ui::UiFrameInput in2;
            in2.frame = 2;
            const auto out2 = host.draw(ImVec2(10.0f, 20.0f), ImVec2(450.0f, 320.0f), in2, look);
            ImGui::End();
            ui.end_frame();
            CHECK(out2.error.code == caliper_codes::kProgramUiOverTime);
            CHECK_FALSE(out2.retried_after_gc);
            CHECK(out2.kept_last_good_frame);
            CHECK_FALSE(out2.error_card);
            CHECK(draw_data_has_color(ImGui::GetDrawData(), 0xFF3377AAu));

            // Frame 3: single deferred post-GC retry -> shows error card without another same-frame retry.
            ui.new_frame();
            ImGui::SetNextWindowPos(ImVec2(0.0f, 0.0f));
            ImGui::SetNextWindowSize(ImVec2(480.0f, 360.0f));
            ImGui::Begin("Timeout Cached Host");
            caliper_ui::UiFrameInput in3;
            in3.frame = 3;
            const auto out3 = host.draw(ImVec2(10.0f, 20.0f), ImVec2(450.0f, 320.0f), in3, look);
            ImGui::End();
            ui.end_frame();
            CHECK(out3.error.code == caliper_codes::kProgramUiOverTime);
            CHECK(out3.retried_after_gc);
            CHECK_FALSE(out3.kept_last_good_frame);
            CHECK(out3.error_card);
        }

        // Case B: without a cached last good frame, runs GC + 1 retry (<= 2 attempts) then error card.
        {
            const std::string src = R"luau(
--!strict
return {
    draw = function(_ctx: UiContext): ()
        while true do
        end
    end,
}
)luau";

            caliper_ui::UiFrameLimits lim;
            lim.max_steps = 100'000'000;
            lim.max_frame_ms = 12.0;

            caliper_ui::UiPanelHost host;
            host.set_piece("prog_timeout_uncached", "sha256:timeout_uncached", src, lim);
            REQUIRE_MESSAGE(host.diagnostic().ok(), host.diagnostic().code << ": " << host.diagnostic().message);

            ui.new_frame();
            ImGui::SetNextWindowPos(ImVec2(0.0f, 0.0f));
            ImGui::SetNextWindowSize(ImVec2(480.0f, 360.0f));
            ImGui::Begin("Timeout Uncached Host");
            caliper_ui::UiFrameInput in1;
            in1.frame = 1;
            const auto out1 = host.draw(ImVec2(10.0f, 20.0f), ImVec2(450.0f, 320.0f), in1, look);
            ImGui::End();
            ui.end_frame();
            CHECK(out1.error.code == caliper_codes::kProgramUiOverTime);
            CHECK(out1.retried_after_gc);
            CHECK_FALSE(out1.kept_last_good_frame);
            CHECK(out1.error_card);
        }
        CHECK_MESSAGE(errors.count == 0, errors.first_message);
    }

}

TEST_CASE("ui_piece: source and array guards are cumulative and survive pcall") {
    HeadlessImGui ui;
    for (const std::string operation : {
             "sources.tensor('x')", "sources.table('x')", "sources.resource('x')",
             "cmd.run('run.eval', {values={1,2}})",
             "canvas.begin('v',100,100); canvas.polyline({0,0,10,10}, theme.line); canvas.finish()",
             "canvas.begin('v',100,100); canvas.rect_filled(0,0,10,10,theme.line); canvas.finish()",
             "canvas.begin('v',100,100); canvas.push_transform(); canvas.push_transform(); canvas.finish()",
             "canvas.begin('v',100,100); canvas.begin_path(); canvas.move_to(0,0); canvas.begin_path(); canvas.move_to(1,1); canvas.finish()"}) {
        CAPTURE(operation);
        caliper_ui::UiFrameLimits limits;
        limits.max_tensor_values = 3;
        limits.max_table_rows = 3;
        limits.max_resource_elements = 3;
        limits.max_cmd_array_values = 3;
        limits.max_vector_path_points = 3;
        limits.max_vector_subpaths = 1;
        limits.max_vector_transform_depth = 1;
        if (operation.find("rect_filled") != std::string::npos) {
            limits.max_vector_primitives = 1;
            limits.max_vector_path_points = 128;
            limits.max_vector_subpaths = 128;
        }
        caliper_ui::UiPanelHost host;
        host.set_piece("cumulative", "h", "return {draw=function(ctx: UiContext) "
            "if ctx.frame > 1 then pcall(function() " + operation + "; " + operation +
            " end) end ui.text('Good frame') end}", limits);
        REQUIRE_MESSAGE(host.diagnostic().ok(), host.diagnostic().message);
        for (std::uint64_t frame = 1; frame <= 3; ++frame) {
            ui.new_frame();
            ImGui::SetNextWindowSize(ImVec2(480, 360));
            ImGui::SetNextWindowPos(ImVec2(0, 0));
            ImGui::Begin("Cumulative Guards");
            caliper_ui::UiFrameInput input;
            input.frame = frame;
            input.tensors["x"].values = {1, 2};
            input.tensors["x"].shape = {2};
            input.tables["x"].columns = {"value"};
            input.tables["x"].rows = {{1}, {2}};
            input.resources["x"].values = {1, 2};
            const auto out = host.draw(ImVec2(10, 20), ImVec2(450, 320), input, {});
            ImGui::End();
            ui.end_frame();
            if (frame == 1) REQUIRE(out.error.ok());
            else {
                CHECK(out.error.code == caliper_codes::kProgramUiOverLimits);
                CHECK(out.kept_last_good_frame == (frame == 2));
                CHECK(out.error_card == (frame == 3));
                CHECK(out.retried_after_gc == (frame == 3));
                const char* key = operation.find("sources.tensor") == 0 ? "tensor_values" :
                    operation.find("sources.table") == 0 ? "table_rows" :
                    operation.find("sources.resource") == 0 ? "resource_elements" :
                    operation.find("cmd.run") == 0 ? "cmd_array_values" :
                    operation.find("polyline") != std::string::npos ? "vector_path_points" : nullptr;
                if (key) {
                    REQUIRE(out.guard_usage.count(key) == 1);
                    CHECK(out.guard_usage.at(key).used == 4);
                    CHECK(out.guard_usage.at(key).ratio > 1.0);
                }
            }
        }
    }
}

TEST_CASE("ui_piece: texture retirement survives pool destruction until backend completion") {
    HeadlessImGui ui(true);
    ui.new_frame();
    auto pool = std::make_unique<caliper_ui::UiImageTexturePool>();
    const std::uint32_t pixels[4] = {0xff112233, 0xff112233, 0xff112233, 0xff112233};
    ImTextureData* texture = pool->acquire(2, 2, pixels);
    REQUIRE(texture != nullptr);
    texture->SetTexID(123);
    texture->SetStatus(ImTextureStatus_OK);
    ui.end_frame();
    pool.reset();
    CHECK(ImGui::GetCurrentContext()->UserTextures.contains(texture));
    CHECK(texture->WantDestroyNextFrame);
    ui.new_frame();
    ui.end_frame();
    REQUIRE(texture->Status == ImTextureStatus_WantDestroy);
    // The renderer completes destruction after the pool no longer exists.
    texture->SetTexID(ImTextureID_Invalid);
    texture->SetStatus(ImTextureStatus_Destroyed);
    ui.new_frame();
    CHECK_FALSE(ImGui::GetCurrentContext()->UserTextures.contains(texture));
    ui.end_frame();
}

TEST_CASE("ui_piece: pooled image textures stay intact while pinned by last_good_frame and do not duplicate on unwind") {
    HeadlessImGui ui(/*renderer_has_textures=*/true);
    ImGuiErrorCounter errors;
    const caliper_ui::UiLookColors look = caliper_ui::sternbild_ui_look();

    const std::string src = R"luau(
--!strict
return {
    draw = function(ctx: UiContext): ()
        local t = sources.tensor("img")
        if t == nil then
            return
        end
        ui.image("img256", t, { width = 256, height = 256, colormap = "greys", min = 0.0, max = 1.0 })
        if ctx.frame == 2 then
            local s = 0
            for i = 1, 50000 do
                s += i
            end
        end
    end,
}
)luau";

    auto find_user_image_tex = [](const ImDrawData* dd) -> ImTextureData* {
        if (!dd)
            return nullptr;
        for (int i = 0; i < dd->CmdListsCount; ++i) {
            const ImDrawList* dl = dd->CmdLists[i];
            if (!dl)
                continue;
            for (int c = 0; c < dl->CmdBuffer.Size; ++c) {
                const ImDrawCmd& cmd = dl->CmdBuffer[c];
                if (cmd.ElemCount > 0 && cmd.TexRef._TexData != nullptr &&
                    cmd.TexRef._TexData->Width == 256 && cmd.TexRef._TexData->Height == 256) {
                    return cmd.TexRef._TexData;
                }
            }
        }
        return nullptr;
    };

    caliper_ui::UiFrameLimits lim;
    lim.max_steps = 5000;
    lim.max_frame_ms = 100.0;

    caliper_ui::UiPanelHost host;
    host.set_piece("prog_img_pool_safe", "sha256:img_pool_safe", src, lim);
    REQUIRE_MESSAGE(host.diagnostic().ok(), host.diagnostic().code << ": " << host.diagnostic().message);

    // Frame 1: solid black 256x256 image (greys(0.0) == 0xFF000000).
    caliper_ui::UiTensorData t1;
    t1.shape = {256, 256};
    t1.dtype = "f32";
    t1.values.assign(256u * 256u, 0.0);

    ui.new_frame();
    ImGui::SetNextWindowPos(ImVec2(0.0f, 0.0f));
    ImGui::SetNextWindowSize(ImVec2(480.0f, 480.0f));
    ImGui::Begin("Pool Safety Host");
    caliper_ui::UiFrameInput in1;
    in1.frame = 1;
    in1.tensors["img"] = t1;
    auto out1 = host.draw(ImVec2(10.0f, 20.0f), ImVec2(320.0f, 340.0f), in1, look);
    ImGui::End();
    ui.end_frame();
    REQUIRE(out1.error.ok());
    REQUIRE(out1.loading);
    ui.new_frame();
    ImGui::SetNextWindowPos(ImVec2(0.0f, 0.0f));
    ImGui::SetNextWindowSize(ImVec2(480.0f, 480.0f));
    ImGui::Begin("Pool Safety Host");
    out1 = host.draw(ImVec2(10.0f, 20.0f), ImVec2(320.0f, 340.0f), in1, look);
    ImGui::End();
    ui.end_frame();
    REQUIRE_FALSE(out1.loading);

    ImTextureData* tex1 = find_user_image_tex(ImGui::GetDrawData());
    REQUIRE(tex1 != nullptr);
    std::uint32_t px1 = 0;
    std::memcpy(&px1, tex1->GetPixels(), sizeof(px1));
    CHECK(px1 == 0xFF000000u);

    // Frame 2: attempts to draw solid white 256x256 (greys(1.0) == 0xFFFFFFFF) then trips
    // step guard and replays last_good_frame before the deferred retry.
    // Expect: pinned tex1 still holds 0xFF000000, with one tentative texture.
    caliper_ui::UiTensorData t2;
    t2.shape = {256, 256};
    t2.dtype = "f32";
    t2.values.assign(256u * 256u, 1.0);

    const int textures_before_f2 = ImGui::GetPlatformIO().Textures.Size;
    ui.new_frame();
    ImGui::SetNextWindowPos(ImVec2(0.0f, 0.0f));
    ImGui::SetNextWindowSize(ImVec2(480.0f, 480.0f));
    ImGui::Begin("Pool Safety Host");
    caliper_ui::UiFrameInput in2;
    in2.frame = 2;
    in2.tensors["img"] = t2;
    const auto out2 = host.draw(ImVec2(10.0f, 20.0f), ImVec2(320.0f, 340.0f), in2, look);
    ImGui::End();
    ui.end_frame();

    CHECK_FALSE(out2.retried_after_gc);
    CHECK(out2.kept_last_good_frame);
    CHECK_FALSE(out2.error_card);
    ImTextureData* tex2 = find_user_image_tex(ImGui::GetDrawData());
    REQUIRE(tex2 == tex1);
    std::uint32_t px2 = 0;
    std::memcpy(&px2, tex2->GetPixels(), sizeof(px2));
    CHECK(px2 == 0xFF000000u);
    CHECK(ImGui::GetPlatformIO().Textures.Size <= textures_before_f2 + 1);
    CHECK_MESSAGE(errors.count == 0, errors.first_message);
}

TEST_CASE("ui_piece: host GPU render time in scene.finish() is excluded from Luau step_interrupt timer") {
    ScopedUiClock clock;
    struct SlowSceneBackend final : caliper_ui::UiBackend {
        ScopedUiClock& clock;
        explicit SlowSceneBackend(ScopedUiClock& c) : clock(c) {}
        int finish_calls = 0;
        void text(std::string_view, bool, bool) override {}
        bool button(std::string_view, float, float) override { return false; }
        std::pair<double, bool> slider(std::string_view, double v, double, double) override { return {v, false}; }
        std::pair<bool, bool> checkbox(std::string_view, bool v) override { return {v, false}; }
        bool plot_begin(std::string_view, const caliper_ui::UiPlotOptions&) override { return false; }
        void plot_line(std::string_view, const double*, const double*, std::size_t) override {}
        void plot_finish() override {}
        bool scene_begin(std::string_view, float, float, const caliper_ui::UiSceneOpts&) override { return true; }
        caliper_ui::UiSceneInput scene_finish() override {
            ++finish_calls;
            clock.advance(25);
            return caliper_ui::UiSceneInput{};
        }
    };

    const std::string src = R"luau(
--!strict
return {
    draw = function(_ctx: UiContext): ()
        if scene.begin("cold_gpu", 200, 160) then
            scene.finish()
        end
        -- Execute enough loop iterations after scene.finish() to hit step_interrupt (> 256 steps).
        local s = 0
        for i = 1, 2000 do
            s += i
        end
        ui.text(tostring(s))
    end,
}
)luau";

    caliper_ui::UiFrameLimits lim;
    lim.max_frame_ms = 10.0;
    lim.max_steps = 1'000'000;

    caliper_ui::UiVm vm;
    REQUIRE_MESSAGE(vm.load(src, lim), vm.diagnostic().code << ": " << vm.diagnostic().message);
    SlowSceneBackend backend(clock);
    caliper_ui::UiFrameInput input;
    const caliper_ui::UiFrameResult res = vm.frame(input, backend);
    CHECK_MESSAGE(res.ok(), res.error.code << ": " << res.error.message);
    CHECK(backend.finish_calls == 1);
    CHECK(res.frame_ms >= 20.0);
}

TEST_CASE("ui_piece: cmd.run accepts 3x512x512 Luau buffer and source slot without expanding JSON arrays") {
    const std::string src = R"luau(
--!strict
local buf = buffer.create(3 * 512 * 512 * 4)
buffer.writef32(buf, 0, 0.25)
buffer.writef32(buf, (3 * 512 * 512 - 1) * 4, 0.75)

return {
    draw = function(_ctx: UiContext): ()
        cmd.run("run.eval", { shape = { 3, 512, 512 }, buffer = buf })
        cmd.run("run.eval", { source = "rgb_512" })
    end,
}
)luau";

    struct NullBackend final : caliper_ui::UiBackend {
        void text(std::string_view, bool, bool) override {}
        bool button(std::string_view, float, float) override { return false; }
        std::pair<double, bool> slider(std::string_view, double v, double, double) override { return {v, false}; }
        std::pair<bool, bool> checkbox(std::string_view, bool v) override { return {v, false}; }
        bool plot_begin(std::string_view, const caliper_ui::UiPlotOptions&) override { return false; }
        void plot_line(std::string_view, const double*, const double*, std::size_t) override {}
        void plot_finish() override {}
    };

    caliper_ui::UiVm vm;
    REQUIRE_MESSAGE(vm.load(src), vm.diagnostic().code << ": " << vm.diagnostic().message);
    NullBackend backend;
    caliper_ui::UiFrameInput input;
    input.viewer_only = false;
    const caliper_ui::UiFrameResult res = vm.frame(input, backend);
    REQUIRE_MESSAGE(res.ok(), res.error.code << ": " << res.error.message);
    REQUIRE(res.commands.size() == 2);

    // First command: 3x512x512 binary buffer stays out of JSON args.
    CHECK(res.commands[0].name == "run.eval");
    CHECK(res.commands[0].args == nlohmann::json{{"shape", {3, 512, 512}}});
    REQUIRE(res.commands[0].buffers.count("buffer") == 1);
    const auto& bytes = res.commands[0].buffers.at("buffer");
    REQUIRE(bytes != nullptr);
    CHECK(bytes->size() == 3u * 512u * 512u * 4u);
    float f0 = 0.0f, f_last = 0.0f;
    std::memcpy(&f0, bytes->data(), sizeof(float));
    std::memcpy(&f_last, bytes->data() + (3u * 512u * 512u - 1u) * 4u, sizeof(float));
    CHECK(f0 == doctest::Approx(0.25f));
    CHECK(f_last == doctest::Approx(0.75f));
    CHECK(res.cmd_buffer_bytes_used == 3u * 512u * 512u * 4u);

    // Second command: source slot reference passes directly.
    CHECK(res.commands[1].name == "run.eval");
    CHECK(res.commands[1].args == nlohmann::json{{"source", "rgb_512"}});
    CHECK(res.commands[1].buffers.empty());

    // Oversized buffer past max_cmd_buffer_bytes trips program.ui_over_limits and reports tripping size (> 1.0).
    caliper_ui::UiFrameLimits tight;
    tight.max_cmd_buffer_bytes = 1024;
    caliper_ui::UiVm vm2;
    REQUIRE(vm2.load(src, tight));
    const caliper_ui::UiFrameResult over = vm2.frame(input, backend);
    CHECK_FALSE(over.ok());
    CHECK(over.error.code == caliper_codes::kProgramUiOverLimits);
    CHECK(over.cmd_buffer_bytes_used == 3u * 512u * 512u * 4u);
    REQUIRE(over.guard_usage.count("cmd_buffer_bytes") == 1);
    CHECK(over.guard_usage.at("cmd_buffer_bytes").used == 3u * 512u * 512u * 4u);
    CHECK(over.guard_usage.at("cmd_buffer_bytes").ratio > 1.0);

    // Oversized flat numeric array past max_cmd_array_values reports tripping size (> 1.0) in guard_usage.
    const std::string over_arr_src = R"luau(
--!strict
return {
    draw = function(_ctx: UiContext): ()
        local vals: { number } = table.create(24, 1.0)
        cmd.run("run.eval", { values = vals })
    end,
}
)luau";
    caliper_ui::UiFrameLimits tight_arr;
    tight_arr.max_cmd_array_values = 16;
    caliper_ui::UiVm vm3;
    REQUIRE(vm3.load(over_arr_src, tight_arr));
    const caliper_ui::UiFrameResult over_arr = vm3.frame(input, backend);
    CHECK_FALSE(over_arr.ok());
    CHECK(over_arr.cmd_array_values_max_used == 24u);
    REQUIRE(over_arr.guard_usage.count("cmd_array_values") == 1);
    CHECK(over_arr.guard_usage.at("cmd_array_values").used == 24u);
    CHECK(over_arr.guard_usage.at("cmd_array_values").ratio == doctest::Approx(24.0 / 16.0));
}

TEST_CASE("ui_piece: 256x256 map and 100,000-point script scene draw with zero refusal") {
    HeadlessImGui ui;
    ImGuiErrorCounter errors;
    const caliper_ui::UiLookColors look = caliper_ui::sternbild_ui_look();

    SUBCASE("256x256 heatmap and 256x256 ui.image draw cleanly from bound tensor") {
        const std::string src = R"luau(
--!strict
return {
    draw = function(_ctx: UiContext): ()
        local t = sources.tensor("map256")
        if t == nil then
            ui.text("missing")
            return
        end
        if plot.begin("heat256", { width = 260, height = 260 }) then
            plot.heatmap("cells", t, { colormap = "viridis", scale_min = 0.0, scale_max = 1.0 })
            plot.finish()
        end
        ui.image("img256", t, { width = 256, height = 256, colormap = "magma", min = 0.0, max = 1.0 })
    end,
}
)luau";

        caliper_ui::UiPanelHost host;
        host.set_piece("prog_map_256", "sha256:map_256", src);
        REQUIRE_MESSAGE(host.diagnostic().ok(), host.diagnostic().code << ": " << host.diagnostic().message);

        caliper_ui::UiTensorData td;
        td.shape = {256, 256};
        td.dtype = "f32";
        td.values.resize(256u * 256u);
        for (int y = 0; y < 256; ++y) {
            for (int x = 0; x < 256; ++x) {
                td.values[static_cast<std::size_t>(y) * 256u + static_cast<std::size_t>(x)] =
                    static_cast<double>(x + y) / 510.0;
            }
        }

        ui.new_frame();
        ImGui::SetNextWindowPos(ImVec2(0.0f, 0.0f));
        ImGui::SetNextWindowSize(ImVec2(640.0f, 640.0f));
        ImGui::Begin("Map256 Host");
        caliper_ui::UiFrameInput in;
        in.panel_id = "p_map256";
        in.frame = 1;
        in.tensors["map256"] = std::move(td);
        const auto out = host.draw(ImVec2(8.0f, 8.0f), ImVec2(620.0f, 620.0f), in, look);
        ImGui::End();
        ui.end_frame();

        CHECK_MESSAGE(out.error.ok(), out.error.code << ": " << out.error.message);
        CHECK_FALSE(out.error_card);
        REQUIRE(out.guard_usage.count("tensor_values") == 1);
        REQUIRE(out.guard_usage.count("heatmap_cells") == 1);
        REQUIRE(out.guard_usage.count("image_pixels") == 1);
        CHECK(out.guard_usage.at("tensor_values").used == 65536u);
        CHECK(out.guard_usage.at("heatmap_cells").used == 65536u);
        CHECK(out.guard_usage.at("image_pixels").used == 65536u);
        CHECK_MESSAGE(errors.count == 0, errors.first_message);
    }

    SUBCASE("100,000-point Luau script scene.points draws with zero refusal") {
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
                local t = (i - 1) / (N - 1)
                xs[i] = -0.8 + 1.6 * ((i * 2654435761 % 65536) / 65535.0)
                ys[i] = -0.8 + 1.6 * t
            end
            built = true
        end
        if scene.begin("cloud100k", 380, 320, { center_x = 0.0, center_y = 0.0, half_height = 1.0, interactive = false }) then
            scene.points("pts", {
                xs = xs,
                ys = ys,
                color = theme.accent,
                size = 2.0,
            })
            scene.finish()
        end
    end,
}
)luau";

        caliper_ui::UiPanelHost host;
        host.set_piece("prog_scene_100k", "sha256:scene_100k", src);
        REQUIRE_MESSAGE(host.diagnostic().ok(), host.diagnostic().code << ": " << host.diagnostic().message);

        ui.new_frame();
        ImGui::SetNextWindowPos(ImVec2(0.0f, 0.0f));
        ImGui::SetNextWindowSize(ImVec2(640.0f, 480.0f));
        ImGui::Begin("Scene100k Host");
        caliper_ui::UiFrameInput in;
        in.panel_id = "p_scene100k";
        in.frame = 1;
        const auto out = host.draw(ImVec2(8.0f, 8.0f), ImVec2(620.0f, 460.0f), in, look);
        ImGui::End();
        ui.end_frame();

        CHECK_MESSAGE(out.error.ok(), out.error.code << ": " << out.error.message);
        CHECK_FALSE(out.error_card);
        REQUIRE(out.guard_usage.count("scene_points") == 1);
        REQUIRE(out.guard_usage.count("steps") == 1);
        CHECK(out.guard_usage.at("scene_points").used == 100000u);
        CHECK(out.guard_usage.at("steps").used < caliper_ui::limits::kStepsMax);
        CHECK_MESSAGE(errors.count == 0, errors.first_message);
    }
}

TEST_CASE("ui_piece: last good frame includes nested areas in overlap order") {
    ScopedUiClock clock(1);
    HeadlessImGui ui;
    ImGuiErrorCounter errors;
    caliper_ui::UiFrameLimits lim;
    lim.max_steps = 5000;
    lim.quality_frame_ms = 0.000001;
    caliper_ui::UiPanelHost host;
    host.set_piece("area_cache", "h", R"luau(
return {draw = function(ctx: UiContext)
    ui.area('under', 0, 0, 1, 1, {order=0, padding=0}, function()
        canvas.begin('c', 200, 120)
        canvas.rect_filled(0, 0, 160, 100, 0xFF228844)
        canvas.finish()
    end)
    ui.area('over', 0, 0, 1, 1, {order=1, padding=0}, function()
        canvas.begin('c', 200, 120)
        canvas.rect_filled(0, 0, 80, 60, 0xFF886622)
        canvas.finish()
    end)
    if ctx.frame == 2 then
        local n = 0
        for i = 1, 50000 do n += i end
    end
end}
)luau", lim);
    REQUIRE_MESSAGE(host.diagnostic().ok(), host.diagnostic().message);
    for (std::uint64_t frame = 1; frame <= 2; ++frame) {
        ui.new_frame();
        ImGui::SetNextWindowPos(ImVec2(0, 0));
        ImGui::SetNextWindowSize(ImVec2(640, 480));
        ImGui::Begin("Area Cache");
        caliper_ui::UiFrameInput input;
        input.frame = frame;
        const auto out = host.draw(ImVec2(20, 30), ImVec2(320, 260), input, {});
        ImGui::End();
        ui.end_frame();
        if (frame == 2) {
            CHECK(out.kept_last_good_frame);
            CHECK_FALSE(out.error_card);
        }
        if (frame == 1) {
            CHECK(out.slow_frame);
            REQUIRE(ImGui::GetDrawData()->CmdListsCount > 0);
            const ImDrawList* top = ImGui::GetDrawData()->CmdLists.back();
            bool has_warning = false;
            for (const ImDrawVert& vertex : top->VtxBuffer)
                has_warning = has_warning || vertex.col == sternbild::col::warning;
            CHECK(has_warning);
        }
        CHECK(draw_data_has_color(ImGui::GetDrawData(), 0xFF228844));
        CHECK(draw_data_has_color(ImGui::GetDrawData(), 0xFF886622));
        std::vector<ImU32> colors;
        for (const ImDrawList* list : ImGui::GetDrawData()->CmdLists)
            for (const ImDrawVert& vertex : list->VtxBuffer)
                if ((vertex.col == 0xFF228844 || vertex.col == 0xFF886622) &&
                    (colors.empty() || colors.back() != vertex.col))
                    colors.push_back(vertex.col);
        REQUIRE(colors.size() == 2);
        CHECK(colors.front() == 0xFF228844);
        CHECK(colors.back() == 0xFF886622);
    }
    CHECK_MESSAGE(errors.count == 0, errors.first_message);
}

TEST_CASE("ui_piece: a kept frame holds the font atlas texture it samples until it is replaced or removed") {
    // When the atlas grows it asks to destroy the texture it replaced, and Dear ImGui frees that texture once the
    // backend destroyed it. A kept frame draws its commands again with that texture and its UVs, so the texture
    // must live while a kept frame samples it, and go once no kept frame does. Here the backend destroys a texture
    // as imgui_impl_wgpu and imgui_impl_metal do: in WantDestroy with UnusedFrames > 0.
    ScopedUiClock clock(1);
    HeadlessImGui ui(/*renderer_has_textures=*/true);
    ImGuiErrorCounter errors;
    caliper_ui::UiFrameLimits lim;
    lim.max_steps = 5000;
    lim.quality_frame_ms = 0.000001;
    auto host = std::make_unique<caliper_ui::UiPanelHost>();
    host->set_piece("atlas_hold", "h", R"luau(
return {draw = function(ctx: UiContext)
    ui.text("Kept frame " .. tostring(ctx.frame))
    if ctx.frame == 5 then
        local n = 0
        for i = 1, 50000 do n += i end
    end
end}
)luau", lim);
    REQUIRE_MESSAGE(host->diagnostic().ok(), host->diagnostic().message);
    auto sampled_texture = []() -> ImTextureData* {
        for (const auto* list : ImGui::GetDrawData()->CmdLists) {
            if (!list->_OwnerName || std::string_view(list->_OwnerName).find("##ui_piece_body") == std::string_view::npos)
                continue;
            for (const auto& cmd : list->CmdBuffer)
                if (cmd.ElemCount > 0 && cmd.TexRef._TexData) return cmd.TexRef._TexData;
        }
        return nullptr;
    };
    const auto& destination_textures = ImGui::GetCurrentContext()->UserTextures;
    caliper_ui::UiPanelDrawOutput out;
    // One frame: the piece, when there is one and it draws, then the backend's texture requests.
    auto frame = [&](std::uint64_t n, ImTextureData** grow_from = nullptr, bool draw_piece = true) {
        if (grow_from) {
            *grow_from = sampled_texture();
            REQUIRE(*grow_from != nullptr);
        }
        ui.new_frame();
        if (grow_from) {
            caliper_ui::UiPieceContextScope piece(*host);
            ImFontAtlas* atlas = ImGui::GetIO().Fonts;
            ImTextureData* old_atlas = atlas->TexData;
            CHECK((*grow_from)->UniqueID == old_atlas->UniqueID);
            ImFontAtlasTextureGrow(atlas);
            REQUIRE(atlas->TexData != old_atlas);
        }
        ImGui::SetNextWindowPos(ImVec2(0, 0));
        ImGui::SetNextWindowSize(ImVec2(640, 480));
        ImGui::Begin("Atlas Hold");
        if (host && draw_piece) {
            caliper_ui::UiFrameInput input;
            input.frame = n;
            out = host->draw(ImVec2(20, 30), ImVec2(320, 260), input, {});
        }
        ImGui::End();
        ImGui::Render();
        for (ImTextureData* texture : ImGui::GetPlatformIO().Textures) {
            if (texture->Status == ImTextureStatus_WantCreate || texture->Status == ImTextureStatus_WantUpdates) {
                texture->SetTexID(static_cast<ImTextureID>(reinterpret_cast<std::uintptr_t>(texture)));
                texture->SetStatus(ImTextureStatus_OK);
            } else if (texture->Status == ImTextureStatus_WantDestroy && texture->UnusedFrames > 0) {
                texture->SetTexID(ImTextureID_Invalid);
                texture->SetStatus(ImTextureStatus_Destroyed);
            }
        }
    };
    auto samples = [](const ImTextureData* texture) {
        int n = 0;
        for (const ImDrawList* list : ImGui::GetDrawData()->CmdLists)
            for (const ImDrawCmd& cmd : list->CmdBuffer)
                n += cmd.ElemCount > 0 && cmd.TexRef._TexData == texture;
        return n;
    };

    frame(1);
    // The atlas grows while the piece keeps frame 1's cached draw list; frames 3 and 4 pass the frame at which the
    // backend would destroy and NewFrame would free the replaced texture without the hold.
    ImTextureData* first = nullptr;
    frame(2, &first, /*draw_piece=*/false);
    frame(3, nullptr, /*draw_piece=*/false);
    frame(4, nullptr, /*draw_piece=*/false);
    // Frame 5 trips the step guard and replays the kept frame after the free frame: every drawn command must still
    // reference a texture listed by Dear ImGui, and the replayed frame still samples the replaced texture.
    frame(5);
    CHECK(out.kept_last_good_frame);
    CHECK(destination_textures.contains(first));
    if (destination_textures.contains(first)) CHECK(first->Status == ImTextureStatus_OK);
    int stale = 0;
    for (const ImDrawList* list : ImGui::GetDrawData()->CmdLists)
        for (const ImDrawCmd& cmd : list->CmdBuffer)
            if (cmd.ElemCount > 0 && cmd.TexRef._TexData)
                stale += !ImGui::GetPlatformIO().Textures.contains(cmd.TexRef._TexData);
    CHECK(stale == 0);
    CHECK(samples(first) > 0);
    // A good frame replaces the kept one; the texture's destroy request returns, the backend destroys it, and the
    // atlas lets it go.
    frame(6);
    CHECK_FALSE(out.kept_last_good_frame);
    for (std::uint64_t n = 7; n <= 8; ++n) frame(n);
    ui.new_frame();
    CHECK_FALSE(destination_textures.contains(first));
    ImGui::EndFrame();

    // A piece that is removed while its kept frame holds a replaced texture lets that texture go too. The atlas
    // grows in a frame where the piece does not draw, so its kept frame (of frame 8) still samples the old texture.
    ImTextureData* second = nullptr;
    frame(9, &second, /*draw_piece=*/false);
    frame(10, nullptr, /*draw_piece=*/false);
    CHECK(destination_textures.contains(second));
    if (destination_textures.contains(second)) CHECK(second->Status == ImTextureStatus_OK);
    host.reset();
    for (std::uint64_t n = 11; n <= 12; ++n) frame(n);
    ui.new_frame();
    CHECK_FALSE(destination_textures.contains(second));
    ImGui::EndFrame();
    CHECK_MESSAGE(errors.count == 0, errors.first_message);
}

TEST_CASE("ui_piece: a candidate frame that waits for its uploads draws with the atlas texture it sampled") {
    // The path of the browser failure: a piece's candidate frame waits for its uploads while the atlas grows, and is
    // shown when they finish, after the frame at which the replaced texture would have been freed. Every command
    // that the shown frame draws must sample a texture that Dear ImGui still lists.
    struct UploadProvider final : caliper_ui::UiSceneProvider {
        bool complete = false;
        std::function<bool()> end_panel_frame() override { return [this] { return complete; }; }
        BeginResult begin_viewport(std::string_view, std::string_view, ImVec2, ImVec2,
            const caliper_ui::UiSceneOpts&, const caliper_ui::UiCanvasInput&,
            const caliper_ui::UiLookColors&) override { return {}; }
        void stage_points(std::string_view, const caliper_ui::UiScenePoints&) override {}
        void stage_lines(std::string_view, const caliper_ui::UiSceneLines&) override {}
        std::pair<float, float> world_to_pixels(double, double, double) const override { return {}; }
        std::tuple<double, double, double> pixels_to_world(float, float, double) const override { return {}; }
        caliper_ui::UiSceneInput finish_viewport(ImDrawList*) override { return {}; }
        void abort_viewport() override {}
    } provider;
    HeadlessImGui ui(/*renderer_has_textures=*/true);
    caliper_ui::UiPanelHost host;
    host.set_scene_provider(&provider);
    host.set_piece("upload_atlas", "upload_atlas", R"luau(
--!strict
return { draw = function(ctx: UiContext): ()
    canvas.begin("candidate", 200, 120)
    canvas.rect_filled(10, 10, 80, 40, 0xFF228844)
    canvas.text(20, 70, "Candidate Label", theme.text)
    canvas.finish()
end }
)luau");
    REQUIRE_MESSAGE(host.diagnostic().ok(), host.diagnostic().message);
    const auto& destination_textures = ImGui::GetCurrentContext()->UserTextures;
    caliper_ui::UiFrameInput input;
    input.bound_sources = {{"texture", "texture", caliper::SourceState::ready, 4}};
    auto frame = [&](bool grow) {
        ui.new_frame();
        ImTextureData* replaced = nullptr;
        if (grow) {
            caliper_ui::UiPieceContextScope piece(host);
            ImFontAtlas* atlas = ImGui::GetIO().Fonts;
            ImTextureData* old_atlas = atlas->TexData;
            bool sampled = false;
            for (const ImDrawList* list : ImGui::GetDrawData()->CmdLists)
                for (const auto& cmd : list->CmdBuffer)
                    sampled |= cmd.ElemCount > 0 && cmd.TexRef._TexData == old_atlas;
            REQUIRE(sampled);
            for (auto* texture : destination_textures) {
                if (texture->UniqueID != old_atlas->UniqueID) continue;
                REQUIRE(replaced == nullptr);
                replaced = texture;
            }
            REQUIRE(replaced != nullptr);
            ImFontAtlasTextureGrow(atlas);
            REQUIRE(atlas->TexData != old_atlas);
        }
        ImGui::Begin("Upload Atlas");
        const auto out = host.draw(ImVec2(20, 30), ImVec2(620, 450), input, caliper_ui::sternbild_ui_look());
        ImGui::End();
        ImGui::Render();
        for (ImTextureData* texture : ImGui::GetPlatformIO().Textures) {
            if (texture->Status == ImTextureStatus_WantCreate || texture->Status == ImTextureStatus_WantUpdates) {
                texture->SetTexID(static_cast<ImTextureID>(reinterpret_cast<std::uintptr_t>(texture)));
                texture->SetStatus(ImTextureStatus_OK);
            } else if (texture->Status == ImTextureStatus_WantDestroy && texture->UnusedFrames > 0) {
                texture->SetTexID(ImTextureID_Invalid);
                texture->SetStatus(ImTextureStatus_Destroyed);
            }
        }
        return std::make_pair(out, replaced);
    };
    CHECK(frame(false).first.loading);   // the candidate waits for its uploads
    ImTextureData* first = frame(true).second;
    for (int n = 0; n < 3; ++n) CHECK(frame(false).first.loading);
    provider.complete = true;
    const auto shown = frame(false).first;
    CHECK_FALSE(shown.loading);
    CHECK(draw_data_has_color(ImGui::GetDrawData(), 0xFF228844u));
    // The shown frame's text samples the texture it was drawn with, which is still listed.
    int stale = 0, sampled = 0;
    for (const ImDrawList* list : ImGui::GetDrawData()->CmdLists)
        for (const ImDrawCmd& cmd : list->CmdBuffer) {
            if (cmd.ElemCount == 0 || !cmd.TexRef._TexData) continue;
            stale += !ImGui::GetPlatformIO().Textures.contains(cmd.TexRef._TexData);
            sampled += cmd.TexRef._TexData == first;
        }
    CHECK(stale == 0);
    CHECK(sampled > 0);
}

TEST_CASE("ui_piece: source fallback shares the image pool and preserves pinned pixels") {
    HeadlessImGui ui(true);
    caliper_ui::UiImageTexturePool pool;
    std::vector<float> data(64, 0.0f);
    caliper_ui::UiSourceImageRequest req;
    req.source.source_id = "map";
    req.source.serial = 1;
    req.source.shape = {8, 8};
    req.source.dtype = caliper_ui::UiRawDType::f32;
    req.source.data = reinterpret_cast<const std::uint8_t*>(data.data());
    req.source.byte_len = data.size() * sizeof(float);
    req.colormap = "greys";
    req.min_val = 0;
    req.max_val = 1;
    int w = 0, h = 0;
    pool.begin_frame();
    ImTextureData* good = pool.resolve("map", req, &w, &h);
    REQUIRE(good != nullptr);
    CHECK(w == 8);
    CHECK(h == 8);
    const auto original = *static_cast<const std::uint32_t*>(good->GetPixels());
    pool.end_frame(false, true);
    const auto bank = pool.source_texture_bank();

    std::fill(data.begin(), data.end(), 1.0f);
    req.source.serial = 2;
    pool.begin_frame();
    ImTextureData* tentative = pool.resolve("map", req, &w, &h);
    REQUIRE(tentative != nullptr);
    CHECK(tentative != good);
    CHECK(*static_cast<const std::uint32_t*>(good->GetPixels()) == original);
    CHECK(*static_cast<const std::uint32_t*>(tentative->GetPixels()) != original);

    // A failed attempt resets use flags and keeps the committed bank.
    pool.begin_frame();
    CHECK(pool.resolve("map", req, &w, &h) == tentative);
    pool.end_frame(true, false);
    CHECK(pool.source_texture_bank() == bank);
    CHECK(*static_cast<const std::uint32_t*>(good->GetPixels()) == original);

    // A direct RGBA image can reuse that same tentative allocation.
    pool.begin_frame();
    std::vector<std::uint32_t> pixels(64, 0xFF336699);
    CHECK(pool.acquire(8, 8, pixels.data()) == tentative);
    pool.begin_frame();
    CHECK(pool.resolve("map", req, &w, &h) == tentative);
    CHECK(*static_cast<const std::uint32_t*>(tentative->GetPixels()) != pixels.front());
}

TEST_CASE("ui_piece: control chrome restores style stacks after guard recovery") {
    HeadlessImGui ui;
    ImGuiErrorCounter errors;
    auto look = caliper_ui::sternbild_ui_look();
    look.ui_font = ImGui::GetIO().Fonts->Fonts[0];
    caliper_ui::UiFrameLimits limits;
    limits.max_widgets = 1;
    caliper_ui::UiPanelHost host;
    host.set_piece("control", "control", R"luau(
return {draw = function(ctx: UiContext)
    ui.text("First")
    if ctx.frame > 1 then ui.text("Overflow") end
end}
)luau", limits);
    REQUIRE_MESSAGE(host.diagnostic().ok(), host.diagnostic().message);
    for (int frame = 1; frame <= 3; ++frame) {
        ui.new_frame();
        ImGui::SetNextWindowPos(ImVec2(0, 0));
        ImGui::SetNextWindowSize(ImVec2(480, 360));
        ImGui::Begin("Control Host");
        const int colors = GImGui->ColorStack.Size;
        const int styles = GImGui->StyleVarStack.Size;
        const int fonts = GImGui->FontStack.Size;
        caliper_ui::UiFrameInput input;
        input.control_chrome = true;
        input.frame = frame;
        const auto out = host.draw(ImVec2(20, 40), ImVec2(440, 320), input, look);
        CHECK(GImGui->ColorStack.Size == colors);
        CHECK(GImGui->StyleVarStack.Size == styles);
        CHECK(GImGui->FontStack.Size == fonts);
        if (frame == 1) CHECK(out.error.ok());
        if (frame == 2) CHECK(out.kept_last_good_frame);
        if (frame == 3) CHECK(out.error_card);
        ImGui::End();
        ui.end_frame();
    }
    CHECK_MESSAGE(errors.count == 0, errors.first_message);
}

TEST_CASE("ui_piece: loading gate hides partial sources and swaps complete steps") {
    struct ExternalSources final : caliper_ui::UiSceneProvider {
        struct Snapshot : SourceSnapshot {
            std::vector<caliper::BoundSource> sources;
        };
        std::vector<caliper::BoundSource> sources;
        std::shared_ptr<const Snapshot> retained;
        bool borrowed = false;
        std::vector<caliper::BoundSource> panel_sources(std::string_view) const override {
            return borrowed ? std::vector<caliper::BoundSource>{} : sources;
        }
        std::vector<caliper::BoundSource> frame_sources() const override { return retained ? retained->sources : sources; }
        std::vector<caliper::BoundSource> current_sources(std::shared_ptr<const SourceSnapshot>) const override {
            return sources;
        }
        void begin_panel_frame() override { retained.reset(); }
        std::shared_ptr<const SourceSnapshot> snapshot_sources(std::string_view) const override {
            auto out = std::make_shared<Snapshot>();
            out->sources = frame_sources();
            return out;
        }
        void use_source_snapshot(std::shared_ptr<const SourceSnapshot> value) override {
            retained = std::static_pointer_cast<const Snapshot>(std::move(value));
        }
        BeginResult begin_viewport(std::string_view, std::string_view, ImVec2, ImVec2,
            const caliper_ui::UiSceneOpts&, const caliper_ui::UiCanvasInput&,
            const caliper_ui::UiLookColors&) override { return {}; }
        void stage_points(std::string_view, const caliper_ui::UiScenePoints&) override {}
        void stage_lines(std::string_view, const caliper_ui::UiSceneLines&) override {}
        std::pair<float, float> world_to_pixels(double, double, double) const override { return {}; }
        std::tuple<double, double, double> pixels_to_world(float, float, double) const override { return {}; }
        caliper_ui::UiSceneInput finish_viewport(ImDrawList*) override { return {}; }
        void abort_viewport() override {}
    } provider;
    bool external = false;
    SUBCASE("panel sources") {}
    SUBCASE("external program sources") { external = true; }
    SUBCASE("borrowed program sources") { external = true; provider.borrowed = true; }
    HeadlessImGui ui;
    caliper_ui::UiPanelHost host;
    if (external) host.set_scene_provider(&provider);
    host.set_piece("loading", "loading", R"luau(
--!strict
return { draw = function(ctx: UiContext): ()
    canvas.begin("step", 200, 120)
    canvas.rect_filled(10, 10, 80, 40, if ctx.step == 2 then 0xFF2266CC else 0xFF228844)
    canvas.finish()
    state.set("visible_step", ctx.step or 0)
    if ui.button("Resume") then cmd.run("run.pause", { op = "resume" }) end
end }
)luau");
    REQUIRE_MESSAGE(host.diagnostic().ok(), host.diagnostic().message);
    caliper_ui::UiFrameInput input;
    input.panel_id = "main";
    input.bound_sources = {{"left", "left", caliper::SourceState::ready, 1},
                           {"right", "right", caliper::SourceState::pending, {}}};
    auto draw = [&] {
        provider.sources = input.bound_sources;
        ui.new_frame();
        ImGui::SetNextWindowPos(ImVec2(0, 0));
        ImGui::SetNextWindowSize(ImVec2(640, 480));
        ImGui::Begin("Gate Host");
        auto frame_input = input;
        if (external) frame_input.bound_sources.clear();
        auto out = host.draw(ImVec2(20, 30), ImVec2(620, 450), frame_input, caliper_ui::sternbild_ui_look());
        ImGui::End();
        ui.end_frame();
        return out;
    };
    auto out = draw();
    CHECK(out.loading);
    CHECK(out.source_gate.ready == 1);
    CHECK(out.source_gate.total == 2);
    CHECK(out.state_writes.empty());
    CHECK_FALSE(draw_data_has_color(ImGui::GetDrawData(), 0xFF228844u));
    input.bound_sources[1] = {"right", "right", caliper::SourceState::ready, 1};
    input.step = 1;
    out = draw();
    CHECK_FALSE(out.loading);
    CHECK(out.shown_step == 1);
    CHECK(draw_data_has_color(ImGui::GetDrawData(), 0xFF228844u));
    input.bound_sources[0].step = 2;
    input.bound_sources[1] = {"right", "right", caliper::SourceState::pending, {}};
    input.step = 2;
    out = draw();
    CHECK(out.loading);
    CHECK(out.kept_last_good_frame);
    CHECK(out.shown_step == 1);
    REQUIRE(out.state_writes.size() == 1);
    CHECK(out.state_writes.front().value == 1);
    CHECK(draw_data_has_color(ImGui::GetDrawData(), 0xFF228844u));
    CHECK_FALSE(draw_data_has_color(ImGui::GetDrawData(), 0xFF2266CCu));
    const auto button = std::find_if(out.widgets.begin(), out.widgets.end(),
        [](const auto& widget) { return widget.label == "Resume"; });
    REQUIRE(button != out.widgets.end());
    ImGui::GetIO().AddMousePosEvent(button->rect[0] + button->rect[2] * 0.5f,
                                  button->rect[1] + button->rect[3] * 0.5f);
    draw();
    ImGui::GetIO().AddMouseButtonEvent(ImGuiMouseButton_Left, true);
    draw();
    ImGui::GetIO().AddMouseButtonEvent(ImGuiMouseButton_Left, false);
    out = draw();
    REQUIRE(out.commands.size() == 1);
    CHECK(out.commands.front().name == "run.pause");
    CHECK(out.commands.front().args["op"] == "resume");
    CHECK(out.shown_step == 1);
    // Own cadence: left@2 with right@1 swaps cleanly to shown_step 2.
    input.bound_sources[1] = {"right", "right", caliper::SourceState::ready, 1};
    out = draw();
    CHECK_FALSE(out.loading);
    CHECK(out.shown_step == 2);
    CHECK(draw_data_has_color(ImGui::GetDrawData(), 0xFF2266CCu));
    CHECK_FALSE(draw_data_has_color(ImGui::GetDrawData(), 0xFF228844u));
    input.bound_sources[1].step = 2;
    out = draw();
    CHECK_FALSE(out.loading);
    CHECK(out.shown_step == 2);
    // A backward cursor keeps the complete step 2 frame while step 1 arrives.
    input.cursor.live = false;
    input.cursor.step = 1;
    out = draw();
    CHECK(out.loading);
    CHECK(out.kept_last_good_frame);
    CHECK(out.shown_step == 2);
    // The kept frame says that it shows step 2 from this first held frame.
    CHECK(out.held_mark);
    CHECK(draw_data_has_color(ImGui::GetDrawData(), sternbild::col::status_wait));
    // The step 1 data arrives: the panel shows step 1 and the plate goes.
    const auto step_two = input.bound_sources;
    input.bound_sources = {{"left", "left", caliper::SourceState::ready, 1},
                           {"right", "right", caliper::SourceState::ready, 1}};
    out = draw();
    CHECK(out.shown_step == 1);
    CHECK_FALSE(out.held_mark);
    CHECK_FALSE(draw_data_has_color(ImGui::GetDrawData(), sternbild::col::status_wait));
    CHECK(draw_data_has_color(ImGui::GetDrawData(), 0xFF228844u));
    // Back at step 2, the plate is absent in the frame that shows the cursor's step.
    input.bound_sources = step_two;
    input.cursor.step = 2;
    out = draw();
    CHECK(out.shown_step == 2);
    CHECK_FALSE(out.held_mark);
    CHECK_FALSE(draw_data_has_color(ImGui::GetDrawData(), sternbild::col::status_wait));
    CHECK(draw_data_has_color(ImGui::GetDrawData(), 0xFF2266CCu));
    input.cursor.live = true;
    input.bound_sources[1].state = caliper::SourceState::unavailable;
    out = draw();
    CHECK(out.empty_state);
    CHECK(out.source_gate.missing == "right");
    CHECK_FALSE(out.kept_last_good_frame);
    CHECK_FALSE(draw_data_has_color(ImGui::GetDrawData(), 0xFF2266CCu));
}

TEST_CASE("ui_piece: on-demand bound source returns nil without empty state and emits run.eval") {
    HeadlessImGui ui;
    caliper_ui::UiPanelHost host;
    host.set_piece("on_demand", "on_demand", R"luau(
--!strict
return { draw = function(_ctx: UiContext): ()
    canvas.begin("eval_canvas", 200, 120)
    canvas.rect_filled(10, 10, 80, 40, 0xFF228844)
    canvas.finish()
    local probs = sources.tensor("eval_probs")
    ui.text(if probs then "Evaluated" else "Pending Eval")
    state.set("shown_reply", if probs then probs.values[1] else -1)
    if probs == nil then
        cmd.run("run.eval", { input = { 1.0, 0.0 } })
    end
end }
)luau");
    REQUIRE_MESSAGE(host.diagnostic().ok(), host.diagnostic().message);
    caliper_ui::UiFrameInput input;
    input.panel_id = "draw";
    input.bound_sources = {{"eval_probs", "eval_probs", caliper::SourceState::unavailable, {}, true}};
    ui.new_frame();
    ImGui::SetNextWindowPos(ImVec2(0, 0));
    ImGui::SetNextWindowSize(ImVec2(640, 480));
    ImGui::Begin("On-Demand Gate");
    const auto out = host.draw(ImVec2(20, 30), ImVec2(620, 450), input, caliper_ui::sternbild_ui_look());
    ImGui::End();
    ui.end_frame();
    CHECK_FALSE(out.empty_state);
    CHECK_FALSE(out.loading);
    CHECK(out.source_gate.complete());
    CHECK(out.missing_sources.empty());
    CHECK(out.empty_sources == std::vector<std::string>{"eval_probs"});
    CHECK(draw_data_has_color(ImGui::GetDrawData(), 0xFF228844u));
    REQUIRE(out.commands.size() == 1);
    CHECK(out.commands.front().name == "run.eval");
    auto draw = [&] {
        ui.new_frame();
        ImGui::SetNextWindowPos(ImVec2(0, 0));
        ImGui::SetNextWindowSize(ImVec2(640, 480));
        ImGui::Begin("On-Demand Gate");
        auto frame = host.draw(ImVec2(20, 30), ImVec2(620, 450), input, caliper_ui::sternbild_ui_look());
        ImGui::End();
        ui.end_frame();
        return frame;
    };
    auto shown_reply = [](const caliper_ui::UiPanelDrawOutput& frame) {
        for (const auto& write : frame.state_writes)
            if (write.id == "shown_reply") return write.value.get<double>();
        return -2.0;
    };
    // What the host gives the evaluation slot. The run stands at step 30, and a reply carries the step
    // of the model that answered it, so every reply here is stamped 30.
    auto serve = [&](bool reply) {
        if (reply) {
            input.bound_sources = {{"eval_probs", "eval_probs", caliper::SourceState::ready, 30, true}};
            input.tensors["eval_probs"] = {{1}, "f64", {30.0}};
        } else {
            input.bound_sources = {{"eval_probs", "eval_probs", caliper::SourceState::unavailable, {}, true}};
            input.tensors.erase("eval_probs");
        }
    };
    // While the cursor follows the run, the nil-gated piece asks once, and the reply replaces the nil.
    input.cursor.live = true;
    input.cursor.step = 30;
    serve(false);
    const auto asked = draw();
    CHECK(shown_reply(asked) == -1.0);
    REQUIRE(asked.commands.size() == 1);
    CHECK(asked.commands.front().name == "run.eval");
    serve(true);
    const auto answered = draw();
    CHECK(shown_reply(answered) == 30.0);
    CHECK(answered.commands.empty());
    // At a held cursor before step 30 the host gives the slot the newest reply, because an evaluation
    // source that states no history reads its newest reply at any cursor; at a held cursor the reply
    // gives the gate no step (test_resolve.cpp, "a held cursor reads the newest evaluation reply ...").
    // This test checks the piece side: the piece shows that reply, asks nothing, and its frame is
    // neither loading nor marked as held.
    for (const std::int64_t step : {10, 1}) {
        CAPTURE(step);
        input.cursor.live = false;
        input.cursor.step = step;
        for (int frame = 0; frame < 2; ++frame) {
            CAPTURE(frame);
            input.bound_sources = {{"eval_probs", "eval_probs", caliper::SourceState::ready, {}, true}};
            input.tensors["eval_probs"] = {{1}, "f64", {30.0}};
            const auto held = draw();
            CHECK(shown_reply(held) == 30.0);
            CHECK(held.commands.empty());
            CHECK_FALSE(held.loading);
            CHECK_FALSE(held.held_mark);
        }
    }
}

TEST_CASE("ui_piece: dynamic missing source cannot expose candidate pixels") {
    HeadlessImGui ui;
    caliper_ui::UiPanelHost host;
    host.set_piece("dynamic", "dynamic", R"luau(
--!strict
return { draw = function(ctx: UiContext): ()
    canvas.begin("partial", 200, 120)
    canvas.rect_filled(10, 10, 80, 40, 0xFF228844)
    canvas.finish()
    local value = sources.tensor("undeclared")
    ui.text(if value then "Present" else "Absent")
end }
)luau");
    REQUIRE_MESSAGE(host.diagnostic().ok(), host.diagnostic().message);
    ui.new_frame();
    ImGui::Begin("Dynamic Gate");
    const auto out = host.draw(ImVec2(20, 30), ImVec2(620, 450), {}, caliper_ui::sternbild_ui_look());
    ImGui::End();
    ui.end_frame();
    CHECK(out.empty_state);
    CHECK_FALSE(out.missing_sources.empty());
    CHECK_FALSE(draw_data_has_color(ImGui::GetDrawData(), 0xFF228844u));
}

TEST_CASE("ui_piece: upload completion precedes whole-frame publication") {
    struct UploadProvider final : caliper_ui::UiSceneProvider {
        bool complete = false;
        std::function<bool()> end_panel_frame() override { return [this] { return complete; }; }
        BeginResult begin_viewport(std::string_view, std::string_view, ImVec2, ImVec2,
            const caliper_ui::UiSceneOpts&, const caliper_ui::UiCanvasInput&,
            const caliper_ui::UiLookColors&) override { return {}; }
        void stage_points(std::string_view, const caliper_ui::UiScenePoints&) override {}
        void stage_lines(std::string_view, const caliper_ui::UiSceneLines&) override {}
        std::pair<float, float> world_to_pixels(double, double, double) const override { return {}; }
        std::tuple<double, double, double> pixels_to_world(float, float, double) const override { return {}; }
        caliper_ui::UiSceneInput finish_viewport(ImDrawList*) override { return {}; }
        void abort_viewport() override {}
    } provider;
    HeadlessImGui ui;
    caliper_ui::UiPanelHost host;
    host.set_scene_provider(&provider);
    host.set_piece("upload", "upload", R"luau(
--!strict
return { draw = function(ctx: UiContext): ()
    canvas.begin("candidate", 200, 120)
    canvas.rect_filled(10, 10, 80, 40, if ctx.step == 5 then 0xFF2266CC else 0xFF228844)
    canvas.text(190, 70, "Clipped Candidate Label", theme.text)
    canvas.finish()
    state.set("visible_step", ctx.step or 0)
end }
)luau");
    REQUIRE_MESSAGE(host.diagnostic().ok(), host.diagnostic().message);
    caliper_ui::UiFrameInput input;
    input.bound_sources = {{"texture", "texture", caliper::SourceState::ready, 4}};
    auto draw = [&] {
        ui.new_frame();
        ImGui::Begin("Upload Gate");
        auto out = host.draw(ImVec2(20, 30), ImVec2(620, 450), input, caliper_ui::sternbild_ui_look());
        ImGui::End();
        ui.end_frame();
        return out;
    };
    for (int frame = 0; frame < 3; ++frame) {
        const auto out = draw();
        CHECK(out.loading);
        CHECK(out.state_writes.empty());
        CHECK(host.frames_drawn() == 0);
        CHECK_FALSE(draw_data_has_color(ImGui::GetDrawData(), 0xFF228844u));
    }
    provider.complete = true;
    const auto out = draw();
    CHECK_FALSE(out.loading);
    CHECK(out.shown_step == 4);
    CHECK(out.state_writes.size() == 1);
    CHECK(host.frames_drawn() == 1);
    CHECK(draw_data_has_color(ImGui::GetDrawData(), 0xFF228844u));
    CHECK_FALSE(out.clipped_text.empty());
    provider.complete = false;
    input.bound_sources.front().step = 5;
    CHECK(draw().loading);
    // The live upload stays incomplete while the cursor returns to the resident step.
    input.bound_sources.front().step = 4;
    const auto scrub = draw();
    CHECK_FALSE(scrub.loading);
    CHECK_FALSE(scrub.kept_last_good_frame);
    CHECK(scrub.shown_step == 4);
    REQUIRE(scrub.state_writes.size() == 1);
    CHECK(scrub.state_writes.front().value == 4);
    CHECK(draw_data_has_color(ImGui::GetDrawData(), 0xFF228844u));
    CHECK_FALSE(draw_data_has_color(ImGui::GetDrawData(), 0xFF2266CCu));
}

// An evaluation source that states no history reads its newest reply at any cursor, so the resolver
// gives it no gate step at any cursor (test_resolve.cpp, "a held cursor reads the newest evaluation
// reply ..."). Its content does not depend on the cursor: when the cursor holds, the panel makes no new
// frame for it, and its shown frame carries no held mark, also while an upload is still pending.
TEST_CASE("ui_piece: a newest evaluation reply keeps its frame unmarked when the cursor holds") {
    struct UploadProvider final : caliper_ui::UiSceneProvider {
        bool complete = true;
        std::function<bool()> end_panel_frame() override { return [this] { return complete; }; }
        BeginResult begin_viewport(std::string_view, std::string_view, ImVec2, ImVec2,
            const caliper_ui::UiSceneOpts&, const caliper_ui::UiCanvasInput&,
            const caliper_ui::UiLookColors&) override { return {}; }
        void stage_points(std::string_view, const caliper_ui::UiScenePoints&) override {}
        void stage_lines(std::string_view, const caliper_ui::UiSceneLines&) override {}
        std::pair<float, float> world_to_pixels(double, double, double) const override { return {}; }
        std::tuple<double, double, double> pixels_to_world(float, float, double) const override { return {}; }
        caliper_ui::UiSceneInput finish_viewport(ImDrawList*) override { return {}; }
        void abort_viewport() override {}
    } provider;
    HeadlessImGui ui;
    caliper_ui::UiPanelHost host;
    host.set_scene_provider(&provider);
    host.set_piece("newest", "newest", R"luau(
--!strict
return { draw = function(_ctx: UiContext): ()
    local probs = sources.tensor("probs")
    canvas.begin("reply", 200, 120)
    canvas.rect_filled(10, 10, 80, 40, if probs and probs.values[1] == 2 then 0xFF2266CC else 0xFF228844)
    canvas.finish()
    state.set("shown_reply", if probs then probs.values[1] else -1)
end }
)luau");
    REQUIRE_MESSAGE(host.diagnostic().ok(), host.diagnostic().message);
    caliper_ui::UiFrameInput input;
    // The reply that answered at step 48, as the resolver gives it: ready, on demand, no gate step.
    input.bound_sources = {{"eval_reply", "probs", caliper::SourceState::ready, {}, true}};
    input.tensors["probs"] = {{1}, "f64", {1.0}};
    input.source_revision = 1;
    input.cursor.live = true;
    input.cursor.step = 48;
    auto draw = [&] {
        ui.new_frame();
        ImGui::Begin("Newest Reply");
        auto out = host.draw(ImVec2(20, 30), ImVec2(620, 450), input, caliper_ui::sternbild_ui_look());
        ImGui::End();
        ui.end_frame();
        return out;
    };
    // The first frame is published in the second draw.
    draw();
    auto live = draw();
    REQUIRE_FALSE(live.loading);
    CHECK(draw_data_has_color(ImGui::GetDrawData(), 0xFF228844u));
    // The cursor holds at step 20 while an upload of the scene provider is still pending.
    provider.complete = false;
    input.cursor.live = false;
    input.cursor.step = 20;
    for (int frame = 0; frame < 3; ++frame) {
        CAPTURE(frame);
        const auto held = draw();
        CHECK_FALSE(held.held_mark);
        CHECK_FALSE(held.loading);
        CHECK(draw_data_has_color(ImGui::GetDrawData(), 0xFF228844u));
    }
    // A new reply at the held cursor makes a new frame; while it uploads, the shown frame stays unmarked.
    input.tensors["probs"] = {{1}, "f64", {2.0}};
    input.source_revision = 2;
    const auto arriving = draw();
    CHECK_FALSE(arriving.held_mark);
    provider.complete = true;
    const auto answered = draw();
    CHECK_FALSE(answered.loading);
    CHECK_FALSE(answered.held_mark);
    CHECK(draw_data_has_color(ImGui::GetDrawData(), 0xFF2266CCu));
}

// A panel that mixes a timed source with a newest evaluation reply takes its gate step from the timed
// source. A move of the cursor to another step of that source is a real step change: while the new
// frame uploads, the panel keeps its frame and marks it with the step it shows.
TEST_CASE("ui_piece: a panel that mixes a timed source with a newest reply holds on a real step change") {
    struct UploadProvider final : caliper_ui::UiSceneProvider {
        bool complete = true;
        std::function<bool()> end_panel_frame() override { return [this] { return complete; }; }
        BeginResult begin_viewport(std::string_view, std::string_view, ImVec2, ImVec2,
            const caliper_ui::UiSceneOpts&, const caliper_ui::UiCanvasInput&,
            const caliper_ui::UiLookColors&) override { return {}; }
        void stage_points(std::string_view, const caliper_ui::UiScenePoints&) override {}
        void stage_lines(std::string_view, const caliper_ui::UiSceneLines&) override {}
        std::pair<float, float> world_to_pixels(double, double, double) const override { return {}; }
        std::tuple<double, double, double> pixels_to_world(float, float, double) const override { return {}; }
        caliper_ui::UiSceneInput finish_viewport(ImDrawList*) override { return {}; }
        void abort_viewport() override {}
    } provider;
    HeadlessImGui ui;
    caliper_ui::UiPanelHost host;
    host.set_scene_provider(&provider);
    host.set_piece("mixed", "mixed", R"luau(
--!strict
return { draw = function(_ctx: UiContext): ()
    local left = sources.tensor("left")
    local probs = sources.tensor("probs")
    canvas.begin("mixed", 200, 120)
    canvas.rect_filled(10, 10, 80, 40, if left and left.values[1] == 20 then 0xFF2266CC else 0xFF228844)
    canvas.finish()
    state.set("shown_reply", if probs then probs.values[1] else -1)
end }
)luau");
    REQUIRE_MESSAGE(host.diagnostic().ok(), host.diagnostic().message);
    caliper_ui::UiFrameInput input;
    input.bound_sources = {{"left", "left", caliper::SourceState::ready, 48},
                           {"eval_reply", "probs", caliper::SourceState::ready, {}, true}};
    input.tensors["left"] = {{1}, "f64", {48.0}};
    input.tensors["probs"] = {{1}, "f64", {1.0}};
    input.source_revision = 1;
    input.cursor.live = true;
    input.cursor.step = 48;
    auto draw = [&] {
        ui.new_frame();
        ImGui::Begin("Mixed Panel");
        auto out = host.draw(ImVec2(20, 30), ImVec2(620, 450), input, caliper_ui::sternbild_ui_look());
        ImGui::End();
        ui.end_frame();
        return out;
    };
    auto live = draw();
    REQUIRE_FALSE(live.loading);
    CHECK(live.shown_step == 48);
    // The cursor holds at step 20, where the timed source has another value, while an upload is pending.
    provider.complete = false;
    input.cursor.live = false;
    input.cursor.step = 20;
    input.bound_sources[0].step = 20;
    input.tensors["left"] = {{1}, "f64", {20.0}};
    input.source_revision = 2;
    const auto held = draw();
    CHECK(held.loading);
    CHECK(held.kept_last_good_frame);
    CHECK(held.held_mark);
    CHECK(held.shown_step == 48);
    provider.complete = true;
    const auto shown = draw();
    CHECK_FALSE(shown.loading);
    CHECK_FALSE(shown.held_mark);
    CHECK(shown.shown_step == 20);
    CHECK(draw_data_has_color(ImGui::GetDrawData(), 0xFF2266CCu));
}

TEST_CASE("ui_piece: upload promotion releases previous texture pins") {
    HeadlessImGui ui(true);
    caliper_ui::UiImageTexturePool pool;
    auto shown = std::make_shared<int>(1);
    std::weak_ptr<int> retired = shown;
    pool.begin_frame();
    pool.retain_source_texture(shown);
    pool.end_frame(false, true);
    shown.reset();
    pool.begin_frame();
    pool.retain_source_texture(std::make_shared<int>(2));
    pool.end_frame(true, true);
    CHECK_FALSE(retired.expired());
    pool.promote_pending();
    CHECK(retired.expired());
}

TEST_CASE("ui_piece: UiVm enables LuauGcHeapShrinkFix before VM creation") {
    struct NoopUiBackend final : caliper_ui::UiBackend {
        void text(std::string_view, bool, bool) override {}
        bool button(std::string_view, float, float) override { return false; }
        std::pair<double, bool> slider(std::string_view, double v, double, double) override { return {v, false}; }
        std::pair<bool, bool> checkbox(std::string_view, bool v) override { return {v, false}; }
        bool plot_begin(std::string_view, const caliper_ui::UiPlotOptions&) override { return false; }
        void plot_line(std::string_view, const double*, const double*, std::size_t) override {}
        void plot_finish() override {}
    };

    SUBCASE("UiVm full GC shrink and post-shrink frames") {
        // Drives the pinned Luau 0.748 Conformance.test.cpp:3509-3542 table counts
        // through UiVm::frame and UiVm::collect_garbage under default UiFrameLimits{}.
        const std::string src = R"luau(
--!strict
local persistent: { { number } } = {}
local scratch: { { number } } = {}
return {
    draw = function(ctx: UiContext): ()
        if ctx.frame == 1 then
            for i = 1, 10000 do
                persistent[i] = { i }
            end
        elseif ctx.frame >= 2 and ctx.frame <= 6 then
            local offset = (ctx.frame - 2) * 20000
            for i = 1, 20000 do
                scratch[offset + i] = { i }
            end
        elseif ctx.frame == 7 then
            scratch = {}
        else
            local transient: { { number } } = {}
            for i = 1, 1000 do
                transient[i] = { i }
            end
        end
        ui.text("Frame " .. tostring(ctx.frame))
    end,
}
)luau";

        caliper_ui::UiVm vm;
        REQUIRE_MESSAGE(vm.load(src), vm.diagnostic().code << ": " << vm.diagnostic().message);
        CHECK(DFFlag::LuauGcHeapShrinkFix.value);

        NoopUiBackend backend;
        caliper_ui::UiFrameInput in;

        in.frame = 1;
        const auto f1 = vm.frame(in, backend);
        REQUIRE_MESSAGE(f1.ok(), f1.error.code << ": " << f1.error.message);
        const std::size_t baseline_bytes = vm.current_memory_bytes();

        for (std::uint64_t frame = 2; frame <= 7; ++frame) {
            CAPTURE(frame);
            in.frame = frame;
            const auto res = vm.frame(in, backend);
            REQUIRE_MESSAGE(res.ok(), res.error.code << ": " << res.error.message);
            REQUIRE_MESSAGE(vm.diagnostic().ok(), vm.diagnostic().code << ": " << vm.diagnostic().message);
        }

        const std::size_t pre_full_gc_bytes = vm.current_memory_bytes();
        CHECK(pre_full_gc_bytes > baseline_bytes);

        const std::size_t live_after_full_gc = vm.collect_garbage();
        CHECK(live_after_full_gc > 0);
        CHECK_MESSAGE(vm.diagnostic().ok(), vm.diagnostic().code << ": " << vm.diagnostic().message);

        const std::size_t post_full_gc_bytes = vm.current_memory_bytes();
        CHECK(post_full_gc_bytes < pre_full_gc_bytes);

        // Exceed VM/src/lgc.cpp:1407 durationthreshold = 1e-3 s (Conformance.test.cpp:3530).
        double start = lua_clock();
        while (lua_clock() - start < 0.002) {
        }

        constexpr std::uint64_t kFirstPostShrinkFrame = 8;
        const std::uint64_t last_post_shrink_frame =
            kFirstPostShrinkFrame + static_cast<std::uint64_t>(caliper_ui::limits::kLintHeapSampleFrames) - 1;
        for (std::uint64_t frame = kFirstPostShrinkFrame; frame <= last_post_shrink_frame; ++frame) {
            CAPTURE(frame);
            in.frame = frame;
            const auto res = vm.frame(in, backend);
            CHECK_MESSAGE(res.ok(), res.error.code << ": " << res.error.message);
            CHECK_MESSAGE(vm.diagnostic().ok(), vm.diagnostic().code << ": " << vm.diagnostic().message);
            if (frame < last_post_shrink_frame) {
                // Advance lua_clock() by one production frame period (UiFrameInput::dt, ui_vm.h:334)
                // between post-shrink frames so incremental marking spans realistic frame intervals.
                start = lua_clock();
                while (lua_clock() - start < static_cast<double>(in.dt)) {
                }
            }
        }
    }

    SUBCASE("upstream ApiAllocationRateAfterFullGC allocation-rate property") {
        // Trigger UiVm::load so DFFlag::LuauGcHeapShrinkFix activation depends solely on UiVm.
        const std::string minimal_src = R"luau(
--!strict
return {
    draw = function(ctx: UiContext): ()
        ui.text("ok")
    end,
}
)luau";

        caliper_ui::UiVm vm;
        REQUIRE_MESSAGE(vm.load(minimal_src), vm.diagnostic().code << ": " << vm.diagnostic().message);
        CHECK(DFFlag::LuauGcHeapShrinkFix.value);

        // Published upstream Luau 0.748 Conformance.test.cpp:3505-3545 procedure.
        std::unique_ptr<lua_State, void (*)(lua_State*)> state(luaL_newstate(), lua_close);
        lua_State* L = state.get();
        REQUIRE(L != nullptr);

        lua_createtable(L, 0, 0);
        for (int i = 1; i <= 10000; ++i) {
            lua_createtable(L, 1, 0);
            lua_rawseti(L, -2, i);
        }

        lua_createtable(L, 0, 0);
        for (int i = 1; i <= 100000; ++i) {
            lua_createtable(L, 1, 0);
            lua_rawseti(L, -2, i);
        }
        lua_pop(L, 1);

        lua_gc(L, LUA_GCCOLLECT, 0);

        double start = lua_clock();
        while (lua_clock() - start < 0.002) {
        }

        const std::int64_t idle_rate = lua_allocationrate(L);
        CHECK(idle_rate == 0);

        lua_createtable(L, 0, 0);
        for (int i = 1; i <= 1000; ++i) {
            lua_createtable(L, 1, 0);
            lua_rawseti(L, -2, i);
        }

        const std::int64_t active_rate = lua_allocationrate(L);
        CHECK(active_rate > 0);
        CHECK(active_rate < std::numeric_limits<std::int64_t>::max());
    }
}

TEST_CASE("ui_piece: ui.scan_progress keeps the last good frame and draws a thin recompute bar above cached content") {
    for (const bool flush_padding : {false, true}) {
        CAPTURE(flush_padding);
        HeadlessImGui ui;
        caliper_ui::UiPanelHost host;
        host.set_piece("scan_recompute", "scan_recompute", R"luau(
--!strict
return {
    draw = function(_ctx: UiContext): ()
        local done = state_typed.int("done", 0)
        local total = state_typed.int("total", 4)
        local color = state_typed.int("color", 0xFF228844)
        ui.scan_progress(done, total)
        local w, h = ui.avail_size()
        canvas.begin("stage", w, h)
        canvas.rect_filled(0, 0, w, h, color)
        canvas.finish()
    end,
}
)luau");
        REQUIRE_MESSAGE(host.diagnostic().ok(), host.diagnostic().message);

        caliper_ui::UiFrameInput input;
        input.panel_id = "scan_panel";
        input.width = 292.0f;
        input.height = 172.0f;
        input.flush_padding = flush_padding;
        input.step = 10;
        input.cursor.step = 10;
        input.cursor.latest = 10;
        input.cursor.live = true;
        input.bound_sources = {{"src", "src", caliper::SourceState::ready, 10}};

        auto draw = [&]() {
            ++input.frame;
            ui.new_frame();
            ImGui::SetNextWindowPos(ImVec2(0.0f, 0.0f));
            ImGui::SetNextWindowSize(ImVec2(320.0f, 200.0f));
            ImGui::Begin("ScanProgressHost");
            const auto out = host.draw(ImVec2(8.0f, 8.0f), ImVec2(300.0f, 180.0f), input, caliper_ui::sternbild_ui_look());
            ImGui::End();
            ui.end_frame();
            return out;
        };

        // First load before any complete frame exists: shows the loading surface, not the partial draw.
        input.states = {{"done", 0}, {"total", 4}, {"color", 0xFF228844u}};
        auto out = draw();
        CHECK(out.loading);
        CHECK_FALSE(out.kept_last_good_frame);
        CHECK_FALSE(draw_data_has_color(ImGui::GetDrawData(), 0xFF228844u));

        // Complete initial frame: shows the complete color with no recompute mark.
        input.states = {{"done", 4}, {"total", 4}, {"color", 0xFF228844u}};
        out = draw();
        CHECK_FALSE(out.loading);
        CHECK_FALSE(out.kept_last_good_frame);
        CHECK_FALSE(out.held_mark);
        CHECK(draw_data_visible_color_order(ImGui::GetDrawData(), 0xFF228844u).found);
        CHECK_FALSE(draw_data_has_color(ImGui::GetDrawData(), sternbild::col::status_wait));

        // Recompute in flight: keeps the last good frame on screen, rejects the partial color,
        // and draws an unclipped thin status_wait bar strictly after the cached frame in ImDrawData order.
        input.states = {{"done", 1}, {"total", 4}, {"color", 0xFFAA3311u}};
        out = draw();
        CHECK(out.loading);
        CHECK(out.kept_last_good_frame);
        CHECK(out.held_mark);
        CHECK(out.held_stage.id == caliper::LoadStageId::scan);
        REQUIRE(out.held_stage.units.has_value());
        CHECK(out.held_stage.units->done == 1);
        CHECK(out.held_stage.units->total == 4);
        CHECK_FALSE(draw_data_has_color(ImGui::GetDrawData(), 0xFFAA3311u));
        const auto cached_order = draw_data_visible_color_order(ImGui::GetDrawData(), 0xFF228844u);
        const auto bar_order = draw_data_visible_color_order(ImGui::GetDrawData(), sternbild::col::status_wait);
        REQUIRE(cached_order.found);
        REQUIRE(bar_order.found);
        CHECK(bar_order.first_tri > cached_order.last_tri);

        // Recompute complete: swaps in one frame to the new complete color and clears the recompute bar.
        input.states = {{"done", 4}, {"total", 4}, {"color", 0xFF2266CCu}};
        out = draw();
        CHECK_FALSE(out.loading);
        CHECK_FALSE(out.kept_last_good_frame);
        CHECK_FALSE(out.held_mark);
        CHECK(draw_data_visible_color_order(ImGui::GetDrawData(), 0xFF2266CCu).found);
        CHECK_FALSE(draw_data_has_color(ImGui::GetDrawData(), 0xFF228844u));
        CHECK_FALSE(draw_data_has_color(ImGui::GetDrawData(), sternbild::col::status_wait));
    }
}
