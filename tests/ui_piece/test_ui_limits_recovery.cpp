#include "caliper_codes.gen.h"
#include "ui/sternbild_theme.h"
#include "ui_piece/ui_bytecode_cache.h"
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
#include <string_view>
#include <thread>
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

TEST_CASE("ui_piece: cache reuses bytecode for exact source text across piece IDs") {
    constexpr std::string_view source = "--!strict\nreturn { draw = function(_ctx: UiContext): () end }\n";
    const std::string other_source = std::string(source) + "-- Another piece.\n";
    constexpr auto limit = caliper_ui::limits::kSourceBytesMax;
    caliper_ui::UiBytecodeCache cache;
    caliper_ui::UiDiagnostic diagnostic;

    const auto first = cache.load(std::string(source), limit, "first", diagnostic);
    REQUIRE_MESSAGE(first, diagnostic.message);
    CHECK_FALSE(first->empty());
    const auto other = cache.load(other_source, limit, "other", diagnostic);
    REQUIRE_MESSAGE(other, diagnostic.message);
    CHECK(other != first);
    CHECK(cache.load(source, limit, "renamed", diagnostic) == first);

    constexpr std::string_view edited_source =
        "--!strict\nreturn { draw = function(_ctx: UiContext): () ui.nonexistent() end }\n";
    const auto expected = caliper_ui::check_and_compile_ui_piece(edited_source, limit, "first");
    REQUIRE(expected.diagnostic.code == caliper_codes::kPieceUiTypeError);
    CHECK_FALSE(cache.load(edited_source, limit, "first", diagnostic));
    CHECK(diagnostic.code == expected.diagnostic.code);
    CHECK(diagnostic.message == expected.diagnostic.message);
    CHECK(diagnostic.line == expected.diagnostic.line);
    CHECK(diagnostic.column == expected.diagnostic.column);

    CHECK(cache.load(source, limit, "first", diagnostic) == first);
    CHECK(diagnostic.ok());
}

TEST_CASE("ui_piece: cache applies caller limits and bypasses oversized source") {
    constexpr std::string_view source = "--!strict\nreturn { draw = function(_ctx: UiContext): () end }\n";
    caliper_ui::UiBytecodeCache cache;
    caliper_ui::UiDiagnostic diagnostic;

    const auto cached = cache.load(source, source.size(), "piece", diagnostic);
    REQUIRE_MESSAGE(cached, diagnostic.message);
    const auto smaller_limit = source.size() - 1;
    const auto expected = caliper_ui::check_and_compile_ui_piece(source, smaller_limit, "piece");
    REQUIRE(expected.diagnostic.code == caliper_codes::kPieceUiParseError);
    CHECK_FALSE(cache.load(source, smaller_limit, "piece", diagnostic));
    CHECK(diagnostic.code == expected.diagnostic.code);
    CHECK(diagnostic.message == expected.diagnostic.message);
    CHECK(diagnostic.line == expected.diagnostic.line);
    CHECK(diagnostic.column == expected.diagnostic.column);
    CHECK(cache.load(source, 0, "piece", diagnostic) == cached);
    CHECK(diagnostic.ok());

    std::string oversized(source);
    oversized.resize(caliper_ui::limits::kSourceBytesMax + 1, ' ');
    CHECK_FALSE(cache.load(oversized, caliper_ui::limits::kSourceBytesMax, "piece", diagnostic));
    CHECK(diagnostic.code == caliper_codes::kPieceUiParseError);
    const auto unlimited = cache.load(oversized, 0, "piece", diagnostic);
    REQUIRE_MESSAGE(unlimited, diagnostic.message);
    const auto raised_limit = cache.load(oversized, oversized.size(), "piece", diagnostic);
    REQUIRE_MESSAGE(raised_limit, diagnostic.message);
    CHECK(unlimited != raised_limit);
    CHECK(diagnostic.ok());
}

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
            -- Trip the per-VM memory guard mid-canvas on frame 2 only.
            local _big = buffer.create(65 * 1024 * 1024)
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

        // Frame 2: shifts panel origin and trips the memory guard mid-canvas.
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
        CHECK(out2.error.code == caliper_codes::kProgramUiOverMemory);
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
            local _big = buffer.create(65 * 1024 * 1024)
        end
        canvas.begin("ok", 180, 80)
        canvas.rect_filled(4, 4, 40, 20, 0xFF3377AA)
        canvas.finish()
    end,
}
)luau";

        caliper_ui::UiFrameLimits lim;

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
        CHECK(out2.error.code == caliper_codes::kProgramUiOverMemory);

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
        CHECK(out3.error.code == caliper_codes::kProgramUiOverMemory);
        CHECK_MESSAGE(errors.count == 0, errors.first_message);
    }

    SUBCASE("frame above the 16 ms quality rule keeps drawing and shows slow-frame mark") {
        // The default quality rule is the 16 ms frame budget; it marks a slow frame and never stops it.
        const caliper_ui::UiFrameLimits defaults;
        CHECK(defaults.quality_frame_ms == doctest::Approx(16.0));

        ScopedUiClock clock(10);
        const std::string slow_src = R"luau(
return { draw = function(_ctx: UiContext): ()
    ui.text("Slow frame")
end }
)luau";

        caliper_ui::UiFrameLimits lim;
        lim.quality_frame_ms = 16.0;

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

}

TEST_CASE("ui_piece: live native draws keep their state beyond the synchronous step bound") {
    // The loop exceeds the existing synchronous step bound without relying on a timing threshold.
    HeadlessImGui ui;
    ImGuiErrorCounter errors;
    const caliper_ui::UiLookColors look = caliper_ui::sternbild_ui_look();
    const std::string src = R"luau(
--!strict
local frames = 0
return {
    draw = function(_ctx: UiContext): ()
        local acc = 0
        for _i = 1, 300000000 do
            acc += 1
        end
        frames += 1
        state.set("acc", acc)
        state.set("frames", frames)
        canvas.begin("slow", 180, 80)
        canvas.rect_filled(4, 4, 40, 20, 0xFF3377AA)
        canvas.finish()
    end,
}
)luau";

    caliper_ui::UiPanelHost host{caliper_ui::UiPanelHost::Mode::Live};
    host.set_piece("prog_slow_luau", "sha256:slow_luau", src);

    caliper_ui::UiFrameInput in;
    const auto draw = [&] {
        ui.new_frame();
        ImGui::SetNextWindowPos(ImVec2(0.0f, 0.0f));
        ImGui::SetNextWindowSize(ImVec2(480.0f, 360.0f));
        ImGui::Begin("Slow Luau Host");
        ++in.frame;
        const auto out = host.draw(ImVec2(10.0f, 20.0f), ImVec2(450.0f, 320.0f), in, look);
        ImGui::End();
        ui.end_frame();
        REQUIRE_MESSAGE(out.error.ok(), out.error.code << ": " << out.error.message);
        REQUIRE_FALSE(out.error_card);
        return out;
    };
    for (std::uint64_t frame = 1; frame <= 2; ++frame) {
        CAPTURE(frame);
        // Use the app tests' 60-second hang guard outside the frame clock.
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(60);
        auto out = draw();
        while (!out.published && std::chrono::steady_clock::now() < deadline) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
            out = draw();
        }
        REQUIRE(out.published);
        CHECK_FALSE(out.kept_last_good_frame);
        CHECK_FALSE(out.retried_after_gc);
        CHECK(draw_data_has_color(ImGui::GetDrawData(), 0xFF3377AAu));
        nlohmann::json acc;
        nlohmann::json frames;
        for (const auto& w : out.state_writes) {
            if (w.id == "acc") acc = w.value;
            if (w.id == "frames") frames = w.value;
        }
        CHECK(acc == 300000000);
        CHECK(frames == frame);
    }
    CHECK(host.diagnostic().ok());
    CHECK_MESSAGE(errors.count == 0, errors.first_message);
}

namespace {

// A scene provider that accepts every viewport and stages nothing; the backend counts staged bytes.
class MemoryGuardSceneProvider final : public caliper_ui::UiSceneProvider {
public:
    BeginResult begin_viewport(std::string_view, std::string_view, ImVec2, ImVec2, const caliper_ui::UiSceneOpts&,
                               const caliper_ui::UiCanvasInput& canvas_input,
                               const caliper_ui::UiLookColors&) override {
        BeginResult res;
        res.ok = true;
        res.input.canvas = canvas_input;
        return res;
    }
    void stage_points(std::string_view, const caliper_ui::UiScenePoints&) override {}
    void stage_lines(std::string_view, const caliper_ui::UiSceneLines&) override {}
    std::pair<float, float> world_to_pixels(double x, double y, double) const override {
        return {static_cast<float>(x), static_cast<float>(y)};
    }
    std::tuple<double, double, double> pixels_to_world(float px, float py, double z) const override {
        return {px, py, z};
    }
    caliper_ui::UiSceneInput finish_viewport(ImDrawList*) override { return {}; }
    void abort_viewport() override {}
};

caliper_ui::UiPanelDrawOutput draw_memory_frame(HeadlessImGui& ui, caliper_ui::UiPanelHost& host, std::uint64_t frame,
                                                const caliper_ui::UiLookColors& look) {
    ui.new_frame();
    ImGui::SetNextWindowPos(ImVec2(0.0f, 0.0f));
    ImGui::SetNextWindowSize(ImVec2(640.0f, 480.0f));
    ImGui::Begin("Memory Guard Host");
    caliper_ui::UiFrameInput in;
    in.panel_id = "p_mem";
    in.frame = frame;
    const auto out = host.draw(ImVec2(10.0f, 20.0f), ImVec2(620.0f, 460.0f), in, look);
    ImGui::End();
    ui.end_frame();
    return out;
}

}  // namespace

TEST_CASE("ui_piece: the frame host memory guard counts the native data of a frame and keeps the last good frame") {
    // The removed per-frame counts are replaced by a budget in bytes for the native memory that one frame
    // allocates (draw lists, textures, staged scene data, state values). Each heavy frame below stays inside
    // the Luau heap but passes a 16 MiB frame budget with native data.
    HeadlessImGui ui(/*renderer_has_textures=*/true);
    ImGui::GetIO().BackendFlags |= ImGuiBackendFlags_RendererHasVtxOffset;  // As the Metal, Vulkan and WebGPU renderers.
    ImGuiErrorCounter errors;
    const caliper_ui::UiLookColors look = caliper_ui::sternbild_ui_look();
    caliper_ui::UiFrameLimits lim;
    lim.max_frame_host_bytes = 16u * 1024u * 1024u;
    MemoryGuardSceneProvider scenes;

    std::string heavy;
    SUBCASE("a plot of very many points") {
        heavy = R"luau(
        local ys: { number } = table.create(50000, 0.0)
        for i = 1, 50000 do ys[i] = math.sin(i * 0.01) end
        if plot.begin("many", { width = 400, height = 200, x_min = 0, x_max = 50000, y_min = -1, y_max = 1 }) then
            for _k = 1, 40 do plot.line("s", ys) end
            plot.finish()
        end)luau";
    }
    SUBCASE("many distinct images") {
        heavy = R"luau(
        local values: { number } = table.create(65536, 0.5)
        local t: TensorData = { shape = { 256, 256 }, dtype = "f32", values = values }
        for k = 1, 64 do
            local _i = ui.image("img" .. tostring(k), t, { width = 16, height = 16, min = -k, max = 1 })
        end)luau";
    }
    SUBCASE("many scene batches") {
        heavy = R"luau(
        local xs: { number } = table.create(100000, 0.5)
        local ys: { number } = table.create(100000, 0.5)
        if scene.begin("many", 300, 200) then
            for k = 1, 30 do scene.points("p" .. tostring(k), { xs = xs, ys = ys }) end
            scene.finish()
        end)luau";
    }
    SUBCASE("a very large state value") {
        heavy = R"luau(
        local big: { number } = table.create(100000, 1.0)
        for k = 1, 12 do state.set("big" .. tostring(k), big) end)luau";
    }
    CAPTURE(heavy);
    const std::string src = R"luau(
--!strict
return {
    draw = function(ctx: UiContext): ()
        canvas.begin("ok", 180, 80)
        canvas.rect_filled(4, 4, 40, 20, 0xFF3377AA)
        canvas.finish()
        if ctx.frame == 2 then)luau" + heavy + R"luau(
        end
    end,
}
)luau";

    caliper_ui::UiPanelHost host;
    host.set_scene_provider(&scenes);
    host.set_piece("prog_mem", "sha256:mem", src, lim);
    REQUIRE_MESSAGE(host.diagnostic().ok(), host.diagnostic().code << ": " << host.diagnostic().message);

    const auto out1 = draw_memory_frame(ui, host, 1, look);
    REQUIRE_MESSAGE(out1.error.ok(), out1.error.code << ": " << out1.error.message);

    const auto out2 = draw_memory_frame(ui, host, 2, look);
    CHECK(out2.error.code == caliper_codes::kProgramUiOverMemory);
    CHECK(out2.kept_last_good_frame);
    CHECK_FALSE(out2.error_card);
    CHECK(draw_data_has_color(ImGui::GetDrawData(), 0xFF3377AAu));
    CHECK_MESSAGE(errors.count == 0, errors.first_message);
}

namespace {

// Frame 1 draws a marker; frame 2 runs `heavy` and must be refused with program.ui_over_memory while the
// panel keeps frame 1. Returns frame 2.
caliper_ui::UiPanelDrawOutput run_heavy_second_frame(const std::string& heavy, const caliper_ui::UiFrameLimits& lim,
                                                     caliper_ui::UiFrameInput base = {}) {
    HeadlessImGui ui(/*renderer_has_textures=*/true);
    ImGui::GetIO().BackendFlags |= ImGuiBackendFlags_RendererHasVtxOffset;  // As the Metal, Vulkan and WebGPU renderers.
    ImGuiErrorCounter errors;
    const caliper_ui::UiLookColors look = caliper_ui::sternbild_ui_look();
    const std::string src = R"luau(
--!strict
return {
    draw = function(ctx: UiContext): ()
        canvas.begin("ok", 180, 80)
        canvas.rect_filled(4, 4, 40, 20, 0xFF3377AA)
        canvas.finish()
        if ctx.frame == 2 then)luau" + heavy + R"luau(
        end
    end,
}
)luau";
    caliper_ui::UiPanelHost host;
    host.set_piece("prog_heavy", "sha256:heavy", src, lim);
    REQUIRE_MESSAGE(host.diagnostic().ok(), host.diagnostic().code << ": " << host.diagnostic().message);
    caliper_ui::UiPanelDrawOutput out;
    for (std::uint64_t frame = 1; frame <= 2; ++frame) {
        ui.new_frame();
        ImGui::SetNextWindowPos(ImVec2(0.0f, 0.0f));
        ImGui::SetNextWindowSize(ImVec2(640.0f, 480.0f));
        ImGui::Begin("Heavy Host");
        caliper_ui::UiFrameInput in = base;
        in.panel_id = "p_heavy";
        in.frame = frame;
        out = host.draw(ImVec2(10.0f, 20.0f), ImVec2(620.0f, 460.0f), in, look);
        ImGui::End();
        ui.end_frame();
        if (frame == 1)
            REQUIRE_MESSAGE(out.error.ok(), out.error.code << ": " << out.error.message);
    }
    CHECK(out.error.code == caliper_codes::kProgramUiOverMemory);
    CHECK(out.kept_last_good_frame);
    CHECK_FALSE(out.error_card);
    CHECK(draw_data_has_color(ImGui::GetDrawData(), 0xFF3377AAu));
    CHECK_MESSAGE(errors.count == 0, errors.first_message);
    return out;
}

caliper_ui::UiFrameLimits small_frame_budget() {
    caliper_ui::UiFrameLimits lim;
    lim.max_frame_host_bytes = 16u * 1024u * 1024u;
    return lim;
}

}  // namespace

TEST_CASE("ui_piece: host calls that table.sort makes without a Luau interrupt are each checked") {
    // table.sort calls the comparator from C, so no interrupt runs between the calls; require_frame
    // checks before each host call. Without that check, this frame draws until the heap fails.
    run_heavy_second_frame(R"luau(
        local t: { number } = table.create(100000, 0)
        for i = 1, 100000 do t[i] = (i * 7919) % 100000 end
        if plot.begin("sorted", { width = 300, height = 200, x_min = 0, x_max = 1, y_min = 0, y_max = 100000 }) then
            table.sort(t, plot.hline :: any)
            plot.finish()
        end)luau", small_frame_budget());
}

TEST_CASE("ui_piece: widget records count the bytes of their labels") {
    // Buttons out of view draw nothing, but each record keeps its 64 KiB label. The text of one call
    // (64 KiB, about 6 MiB of quads) stays inside the 16 MiB budget; the records pass it.
    run_heavy_second_frame(R"luau(
        local label = string.rep("x", 65536)
        ui.scroll("list", 300, 200, function()
            for _i = 1, 400 do
                local _pressed = ui.button(label)
            end
        end))luau", small_frame_budget());
}

TEST_CASE("ui_piece: a text call reserves the bytes of its quads before it draws") {
    // 200,000 bytes of text reserve about 18 MiB of vertices and indices, more than the 16 MiB budget.
    const auto out = run_heavy_second_frame(R"luau(
        ui.text(string.rep("x", 200000)))luau", small_frame_budget());
    REQUIRE(out.guard_usage.count("frame_host_bytes") == 1);
    CHECK(out.guard_usage.at("frame_host_bytes").used <= out.guard_usage.at("frame_host_bytes").limit);
}

TEST_CASE("ui_piece: a source plot reserves its rows before it copies them") {
    // 200,000 rows reserve one quad and two doubles each, about 21 MiB, more than the 16 MiB budget.
    std::vector<float> data(200000 * 2, 0.5f);
    caliper_ui::UiFrameInput base;
    auto& raw = base.raw_sources["src"];
    raw.source_id = "src";
    raw.dtype = caliper_ui::UiRawDType::f32;
    raw.shape = {200000, 2};
    raw.data = reinterpret_cast<const std::uint8_t*>(data.data());
    raw.byte_len = data.size() * sizeof(float);
    const auto out = run_heavy_second_frame(R"luau(
        if plot.begin("rows", { width = 300, height = 200, x_min = 0, x_max = 1, y_min = 0, y_max = 1 }) then
            plot.scatter("pts", "src")
            plot.finish()
        end)luau", small_frame_budget(), base);
    REQUIRE(out.guard_usage.count("frame_host_bytes") == 1);
    CHECK(out.guard_usage.at("frame_host_bytes").used <= out.guard_usage.at("frame_host_bytes").limit);
}

TEST_CASE("ui_piece: the largest plots that main allows draw inside the frame host budget and are kept") {
    // A source scatter at the full row clamp (1,048,576 rows) and a 1024 x 1024 array heatmap both drew on
    // main. They must draw inside the 128 MiB frame budget, and a later failed frame must keep them. With
    // circle markers the scatter needs about 1.2 GB, thus it draws each point as one filled quad.
    HeadlessImGui ui;
    ImGui::GetIO().BackendFlags |= ImGuiBackendFlags_RendererHasVtxOffset;  // As the Metal, Vulkan and WebGPU renderers.
    ImGuiErrorCounter errors;
    const caliper_ui::UiLookColors look = caliper_ui::sternbild_ui_look();
    constexpr std::size_t kRows = caliper_ui::limits::kPlotPointsMax;
    std::vector<float> data(kRows * 2);
    for (std::size_t i = 0; i < kRows; ++i) {
        data[2 * i] = static_cast<float>(i);
        data[2 * i + 1] = static_cast<float>(i % 1000);
    }
    caliper_ui::UiFrameInput base;
    auto& raw = base.raw_sources["src"];
    raw.source_id = "src";
    raw.dtype = caliper_ui::UiRawDType::f32;
    raw.shape = {static_cast<std::int64_t>(kRows), 2};
    raw.data = reinterpret_cast<const std::uint8_t*>(data.data());
    raw.byte_len = data.size() * sizeof(float);

    std::string body;
    SUBCASE("source scatter at the full row clamp") {
        body = R"luau(
        if plot.begin("rows", { width = 600, height = 400, x_min = 0, x_max = 1048576, y_min = 0, y_max = 1000 }) then
            plot.scatter("pts", "src")
            plot.finish()
        end)luau";
    }
    SUBCASE("1024 x 1024 array heatmap") {
        body = R"luau(
        -- Varying values: ImPlot draws almost nothing for a heatmap whose values are all equal.
        local cells: { number } = table.create(1048576, 0.5)
        for i = 1, 1048576 do cells[i] = (i % 97) / 97 end
        if plot.begin("cells", { width = 600, height = 400, x_min = 0, x_max = 1024, y_min = 0, y_max = 1024 }) then
            plot.heatmap("map", cells, 1024, 1024)
            plot.finish()
        end)luau";
    }
    CAPTURE(body);
    const std::string src = R"luau(
--!strict
return {
    draw = function(ctx: UiContext): ()
        canvas.begin("ok", 180, 80)
        canvas.rect_filled(4, 4, 40, 20, 0xFF3377AA)
        canvas.finish()
)luau" + body + R"luau(
        if ctx.frame == 2 then
            local _big = buffer.create(65 * 1024 * 1024)
        end
    end,
}
)luau";
    caliper_ui::UiPanelHost host;
    host.set_piece("prog_largest", "sha256:largest", src);
    REQUIRE_MESSAGE(host.diagnostic().ok(), host.diagnostic().code << ": " << host.diagnostic().message);
    for (std::uint64_t frame = 1; frame <= 2; ++frame) {
        CAPTURE(frame);
        ui.new_frame();
        ImGui::SetNextWindowPos(ImVec2(0.0f, 0.0f));
        ImGui::SetNextWindowSize(ImVec2(800.0f, 600.0f));
        ImGui::Begin("Largest Host");
        caliper_ui::UiFrameInput in = base;
        in.panel_id = "p_largest";
        in.frame = frame;
        const auto out = host.draw(ImVec2(0.0f, 0.0f), ImVec2(780.0f, 580.0f), in, look);
        ImGui::End();
        ui.end_frame();
        if (frame == 1) {
            REQUIRE_MESSAGE(out.error.ok(), out.error.code << ": " << out.error.message);
            REQUIRE(out.guard_usage.count("frame_host_bytes") == 1);
            MESSAGE("frame host bytes: " << out.guard_usage.at("frame_host_bytes").used << " of "
                    << out.guard_usage.at("frame_host_bytes").limit << ", vertices " << ImGui::GetDrawData()->TotalVtxCount);
            CHECK(out.guard_usage.at("frame_host_bytes").used <= out.guard_usage.at("frame_host_bytes").limit);
            // At least one quad for each point or cell, and far less than a circle (50 vertices).
            CHECK(ImGui::GetDrawData()->TotalVtxCount >= 4 * 1048576);
            CHECK(ImGui::GetDrawData()->TotalVtxCount < 5 * 1048576);
        } else {
            CHECK(out.error.code == caliper_codes::kProgramUiOverMemory);
            CHECK(out.kept_last_good_frame);
            CHECK_FALSE(out.error_card);
        }
    }
    CHECK_MESSAGE(errors.count == 0, errors.first_message);
}

namespace {

// Vertices that one frame of a piece with the draw body `body` draws with the given frame budget.
int budget_frame_vertices(const std::string& body, const nlohmann::json& states, std::size_t budget,
                          std::string* error_code = nullptr) {
    HeadlessImGui ui;
    ImGui::GetIO().BackendFlags |= ImGuiBackendFlags_RendererHasVtxOffset;
    const caliper_ui::UiLookColors look = caliper_ui::sternbild_ui_look();
    caliper_ui::UiFrameLimits lim;
    lim.max_frame_host_bytes = budget;
    caliper_ui::UiPanelHost host;
    host.set_piece("budget_frame", "sha256:budget_frame",
                   "--!strict\nreturn { draw = function(_ctx: UiContext): ()\n" + body + "\nend }\n", lim);
    REQUIRE_MESSAGE(host.diagnostic().ok(), host.diagnostic().message);
    ui.new_frame();
    ImGui::SetNextWindowPos(ImVec2(0.0f, 0.0f));
    ImGui::SetNextWindowSize(ImVec2(640.0f, 480.0f));
    ImGui::Begin("Budget Host");
    caliper_ui::UiFrameInput in;
    in.panel_id = "p_budget";
    in.frame = 1;
    in.states = states;
    const auto out = host.draw(ImVec2(0.0f, 0.0f), ImVec2(620.0f, 460.0f), in, look);
    ImGui::End();
    ui.end_frame();
    if (error_code) *error_code = out.error.code;
    return ImGui::GetDrawData()->TotalVtxCount;
}

// Points on three rows of a unit plot, so that ImPlot culls none of them.
constexpr const char* kPointsFn = R"luau(
    local function pts(n: number): ({ number }, { number })
        local xs: { number } = table.create(n, 0.0)
        local ys: { number } = table.create(n, 0.0)
        for i = 1, n do xs[i] = (i % 1000) / 1000 ys[i] = (i // 1000) / 1000 end
        return xs, ys
    end)luau";

// Vertices that one frame draws with the given frame budget: a scatter of `filler` points (none
// when 0), then a scatter of `n` points.
int scatter_frame_vertices(int n, std::size_t budget, std::string* error_code = nullptr, int filler = 0) {
    return budget_frame_vertices(std::string(kPointsFn) + R"luau(
    local filler = state.get("filler") :: number
    if plot.begin("pts", { width = 400, height = 300, x_min = 0, x_max = 1, y_min = 0, y_max = 1 }) then
        if filler > 0 then
            local fx, fy = pts(filler)
            plot.scatter("filler", fx, fy)
        end
        local xs, ys = pts(state.get("n") :: number)
        plot.scatter("s", xs, ys)
        plot.finish()
    end)luau", nlohmann::json{{"n", n}, {"filler", filler}}, budget, error_code);
}

}  // namespace

TEST_CASE("ui_piece: a scatter keeps its circles below the switch count and draws one quad for each point above it") {
    // With a 4 MiB frame budget, 1,000 or 2,000 circles fit (1,184 bytes each with the copies), while
    // 20,000 or 30,000 circles would not; those points draw as one filled quad each (108 bytes).
    constexpr std::size_t kBudget = 4u * 1024u * 1024u;
    const int circles_a = scatter_frame_vertices(1000, kBudget);
    const int circles_b = scatter_frame_vertices(2000, kBudget);
    CHECK((circles_b - circles_a) == 1000 * 50);  // ImPlot circle: 10 fill and 40 outline vertices.
    const int quads_a = scatter_frame_vertices(20000, kBudget);
    const int quads_b = scatter_frame_vertices(30000, kBudget);
    CHECK((quads_b - quads_a) == 10000 * 4);  // One quad: 4 vertices.
}

TEST_CASE("ui_piece: a scatter that does not fit even as quads fails before it allocates") {
    std::string code;
    const int vertices = scatter_frame_vertices(20000, 1u * 1024u * 1024u, &code);
    CHECK(code == caliper_codes::kProgramUiOverMemory);
    CHECK(vertices < 20000);  // Neither circles nor quads reached the draw list.
}

TEST_CASE("ui_piece: the marks of a scatter and the labels of a heatmap depend only on their own data") {
    // A scatter of 2,000 points draws circles in a 4 MiB budget (1,184 bytes for each point). Drawn
    // after a scatter of 1,800 circles, the two together pass the budget. The second scatter keeps its
    // circles, as when it draws alone, thus the frame fails before it allocates; it never switches to
    // quads because of what the frame drew before it.
    constexpr std::size_t kBudget = 4u * 1024u * 1024u;
    std::string code;
    const int alone_a = scatter_frame_vertices(1000, kBudget, &code, /*filler=*/500);
    REQUIRE(code.empty());
    const int alone_b = scatter_frame_vertices(2000, kBudget, &code, /*filler=*/500);
    REQUIRE(code.empty());
    CHECK((alone_b - alone_a) == 1000 * 50);  // Circles: 10 fill and 40 outline vertices for each point.
    scatter_frame_vertices(2000, kBudget, &code, /*filler=*/1800);
    CHECK(code == caliper_codes::kProgramUiOverMemory);

    // A 30 x 30 heatmap with cell labels needs about 2.7 MiB (2,960 bytes for each cell) and keeps its
    // labels alone. After the scatter of 1,800 circles it keeps them too, and the frame fails.
    const std::string heatmap = std::string(kPointsFn) + R"luau(
    local filler = state.get("filler") :: number
    local cells: { number } = table.create(900, 0.0)
    for i = 1, 900 do cells[i] = (i % 97) / 97 end
    -- The heatmap spans 0 to 30 on both axes, one unit for each cell; the filler points lie in the first cell.
    if plot.begin("map", { width = 400, height = 300, x_min = 0, x_max = 30, y_min = 0, y_max = 30 }) then
        if filler > 0 then
            local fx, fy = pts(filler)
            plot.scatter("filler", fx, fy)
        end
        plot.heatmap("cells", cells, 30, 30, { label_format = "%.2f" })
        plot.finish()
    end)luau";
    const int labels = budget_frame_vertices(heatmap, nlohmann::json{{"filler", 0}}, kBudget, &code);
    REQUIRE(code.empty());
    CHECK(labels > 900 * 4 * 3);  // Each cell draws its quad and the glyph quads of a label such as "0.52".
    budget_frame_vertices(heatmap, nlohmann::json{{"filler", 1800}}, kBudget, &code);
    CHECK(code == caliper_codes::kProgramUiOverMemory);
}

TEST_CASE("ui_piece: a long text without wrapping reserves only the lines that its panel shows") {
    // Dear ImGui draws a long text without wrapping one visible line at a time and reserves nothing for
    // the other lines. 20,000 lines of 100 bytes (2 MB) would reserve about 184 MB as one block; the
    // visible lines need far less than the 16 MiB budget, as on main. A wrapped text of the same size
    // reserves every byte, because Dear ImGui reserves it from its first visible line to its end.
    const std::string body = R"luau(
    local line = string.rep("x", 99) .. "\n"
    local text = string.rep(line, 20000)
    if state.get("mono") :: boolean then ui.text_mono(text) else ui.text(text) end)luau";
    std::string code;
    const int mono = budget_frame_vertices(body, nlohmann::json{{"mono", true}}, 16u * 1024u * 1024u, &code);
    CHECK_MESSAGE(code.empty(), code);
    CHECK(mono > 0);
    budget_frame_vertices(body, nlohmann::json{{"mono", false}}, 16u * 1024u * 1024u, &code);
    CHECK(code == caliper_codes::kProgramUiOverMemory);
}

TEST_CASE("ui_piece: the bytes that a reserved call draws never pass its reservation") {
    // Each estimate that UiVm reserves before a call is checked against what Dear ImGui and ImPlot
    // really add to the draw list, so that a reservation cannot understate again.
    HeadlessImGui ui;
    ImGui::GetIO().BackendFlags |= ImGuiBackendFlags_RendererHasVtxOffset;
    ui.new_frame();
    ImGui::SetNextWindowPos(ImVec2(0.0f, 0.0f));
    ImGui::SetNextWindowSize(ImVec2(640.0f, 480.0f));
    ImGui::Begin("Reservation Host");
    const caliper_ui::UiLookColors look = caliper_ui::sternbild_ui_look();
    std::vector<caliper_ui::UiWidgetRect> widgets;
    caliper_ui::ImGuiUiBackend backend(look, ImVec2(0.0f, 0.0f), ImVec2(640.0f, 480.0f), widgets);
    const std::size_t quad = backend.quad_bytes();
    CHECK(quad == 4 * sizeof(ImDrawVert) + 6 * sizeof(ImDrawIdx));
    struct Size { int vtx; int idx; };
    auto size_now = [] {
        const ImDrawList* dl = ImGui::GetWindowDrawList();
        return Size{dl->VtxBuffer.Size, dl->IdxBuffer.Size};
    };
    auto bytes_since = [&](Size before) {
        const Size now = size_now();
        return static_cast<std::size_t>(now.vtx - before.vtx) * sizeof(ImDrawVert) +
               static_cast<std::size_t>(now.idx - before.idx) * sizeof(ImDrawIdx);
    };

    constexpr std::size_t kN = 1000;
    std::vector<double> xs(kN), ys(kN);
    for (std::size_t i = 0; i < kN; ++i) {
        xs[i] = static_cast<double>(i) / kN;
        ys[i] = static_cast<double>(i % 37) / 37.0;
    }
    caliper_ui::UiPlotOptions popts;
    popts.width = 400.0f;
    popts.height = 300.0f;
    popts.x_min = 0.0;
    popts.x_max = 1.0;
    popts.y_min = 0.0;
    popts.y_max = 1.0;
    REQUIRE(backend.plot_begin("reserve", popts));

    SUBCASE("scatter with circles") {
        caliper_ui::UiPlotSpec style;
        const Size before = size_now();
        backend.plot_scatter("c", xs.data(), ys.data(), kN, style);
        CHECK(bytes_since(before) <= kN * backend.marker_bytes(style, /*scatter=*/true));
    }
    SUBCASE("scatter with compact markers is exactly one quad for each point") {
        caliper_ui::UiPlotSpec style;
        style.compact_markers = true;
        const Size before = size_now();
        backend.plot_scatter("q", xs.data(), ys.data(), kN, style);
        CHECK(size_now().vtx - before.vtx == static_cast<int>(4 * kN));
        CHECK(size_now().idx - before.idx == static_cast<int>(6 * kN));
        CHECK(bytes_since(before) == kN * backend.marker_bytes(style, /*scatter=*/true));
    }
    SUBCASE("line plot") {
        const Size before = size_now();
        backend.plot_line("l", xs.data(), ys.data(), kN);
        CHECK(bytes_since(before) <= kN * quad);
    }
    SUBCASE("line plot with markers") {
        caliper_ui::UiPlotSpec style;
        style.marker = "circle";
        const Size before = size_now();
        backend.plot_line_ex("lm", xs.data(), ys.data(), kN, style);
        CHECK(bytes_since(before) <= kN * (quad + backend.marker_bytes(style, /*scatter=*/false)));
    }
    SUBCASE("heatmap, with and without cell labels") {
        constexpr int kSide = 40;
        std::vector<double> cells(kSide * kSide);
        for (std::size_t i = 0; i < cells.size(); ++i) cells[i] = static_cast<double>(i % 97) / 97.0;
        caliper_ui::UiHeatmapOptions hopts;
        hopts.x_min = 0.0; hopts.x_max = 1.0; hopts.y_min = 0.0; hopts.y_max = 1.0;
        Size before = size_now();
        backend.plot_heatmap("h", cells.data(), kSide, kSide, hopts);
        CHECK(bytes_since(before) <= cells.size() * quad);
        hopts.label_format = "%.2f";
        before = size_now();
        backend.plot_heatmap("hl", cells.data(), kSide, kSide, hopts);
        CHECK(bytes_since(before) <= cells.size() * 32 * quad);
    }
    backend.plot_finish();

    SUBCASE("text") {
        const std::string text(2000, 'x');
        const Size before = size_now();
        CHECK(backend.text_bytes(text, false) == text.size() * quad);
        backend.text(text, false, false);
        CHECK(bytes_since(before) <= text.size() * quad);
    }
    SUBCASE("long text without wrapping") {
        std::string text;
        for (int i = 0; i < 20000; ++i) text += std::string(99, 'x') + "\n";
        const std::size_t reserved = backend.text_bytes(text, /*mono=*/true);
        CHECK(reserved < text.size() * quad / 100);  // Only the visible lines and two more on each side.
        const Size before = size_now();
        backend.text(text, false, /*mono=*/true);
        CHECK(bytes_since(before) > 0);
        CHECK(bytes_since(before) <= reserved);
    }
    ImGui::End();
    ui.end_frame();
}

TEST_CASE("ui_piece: a large frame inside the memory budget draws and is kept as the last good frame") {
    // 60,000 rectangles give more than 524,288 vertices, which the removed kept-frame cap refused to copy.
    HeadlessImGui ui;
    ImGui::GetIO().BackendFlags |= ImGuiBackendFlags_RendererHasVtxOffset;  // As the Metal, Vulkan and WebGPU renderers.
    ImGuiErrorCounter errors;
    const caliper_ui::UiLookColors look = caliper_ui::sternbild_ui_look();
    const std::string src = R"luau(
--!strict
return {
    draw = function(ctx: UiContext): ()
        canvas.begin("large", 600, 400)
        for i = 0, 59999 do
            canvas.rect_filled((i % 300) * 2, (i // 300) * 2, 2, 2, 0xFF3377AA)
        end
        canvas.finish()
        if ctx.frame == 2 then
            local _big = buffer.create(65 * 1024 * 1024)
        end
    end,
}
)luau";
    caliper_ui::UiPanelHost host;
    host.set_piece("prog_large", "sha256:large", src);
    REQUIRE_MESSAGE(host.diagnostic().ok(), host.diagnostic().code << ": " << host.diagnostic().message);

    const auto out1 = draw_memory_frame(ui, host, 1, look);
    REQUIRE_MESSAGE(out1.error.ok(), out1.error.code << ": " << out1.error.message);
    REQUIRE(ImGui::GetDrawData() != nullptr);
    CHECK(ImGui::GetDrawData()->TotalVtxCount > 524288);

    const auto out2 = draw_memory_frame(ui, host, 2, look);
    CHECK(out2.error.code == caliper_codes::kProgramUiOverMemory);
    CHECK(out2.kept_last_good_frame);
    CHECK_FALSE(out2.error_card);
    CHECK(draw_data_has_color(ImGui::GetDrawData(), 0xFF3377AAu));
    CHECK_MESSAGE(errors.count == 0, errors.first_message);
}

TEST_CASE("ui_piece: without a kept frame, a memory breach retries once in the same frame and then shows the error card") {
    HeadlessImGui ui;
    ImGuiErrorCounter errors;
    const caliper_ui::UiLookColors look = caliper_ui::sternbild_ui_look();
    const std::string src = R"luau(
--!strict
return {
    draw = function(_ctx: UiContext): ()
        local _big = buffer.create(65 * 1024 * 1024)
    end,
}
)luau";
    caliper_ui::UiPanelHost host;
    host.set_piece("prog_retry", "sha256:retry", src);
    REQUIRE_MESSAGE(host.diagnostic().ok(), host.diagnostic().code << ": " << host.diagnostic().message);

    const auto out1 = draw_memory_frame(ui, host, 1, look);
    CHECK(out1.error.code == caliper_codes::kProgramUiOverMemory);
    CHECK(out1.retried_after_gc);
    CHECK_FALSE(out1.recovered_after_gc);
    CHECK_FALSE(out1.kept_last_good_frame);
    CHECK(out1.error_card);
    CHECK_MESSAGE(errors.count == 0, errors.first_message);
}

TEST_CASE("ui_piece: source and array guards are cumulative and survive pcall") {
    HeadlessImGui ui;
    for (const std::string operation : {
             "sources.tensor('x')", "sources.table('x')", "sources.resource('x')",
             "cmd.run('run.eval', {values={1,2}})"}) {
        CAPTURE(operation);
        caliper_ui::UiFrameLimits limits;
        limits.max_tensor_values = 3;
        limits.max_table_rows = 3;
        limits.max_resource_elements = 3;
        limits.max_cmd_array_values = 3;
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
                    operation.find("cmd.run") == 0 ? "cmd_array_values" : nullptr;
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
            local _big = buffer.create(65 * 1024 * 1024)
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
    // the memory guard and replays last_good_frame before the deferred retry.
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
        CHECK(out.guard_usage.at("tensor_values").used == 65536u);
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
        CHECK_MESSAGE(errors.count == 0, errors.first_message);
    }
}

TEST_CASE("ui_piece: last good frame includes nested areas in overlap order") {
    ScopedUiClock clock(1);
    HeadlessImGui ui;
    ImGuiErrorCounter errors;
    caliper_ui::UiFrameLimits lim;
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
        local _big = buffer.create(65 * 1024 * 1024)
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
    lim.quality_frame_ms = 0.000001;
    auto host = std::make_unique<caliper_ui::UiPanelHost>();
    host->set_piece("atlas_hold", "h", R"luau(
return {draw = function(ctx: UiContext)
    ui.text("Kept frame " .. tostring(ctx.frame))
    if ctx.frame == 5 then
        local _big = buffer.create(65 * 1024 * 1024)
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
    auto frame = [&](std::uint64_t n, ImTextureData* grow_from = nullptr, bool draw_piece = true) {
        ui.new_frame();
        if (grow_from) {
            caliper_ui::UiPieceContextScope piece(*host);
            ImFontAtlas* atlas = ImGui::GetIO().Fonts;
            ImTextureData* old_atlas = atlas->TexData;
            CHECK(grow_from->UniqueID == old_atlas->UniqueID);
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
    ImTextureData* first = sampled_texture();
    REQUIRE(first != nullptr);
    frame(2, first, /*draw_piece=*/false);
    frame(3, nullptr, /*draw_piece=*/false);
    frame(4, nullptr, /*draw_piece=*/false);
    // Frame 5 trips the heap guard and replays the kept frame after the free frame: every drawn command must still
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
    ImTextureData* second = sampled_texture();
    REQUIRE(second != nullptr);
    ui.new_frame();
    CHECK_FALSE(destination_textures.contains(first));
    ImGui::EndFrame();

    // A piece that is removed while its kept frame holds a replaced texture lets that texture go too. The atlas
    // grows in a frame where the piece does not draw, so its kept frame (of frame 8) still samples the old texture.
    frame(9, second, /*draw_piece=*/false);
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
    caliper_ui::UiPanelHost host;
    host.set_piece("control", "control", R"luau(
return {draw = function(ctx: UiContext)
    ui.text("First")
    if ctx.frame > 1 then local _big = buffer.create(65 * 1024 * 1024) end
end}
)luau");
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

TEST_CASE("ui_piece: a held upload preserves newer state edits at publication") {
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
    host.set_piece("echo", "echo", R"luau(
--!strict
return { draw = function(_ctx: UiContext): ()
    canvas.begin("candidate", 200, 120)
    canvas.rect_filled(10, 10, 80, 40, 0xFF228844)
    canvas.finish()
    state.set("probe_x", state.get("probe_x"))
    state.set("probe_y", state.get("probe_y"))
end }
)luau");
    REQUIRE_MESSAGE(host.diagnostic().ok(), host.diagnostic().message);
    caliper_ui::UiFrameInput input;
    input.bound_sources = {{"texture", "texture", caliper::SourceState::ready, 4}};
    input.states = {{"probe_x", 9}, {"probe_y", 21}};
    auto draw = [&] {
        ui.new_frame();
        ImGui::Begin("Upload Edit");
        auto out = host.draw(ImVec2(20, 30), ImVec2(620, 450), input, caliper_ui::sternbild_ui_look());
        ImGui::End();
        ui.end_frame();
        return out;
    };
    // The script runs once with x 9 and its frame waits for the upload.
    const auto waiting = draw();
    REQUIRE(waiting.loading);
    REQUIRE(waiting.state_writes.empty());
    input.states["probe_x"] = 10;
    provider.complete = true;
    const auto out = draw();
    REQUIRE_FALSE(out.loading);
    REQUIRE(host.frames_drawn() == 1);
    // probe_x and probe_y were written together in the stale frame; drop both so related keys cannot mix.
    CHECK(out.state_writes.empty());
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

TEST_CASE("ui_piece: UiVm records state_reads, param_reads, and key_space_reads per frame") {
    caliper_ui::UiVm vm;
    const char* kReadSrc = R"luau(
--!strict
return { draw = function(_ctx: UiContext): ()
    local step_mode = state.get("mode")
    if step_mode == "specific" then
        local _a = state.get("present_key")
        local _b = state.get("missing_key")
        local _p = params.get("gain")
        local _pm = params.get("missing_param")
        local _s = picks.selection("items")
        local _c = picks.count("cloud")
        local _v = picks.version("ver_space")
    else
        local _any = picks.selection()
    end
    ui.text("Reads")
end }
)luau";
    REQUIRE_MESSAGE(vm.load(kReadSrc), vm.diagnostic().message);

    struct NullBackend final : caliper_ui::UiBackend {
        void text(std::string_view, bool, bool) override {}
        bool button(std::string_view, float, float) override { return false; }
        std::pair<double, bool> slider(std::string_view, double v, double, double) override { return {v, false}; }
        std::pair<bool, bool> checkbox(std::string_view, bool v) override { return {v, false}; }
        bool plot_begin(std::string_view, const caliper_ui::UiPlotOptions&) override { return true; }
        void plot_line(std::string_view, const double*, const double*, std::size_t) override {}
        void plot_finish() override {}
    } backend;

    caliper_ui::UiFrameInput input;
    input.states = {{"mode", "specific"}, {"present_key", 42}, {"unread_key", 99}};
    input.params = {{"gain", 1.5}, {"unread_param", 2.0}};
    const auto res1 = vm.frame(input, backend);
    REQUIRE_MESSAGE(res1.ok(), res1.error.message);
    CHECK(res1.state_reads.count("mode") == 1);
    CHECK(res1.state_reads.count("present_key") == 1);
    CHECK(res1.state_reads.count("missing_key") == 1);
    CHECK(res1.state_reads.count("unread_key") == 0);
    CHECK(res1.param_reads.count("gain") == 1);
    CHECK(res1.param_reads.count("missing_param") == 1);
    CHECK(res1.param_reads.count("unread_param") == 0);
    CHECK(res1.key_space_reads.count("items") == 1);
    CHECK(res1.key_space_reads.count("cloud") == 1);
    CHECK(res1.key_space_reads.count("ver_space") == 1);
    CHECK(res1.key_space_reads.count("") == 0);
    // Node overhead for 8 unique std::set entries (3 state + 2 param + 3 key_space) is included in frame_host_bytes.
    CHECK(res1.frame_host_bytes >= 8u * (sizeof(std::string) + 4u * sizeof(void*)));

    // Next frame resets read sets and records wildcard selection read.
    input.states["mode"] = "wildcard";
    const auto res2 = vm.frame(input, backend);
    REQUIRE_MESSAGE(res2.ok(), res2.error.message);
    CHECK(res2.state_reads == std::set<std::string>{"mode"});
    CHECK(res2.param_reads.empty());
    CHECK(res2.key_space_reads == std::set<std::string>{""});

    // Reload closes the VM cleanly (F7) and starts with empty read sets.
    REQUIRE_MESSAGE(vm.load(R"luau(
--!strict
return { draw = function(_ctx: UiContext): ()
    ui.text("Reloaded")
end }
)luau"), vm.diagnostic().message);
    const auto res3 = vm.frame(input, backend);
    REQUIRE_MESSAGE(res3.ok(), res3.error.message);
    CHECK(res3.state_reads.empty());
    CHECK(res3.param_reads.empty());
    CHECK(res3.key_space_reads.empty());
}

TEST_CASE("ui_piece: a held upload filters stale pick writes, commands, and paired state writes") {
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
    };

    auto make_pick = [](std::string space, std::int64_t key) {
        caliper_ui::UiPickData pk;
        pk.space = std::move(space);
        pk.key = caliper_ui::UiPickKey::from_int(key);
        pk.keys = {*pk.key};
        pk.index = key;
        return pk;
    };

    SUBCASE("pick writes drop on external edit to target space and survive when uncontested") {
        UploadProvider provider;
        HeadlessImGui ui;
        caliper_ui::UiPanelHost host;
        host.set_scene_provider(&provider);
        host.set_piece("upload_pick", "upload_pick", R"luau(
--!strict
return { draw = function(_ctx: UiContext): ()
    canvas.begin("candidate", 200, 120)
    canvas.rect_filled(10, 10, 80, 40, 0xFF228844)
    canvas.finish()
    picks.select({ space = "items", key = 2 })
end }
)luau");
        REQUIRE_MESSAGE(host.diagnostic().ok(), host.diagnostic().message);
        caliper_ui::UiFrameInput input;
        input.panel_id = "upload_panel";
        input.bound_sources = {{"texture", "texture", caliper::SourceState::ready, 4}};
        input.key_spaces["items"].selection = make_pick("items", 0);
        input.key_spaces["items"].selection_seq = 1;
        input.key_spaces["other"].selection = make_pick("other", 10);
        input.key_spaces["other"].selection_seq = 1;
        auto draw = [&] {
            ui.new_frame();
            ImGui::Begin("Upload Pick");
            auto out = host.draw(ImVec2(20, 30), ImVec2(620, 450), input, caliper_ui::sternbild_ui_look());
            ImGui::End();
            ui.end_frame();
            return out;
        };

        const auto waiting = draw();
        REQUIRE(waiting.loading);
        REQUIRE(waiting.pick_writes.empty());
        input.key_spaces["items"].selection = make_pick("items", 1);
        input.key_spaces["items"].selection_seq = 2;
        provider.complete = true;
        const auto dropped = draw();
        REQUIRE_FALSE(dropped.loading);
        CHECK(dropped.pick_writes.empty());
        CHECK_FALSE(dropped.pick_write.has_value());

        // Trigger a new held upload on a new revision; edit only an unrelated space while waiting.
        provider.complete = false;
        input.source_revision = 2;
        const auto waiting2 = draw();
        REQUIRE(waiting2.loading);
        input.key_spaces["other"].selection = make_pick("other", 11);
        input.key_spaces["other"].selection_seq = 2;
        provider.complete = true;
        const auto kept = draw();
        REQUIRE_FALSE(kept.loading);
        REQUIRE(kept.pick_writes.size() == 1);
        REQUIRE(kept.pick_write.has_value());
        CHECK(kept.pick_writes.front().space == "items");
        CHECK(kept.pick_writes.front().fields["key"] == 2);
        CHECK(kept.pick_write->fields["key"] == 2);
    }

    SUBCASE("clear-all pick write drops when any space or legacy selection changes") {
        UploadProvider provider;
        HeadlessImGui ui;
        caliper_ui::UiPanelHost host;
        host.set_scene_provider(&provider);
        host.set_piece("upload_clear_all", "upload_clear_all", R"luau(
--!strict
return { draw = function(_ctx: UiContext): ()
    canvas.begin("candidate", 200, 120)
    canvas.rect_filled(10, 10, 80, 40, 0xFF228844)
    canvas.finish()
    picks.select(nil)
end }
)luau");
        REQUIRE_MESSAGE(host.diagnostic().ok(), host.diagnostic().message);
        caliper_ui::UiFrameInput input;
        input.panel_id = "upload_panel";
        input.bound_sources = {{"texture", "texture", caliper::SourceState::ready, 4}};
        input.selections = {{"other_panel", {{"space", "items"}, {"key", 1}}}};
        auto draw = [&] {
            ui.new_frame();
            ImGui::Begin("Upload Clear");
            auto out = host.draw(ImVec2(20, 30), ImVec2(620, 450), input, caliper_ui::sternbild_ui_look());
            ImGui::End();
            ui.end_frame();
            return out;
        };

        REQUIRE(draw().loading);
        input.selections["other_panel"]["key"] = 2;
        provider.complete = true;
        const auto out = draw();
        REQUIRE_FALSE(out.loading);
        CHECK(out.pick_writes.empty());
        CHECK_FALSE(out.pick_write.has_value());
    }

    SUBCASE("cmd.run commands drop when read state, selection, or run changes before promotion") {
        for (const int mode : {0, 1, 2, 3}) {
            CAPTURE(mode);
            UploadProvider provider;
            HeadlessImGui ui;
            caliper_ui::UiPanelHost host;
            host.set_scene_provider(&provider);
            host.set_piece("upload_cmd", "upload_cmd", R"luau(
--!strict
return { draw = function(ctx: UiContext): ()
    local x = state.get("probe_x") :: number
    local sel = picks.selection("items")
    canvas.begin("candidate", 200, 120)
    canvas.rect_filled(10, 10, 80, 40, if ctx.run == "run_b" then 0xFF2266CC else 0xFF228844)
    canvas.finish()
    if ctx.run == "run_a" then
        cmd.run("run.set_param", { x = x, sel = if sel and sel.key then sel.key else -1 })
    end
end }
)luau");
            REQUIRE_MESSAGE(host.diagnostic().ok(), host.diagnostic().message);
            caliper_ui::UiFrameInput input;
            input.panel_id = "upload_cmd_panel";
            input.run = "run_a";
            input.bound_sources = {{"texture", "texture", caliper::SourceState::ready, 4}};
            input.states = {{"probe_x", 9}, {"other_k", 1}};
            input.key_spaces["items"].selection = make_pick("items", 5);
            input.key_spaces["items"].selection_seq = 1;
            auto draw = [&] {
                ui.new_frame();
                ImGui::Begin("Upload Cmd");
                auto out = host.draw(ImVec2(20, 30), ImVec2(620, 450), input, caliper_ui::sternbild_ui_look());
                ImGui::End();
                ui.end_frame();
                return out;
            };

            const auto waiting = draw();
            REQUIRE(waiting.loading);
            REQUIRE(waiting.commands.empty());
            if (mode == 0) input.states["probe_x"] = 10;
            else if (mode == 1) {
                input.key_spaces["items"].selection = make_pick("items", 6);
                input.key_spaces["items"].selection_seq = 2;
            } else if (mode == 2) input.run = "run_b";
            else input.states["other_k"] = 99;  // unrelated unread key

            provider.complete = true;
            const auto out = draw();
            REQUIRE_FALSE(out.loading);
            if (mode == 3) {
                REQUIRE(out.commands.size() == 1);
                CHECK(out.commands_queued == 1);
                CHECK(out.commands.front().args["x"] == 9);
                CHECK(out.commands.front().args["sel"] == 5);
            } else {
                CHECK(out.commands.empty());
                CHECK(out.commands_queued == 0);
                if (mode == 2) {
                    CHECK(draw_data_has_color(ImGui::GetDrawData(), 0xFF2266CCu));
                    CHECK_FALSE(draw_data_has_color(ImGui::GetDrawData(), 0xFF228844u));
                }
            }
        }
    }

    SUBCASE("paired state writes drop atomically while private scan keys survive") {
        UploadProvider provider;
        HeadlessImGui ui;
        caliper_ui::UiPanelHost host;
        host.set_scene_provider(&provider);
        host.set_piece("upload_scan_atomic", "upload_scan_atomic", R"luau(
--!strict
return { draw = function(_ctx: UiContext): ()
    local acc = state.get("scan_acc") :: number?
    if not acc then
        state.set("scan_acc", 7)
        ui.scan_progress(1, 2)
        return
    end
    local k1 = state.get("k1") :: number
    canvas.begin("candidate", 200, 120)
    canvas.rect_filled(10, 10, 80, 40, 0xFF228844)
    canvas.finish()
    state.set("k1", k1 + 1)
    state.set("k2", k1 * 10 + acc)
end }
)luau");
        REQUIRE_MESSAGE(host.diagnostic().ok(), host.diagnostic().message);
        caliper_ui::UiFrameInput input;
        input.panel_id = "upload_atomic_panel";
        input.bound_sources = {{"texture", "texture", caliper::SourceState::ready, 4}};
        input.states = {{"k1", 1}, {"k2", 10}};
        auto draw = [&] {
            ui.new_frame();
            ImGui::Begin("Upload Atomic");
            auto out = host.draw(ImVec2(20, 30), ImVec2(620, 450), input, caliper_ui::sternbild_ui_look());
            ImGui::End();
            ui.end_frame();
            return out;
        };

        // Frame 1: scan stage privately stages scan_acc = 7.
        const auto scan = draw();
        REQUIRE(scan.loading);
        REQUIRE(scan.state_writes.empty());

        // Frame 2: final frame completes scan and waits for GPU upload with k1=1, writing k1=2, k2=17.
        const auto waiting = draw();
        REQUIRE(waiting.loading);
        REQUIRE(waiting.state_writes.empty());

        // External edit changes k1 -> 3 while upload waits.
        input.states["k1"] = 3;
        provider.complete = true;
        const auto out = draw();
        REQUIRE_FALSE(out.loading);
        // Non-scan k1 and k2 drop together; private scan_acc is preserved.
        REQUIRE(out.state_writes.size() == 1);
        CHECK(out.state_writes.front().id == "scan_acc");
        CHECK(out.state_writes.front().value == 7);
    }

    SUBCASE("held upload closes key-mask frame immediately on shared host and promotes or discards captures (R2-F1, R3-F1)") {
        struct SharedMaskUploadProvider final : caliper_ui::UiSceneProvider {
            bool complete = false;
            bool frame_active = false;
            int begins = 0;
            int commits = 0;
            int rollbacks = 0;
            std::set<std::string> skipped;
            std::set<std::string> next_mutated_spaces;
            std::map<std::string, std::shared_ptr<const int>> captures;
            std::map<std::string, int> applied_captures;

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
            bool begin_key_mask_frame() override {
                if (frame_active) return false;
                frame_active = true;
                ++begins;
                return true;
            }
            void finish_key_mask_frame(bool commit) override {
                frame_active = false;
                if (commit) ++commits;
                else ++rollbacks;
            }
            void skip_key_mask_merge(const std::set<std::string>& spaces) override {
                skipped.insert(spaces.begin(), spaces.end());
            }
            std::set<std::string> mutated_key_mask_spaces() const override { return next_mutated_spaces; }
            std::shared_ptr<const void> capture_key_mask_selection(const std::string& space) override {
                const auto it = captures.find(space);
                return it == captures.end() ? nullptr : it->second;
            }
            void apply_captured_key_mask(const std::string& space,
                                         const std::shared_ptr<const void>& capture) override {
                if (capture) applied_captures[space] = *static_cast<const int*>(capture.get());
            }
        };

        // 1) Shared synchronous host: Panel A enters wait_for_sources with NO mutated GPU masks;
        //    frame unconditionally rolls back immediately so mirrored CPU picks never leak, and
        //    sibling Panel B draws cleanly with no error card.
        {
            SharedMaskUploadProvider provider;
            HeadlessImGui ui;
            caliper_ui::UiPanelHost panel_a;
            caliper_ui::UiPanelHost panel_b;
            panel_a.set_scene_provider(&provider);
            panel_b.set_scene_provider(&provider);
            panel_a.set_piece("shared_a_nomask", "shared_a_nomask", R"luau(
--!strict
return { draw = function(_ctx: UiContext): ()
    local gain = params.get("gain") or 0
    canvas.begin("candidate", 200, 120)
    canvas.rect_filled(10, 10, 80, 40, 0xFF228844)
    canvas.finish()
    state.set("y", gain * 2)
    cursor.set({ step = 7 })
end }
)luau");
            panel_b.set_piece("shared_b", "shared_b", R"luau(
--!strict
return { draw = function(_ctx: UiContext): ()
    ui.text("Sibling B")
    state.set("b_ok", 1)
end }
)luau");
            caliper_ui::UiFrameInput input_a;
            input_a.panel_id = "panel_a";
            input_a.bound_sources = {{"texture", "texture", caliper::SourceState::ready, 4}};
            input_a.params = {{"gain", 2.0}, {"other", 1.0}};
            input_a.cursor.has_history = true;
            input_a.cursor.steps = {4, 7};
            input_a.cursor.step = 4;
            input_a.cursor.live = false;

            caliper_ui::UiFrameInput input_b;
            input_b.panel_id = "panel_b";

            ui.new_frame();
            ImGui::Begin("Shared No Mask");
            const auto wait_a = panel_a.draw(ImVec2(20, 30), ImVec2(300, 220), input_a, caliper_ui::sternbild_ui_look());
            CHECK(wait_a.loading);
            CHECK_FALSE(provider.frame_active);
            CHECK(provider.begins == 1);
            CHECK(provider.commits == 0);
            CHECK(provider.rollbacks == 1);
            const auto draw_b = panel_b.draw(ImVec2(320, 30), ImVec2(600, 220), input_b, caliper_ui::sternbild_ui_look());
            ImGui::End();
            ui.end_frame();
            CHECK(draw_b.error.ok());
            CHECK_FALSE(draw_b.error_card);
            CHECK_FALSE(provider.frame_active);
            CHECK(provider.commits == 1);
            CHECK(provider.rollbacks == 1);
            REQUIRE(draw_b.state_writes.size() == 1);
            CHECK(draw_b.state_writes.front().id == "b_ok");

            input_a.params["other"] = 9.0;
            provider.complete = true;
            ui.new_frame();
            ImGui::Begin("Shared No Mask Promote");
            const auto promoted = panel_a.draw(ImVec2(20, 30), ImVec2(300, 220), input_a, caliper_ui::sternbild_ui_look());
            ImGui::End();
            ui.end_frame();
            REQUIRE_FALSE(promoted.loading);
            CHECK(promoted.state_writes.size() == 1);
            REQUIRE(promoted.cursor_writes.size() == 1);
            CHECK(promoted.cursor_writes.front().step == 7);
            CHECK(provider.applied_captures.empty());
        }

        // 2) Shared synchronous host: Panel A mutates GPU mask "items" during wait_for_sources.
        //    Mask rolls back immediately on Frame 1 so Panel B draws cleanly; clean promotion re-applies capture.
        {
            SharedMaskUploadProvider provider;
            provider.next_mutated_spaces = {"items"};
            provider.captures["items"] = std::make_shared<const int>(5);
            HeadlessImGui ui;
            caliper_ui::UiPanelHost panel_a;
            caliper_ui::UiPanelHost panel_b;
            panel_a.set_scene_provider(&provider);
            panel_b.set_scene_provider(&provider);
            panel_a.set_piece("shared_a_mask_ok", "shared_a_mask_ok", R"luau(
--!strict
return { draw = function(_ctx: UiContext): ()
    canvas.begin("candidate", 200, 120)
    canvas.rect_filled(10, 10, 80, 40, 0xFF228844)
    canvas.finish()
    state.set("from_a", 1)
end }
)luau");
            panel_b.set_piece("shared_b_mask", "shared_b_mask", R"luau(
--!strict
return { draw = function(_ctx: UiContext): ()
    ui.text("Sibling B")
end }
)luau");
            caliper_ui::UiFrameInput input_a;
            input_a.panel_id = "panel_a";
            input_a.bound_sources = {{"texture", "texture", caliper::SourceState::ready, 4}};
            caliper_ui::UiFrameInput input_b;
            input_b.panel_id = "panel_b";

            ui.new_frame();
            ImGui::Begin("Shared Mutated Promote");
            const auto wait_a = panel_a.draw(ImVec2(20, 30), ImVec2(300, 220), input_a, caliper_ui::sternbild_ui_look());
            CHECK(wait_a.loading);
            CHECK_FALSE(provider.frame_active);
            CHECK(provider.commits == 0);
            CHECK(provider.rollbacks == 1);
            provider.next_mutated_spaces.clear();
            const auto draw_b = panel_b.draw(ImVec2(320, 30), ImVec2(600, 220), input_b, caliper_ui::sternbild_ui_look());
            ImGui::End();
            ui.end_frame();
            CHECK(draw_b.error.ok());
            CHECK_FALSE(draw_b.error_card);
            CHECK(provider.commits == 1);

            // Clean promotion re-applies the captured post-gesture selection for "items".
            provider.complete = true;
            ui.new_frame();
            ImGui::Begin("Shared Mutated Promote 2");
            const auto promoted = panel_a.draw(ImVec2(20, 30), ImVec2(300, 220), input_a, caliper_ui::sternbild_ui_look());
            ImGui::End();
            ui.end_frame();
            REQUIRE_FALSE(promoted.loading);
            CHECK(promoted.state_writes.size() == 1);
            REQUIRE(provider.applied_captures.count("items") == 1);
            CHECK(provider.applied_captures["items"] == 5);
            CHECK(provider.captures["items"].use_count() == 1);
        }

        // 3) Stale promotion discards pending mask capture without modifying provider or setting skip-all.
        {
            SharedMaskUploadProvider provider;
            provider.next_mutated_spaces = {"items"};
            provider.captures["items"] = std::make_shared<const int>(5);
            HeadlessImGui ui;
            caliper_ui::UiPanelHost host;
            host.set_scene_provider(&provider);
            host.set_piece("upload_mask_stale", "upload_mask_stale", R"luau(
--!strict
return { draw = function(_ctx: UiContext): ()
    local gain = params.get("gain") or 0
    canvas.begin("candidate", 200, 120)
    canvas.rect_filled(10, 10, 80, 40, 0xFF228844)
    canvas.finish()
    state.set("y", gain * 2)
    cursor.set({ step = 7 })
    cmd.run("run.set_param", { gain = gain })
end }
)luau");
            REQUIRE_MESSAGE(host.diagnostic().ok(), host.diagnostic().message);
            caliper_ui::UiFrameInput input;
            input.panel_id = "mask_panel";
            input.bound_sources = {{"texture", "texture", caliper::SourceState::ready, 4}};
            input.params = {{"gain", 2.0}};
            input.cursor.has_history = true;
            input.cursor.steps = {4, 7};
            input.cursor.step = 4;
            input.cursor.live = false;
            auto draw = [&] {
                ui.new_frame();
                ImGui::Begin("Mask Stale");
                auto out = host.draw(ImVec2(20, 30), ImVec2(620, 450), input, caliper_ui::sternbild_ui_look());
                ImGui::End();
                ui.end_frame();
                return out;
            };

            const auto waiting = draw();
            REQUIRE(waiting.loading);
            CHECK_FALSE(provider.frame_active);
            CHECK(provider.begins == 1);
            CHECK(provider.commits == 0);
            CHECK(provider.rollbacks == 1);
            CHECK(provider.captures["items"].use_count() == 2);

            // External edit to read param "gain" while upload waits.
            input.params["gain"] = 5.0;
            provider.complete = true;
            const auto promoted = draw();
            REQUIRE_FALSE(promoted.loading);
            CHECK(promoted.state_writes.empty());
            CHECK(promoted.cursor_writes.empty());
            CHECK(promoted.commands.empty());
            CHECK(promoted.commands_queued == 0);
            CHECK(provider.applied_captures.empty());
            CHECK(provider.captures["items"].use_count() == 1);
            CHECK(provider.skipped.count("") == 0);
        }

        // 4) set_scene_provider(nullptr) or swap during a held upload discards the pending frame and capture.
        {
            SharedMaskUploadProvider old_provider;
            SharedMaskUploadProvider new_provider;
            old_provider.next_mutated_spaces = {"items"};
            old_provider.captures["items"] = std::make_shared<const int>(5);
            new_provider.complete = true;
            HeadlessImGui ui;
            caliper_ui::UiPanelHost host;
            host.set_scene_provider(&old_provider);
            host.set_piece("upload_swap_provider", "upload_swap_provider", R"luau(
--!strict
return { draw = function(_ctx: UiContext): ()
    local tag = state.get("tag") :: number
    canvas.begin("candidate", 200, 120)
    canvas.rect_filled(10, 10, 80, 40, 0xFF228844)
    canvas.finish()
    state.set("out_tag", tag)
end }
)luau");
            caliper_ui::UiFrameInput input;
            input.bound_sources = {{"texture", "texture", caliper::SourceState::ready, 4}};
            input.states = {{"tag", 1}};

            auto draw = [&] {
                ui.new_frame();
                ImGui::Begin("Swap Provider");
                auto out = host.draw(ImVec2(20, 30), ImVec2(620, 450), input, caliper_ui::sternbild_ui_look());
                ImGui::End();
                ui.end_frame();
                return out;
            };

            const auto waiting = draw();
            REQUIRE(waiting.loading);
            CHECK_FALSE(old_provider.frame_active);
            CHECK(old_provider.rollbacks == 1);
            CHECK(old_provider.captures["items"].use_count() == 2);

            // Detach provider while upload is held; pending frame & mask capture must be cleared.
            host.set_scene_provider(nullptr);
            CHECK(old_provider.captures["items"].use_count() == 1);
            host.set_scene_provider(&new_provider);
            input.states["tag"] = 2;
            const auto fresh = draw();
            REQUIRE_FALSE(fresh.loading);
            CHECK(new_provider.applied_captures.empty());
            REQUIRE(fresh.state_writes.size() == 1);
            CHECK(fresh.state_writes.front().id == "out_tag");
            CHECK(fresh.state_writes.front().value == 2);
        }

        // 5) Teardown/reset paths (reset_frames, set_piece, set_refused, set_foreign_review, ~UiPanelHost)
        //    never leave an open key-mask frame on the provider and release held captures.
        for (const int teardown : {0, 1, 2, 3, 4}) {
            CAPTURE(teardown);
            SharedMaskUploadProvider provider;
            provider.next_mutated_spaces = {"items"};
            provider.captures["items"] = std::make_shared<const int>(5);
            HeadlessImGui ui;
            {
                caliper_ui::UiPanelHost host;
                host.set_scene_provider(&provider);
                host.set_piece("upload_teardown", "upload_teardown", R"luau(
--!strict
return { draw = function(_ctx: UiContext): ()
    canvas.begin("candidate", 200, 120)
    canvas.rect_filled(10, 10, 80, 40, 0xFF228844)
    canvas.finish()
end }
)luau");
                caliper_ui::UiFrameInput input;
                input.bound_sources = {{"texture", "texture", caliper::SourceState::ready, 4}};
                ui.new_frame();
                ImGui::Begin("Teardown");
                const auto waiting = host.draw(ImVec2(20, 30), ImVec2(620, 450), input, caliper_ui::sternbild_ui_look());
                ImGui::End();
                ui.end_frame();
                REQUIRE(waiting.loading);
                CHECK_FALSE(provider.frame_active);
                CHECK(provider.commits == 0);
                CHECK(provider.rollbacks == 1);

                if (teardown == 0) host.reset_frames();
                else if (teardown == 1) host.set_piece("other", "other", "return { draw = function(_ctx: UiContext) end }");
                else if (teardown == 2) host.set_refused("refused", {"E_REFUSED", "Refused"});
                else if (teardown == 3) {
                    caliper_ui::UiForeignReviewInfo info;
                    info.program_id = "foreign";
                    host.set_foreign_review(std::move(info));
                }
            }
            CHECK_FALSE(provider.frame_active);
            CHECK(provider.commits == 0);
            CHECK(provider.rollbacks == 1);
            CHECK(provider.applied_captures.empty());
            CHECK(provider.captures["items"].use_count() == 1);
        }
    }

    SUBCASE("synchronous multi-stage scan uses first-touch per-dependency baselines without false reset (R2-F2)") {
        HeadlessImGui ui;
        caliper_ui::UiPanelHost host;
        host.set_piece("sync_multistage_baseline", "sync_multistage_baseline", R"luau(
--!strict
return { draw = function(_ctx: UiContext): ()
    local stage = (state.get("scan_stage") :: number?) or 0
    if stage == 0 then
        local ka = state.get("k_a") :: number
        state.set("scan_stage", 1)
        state.set("seen_a", ka)
        cmd.run("run.eval", { stage = 0 })
        ui.scan_progress(1, 3)
        return
    elseif stage == 1 then
        local kb = state.get("k_b") :: number
        local pb = params.get("p_b") or 0
        local sel = picks.selection("ks_b")
        local sel_key = if sel and sel.key then sel.key else -1
        state.set("scan_stage", 2)
        state.set("seen_b", kb)
        state.set("seen_p", pb)
        state.set("seen_ks", sel_key)
        cmd.run("run.eval", { stage = 1 })
        ui.scan_progress(2, 3)
        return
    end
    local seen_a = state.get("seen_a") :: number
    local seen_b = state.get("seen_b") :: number
    local seen_p = state.get("seen_p") :: number
    local seen_ks = state.get("seen_ks") :: number
    state.set("summary", seen_a * 1000 + seen_b * 10 + seen_p + seen_ks)
    ui.text("Done")
end }
)luau");
        REQUIRE_MESSAGE(host.diagnostic().ok(), host.diagnostic().message);

        caliper_ui::UiFrameInput input;
        input.panel_id = "sync_scan_panel";
        input.run = "run_a";
        input.states = {{"k_a", 1}, {"k_b", 10}};
        input.params = {{"p_b", 1.0}};
        input.key_spaces["ks_b"].selection = make_pick("ks_b", 1);
        input.key_spaces["ks_b"].selection_seq = 1;

        auto draw = [&] {
            ui.new_frame();
            ImGui::Begin("Sync MultiStage");
            auto out = host.draw(ImVec2(20, 30), ImVec2(620, 450), input, caliper_ui::sternbild_ui_look());
            ImGui::End();
            ui.end_frame();
            return out;
        };

        // Stage 0 reads only k_a (not k_b, p_b, or ks_b).
        const auto s0 = draw();
        REQUIRE(s0.loading);
        REQUIRE(s0.commands.size() == 1);
        CHECK(s0.commands.front().args["stage"] == 0);

        // Between Stage 0 and Stage 1, edit k_b, p_b, and ks_b externally before Stage 1 touches them.
        input.states["k_b"] = 20;
        input.params["p_b"] = 2.0;
        input.key_spaces["ks_b"].selection = make_pick("ks_b", 3);
        input.key_spaces["ks_b"].selection_seq = 2;

        // Stage 1 reads k_b=20, p_b=2.0, ks_b=3 and must record those as first-touch baselines.
        const auto s1 = draw();
        REQUIRE(s1.loading);
        REQUIRE(s1.commands.size() == 1);
        CHECK(s1.commands.front().args["stage"] == 1);

        // Stage 2 completes cleanly without falsely resetting back to Stage 0.
        const auto done = draw();
        REQUIRE_FALSE(done.loading);
        bool saw_summary = false;
        for (const auto& w : done.state_writes) {
            if (w.id == "seen_b") CHECK(w.value == 20);
            if (w.id == "seen_p") CHECK(w.value == 2.0);
            if (w.id == "seen_ks") CHECK(w.value == 3);
            if (w.id == "summary") {
                saw_summary = true;
                CHECK(w.value == 1000 + 200 + 2 + 3);
            }
        }
        CHECK(saw_summary);

        // Now verify that changing k_b AFTER Stage 1 touched it DOES invalidate before Stage 2.
        const auto s0_b = draw();
        REQUIRE(s0_b.loading);
        REQUIRE(s0_b.commands.size() == 1);
        CHECK(s0_b.commands.front().args["stage"] == 0);

        input.states["k_b"] = 25;
        const auto s1_b = draw();
        REQUIRE(s1_b.loading);
        REQUIRE(s1_b.commands.size() == 1);
        CHECK(s1_b.commands.front().args["stage"] == 1);

        // External edit to k_b after Stage 1 read it must reset back to Stage 0.
        input.states["k_b"] = 30;
        const auto restarted = draw();
        REQUIRE(restarted.loading);
        REQUIRE(restarted.commands.size() == 1);
        CHECK(restarted.commands.front().args["stage"] == 0);
    }

    SUBCASE("held upload cross-run scan invalidation, final-frame overwrite, and external scan edit (F4)") {
        // 1) Cross-run switch invalidates held frame and clears staged scan keys (zero leak into run_b).
        {
            UploadProvider provider;
            HeadlessImGui ui;
            caliper_ui::UiPanelHost host;
            host.set_scene_provider(&provider);
            host.set_piece("upload_cross_run_scan", "upload_cross_run_scan", R"luau(
--!strict
return { draw = function(ctx: UiContext): ()
    local acc = state.get("scan_acc") :: string?
    if not acc then
        state.set("scan_acc", (ctx.run or "") .. "_staged")
        ui.scan_progress(1, 2)
        return
    end
    canvas.begin("candidate", 200, 120)
    canvas.rect_filled(10, 10, 80, 40, if ctx.run == "run_b" then 0xFF2266CC else 0xFF228844)
    canvas.finish()
    state.set("published_acc", acc)
end }
)luau");
            REQUIRE_MESSAGE(host.diagnostic().ok(), host.diagnostic().message);
            caliper_ui::UiFrameInput input;
            input.run = "run_a";
            input.bound_sources = {{"texture", "texture", caliper::SourceState::ready, 4}};
            auto draw = [&] {
                ui.new_frame();
                ImGui::Begin("Cross Run Scan");
                auto out = host.draw(ImVec2(20, 30), ImVec2(620, 450), input, caliper_ui::sternbild_ui_look());
                ImGui::End();
                ui.end_frame();
                return out;
            };

            REQUIRE(draw().loading);   // Stage 0 on run_a stages scan_acc = "run_a_staged".
            REQUIRE(draw().loading);   // Final frame on run_a waits for upload.

            // Switch to run_b before upload completes: pending frame invalidates and scan clears.
            input.run = "run_b";
            provider.complete = true;
            const auto stage0_b = draw();
            REQUIRE(stage0_b.loading);
            CHECK(stage0_b.state_writes.empty());

            // Next draw completes run_b cleanly with "run_b_staged" (never "run_a_staged").
            const auto done_b = draw();
            REQUIRE_FALSE(done_b.loading);
            bool saw_scan = false;
            bool saw_pub = false;
            for (const auto& w : done_b.state_writes) {
                if (w.id == "scan_acc") {
                    saw_scan = true;
                    CHECK(w.value == "run_b_staged");
                }
                if (w.id == "published_acc") {
                    saw_pub = true;
                    CHECK(w.value == "run_b_staged");
                }
            }
            CHECK(saw_scan);
            CHECK(saw_pub);
        }

        // 2) Stale final-frame overwrite of a scan key drops; only uncorrupted staged value survives.
        {
            UploadProvider provider;
            HeadlessImGui ui;
            caliper_ui::UiPanelHost host;
            host.set_scene_provider(&provider);
            host.set_piece("upload_scan_overwrite", "upload_scan_overwrite", R"luau(
--!strict
return { draw = function(_ctx: UiContext): ()
    local acc = state.get("scan_acc") :: number?
    if not acc then
        state.set("scan_acc", 7)
        ui.scan_progress(1, 2)
        return
    end
    local k1 = state.get("k1") :: number
    canvas.begin("candidate", 200, 120)
    canvas.rect_filled(10, 10, 80, 40, 0xFF228844)
    canvas.finish()
    state.set("scan_acc", k1 * 100)
    state.set("k2", k1 * 10 + acc)
end }
)luau");
            caliper_ui::UiFrameInput input;
            input.bound_sources = {{"texture", "texture", caliper::SourceState::ready, 4}};
            input.states = {{"k1", 1}, {"k2", 0}};
            auto draw = [&] {
                ui.new_frame();
                ImGui::Begin("Scan Overwrite");
                auto out = host.draw(ImVec2(20, 30), ImVec2(620, 450), input, caliper_ui::sternbild_ui_look());
                ImGui::End();
                ui.end_frame();
                return out;
            };

            REQUIRE(draw().loading);  // Stage 0 stages scan_acc = 7.
            REQUIRE(draw().loading);  // Final frame waits with k1 = 1, writing scan_acc = 100, k2 = 17.
            input.states["k1"] = 3;
            provider.complete = true;
            const auto out = draw();
            REQUIRE_FALSE(out.loading);
            REQUIRE(out.state_writes.size() == 1);
            CHECK(out.state_writes.front().id == "scan_acc");
            CHECK(out.state_writes.front().value == 7);
        }

        // 3) External display edit to scan_acc while upload waits wins over staged scan_acc.
        {
            UploadProvider provider;
            HeadlessImGui ui;
            caliper_ui::UiPanelHost host;
            host.set_scene_provider(&provider);
            host.set_piece("upload_scan_ext_edit", "upload_scan_ext_edit", R"luau(
--!strict
return { draw = function(_ctx: UiContext): ()
    local acc = state.get("scan_acc") :: number?
    if not acc then
        state.set("scan_acc", 7)
        ui.scan_progress(1, 2)
        return
    end
    canvas.begin("candidate", 200, 120)
    canvas.rect_filled(10, 10, 80, 40, 0xFF228844)
    canvas.finish()
    state.set("derived", acc * 2)
end }
)luau");
            caliper_ui::UiFrameInput input;
            input.bound_sources = {{"texture", "texture", caliper::SourceState::ready, 4}};
            auto draw = [&] {
                ui.new_frame();
                ImGui::Begin("Scan Ext Edit");
                auto out = host.draw(ImVec2(20, 30), ImVec2(620, 450), input, caliper_ui::sternbild_ui_look());
                ImGui::End();
                ui.end_frame();
                return out;
            };

            REQUIRE(draw().loading);  // Stage 0 stages scan_acc = 7.
            REQUIRE(draw().loading);  // Final frame waits for upload.
            input.states["scan_acc"] = 99;
            provider.complete = true;
            const auto out = draw();
            REQUIRE_FALSE(out.loading);
            CHECK(out.state_writes.empty());
        }
    }
}
