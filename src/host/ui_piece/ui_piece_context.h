#pragma once

#include "ui_piece/ui_imgui_internal.h"
#include "ui_piece/ui_piece_fonts.h"

#include <implot_internal.h>
#include <implot3d_internal.h>

namespace caliper_ui {

struct PieceContext {
    ImGuiContext* imgui = nullptr;
    ImPlotContext* implot = nullptr;
    UiPlot3DStore plots3d;
    UiPieceFonts fonts;
    std::weak_ptr<UiPlotAppearanceHistory> plot_history;
    ImGuiID plot_body_id = 0;

    ~PieceContext() {
        if (!imgui) return;
        UiPieceContextScope parent;
        select();
        ImPlot3D::DestroyContext(plots3d.context);
        plots3d.context = nullptr;
        ImPlot::DestroyContext(implot);
        ImGui::DestroyContext(imgui);
    }

    void create() {
        if (imgui) return;
        UiPieceContextScope parent;
        imgui = ImGui::CreateContext();
        ImGui::SetCurrentContext(imgui);
        implot = ImPlot::CreateContext();
        plots3d.context = ImPlot3D::CreateContext();
        imgui->IO.IniFilename = nullptr;
        imgui->IO.LogFilename = nullptr;
    }

    void select() const {
        ImGui::SetCurrentContext(imgui);
        ImPlot::SetCurrentContext(implot);
        ImPlot3D::SetCurrentContext(plots3d.context);
    }

    void bind_plot_history(const std::shared_ptr<UiPlotAppearanceHistory>& history, ImGuiID body) {
        if (plot_history.lock() == history && plot_body_id == body)
            return;
        // A different destination or body has its own plot identities.
        ImPlot::BustPlotCache();
        plot_history = history;
        plot_body_id = body;
    }

    void prepare(const UiPieceContextScope& parent) {
        ImGuiIO& io = imgui->IO;
        const ImGuiIO& parent_io = parent.imgui->IO;
        io.BackendFlags = ImGuiBackendFlags_RendererHasTextures |
            (parent_io.BackendFlags & ImGuiBackendFlags_RendererHasVtxOffset);
        io.ConfigInputTextCursorBlink = parent_io.ConfigInputTextCursorBlink;
        io.ConfigInputTextEnterKeepActive = parent_io.ConfigInputTextEnterKeepActive;
        io.ConfigErrorRecovery = parent_io.ConfigErrorRecovery;
        io.ConfigErrorRecoveryEnableAssert = parent_io.ConfigErrorRecoveryEnableAssert;
        io.ConfigErrorRecoveryEnableDebugLog = parent_io.ConfigErrorRecoveryEnableDebugLog;
        io.ConfigErrorRecoveryEnableTooltip = parent_io.ConfigErrorRecoveryEnableTooltip;
        imgui->ErrorCallback = parent.imgui->ErrorCallback;
        imgui->ErrorCallbackUserData = parent.imgui->ErrorCallbackUserData;
        io.MouseDoubleClickTime = parent_io.MouseDoubleClickTime;
        io.MouseDoubleClickMaxDist = parent_io.MouseDoubleClickMaxDist;
        io.MouseDragThreshold = parent_io.MouseDragThreshold;
        io.KeyRepeatDelay = parent_io.KeyRepeatDelay;
        io.KeyRepeatRate = parent_io.KeyRepeatRate;

        const ImGuiPlatformIO& platform = parent.imgui->PlatformIO;
        imgui->PlatformIO.Renderer_TextureMaxWidth = platform.Renderer_TextureMaxWidth;
        imgui->PlatformIO.Renderer_TextureMaxHeight = platform.Renderer_TextureMaxHeight;
        // These callbacks are only identifiers on the producing context.
        // The compositor supplies the destination operations when it replays.
        imgui->PlatformIO.DrawCallback_ResetRenderState = platform.DrawCallback_ResetRenderState;
        imgui->PlatformIO.DrawCallback_SetSamplerNearest = platform.DrawCallback_SetSamplerNearest;
        imgui->PlatformIO.DrawCallback_SetSamplerLinear = platform.DrawCallback_SetSamplerLinear;

        if (parent.implot) {
            auto& source = parent.implot->ColormapData;
            auto& target = implot->ColormapData;
            implot->Style = parent.implot->Style;
            const auto colormap = implot->Style.Colormap;
            const char* name = source.GetName(colormap);
            int mapped = target.GetIndex(name);
            if (mapped < 0)
                mapped = target.Append(name, source.GetKeys(colormap), source.GetKeyCount(colormap), source.IsQual(colormap));
            implot->Style.Colormap = mapped;
            implot->InputMap = parent.implot->InputMap;
        }
        if (parent.implot3d) {
            auto& source = parent.implot3d->ColormapData;
            auto& target = plots3d.context->ColormapData;
            auto& style = plots3d.context->Style;
            style = parent.implot3d->Style;
            const auto colormap = style.Colormap;
            const char* name = source.GetName(colormap);
            int mapped = target.GetIndex(name);
            if (mapped < 0)
                mapped = target.Append(name, source.GetKeys(colormap), source.GetKeyCount(colormap), source.IsQual(colormap));
            style.Colormap = mapped;
        }
    }
};

constexpr ImGuiWindowFlags kPieceBodyFlags = ImGuiWindowFlags_NoBackground;

inline void begin_piece_body(ImVec2 size, bool flush_padding, bool placeholder) {
    const ImGuiWindowFlags scroll_flags = (flush_padding || placeholder)
        ? ImGuiWindowFlags_NoScrollbar | ImGuiWindowFlags_NoScrollWithMouse : 0;
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, flush_padding ? ImVec2(0.0f, 0.0f) : ImVec2(10.0f, 8.0f));
    ImGui::PushStyleVar(ImGuiStyleVar_ItemSpacing, flush_padding ? ImVec2(0.0f, 0.0f) : ImVec2(8.0f, 6.0f));
    ImGui::BeginChild("##ui_piece_body", size,
        flush_padding ? ImGuiChildFlags_None : ImGuiChildFlags_AlwaysUseWindowPadding,
        kPieceBodyFlags | scroll_flags);
}

} // namespace caliper_ui
