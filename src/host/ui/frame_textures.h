#pragma once

#include <imgui_internal.h>

#include <map>
#include <memory>

namespace caliper_ui {

// A raw ImTextureID does not own its image. Each context keeps its scene
// targets until submission. Metal retains encoded textures through GPU completion.
using FrameTextures = std::map<ImTextureID, std::shared_ptr<const void>>;

inline void release_frame_textures(ImGuiContext*, ImGuiContextHook* hook) {
    auto* textures = static_cast<FrameTextures*>(hook->UserData);
    if (hook->Type == ImGuiContextHookType_Shutdown) delete textures;
    else textures->clear();
}

inline FrameTextures& frame_textures() {
    ImGuiContext* context = ImGui::GetCurrentContext();
    for (const auto& hook : context->Hooks)
        if (hook.Callback == release_frame_textures)
            return *static_cast<FrameTextures*>(hook.UserData);

    auto* textures = new FrameTextures;
    ImGuiContextHook hook;
    hook.Callback = release_frame_textures;
    hook.UserData = textures;
    hook.Type = ImGuiContextHookType_NewFramePre;
    ImGui::AddContextHook(context, &hook);
    hook.Type = ImGuiContextHookType_Shutdown;
    ImGui::AddContextHook(context, &hook);
    return *textures;
}

}  // namespace caliper_ui
