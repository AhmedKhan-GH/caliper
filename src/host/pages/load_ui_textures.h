// Dear ImGui lets the renderer service its texture list before a draw.
#pragma once

#include "../../builder/load_log.h"

#include <imgui.h>

namespace caliper_host {

template <typename Draw>
void draw_with_texture_timings(ImDrawData* data, void (*update)(ImTextureData*), Draw draw) {
    if (!caliper_load::file || !data->Textures || data->CmdLists.Size == 0 ||
        static_cast<int>(data->DisplaySize.x * data->FramebufferScale.x) <= 0 ||
        static_cast<int>(data->DisplaySize.y * data->FramebufferScale.y) <= 0) {
        draw();
        return;
    }

    // Keep the backend's order, including retirements. Only writes get a time span.
    auto* textures = data->Textures;
    for (auto* texture : *textures) {
        if (texture->Status == ImTextureStatus_OK) continue;
        if (texture->Status == ImTextureStatus_WantCreate || texture->Status == ImTextureStatus_WantUpdates) {
            caliper_load::Span upload{"gpu.upload", "ImGui texture"};
            update(texture);
        } else {
            update(texture);
        }
    }
    data->Textures = nullptr;  // The backend already received each request for this draw.
    draw();
    data->Textures = textures;
}

}  // namespace caliper_host
