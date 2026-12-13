#pragma once

#include <imgui_internal.h>

#include <string_view>

namespace caliper_test {

inline bool has_visible_indices(const ImDrawList* list) {
    const auto index_count = static_cast<unsigned int>(list->IdxBuffer.Size);
    const auto vertex_count = static_cast<unsigned int>(list->VtxBuffer.Size);
    for (const auto& command : list->CmdBuffer) {
        const ImRect clip(command.ClipRect);
        if (clip.Min.x >= clip.Max.x || clip.Min.y >= clip.Max.y ||
            command.IdxOffset > index_count || command.ElemCount > index_count - command.IdxOffset) {
            continue;
        }
        const auto end = command.IdxOffset + command.ElemCount;
        for (auto index = command.IdxOffset; index + 2 < end; index += 3) {
            const auto a = command.VtxOffset + list->IdxBuffer[index];
            const auto b = command.VtxOffset + list->IdxBuffer[index + 1];
            const auto c = command.VtxOffset + list->IdxBuffer[index + 2];
            if (a >= vertex_count || b >= vertex_count || c >= vertex_count)
                continue;
            const ImVec2 p = list->VtxBuffer[a].pos;
            const ImVec2 q = list->VtxBuffer[b].pos;
            const ImVec2 r = list->VtxBuffer[c].pos;
            const ImVec2 center((p.x + q.x + r.x) / 3.0f, (p.y + q.y + r.y) / 3.0f);
            if (clip.Contains(center) && ImTriangleArea(p, q, r) > 0.0f)
                return true;
        }
    }
    return false;
}

inline bool tooltip_paints(const ImDrawList* list) {
    return list->_OwnerName && std::string_view(list->_OwnerName) == "##Tooltip_00" &&
        has_visible_indices(list);
}

}  // namespace caliper_test
