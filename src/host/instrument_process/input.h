#pragma once

#include "protocol.h"
#include <imgui_internal.h>
#include <deque>

namespace caliper_surface {

// The parent owns chrome, popups and host shortcuts. A press in the surface
// owns its drag through release, even when the pointer crosses a page bar.
class Input {
public:
    void collect(const ImRect& area, bool blocked, std::deque<Request>& out) {
        auto& g = *ImGui::GetCurrentContext();
        const bool overlay = blocked || ImGui::IsPopupOpen(nullptr,
            ImGuiPopupFlags_AnyPopupId | ImGuiPopupFlags_AnyPopupLevel);
        focus(!overlay && keyboard_ && app_focused_, out);
        for (const auto& event : g.InputEventsTrail) {
            Request r;
            switch (event.Type) {
            case ImGuiInputEventType_Focus:
                app_focused_ = event.AppFocused.Focused;
                focus(!overlay && keyboard_ && app_focused_, out);
                continue;
            case ImGuiInputEventType_MousePos:
                pointer_ = {event.MousePos.PosX, event.MousePos.PosY};
                if (overlay) continue;
                r.kind = Kind::pointer;
                r.x = pointer_.x - area.Min.x;
                r.y = pointer_.y - area.Min.y;
                break;
            case ImGuiInputEventType_MouseButton: {
                const auto mask = 1u << event.MouseButton.Button;
                if (event.MouseButton.Down) {
                    keyboard_ = !overlay && area.Contains(pointer_) && !g.HoveredWindow;
                    focus(keyboard_ && app_focused_, out);
                    if (!keyboard_) continue;
                    buttons_ |= mask;
                } else {
                    if (!(buttons_ & mask)) continue;
                    buttons_ &= ~mask;
                }
                r.kind = Kind::button;
                r.code = event.MouseButton.Button;
                r.x = event.MouseButton.Down;
                break;
            }
            case ImGuiInputEventType_MouseWheel:
                if (overlay || !area.Contains(pointer_) || g.HoveredWindow) continue;
                r.kind = Kind::wheel;
                r.x = event.MouseWheel.WheelX;
                r.y = event.MouseWheel.WheelY;
                break;
            case ImGuiInputEventType_Key:
                if (!focused_) continue;
                r.kind = Kind::key;
                r.code = event.Key.Key;
                r.x = event.Key.Down;
                r.y = event.Key.AnalogValue;
                break;
            case ImGuiInputEventType_Text:
                if (!focused_) continue;
                r.kind = Kind::text;
                r.code = event.Text.Char;
                break;
            default: continue;
            }
            out.push_back(r);
        }
    }

    bool focused() const { return focused_; }

private:
    void focus(bool value, std::deque<Request>& out) {
        if (value == focused_) return;
        focused_ = value;
        if (!focused_) buttons_ = 0;
        out.push_back({Kind::focus, static_cast<uint32_t>(value)});
    }
    ImVec2 pointer_{-FLT_MAX, -FLT_MAX};
    unsigned buttons_ = 0;
    bool keyboard_ = true;
    bool focused_ = true;
    bool app_focused_ = true;
};

} // namespace caliper_surface
