#pragma once

#include "input_queue.h"
#include <imgui_internal.h>

namespace caliper_surface {

inline void apply_input(const Request& r, ImGuiIO& io) {
    switch (r.kind) {
    case Kind::pointer: io.AddMousePosEvent(r.x, r.y); break;
    case Kind::button: io.AddMouseButtonEvent(r.code, r.x != 0); break;
    case Kind::wheel: io.AddMouseWheelEvent(r.x, r.y); break;
    case Kind::key: {
        // The app already applied the macOS Ctrl/Super mapping to its event trail.
        const bool mac = io.ConfigMacOSXBehaviors;
        io.ConfigMacOSXBehaviors = false;
        io.AddKeyAnalogEvent(static_cast<ImGuiKey>(r.code), r.x != 0, r.y);
        io.ConfigMacOSXBehaviors = mac;
        break;
    }
    case Kind::text: io.AddInputCharacter(r.code); break;
    case Kind::focus: io.AddFocusEvent(r.code != 0); break;
    case Kind::reset_input:
        io.ClearEventsQueue();
        io.ClearInputKeys();
        io.ClearInputMouse();
        break;
    case Kind::accept_service:
    case Kind::frame: break;
    }
}

// The parent owns chrome, popups and host shortcuts. A press in the surface
// owns its drag through release, even when the pointer crosses a page bar.
class Input {
public:
    void collect(const ImRect& area, bool blocked, InputQueue& out) {
        auto& g = *ImGui::GetCurrentContext();
        if (!ImGui::IsMousePosValid(&pointer_)) pointer_ = g.IO.MousePos;
        const bool overlay = blocked || ImGui::IsPopupOpen(nullptr,
            ImGuiPopupFlags_AnyPopupId | ImGuiPopupFlags_AnyPopupLevel);
        if (g.InputEventsTrail.Size > static_cast<int>(kFrameInputLimit)) out.reset();
        if (out.overflowed()) {
            pointer_ = g.IO.MousePos;
            app_focused_ = !g.IO.AppFocusLost;
            buttons_ = 0;
            focused_ = false;
            return;
        }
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
                    out.push({Kind::pointer, 0, pointer_.x - area.Min.x, pointer_.y - area.Min.y});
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
            out.push(r);
        }
        if (out.overflowed()) {
            buttons_ = 0;
            focused_ = false;
        }
    }

    void geometry_changed(InputQueue& out) {
        // Zoom puts the pre-event position on the new grid. Replay motion
        // from there so a later move cannot change an earlier press.
        pointer_ = ImGui::GetIO().MousePosPrev;
        buttons_ = 0;
        focused_ = false;
        out.geometry_changed();
    }

    bool focused() const { return focused_; }

private:
    void focus(bool value, InputQueue& out) {
        if (value == focused_) return;
        focused_ = value;
        if (!focused_) buttons_ = 0;
        out.push({Kind::focus, static_cast<uint32_t>(value)});
    }
    ImVec2 pointer_{-FLT_MAX, -FLT_MAX};
    unsigned buttons_ = 0;
    bool keyboard_ = true;
    bool focused_ = true;
    bool app_focused_ = true;
};

} // namespace caliper_surface
