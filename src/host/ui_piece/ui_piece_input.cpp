#include "ui_piece_input.h"
#include "ui_piece_replay.h"

#include <imgui_internal.h>

#include <algorithm>
#include <array>
#include <cfloat>
#include <cstdint>
#include <deque>
#include <utility>
#include <vector>

namespace caliper_ui {
namespace {

constexpr ImVec2 no_pointer{-FLT_MAX, -FLT_MAX};
constexpr ImGuiKey modifiers[]{ImGuiMod_Ctrl, ImGuiMod_Shift, ImGuiMod_Alt, ImGuiMod_Super};
constexpr ImGuiKey wheel_keys[]{ImGuiKey_MouseWheelX, ImGuiKey_MouseWheelY};
constexpr ImGuiKey navigation_keys[]{
    ImGuiKey_Tab, ImGuiKey_LeftArrow, ImGuiKey_RightArrow, ImGuiKey_UpArrow, ImGuiKey_DownArrow,
    ImGuiKey_PageUp, ImGuiKey_PageDown, ImGuiKey_Home, ImGuiKey_End, ImGuiKey_Enter,
    ImGuiKey_KeypadEnter, ImGuiKey_Space, ImGuiKey_Escape,
    ImGuiKey_GamepadDpadLeft, ImGuiKey_GamepadDpadRight, ImGuiKey_GamepadDpadUp, ImGuiKey_GamepadDpadDown,
    ImGuiKey_GamepadFaceDown, ImGuiKey_GamepadFaceRight,
};

using Axes = unsigned int;
constexpr Axes axis_bit(int axis) { return 1u << axis; }

Axes scroll_axes(const ImGuiWindow& window) {
    if (window.Collapsed || (window.Flags & (ImGuiWindowFlags_NoScrollWithMouse | ImGuiWindowFlags_NoMouseInputs)))
        return 0;
    return (window.ScrollMax.x != 0.0f ? axis_bit(ImGuiAxis_X) : 0) |
        (window.ScrollMax.y != 0.0f ? axis_bit(ImGuiAxis_Y) : 0);
}

class CurrentContext {
public:
    explicit CurrentContext(ImGuiContext& context) : saved_(ImGui::GetCurrentContext()) {
        ImGui::SetCurrentContext(&context);
    }
    ~CurrentContext() { ImGui::SetCurrentContext(saved_); }

private:
    ImGuiContext* saved_;
};

struct InputBatch {
    int frame;
    double time;
    std::vector<ImGuiInputEvent> events;
    bool blur = false;
    bool dismiss_popup = false;
    ImVec2 wheel_position = no_pointer;
};

ImGuiInputEvent pointer_event(ImVec2 pos, ImGuiMouseSource source) {
    ImGuiInputEvent event;
    event.Type = ImGuiInputEventType_MousePos;
    event.Source = ImGuiInputSource_Mouse;
    event.MousePos = {pos.x, pos.y, source};
    return event;
}

ImGuiInputEvent key_event(ImGuiKey key, bool down, float analog) {
    ImGuiInputEvent event;
    event.Type = ImGuiInputEventType_Key;
    event.Source = ImGui::IsGamepadKey(key) ? ImGuiInputSource_Gamepad : ImGuiInputSource_Keyboard;
    event.Key = {key, down, analog};
    return event;
}

ImGuiInputEvent button_event(int button, bool down, ImGuiMouseSource source) {
    ImGuiInputEvent event;
    event.Type = ImGuiInputEventType_MouseButton;
    event.Source = ImGuiInputSource_Mouse;
    event.MouseButton = {button, down, source};
    return event;
}

ImGuiInputEvent text_event(unsigned int character) {
    ImGuiInputEvent event;
    event.Type = ImGuiInputEventType_Text;
    event.Source = ImGuiInputSource_Keyboard;
    event.Text.Char = character;
    return event;
}

void blur_piece(ImGuiContext* piece, ImGuiContextHook* hook) {
    ImGui::RemoveContextHook(piece, hook->HookId);
    ImGui::ClearActiveID();
    ImGui::FocusWindow(nullptr);
}

const char* get_clipboard(ImGuiContext* piece) {
    auto* host = static_cast<ImGuiContext*>(piece->PlatformIO.Platform_ClipboardUserData);
    if (!host || !host->PlatformIO.Platform_GetClipboardTextFn)
        return nullptr;
    const CurrentContext current(*host);
    return host->PlatformIO.Platform_GetClipboardTextFn(host);
}

void set_clipboard(ImGuiContext* piece, const char* text) {
    auto* host = static_cast<ImGuiContext*>(piece->PlatformIO.Platform_ClipboardUserData);
    if (host && host->PlatformIO.Platform_SetClipboardTextFn) {
        const CurrentContext current(*host);
        host->PlatformIO.Platform_SetClipboardTextFn(host, text);
    }
}

int key_index(ImGuiKey key) {
    return ImGui::ConvertSingleModFlagToKey(key) - ImGuiKey_NamedKey_BEGIN;
}

}  // namespace

struct UiPieceInput::State {
    explicit State(UiPieceInput& input) : input(input) {}

    struct ScrollHit {
        ImRect rect;
        ImRect hole;
        Axes axes;
    };

    UiPieceInput& input;
    Host* host = nullptr;
    int observed_frame = -1;
    int presented_frame = -1;
    ImGuiContext* held_piece = nullptr;
    ImGuiID child_id = 0;
    ImGuiID viewport_id = 0;
    ImVec2 body_origin;
    ImVec2 display_origin;
    ImRect body, pen;
    std::vector<HitRect> popups;
    std::uint64_t popup_order = 0;
    ImGuiID popup_viewport_id = 0;
    bool popup_measuring = false;
    ImGuiWindow* private_body = nullptr;
    bool live = false;
    int captured_button = -1;
    std::uint64_t dismissal = 0;
    ImGuiID nav_body_id = 0;
    short nav_layers = 0;
    bool nav_scroll_y = false;
    bool activate_body = false;
    ImGuiID scroll_viewport_id = 0;
    std::vector<ScrollHit> scroll_hits;
    ImVec2 wheel_item_pointer = no_pointer;
    Axes hovered_wheel_axes = 0;
    Axes active_wheel_axes = 0;
    Axes locked_scroll_axes = 0;
    double private_frame_time = 0.0;
    ImVec2 private_frame_origin;
    double scroll_lock_deadline = 0.0;
    ImVec2 scroll_lock_pointer;
    bool dismiss_popup = false;
    bool cancel_input = false;
    ImGuiKeyChord initial_modifiers = 0;
    std::deque<InputBatch> batches;
    ImVec2 pointer = no_pointer;
    double input_time = 0.0;
    ImGuiPlatformImeData ime;
    ImGuiMouseCursor cursor = ImGuiMouseCursor_Arrow;
    bool capture_keyboard = false;
    bool active_text = false;
    unsigned int motion_first_id = 0;
    unsigned int motion_host_first_id = 0;
    int motion_count = 0;
    int motion_trail_start = 0;
    ImVec2 wheel_previous_valid_position = no_pointer;

    void accept_scroll(const ImGuiContext& piece);
    bool moves_past_scroll_lock(ImVec2 position, const ImGuiIO& io) const;
    bool keeps_scroll_lock(ImVec2 position, const ImGuiIO& io, double display_time) const;
    Axes wheel_axes(ImVec2 position, const ImGuiIO& io, double display_time, bool ctrl, bool shift) const;
    void apply_nav(ImGuiWindow& child) const;
};

void UiPieceInput::State::accept_scroll(const ImGuiContext& piece) {
    scroll_viewport_id = viewport_id;
    scroll_hits.clear();
    hovered_wheel_axes = active_wheel_axes = locked_scroll_axes = 0;
    scroll_lock_deadline = 0.0;
    if (!private_body)
        return;

    const auto* root = private_body->RootWindow;
    const auto within_body = [&](ImGuiWindow* window) {
        return window && window->RootWindow == root &&
            ImGui::IsWindowChildOf(window, private_body, false, false);
    };
    const ImVec2 origin = private_body->Pos;
    const ImVec2 offset(-origin.x, -origin.y);
    wheel_item_pointer = piece.IO.MousePos;
    wheel_item_pointer.x -= origin.x;
    wheel_item_pointer.y -= origin.y;
    for (int axis = 0; axis < IM_COUNTOF(wheel_keys); ++axis) {
        const auto owner = piece.KeysOwnerData[key_index(wheel_keys[axis])].OwnerNext;
        if (owner == ImGuiKeyOwner_NoOwner || owner == ImGuiKeyOwner_Any ||
            piece.WindowsById.GetVoidPtr(owner)) {
            continue;
        }
        if (owner == piece.ActiveId && within_body(piece.ActiveIdWindow))
            active_wheel_axes |= axis_bit(axis);
        if (within_body(piece.HoveredWindow))
            hovered_wheel_axes |= axis_bit(axis);
    }

    if (within_body(piece.WheelingWindow)) {
        locked_scroll_axes = scroll_axes(*piece.WheelingWindow);
        scroll_lock_deadline = private_frame_time + piece.WheelingWindowReleaseTimer;
        scroll_lock_pointer = piece.WheelingWindowRefMousePos;
    }

    // Use the order that FindHoveredWindowEx sees on the next private frame.
    for (int index = piece.Windows.Size - 1; index >= 0; --index) {
        auto* window = piece.Windows[index];
        if (!window->Active || window->Hidden || !within_body(window) ||
            (window->Flags & (ImGuiWindowFlags_NoMouseInputs | ImGuiWindowFlags_Tooltip))) {
            continue;
        }
        auto padding = piece.Style.TouchExtraPadding;
        if (!(window->Flags & (ImGuiWindowFlags_NoResize | ImGuiWindowFlags_AlwaysAutoResize))) {
            padding.x = std::max(padding.x, piece.Style.WindowBorderHoverPadding);
            padding.y = std::max(padding.y, piece.Style.WindowBorderHoverPadding);
        }
        ImRect rect = window->OuterRectClipped;
        rect.Expand(padding);
        rect.Translate(offset);
        ImRect hole;
        if (window->HitTestHoleSize.x != 0) {
            const ImVec2 min(window->Pos.x + window->HitTestHoleOffset.x + offset.x,
                             window->Pos.y + window->HitTestHoleOffset.y + offset.y);
            hole = ImRect(min, ImVec2(min.x + window->HitTestHoleSize.x, min.y + window->HitTestHoleSize.y));
        }

        // FindBestWheelingWindow walks the parents independently for each axis.
        Axes axes = 0;
        for (int axis = 0; !window->Collapsed && axis < IM_COUNTOF(wheel_keys); ++axis) {
            for (auto* ancestor = window; within_body(ancestor); ancestor = ancestor->ParentWindow) {
                const bool bubbles = (ancestor->Flags & ImGuiWindowFlags_NoScrollWithMouse) &&
                    !(ancestor->Flags & ImGuiWindowFlags_NoMouseInputs);
                if (ancestor->ScrollMax[axis] != 0.0f && !bubbles) {
                    axes |= scroll_axes(*ancestor) & axis_bit(axis);
                    break;
                }
            }
        }
        scroll_hits.push_back({rect, hole, axes});
    }
}

bool UiPieceInput::State::moves_past_scroll_lock(ImVec2 position, const ImGuiIO& io) const {
    const ImVec2 distance(position.x - scroll_lock_pointer.x, position.y - scroll_lock_pointer.y);
    return ImLengthSqr(distance) > io.MouseDragThreshold * io.MouseDragThreshold;
}

bool UiPieceInput::State::keeps_scroll_lock(ImVec2 position, const ImGuiIO& io, double display_time) const {
    return locked_scroll_axes && display_time < scroll_lock_deadline &&
        !moves_past_scroll_lock(position, io);
}

Axes UiPieceInput::State::wheel_axes(ImVec2 position, const ImGuiIO& io, double display_time,
                                   bool ctrl, bool shift) const {
    const ImVec2 local(position.x - body_origin.x, position.y - body_origin.y);
    Axes owned = active_wheel_axes;
    if (body.Contains(position) && local.x == wheel_item_pointer.x && local.y == wheel_item_pointer.y)
        owned |= hovered_wheel_axes;
    if (ctrl)
        return owned;

    Axes scroll = 0;
    if (keeps_scroll_lock(position, io, display_time)) {
        scroll = locked_scroll_axes;
    } else if (body.Contains(position)) {
        for (const auto& hit : scroll_hits) {
            if (hit.rect.Contains(local) && !hit.hole.Contains(local)) {
                scroll = hit.axes;
                break;
            }
        }
    }
    if (shift && !io.ConfigMacOSXBehaviors)
        scroll = (scroll & axis_bit(ImGuiAxis_X)) ? axis_bit(ImGuiAxis_Y) : 0;
    return owned | scroll;
}

void UiPieceInput::State::apply_nav(ImGuiWindow& child) const {
    child.DC.NavLayersActiveMask = nav_layers;
    child.DC.NavWindowHasScrollY = nav_scroll_y;
}

struct UiPieceInput::Host {
    explicit Host(ImGuiContext& context) : context(context) {}

    enum class Region { none, host, body, popup, outside_popup };
    enum class Visibility { recent, observed, current };

    struct Hit {
        State* state = nullptr;
        Region region = Region::none;

        bool popup_press() const { return region == Region::popup || region == Region::outside_popup; }
    };

    struct Button {
        Hit hit;
        std::uint64_t order = 0;
        int released_frame = -1;
        int pressed_frame = -1;
        bool cancelled = false;
        bool captures_body = false;
        bool captured_on_release = false;
        bool pen = false;
    };

    struct Key {
        State* owner = nullptr;
        bool down = false;
        float analog = 0.0f;
        bool cancelled = false;
    };

    ImGuiContext& context;
    std::vector<State*> pieces;
    std::array<Button, ImGuiMouseButton_COUNT> buttons{};
    std::array<Key, ImGuiKey_NamedKey_COUNT> keys{};
    State* keyboard = nullptr;
    State* navigation = nullptr;
    State* pointer_piece = nullptr;
    ImVec2 pointer = no_pointer;
    ImGuiMouseSource mouse_source = ImGuiMouseSource_Mouse;
    int sampled_frame = -1;
    std::vector<ImGuiInputEvent> pending_events;
    std::size_t next_event = 0;
    int sampled_modifiers_frame = -1;
    ImGuiKeyChord sampled_modifiers = 0;
    std::uint64_t sequence = 0;
    bool focused = true;
    bool host_popup_at_start = false;
    int control_press = -1;
    int reserved_escape = -1, pen_cancel = -1;
    bool piece_text_input = false;
    Hit wheel_target;
    State* scroll_lock = nullptr;
    Axes claimed_axes = 0;
    ImVec2 claimed_wheel;

    static Host* find(ImGuiContext& context) {
        for (const auto& hook : context.Hooks)
            if (hook.Type == ImGuiContextHookType_EndFramePre && hook.Callback == end_frame)
                return static_cast<Host*>(hook.UserData);
        return nullptr;
    }

    static Host& get(ImGuiContext& context) {
        if (auto* existing = find(context))
            return *existing;
        auto* host = new Host(context);
        // A press from before the router existed belongs to the surface.
        // Current-frame edges still go through the normal hit test.
        for (int button = 0; button < ImGuiMouseButton_COUNT; ++button) {
            if (context.IO.MouseDownDurationPrev[button] >= 0.0f)
                host->buttons[button] = {{nullptr, Region::host}, ++host->sequence};
        }
        ImGuiContextHook hook;
        hook.UserData = host;
        hook.Type = ImGuiContextHookType_Shutdown;
        hook.Callback = shutdown;
        ImGui::AddContextHook(&context, &hook);
        hook.Type = ImGuiContextHookType_EndFramePre;
        hook.Callback = end_frame;
        ImGui::AddContextHook(&context, &hook);
        hook.Type = ImGuiContextHookType_NewFramePre;
        hook.Callback = before_new_frame;
        ImGui::AddContextHook(&context, &hook);
        hook.Type = ImGuiContextHookType_NewFramePost;
        hook.Callback = new_frame;
        ImGui::AddContextHook(&context, &hook);
        return *host;
    }

    static void shutdown(ImGuiContext*, ImGuiContextHook* hook) {
        auto* host = static_cast<Host*>(hook->UserData);
        for (auto* state : host->pieces)
            state->host = nullptr;
        delete host;
    }

    static void end_frame(ImGuiContext*, ImGuiContextHook* hook) {
        auto& host = *static_cast<Host*>(hook->UserData);
        for (auto* state : host.pieces) {
            if (state->observed_frame != host.context.FrameCount)
                state->input.release();
        }
        host.collect(true);
        for (auto* state : host.pieces)
            if (state->held_piece)
                host.finish_hold(*state);
        host.publish();
    }

    static void before_new_frame(ImGuiContext* context, ImGuiContextHook* hook) {
        auto& host = *static_cast<Host*>(hook->UserData);
        host.host_popup_at_start = !context->OpenPopupStack.empty();
        host.claim_navigation();
        host.claim_wheel();
    }

    static void new_frame(ImGuiContext* context, ImGuiContextHook* hook) {
        auto& host = *static_cast<Host*>(hook->UserData);
        host.sampled_modifiers_frame = context->FrameCount;
        host.sampled_modifiers = context->IO.KeyMods;
        if (host.navigation && !host.host_popup() &&
            (!context->NavWindow || context->NavWindow->ID != host.navigation->child_id)) {
            host.set_keyboard(nullptr);
        }
        if (host.piece_text_input && !host.keyboard_target())
            context->IO.WantTextInput = false;
        if (host.wheel_target.state && (context->IO.AppFocusLost || !context->MouseViewport ||
            context->MouseViewport->ID != host.wheel_target.state->viewport_id)) {
            host.wheel_target = {};
            host.claimed_axes = 0;
        }
        host.claimed_wheel = {};
        float* wheel[]{&context->IO.MouseWheelH, &context->IO.MouseWheel};
        for (int axis = 0; axis < IM_COUNTOF(wheel_keys); ++axis) {
            if (host.claimed_axes & axis_bit(axis)) {
                host.claimed_wheel[axis] = *wheel[axis];
                *wheel[axis] = 0.0f;
                if (host.claimed_wheel[axis] != 0.0f)
                    ImGui::SetKeyOwner(wheel_keys[axis], wheel_claim_id(), ImGuiInputFlags_LockThisFrame);
            }
        }
        host.lock_host_input();
    }

    static void restore_wheel_pointer(ImGuiContext* piece, ImGuiContextHook* hook) {
        const auto& state = *static_cast<const State*>(hook->UserData);
        ImGui::RemoveContextHook(piece, hook->HookId);
        auto& io = piece->IO;
        io.MousePos = state.pointer;
        const bool position_valid = ImGui::IsMousePosValid(&io.MousePos);
        piece->MouseLastValidPos = position_valid ? io.MousePos : state.wheel_previous_valid_position;
        io.MouseDelta = position_valid && ImGui::IsMousePosValid(&io.MousePosPrev) ?
            ImVec2(io.MousePos.x - io.MousePosPrev.x, io.MousePos.y - io.MousePosPrev.y) : ImVec2();
        ImGui::UpdateHoveredWindowAndCaptureFlags(io.MousePos);
    }

    static void offer_camera_motion(ImGuiContext* piece, ImGuiContextHook* hook) {
        auto& state = *static_cast<State*>(hook->UserData);
        ImGui::RemoveContextHook(piece, hook->HookId);
        if (!state.host || state.host->context.InputEventsQueue.empty() ||
            !piece->InputEventsQueue.empty()) {
            return;
        }

        // camera_press_input can advance adjacent mouse motion while its item
        // owns the press. Offer the host's pending prefix after normal trickle.
        state.motion_first_id = piece->InputEventsNextEventId;
        state.motion_host_first_id = state.host->context.InputEventsQueue.front().EventId;
        state.motion_count = 0;
        state.motion_trail_start = piece->InputEventsTrail.Size;
        for (auto event : state.host->context.InputEventsQueue) {
            if (event.Type != ImGuiInputEventType_MousePos ||
                event.MousePos.MouseSource != ImGuiMouseSource_Mouse) {
                break;
            }
            const ImVec2 position(event.MousePos.PosX, event.MousePos.PosY);
            if (!ImGui::IsMousePosValid(&position))
                break;
            event.EventId = piece->InputEventsNextEventId++;
            piece->InputEventsQueue.push_back(event);
            ++state.motion_count;
        }
    }

    static void retire_camera_motion(ImGuiContext* piece, ImGuiContextHook* hook) {
        auto& state = *static_cast<State*>(hook->UserData);
        ImGui::RemoveContextHook(piece, hook->HookId);
        const auto offered = [&](const ImGuiInputEvent& event) {
            return event.EventId - state.motion_first_id < static_cast<unsigned int>(state.motion_count);
        };
        const int count = state.motion_count;
        if (count == 0)
            return;

        auto& queue = piece->InputEventsQueue;
        int unread = 0;
        while (unread < queue.Size && offered(queue[unread]))
            ++unread;
        if (unread)
            queue.erase(queue.Data, queue.Data + unread);

        int consumed = 0;
        const auto& trail = piece->InputEventsTrail;
        for (int i = state.motion_trail_start; i < trail.Size && consumed < count; ++i) {
            if (offered(trail[i]))
                ++consumed;
        }
        state.motion_count = 0;
        if (!state.host || !consumed)
            return;

        auto& host = *state.host;
        auto& context = host.context;
        auto& source = context.InputEventsQueue;
        if (source.Size < consumed || source.front().EventId != state.motion_host_first_id)
            return;
        for (int i = 0; i < consumed; ++i)
            context.InputEventsTrail.push_back(source[i]);
        source.erase(source.Data, source.Data + consumed);

        auto& io = context.IO;
        host.pointer = state.pointer = io.MousePos = context.MouseLastValidPos = piece->IO.MousePos;
        host.mouse_source = io.MouseSource = piece->IO.MouseSource;
        io.MouseDelta = ImGui::IsMousePosValid(&io.MousePosPrev)
            ? ImVec2(io.MousePos.x - io.MousePosPrev.x, io.MousePos.y - io.MousePosPrev.y) : ImVec2();
        for (int button = 0; button < ImGuiMouseButton_COUNT; ++button) {
            if (!io.MouseDown[button])
                continue;
            io.MouseDragMaxDistanceSqr[button] =
                std::max(io.MouseDragMaxDistanceSqr[button], piece->IO.MouseDragMaxDistanceSqr[button]);
            auto& distance = io.MouseDragMaxDistanceAbs[button];
            const auto piece_distance = piece->IO.MouseDragMaxDistanceAbs[button];
            distance.x = std::max(distance.x, piece_distance.x);
            distance.y = std::max(distance.y, piece_distance.y);
        }
        context.MouseStationaryTimer = 0.0f;
        context.NavHighlightItemUnderNav = false;
    }

    bool visible(const State& state) const {
        return state.observed_frame >= 0 && state.observed_frame >= context.FrameCount - 1;
    }

    bool host_popup() const {
        return host_popup_at_start || !context.OpenPopupStack.empty();
    }

    ImGuiWindow* window_at(ImVec2 pos, bool current_only, const ImGuiViewport* viewport) const {
        const CurrentContext current(context);
        if (auto* moving = context.MovingWindow; moving && !(moving->Flags & ImGuiWindowFlags_NoMouseInputs))
            return moving;

        // NewFrame tests WasActive. A piece draw also sees windows submitted
        // since then, including a new child and its new parent.
        const auto padding = context.Style.TouchExtraPadding;
        const auto border = context.Style.WindowBorderHoverPadding;
        const ImVec2 resize_padding(std::max(padding.x, border), std::max(padding.y, border));
        ImGuiWindow* top = nullptr;
        for (auto* window : context.Windows) {
            // EndFrame hides the unused implicit window after the router's hook.
            if (window->IsFallbackWindow && !window->WriteAccessed && (current_only || !window->WasActive))
                continue;
            if ((!window->Active && (current_only || !window->WasActive)) || window->Hidden ||
                (window->Flags & ImGuiWindowFlags_NoMouseInputs) || window->Viewport != viewport) {
                continue;
            }
            const auto hit_padding = (window->Flags & (ImGuiWindowFlags_NoResize | ImGuiWindowFlags_AlwaysAutoResize))
                ? padding : resize_padding;
            if (!window->OuterRectClipped.ContainsWithPad(pos, hit_padding))
                continue;
            if (window->HitTestHoleSize.x != 0) {
                const ImVec2 min(window->Pos.x + window->HitTestHoleOffset.x,
                                 window->Pos.y + window->HitTestHoleOffset.y);
                const ImVec2 max(min.x + window->HitTestHoleSize.x, min.y + window->HitTestHoleSize.y);
                if (ImRect(min, max).Contains(pos))
                    continue;
            }
            if (!top || window_above(*window, *top))
                top = window;
        }
        return top;
    }

    static bool window_above(ImGuiWindow& window, ImGuiWindow& other) {
        if (window.RootWindow != other.RootWindow)
            return ImGui::IsWindowAbove(window.RootWindow, other.RootWindow);
        if (ImGui::IsWindowChildOf(&window, &other, false, false))
            return true;
        if (ImGui::IsWindowChildOf(&other, &window, false, false))
            return false;

        // ImGui renders each child subtree together, in sibling order.
        auto* a = &window;
        auto* b = &other;
        while (!ImGui::IsWindowChildOf(b, a->ParentWindow, false, false))
            a = a->ParentWindow;
        while (b->ParentWindow != a->ParentWindow)
            b = b->ParentWindow;
        if (!a->Active || !b->Active) {
            // A later sibling can still cover this piece in the last visible frame.
            if (a->WasActive && b->WasActive)
                return ImGui::IsWindowAbove(a, b);
            return a->Active;
        }
        constexpr ImGuiWindowFlags overlay_flags = ImGuiWindowFlags_Popup | ImGuiWindowFlags_Tooltip;
        const auto a_overlay = a->Flags & overlay_flags;
        const auto b_overlay = b->Flags & overlay_flags;
        return a_overlay != b_overlay ? a_overlay > b_overlay : a->BeginOrderWithinParent > b->BeginOrderWithinParent;
    }

    State* open_popup() const {
        if (host_popup() || context.IO.AppFocusLost)
            return nullptr;
        State* top = nullptr;
        for (auto* state : pieces) {
            if (state->popup_order && visible(*state) && popup_on_surface(*state) &&
                (!top || state->popup_order > top->popup_order)) {
                top = state;
            }
        }
        return top;
    }

    bool popup_on_surface(const State& state) const {
        if (state.popup_measuring)
            return true;
        // A sibling can collect events before the popup's owner submits its new replay.
        for (const auto* viewport : context.Viewports) {
            if (viewport->ID != state.popup_viewport_id)
                continue;
            const ImVec2 size = viewport == context.Viewports.front() ? context.IO.DisplaySize : viewport->Size;
            const ImRect surface(viewport->Pos, {viewport->Pos.x + size.x, viewport->Pos.y + size.y});
            return std::any_of(state.popups.begin(), state.popups.end(), [&](const HitRect& hit) {
                return surface.Overlaps(ImRect(hit.min, hit.max));
            });
        }
        return false;
    }

    State* keyboard_target() const {
        if (host_popup() || context.IO.AppFocusLost)
            return nullptr;
        if (State* popup = open_popup())
            return popup;
        return keyboard;
    }

    static bool host_item_hovered(const ImGuiContext& context) {
        return context.HoveredWindow && (context.HoveredId || context.HoveredIdIsDisabled);
    }

    Hit hit_at(ImVec2 pos, bool dismiss = false, Visibility visibility = Visibility::recent,
               const ImGuiViewport* viewport = nullptr) const {
        if (host_popup())
            return {nullptr, Region::host};
        if (!ImGui::IsMousePosValid(&pos) || (context.IO.ConfigFlags & ImGuiConfigFlags_NoMouse))
            return {};
        if (!viewport)
            viewport = context.MouseViewport;
        if (auto* popup = open_popup()) {
            const auto contains = [&](const HitRect& rect) {
                return ImRect(rect.min, rect.max).Contains(pos);
            };
            if (std::any_of(popup->popups.begin(), popup->popups.end(), contains))
                return {popup, Region::popup};
            if (dismiss)
                return {popup, Region::outside_popup};
            return {};
        }
        const auto* window = window_at(pos, visibility == Visibility::current, viewport);
        if (!window)
            return {};
        const auto& mouse_pos = context.IO.MousePos;
        if (pos.x == mouse_pos.x && pos.y == mouse_pos.y && host_item_hovered(context) &&
            context.HoveredWindow->RootWindow == window->RootWindow) {
            return {nullptr, Region::host};
        }
        for (auto* state : pieces) {
            if (state->child_id == window->ID && state->body.Contains(pos) &&
                (visibility == Visibility::recent ? visible(*state) : state->observed_frame == context.FrameCount)) {
                return {state, Region::body};
            }
        }
        // Classify blank host space after all children have had a chance to submit.
        if (visibility == Visibility::current)
            return {nullptr, Region::host};
        return {};
    }

    bool captures_pointer(const Button& button) const {
        if (button.hit.popup_press() || button.hit.region == Region::none)
            return true;
        if (button.cancelled)
            return false;
        if (button.captures_body || (button.released_frame == context.FrameCount && button.captured_on_release))
            return true;
        if (button.pen) return false;  // A late private ActiveId cannot reclaim a cancelled press.
        const auto* state = button.hit.state;
        if (state && state->live)
            return state->captured_button >= 0 && &button == &buttons[state->captured_button];
        const auto* piece = state && state->private_body ? state->private_body->Ctx :
            button.hit.region == Region::host ? &context : nullptr;
        if (!piece || !piece->ActiveId || piece->ActiveIdSource != ImGuiInputSource_Mouse)
            return false;
        const int active_button = piece->ActiveIdMouseButton >= 0 ?
            piece->ActiveIdMouseButton : ImGuiMouseButton_Left;
        return &button == &buttons[active_button];
    }

    const Button* first_press(bool include_release = false, bool capture_only = false) const {
        const Button* first = nullptr;
        bool first_preferred = false;
        for (const auto& button : buttons) {
            if (!button.order || (button.released_frame >= 0 &&
                (!include_release || button.released_frame != context.FrameCount))) {
                continue;
            }
            const bool captured = captures_pointer(button);
            if (capture_only && !captured)
                continue;
            const bool preferred = captured ||
                (&button == &buttons[ImGuiMouseButton_Left] && button.pressed_frame == context.FrameCount);
            if (!first || (preferred && !first_preferred) ||
                (preferred == first_preferred && button.order < first->order)) {
                first = &button;
                first_preferred = preferred;
            }
        }
        return first;
    }

    Hit pointer_hit() const {
        if (context.IO.AppFocusLost)
            return {};
        if (const auto* press = first_press(true))
            return press->hit;
        const auto& io = context.IO;
        const bool new_press =
            std::any_of(io.MouseDown, io.MouseDown + ImGuiMouseButton_COUNT,
                        [](bool down) { return down; });
        return hit_at(io.MousePos, new_press);
    }

    Hit motion_hit(ImVec2 pos, Visibility visibility = Visibility::recent) const {
        if (context.IO.AppFocusLost)
            return {};
        if (const auto* capture = first_press(true, true))
            return capture->hit;
        return hit_at(pos, false, visibility);
    }

    InputBatch& batch(State& state) const {
        if (state.batches.empty() || state.batches.back().frame != context.FrameCount)
            state.batches.push_back({context.FrameCount, context.Time, {}});
        return state.batches.back();
    }

    void send(State& state, const ImGuiInputEvent& event) const {
        // Collapse adjacent motion only. Never cross a button, wheel,
        // focus, key or text boundary, including a short press and release.
        if (state.live && event.Type == ImGuiInputEventType_MousePos && !state.batches.empty()) {
            auto& last = state.batches.back();
            if (!last.blur && !last.dismiss_popup && last.events.size() == 1 &&
                last.events.front().Type == ImGuiInputEventType_MousePos) {
                last.events.front() = event;
                last.frame = context.FrameCount;
                last.time = context.Time;
                return;
            }
        }
        batch(state).events.push_back(event);
    }

    void send_pointer(State& state, ImVec2 pos) const {
        if (state.pointer.x == pos.x && state.pointer.y == pos.y)
            return;
        // Preserve the dab at the actual edge even when a single host
        // frame contains a press, motion and release without trickling.
        if (const auto* press = first_press(); press && press->pen && press->hit.state == &state &&
            !state.batches.empty() && state.batches.back().frame == context.FrameCount &&
            !state.batches.back().events.empty() &&
            state.batches.back().events.back().Type == ImGuiInputEventType_MouseButton)
            state.batches.push_back({context.FrameCount, context.Time, {}});
        state.pointer = pos;
        send(state, pointer_event(pos, mouse_source));
    }

    State* active_scroll_lock(const ImGuiViewport* viewport) const {
        if (!scroll_lock || !viewport || scroll_lock->scroll_viewport_id != viewport->ID ||
            context.Time >= scroll_lock->scroll_lock_deadline ||
            !focused || context.IO.AppFocusLost || (context.IO.ConfigFlags & ImGuiConfigFlags_NoMouse) ||
            !visible(*scroll_lock) || host_popup() || open_popup()) {
            return nullptr;
        }
        return scroll_lock;
    }

    void move_pointer(Hit hit) {
        State* next = hit.region == Region::outside_popup ? nullptr : hit.state;
        State* locked = first_press(true) ? nullptr : active_scroll_lock(context.MouseViewport);
        if (pointer_piece && pointer_piece != next && pointer_piece != locked)
            send_pointer(*pointer_piece, no_pointer);
        pointer_piece = next;
        if (next)
            send_pointer(*next, pointer);
        // ImGui uses the actual motion to decide when its wheel lock ends.
        if (locked && locked != next)
            send_pointer(*locked, pointer);
    }

    void set_keyboard(State* next) {
        if (keyboard && keyboard != next) {
            auto& batches = keyboard->batches;
            const auto has_edit_input = [](const ImGuiInputEvent& event) {
                return event.Type == ImGuiInputEventType_Key || event.Type == ImGuiInputEventType_Text;
            };
            if (!batches.empty() && batches.back().frame == context.FrameCount &&
                std::any_of(batches.back().events.begin(), batches.back().events.end(), has_edit_input))
                batches.back().frame = -1;
            batch(*keyboard).blur = true;
        }
        if (navigation && navigation != next) {
            navigation->activate_body = false;
            navigation = nullptr;
        }
        keyboard = next;
    }

    void route(const ImGuiInputEvent& event, Hit target) {
        switch (event.Type) {
        case ImGuiInputEventType_MousePos:
            pointer = {event.MousePos.PosX, event.MousePos.PosY};
            mouse_source = event.MousePos.MouseSource;
            move_pointer(motion_hit(pointer));
            break;
        case ImGuiInputEventType_MouseButton: {
            mouse_source = event.MouseButton.MouseSource;
            const auto index = event.MouseButton.Button;
            auto& button = buttons[index];
            if (event.MouseButton.Down) {
                const auto* held = first_press(false, true);
                const bool second = held && held->pen && held->hit.state == target.state;
                button = {target, ++sequence, -1, context.FrameCount};
                if (second) {
                    button.cancelled = true;
                    break;
                }
                if (!held && target.region == Region::body && target.state && focused &&
                    (index == ImGuiMouseButton_Left || index == ImGuiMouseButton_Right)) {
                    const auto& state = *target.state;
                    const ImVec2 local(pointer.x - state.display_origin.x, pointer.y - state.display_origin.y);
                    if (state.presented_frame >= context.FrameCount - 1 && state.pen.Contains(local))
                        button.pen = button.captures_body = true;
                }
                if (button.pen || index == ImGuiMouseButton_Left) {
                    if (navigation && navigation != target.state)
                        leave_navigation(*navigation);
                    set_keyboard(target.state);
                }
            } else {
                // The widget may clear its capture before the host finishes this display frame.
                button.captured_on_release = captures_pointer(button);
                button.released_frame = context.FrameCount;
            }
            if (auto* owner = button.hit.state) {
                if (event.MouseButton.Down || button.captured_on_release)
                    move_pointer(button.hit);
                if (button.hit.region != Region::outside_popup && !button.cancelled)
                    send(*owner, event);
                else if (button.hit.region == Region::outside_popup && event.MouseButton.Down &&
                    (index == ImGuiMouseButton_Left || index == ImGuiMouseButton_Right))
                    batch(*owner).dismiss_popup = true;
            }
            break;
        }
        case ImGuiInputEventType_MouseWheel: {
            mouse_source = event.MouseWheel.MouseSource;
            auto owned = event;
            if (!(claimed_axes & axis_bit(ImGuiAxis_X)))
                owned.MouseWheel.WheelX = 0.0f;
            if (!(claimed_axes & axis_bit(ImGuiAxis_Y)))
                owned.MouseWheel.WheelY = 0.0f;
            if (target.state && (owned.MouseWheel.WheelX != 0.0f || owned.MouseWheel.WheelY != 0.0f)) {
                const auto* press = first_press(true);
                if (press && press->hit.state != target.state)
                    batch(*target.state).wheel_position = pointer;
                else
                    move_pointer(target);
                send(*target.state, owned);
            }
            break;
        }
        case ImGuiInputEventType_Key: {
            Key& key = keys[key_index(event.Key.Key)];
            if (event.Key.Key & ImGuiMod_Mask_) {
                for (auto* state : pieces)
                    if (visible(*state))
                        send(*state, event);
            } else {
                if (event.Key.Down && !key.down) {
                    key.owner = keyboard_target();
                    key.cancelled = false;
                    if (event.Key.Key == ImGuiKey_Escape && !host_popup() && !open_popup()) {
                        for (auto& press : buttons) {
                            if (!press.pen || !press.captures_body || press.released_frame >= 0 ||
                                press.cancelled || !press.hit.state || !visible(*press.hit.state)) continue;
                            if (reserved_escape == context.FrameCount || context.IO.WantTextInput) {
                                key.owner = nullptr;
                                break;
                            }
                            key.owner = press.hit.state;
                            auto& batches = key.owner->batches;
                            if (!batches.empty() && batches.back().frame == context.FrameCount)
                                batches.push_back({context.FrameCount, context.Time, {}});
                            press.captures_body = false;
                            pen_cancel = context.FrameCount;
                            break;
                        }
                    }
                }
                if (key.owner && !key.cancelled)
                    send(*key.owner, event);
                if (!event.Key.Down)
                    key.owner = nullptr;
            }
            key.down = event.Key.Down;
            key.analog = event.Key.AnalogValue;
            break;
        }
        case ImGuiInputEventType_Text:
            if (State* owner = keyboard_target())
                send(*owner, event);
            break;
        case ImGuiInputEventType_Focus:
            focused = event.AppFocused.Focused;
            for (auto* state : pieces)
                if (visible(*state))
                    send(*state, event);
            break;
        default:
            break;
        }
    }

    void sample_events();
    void collect(bool final = false);
    void finish_hold(State& state);
    static ImGuiID wheel_claim_id() { return ImHashStr("##ui_piece_wheel"); }
    void claim_wheel();
    void claim_navigation();
    void enter_navigation(State& state, ImGuiWindow& child);
    void leave_navigation(State& state);
    bool can_lock_body_press(const Hit& hit, bool first_edge) const;
    void publish();
    void publish_text_input();
    void lock_host_input() const;
    void lock_host_mouse_buttons() const;
    void forget(State& state);
    bool has_modifier_transition() const;
    bool has_named_key_transition(const State* owner_only = nullptr) const;
    bool has_held_non_alias_key() const;
};

void UiPieceInput::Host::claim_navigation() {
    const ImGuiID owner = ImHashStr("##ui_piece_navigation");
    for (const auto key : navigation_keys) {
        if (context.KeysOwnerData[key_index(key)].OwnerNext == owner)
            ImGui::SetKeyOwner(key, ImGuiKeyOwner_NoOwner);
    }
    if (!navigation || host_popup() || context.IO.AppFocusLost ||
        !context.NavWindow || context.NavWindow->ID != navigation->child_id) {
        return;
    }

    // Native windowing and host shortcuts still get their modified chords.
    constexpr ImGuiKeyChord shortcut_mods = ImGuiMod_Ctrl | ImGuiMod_Alt | ImGuiMod_Super;
    bool shortcut = (context.IO.KeyMods & shortcut_mods) != 0;
    for (const auto& event : context.InputEventsQueue) {
        if (event.Type == ImGuiInputEventType_Key && event.Key.Down && (event.Key.Key & shortcut_mods))
            shortcut = true;
    }
    const bool capture = UiPieceInput::keyboard_captured(context);
    const bool keyboard_navigation = (context.IO.ConfigFlags & ImGuiConfigFlags_NavEnableKeyboard) != 0;
    const bool gamepad_navigation = (context.IO.ConfigFlags & ImGuiConfigFlags_NavEnableGamepad) != 0 &&
        (context.IO.BackendFlags & ImGuiBackendFlags_HasGamepad) != 0;
    for (const auto key : navigation_keys) {
        const bool keyboard_key = ImGui::IsKeyboardKey(key);
        const bool enabled = keyboard_key ? keyboard_navigation || key == ImGuiKey_Tab : gamepad_navigation;
        if (!enabled || (shortcut && !capture && key != ImGuiKey_Escape && keyboard_key))
            continue;
        // Host navigation asks for unowned keys. Ordinary transport shortcuts
        // still see these keys unless the piece has an active input capture.
        if (context.KeysOwnerData[key_index(key)].OwnerNext == ImGuiKeyOwner_NoOwner)
            ImGui::SetKeyOwner(key, owner);
    }
}

void UiPieceInput::Host::enter_navigation(State& state, ImGuiWindow& child) {
    if (!state.nav_body_id || context.NavActivateId != child.ChildId || host_popup() || open_popup() ||
        context.IO.AppFocusLost || (child.ChildFlags & ImGuiChildFlags_NavFlattened) ||
        (!child.DC.NavLayersActiveMask && !child.DC.NavWindowHasScrollY)) {
        return;
    }

    // The private state arrives after the placeholder's BeginChild call.
    // Perform the same activation as BeginChildEx at this boundary.
    ImGui::FocusWindow(&child);
    ImGui::NavInitWindow(&child, false);
    ImGui::SetActiveID(ImHashStr("##Child", 0, child.ChildId), &child);
    context.ActiveIdSource = context.NavInputSource;
    set_keyboard(&state);
    navigation = &state;
    state.activate_body = true;
}

void UiPieceInput::Host::leave_navigation(State& state) {
    if (navigation != &state)
        return;
    auto* child = context.NavWindow;
    if (child && child->ID == state.child_id && child->ParentWindow && !host_popup()) {
        auto* parent = child->ParentWindow;
        ImGui::FocusWindow(parent);
        ImGui::SetNavID(child->ChildId, ImGuiNavLayer_Main, 0, ImGui::WindowRectAbsToRel(parent, child->Rect()));
        ImGui::SetNavCursorVisibleAfterMove();
    }
    set_keyboard(nullptr);
}

void UiPieceInput::Host::claim_wheel() {
    for (const auto key : wheel_keys) {
        if (context.KeysOwnerData[key_index(key)].OwnerNext == wheel_claim_id())
            ImGui::SetKeyOwner(key, ImGuiKeyOwner_NoOwner);
    }
    wheel_target = {};
    claimed_axes = 0;
    const auto& io = context.IO;
    if (host_popup() || io.AppFocusLost || (io.ConfigFlags & ImGuiConfigFlags_NoMouse))
        return;

    auto position = io.MousePos;
    ImVec2 wheel(io.MouseWheelH, io.MouseWheel);
    ImGuiID hovered_viewport = io.MouseHoveredViewport;
    bool ctrl = io.KeysData[key_index(ImGuiMod_Ctrl)].Down;
    bool shift = io.KeysData[key_index(ImGuiMod_Shift)].Down;
    for (const auto& event : context.InputEventsQueue) {
        if (event.Type == ImGuiInputEventType_MouseWheel) {
            wheel.x += event.MouseWheel.WheelX;
            wheel.y += event.MouseWheel.WheelY;
        } else if (event.Type == ImGuiInputEventType_MousePos && !io.WantSetMousePos) {
            // The pin defers a wheel event after motion or a button edge.
            if (io.ConfigInputTrickleEventQueue)
                break;
            position = {event.MousePos.PosX, event.MousePos.PosY};
        } else if (event.Type == ImGuiInputEventType_MouseButton && io.ConfigInputTrickleEventQueue) {
            break;
        } else if (event.Type == ImGuiInputEventType_MouseViewport) {
            hovered_viewport = event.MouseViewport.HoveredViewportID;
        } else if (event.Type == ImGuiInputEventType_Key) {
            if (event.Key.Key == ImGuiMod_Ctrl)
                ctrl = event.Key.Down;
            else if (event.Key.Key == ImGuiMod_Shift)
                shift = event.Key.Down;
        }
    }
    if ((wheel.x == 0.0f && wheel.y == 0.0f) || !ImGui::IsMousePosValid(&position))
        return;

    const ImGuiViewport* viewport = context.MouseViewport;
    if ((io.ConfigFlags & ImGuiConfigFlags_ViewportsEnable) &&
        (io.BackendFlags & ImGuiBackendFlags_HasMouseHoveredViewport) && hovered_viewport) {
        if (const auto* reported = ImGui::FindViewportByID(hovered_viewport);
            reported && !(reported->Flags & ImGuiViewportFlags_NoInputs)) {
            viewport = reported;
        }
    }
    if (!viewport)
        return;
    if (io.ConfigFlags & ImGuiConfigFlags_NoKeyboard)
        ctrl = shift = false;
    position = ImFloor(position);
    const double display_time = context.Time + io.DeltaTime;
    const auto* press = first_press();
    const Axes incoming_axes = (wheel.x != 0.0f ? axis_bit(ImGuiAxis_X) : 0) |
        (wheel.y != 0.0f ? axis_bit(ImGuiAxis_Y) : 0);
    // A button keeps its release. Only explicit item wheel ownership redirects scrolling.
    const bool press_targets_wheel = press &&
        (press->hit.region == Region::none || press->hit.popup_press() ||
         (press->hit.state && (press->hit.state->active_wheel_axes & incoming_axes)));
    auto target = press_targets_wheel ? press->hit : hit_at(position, false, Visibility::current, viewport);
    if (!press_targets_wheel && !ctrl) {
        if (auto* locked = active_scroll_lock(viewport);
            locked && locked->keeps_scroll_lock(position, io, display_time))
            target = {locked, Region::body};
    }
    if (!target.state || target.state->viewport_id != viewport->ID)
        return;

    Axes eligible = 0;
    if (target.region == Region::popup && target.state->popup_viewport_id == viewport->ID)
        eligible = axis_bit(ImGuiAxis_X) | axis_bit(ImGuiAxis_Y);
    else if (target.region == Region::body && target.state->scroll_viewport_id == viewport->ID && !open_popup())
        eligible = target.state->wheel_axes(position, io, display_time, ctrl, shift);

    for (int axis = 0; axis < IM_COUNTOF(wheel_keys); ++axis) {
        if (!(eligible & axis_bit(axis)) || wheel[axis] == 0.0f)
            continue;
        const auto owner = context.KeysOwnerData[key_index(wheel_keys[axis])].OwnerNext;
        // A host window can own the axis from a previous scroll. Preserve
        // host item ownership when the axis already belongs to a widget.
        if (target.region == Region::body && owner != ImGuiKeyOwner_NoOwner &&
            !context.WindowsById.GetVoidPtr(owner)) {
            continue;
        }
        claimed_axes |= axis_bit(axis);
        ImGui::SetKeyOwner(wheel_keys[axis], wheel_claim_id(), ImGuiInputFlags_LockUntilRelease);
    }
    if (claimed_axes)
        wheel_target = target;
}

void UiPieceInput::Host::sample_events() {
    const ImGuiIO& io = context.IO;

    std::array<const ImGuiInputEvent*, ImGuiKey_NamedKey_COUNT> traced_keys{};
    std::vector<ImWchar> traced_text;
    bool traced_position = false;
    ImVec2 traced_wheel;
    ImVec2 last_position = pointer;
    bool last_focus = focused;
    std::array<bool, ImGuiMouseButton_COUNT> down{};
    std::array<bool, ImGuiMouseButton_COUNT> released{};
    for (int button = 0; button < ImGuiMouseButton_COUNT; ++button) {
        const auto& state = buttons[button];
        down[button] = state.order && state.released_frame < 0;
        released[button] = state.released_frame == context.FrameCount;
    }

    for (const auto& event : context.InputEventsTrail) {
        if (event.Type == ImGuiInputEventType_Key)
            traced_keys[key_index(event.Key.Key)] = &event;
        else if (event.Type == ImGuiInputEventType_MousePos) {
            traced_position = true;
            last_position = {event.MousePos.PosX, event.MousePos.PosY};
        } else if (event.Type == ImGuiInputEventType_MouseButton) {
            down[event.MouseButton.Button] = event.MouseButton.Down;
            released[event.MouseButton.Button] = !event.MouseButton.Down;
        } else if (event.Type == ImGuiInputEventType_Focus) {
            last_focus = event.AppFocused.Focused;
        } else if (event.Type == ImGuiInputEventType_MouseWheel) {
            traced_wheel.x += event.MouseWheel.WheelX;
            traced_wheel.y += event.MouseWheel.WheelY;
        }
    }

    if (!traced_position &&
        (pointer.x != io.MousePos.x || pointer.y != io.MousePos.y || mouse_source != io.MouseSource)) {
        last_position = io.MousePos;
        pending_events.push_back(pointer_event(io.MousePos, io.MouseSource));
    }

    // Read direct modifiers before dependent events. The queued modifiers and
    // button numbers already carry ImGui's macOS translation.
    const bool modifier_flags[]{io.KeyCtrl, io.KeyShift, io.KeyAlt, io.KeySuper};
    const auto direct_modifiers = [&](bool after_trail) {
        for (int i = 0; i < IM_COUNTOF(modifiers); ++i) {
            const auto mod = modifiers[i];
            const int index = key_index(mod);
            const auto* traced = traced_keys[index];
            if ((traced != nullptr) != after_trail)
                continue;
            const bool merged = (io.KeyMods & mod) != 0;
            const bool named = io.KeysData[index].Down;
            bool down = modifier_flags[i] || merged || named;
            if (sampled_modifiers_frame == context.FrameCount) {
                const bool sampled = (sampled_modifiers & mod) != 0;
                down = modifier_flags[i] != sampled ? modifier_flags[i]
                    : merged != sampled ? merged : named;
            }
            if ((traced ? traced->Key.Down : keys[index].down) != down)
                pending_events.push_back(key_event(mod, down, down ? 1.0f : 0.0f));
        }
    };

    bool modifiers_read = false;
    for (const auto& event : context.InputEventsTrail) {
        if (!modifiers_read && event.Type != ImGuiInputEventType_MousePos) {
            direct_modifiers(false);
            modifiers_read = true;
        }
        pending_events.push_back(event);
        if (event.Type == ImGuiInputEventType_Text) {
            traced_text.push_back(event.Text.Char <= IM_UNICODE_CODEPOINT_MAX
                ? static_cast<ImWchar>(event.Text.Char) : IM_UNICODE_CODEPOINT_INVALID);
        }
    }
    if (!modifiers_read)
        direct_modifiers(false);

    if (last_focus == io.AppFocusLost) {
        ImGuiInputEvent event;
        event.Type = ImGuiInputEventType_Focus;
        event.AppFocused.Focused = !io.AppFocusLost;
        pending_events.push_back(event);
    }
    if (io.AppFocusLost)
        return;
    direct_modifiers(true);

    if (last_position.x != io.MousePos.x || last_position.y != io.MousePos.y)
        pending_events.push_back(pointer_event(io.MousePos, io.MouseSource));

    for (int button = 0; button < ImGuiMouseButton_COUNT; ++button) {
        if (io.MouseDown[button] != down[button])
            pending_events.push_back(button_event(button, io.MouseDown[button], io.MouseSource));
        else if (!down[button] && io.MouseClicked[button] && !released[button])
            pending_events.push_back(button_event(button, true, io.MouseSource));
    }

    // Direct writes have no trail entry. Keep their transitions and avoid
    // adding a second event for a key or character already in the trail.
    for (int key = ImGuiKey_NamedKey_BEGIN; key < ImGuiKey_NamedKey_END; ++key) {
        const auto code = static_cast<ImGuiKey>(key);
        const int index = key - ImGuiKey_NamedKey_BEGIN;
        if (traced_keys[index] || ImGui::IsAliasKey(code) ||
            (code >= ImGuiKey_ReservedForModCtrl && code <= ImGuiKey_ReservedForModSuper)) {
            continue;
        }
        const auto& data = io.KeysData[index];
        if (keys[index].down != data.Down || keys[index].analog != data.AnalogValue)
            pending_events.push_back(key_event(code, data.Down, data.AnalogValue));
    }
    auto character = traced_text.begin();
    for (const auto value : io.InputQueueCharacters) {
        if (character != traced_text.end() && *character == value)
            ++character;
        else
            pending_events.push_back(text_event(value));
    }

    const float wheel_x = io.MouseWheelH + claimed_wheel.x - traced_wheel.x;
    const float wheel_y = io.MouseWheel + claimed_wheel.y - traced_wheel.y;
    if (wheel_x != 0.0f || wheel_y != 0.0f) {
        ImGuiInputEvent event;
        event.Type = ImGuiInputEventType_MouseWheel;
        event.Source = ImGuiInputSource_Mouse;
        event.MouseWheel = {wheel_x, wheel_y, io.MouseSource};
        pending_events.push_back(event);
    }
}

void UiPieceInput::Host::collect(bool final) {
    if (sampled_frame != context.FrameCount) {
        sampled_frame = context.FrameCount;
        sample_events();
    }

    for (; next_event < pending_events.size(); ++next_event) {
        const auto& event = pending_events[next_event];
        const bool press = event.Type == ImGuiInputEventType_MouseButton && event.MouseButton.Down;
        Hit target;
        if (event.Type == ImGuiInputEventType_MouseWheel) {
            target = wheel_target;
        } else if (press && control_press == context.FrameCount &&
                   event.MouseButton.Button == ImGuiMouseButton_Left) {
            target = {nullptr, Region::outside_popup};
        } else if (press) {
            const auto* held = first_press(false, true);
            if (held && !open_popup())
                target = held->hit;
            else {
                const auto visibility = final ? Visibility::current : Visibility::observed;
                target = hit_at(pointer, press, visibility);
                // A later draw can submit the window under this edge. Leave
                // the rest queued so follow-up events keep their order.
                if (target.region == Region::none && !final && !context.IO.AppFocusLost &&
                    !(context.IO.ConfigFlags & ImGuiConfigFlags_NoMouse) &&
                    ImGui::IsMousePosValid(&pointer) && !open_popup()) {
                    return;
                }
            }
        }
        route(event, target);
    }
    pending_events.clear();
    next_event = 0;

    if (!focused) {
        if (navigation)
            leave_navigation(*navigation);
        else
            set_keyboard(nullptr);
        move_pointer({});
        buttons = {};
        keys = {};
        pointer = no_pointer;
        return;
    }

    // Geometry or an overlay can move under a stationary pointer.
    move_pointer(motion_hit(pointer, final ? Visibility::current : Visibility::recent));

    const auto& io = context.IO;
    if (scroll_lock && ImGui::IsMousePosValid(&io.MousePos) && scroll_lock->moves_past_scroll_lock(io.MousePos, io)) {
        scroll_lock->scroll_lock_deadline = 0.0;
        scroll_lock = nullptr;
    }
}

bool UiPieceInput::Host::can_lock_body_press(const Hit& hit, bool first_edge) const {
    if (hit.region != Region::body)
        return true;
    if (!hit.state)
        return false;
    const int presented = hit.state->presented_frame;
    return presented == context.FrameCount || (!first_edge && presented == context.FrameCount - 1);
}

void UiPieceInput::Host::lock_host_input() const {
    if (UiPieceInput::keyboard_captured(context)) {
        context.IO.WantCaptureKeyboard = true;
        for (int code = ImGuiKey_Keyboard_BEGIN; code < ImGuiKey_Keyboard_END; ++code) {
            const auto key = static_cast<ImGuiKey>(code);
            const auto& data = context.IO.KeysData[key_index(key)];
            if (data.Down || data.DownDurationPrev >= 0.0f)
                ImGui::SetKeyOwner(key, ImGuiKeyOwner_Any, ImGuiInputFlags_LockThisFrame);
        }
    }
    lock_host_mouse_buttons();
}

void UiPieceInput::Host::lock_host_mouse_buttons() const {
    for (int button = 0; button < ImGuiMouseButton_COUNT; ++button) {
        const auto& press = buttons[button];
        const bool edge_or_hold = context.IO.MouseDown[button] || context.IO.MouseReleased[button];
        if (!edge_or_hold)
            continue;
        if ((press.order && (press.released_frame < 0 || press.released_frame == context.FrameCount))
            ? ((press.hit.state || press.hit.popup_press()) &&
               can_lock_body_press(press.hit, context.IO.MouseClicked[button]))
            : (open_popup() && context.IO.MouseDown[button])) {
            ImGui::SetKeyOwner(ImGui::MouseButtonToKey(button), ImGuiKeyOwner_Any,
                               ImGuiInputFlags_LockThisFrame);
        }
    }
}

void UiPieceInput::Host::publish() {
    auto& io = context.IO;
    // The placeholder has no active item to prevent ImGui from starting a
    // window move on an owned body press. Keep the edge locked through EndFrame.
    for (int button = 0; button < ImGuiMouseButton_COUNT; ++button) {
        const auto& hit = buttons[button].hit;
        if (hit.state && io.MouseClicked[button] && can_lock_body_press(hit, true)) {
            ImGui::SetKeyOwner(ImGui::MouseButtonToKey(button), ImGuiKeyOwner_Any,
                               ImGuiInputFlags_LockThisFrame);
        }
    }
    const auto hit = motion_hit(io.MousePos, Visibility::current);
    if (hit.state || hit.popup_press()) {
        io.WantCaptureMouse = true;
        io.WantCaptureMouseUnlessPopupClose |= hit.region != Region::outside_popup;
        if (hit.state && hit.region != Region::outside_popup &&
            (first_press(true, true) || context.MouseCursor == ImGuiMouseCursor_Arrow)) {
            context.MouseCursor = hit.state->cursor;
        }
    }
    if (open_popup())
        io.WantCaptureMouse = true;
    if (const auto* owner = keyboard_target()) {
        if (!context.PlatformImeData.WantTextInput && !context.PlatformImeData.WantVisible &&
            (owner->ime.WantTextInput || owner->ime.WantVisible)) {
            context.PlatformImeData = owner->ime;
            if (owner->ime.WantVisible) {
                context.PlatformImeData.InputPos.x += owner->display_origin.x;
                context.PlatformImeData.InputPos.y += owner->display_origin.y;
            }
            context.PlatformImeData.ViewportId = owner->viewport_id;
        }
        io.WantCaptureKeyboard |= owner->capture_keyboard || owner->active_text;
    }
    publish_text_input();
}

void UiPieceInput::Host::publish_text_input() {
    auto& io = context.IO;
    const auto* owner = keyboard_target();
    const bool wants_piece_text = owner && owner->ime.WantTextInput;
    if (piece_text_input || wants_piece_text)
        io.WantTextInput = context.PlatformImeData.WantTextInput || wants_piece_text;
    piece_text_input = wants_piece_text;
}

void UiPieceInput::Host::forget(State& state) {
    if (keyboard == &state)
        keyboard = nullptr;
    if (navigation == &state)
        navigation = nullptr;
    if (pointer_piece == &state)
        pointer_piece = nullptr;
    if (wheel_target.state == &state)
        wheel_target = {};
    if (scroll_lock == &state)
        scroll_lock = nullptr;
    for (auto& button : buttons) {
        if (button.hit.state == &state) {
            button.hit.state = nullptr;
            button.captures_body = false;
            button.captured_on_release = false;
        }
    }
    for (auto& key : keys)
        if (key.owner == &state)
            key.owner = nullptr;
}

UiPieceInput::UiPieceInput() : state_(std::make_unique<State>(*this)) {}
UiPieceInput::~UiPieceInput() { reset(); }

void UiPieceInput::observe(ImGuiContext& host, ImGuiWindow& child, ImVec2 content_origin) {
    auto& router = Host::get(host);
    auto& state = *state_;
    if (state.host != &router) {
        reset();
        state.host = &router;
        router.pieces.push_back(&state);
    }
    if (!router.visible(state)) {
        state.input_time = host.Time - host.IO.DeltaTime;
        state.initial_modifiers = 0;
        for (const auto mod : modifiers) {
            if (router.keys[key_index(mod)].down)
                state.initial_modifiers |= mod;
        }
    }
    state.observed_frame = host.FrameCount;
    state.child_id = child.ID;
    state.viewport_id = child.Viewport ? child.Viewport->ID : 0;
    state.body_origin = child.Pos;
    state.display_origin = content_origin;
    state.body = child.OuterRectClipped;
    state.apply_nav(child);
    router.enter_navigation(state, child);
}

void UiPieceInput::close_popups(ImGuiContext& piece) {
    if (!piece.OpenPopupStack.empty()) {
        const CurrentContext current(piece);
        ImGui::ClosePopupToLevel(0, true);
    }
}

void UiPieceInput::accept_pen(HitRect canvas) {
    state_->pen = ImRect(canvas.min, canvas.max);
}

void UiPieceInput::reserve_escape(ImGuiContext& host) {
    if (auto* router = Host::find(host)) router->reserved_escape = host.FrameCount;
}

bool UiPieceInput::pen_cancelled(ImGuiContext& host) {
    const auto* router = Host::find(host);
    return router && router->pen_cancel == host.FrameCount;
}

void UiPieceInput::claim_control(ImGuiContext& host) {
    auto& router = Host::get(host);
    router.control_press = host.FrameCount;
    // Keep the release with chrome even if Stop removes the piece.
    auto& press = router.buttons[ImGuiMouseButton_Left];
    if (press.pressed_frame == host.FrameCount)
        press.hit = {nullptr, Host::Region::outside_popup};
    ImGui::SetKeyOwner(ImGuiKey_MouseLeft, ImGuiKeyOwner_Any, ImGuiInputFlags_LockUntilRelease);
}

std::uint64_t UiPieceInput::dismissal() const {
    return state_->dismissal;
}

bool UiPieceInput::pending_action() const {
    if (state_->activate_body) return true;
    for (const auto& batch : state_->batches) {
        if (batch.blur) return true;
        for (const auto& event : batch.events)
            if (event.Type == ImGuiInputEventType_MouseButton || event.Type == ImGuiInputEventType_Key)
                return true;
    }
    return false;
}

void UiPieceInput::cancel_actions() {
    // The router may already have sampled a press for the new cursor.
    if (auto* router = state_->host) {
        for (auto& press : router->buttons) {
            if (!press.pen || press.hit.state != state_.get() || press.pressed_frame == ImGui::GetFrameCount()) continue;
            press.captures_body = false;
            press.cancelled = true;
        }
    }
    auto& batches = state_->batches;
    while (!batches.empty() && batches.front().frame < ImGui::GetFrameCount()) batches.pop_front();
    state_->activate_body = false;
    state_->cancel_input = true;
}

void UiPieceInput::collect_live(ImGuiContext& host, bool clipped) {
    auto& state = *state_;
    state.live = true;
    auto& router = Host::get(host);
    router.collect();
    if (clipped) {
        release();
        return;
    }
    if (!state.popup_order) return;

    bool dismiss = host.IO.AppFocusLost;
    for (auto it = state.batches.begin(); it != state.batches.end();) {
        auto& batch = *it;
        dismiss |= std::exchange(batch.dismiss_popup, false);
        auto& events = batch.events;
        events.erase(std::remove_if(events.begin(), events.end(), [&](const auto& event) {
            if (event.Type != ImGuiInputEventType_Key || event.Key.Key != ImGuiKey_Escape)
                return false;
            dismiss |= event.Key.Down;
            return true;
        }), events.end());
        if (events.empty() && !batch.blur) it = state.batches.erase(it);
        else ++it;
    }
    if (dismiss) {
        if (auto& key = router.keys[key_index(ImGuiKey_Escape)]; key.owner == &state)
            key.cancelled = true;
        state.dismiss_popup = true;
        ++state.dismissal;
        update_popup_hits({}, UiPiecePopup::None);
    }
}

void UiPieceInput::collect_hold(ImGuiContext& host, ImGuiContext& piece) {
    auto& state = *state_;
    state.held_piece = &piece;
    if (state.popup_order)
        Host::get(host).collect();

    bool dismiss_popup = std::exchange(state.dismiss_popup, false);
    bool escape_pressed = false;
    for (auto& batch : state.batches) {
        dismiss_popup |= std::exchange(batch.dismiss_popup, false);
        if (batch.frame == host.FrameCount) {
            escape_pressed |= std::any_of(batch.events.begin(), batch.events.end(), [](const ImGuiInputEvent& event) {
                return event.Type == ImGuiInputEventType_Key && event.Key.Key == ImGuiKey_Escape && event.Key.Down;
            });
        }
    }
    // A held combo has no NewFrame to process NavCancel. Keep active item and menu priority.
    const auto* popup = piece.OpenPopupStack.Size == 1 ? piece.OpenPopupStack.back().Window : nullptr;
    if (escape_pressed && state.popup_order && popup && piece.NavWindow == popup &&
        !(popup->Flags & ImGuiWindowFlags_Modal) && (host.IO.ConfigFlags & ImGuiConfigFlags_NavEnableKeyboard) &&
        !host.IO.AppFocusLost && piece.ActiveId == 0 && piece.NavLayer == ImGuiNavLayer_Main) {
        const CurrentContext current(piece);
        dismiss_popup |= ImGui::TestKeyOwner(ImGuiKey_Escape, ImGuiKeyOwner_NoOwner);
    }
    if (dismiss_popup)
        close_popups(piece);
}

void UiPieceInput::Host::finish_hold(State& state) {
    auto& piece = *std::exchange(state.held_piece, nullptr);
    const bool blur = !focused || std::any_of(state.batches.begin(), state.batches.end(),
        [](const InputBatch& batch) { return batch.blur; });
    // No private frame runs on this display frame, including cached promotion.
    // Expire input after the final collection, whether another piece collected it early or late.
    state.batches.clear();
    state.activate_body = false;
    for (auto& button : buttons)
        if (button.hit.state == &state)
            button.cancelled = true;
    for (auto& key : keys)
        if (key.owner == &state)
            key.cancelled = true;

    const CurrentContext current(piece);
    auto& io = piece.IO;
    io.ClearEventsQueue();
    io.ClearInputKeys();
    io.ClearInputMouse();
    io.MousePos = io.MousePosPrev = state.pointer;
    io.MouseSource = mouse_source;
    io.AppFocusLost = !focused;
    if (focused && !(io.ConfigFlags & ImGuiConfigFlags_NoKeyboard)) {
        for (const auto mod : modifiers) {
            const auto& host_key = keys[key_index(mod)];
            if (!host_key.down)
                continue;
            auto& key = io.KeysData[key_index(mod)];
            key.Down = true;
            key.AnalogValue = host_key.analog;
            key.DownDuration = key.DownDurationPrev = 0.0f;
            io.KeyMods |= mod;
        }
        io.KeyCtrl = (io.KeyMods & ImGuiMod_Ctrl) != 0;
        io.KeyShift = (io.KeyMods & ImGuiMod_Shift) != 0;
        io.KeyAlt = (io.KeyMods & ImGuiMod_Alt) != 0;
        io.KeySuper = (io.KeyMods & ImGuiMod_Super) != 0;
    }
    for (int key = 0; key < ImGuiKey_NamedKey_COUNT; ++key)
        if (!io.KeysData[key].Down)
            piece.KeysOwnerData[key] = ImGuiKeyOwnerData{};

    // A released or cancelled private capture does not change the host press owner.
    if (piece.ActiveId && (blur || piece.ActiveId != piece.InputTextState.ID))
        ImGui::ClearActiveID();
    if (blur) {
        ImGui::FocusWindow(nullptr);
        state.ime = {};
        state.active_text = state.capture_keyboard = false;
    }
}

void UiPieceInput::begin(ImGuiContext& host, ImGuiContext& piece) {
    auto& state = *state_;
    auto& router = Host::get(host);
    state.held_piece = nullptr;
    state.private_frame_time = host.Time;
    state.private_frame_origin = state.display_origin;
    if (router.sampled_frame != host.FrameCount || !router.pending_events.empty() ||
        state.body.Contains(router.pointer)) {
        router.collect();
    }

    auto& io = piece.IO;
    io.DisplaySize = host.IO.DisplaySize;
    io.DisplayFramebufferScale = host.IO.DisplayFramebufferScale;
    io.ConfigMacOSXBehaviors = host.IO.ConfigMacOSXBehaviors;
    io.ConfigInputTrickleEventQueue = host.IO.ConfigInputTrickleEventQueue;
    io.ConfigNavCaptureKeyboard = host.IO.ConfigNavCaptureKeyboard;
    io.ConfigNavSwapGamepadButtons = host.IO.ConfigNavSwapGamepadButtons;
    io.MouseDoubleClickTime = host.IO.MouseDoubleClickTime;
    io.MouseDoubleClickMaxDist = host.IO.MouseDoubleClickMaxDist;
    io.MouseDragThreshold = host.IO.MouseDragThreshold;
    io.KeyRepeatDelay = host.IO.KeyRepeatDelay;
    io.KeyRepeatRate = host.IO.KeyRepeatRate;
    constexpr ImGuiConfigFlags input_flags = ImGuiConfigFlags_NavEnableKeyboard |
        ImGuiConfigFlags_NavEnableGamepad | ImGuiConfigFlags_NoMouse | ImGuiConfigFlags_NoKeyboard;
    io.ConfigFlags = (io.ConfigFlags & ~input_flags) | (host.IO.ConfigFlags & input_flags);
    io.BackendFlags = (io.BackendFlags & ~ImGuiBackendFlags_HasGamepad) |
        (host.IO.BackendFlags & ImGuiBackendFlags_HasGamepad);
    if (state.activate_body && router.navigation == &state) {
        piece.NavInputSource = host.NavInputSource;
        piece.NavNextActivateId = state.nav_body_id;
        piece.NavNextActivateFlags = host.NavActivateFlags;
        state.activate_body = false;
    }

    piece.PlatformIO.Platform_GetClipboardTextFn = get_clipboard;
    piece.PlatformIO.Platform_SetClipboardTextFn = set_clipboard;
    piece.PlatformIO.Platform_SetImeDataFn = nullptr;

    bool blur = state.cancel_input;
    bool dismiss_popup = state.dismiss_popup;
    state.dismiss_popup = false;
    if (state.cancel_input) {
        io.ClearEventsQueue();
        io.ClearInputKeys();
        io.ClearInputMouse();
        io.AppFocusLost = !router.focused;
        for (const auto mod : modifiers) {
            if (state.initial_modifiers & mod) {
                auto& key = io.KeysData[key_index(mod)];
                key.Down = true;
                key.AnalogValue = 1.0f;
            }
        }
        state.cancel_input = false;
    }

    double input_time = piece.InputEventsQueue.empty() ? host.Time : state.input_time;
    if (!state.batches.empty() && piece.InputEventsQueue.empty()) {
        auto& batch = state.batches.front();
        blur |= batch.blur;
        dismiss_popup |= batch.dismiss_popup;
        input_time = batch.time;
        if (ImGui::IsMousePosValid(&batch.wheel_position)) {
            // The host already advanced this position. Queued motion would defer the wheel.
            state.wheel_previous_valid_position = piece.MouseLastValidPos;
            io.MousePos = batch.wheel_position;
            ImGuiContextHook hook;
            hook.Type = ImGuiContextHookType_NewFramePost;
            hook.UserData = &state;
            hook.Callback = Host::restore_wheel_pointer;
            ImGui::AddContextHook(&piece, &hook);
        }
        for (auto event : batch.events) {
            event.EventId = piece.InputEventsNextEventId++;
            piece.InputEventsQueue.push_back(event);
        }
        state.batches.pop_front();
    }
    io.DeltaTime = input_time > state.input_time
        ? static_cast<float>(input_time - state.input_time) : host.IO.DeltaTime;
    state.input_time = input_time;

    const auto has_key_press = [](const ImGuiInputEvent& event) {
        return event.Type == ImGuiInputEventType_Key && event.Key.Down &&
            ImGui::IsKeyboardKey(event.Key.Key);
    };
    const auto& queue = piece.InputEventsQueue;
    // A held batch can contain a paste or copy from before focus changed.
    piece.PlatformIO.Platform_ClipboardUserData = router.keyboard_target() == &state ||
        (!queue.empty() && std::any_of(queue.begin(), queue.end(), has_key_press)) ? &host : nullptr;

    if (dismiss_popup)
        close_popups(piece);

    if (blur) {
        ImGuiContextHook hook;
        hook.Type = ImGuiContextHookType_NewFramePost;
        hook.Callback = blur_piece;
        ImGui::AddContextHook(&piece, &hook);
    }

    const auto* press = router.first_press();
    if (!state.live && press && press->hit.state == &state && press->hit.region == Host::Region::body &&
        input_time == host.Time && state.batches.empty() && !host.InputEventsQueue.empty() &&
        !host.IO.WantSetMousePos) {
        ImGuiContextHook hook;
        hook.UserData = &state;
        hook.Type = ImGuiContextHookType_NewFramePost;
        hook.Callback = Host::offer_camera_motion;
        ImGui::AddContextHook(&piece, &hook);
        hook.Type = ImGuiContextHookType_EndFramePost;
        hook.Callback = Host::retire_camera_motion;
        ImGui::AddContextHook(&piece, &hook);
    }
}

void UiPieceInput::prepare_body(ImGuiContext& piece, ImGuiWindow& child) {
    state_->private_body = &child;
    // BeginChild initializes the private focus. The host's nav cursor was
    // already visible when it activated the placeholder.
    if (state_->host && state_->host->navigation == state_.get() &&
        piece.NavActivateId == child.ChildId && piece.NavWindow == &child) {
        ImGui::SetNavCursorVisibleAfterMove();
    }
    if (piece.HoveredWindow || !piece.OpenPopupStack.empty() || child.Hidden ||
        !child.OuterRectClipped.Contains(piece.IO.MousePos)) {
        return;
    }

    // NewFrame could not hover a child that first became visible at BeginChild.
    const bool was_active = child.WasActive;
    child.WasActive = true;
    ImGui::UpdateHoveredWindowAndCaptureFlags(piece.IO.MousePos);
    child.WasActive = was_active;
}

void UiPieceInput::finish(ImGuiContext& host, ImGuiContext& piece, bool publish, ImGuiWindow* anchor) {
    piece.PlatformIO.Platform_ClipboardUserData = nullptr;
    if (!publish)
        return;
    auto& state = *state_;
    auto* router = state.host && &state.host->context == &host ? state.host : nullptr;
    auto* body = state.private_body;
    state.captured_button = piece.ActiveId && piece.ActiveIdSource == ImGuiInputSource_Mouse
        ? std::max(0, int(piece.ActiveIdMouseButton)) : -1;
    // NavUpdateCancelRequest first clears an active item, leaves the menu
    // layer, or closes a popup. It selects the body item only when it exits.
    if (router && body && piece.NavWindow == body->ParentWindow && piece.NavId == body->ChildId)
        router->leave_navigation(state);
    state.accept_scroll(piece);
    if (router && router->wheel_target.state == &state && state.locked_scroll_axes)
        router->scroll_lock = &state;
    else if (router && router->scroll_lock == &state && !state.locked_scroll_axes)
        router->scroll_lock = nullptr;
    state.nav_body_id = 0;
    state.nav_layers = 0;
    state.nav_scroll_y = false;
    if (body && !(body->ChildFlags & ImGuiChildFlags_NavFlattened)) {
        state.nav_body_id = body->ChildId;
        // Begin() promotes Next to Active before BeginChildEx tests eligibility.
        state.nav_layers = body->DC.NavLayersActiveMaskNext;
        state.nav_scroll_y = body->DC.NavWindowHasScrollY;
    }
    if (!anchor) anchor = host.CurrentWindow;
    if (router && anchor && anchor->ID == state.child_id) {
        state.apply_nav(*anchor);
        const int active_button = piece.ActiveIdMouseButton;
        const bool nonleft_activation = active_button > ImGuiMouseButton_Left &&
            piece.ActiveIdIsJustActivated && host.IO.MouseClicked[active_button] &&
            router->buttons[active_button].hit.state == &state;
        if (nonleft_activation && !router->buttons[active_button].pen)
            router->set_keyboard(&state);
        const int focus_button = nonleft_activation ? active_button : ImGuiMouseButton_Left;
        const auto& press = router->buttons[focus_button].hit;
        if (router->keyboard == &state && host.IO.MouseClicked[focus_button] &&
            press.state == &state && press.region == Host::Region::body && body && piece.NavWindow &&
            ImGui::IsWindowChildOf(piece.NavWindow, body, false, false)) {
            // A click in a native child also moves the host navigation focus.
            ImGui::FocusWindow(anchor);
            router->navigation = &state;
        }
    }
    state.cursor = piece.MouseCursor;
    state.ime = piece.PlatformImeData;
    if (state.ime.WantVisible) {
        state.ime.InputPos.x -= state.private_frame_origin.x;
        state.ime.InputPos.y -= state.private_frame_origin.y;
    }
    state.capture_keyboard = piece.IO.WantCaptureKeyboard;
    state.active_text = piece.ActiveId != 0 && piece.ActiveId == piece.InputTextState.ID;
    if (router) {
        router->publish_text_input();
        router->lock_host_input();
    }
}

void UiPieceInput::accept_hits(const std::vector<HitRect>& popups, UiPiecePopup popup) {
    update_popup_hits(popups, popup);
    auto& state = *state_;
    if (state.host && (state.popup_measuring || popup == UiPiecePopup::Visible))
        state.popup_order = ++state.host->sequence;
    if (state.host) {
        state.presented_frame = state.host->context.FrameCount;
        state.host->lock_host_mouse_buttons();
    }
}

void UiPieceInput::update_popup_hits(const std::vector<HitRect>& popups, UiPiecePopup popup) {
    auto& state = *state_;
    state.popups = popups;
    state.popup_viewport_id = state.viewport_id;
    state.popup_measuring = popup == UiPiecePopup::Measuring;
    if (!state.popup_measuring && popup != UiPiecePopup::Visible)
        state.popup_order = 0;
}

void UiPieceInput::discard_hits() {
    auto& state = *state_;
    state.presented_frame = -1;
    state.pen = {};
    state.popups.clear();
    state.popup_order = 0;
    state.popup_viewport_id = 0;
    state.popup_measuring = false;
    state.scroll_viewport_id = 0;
    state.scroll_hits.clear();
    state.nav_body_id = 0;
    state.nav_layers = 0;
    state.nav_scroll_y = false;
    state.dismiss_popup = true;
    ++state.dismissal;
    if (state.host) {
        auto& host = state.host->context;
        if (state.host->wheel_target.state == &state)
            state.host->wheel_target = {};
        if (state.host->scroll_lock == &state)
            state.host->scroll_lock = nullptr;
        if (host.CurrentWindow && host.CurrentWindow->ID == state.child_id)
            state.apply_nav(*host.CurrentWindow);
        if (state.observed_frame == host.FrameCount) {
            const CurrentContext current(host);
            state.host->leave_navigation(state);
        }
    }
}

void UiPieceInput::release() {
    auto& state = *state_;
    discard_hits();
    if (state.host)
        state.host->forget(state);
    state.observed_frame = -1;
    state.held_piece = nullptr;
    state.private_body = nullptr;
    state.captured_button = -1;
    state.activate_body = false;
    state.batches.clear();
    state.pointer = no_pointer;
    state.cancel_input = true;
    state.ime = {};
    state.cursor = ImGuiMouseCursor_Arrow;
    state.capture_keyboard = state.active_text = false;
}

void UiPieceInput::reset() {
    auto& state = *state_;
    release();
    if (auto* host = state.host) {
        host->pieces.erase(std::remove(host->pieces.begin(), host->pieces.end(), &state), host->pieces.end());
        state.host = nullptr;
    }
}

bool UiPieceInput::body_hovered(ImGuiContext& host) const {
    const auto* router = Host::find(host);
    if (!router || host.IO.AppFocusLost)
        return false;
    const auto hit = router->hit_at(host.IO.MousePos);
    const auto* press = router->first_press(true, true);
    return hit.region == Host::Region::body && hit.state == state_.get() &&
        (!press || press->hit.state == state_.get());
}

bool UiPieceInput::owns_body_button(ImGuiContext& host, ImGuiMouseButton button) const {
    const auto* router = Host::find(host);
    if (!router || host.IO.AppFocusLost)
        return false;
    const auto& press = router->buttons[button];
    auto hit = press.hit;
    if (press.order == 0 || (press.released_frame >= 0 && press.released_frame != host.FrameCount)) {
        if (!host.IO.MouseDown[button])
            return false;
        const auto* existing = router->first_press(false, true);
        hit = existing ? existing->hit : router->hit_at(host.IO.MousePos, true);
    }
    return hit.region == Host::Region::body && hit.state == state_.get();
}

void UiPieceInput::capture_body_button(ImGuiContext& host, ImGuiMouseButton button) {
    if (auto* router = Host::find(host)) {
        auto& press = router->buttons[button];
        if (press.pressed_frame == host.FrameCount && press.hit.region == Host::Region::body &&
            press.hit.state == state_.get()) {
            press.captures_body = true;
        }
    }
}

bool UiPieceInput::owns_body_button_in(ImGuiContext& host, ImGuiMouseButton button, ImGuiWindow& ancestor) {
    const auto* router = Host::find(host);
    if (!router || router->sampled_frame != host.FrameCount || host.IO.AppFocusLost || router->host_popup())
        return false;
    const auto& press = router->buttons[button];
    const auto* state = press.hit.state;
    if (!press.order || press.hit.region != Host::Region::body || !state || state->observed_frame != host.FrameCount ||
        (press.released_frame >= 0 && press.released_frame != host.FrameCount)) {
        return false;
    }
    auto* child = static_cast<ImGuiWindow*>(host.WindowsById.GetVoidPtr(state->child_id));
    return child && ImGui::IsWindowChildOf(child, &ancestor, false, false);
}

const UiPieceInput* UiPieceInput::pointer_owner(ImGuiContext& host) {
    if (const auto* router = Host::find(host)) {
        if (const auto hit = router->pointer_hit(); hit.state)
            return &hit.state->input;
    }
    return nullptr;
}

const UiPieceInput* UiPieceInput::popup_owner(ImGuiContext& host) {
    if (const auto* router = Host::find(host))
        if (const auto* popup = router->open_popup())
            return &popup->input;
    return nullptr;
}

bool UiPieceInput::popup_owns_pointer(ImGuiContext& host) {
    if (const auto* router = Host::find(host)) {
        const auto hit = router->pointer_hit();
        return hit.popup_press();
    }
    return false;
}

bool UiPieceInput::keyboard_captured(ImGuiContext& host) {
    const auto* router = Host::find(host);
    if (!router)
        return false;
    if (router->open_popup())
        return true;
    const auto* owner = router->keyboard_target();
    return owner && (owner->active_text || owner->ime.WantTextInput);
}

bool UiPieceInput::Host::has_modifier_transition() const {
    const auto& io = context.IO;
    const bool modifier_flags[]{io.KeyCtrl, io.KeyShift, io.KeyAlt, io.KeySuper};
    for (int i = 0; i < IM_COUNTOF(modifiers); ++i) {
        const auto mod = modifiers[i];
        const int index = key_index(mod);
        const bool merged = (io.KeyMods & mod) != 0;
        const bool named = io.KeysData[index].Down;
        bool down = modifier_flags[i] || merged || named;
        if (sampled_modifiers_frame == context.FrameCount) {
            const bool sampled = (sampled_modifiers & mod) != 0;
            down = modifier_flags[i] != sampled ? modifier_flags[i]
                : merged != sampled ? merged : named;
        }
        if (keys[index].down != down)
            return true;
    }
    return false;
}

bool UiPieceInput::Host::has_named_key_transition(const State* owner_only) const {
    const auto& io = context.IO;
    for (int key = ImGuiKey_NamedKey_BEGIN; key < ImGuiKey_NamedKey_END; ++key) {
        const auto code = static_cast<ImGuiKey>(key);
        const int index = key - ImGuiKey_NamedKey_BEGIN;
        if (ImGui::IsAliasKey(code) ||
            (code >= ImGuiKey_ReservedForModCtrl && code <= ImGuiKey_ReservedForModSuper)) {
            continue;
        }
        if (owner_only && keys[index].owner != owner_only)
            continue;
        const auto& data = io.KeysData[index];
        if (keys[index].down != data.Down || keys[index].analog != data.AnalogValue)
            return true;
    }
    return false;
}

bool UiPieceInput::Host::has_held_non_alias_key() const {
    const auto& io = context.IO;
    for (int key = ImGuiKey_NamedKey_BEGIN; key < ImGuiKey_NamedKey_END; ++key) {
        const auto code = static_cast<ImGuiKey>(key);
        if (ImGui::IsAliasKey(code) ||
            (code >= ImGuiKey_ReservedForModCtrl && code <= ImGuiKey_ReservedForModSuper)) {
            continue;
        }
        if (io.KeysData[key - ImGuiKey_NamedKey_BEGIN].Down)
            return true;
    }
    return false;
}

bool UiPieceInput::can_kick(ImGuiContext& host, ImVec2 content_origin, ImVec2 clip_min, ImVec2 clip_max) const {
    const auto* router = Host::find(host);
    const auto& state = *state_;
    if (!router || state.host != router)
        return false;
    if (host.FrameCount <= 0 || state.observed_frame != host.FrameCount - 1)
        return false;
    if (state.cancel_input || state.popup_order != 0 || state.popup_measuring || has_queued_action_batch()) {
        return false;
    }
    if (state.display_origin.x != content_origin.x || state.display_origin.y != content_origin.y)
        return false;
    if (state.body.Min.x != clip_min.x || state.body.Min.y != clip_min.y ||
        state.body.Max.x != clip_max.x || state.body.Max.y != clip_max.y) {
        return false;
    }
    if (host.CurrentWindow && host.CurrentWindow->Viewport &&
        state.viewport_id != host.CurrentWindow->Viewport->ID) {
        return false;
    }
    const auto& io = host.IO;
    if (io.AppFocusLost || router->host_popup() || router->open_popup())
        return false;
    if (host.NavActivateId != 0)
        return false;
    if (router->focused == io.AppFocusLost)
        return false;

    const bool uncollected = router->sampled_frame != host.FrameCount;
    const ImRect clip(clip_min, clip_max);
    const bool pointer_in = ImGui::IsMousePosValid(&io.MousePos) && clip.Contains(io.MousePos);
    const auto pointer_hit = router->pointer_hit();
    const bool pointer_is_this = pointer_in || pointer_hit.state == &state;

    const bool has_claimed_wheel = router->claimed_wheel.x != 0.0f || router->claimed_wheel.y != 0.0f;
    const bool has_raw_wheel = io.MouseWheel != 0.0f || io.MouseWheelH != 0.0f;
    if (has_claimed_wheel && (router->wheel_target.state == &state || uncollected))
        return false;
    if (has_raw_wheel && (router->wheel_target.state == &state || pointer_is_this ||
                          router->scroll_lock == &state || uncollected)) {
        return false;
    }

    for (int button = 0; button < ImGuiMouseButton_COUNT; ++button) {
        if (io.MouseDown[button] || io.MouseClicked[button] || io.MouseReleased[button]) {
            if (pointer_is_this || router->buttons[button].hit.state == &state)
                return false;
        }
    }

    const bool targets_keyboard = router->keyboard_target() == &state || router->navigation == &state;
    if (router->has_modifier_transition())
        return false;
    if (targets_keyboard) {
        if (!io.InputQueueCharacters.empty() || router->has_named_key_transition(nullptr) ||
            router->has_held_non_alias_key()) {
            return false;
        }
    } else if (router->has_named_key_transition(&state)) {
        return false;
    }

    const auto event_blocks_kick = [&](const ImGuiInputEvent& ev, bool unrouted) {
        switch (ev.Type) {
        case ImGuiInputEventType_Focus:
        case ImGuiInputEventType_MouseWheel:
            return true;
        case ImGuiInputEventType_MouseButton: {
            const int button = ev.MouseButton.Button;
            const bool owns_button = button >= 0 && button < ImGuiMouseButton_COUNT &&
                router->buttons[button].hit.state == &state;
            return unrouted || pointer_is_this || owns_button;
        }
        case ImGuiInputEventType_Text:
            return targets_keyboard;
        case ImGuiInputEventType_Key: {
            if (ev.Key.Key & ImGuiMod_Mask_)
                return true;
            if (targets_keyboard)
                return true;
            const int idx = key_index(ev.Key.Key);
            return idx >= 0 && idx < ImGuiKey_NamedKey_COUNT && router->keys[idx].owner == &state;
        }
        default:
            return false;
        }
    };

    if (uncollected) {
        for (const auto& ev : host.InputEventsTrail)
            if (event_blocks_kick(ev, /*unrouted=*/true))
                return false;
    }
    for (const auto& ev : host.InputEventsQueue)
        if (event_blocks_kick(ev, /*unrouted=*/uncollected))
            return false;
    for (std::size_t i = router->next_event; i < router->pending_events.size(); ++i)
        if (event_blocks_kick(router->pending_events[i], /*unrouted=*/true))
            return false;

    return true;
}

bool UiPieceInput::has_queued_action_batch() const {
    const auto& state = *state_;
    if (!state.host || !state.host->visible(state))
        return false;
    if (state.activate_body || state.dismiss_popup)
        return true;
    for (const auto& batch : state.batches) {
        if (batch.blur || batch.dismiss_popup || ImGui::IsMousePosValid(&batch.wheel_position))
            return true;
        for (const auto& ev : batch.events) {
            if (ev.Type != ImGuiInputEventType_MousePos)
                return true;
        }
    }
    return false;
}

const UiPieceInput* UiPieceInput::wheel_owner(ImGuiContext& host) {
    const auto* router = Host::find(host);
    if (!router || host.IO.AppFocusLost || !router->wheel_target.state)
        return nullptr;
    const auto& io = host.IO;
    const bool has_wheel = router->claimed_wheel.x != 0.0f || router->claimed_wheel.y != 0.0f ||
        io.MouseWheel != 0.0f || io.MouseWheelH != 0.0f;
    return has_wheel ? &router->wheel_target.state->input : nullptr;
}

const UiPieceInput* UiPieceInput::keyboard_owner(ImGuiContext& host) {
    if (const auto* router = Host::find(host))
        if (const auto* target = router->keyboard_target())
            return &target->input;
    return nullptr;
}

bool UiPieceInput::has_pending_keyboard_input(ImGuiContext& host, bool include_queued_batches) {
    const auto& io = host.IO;
    if (host.NavActivateId != 0)
        return true;
    if (!io.InputQueueCharacters.empty())
        return true;
    const auto is_keyboard_event = [](const ImGuiInputEvent& ev) {
        return ev.Type == ImGuiInputEventType_Key || ev.Type == ImGuiInputEventType_Text;
    };
    for (const auto& ev : host.InputEventsQueue)
        if (is_keyboard_event(ev))
            return true;
    const auto* router = Host::find(host);
    if (!router || router->sampled_frame != host.FrameCount) {
        for (const auto& ev : host.InputEventsTrail)
            if (is_keyboard_event(ev))
                return true;
    }
    if (router) {
        if (router->has_modifier_transition() || router->has_named_key_transition(nullptr))
            return true;
        for (std::size_t i = router->next_event; i < router->pending_events.size(); ++i)
            if (is_keyboard_event(router->pending_events[i]))
                return true;
        if (include_queued_batches) {
            for (const auto* state : router->pieces) {
                if (!router->visible(*state))
                    continue;
                if (state->activate_body)
                    return true;
                for (const auto& batch : state->batches) {
                    for (const auto& ev : batch.events) {
                        if (is_keyboard_event(ev))
                            return true;
                    }
                }
            }
        }
        if (router->keyboard_target() != nullptr && router->has_held_non_alias_key())
            return true;
        return false;
    }
    if (io.KeyCtrl || io.KeyShift || io.KeyAlt || io.KeySuper || io.KeyMods != 0)
        return true;
    for (int key = ImGuiKey_NamedKey_BEGIN; key < ImGuiKey_NamedKey_END; ++key) {
        const auto code = static_cast<ImGuiKey>(key);
        if (ImGui::IsAliasKey(code) ||
            (code >= ImGuiKey_ReservedForModCtrl && code <= ImGuiKey_ReservedForModSuper)) {
            continue;
        }
        const auto& data = io.KeysData[key - ImGuiKey_NamedKey_BEGIN];
        if (data.Down || data.AnalogValue != 0.0f)
            return true;
    }
    return false;
}

bool UiPieceInput::has_pending_input(ImGuiContext& host, bool include_queued_batches) {
    if (has_pending_keyboard_input(host, include_queued_batches))
        return true;
    const auto& io = host.IO;
    if (wheel_owner(host) != nullptr)
        return true;
    if (io.MouseWheel != 0.0f || io.MouseWheelH != 0.0f)
        return true;
    for (int button = 0; button < ImGuiMouseButton_COUNT; ++button) {
        if (io.MouseDown[button] || io.MouseClicked[button] || io.MouseReleased[button])
            return true;
    }
    const auto is_non_keyboard_event = [](const ImGuiInputEvent& ev) {
        return ev.Type == ImGuiInputEventType_Focus || ev.Type == ImGuiInputEventType_MouseButton ||
            ev.Type == ImGuiInputEventType_MouseWheel;
    };
    for (const auto& ev : host.InputEventsQueue)
        if (is_non_keyboard_event(ev))
            return true;
    const auto* router = Host::find(host);
    if (!router || router->sampled_frame != host.FrameCount) {
        for (const auto& ev : host.InputEventsTrail)
            if (is_non_keyboard_event(ev))
                return true;
    }
    if (router) {
        if (router->focused == io.AppFocusLost)
            return true;
        for (std::size_t i = router->next_event; i < router->pending_events.size(); ++i)
            if (is_non_keyboard_event(router->pending_events[i]))
                return true;
        if (include_queued_batches) {
            for (const auto* state : router->pieces) {
                if (router->visible(*state) && state->input.has_queued_action_batch())
                    return true;
            }
        }
        return false;
    }
    return io.AppFocusLost;
}

}  // namespace caliper_ui
