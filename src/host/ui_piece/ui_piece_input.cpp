#include "ui_piece_input.h"

#include <imgui_internal.h>

#include <algorithm>
#include <array>
#include <cfloat>
#include <cstdint>
#include <deque>
#include <vector>

namespace caliper_ui {
namespace {

constexpr ImVec2 no_pointer{-FLT_MAX, -FLT_MAX};
constexpr ImGuiKey modifiers[]{ImGuiMod_Ctrl, ImGuiMod_Shift, ImGuiMod_Alt, ImGuiMod_Super};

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

    UiPieceInput& input;
    Host* host = nullptr;
    int observed_frame = -1;
    ImGuiID child_id = 0;
    ImGuiID parent_id = 0;
    ImGuiID viewport_id = 0;
    ImRect body;
    std::vector<HitRect> popups;
    std::uint64_t popup_order = 0;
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
};

struct UiPieceInput::Host {
    explicit Host(ImGuiContext& context) : context(context) {}

    enum class Region { none, body, popup, outside_popup };

    struct Hit {
        State* state = nullptr;
        Region region = Region::none;

        bool popup_press() const { return region == Region::popup || region == Region::outside_popup; }
    };

    struct Button {
        Hit hit;
        std::uint64_t order = 0;
        int released_frame = -1;
    };

    struct Key {
        State* owner = nullptr;
        bool down = false;
        float analog = 0.0f;
    };

    ImGuiContext& context;
    std::vector<State*> pieces;
    std::array<Button, ImGuiMouseButton_COUNT> buttons{};
    std::array<Key, ImGuiKey_NamedKey_COUNT> keys{};
    State* keyboard = nullptr;
    State* pointer_piece = nullptr;
    ImVec2 pointer = no_pointer;
    ImGuiMouseSource mouse_source = ImGuiMouseSource_Mouse;
    int collected_frame = -1;
    int sampled_modifiers_frame = -1;
    ImGuiKeyChord sampled_modifiers = 0;
    std::uint64_t sequence = 0;
    bool focused = true;
    bool host_popup_at_start = false;
    bool piece_text_input = false;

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
        host.collect();
        host.publish();
    }

    static void before_new_frame(ImGuiContext* context, ImGuiContextHook* hook) {
        static_cast<Host*>(hook->UserData)->host_popup_at_start = !context->OpenPopupStack.empty();
    }

    static void new_frame(ImGuiContext* context, ImGuiContextHook* hook) {
        auto& host = *static_cast<Host*>(hook->UserData);
        host.sampled_modifiers_frame = context->FrameCount;
        host.sampled_modifiers = context->IO.KeyMods;
        if (host.piece_text_input && !host.keyboard_target())
            context->IO.WantTextInput = false;
        host.lock_host_input();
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

    ImGuiWindow* window_at(ImVec2 pos) const {
        if (!ImGui::IsMousePosValid(&pos))
            return nullptr;
        const CurrentContext current(context);
        ImGuiWindow* window;
        ImGuiWindow* under_moving_window;
        ImGui::FindHoveredWindowEx(pos, false, &window, &under_moving_window);
        return window;
    }

    State* open_popup() const {
        if (host_popup() || context.IO.AppFocusLost)
            return nullptr;
        State* top = nullptr;
        for (auto* state : pieces) {
            if (state->popup_order && visible(*state) &&
                (!top || state->popup_order > top->popup_order)) {
                top = state;
            }
        }
        return top;
    }

    State* keyboard_target() const {
        if (host_popup() || context.IO.AppFocusLost)
            return nullptr;
        if (State* popup = open_popup())
            return popup;
        return keyboard;
    }

    Hit hit_at(ImVec2 pos, bool dismiss = false) const {
        if (!ImGui::IsMousePosValid(&pos) || host_popup())
            return {};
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
        const auto* window = window_at(pos);
        for (auto* state : pieces) {
            if (!visible(*state) || !state->body.Contains(pos))
                continue;
            if ((window && (window->ID == state->child_id || window->ID == state->parent_id)) ||
                (!window && state->observed_frame == context.FrameCount)) {
                return {state, Region::body};
            }
        }
        return {};
    }

    const Button* first_press(bool include_release = false) const {
        const Button* first = nullptr;
        for (const auto& button : buttons) {
            if (button.order && (button.released_frame < 0 ||
                (include_release && button.released_frame == context.FrameCount)) &&
                (!first || button.order < first->order)) {
                first = &button;
            }
        }
        return first;
    }

    Hit pointer_hit(bool include_release) const {
        if (context.IO.AppFocusLost)
            return {};
        if (const auto* press = first_press(include_release))
            return press->hit;
        const auto& io = context.IO;
        const bool new_press = collected_frame != context.FrameCount &&
            std::any_of(io.MouseDown, io.MouseDown + ImGuiMouseButton_COUNT,
                        [](bool down) { return down; });
        return hit_at(io.MousePos, new_press);
    }

    InputBatch& batch(State& state) const {
        if (state.batches.empty() || state.batches.back().frame != context.FrameCount)
            state.batches.push_back({context.FrameCount, context.Time, {}});
        return state.batches.back();
    }

    void send(State& state, const ImGuiInputEvent& event) const {
        batch(state).events.push_back(event);
    }

    void send_pointer(State& state, ImVec2 pos) const {
        if (state.pointer.x == pos.x && state.pointer.y == pos.y)
            return;
        state.pointer = pos;
        send(state, pointer_event(pos, mouse_source));
    }

    void move_pointer(Hit hit) {
        State* next = hit.region == Region::outside_popup ? nullptr : hit.state;
        if (pointer_piece && pointer_piece != next)
            send_pointer(*pointer_piece, no_pointer);
        pointer_piece = next;
        if (next)
            send_pointer(*next, pointer);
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
        keyboard = next;
    }

    void route(const ImGuiInputEvent& event) {
        switch (event.Type) {
        case ImGuiInputEventType_MousePos:
            pointer = {event.MousePos.PosX, event.MousePos.PosY};
            mouse_source = event.MousePos.MouseSource;
            if (const auto* press = first_press(true))
                move_pointer(press->hit);
            else
                move_pointer(hit_at(pointer));
            break;
        case ImGuiInputEventType_MouseButton: {
            mouse_source = event.MouseButton.MouseSource;
            auto& button = buttons[event.MouseButton.Button];
            if (event.MouseButton.Down) {
                const auto* press = first_press();
                const auto hit = press ? press->hit : hit_at(pointer, true);
                button = {hit, ++sequence, -1};
                set_keyboard(hit.state);
            } else {
                button.released_frame = context.FrameCount;
            }
            if (auto* owner = button.hit.state) {
                move_pointer(button.hit);
                if (button.hit.region != Region::outside_popup)
                    send(*owner, event);
                else if (event.MouseButton.Down)
                    batch(*owner).dismiss_popup = true;
            }
            break;
        }
        case ImGuiInputEventType_MouseWheel: {
            mouse_source = event.MouseWheel.MouseSource;
            const auto* press = first_press();
            const auto hit = press ? press->hit : hit_at(pointer);
            if (hit.state && hit.region != Region::outside_popup) {
                move_pointer(hit);
                send(*hit.state, event);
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
                if (event.Key.Down && !key.down)
                    key.owner = keyboard_target();
                if (key.owner)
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

    void collect();
    void publish();
    void publish_text_input();
    void lock_host_input() const;
    void forget(State& state);
};

void UiPieceInput::Host::collect() {
    if (collected_frame == context.FrameCount)
        return;
    collected_frame = context.FrameCount;
    const ImGuiIO& io = context.IO;

    std::array<bool, ImGuiKey_NamedKey_COUNT> traced_keys{};
    std::vector<ImWchar> traced_text;
    bool traced_position = false;
    ImVec2 traced_wheel;

    for (const auto& event : context.InputEventsTrail) {
        if (event.Type == ImGuiInputEventType_Key)
            traced_keys[key_index(event.Key.Key)] = true;
        else if (event.Type == ImGuiInputEventType_MousePos)
            traced_position = true;
        else if (event.Type == ImGuiInputEventType_MouseWheel) {
            traced_wheel.x += event.MouseWheel.WheelX;
            traced_wheel.y += event.MouseWheel.WheelY;
        }
    }

    if (!traced_position &&
        (pointer.x != io.MousePos.x || pointer.y != io.MousePos.y || mouse_source != io.MouseSource)) {
        route(pointer_event(io.MousePos, io.MouseSource));
    }

    // Read direct modifiers before dependent events. The queued modifiers and
    // button numbers already carry ImGui's macOS translation.
    const bool modifier_flags[]{io.KeyCtrl, io.KeyShift, io.KeyAlt, io.KeySuper};
    const auto direct_modifiers = [&](bool after_trail) {
        for (int i = 0; i < IM_COUNTOF(modifiers); ++i) {
            const auto mod = modifiers[i];
            const int index = key_index(mod);
            if (traced_keys[index] != after_trail)
                continue;
            const bool merged = (io.KeyMods & mod) != 0;
            const bool named = io.KeysData[index].Down;
            bool down = modifier_flags[i] || merged || named;
            if (sampled_modifiers_frame == context.FrameCount) {
                const bool sampled = (sampled_modifiers & mod) != 0;
                down = modifier_flags[i] != sampled ? modifier_flags[i]
                    : merged != sampled ? merged : named;
            }
            if (keys[index].down != down)
                route(key_event(mod, down, down ? 1.0f : 0.0f));
        }
    };

    bool modifiers_read = false;
    for (const auto& event : context.InputEventsTrail) {
        if (!modifiers_read && event.Type != ImGuiInputEventType_MousePos) {
            direct_modifiers(false);
            modifiers_read = true;
        }
        route(event);
        if (event.Type == ImGuiInputEventType_Text) {
            traced_text.push_back(event.Text.Char <= IM_UNICODE_CODEPOINT_MAX
                ? static_cast<ImWchar>(event.Text.Char) : IM_UNICODE_CODEPOINT_INVALID);
        }
    }
    if (!modifiers_read)
        direct_modifiers(false);

    if (focused == io.AppFocusLost) {
        ImGuiInputEvent event;
        event.Type = ImGuiInputEventType_Focus;
        event.AppFocused.Focused = !io.AppFocusLost;
        route(event);
    }
    if (!focused) {
        set_keyboard(nullptr);
        move_pointer({});
        buttons = {};
        keys = {};
        pointer = no_pointer;
        return;
    }
    direct_modifiers(true);

    if (pointer.x != io.MousePos.x || pointer.y != io.MousePos.y)
        route(pointer_event(io.MousePos, io.MouseSource));

    for (int button = 0; button < ImGuiMouseButton_COUNT; ++button) {
        const auto& state = buttons[button];
        const bool down = state.order && state.released_frame < 0;
        if (io.MouseDown[button] != down)
            route(button_event(button, io.MouseDown[button], io.MouseSource));
        else if (!down && io.MouseClicked[button] && state.released_frame != context.FrameCount)
            route(button_event(button, true, io.MouseSource));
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
            route(key_event(code, data.Down, data.AnalogValue));
    }
    auto character = traced_text.begin();
    for (const auto value : io.InputQueueCharacters) {
        if (character != traced_text.end() && *character == value)
            ++character;
        else
            route(text_event(value));
    }

    const float wheel_x = io.MouseWheelH - traced_wheel.x;
    const float wheel_y = io.MouseWheel - traced_wheel.y;
    if (wheel_x != 0.0f || wheel_y != 0.0f) {
        ImGuiInputEvent event;
        event.Type = ImGuiInputEventType_MouseWheel;
        event.Source = ImGuiInputSource_Mouse;
        event.MouseWheel = {wheel_x, wheel_y, io.MouseSource};
        route(event);
    }

    // Geometry or an overlay can move under a stationary pointer.
    move_pointer(pointer_hit(true));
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
    for (int button = 0; button < ImGuiMouseButton_COUNT; ++button) {
        const auto& press = buttons[button];
        const bool edge_or_hold = context.IO.MouseDown[button] || context.IO.MouseReleased[button];
        if (!edge_or_hold)
            continue;
        if ((press.order && (press.released_frame < 0 || press.released_frame == context.FrameCount))
            ? press.hit.popup_press()
            : (open_popup() && context.IO.MouseDown[button])) {
            ImGui::SetKeyOwner(ImGui::MouseButtonToKey(button), ImGuiKeyOwner_Any,
                               ImGuiInputFlags_LockThisFrame);
        }
    }
}

void UiPieceInput::Host::publish() {
    auto& io = context.IO;
    // The placeholder has no active item to prevent ImGui from starting a
    // window move on an owned body press. Leave the edge available to chrome
    // until its widgets have drawn, then keep it out of EndFrame's move logic.
    for (int button = 0; button < ImGuiMouseButton_COUNT; ++button) {
        if (buttons[button].hit.state && io.MouseClicked[button]) {
            ImGui::SetKeyOwner(ImGui::MouseButtonToKey(button), ImGuiKeyOwner_Any,
                               ImGuiInputFlags_LockThisFrame);
        }
    }
    const auto hit = pointer_hit(true);
    if (hit.state || hit.popup_press()) {
        io.WantCaptureMouse = true;
        io.WantCaptureMouseUnlessPopupClose |= hit.region != Region::outside_popup;
        if (hit.state && hit.region != Region::outside_popup &&
            context.MouseCursor == ImGuiMouseCursor_Arrow) {
            context.MouseCursor = hit.state->cursor;
        }
    }
    if (open_popup())
        io.WantCaptureMouse = true;
    if (const auto* owner = keyboard_target()) {
        if (!context.PlatformImeData.WantTextInput && !context.PlatformImeData.WantVisible &&
            (owner->ime.WantTextInput || owner->ime.WantVisible)) {
            context.PlatformImeData = owner->ime;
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
    if (pointer_piece == &state)
        pointer_piece = nullptr;
    for (auto& button : buttons)
        if (button.hit.state == &state)
            button.hit.state = nullptr;
    for (auto& key : keys)
        if (key.owner == &state)
            key.owner = nullptr;
}

UiPieceInput::UiPieceInput() : state_(std::make_unique<State>(*this)) {}
UiPieceInput::~UiPieceInput() { reset(); }

void UiPieceInput::observe(ImGuiContext& host, const ImGuiWindow& child) {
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
    state.parent_id = child.ParentWindow ? child.ParentWindow->ID : 0;
    state.viewport_id = child.Viewport ? child.Viewport->ID : 0;
    state.body = child.OuterRectClipped;
}

void UiPieceInput::begin(ImGuiContext& host, ImGuiContext& piece) {
    auto& state = *state_;
    auto& router = Host::get(host);
    router.collect();

    auto& io = piece.IO;
    io.DisplaySize = host.IO.DisplaySize;
    io.DisplayFramebufferScale = host.IO.DisplayFramebufferScale;
    io.ConfigMacOSXBehaviors = host.IO.ConfigMacOSXBehaviors;
    io.ConfigInputTrickleEventQueue = host.IO.ConfigInputTrickleEventQueue;
    io.ConfigNavCaptureKeyboard = host.IO.ConfigNavCaptureKeyboard;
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

    if (dismiss_popup && !piece.OpenPopupStack.empty()) {
        const CurrentContext current(piece);
        ImGui::ClosePopupToLevel(0, true);
    }

    if (blur) {
        ImGuiContextHook hook;
        hook.Type = ImGuiContextHookType_NewFramePost;
        hook.Callback = blur_piece;
        ImGui::AddContextHook(&piece, &hook);
    }

    const auto* press = router.first_press();
    if (press && press->hit.state == &state && press->hit.region == Host::Region::body &&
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

void UiPieceInput::finish(ImGuiContext& host, ImGuiContext& piece, bool publish) {
    piece.PlatformIO.Platform_ClipboardUserData = nullptr;
    if (!publish)
        return;

    auto& state = *state_;
    state.cursor = piece.MouseCursor;
    state.ime = piece.PlatformImeData;
    state.capture_keyboard = piece.IO.WantCaptureKeyboard;
    state.active_text = piece.ActiveId != 0 && piece.ActiveId == piece.InputTextState.ID;
    if (state.host && &state.host->context == &host) {
        state.host->publish_text_input();
        state.host->lock_host_input();
    }
}

void UiPieceInput::accept_hits(const std::vector<HitRect>& popups, bool popup_open) {
    auto& state = *state_;
    state.popups = popups;
    state.popup_order = popup_open && state.host ? ++state.host->sequence : 0;
}

void UiPieceInput::discard_hits() {
    state_->popups.clear();
    state_->popup_order = 0;
    state_->dismiss_popup = true;
}

void UiPieceInput::release() {
    auto& state = *state_;
    discard_hits();
    if (state.host)
        state.host->forget(state);
    state.observed_frame = -1;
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
    const auto* press = router->first_press(true);
    return hit.region == Host::Region::body && hit.state == state_.get() &&
        (!press || press->hit.state == state_.get());
}

bool UiPieceInput::has_body(ImGuiContext& host) const {
    return state_->host && &state_->host->context == &host && state_->host->visible(*state_);
}

bool UiPieceInput::owns_body_button(ImGuiContext& host, ImGuiMouseButton button) const {
    const auto* router = Host::find(host);
    if (!router || host.IO.AppFocusLost)
        return false;
    const auto& press = router->buttons[button];
    auto hit = press.hit;
    if (press.order == 0 || (press.released_frame >= 0 && press.released_frame != host.FrameCount)) {
        if (router->collected_frame == host.FrameCount || !host.IO.MouseDown[button])
            return false;
        const auto* existing = router->first_press();
        hit = existing ? existing->hit : router->hit_at(host.IO.MousePos, true);
    }
    return hit.region == Host::Region::body && hit.state == state_.get();
}

const UiPieceInput* UiPieceInput::pointer_owner(ImGuiContext& host) {
    if (const auto* router = Host::find(host)) {
        if (const auto hit = router->pointer_hit(true); hit.state)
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
        const auto hit = router->pointer_hit(true);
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

}  // namespace caliper_ui
