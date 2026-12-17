#pragma once

#include <imgui.h>

#include <cstdint>
#include <memory>
#include <vector>

struct ImGuiWindow;

namespace caliper_ui {

enum class UiPiecePopup;

class UiPieceInput {
public:
    struct HitRect {
        ImVec2 min;
        ImVec2 max;
    };

    UiPieceInput();
    ~UiPieceInput();

    UiPieceInput(const UiPieceInput&) = delete;
    UiPieceInput& operator=(const UiPieceInput&) = delete;

    // Register the host placeholder even when the script does not draw.
    void observe(ImGuiContext& host, ImGuiWindow& child, ImVec2 content_origin);

    // Mark a frame without a script and process popup dismissal before replay.
    void collect_hold(ImGuiContext& host, ImGuiContext& piece);

    // The display may inspect only accepted hit data while the producer draws.
    void collect_live(ImGuiContext& host, bool clipped);
    std::uint64_t dismissal() const;
    bool pending_action() const;
    void cancel_actions();
    static void claim_control(ImGuiContext& host);
    // The editable canvas is relative to the installed replay origin.
    void accept_pen(HitRect canvas);
    static void reserve_escape(ImGuiContext& host);
    static bool pen_cancelled(ImGuiContext& host);

    // Route input before private NewFrame.
    void begin(ImGuiContext& host, ImGuiContext& piece);
    // Call with the private context current, after BeginChild and before its widgets.
    void prepare_body(ImGuiContext& piece, ImGuiWindow& child);
    // Call after private Render with the host current. Pass publish=false for an undisplayed result.
    void finish(ImGuiContext& host, ImGuiContext& piece, bool publish = true, ImGuiWindow* anchor = nullptr);

    // Publish only the popup rectangles from the accepted replay. Tooltips pass input through.
    void accept_hits(const std::vector<HitRect>& popups, UiPiecePopup popup);
    // Update an existing presentation before collecting held input.
    void update_popup_hits(const std::vector<HitRect>& popups, UiPiecePopup popup);
    static void close_popups(ImGuiContext& piece);
    void discard_hits();
    void release();
    void reset();

    // These queries can run before observe. They use the last visible placeholder.
    bool body_hovered(ImGuiContext& host) const;
    bool owns_body_button(ImGuiContext& host, ImGuiMouseButton button) const;
    void capture_body_button(ImGuiContext& host, ImGuiMouseButton button);
    // Observe a recorded body press or release inside a host window after the draw.
    static bool owns_body_button_in(ImGuiContext& host, ImGuiMouseButton button, ImGuiWindow& ancestor);
    static const UiPieceInput* pointer_owner(ImGuiContext& host);
    static const UiPieceInput* popup_owner(ImGuiContext& host);
    static bool popup_owns_pointer(ImGuiContext& host);
    static bool keyboard_captured(ImGuiContext& host);
    bool can_kick(ImGuiContext& host, ImVec2 content_origin, ImVec2 clip_min, ImVec2 clip_max) const;
    bool has_queued_action_batch() const;
    static const UiPieceInput* wheel_owner(ImGuiContext& host);
    static const UiPieceInput* keyboard_owner(ImGuiContext& host);
    static bool has_pending_keyboard_input(ImGuiContext& host, bool include_queued_batches = true);
    static bool has_pending_input(ImGuiContext& host, bool include_queued_batches = true);

private:
    struct Host;
    struct State;
    std::unique_ptr<State> state_;
};

}  // namespace caliper_ui
