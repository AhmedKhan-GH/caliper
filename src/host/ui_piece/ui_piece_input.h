#pragma once

#include <imgui.h>

#include <memory>
#include <vector>

struct ImGuiWindow;

namespace caliper_ui {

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
    void observe(ImGuiContext& host, ImGuiWindow& child);

    // Report an outside popup dismissal on a display frame without a script draw.
    bool collect_upload_hold(ImGuiContext& host, ImGuiContext& piece);

    // Call before private NewFrame, then after private Render with the host current.
    // Pass publish=false when the result is not ready for display.
    void begin(ImGuiContext& host, ImGuiContext& piece);
    // Call with the private context current, after BeginChild and before its widgets.
    void prepare_body(ImGuiContext& piece, ImGuiWindow& child);
    void finish(ImGuiContext& host, ImGuiContext& piece, bool publish = true);

    // Publish only the popup rectangles from the accepted replay. Tooltips pass input through.
    void accept_hits(const std::vector<HitRect>& popups, bool popup_open);
    void discard_hits();
    void release();
    void reset();

    // These queries can run before observe. They use the last visible placeholder.
    bool has_body(ImGuiContext& host) const;
    bool body_hovered(ImGuiContext& host) const;
    bool owns_body_button(ImGuiContext& host, ImGuiMouseButton button) const;
    // Observe a recorded body press or release inside a host window after the draw.
    static bool owns_body_button_in(ImGuiContext& host, ImGuiMouseButton button, ImGuiWindow& ancestor);
    static const UiPieceInput* pointer_owner(ImGuiContext& host);
    static bool host_owns_pointer(ImGuiContext& host);
    static const UiPieceInput* popup_owner(ImGuiContext& host);
    static bool popup_owns_pointer(ImGuiContext& host);
    static bool keyboard_captured(ImGuiContext& host);

private:
    struct Host;
    struct State;
    std::unique_ptr<State> state_;
};

}  // namespace caliper_ui
