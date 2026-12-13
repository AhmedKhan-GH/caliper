#pragma once

#include <imgui_internal.h>

namespace caliper_ui {

// A synchronous piece frame can select a private ImGui context while its
// resource services still belong to the destination frame.
class UiPieceRenderOwner {
public:
    explicit UiPieceRenderOwner(ImGuiContext* context)
        : previous_(current_) {
        current_ = context;
    }
    ~UiPieceRenderOwner() { current_ = previous_; }

    UiPieceRenderOwner(const UiPieceRenderOwner&) = delete;
    UiPieceRenderOwner& operator=(const UiPieceRenderOwner&) = delete;

    static ImGuiContext* context() {
        return current_ ? current_ : ImGui::GetCurrentContext();
    }

    static int frame() { return context()->FrameCount; }

private:
    inline static thread_local ImGuiContext* current_ = nullptr;
    ImGuiContext* previous_;
};

} // namespace caliper_ui
