#pragma once

#include <imgui_internal.h>

#include <memory>
#include <tuple>
#include <utility>

namespace caliper_ui {

// Only immutable camera math crosses back to the piece. A provider that
// depends on a live view keeps coordinate reads on the render owner.
struct UiPieceProjection {
    virtual ~UiPieceProjection() = default;
    virtual std::pair<float, float> world_to_pixels(double x, double y, double z) const = 0;
    virtual std::tuple<double, double, double> pixels_to_world(float px, float py, double z) const = 0;
};

struct UiPieceProjectionSource {
    virtual ~UiPieceProjectionSource() = default;
    virtual std::unique_ptr<const UiPieceProjection> piece_projection() const = 0;
};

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
