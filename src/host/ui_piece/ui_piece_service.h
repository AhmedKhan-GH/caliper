#pragma once

#include "ui_piece/ui_imgui_internal.h"
#include "ui_piece/ui_piece_render_owner.h"

#include <chrono>
#include <condition_variable>
#include <deque>
#include <exception>
#include <functional>
#include <mutex>
#include <utility>

namespace caliper_ui {

// One channel per VM generation. A request lends the suspended private frame
// (including any scene arrays on its stack) exclusively to the renderer.
// Only the worker waits. No display callback or provider enters the VM.
class UiPieceService final : public UiSceneProvider, public UiImageTexturePool {
public:
    struct Renderer {
        UiSceneProvider* scene;
        UiImageTexturePool& images;
        ImGuiContext& display;
        std::map<ImTextureData*, ImTextureData*>& bindings;
    };
    using Request = std::function<void(Renderer&)>;

    std::atomic_bool stop{false};
    std::mutex mutex;
    std::condition_variable wake;
    void cancel();
    // Serves the pending request, if any. `served` reports whether one ran.
    std::exception_ptr poll(Renderer& renderer, bool* served = nullptr);
    // Display side. Waits until the worker posts its next request, `settled`
    // holds or the deadline passes. True means a request is pending.
    bool await_request(std::chrono::steady_clock::time_point deadline, const std::function<bool()>& settled);
    void prepare(ImGuiContext& piece, unsigned int bank, std::uint64_t readback);
    std::vector<std::string> copies;

    ImTextureData* acquire(int w, int h, const std::uint32_t* pixels) override;
    ImTextureData* resolve(std::string_view key, const UiSourceImageRequest& req, int* w, int* h) override;
    std::size_t frame_bytes() const override { return image_bytes_; }
    unsigned int source_texture_bank() const override { return bank_; }

    ResolvedTexture resolve_source_texture(std::string_view panel, std::string_view key,
                                           const UiSourceImageRequest& req) override;
    bool source_texture_guard_exceeded() const override { return texture_guard_; }
    BeginResult begin_viewport(std::string_view panel, std::string_view id, ImVec2 min, ImVec2 max,
                               const UiSceneOpts& opts, const UiCanvasInput& input, const UiLookColors& look) override;
    void stage_points(std::string_view id, const UiScenePoints& points) override;
    void stage_lines(std::string_view id, const UiSceneLines& lines) override;
    void stage_points_source(std::string_view id, const UiSceneSourcePoints& points) override;
    void stage_lines_source(std::string_view id, const UiSceneSourceLines& lines) override;
    std::pair<float, float> world_to_pixels(double x, double y, double z) const override;
    std::tuple<double, double, double> pixels_to_world(float x, float y, double z) const override;
    void set_next_suppress_left_drag(bool suppress) override { suppress_ = suppress; }
    void suppress_left_drag_camera() override;
    void stage_region_gesture(const UiRegionGesture& gesture) override;
    void pre_render_writes_ex(std::string_view panel, const std::vector<UiStateWrite>& state,
        const std::vector<UiPickWrite>& picks, const std::vector<UiHoverWrite>& hovers,
        const std::vector<UiCursorWrite>& cursor) override;
    UiSceneInput finish_viewport(ImDrawList* list) override;
    void abort_viewport() override;
    void set_key_spaces(const std::map<std::string, UiKeySpaceSnapshot>* spaces) override { spaces_ = spaces; }
    std::uint64_t key_mask_readback_bytes() const override { return readback_; }
    std::shared_ptr<const caliper_pick::MaskSnapshot> key_mask_snapshot(std::string_view space) override;

private:
    void refresh_projection(Renderer& renderer);
    std::unique_ptr<const UiPieceProjection> projection_;
    void request(Request work);
    ImTextureData* bind(Renderer& renderer, ImTextureData* texture);
    struct Loan {
        Request& work;
        UiPieceContextScope contexts;
    };
    Loan* pending_ = nullptr;
    bool servicing_ = false;
    std::deque<ImTextureData> slots_;
    std::size_t image_bytes_ = 0;
    unsigned int bank_ = 0;
    std::uint64_t readback_ = 0;
    bool suppress_ = false;
    bool texture_guard_ = false;
    std::string paste_;
    const std::map<std::string, UiKeySpaceSnapshot>* spaces_ = nullptr;
    std::map<std::string, std::shared_ptr<const caliper_pick::MaskSnapshot>> masks_;
    std::string panel_;
    std::vector<UiStateWrite> state_;
    std::vector<UiPickWrite> picks_;
    std::vector<UiHoverWrite> hovers_;
    std::vector<UiCursorWrite> cursor_;
};

} // namespace caliper_ui
