#pragma once
// Shared GPU scene viewport host implementing caliper_ui::UiSceneProvider on top of
// caliper_live_views::SceneView. Compiled into both native caliper_blueprint_runtime
// and Caliper Web WASM (caliper_view_layer) so desktop, offscreen, and browser share
// identical camera math, GPU batching, [draw] program hosting, and picking.

#include "ui_piece/ui_imgui.h"
#include "ui_piece/ui_piece_render_owner.h"

#include <cstdint>
#include <functional>
#include <memory>
#include <set>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>

namespace caliper_gfx {
class Backend;
struct ProgramDesc;
}

namespace caliper_draw {
class DrawFeed;
class KeyMasks;
}

namespace caliper_live_views {

class SceneView;

class UiSceneHost final : public caliper_ui::UiSceneProvider, public caliper_ui::UiPieceProjectionSource {
public:
    struct BorrowedScene {
        SceneView* view = nullptr;
        caliper_draw::DrawFeed* feed = nullptr;
        std::vector<caliper::BoundSource> sources;
    };

    using BackendOpener = std::function<bool(
        caliper_gfx::Backend** out_gfx,
        const caliper_gfx::ProgramDesc** out_programs)>;
    using DrawFeedResolver = std::function<caliper_draw::DrawFeed*(const std::string& panel_id)>;
    using PanelSceneResolver = std::function<BorrowedScene(const std::string& scene_panel_id)>;
    using LiveSceneResolver = std::function<SceneView*(const std::string& live_scene_name)>;
    using BeforeDrawHook = std::function<void()>;
    using PreRenderWritesHook = std::function<void(
        const std::string& panel_id,
        const std::vector<caliper_ui::UiStateWrite>& state_writes,
        const std::optional<caliper_ui::UiPickWrite>& pick_write,
        const std::vector<caliper_ui::UiCursorWrite>& cursor_writes)>;
    using PreRenderWritesExHook = std::function<void(
        const std::string& panel_id,
        const std::vector<caliper_ui::UiStateWrite>& state_writes,
        const std::vector<caliper_ui::UiPickWrite>& pick_writes,
        const std::vector<caliper_ui::UiHoverWrite>& hover_writes,
        const std::vector<caliper_ui::UiCursorWrite>& cursor_writes)>;

    UiSceneHost();
    ~UiSceneHost() override;
    UiSceneHost(const UiSceneHost&) = delete;
    UiSceneHost& operator=(const UiSceneHost&) = delete;

    std::vector<caliper::BoundSource> panel_sources(std::string_view panel) const override;
    std::vector<caliper::BoundSource> current_sources(std::shared_ptr<const SourceSnapshot> snapshot) const override;
    std::vector<caliper::BoundSource> frame_sources() const override;
    void begin_panel_frame() override;
    std::shared_ptr<const SourceSnapshot> snapshot_sources(std::string_view panel) const override;
    void use_source_snapshot(std::shared_ptr<const SourceSnapshot> snapshot) override;
    std::function<bool()> end_panel_frame() override;

    void set_backend(caliper_gfx::Backend* gfx, const caliper_gfx::ProgramDesc* programs);
    void set_backend_opener(BackendOpener opener);
    void set_pixel_scale(float scale);
    void set_draw_feed_resolver(DrawFeedResolver fn);
    void set_panel_scene_resolver(PanelSceneResolver fn);
    void set_live_scene_resolver(LiveSceneResolver fn);
    void set_before_draw_hook(BeforeDrawHook fn);
    void set_pre_render_writes_hook(PreRenderWritesHook fn);
    void set_pre_render_writes_ex_hook(PreRenderWritesExHook fn);

    // Releases all owned SceneView GPU resources. Must be called BEFORE the
    // underlying caliper_gfx::Backend is destroyed.
    void reset();
    // Each live piece can suspend a viewport between renderer requests.
    std::unique_ptr<UiSceneHost> make_piece_host() const;
    void retire_piece() override;


    // Returns the SceneView for an active (panel_id, viewport_id) pair, or nullptr.
    SceneView* viewport_scene(const std::string& panel_id, const std::string& viewport_id) const;
    // Returns the last drawn screen rectangle [x, y, w, h] of (panel_id, viewport_id).
    bool viewport_rect(const std::string& panel_id, const std::string& viewport_id, float rect[4]) const;
    // Returns true when any cached viewport has an unresolved GPU click pick in flight.
    bool has_pending_click_pick() const;
    void track_key_highlight(std::string_view space, const caliper_ui::UiPickKey& key,
                             std::function<void(bool, bool)> update) override;
    caliper_draw::KeyMasks* key_masks() const;
    caliper_draw::KeyMasks* ensure_key_masks();
    void flush_key_masks();
    bool begin_key_mask_frame() override;
    void finish_key_mask_frame(bool commit) override;
    void skip_key_mask_merge(const std::set<std::string>& spaces) override;
    std::set<std::string> mutated_key_mask_spaces() const override;
    std::shared_ptr<const void> capture_key_mask_selection(const std::string& space) override;
    void apply_captured_key_mask(const std::string& space,
                                 const std::shared_ptr<const void>& capture) override;
    std::uint64_t key_mask_readback_bytes() const override;
    std::uint64_t key_mask_memory() const override;
    std::shared_ptr<const caliper_pick::MaskSnapshot> key_mask_snapshot(std::string_view space) override;
    void merge_key_masks(std::map<std::string, caliper_ui::UiKeySpaceSnapshot>* spaces);
    // Returns the latest staged region gesture (canvas.brush / canvas.lasso) for a viewport, if any.
    std::optional<caliper_ui::UiRegionGesture> viewport_region_gesture(
        const std::string& panel_id,
        const std::string& viewport_id) const;

    BeginResult begin_viewport(
        std::string_view panel_id,
        std::string_view viewport_id,
        ImVec2 rmin,
        ImVec2 rmax,
        const caliper_ui::UiSceneOpts& opts,
        const caliper_ui::UiCanvasInput& canvas_input,
        const caliper_ui::UiLookColors& look) override;

    void stage_points(std::string_view part_id, const caliper_ui::UiScenePoints& pts) override;
    void stage_lines(std::string_view part_id, const caliper_ui::UiSceneLines& lines) override;
    void stage_points_source(
        std::string_view part_id,
        const caliper_ui::UiSceneSourcePoints& pts) override;
    void stage_lines_source(
        std::string_view part_id,
        const caliper_ui::UiSceneSourceLines& lines) override;
    ResolvedTexture resolve_source_texture(
        std::string_view panel_id,
        std::string_view widget_id,
        const caliper_ui::UiSourceImageRequest& req) override;
    void set_source_texture_budget(std::size_t bytes) override;
    std::size_t source_texture_memory(std::string_view panel) const override;
    bool source_texture_guard_exceeded() const override;

    std::pair<float, float> world_to_pixels(double x, double y, double z) const override;
    std::tuple<double, double, double> pixels_to_world(float px, float py, double z) const override;

    void set_key_spaces(const std::map<std::string, caliper_ui::UiKeySpaceSnapshot>* spaces) override;

    void pre_render_writes(
        std::string_view panel_id,
        const std::vector<caliper_ui::UiStateWrite>& state_writes,
        const std::optional<caliper_ui::UiPickWrite>& pick_write,
        const std::vector<caliper_ui::UiCursorWrite>& cursor_writes) override;
    void pre_render_writes_ex(
        std::string_view panel_id,
        const std::vector<caliper_ui::UiStateWrite>& state_writes,
        const std::vector<caliper_ui::UiPickWrite>& pick_writes,
        const std::vector<caliper_ui::UiHoverWrite>& hover_writes,
        const std::vector<caliper_ui::UiCursorWrite>& cursor_writes) override;

    void set_next_suppress_left_drag(bool suppress) override;
    void suppress_left_drag_camera() override;
    void stage_region_gesture(const caliper_ui::UiRegionGesture& gesture) override;

    caliper_ui::UiSceneInput finish_viewport(ImDrawList* dl) override;
    std::shared_ptr<const void> take_viewport_texture_lease() override;
    void abort_viewport() override;

private:
    std::unique_ptr<const caliper_ui::UiPieceProjection> piece_projection() const override;
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace caliper_live_views
