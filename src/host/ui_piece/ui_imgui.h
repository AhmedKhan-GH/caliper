#pragma once

#include "ui_piece/ui_vm.h"

#include <imgui.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace caliper_host { struct LoadSurface; }

namespace caliper_ui {

class UiPieceInput;

struct UiLookColors {
    ImFont* ui_font = nullptr;
    ImFont* mono_font = nullptr;
    float ui_size = 15.0f;
    float small_size = 13.0f;
    float mono_size = 13.0f;
    float text_scale = 1.0f;
    ImU32 ground = 0;
    ImU32 deep = 0;
    ImU32 plate = 0;
    ImU32 plate_hover = 0;
    ImU32 rule = 0;
    ImU32 rule_faint = 0;
    ImU32 text = 0;
    ImU32 secondary = 0;
    ImU32 faint = 0;
    ImU32 accent = 0;
    ImU32 line = 0;
    ImU32 flat_point = 0;
};

UiLookColors sternbild_ui_look();

void draw_load_surface(ImVec2 rect_min, ImVec2 rect_max,
                       const caliper_host::LoadSurface& surface, const UiLookColors& look);
void draw_activity_mark(ImDrawList* dl, ImVec2 start, ImVec2 end, ImU32 color, float scale);

void draw_ui_loading_state(ImVec2 rect_min, ImVec2 rect_max,
                           const caliper::SourceGate& gate, const UiLookColors& look,
                           const caliper::LoadStage* work = nullptr, bool held = false);

// Marks a retained complete frame that belongs to another step than the one requested:
// a plate in the panel's bottom right corner names the frame's step and the current stage.
// Panels with a title strip show the same mark there instead (blueprint_runtime.cpp).
void draw_ui_held_mark(ImVec2 rect_min, ImVec2 rect_max, std::int64_t shown_step,
                       const caliper::LoadStage& stage, const UiLookColors& look, ImDrawList* dl = nullptr);

void draw_ui_error_card(
    ImVec2 rect_min,
    ImVec2 rect_max,
    const UiDiagnostic& diag,
    const UiLookColors& look,
    std::string_view heading = "UI piece error");

void draw_ui_slow_frame_mark(
    ImVec2 rect_min,
    ImVec2 rect_max,
    double frame_ms,
    const UiLookColors& look,
    ImDrawList* draw_list = nullptr);

struct UiWidgetRect {
    std::string kind;                  // "button", "slider", "checkbox", "toggle", "range", "combo", "segmented", "plot", "canvas", etc.
    std::string label;
    std::array<float, 4> rect = {};    // [x, y, w, h] in window coordinates
};

struct UiForeignReviewInfo {
    std::string program_id;
    std::string piece_pin;
    std::string piece_from;
    std::string piece_hash;
    std::string origin;
    double frame_ms = limits::kFrameMsDefault;
    std::string limits_summary;
    std::string source_preview;
    bool allow_approve = false;
};

bool draw_ui_foreign_review_card(
    ImVec2 rect_min,
    ImVec2 rect_max,
    const UiForeignReviewInfo& info,
    const UiLookColors& look,
    std::vector<UiWidgetRect>* widgets_out = nullptr);

struct UiTextItem {
    std::string text;
    float x0 = 0.0f;
    float y0 = 0.0f;
    float x1 = 0.0f;
    float y1 = 0.0f;
    float clip_x0 = 0.0f;
    float clip_y0 = 0.0f;
    float clip_x1 = 0.0f;
    float clip_y1 = 0.0f;
    int region_id = 0;
    bool check_vertical_clip = true;
    bool allow_outside_viewport = false;
};

struct UiPlot3DView {
    std::string id;
    std::array<float, 4> rect = {};
    std::array<double, 4> rotation = {};
};

struct UiAreaLinkRegion {
    std::string id;
    std::array<float, 4> rect = {};  // Screen-space min x, min y, max x, max y.
    bool writes_links = false;
    UiLinkReads reads;
    std::string name;
    // Ancestor order and sequence, then this area, as in the ImGui child sort.
    std::vector<std::pair<double, std::size_t>> stack_order;
};

struct UiPanelDrawOutput {
    caliper::SourceGate source_gate;
    bool loading = false;
    bool empty_state = false;
    bool partial_frame = false;
    std::optional<std::int64_t> shown_step;
    UiDiagnostic error;
    bool error_card = false;
    bool foreign_approved = false;
    std::vector<UiStateWrite> state_writes;
    std::optional<UiPickWrite> pick_write;
    std::vector<UiPickWrite> pick_writes;
    std::optional<UiPickData> hover_pick;
    std::vector<UiHoverWrite> hover_writes;
    std::vector<UiCursorWrite> cursor_writes;
    std::vector<UiAudioAction> audio_actions;
    std::vector<UiCommandCall> commands;
    std::size_t commands_queued = 0;
    std::uint64_t frames = 0;
    std::size_t memory_bytes = 0;
    std::size_t peak_memory_bytes = 0;
    std::size_t widgets_drawn = 0;
    std::size_t plot_points_drawn = 0;
    std::size_t canvas_primitives_drawn = 0;
    std::size_t scene_views_drawn = 0;
    double frame_ms = 0.0;
    bool anim_settled = true;
    bool slow_frame = false;
    bool kept_last_good_frame = false;
    bool running = false;
    bool stopped = false;
    bool published = false;
#ifdef __EMSCRIPTEN__
    bool browser_close_reserved = false;
#endif
    double elapsed_ms = 0.0;
    // The retained frame shows another step than the requested one, and its plate says so.
    bool held_mark = false;
    caliper::LoadStage held_stage{caliper::LoadStageId::sources, {}};
    bool retried_after_gc = false;
    bool recovered_after_gc = false;
    std::map<std::string, UiGuardEntry> guard_usage;
    std::vector<std::string> missing_sources;
    std::vector<std::string> empty_sources;
    std::vector<std::string> nan_sources;
    std::vector<std::string> clipped_text;
    std::vector<std::string> overlapping_text;
    std::vector<UiWidgetRect> widgets;
    std::vector<UiPlot3DView> plots3d;
    std::vector<UiAreaLinkRegion> area_links;
};

// Abstract GPU scene viewport provider injected into UiPanelHost / ImGuiUiBackend
// so caliper_ui_imgui stays free of SceneView and caliper_gfx link dependencies.
class UiSceneProvider {
public:
    virtual std::shared_ptr<const caliper_pick::MaskSnapshot> key_mask_snapshot(std::string_view) { return {}; }
    virtual ~UiSceneProvider() = default;
    virtual std::vector<caliper::BoundSource> panel_sources(std::string_view) const { return {}; }
    virtual std::vector<caliper::BoundSource> frame_sources() const { return {}; }
    struct SourceSnapshot { virtual ~SourceSnapshot() = default; };
    virtual std::vector<caliper::BoundSource> current_sources(std::shared_ptr<const SourceSnapshot>) const { return {}; }
    virtual std::shared_ptr<const SourceSnapshot> snapshot_sources(std::string_view) const { return {}; }
    virtual void use_source_snapshot(std::shared_ptr<const SourceSnapshot>) {}
    virtual void begin_panel_frame() {}
    virtual std::function<bool()> end_panel_frame() { return {}; }

    struct BeginResult {
        bool ok = false;
        UiSceneInput input;
    };

    struct ResolvedTexture {
        ImTextureID tex_id = 0;
        int width = 0;
        int height = 0;
        std::shared_ptr<const void> cache_lease;
        bool ok() const { return tex_id != 0 && width > 0 && height > 0; }
    };

    virtual BeginResult begin_viewport(
        std::string_view panel_id,
        std::string_view viewport_id,
        ImVec2 rmin,
        ImVec2 rmax,
        const UiSceneOpts& opts,
        const UiCanvasInput& canvas_input,
        const UiLookColors& look) = 0;

    virtual void stage_points(std::string_view part_id, const UiScenePoints& pts) = 0;
    virtual void stage_lines(std::string_view part_id, const UiSceneLines& lines) = 0;
    virtual void stage_points_source(
        std::string_view /*part_id*/,
        const UiSceneSourcePoints& /*pts*/) {}
    virtual void stage_lines_source(
        std::string_view /*part_id*/,
        const UiSceneSourceLines& /*lines*/) {}
    virtual ResolvedTexture resolve_source_texture(
        std::string_view /*panel_id*/,
        std::string_view /*widget_id*/,
        const UiSourceImageRequest& /*req*/) {
        return {};
    }
    virtual void set_source_texture_budget(std::size_t) {}
    virtual std::size_t source_texture_memory(std::string_view) const { return 0; }
    virtual bool source_texture_guard_exceeded() const { return false; }

    virtual std::pair<float, float> world_to_pixels(double x, double y, double z) const = 0;
    virtual std::tuple<double, double, double> pixels_to_world(float px, float py, double z) const = 0;

    virtual void track_key_highlight(std::string_view, const UiPickKey&,
                                     std::function<void(bool, bool)>) {}
    virtual void set_key_spaces(const std::map<std::string, UiKeySpaceSnapshot>* /*spaces*/) {}
    virtual bool begin_key_mask_frame() { return true; }
    virtual void finish_key_mask_frame(bool) {}
    virtual void skip_key_mask_merge(const std::set<std::string>& /*spaces*/) {}
    virtual std::set<std::string> mutated_key_mask_spaces() const { return {}; }
    virtual std::shared_ptr<const void> capture_key_mask_selection(const std::string& /*space*/) { return {}; }
    virtual void apply_captured_key_mask(const std::string& /*space*/,
                                         const std::shared_ptr<const void>& /*capture*/) {}
    virtual std::uint64_t key_mask_readback_bytes() const { return 0; }
    virtual std::uint64_t key_mask_memory() const { return 0; }

    virtual void pre_render_writes(
        std::string_view /*panel_id*/,
        const std::vector<UiStateWrite>& /*state_writes*/,
        const std::optional<UiPickWrite>& /*pick_write*/,
        const std::vector<UiCursorWrite>& /*cursor_writes*/) {}

    virtual void set_next_suppress_left_drag(bool /*suppress*/) {}
    virtual void suppress_left_drag_camera() {}
    virtual void stage_region_gesture(const UiRegionGesture& /*gesture*/) {}
    virtual void pre_render_writes_ex(
        std::string_view panel_id,
        const std::vector<UiStateWrite>& state_writes,
        const std::vector<UiPickWrite>& pick_writes,
        const std::vector<UiHoverWrite>& /*hover_writes*/,
        const std::vector<UiCursorWrite>& cursor_writes) {
        std::optional<UiPickWrite> last_pick;
        if (!pick_writes.empty())
            last_pick = pick_writes.back();
        pre_render_writes(panel_id, state_writes, last_pick, cursor_writes);
    }

    virtual UiSceneInput finish_viewport(ImDrawList* dl) = 0;
    virtual std::shared_ptr<const void> take_viewport_texture_lease() { return {}; }
    virtual void abort_viewport() = 0;
    virtual void retire_piece() {}
};

class UiPanelHost {
public:
    enum class Mode { Synchronous, Live };
    explicit UiPanelHost(Mode mode = Mode::Synchronous);
#ifndef __EMSCRIPTEN__
    void stop();
    void restart();
    bool busy() const;
#else
    bool frame_suspended() const;
#endif
    bool stopped() const;
    // No result for an absent, stopped or refused piece.
    std::optional<bool> compiled() const;
    bool control_press();
    ~UiPanelHost();
    UiPanelHost(const UiPanelHost&) = delete;
    UiPanelHost& operator=(const UiPanelHost&) = delete;

    void set_scene_provider(UiSceneProvider* provider);

    void set_piece(
        std::string program_id,
        std::string piece_hash,
        std::string source,
        const UiFrameLimits& lim = {});

    void set_refused(std::string program_id, UiDiagnostic refusal);

    void set_foreign_review(UiForeignReviewInfo info);

#ifndef __EMSCRIPTEN__
    bool has_ready_live_frame() const;
    bool kick_live(
        ImVec2 content_min,
        ImVec2 content_max,
        const UiFrameInput& input,
        const UiLookColors& look);
#endif

    UiPanelDrawOutput draw(
        ImVec2 content_min,
        ImVec2 content_max,
        const UiFrameInput& input,
        const UiLookColors& look,
        bool stock_plot_selection = false,
        UiLiveFrameBudget* display_budget = nullptr);

    // Forgets every kept and candidate frame: the input of the panel was replaced, for example by
    // another run. The next frame starts from the loading surface.
    void reset_frames();

    const UiDiagnostic& diagnostic() const;
    std::uint64_t frames_drawn() const;
    std::size_t collect_garbage();
    std::size_t current_memory_bytes() const;
    std::size_t peak_memory_bytes() const;
    const UiPieceInput& piece_input() const;

private:
    friend class UiPieceContextScope;
    friend class UiLivePanel;
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace caliper_ui
