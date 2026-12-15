#pragma once

#include "ui_piece/ui_imgui.h"
#include "ui_piece/ui_vector.h"

#include <imgui.h>
#include <implot.h>
#include <implot3d.h>

#include <cstddef>
#include <cstdint>
#include <map>
#include <optional>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

struct ImGuiWindow;

namespace caliper_ui {

// Select the piece's three contexts together and restore the caller on exit.
class UiPieceContextScope {
public:
    UiPieceContextScope() = default;
    explicit UiPieceContextScope(const UiPanelHost& host) { select(host); }
    ~UiPieceContextScope() { restore(); }

    UiPieceContextScope(const UiPieceContextScope&) = delete;
    UiPieceContextScope& operator=(const UiPieceContextScope&) = delete;

    void select(const UiPanelHost& host) const;
    void restore() const;

    ImGuiContext* const imgui = ImGui::GetCurrentContext();
    ImPlotContext* const implot = ImPlot::GetCurrentContext();
    ImPlot3DContext* const implot3d = ImPlot3D::GetCurrentContext();
};

// Images up to 16,384 px (e.g. 128x128 feature maps and 28x28 digits) draw via
// crisp pixel-exact merged rects; larger images (such as 256x256 maps) upload
// through ImTextureData so draw lists stay compact.
inline constexpr std::size_t kTextureUploadMinPixels = 16384;
struct UiTextureRetirement;

class UiImageTexturePool {
public:
    UiImageTexturePool() = default;
    virtual ~UiImageTexturePool();
    UiImageTexturePool(const UiImageTexturePool&) = delete;
    UiImageTexturePool& operator=(const UiImageTexturePool&) = delete;

    void prepare(ImGuiContext* destination);
    void begin_frame();
    virtual ImTextureData* acquire(int w, int h, const std::uint32_t* rgba_pixels);
    virtual ImTextureData* resolve(std::string_view widget_key, const UiSourceImageRequest& req, int* out_w, int* out_h);
    void end_frame(bool keep_existing_pins = false, bool pin_used = false);
    void unpin_all();
    void promote_pending();
    void discard_pending();
    bool uploads_ready() const;
    // Bytes of the pixel data of the textures that the current frame uses. Every place that marks a
    // texture as used in the frame adds to it, and begin_frame resets it.
    virtual std::size_t frame_bytes() const { return frame_bytes_; }
    virtual unsigned int source_texture_bank() const { return source_texture_bank_; }
    void retain_source_texture(std::shared_ptr<const void> lease);
    void clear();

private:
    struct Entry {
        ImTextureData* tex = nullptr;
        int w = 0;
        int h = 0;
        bool used_this_frame = false;
        bool pinned_by_cache = false;
        bool pinned_by_pending = false;
        int idle_frames = 0;
        std::string source_key;
        std::uint64_t source_digest = 0;
    };
    unsigned int source_texture_bank_ = 0;
    std::vector<std::shared_ptr<const void>> used_source_textures_;
    std::vector<std::shared_ptr<const void>> pinned_source_textures_;
    std::vector<std::shared_ptr<const void>> pending_source_textures_;
    void mark_used(Entry& e);
    std::vector<Entry> live_;
    std::vector<ImTextureData*> dying_;
    std::size_t frame_bytes_ = 0;
    std::shared_ptr<UiTextureRetirement> retirement_;
};

struct UiPlot3DStore {
    ImPlot3DContext* context = nullptr;
    struct Press {
        bool down = false, restorable = false;
        float max_d2 = 0;
        std::array<double, 4> start = {}, last = {};
    };
    std::map<ImGuiID, Press> presses;
    ~UiPlot3DStore() { if (context) ImPlot3D::DestroyContext(context); }
};

struct UiPlotItemAppearance {
    ImGuiID id;
    ImU32 color;
    ImPlotMarker marker;
    bool show;
};

struct UiPlotAppearance {
    int colormap_index = 0;
    int marker_index = 0;
    std::vector<UiPlotItemAppearance> items;
};

using UiPlotAppearanceHistory = std::map<std::pair<ImGuiID, ImGuiID>, UiPlotAppearance>;

// Record the vertices submitted between child decorations. Draw channels can
// reorder indices and merge commands, but they do not move these vertices.
class UiPieceBody {
public:
    void start(ImGuiWindow& root);
    void pause();
    void resume();
    bool visible(const ImDrawData& data) const;
    std::size_t bytes() const { return bytes_; }

private:
    struct Span { unsigned first, end; };
    ImGuiWindow* root_ = nullptr;
    unsigned first_ = 0;
    std::map<const ImDrawList*, std::vector<Span>> spans_;
    std::size_t bytes_ = 0;
};

class ImGuiUiBackend final : public UiBackend {
public:
    ImGuiUiBackend(
        const UiLookColors& look,
        ImVec2 panel_min,
        ImVec2 panel_max,
        std::vector<UiWidgetRect>& widgets,
        std::string panel_id = {},
        UiSceneProvider* scene_provider = nullptr,
        UiImageTexturePool* image_pool = nullptr,
        bool include_overlays = false);
    ~ImGuiUiBackend() override;

    UiPieceBody body_capture;
    void set_scene_provider(UiSceneProvider* provider) { scene_provider_ = provider; }
    std::size_t frame_host_bytes(bool exact) const override;
    std::size_t quad_bytes() const override;
    std::size_t text_bytes(std::string_view content, bool mono) override;
    std::size_t marker_bytes(const UiPlotSpec& style, bool scatter) const override;
    void set_image_pool(UiImageTexturePool* pool) { image_pool_ = pool; }
    void set_plot_overlay_hook(const std::function<void()>* hook) { plot_overlay_hook_ = hook; }
    void set_plot_appearance_history(UiPlotAppearanceHistory& history, ImGuiID body) {
        plot_appearance_history_ = &history;
        plot_body_id_ = body;
    }
    void set_scene_delegate_hook(const std::function<bool(float, float, float, float)>* hook) {
        scene_delegate_hook_ = hook;
    }

    // Implemented in ui_imgui_widgets.cpp
    void row_begin() override;
    void row_end() override;
    void same_line(float offset, float spacing) override;
    void column_begin() override;
    void column_end() override;
    void group_begin() override;
    void group_end() override;
    void field_row_begin(std::string_view label, std::optional<std::string_view> value_text) override;
    void field_row_end() override;
    void separator() override;
    void spacing() override;
    void dummy(float w, float h) override;
    void indent_begin(float w) override;
    void indent_end(float w) override;
    // In the control chrome, a disabled block draws with the chrome's own disabled tokens (label faint, border
    // rule_faint, no fill), as sternbild::key_button does, and not with the style alpha. Other pieces keep the alpha.
    void set_control_chrome(bool on) { control_chrome_ = on; }
    void set_table_font(ImFont* font) { table_font_ = font; }
    void disabled_begin(bool disabled) override;
    void disabled_end() override;
    void set_cursor_pos(float x, float y) override;
    std::pair<float, float> cursor_pos() override;
    void set_next_width(float w) override;
    float text_width(std::string_view text, bool mono) const override;
    float frame_height() const override;
    float text_line_height() const override;
    bool item_hovered(bool allow_disabled) const override;
    bool item_deactivated_after_edit() const override;
    bool scroll_begin(std::string_view id, float w, float h) override;
    void scroll_end() override;
    bool area_begin(
        std::string_view id,
        float x,
        float y,
        float w,
        float h,
        const UiAreaOptions& opts) override;
    void area_end() override;
    void area_link_write() override;
    void area_link_read(UiLinkReadKind kind, std::string_view id = {}) override;
    std::vector<UiAreaLinkRegion> area_links;
    void finalize_areas();
    bool begin_table(std::string_view id, int cols, const UiTableOptions& opts) override;
    void table_setup_column(std::string_view label, float width) override;
    void table_headers_row() override;
    void table_headers_row_swatches(const std::vector<UiTableHeaderSwatch>& swatches) override;
    void table_source_rows(const UiTableSourceRows& rows) override;
    void table_next_row() override;
    bool table_next_column() override;
    void end_table() override;
    std::pair<int, bool> tabs(
        std::string_view id,
        const std::vector<std::string>& items,
        std::optional<int> current) override;
    bool begin_tab_bar(std::string_view id) override;
    bool begin_tab_item(std::string_view label) override;
    void end_tab_item() override;
    void end_tab_bar() override;
    bool collapsing_header(std::string_view label, bool default_open) override;
    std::pair<float, float> avail_size() override;

    void text(std::string_view content, bool muted, bool mono) override;
    bool button(std::string_view label, float width, float height) override;
    bool small_button(std::string_view label) override;
    std::pair<bool, bool> checkbox(std::string_view label, bool value) override;
    std::pair<bool, bool> toggle(std::string_view label, bool value) override;
    std::pair<double, bool> slider(std::string_view label, double value, double min_v, double max_v) override;
    std::pair<double, bool> slider_ex(
        std::string_view label,
        double value,
        double min_v,
        double max_v,
        const UiSliderOptions& opts) override;
    std::pair<int, bool> slider_int(std::string_view label, int value, int min_v, int max_v) override;
    std::pair<int, bool> slider_int_ex(
        std::string_view label,
        int value,
        int min_v,
        int max_v,
        const UiSliderOptions& opts) override;
    std::tuple<double, double, bool> range(
        std::string_view label,
        double lo,
        double hi,
        double min_v,
        double max_v,
        const UiSliderOptions& opts) override;
    std::pair<std::string, bool> input_text(
        std::string_view label,
        std::string_view value,
        const UiInputTextOptions& opts) override;
    std::pair<int, bool> combo(
        std::string_view label,
        int current,
        const std::vector<std::string>& items) override;
    std::pair<int, bool> segmented(
        std::string_view label,
        int current,
        const std::vector<std::string>& items) override;
    bool selectable(std::string_view label, bool selected) override;
    void progress_bar(float fraction, std::optional<std::string_view> label) override;
    void tooltip(std::string_view text) override;
    UiCanvasInput image(
        std::string_view id,
        int img_w,
        int img_h,
        const std::uint32_t* rgba_pixels,
        float disp_w,
        float disp_h,
        bool border) override;
    UiCanvasInput image_ex(
        std::string_view id,
        int img_w,
        int img_h,
        const std::uint32_t* rgba_pixels,
        float disp_w,
        float disp_h,
        const UiImageOptions& opts) override;
    UiCanvasInput image_source(
        std::string_view id,
        const UiSourceImageRequest& req,
        float disp_w,
        float disp_h) override;

    // Implemented in ui_imgui_graphics.cpp
    bool plot_begin(std::string_view title, const UiPlotOptions& opts) override;
    void plot_line(std::string_view label, const double* xs, const double* ys, std::size_t count) override;
    void plot_line_ex(
        std::string_view label,
        const double* xs,
        const double* ys,
        std::size_t count,
        const UiPlotSpec& spec) override;
    void plot_scatter(
        std::string_view label,
        const double* xs,
        const double* ys,
        std::size_t count,
        const UiPlotSpec& spec) override;
    void plot_scatter3d_source(std::string_view label, const UiPlotSourcePoints& pts, const UiPlot3DOptions& opts) override;
    UiPlot3DStore* plot3d_store = nullptr;
    std::vector<UiPlot3DView> plots3d;
    void plot_scatter_source(
        std::string_view label,
        const UiPlotSourcePoints& pts) override;
    void plot_bars(
        std::string_view label,
        const double* xs,
        const double* ys,
        std::size_t count,
        const UiPlotSpec& spec) override;
    void plot_shaded(
        std::string_view label,
        const double* xs,
        const double* ys1,
        const double* ys2,
        double yref,
        std::size_t count,
        const UiPlotSpec& spec) override;
    void plot_inf_lines(
        std::string_view label,
        const double* coords,
        std::size_t count,
        bool horizontal,
        const UiPlotSpec& spec) override;
    void plot_heatmap(
        std::string_view label,
        const double* values,
        int rows,
        int cols,
        const UiHeatmapOptions& opts) override;
    UiSourceMarkPick plot_heatmap_source(
        std::string_view label,
        const UiSourceImageRequest& req,
        const UiHeatmapOptions& opts) override;
    bool plot_hovered() override;
    std::pair<double, double> plot_mouse_pos() override;
    std::tuple<bool, double, double> plot_clicked(int mouse_button) override;
    std::tuple<bool, double, double> plot_double_clicked(int mouse_button) override;
    std::pair<double, bool> plot_drag_line_x(int id, double x, const UiPlotDragOptions& opts) override;
    std::pair<double, bool> plot_drag_line_y(int id, double y, const UiPlotDragOptions& opts) override;
    std::tuple<double, double, bool> plot_drag_point(
        int id,
        double x,
        double y,
        const UiPlotDragOptions& opts) override;
    std::tuple<double, double, double, double, bool> plot_drag_rect(
        int id,
        double x1,
        double y1,
        double x2,
        double y2,
        const UiPlotDragOptions& opts) override;
    std::pair<float, float> plot_to_pixels(double x, double y) override;
    std::pair<float, float> plot_to_local_pixels(double x, double y) override;
    std::pair<double, double> pixels_to_plot(float px, float py) override;
    std::pair<double, double> local_pixels_to_plot(float lx, float ly) override;
    void set_next_plot_suppress_pan(bool suppress) override;
    void set_next_plot_capture_active(bool active) override;
    UiPlotLimits plot_limits() override;
    void plot_draw_line(
        float x1,
        float y1,
        float x2,
        float y2,
        std::uint32_t color,
        float thickness) override;
    void plot_draw_rect(
        float x,
        float y,
        float w,
        float h,
        std::uint32_t color,
        float thickness) override;
    void plot_draw_rect_filled(
        float x,
        float y,
        float w,
        float h,
        std::uint32_t color) override;
    void plot_draw_circle(
        float cx,
        float cy,
        float r,
        std::uint32_t color,
        float thickness) override;
    void plot_draw_circle_filled(
        float cx,
        float cy,
        float r,
        std::uint32_t color) override;
    void plot_draw_text(
        float x,
        float y,
        std::string_view text,
        std::uint32_t color,
        bool mono) override;
    void plot_finish() override;

    UiCanvasInput canvas_begin(std::string_view id, float w, float h) override;
    std::string canvas_finish() override;
    void canvas_unwind() override;
    std::string canvas_hit() const override;
    UiCanvasRect canvas_reserve(std::string_view id, float w, float h) override;
    UiCanvasInput canvas_input() const override;
    UiCanvasLocalPointer canvas_local_pointer() const override;

    bool canvas_push_transform(std::string* error_out) override;
    bool canvas_pop_transform(std::string* error_out) override;
    void canvas_reset_transform() override;
    bool canvas_translate(float dx, float dy, std::string* error_out) override;
    bool canvas_rotate(float radians, std::string* error_out) override;
    bool canvas_scale(float sx, float sy, std::string* error_out) override;
    std::pair<float, float> canvas_to_local(float sx, float sy) const override;
    std::pair<float, float> canvas_to_screen(float lx, float ly) const override;
    std::pair<float, float> canvas_to_surface_pixels(float lx, float ly) const override;
    bool escape_pressed() const override;
    UiGesturePointer gesture_pointer() const override;
    void suppress_surface_navigation() override;
    void stage_scene_region_gesture(const UiRegionGesture& gesture) override;
    void set_next_scene_suppress_left_drag(bool suppress) override;

    void canvas_begin_path() override;
    bool canvas_move_to(float x, float y, std::string* error_out) override;
    bool canvas_line_to(float x, float y, std::string* error_out) override;
    bool canvas_quad_to(float cx, float cy, float x, float y, std::string* error_out) override;
    bool canvas_cubic_to(
        float c1x,
        float c1y,
        float c2x,
        float c2y,
        float x,
        float y,
        std::string* error_out) override;
    bool canvas_arc(
        float cx,
        float cy,
        float r,
        float a0,
        float a1,
        bool ccw,
        std::string* error_out) override;
    void canvas_close_path() override;
    bool canvas_fill(
        std::uint32_t color,
        const UiCanvasFillOptions& opts,
        std::string* error_out) override;
    bool canvas_stroke(
        std::uint32_t color,
        float thickness,
        const UiCanvasStrokeOptions& opts,
        std::string* error_out) override;

    void canvas_line(float x1, float y1, float x2, float y2, std::uint32_t color, float thickness) override;
    void canvas_rect(float x, float y, float w, float h, std::uint32_t color, float thickness) override;
    void canvas_rect_filled(float x, float y, float w, float h, std::uint32_t color) override;
    void canvas_circle(float cx, float cy, float r, std::uint32_t color, float thickness) override;
    void canvas_circle_filled(float cx, float cy, float r, std::uint32_t color) override;
    void canvas_polyline(const std::pair<float, float>* pts, std::size_t count, std::uint32_t color, bool closed, float thickness) override;
    void canvas_text(float x, float y, std::string_view text, std::uint32_t color, bool mono) override;

    bool canvas_polygon(
        const std::pair<float, float>* pts,
        std::size_t count,
        std::uint32_t color,
        const UiCanvasFillOptions& opts,
        std::string* error_out) override;
    bool canvas_polyline_ex(
        const std::pair<float, float>* pts,
        std::size_t count,
        std::uint32_t color,
        bool closed,
        float thickness,
        const UiCanvasStrokeOptions& opts,
        bool has_opts,
        std::string* error_out) override;
    bool canvas_line_ex(
        float x1,
        float y1,
        float x2,
        float y2,
        std::uint32_t color,
        float thickness,
        const UiCanvasStrokeOptions& opts,
        bool has_opts,
        std::string* error_out) override;
    bool canvas_bezier_cubic(
        float x0,
        float y0,
        float c1x,
        float c1y,
        float c2x,
        float c2y,
        float x3,
        float y3,
        std::uint32_t color,
        float thickness,
        const UiCanvasStrokeOptions& opts,
        std::string* error_out) override;
    bool canvas_bezier_quad(
        float x0,
        float y0,
        float cx,
        float cy,
        float x2,
        float y2,
        std::uint32_t color,
        float thickness,
        const UiCanvasStrokeOptions& opts,
        std::string* error_out) override;
    bool canvas_rect_ex(
        float x,
        float y,
        float w,
        float h,
        std::uint32_t color,
        float thickness,
        const UiCanvasStrokeOptions& opts,
        bool has_opts,
        std::string* error_out) override;
    bool canvas_rect_filled_ex(
        float x,
        float y,
        float w,
        float h,
        std::uint32_t color,
        const UiCanvasFillOptions& opts,
        bool has_opts,
        std::string* error_out) override;
    bool canvas_rounded_rect(
        float x,
        float y,
        float w,
        float h,
        float r,
        std::uint32_t color,
        float thickness,
        const UiCanvasStrokeOptions& opts,
        std::string* error_out) override;
    bool canvas_rounded_rect_filled(
        float x,
        float y,
        float w,
        float h,
        float r,
        std::uint32_t color,
        const UiCanvasFillOptions& opts,
        std::string* error_out) override;
    bool canvas_circle_ex(
        float cx,
        float cy,
        float r,
        std::uint32_t color,
        float thickness,
        const UiCanvasStrokeOptions& opts,
        bool has_opts,
        std::string* error_out) override;
    bool canvas_circle_filled_ex(
        float cx,
        float cy,
        float r,
        std::uint32_t color,
        const UiCanvasFillOptions& opts,
        bool has_opts,
        std::string* error_out) override;
    bool canvas_ellipse(
        float cx,
        float cy,
        float rx,
        float ry,
        std::uint32_t color,
        float thickness,
        const UiCanvasStrokeOptions& opts,
        std::string* error_out) override;
    bool canvas_ellipse_filled(
        float cx,
        float cy,
        float rx,
        float ry,
        std::uint32_t color,
        const UiCanvasFillOptions& opts,
        std::string* error_out) override;
    bool canvas_text_ex(
        float x,
        float y,
        std::string_view text,
        std::uint32_t color,
        const UiCanvasTextOptions& opts,
        bool has_table_opts,
        std::string* error_out) override;
    std::pair<float, float> canvas_text_size(
        std::string_view text,
        const UiCanvasTextOptions& opts) const override;
    void canvas_image(
        float x,
        float y,
        float w,
        float h,
        int img_w,
        int img_h,
        const std::uint32_t* rgba_pixels,
        bool border) override;
    void canvas_image_ex(
        float x,
        float y,
        float w,
        float h,
        int img_w,
        int img_h,
        const std::uint32_t* rgba_pixels,
        const UiImageOptions& opts) override;
    UiSourceMarkPick canvas_image_source(
        float x,
        float y,
        float w,
        float h,
        const UiSourceImageRequest& req) override;
    bool canvas_mark(
        float x,
        float y,
        float w,
        float h,
        const UiCanvasMarkOptions& opts,
        std::string* error_out) override;

    void set_key_space_view(const std::map<std::string, UiKeySpaceSnapshot>* spaces) override;
    std::shared_ptr<const caliper_pick::MaskSnapshot> key_mask_snapshot(std::string_view space) override;
    bool begin_key_mask_frame() override;
    bool defer_key_mask_commit = false;
    void commit_key_mask_frame();
    bool release_key_mask_frame();
    void finish_key_mask_frame(bool commit) override;
    std::uint64_t key_mask_readback_bytes() const override;
    UiSourceMarkPick consume_last_mark_pick() override;

    bool scene_begin(
        std::string_view id,
        float w,
        float h,
        const UiSceneOpts& opts) override;
    void scene_points(std::string_view id, const UiScenePoints& pts) override;
    void scene_lines(std::string_view id, const UiSceneLines& lines) override;
    void scene_points_source(std::string_view id, const UiSceneSourcePoints& pts) override;
    void scene_lines_source(std::string_view id, const UiSceneSourceLines& lines) override;
    UiCanvasRect scene_rect() const override;
    UiSceneInput scene_input() const override;
    std::pair<float, float> scene_world_to_pixels(double x, double y, double z) const override;
    std::tuple<double, double, double> scene_pixels_to_world(float px, float py, double z) const override;
    void scene_draw_line(
        float x1,
        float y1,
        float x2,
        float y2,
        std::uint32_t color,
        float thickness) override;
    void scene_draw_rect(
        float x,
        float y,
        float w,
        float h,
        std::uint32_t color,
        float thickness) override;
    void scene_draw_rect_filled(
        float x,
        float y,
        float w,
        float h,
        std::uint32_t color) override;
    void scene_draw_circle(
        float cx,
        float cy,
        float r,
        std::uint32_t color,
        float thickness) override;
    void scene_draw_circle_filled(
        float cx,
        float cy,
        float r,
        std::uint32_t color) override;
    void scene_draw_text(
        float x,
        float y,
        std::string_view text,
        std::uint32_t color,
        bool mono) override;
    void scene_pre_render(
        const std::vector<UiStateWrite>& state_writes,
        const std::optional<UiPickWrite>& pick_write,
        const std::vector<UiCursorWrite>& cursor_writes) override;
    void scene_pre_render_ex(
        const std::vector<UiStateWrite>& state_writes,
        const std::vector<UiPickWrite>& pick_writes,
        const std::vector<UiHoverWrite>& hover_writes,
        const std::vector<UiCursorWrite>& cursor_writes) override;
    UiSceneInput scene_finish() override;
    void scene_abort() override;

    static void abort_from_checkpoint(void* user);

    UiThemeTokens theme_tokens() const override;
    std::uint32_t theme_series_color(std::size_t index_1based) const override;
    bool theme_colormap(std::string_view name, double t, std::uint32_t* out_rgba) const override;

    // Shared helpers implemented in ui_imgui.cpp and ui_imgui_graphics.cpp
    void finish_open_canvas_for_imgui();
    void restore_plot_input_map();
    bool require_active_vector_surface(std::string* error_out) const;
    bool use_legacy_canvas_path(bool has_opts) const;
    TextOptions resolve_vector_text_options(const UiCanvasTextOptions& opts) const;
    VectorPointerScreen make_vector_pointer(ImVec2 rmin, const UiCanvasInput& inp) const;
    bool consume_vector_error(std::string* error_out);

    void before_item();
    void clear_last_field_item() { last_field_item_ = {}; }
    void record_last_item(const char* kind, const std::string& label);
    void record_rect_item(const char* kind, const std::string& label, ImVec2 rmin, ImVec2 rmax);
    void record_text_item(
        std::string_view text,
        float x0,
        float y0,
        float x1,
        float y1,
        ImVec2 clip_min,
        ImVec2 clip_max,
        int region_id,
        bool check_vertical_clip,
        bool allow_outside_viewport);
    void analyze_text_layout(
        std::vector<std::string>& clipped_out,
        std::vector<std::string>& overlap_out) const;
    UiCanvasInput capture_canvas_input_from_flags(
        ImVec2 rmin,
        ImVec2 rmax,
        bool hovered,
        bool active,
        bool activated,
        bool deactivated,
        bool owns_wheel_y,
        bool owns_wheel_x) const;
    UiCanvasInput capture_last_item_canvas_input(ImVec2 rmin, ImVec2 rmax) const;
    UiCanvasInput capture_plot_canvas_input(ImVec2 rmin, ImVec2 rmax) const;
    bool plot_is_hovered_zero_lag() const;
    void mark_highlight_colors(bool hovered, bool selected, ImU32* ring_out, ImU32* halo_out) const;
    void draw_key_highlight(ImDrawList* dl, std::string_view space, const UiPickKey& key,
                            bool just_hovered, bool just_clicked,
                            const std::function<void(bool, bool)>& emit) const;
    void query_key_highlight(
        std::string_view space,
        const UiPickKey& key,
        bool just_hovered,
        bool just_clicked,
        bool* hovered_out,
        bool* selected_out) const;
    void record_canvas_mark_hit_and_highlight(
        const std::optional<UiPickKey>& key,
        std::string_view key_space,
        bool auto_highlight,
        bool selectable,
        bool hit);
    void draw_image_rect_highlights(
        ImDrawList* dl,
        ImVec2 clip_min,
        ImVec2 clip_max,
        ImVec2 rmin,
        ImVec2 rmax,
        std::string_view space,
        const std::optional<UiPickKey>& single_key,
        int img_w,
        int img_h,
        bool auto_highlight,
        const std::optional<UiPickData>& just_hovered,
        const std::optional<UiPickData>& just_clicked) const;
    void draw_image_quad_highlights(
        ImDrawList* dl,
        ImVec2 clip_min,
        ImVec2 clip_max,
        ImVec2 p0,
        ImVec2 p1,
        ImVec2 p2,
        ImVec2 p3,
        std::string_view space,
        const std::optional<UiPickKey>& single_key,
        int img_w,
        int img_h,
        bool auto_highlight,
        const std::optional<UiPickData>& just_hovered,
        const std::optional<UiPickData>& just_clicked) const;
    ImDrawList* active_surface_draw_list() const;
    ImVec2 active_surface_clip_min() const;
    ImVec2 active_surface_clip_max() const;
    int active_surface_region_id() const;
    void draw_rgba_image(
        ImDrawList* dl,
        ImVec2 clip_min,
        ImVec2 clip_max,
        ImVec2 rmin,
        ImVec2 rmax,
        int img_w,
        int img_h,
        const std::uint32_t* rgba_pixels,
        bool border) const;
    bool resolve_source_texture_ref(
        std::string_view widget_key,
        const UiSourceImageRequest& req,
        ImTextureRef* out_ref,
        int* out_w,
        int* out_h) const;
    UiPickData build_source_texel_pick(
        const UiSourceImageRequest& req,
        std::string_view fallback_entity,
        int img_w,
        int img_h,
        int channels,
        int tx,
        int ty) const;
    void draw_source_texture_rect(
        ImDrawList* dl,
        ImVec2 clip_min,
        ImVec2 clip_max,
        ImVec2 rmin,
        ImVec2 rmax,
        ImTextureRef tex_ref,
        int img_w,
        int img_h,
        bool border) const;
    void draw_source_texture_quad(
        ImDrawList* dl,
        ImVec2 clip_min,
        ImVec2 clip_max,
        ImVec2 p0,
        ImVec2 p1,
        ImVec2 p2,
        ImVec2 p3,
        ImTextureRef tex_ref,
        int img_w,
        int img_h,
        bool border) const;

    struct FlowScope {
        bool is_row = false;
        int item_count = 0;
    };

    struct AreaChildEntry {
        ImGuiWindow* window = nullptr;
        double order = 0.0;
        std::size_t seq = 0;
    };

    struct AreaScope {
        ImGuiWindow* parent_window = nullptr;
        ImGuiWindow* child_window = nullptr;
        ImVec2 saved_cursor_pos{};
        ImVec2 saved_cursor_pos_prev_line{};
        ImVec2 saved_cursor_max_pos{};
        ImVec2 saved_ideal_max_pos{};
        ImVec2 saved_prev_line_size{};
        ImVec2 saved_curr_line_size{};
        bool saved_is_same_line = false;
        bool saved_is_set_pos = false;
        ImVec2 saved_panel_min{};
        ImVec2 saved_panel_max{};
        std::vector<FlowScope> saved_flow_stack;
        bool saved_manual_same_line_pending = false;
        ImVec2 area_min{};
        ImVec2 area_max{};
        double order = 0.0;
        std::size_t seq = 0;
        bool border = false;
        bool scroll = false;
        bool visible = false;
    };

    struct FieldRowMetrics {
        float total_w = 0.0f;
        float label_w = 0.0f;
        float label_gap = 0.0f;
        float control_w = 0.0f;
        float value_gap = 0.0f;
        float value_w = 0.0f;
        bool has_value = false;
    };

    struct LastFieldItemState {
        bool valid = false;
        bool active = false;
        bool hovered = false;
        bool hovered_allow_disabled = false;
        bool deactivated_after_edit = false;
    };

    struct FieldRowState {
        std::string label;
        std::string value_text;
        ImVec2 origin{0.0f, 0.0f};
        float row_h = 0.0f;
        FieldRowMetrics metrics{};
    };

    FieldRowMetrics compute_field_row_metrics(float total_w, bool has_value) const;
    float consume_field_row_width() const;
    void draw_field_label_column(ImVec2 origin, float label_w, float row_h, std::string_view vis_label);
    void draw_field_value_column(ImVec2 origin, float value_w, float row_h, std::string_view value_text);

    const UiLookColors& look_;
    ImFont* table_font_ = nullptr;
    bool control_chrome_ = false;
    // One entry for each open disabled block: whether it pushed the chrome's tokens, and so must pop them.
    std::vector<bool> disabled_tokens_;
    ImVec2 panel_min_;
    ImVec2 panel_max_;
    std::vector<UiWidgetRect>& widgets_;
    bool include_overlays_ = false;
    // The panel window that this backend draws into, and its draw data before the frame.
    ImGuiWindow* root_window_ = nullptr;
    std::size_t root_base_bytes_ = 0;
    // Cache the draw bytes of the current window between checks. The final walk also counts
    // draw bytes that a host call adds to a window it opens and closes.
    mutable std::map<const ImGuiWindow*, std::size_t> seen_draw_bytes_;
    mutable std::size_t draw_bytes_ = 0;
    std::size_t scene_staged_bytes_ = 0;
    std::size_t widget_bytes_ = 0;

    struct TableScope {
        bool pushed_style = false;
        bool booktabs = false;
        bool scroll_y = false;
        float row_height = 0.0f;
        int ncols = 0;
    };

    std::vector<FlowScope> flow_stack_;
    std::vector<FieldRowState> field_row_stack_;
    LastFieldItemState last_field_item_{};
    bool manual_same_line_pending_ = false;
    std::vector<TableScope> table_stack_;
    int open_table_depth_ = 0;

    enum class ActiveSurfaceKind {
        None,
        Canvas,
        Plot,
        Scene,
    };

    std::string active_plot_title_;
    bool plot_style_active_ = false;
    UiPlotAppearanceHistory* plot_appearance_history_ = nullptr;
    ImGuiID plot_body_id_ = 0;
    bool plot_no_inputs_ = false;
    bool plot_pushed_font_ = false;
    bool plot_pushed_colormap_ = false;
    int plot_pushed_colors_ = 0;
    int plot_pushed_vars_ = 0;
    bool plot_tool_active_ = false;
    const std::function<void()>* plot_overlay_hook_ = nullptr;
    std::optional<double> plot_explicit_x_span_;
    std::optional<double> plot_explicit_y_span_;
    std::size_t canvas_source_image_seq_ = 0;
    bool next_plot_suppress_pan_ = false;
    bool plot_pan_suppressed_ = false;
    bool next_plot_capture_active_ = false;
    bool plot_capture_active_ = false;
    bool plot_input_map_saved_ = false;
    ImPlotInputMap saved_plot_input_map_{};
    bool plot_has_pre_pan_limits_ = false;
    double plot_pre_pan_x_min_ = 0.0;
    double plot_pre_pan_x_max_ = 1.0;
    double plot_pre_pan_y_min_ = 0.0;
    double plot_pre_pan_y_max_ = 1.0;
    ImVec2 plot_rect_min_{0.0f, 0.0f};
    ImVec2 plot_rect_max_{0.0f, 0.0f};
    ImVec2 plot_clip_min_{0.0f, 0.0f};
    ImVec2 plot_clip_max_{0.0f, 0.0f};

    ActiveSurfaceKind active_surface_kind_ = ActiveSurfaceKind::None;
    bool has_canvas_ = false;
    bool canvas_legacy_mode_ = false;
    bool canvas_vector_finished_ = false;
    std::string canvas_saved_hit_;
    ImVec2 canvas_rect_min_{0.0f, 0.0f};
    ImVec2 canvas_rect_max_{0.0f, 0.0f};
    ImVec2 canvas_clip_min_{0.0f, 0.0f};
    ImVec2 canvas_clip_max_{0.0f, 0.0f};
    UiCanvasInput last_canvas_input_{};
    VectorSurface vector_surface_;

    std::string panel_id_;
    UiSceneProvider* scene_provider_ = nullptr;
    bool key_mask_frame_active_ = false;
    UiImageTexturePool* image_pool_ = nullptr;
    bool next_scene_suppress_left_drag_ = false;
    const std::map<std::string, UiKeySpaceSnapshot>* key_spaces_ = nullptr;
    UiSourceMarkPick last_mark_pick_;
    const std::function<bool(float, float, float, float)>* scene_delegate_hook_ = nullptr;
    bool scene_open_ = false;
    bool scene_delegated_ = false;
    bool scene_splitter_active_ = false;
    ImDrawList* scene_draw_list_ = nullptr;
    ImDrawListSplitter scene_splitter_{};
    ImVec2 scene_clip_min_{0.0f, 0.0f};
    ImVec2 scene_clip_max_{0.0f, 0.0f};
    ImVec2 scene_rect_min_{0.0f, 0.0f};
    UiCanvasRect scene_rect_{};
    UiSceneInput last_scene_input_{};
    double fallback_center_x_ = 0.0;
    double fallback_center_y_ = 0.0;
    double fallback_half_height_ = 1.25;
    bool fallback_y_down_ = false;

    std::vector<UiTextItem> text_items_;
    int next_region_id_ = 1;
    std::vector<int> window_region_stack_{0};
    int scroll_depth_ = 0;
    int table_scroll_depth_ = 0;
    int plot_region_id_ = 0;
    int canvas_region_id_ = 0;
    int scene_region_id_ = 0;

    std::vector<AreaScope> area_stack_;
    std::vector<std::pair<ImGuiWindow*, std::vector<AreaChildEntry>>> area_children_by_parent_;
    std::size_t next_area_seq_ = 0;
};

bool imgui_mouse_dragged_before_release(const ImGuiIO& io, int button);

}  // namespace caliper_ui
