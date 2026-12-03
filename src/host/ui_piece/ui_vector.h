#pragma once

#include <imgui.h>

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace caliper_ui {

namespace vector_limits {

inline constexpr std::size_t kVectorPrimitivesMax = 200000;
inline constexpr std::size_t kVectorPathPointsMax = 524288;
inline constexpr std::size_t kVectorSubpathsMax = 3072;
inline constexpr std::size_t kVectorTransformDepthMax = 16384;
inline constexpr std::size_t kVectorBatchTrianglesMax = 16384;

}  // namespace vector_limits

struct VectorLimits {
    std::size_t max_primitives = vector_limits::kVectorPrimitivesMax;
    std::size_t max_path_points = vector_limits::kVectorPathPointsMax;
    std::size_t max_subpaths = vector_limits::kVectorSubpathsMax;
    std::size_t max_transform_depth = vector_limits::kVectorTransformDepthMax;
};

struct VectorFrameUsage {
    std::size_t primitives = 0;
    std::size_t path_points = 0;
    std::size_t subpaths = 0;
    bool exceeded = false;
};

enum class FillRule {
    NonZero,
    EvenOdd,
};

enum class LineJoin {
    Miter,
    Round,
    Bevel,
};

enum class LineCap {
    Butt,
    Round,
    Square,
};

// 2-D affine matrix mapping local (x, y) to screen (a*x + c*y + tx, b*x + d*y + ty).
struct Affine2D {
    float a = 1.0f;
    float b = 0.0f;
    float c = 0.0f;
    float d = 1.0f;
    float tx = 0.0f;
    float ty = 0.0f;

    static Affine2D identity();
    static Affine2D translation(float dx, float dy);
    static Affine2D rotation(float radians);
    static Affine2D scaling(float sx, float sy);

    Affine2D multiply(const Affine2D& rhs) const;
    ImVec2 apply(float lx, float ly) const;
    float determinant() const;
    bool invert(Affine2D* out) const;
    ImVec2 apply_inverse(float sx, float sy) const;
    float scale_metric() const;
};

struct VectorPointerScreen {
    bool hovered = false;
    bool active = false;
    ImVec2 screen_pos{0.0f, 0.0f};
    ImVec2 screen_delta{0.0f, 0.0f};
    ImVec2 screen_press_origin{0.0f, 0.0f};
    bool down = false;
    bool pressed = false;
    bool released = false;
    bool clicked = false;
    bool double_clicked = false;
    bool hit_enabled = true;
};

struct VectorLocalPointer {
    float x = 0.0f;
    float y = 0.0f;
    float dx = 0.0f;
    float dy = 0.0f;
    float origin_x = 0.0f;
    float origin_y = 0.0f;
    float drag_x = 0.0f;
    float drag_y = 0.0f;
    bool hovered = false;
    bool active = false;
    bool down = false;
    bool pressed = false;
    bool dragging = false;
    bool released = false;
    bool clicked = false;
    bool double_clicked = false;
};

struct FillOptions {
    FillRule rule = FillRule::NonZero;
    std::string id;
    bool anti_aliased = true;
    float hit_padding = 0.0f;
    bool test_hit = false;
};

struct StrokeOptions {
    LineJoin join = LineJoin::Miter;
    LineCap cap = LineCap::Butt;
    float miter_limit = 4.0f;
    bool screen_space_width = false;
    std::string id;
    bool anti_aliased = true;
    float hit_padding = 0.0f;
    bool test_hit = false;
};

struct TextOptions {
    ImFont* font = nullptr;
    float font_size = 0.0f;
    float align_x = 0.0f;
    float align_y = 0.0f;
    std::string id;
    bool test_hit = false;
};

struct VectorCheckpoint {
    bool active = false;
    bool clip_pushed = false;
    int clip_stack_base = 0;
    ImVec2 clip_min{0.0f, 0.0f};
    ImVec2 clip_max{0.0f, 0.0f};
    ImVec2 origin{0.0f, 0.0f};
    VectorPointerScreen pointer{};
    bool pointer_inside_clip = false;

    std::size_t transform_depth = 0;
    Affine2D root_transform{};
    Affine2D current_transform{};
    std::vector<Affine2D> transform_stack;

    std::size_t subpath_count = 0;
    std::size_t tail_subpath_points = 0;
    bool tail_subpath_closed = false;
    std::size_t total_path_points = 0;

    std::string live_hit_id;
    std::size_t primitives = 0;
    std::size_t vertices_emitted = 0;
    std::size_t triangles_emitted = 0;
    std::string last_error;

    // ImDrawList cursor snapshot (valid when draw_list != nullptr).
    ImDrawList* draw_list = nullptr;
    int vtx_buffer_size = 0;
    int idx_buffer_size = 0;
    int cmd_buffer_size = 0;
    unsigned int tail_cmd_elem_count = 0;
    ImDrawCmd tail_cmd{};
    unsigned int vtx_current_idx = 0;
    int vtx_write_offset = -1;
    int idx_write_offset = -1;
    ImDrawCmdHeader cmd_header{};
    int clip_rect_stack_size = 0;
    int texture_stack_size = 0;

private:
    friend class VectorSurface;
    struct SavedSubpath {
        std::vector<ImVec2> points;
        bool closed = false;
    };
    std::vector<SavedSubpath> saved_subpaths_;
};

// Immediate-mode 2-D vector surface emitting anti-aliased triangles and glyph quads
// into an ImDrawList (or counting triangles headlessly when dl == nullptr).
class VectorSurface {
public:
    VectorSurface() = default;
    ~VectorSurface();

    VectorSurface(const VectorSurface&) = delete;
    VectorSurface& operator=(const VectorSurface&) = delete;

    // Lifecycle
    void begin(
        ImDrawList* dl,
        ImVec2 clip_min,
        ImVec2 clip_max,
        ImVec2 origin,
        const VectorPointerScreen& pointer);
    void flush();
    std::string finish();
    void unwind();
    VectorCheckpoint checkpoint() const;
    void rewind_to(const VectorCheckpoint& cp);
    bool active() const { return active_; }
    void set_frame_usage(VectorFrameUsage* usage) { frame_usage_ = usage; }

    // Transform stack
    bool push_transform();
    bool pop_transform();
    void reset_transform();
    void translate(float dx, float dy);
    void rotate(float radians);
    void scale(float sx, float sy);

    ImVec2 to_screen(float lx, float ly) const;
    ImVec2 to_local(float sx, float sy) const;
    VectorLocalPointer local_pointer() const;

    const Affine2D& current_transform() const { return current_transform_; }
    std::size_t transform_depth() const { return transform_stack_.size(); }

    // Path builder (coordinates in local space, transformed on emission into path)
    void begin_path();
    bool move_to(float x, float y);
    bool line_to(float x, float y);
    bool quad_to(float cx, float cy, float x, float y);
    bool cubic_to(float c1x, float c1y, float c2x, float c2y, float x, float y);
    bool arc_to(float cx, float cy, float radius, float a0, float a1, bool ccw = false);
    bool close_path();

    std::size_t path_subpath_count() const { return subpaths_.size(); }
    std::size_t path_point_count() const { return total_path_points_; }

    // Path fill and stroke (path is preserved so fill followed by stroke reuses it)
    bool fill(std::uint32_t rgba8, const FillOptions& opts = {});
    bool stroke(std::uint32_t rgba8, float width, const StrokeOptions& opts = {});

    // Convenience shapes
    bool polygon_filled(
        const ImVec2* pts,
        std::size_t count,
        std::uint32_t rgba8,
        const FillOptions& opts = {});
    bool polygon_filled(
        const std::vector<ImVec2>& pts,
        std::uint32_t rgba8,
        const FillOptions& opts = {});
    bool polyline_stroked(
        const ImVec2* pts,
        std::size_t count,
        bool closed,
        std::uint32_t rgba8,
        float width,
        const StrokeOptions& opts = {});
    bool polyline_stroked(
        const std::vector<ImVec2>& pts,
        bool closed,
        std::uint32_t rgba8,
        float width,
        const StrokeOptions& opts = {});

    bool rect_filled(
        float x,
        float y,
        float w,
        float h,
        std::uint32_t rgba8,
        const FillOptions& opts = {});
    bool rect_stroked(
        float x,
        float y,
        float w,
        float h,
        std::uint32_t rgba8,
        float width,
        const StrokeOptions& opts = {});
    bool rounded_rect_filled(
        float x,
        float y,
        float w,
        float h,
        float radius,
        std::uint32_t rgba8,
        const FillOptions& opts = {});
    bool rounded_rect_stroked(
        float x,
        float y,
        float w,
        float h,
        float radius,
        std::uint32_t rgba8,
        float width,
        const StrokeOptions& opts = {});
    bool circle_filled(
        float cx,
        float cy,
        float radius,
        std::uint32_t rgba8,
        const FillOptions& opts = {});
    bool circle_stroked(
        float cx,
        float cy,
        float radius,
        std::uint32_t rgba8,
        float width,
        const StrokeOptions& opts = {});
    bool ellipse_filled(
        float cx,
        float cy,
        float rx,
        float ry,
        std::uint32_t rgba8,
        const FillOptions& opts = {});
    bool ellipse_stroked(
        float cx,
        float cy,
        float rx,
        float ry,
        std::uint32_t rgba8,
        float width,
        const StrokeOptions& opts = {});
    bool line(
        float x1,
        float y1,
        float x2,
        float y2,
        std::uint32_t rgba8,
        float width,
        const StrokeOptions& opts = {});
    bool bezier_cubic(
        float x0,
        float y0,
        float c1x,
        float c1y,
        float c2x,
        float c2y,
        float x3,
        float y3,
        std::uint32_t rgba8,
        float width,
        const StrokeOptions& opts = {});
    bool bezier_quad(
        float x0,
        float y0,
        float cx,
        float cy,
        float x2,
        float y2,
        std::uint32_t rgba8,
        float width,
        const StrokeOptions& opts = {});

    // Text placed anywhere with active transform and alignment
    ImVec2 measure_text(std::string_view text, const TextOptions& opts = {}) const;
    bool draw_text(
        float x,
        float y,
        std::string_view text,
        std::uint32_t rgba8,
        const TextOptions& opts = {});

    // Overlay a highlight ring and halo without a hit ID. Each stroke consumes one vector primitive.
    void emit_highlight_last(
        std::uint32_t ring_rgba8,
        std::uint32_t halo_rgba8,
        float ring_width = 2.0f,
        float halo_width = 6.0f);

    ImDrawList* draw_list() const { return dl_; }

    // Per-frame telemetry and error reporting
    void set_limits(const VectorLimits& limits) { limits_ = limits; }
    const VectorLimits& limits() const { return limits_; }
    const std::string& live_hit_id() const { return live_hit_id_; }
    bool pointer_inside_clip() const { return pointer_inside_clip_; }
    std::size_t primitives_emitted() const { return primitives_; }
    std::size_t peak_path_points() const { return peak_path_points_; }
    std::size_t peak_subpaths() const { return peak_subpaths_; }
    std::size_t peak_transform_depth() const { return peak_transform_depth_; }
    std::size_t vertices_emitted() const { return vertices_emitted_; }
    std::size_t triangles_emitted() const { return triangles_emitted_; }
    bool has_error() const { return !last_error_.empty(); }
    const std::string& last_error() const { return last_error_; }
    void clear_error() { last_error_.clear(); }

private:
    struct Subpath {
        std::vector<ImVec2> points;
        bool closed = false;
    };

    bool consume_primitive();
    bool start_subpath(std::vector<Subpath>& target, std::size_t& point_counter, ImVec2 sp);
    bool append_point(std::vector<Subpath>& target, std::size_t& point_counter, ImVec2 sp);
    bool flatten_quad_into(
        std::vector<Subpath>& target,
        std::size_t& point_counter,
        ImVec2 p0,
        ImVec2 p1,
        ImVec2 p2,
        int depth);
    bool flatten_cubic_into(
        std::vector<Subpath>& target,
        std::size_t& point_counter,
        ImVec2 p0,
        ImVec2 p1,
        ImVec2 p2,
        ImVec2 p3,
        int depth);
    bool append_arc_into(
        std::vector<Subpath>& target,
        std::size_t& point_counter,
        float cx,
        float cy,
        float radius,
        float a0,
        float a1,
        bool ccw,
        bool connect_to_existing);

    bool emit_fill(
        const std::vector<Subpath>& paths,
        std::uint32_t rgba8,
        const FillOptions& opts);
    bool emit_stroke(
        const std::vector<Subpath>& paths,
        std::uint32_t rgba8,
        float width,
        const StrokeOptions& opts);
    void emit_stroke_geometry(
        const std::vector<Subpath>& paths,
        ImU32 draw_col,
        float geom_width,
        const StrokeOptions& opts,
        bool force_close_polys);

    bool hit_test_fill(
        const std::vector<Subpath>& paths,
        const FillOptions& opts) const;
    bool hit_test_stroke(
        const std::vector<Subpath>& paths,
        float geom_width,
        const StrokeOptions& opts) const;

    ImVec2 white_uv() const;
    float fringe_scale() const;
    void resolve_font(const TextOptions& opts, ImFont** out_font, float* out_size) const;

    void flush_batch();
    void push_tri(
        ImVec2 p0,
        ImU32 c0,
        ImVec2 p1,
        ImU32 c1,
        ImVec2 p2,
        ImU32 c2,
        ImVec2 uv);
    void push_quad(
        ImVec2 p0,
        ImU32 c0,
        ImVec2 p1,
        ImU32 c1,
        ImVec2 p2,
        ImU32 c2,
        ImVec2 p3,
        ImU32 c3,
        ImVec2 uv);
    void push_textured_quad(
        ImVec2 p0,
        ImVec2 uv0,
        ImVec2 p1,
        ImVec2 uv1,
        ImVec2 p2,
        ImVec2 uv2,
        ImVec2 p3,
        ImVec2 uv3,
        ImU32 col);

    struct DrawListSnapshot {
        bool valid = false;
        int vtx_buffer_size = 0;
        int idx_buffer_size = 0;
        int cmd_buffer_size = 0;
        unsigned int tail_cmd_elem_count = 0;
        ImDrawCmd tail_cmd{};
        unsigned int vtx_current_idx = 0;
        int vtx_write_offset = -1;
        int idx_write_offset = -1;
        ImDrawCmdHeader cmd_header{};
        int clip_rect_stack_size = 0;
        int texture_stack_size = 0;
    };

    ImDrawList* dl_ = nullptr;
    bool active_ = false;
    bool clip_pushed_ = false;
    int clip_stack_base_ = 0;
    DrawListSnapshot entry_dl_snapshot_{};
    ImVec2 clip_min_{0.0f, 0.0f};
    ImVec2 clip_max_{0.0f, 0.0f};
    ImVec2 origin_{0.0f, 0.0f};

    VectorPointerScreen pointer_{};
    bool pointer_inside_clip_ = false;
    std::string live_hit_id_;

    Affine2D root_transform_{};
    Affine2D current_transform_{};
    std::vector<Affine2D> transform_stack_;

    std::vector<Subpath> subpaths_;
    std::size_t total_path_points_ = 0;

    std::vector<Subpath> scratch_subpaths_;
    std::vector<ImDrawVert> batch_verts_;
    std::vector<std::uint16_t> batch_indices_;

    VectorLimits limits_{};
    VectorFrameUsage* frame_usage_ = nullptr;
    bool consume_frame(std::size_t& used, std::size_t limit, const char* label);

    enum class LastEmitSource : std::uint8_t { None, Subpaths, Scratch, TextBox };
    LastEmitSource last_emit_source_ = LastEmitSource::None;
    bool last_emit_was_fill_ = false;
    ImVec2 last_text_quad_[4] = {};

    std::size_t primitives_ = 0;
    std::size_t peak_path_points_ = 0;
    std::size_t peak_subpaths_ = 0;
    std::size_t peak_transform_depth_ = 0;
    std::size_t vertices_emitted_ = 0;
    std::size_t triangles_emitted_ = 0;
    std::string last_error_;
};

}  // namespace caliper_ui
