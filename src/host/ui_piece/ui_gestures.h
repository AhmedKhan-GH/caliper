#pragma once

#include "ui_piece/ui_limits.h"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace caliper_ui {

enum class UiCoordSpace {
    Pixels,
    Plot,
    World,
};

struct UiMarkKey {
    bool is_string = false;
    double number = 0.0;
    std::string text;

    static UiMarkKey from_number(double v) {
        UiMarkKey k;
        k.is_string = false;
        k.number = (v == 0.0) ? 0.0 : v;  // canonicalize -0.0 -> +0.0
        return k;
    }

    static UiMarkKey from_string(std::string s) {
        UiMarkKey k;
        k.is_string = true;
        k.text = std::move(s);
        return k;
    }

    bool operator==(const UiMarkKey& o) const {
        if (is_string != o.is_string)
            return false;
        return is_string ? (text == o.text) : (number == o.number);
    }

    bool operator!=(const UiMarkKey& o) const {
        return !(*this == o);
    }
};

struct UiRegisteredMark {
    UiMarkKey key;
    float px = 0.0f;          // surface-local logical pixels
    float py = 0.0f;
    std::string key_space;
};

struct UiGesturePointer {
    bool valid = false;
    bool hovered = false;
    bool surface_active = false;
    float local_x = 0.0f;     // surface-local logical pixels
    float local_y = 0.0f;
    float screen_x = 0.0f;    // screen logical pixels (matching canvas_to_screen / canvas_to_local)
    float screen_y = 0.0f;
    float surface_w = 0.0f;
    float surface_h = 0.0f;
    bool left_down = false;
    bool left_pressed = false;
    bool left_released = false;
    bool right_down = false;
    bool right_pressed = false;
    bool right_released = false;
    bool escape_pressed = false;
};

enum class UiDragAxis {
    None,
    X,
    Y,
};

struct UiDragOptions {
    bool right_button = false;
    std::optional<UiCoordSpace> space;
    double z = 0.0;
    UiDragAxis axis = UiDragAxis::None;
    std::vector<std::pair<double, double>> path;
    std::optional<double> min_x;
    std::optional<double> max_x;
    std::optional<double> min_y;
    std::optional<double> max_y;
    std::optional<double> snap_x;
    std::optional<double> snap_y;
    std::vector<double> snap_values;
    std::optional<double> radius;  // fallback pixel hit radius around projected (x, y)
};

struct UiDragState {
    bool active = false;
    bool started = false;
    bool changed = false;
    bool released = false;
    bool cancelled = false;
    bool hovered = false;
    double dx = 0.0;
    double dy = 0.0;
    std::optional<double> t;
};

struct UiDragResult {
    double x = 0.0;
    double y = 0.0;
    UiDragState state;
    bool suppress_navigation = false;
};

enum class UiRegionGestureKind {
    None,
    Brush,
    Lasso,
    Clear,
};

// Published to UiSceneProvider whenever canvas.brush or canvas.lasso is active,
// released, cleared, or cancelled inside a scene.begin scope so GPU compute
// selection passes can test GPU marks against the exact gesture shape.
struct UiRegionGesture {
    UiRegionGestureKind kind = UiRegionGestureKind::None;
    std::string id;
    float x0 = 0.0f;
    float y0 = 0.0f;
    float x1 = 0.0f;
    float y1 = 0.0f;
    std::vector<std::pair<float, float>> vertices;  // viewport-local pixels (Lasso)
    bool active = false;
    bool released = false;
    bool cancelled = false;
    std::optional<std::string> space;               // optional logical key space
    std::uint64_t seq = 0;
};

struct UiRegionBounds {
    double x0 = 0.0;
    double y0 = 0.0;
    double x1 = 0.0;
    double y1 = 0.0;
};

struct UiRegionOptions {
    std::optional<UiCoordSpace> space;
    double z = 0.0;
    std::optional<std::string> key_space;
    bool draw = true;
    bool clear_on_click = true;
    bool has_explicit_marks = false;
    std::vector<UiRegisteredMark> explicit_marks;  // already projected to surface-local pixels
};

struct UiRegionGestureState {
    bool active = false;
    bool started = false;
    bool changed = false;
    bool released = false;
    bool cancelled = false;
    bool cleared = false;
    bool has_selection = false;
    float x0 = 0.0f;
    float y0 = 0.0f;
    float x1 = 0.0f;
    float y1 = 0.0f;
    std::optional<UiRegionBounds> plot_bounds;
    bool is_lasso = false;
    std::vector<std::pair<float, float>> points;
};

struct UiRegionResult {
    std::size_t lasso_vertices_attempted = 0;
    std::vector<UiMarkKey> keys;
    UiRegionGestureState state;
    bool suppress_navigation = false;
    std::optional<UiRegionGesture> scene_gesture;
};

// Pure geometry utilities exposed for unit testing and shared C++ gesture math.
bool gesture_point_in_polygon_even_odd(
    float px,
    float py,
    const std::vector<std::pair<float, float>>& poly);

bool gesture_project_onto_polyline(
    double x,
    double y,
    const std::vector<std::pair<double, double>>& path,
    double* out_x,
    double* out_y,
    double* out_t);

bool gesture_eval_polyline_at_t(
    const std::vector<std::pair<double, double>>& path,
    double t,
    double* out_x,
    double* out_y);

double gesture_snap_to_values(
    double v,
    const std::vector<double>& values,
    std::optional<double> min_v,
    std::optional<double> max_v);

// Host-owned persistent gesture state for one UI piece VM across frames.
// Works identically across native (Metal/Vulkan/offscreen) and WebAssembly.
class UiGestureStore {
public:
    UiGestureStore() = default;

    void reset();
    void begin_frame();
    void end_frame();
    void cancel_active_capture();

    void begin_scope(std::string_view scope_key);
    void end_scope(std::string_view scope_key);

    void add_mark(std::string_view scope_key, UiRegisteredMark mark);

    // Returns true when this scope owns left-drag on the upcoming frame
    // (active gesture, prior-frame region gesture, or prior-frame hovered handle)
    // so ImPlot panning or SceneView left-drag orbit/pan can be suppressed.
    bool scope_suppresses_navigation(std::string_view scope_key) const;

    // Returns true when an interactive drag, brush, or lasso gesture is actively
    // capturing pointer input inside this scope.
    bool scope_has_active_capture(std::string_view scope_key) const;

    // Returns true when any drag, brush, or lasso gesture currently holds capture.
    bool has_active_capture() const { return capture_kind_ != CaptureKind::None; }

    // Evaluates one frame of canvas.drag(id, x, y, opts).
    // `ptr_space_x, ptr_space_y` is the pointer mapped into `opts.space`;
    // `handle_screen_x, handle_screen_y` is the handle `(x, y)` projected to screen pixels;
    // `id_hit` is true when canvas.hit() (or valid previous-frame hit) equals `id`.
    // `on_capture` (optional) runs right when capture begins so the caller can suppress
    // surface navigation and refresh `ptr_space_x, ptr_space_y` if needed.
    UiDragResult step_drag(
        std::string_view scope_key,
        std::string_view id,
        double x,
        double y,
        const UiDragOptions& opts,
        const UiGesturePointer& ptr,
        double ptr_space_x,
        double ptr_space_y,
        float handle_screen_x,
        float handle_screen_y,
        bool id_hit,
        const std::function<void(double* refresh_ptr_x, double* refresh_ptr_y)>& on_capture = {});

    UiRegionResult step_brush(
        std::string_view scope_key,
        std::string_view id,
        const UiRegionOptions& opts,
        const UiGesturePointer& ptr,
        bool is_scene_scope);

    UiRegionResult step_lasso(
        std::string_view scope_key,
        std::string_view id,
        const UiRegionOptions& opts,
        const UiGesturePointer& ptr,
        bool is_scene_scope);

private:
    enum class CaptureKind {
        None,
        Drag,
        Brush,
        Lasso,
    };

    struct GestureKey {
        std::string scope;
        std::string id;
        bool operator<(const GestureKey& o) const {
            if (scope != o.scope) return scope < o.scope;
            return id < o.id;
        }
    };

    struct ActiveDragState {
        bool right_button = false;
        std::string scope;
        std::string id;
        double origin_x = 0.0;
        double origin_y = 0.0;
        double grab_offset_x = 0.0;
        double grab_offset_y = 0.0;
        double last_x = 0.0;
        double last_y = 0.0;
        std::optional<double> last_t;
        std::uint64_t touched_frame = 0;
    };

    struct BrushEntry {
        bool active = false;
        bool has_selection = false;
        float anchor_x = 0.0f;
        float anchor_y = 0.0f;
        float cur_x = 0.0f;
        float cur_y = 0.0f;
        float x0 = 0.0f;
        float y0 = 0.0f;
        float x1 = 0.0f;
        float y1 = 0.0f;
        bool prev_has_selection = false;
        float prev_x0 = 0.0f;
        float prev_y0 = 0.0f;
        float prev_x1 = 0.0f;
        float prev_y1 = 0.0f;
        std::vector<UiMarkKey> last_keys;
        std::uint64_t touched_frame = 0;
    };

    struct LassoEntry {
        bool active = false;
        bool has_selection = false;
        float anchor_x = 0.0f;
        float anchor_y = 0.0f;
        std::vector<std::pair<float, float>> vertices;
        float x0 = 0.0f;
        float y0 = 0.0f;
        float x1 = 0.0f;
        float y1 = 0.0f;
        bool prev_has_selection = false;
        std::vector<std::pair<float, float>> prev_vertices;
        float prev_x0 = 0.0f;
        float prev_y0 = 0.0f;
        float prev_x1 = 0.0f;
        float prev_y1 = 0.0f;
        std::vector<UiMarkKey> last_keys;
        std::uint64_t touched_frame = 0;
    };

    const std::vector<UiRegisteredMark>& resolve_marks_for_region(
        std::string_view scope_key,
        const UiRegionOptions& opts) const;

    void apply_drag_constraints(
        double raw_x,
        double raw_y,
        double origin_x,
        double origin_y,
        const UiDragOptions& opts,
        double* out_x,
        double* out_y,
        std::optional<double>* out_t) const;

    std::uint64_t frame_seq_ = 0;
    std::uint64_t gesture_seq_ = 0;

    CaptureKind capture_kind_ = CaptureKind::None;
    std::string capture_scope_;
    std::string capture_id_;
    std::uint64_t capture_touched_frame_ = 0;

    ActiveDragState active_drag_;
    std::map<GestureKey, BrushEntry> brushes_;
    std::map<GestureKey, LassoEntry> lassos_;

    std::map<std::string, std::vector<UiRegisteredMark>> current_marks_;
    std::map<std::string, std::vector<UiRegisteredMark>> prev_marks_;
    std::set<std::string> scopes_with_region_cur_;
    std::set<std::string> scopes_with_region_prev_;
    std::set<std::string> scopes_with_hovered_drag_cur_;
    std::set<std::string> scopes_with_hovered_drag_prev_;
};

}  // namespace caliper_ui
