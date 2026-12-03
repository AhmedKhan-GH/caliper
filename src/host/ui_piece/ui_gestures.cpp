#include "ui_piece/ui_gestures.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <unordered_set>

namespace caliper_ui {
namespace {

constexpr float kClickSlopPx = 3.0f;
constexpr float kLassoDecimatePx = 2.0f;
constexpr float kLassoDecimateSq = kLassoDecimatePx * kLassoDecimatePx;
constexpr double kBoundaryEpsSq = 1e-10;
constexpr double kDeltaEps = 1e-12;

struct MarkKeyHash {
    std::size_t operator()(const UiMarkKey& k) const noexcept {
        if (k.is_string) {
            return std::hash<std::string>{}(k.text) ^ static_cast<std::size_t>(0x9e3779b97f4a7c15ull);
        }
        std::uint64_t bits = 0;
        const double canon = (k.number == 0.0) ? 0.0 : k.number;
        static_assert(sizeof(bits) == sizeof(canon));
        std::memcpy(&bits, &canon, sizeof(bits));
        return std::hash<std::uint64_t>{}(bits);
    }
};

double point_segment_dist_sq(double px, double py, double ax, double ay, double bx, double by) {
    const double vx = bx - ax;
    const double vy = by - ay;
    const double len_sq = vx * vx + vy * vy;
    if (len_sq <= 1e-24) {
        const double dx = px - ax;
        const double dy = py - ay;
        return dx * dx + dy * dy;
    }
    double u = ((px - ax) * vx + (py - ay) * vy) / len_sq;
    u = std::max(0.0, std::min(1.0, u));
    const double qx = ax + u * vx;
    const double qy = ay + u * vy;
    const double dx = px - qx;
    const double dy = py - qy;
    return dx * dx + dy * dy;
}

std::pair<float, float> clamp_to_surface(float x, float y, const UiGesturePointer& ptr) {
    if (ptr.surface_w > 0.0f && ptr.surface_h > 0.0f) {
        x = std::clamp(x, 0.0f, ptr.surface_w);
        y = std::clamp(y, 0.0f, ptr.surface_h);
    }
    return {x, y};
}

void compute_polygon_bounds(
    const std::vector<std::pair<float, float>>& pts,
    float* x0,
    float* y0,
    float* x1,
    float* y1) {
    if (pts.empty()) {
        *x0 = *y0 = *x1 = *y1 = 0.0f;
        return;
    }
    float lo_x = pts[0].first;
    float hi_x = pts[0].first;
    float lo_y = pts[0].second;
    float hi_y = pts[0].second;
    for (std::size_t i = 1; i < pts.size(); ++i) {
        lo_x = std::min(lo_x, pts[i].first);
        hi_x = std::max(hi_x, pts[i].first);
        lo_y = std::min(lo_y, pts[i].second);
        hi_y = std::max(hi_y, pts[i].second);
    }
    *x0 = lo_x;
    *y0 = lo_y;
    *x1 = hi_x;
    *y1 = hi_y;
}

std::vector<UiMarkKey> collect_marks_in_rect(
    const std::vector<UiRegisteredMark>& marks,
    const std::optional<std::string>& key_space_filter,
    float x0,
    float y0,
    float x1,
    float y1) {
    std::vector<UiMarkKey> out;
    if (marks.empty())
        return out;
    std::unordered_set<UiMarkKey, MarkKeyHash> seen;
    seen.reserve(std::min<std::size_t>(marks.size(), 256));
    for (const UiRegisteredMark& m : marks) {
        if (key_space_filter.has_value() && !key_space_filter->empty() && m.key_space != *key_space_filter)
            continue;
        if (m.px >= x0 && m.px <= x1 && m.py >= y0 && m.py <= y1) {
            if (seen.insert(m.key).second)
                out.push_back(m.key);
        }
    }
    return out;
}

std::vector<UiMarkKey> collect_marks_in_polygon(
    const std::vector<UiRegisteredMark>& marks,
    const std::optional<std::string>& key_space_filter,
    const std::vector<std::pair<float, float>>& poly,
    float x0,
    float y0,
    float x1,
    float y1) {
    std::vector<UiMarkKey> out;
    if (marks.empty() || poly.size() < 3)
        return out;
    std::unordered_set<UiMarkKey, MarkKeyHash> seen;
    seen.reserve(std::min<std::size_t>(marks.size(), 256));
    for (const UiRegisteredMark& m : marks) {
        if (key_space_filter.has_value() && !key_space_filter->empty() && m.key_space != *key_space_filter)
            continue;
        if (m.px < x0 - 1e-4f || m.px > x1 + 1e-4f || m.py < y0 - 1e-4f || m.py > y1 + 1e-4f)
            continue;
        if (gesture_point_in_polygon_even_odd(m.px, m.py, poly)) {
            if (seen.insert(m.key).second)
                out.push_back(m.key);
        }
    }
    return out;
}

double clamp_opt(double v, std::optional<double> lo, std::optional<double> hi) {
    if (lo.has_value() && hi.has_value()) {
        const double a = std::min(*lo, *hi);
        const double b = std::max(*lo, *hi);
        return std::clamp(v, a, b);
    }
    if (lo.has_value() && v < *lo)
        return *lo;
    if (hi.has_value() && v > *hi)
        return *hi;
    return v;
}

void normalize_bounds(std::optional<double>& lo, std::optional<double>& hi) {
    if (lo.has_value() && hi.has_value() && *lo > *hi)
        std::swap(*lo, *hi);
}

bool in_opt_bounds(double v, std::optional<double> lo, std::optional<double> hi) {
    if (lo.has_value() && v < *lo)
        return false;
    if (hi.has_value() && v > *hi)
        return false;
    return true;
}

bool clip_segment_axis(
    double a,
    double v,
    std::optional<double> lo,
    std::optional<double> hi,
    double* u_lo,
    double* u_hi) {
    if (std::fabs(v) <= 1e-18) {
        if (lo.has_value() && a < *lo)
            return false;
        if (hi.has_value() && a > *hi)
            return false;
        return true;
    }
    if (lo.has_value()) {
        const double ub = (*lo - a) / v;
        if (v > 0.0)
            *u_lo = std::max(*u_lo, ub);
        else
            *u_hi = std::min(*u_hi, ub);
    }
    if (hi.has_value()) {
        const double ub = (*hi - a) / v;
        if (v > 0.0)
            *u_hi = std::min(*u_hi, ub);
        else
            *u_lo = std::max(*u_lo, ub);
    }
    return true;
}

bool project_onto_polyline_bounded(
    double x,
    double y,
    const std::vector<std::pair<double, double>>& path,
    std::optional<double> min_x,
    std::optional<double> max_x,
    std::optional<double> min_y,
    std::optional<double> max_y,
    double* out_x,
    double* out_y,
    double* out_t) {
    if (path.size() < 2)
        return false;

    normalize_bounds(min_x, max_x);
    normalize_bounds(min_y, max_y);

    std::vector<double> cum(path.size(), 0.0);
    for (std::size_t i = 1; i < path.size(); ++i) {
        const double dx = path[i].first - path[i - 1].first;
        const double dy = path[i].second - path[i - 1].second;
        cum[i] = cum[i - 1] + std::hypot(dx, dy);
    }
    const double total_len = cum.back();

    bool found_feasible = false;
    double best_dist_sq = std::numeric_limits<double>::infinity();
    double best_x = path[0].first;
    double best_y = path[0].second;
    double best_s = 0.0;

    for (std::size_t i = 0; i + 1 < path.size(); ++i) {
        const double ax = path[i].first;
        const double ay = path[i].second;
        const double bx = path[i + 1].first;
        const double by = path[i + 1].second;
        const double vx = bx - ax;
        const double vy = by - ay;

        double u_lo = 0.0;
        double u_hi = 1.0;
        if (!clip_segment_axis(ax, vx, min_x, max_x, &u_lo, &u_hi))
            continue;
        if (!clip_segment_axis(ay, vy, min_y, max_y, &u_lo, &u_hi))
            continue;

        if (u_lo > u_hi) {
            if (u_lo - u_hi <= 1e-12) {
                const double u_mid = std::clamp(0.5 * (u_lo + u_hi), 0.0, 1.0);
                const double mx = ax + u_mid * vx;
                const double my = ay + u_mid * vy;
                const double eps_x = 1e-9 * (1.0 + std::fabs(mx));
                const double eps_y = 1e-9 * (1.0 + std::fabs(my));
                const bool ok_x = (!min_x.has_value() || mx >= *min_x - eps_x) &&
                                  (!max_x.has_value() || mx <= *max_x + eps_x);
                const bool ok_y = (!min_y.has_value() || my >= *min_y - eps_y) &&
                                  (!max_y.has_value() || my <= *max_y + eps_y);
                if (!ok_x || !ok_y)
                    continue;
                u_lo = u_hi = u_mid;
            } else {
                continue;
            }
        }

        const double seg_len_sq = vx * vx + vy * vy;
        double u = u_lo;
        if (seg_len_sq > 1e-24) {
            u = ((x - ax) * vx + (y - ay) * vy) / seg_len_sq;
            u = std::clamp(u, u_lo, u_hi);
        }
        const double qx = clamp_opt(ax + u * vx, min_x, max_x);
        const double qy = clamp_opt(ay + u * vy, min_y, max_y);
        const double dx = x - qx;
        const double dy = y - qy;
        const double d2 = dx * dx + dy * dy;
        if (!found_feasible || d2 < best_dist_sq) {
            found_feasible = true;
            best_dist_sq = d2;
            best_x = qx;
            best_y = qy;
            best_s = cum[i] + u * (cum[i + 1] - cum[i]);
        }
    }

    if (!found_feasible) {
        // Polyline is disjoint from [min_x, max_x] x [min_y, max_y]: fall back to closest clamped endpoint.
        for (std::size_t i = 0; i < path.size(); ++i) {
            const double qx = clamp_opt(path[i].first, min_x, max_x);
            const double qy = clamp_opt(path[i].second, min_y, max_y);
            const double dx = x - qx;
            const double dy = y - qy;
            const double d2 = dx * dx + dy * dy;
            if (d2 < best_dist_sq) {
                best_dist_sq = d2;
                best_x = qx;
                best_y = qy;
                best_s = cum[i];
            }
        }
    }

    if (out_x) *out_x = best_x;
    if (out_y) *out_y = best_y;
    if (out_t) *out_t = (total_len > 1e-18) ? std::clamp(best_s / total_len, 0.0, 1.0) : 0.0;
    return true;
}

}  // namespace

bool gesture_point_in_polygon_even_odd(
    float px,
    float py,
    const std::vector<std::pair<float, float>>& poly) {
    const std::size_t n = poly.size();
    if (n < 3)
        return false;

    const double qx = static_cast<double>(px);
    const double qy = static_cast<double>(py);
    bool inside = false;
    for (std::size_t i = 0, j = n - 1; i < n; j = i++) {
        const double xi = static_cast<double>(poly[i].first);
        const double yi = static_cast<double>(poly[i].second);
        const double xj = static_cast<double>(poly[j].first);
        const double yj = static_cast<double>(poly[j].second);
        if (point_segment_dist_sq(qx, qy, xi, yi, xj, yj) <= kBoundaryEpsSq)
            return true;
        const bool straddles = ((yi > qy) != (yj > qy));
        if (straddles) {
            const double x_int = xj + (qy - yj) * (xi - xj) / (yi - yj);
            if (qx < x_int)
                inside = !inside;
        }
    }
    return inside;
}

bool gesture_project_onto_polyline(
    double x,
    double y,
    const std::vector<std::pair<double, double>>& path,
    double* out_x,
    double* out_y,
    double* out_t) {
    if (path.size() < 2)
        return false;

    std::vector<double> cum(path.size(), 0.0);
    for (std::size_t i = 1; i < path.size(); ++i) {
        const double dx = path[i].first - path[i - 1].first;
        const double dy = path[i].second - path[i - 1].second;
        cum[i] = cum[i - 1] + std::hypot(dx, dy);
    }
    const double total_len = cum.back();

    double best_dist_sq = std::numeric_limits<double>::infinity();
    double best_x = path[0].first;
    double best_y = path[0].second;
    double best_s = 0.0;

    for (std::size_t i = 0; i + 1 < path.size(); ++i) {
        const double ax = path[i].first;
        const double ay = path[i].second;
        const double bx = path[i + 1].first;
        const double by = path[i + 1].second;
        const double vx = bx - ax;
        const double vy = by - ay;
        const double seg_len_sq = vx * vx + vy * vy;
        double u = 0.0;
        if (seg_len_sq > 1e-24) {
            u = ((x - ax) * vx + (y - ay) * vy) / seg_len_sq;
            u = std::clamp(u, 0.0, 1.0);
        }
        const double qx = ax + u * vx;
        const double qy = ay + u * vy;
        const double dx = x - qx;
        const double dy = y - qy;
        const double d2 = dx * dx + dy * dy;
        if (d2 < best_dist_sq) {
            best_dist_sq = d2;
            best_x = qx;
            best_y = qy;
            best_s = cum[i] + u * (cum[i + 1] - cum[i]);
        }
    }

    if (out_x) *out_x = best_x;
    if (out_y) *out_y = best_y;
    if (out_t) *out_t = (total_len > 1e-18) ? std::clamp(best_s / total_len, 0.0, 1.0) : 0.0;
    return true;
}

bool gesture_eval_polyline_at_t(
    const std::vector<std::pair<double, double>>& path,
    double t,
    double* out_x,
    double* out_y) {
    if (path.size() < 2)
        return false;

    const double tc = std::clamp(t, 0.0, 1.0);
    std::vector<double> cum(path.size(), 0.0);
    for (std::size_t i = 1; i < path.size(); ++i) {
        const double dx = path[i].first - path[i - 1].first;
        const double dy = path[i].second - path[i - 1].second;
        cum[i] = cum[i - 1] + std::hypot(dx, dy);
    }
    const double total_len = cum.back();
    if (total_len <= 1e-18 || tc <= 0.0) {
        if (out_x) *out_x = path.front().first;
        if (out_y) *out_y = path.front().second;
        return true;
    }
    if (tc >= 1.0) {
        if (out_x) *out_x = path.back().first;
        if (out_y) *out_y = path.back().second;
        return true;
    }

    const double target_s = tc * total_len;
    for (std::size_t i = 0; i + 1 < path.size(); ++i) {
        if (target_s <= cum[i + 1] || i + 2 == path.size()) {
            const double seg_len = cum[i + 1] - cum[i];
            const double u = (seg_len > 1e-18) ? std::clamp((target_s - cum[i]) / seg_len, 0.0, 1.0) : 0.0;
            if (out_x) *out_x = path[i].first + u * (path[i + 1].first - path[i].first);
            if (out_y) *out_y = path[i].second + u * (path[i + 1].second - path[i].second);
            return true;
        }
    }
    if (out_x) *out_x = path.back().first;
    if (out_y) *out_y = path.back().second;
    return true;
}

double gesture_snap_to_values(
    double v,
    const std::vector<double>& values,
    std::optional<double> min_v,
    std::optional<double> max_v) {
    if (values.empty())
        return clamp_opt(v, min_v, max_v);

    std::optional<double> lo = min_v;
    std::optional<double> hi = max_v;
    if (lo.has_value() && hi.has_value() && *lo > *hi)
        std::swap(*lo, *hi);

    auto in_bounds = [&](double cand) -> bool {
        if (lo.has_value() && cand < *lo) return false;
        if (hi.has_value() && cand > *hi) return false;
        return true;
    };

    bool found_bounded = false;
    double best_bounded = v;
    double best_bounded_dist = std::numeric_limits<double>::infinity();

    double best_any = values[0];
    double best_any_dist = std::fabs(values[0] - v);

    for (double cand : values) {
        const double d = std::fabs(cand - v);
        if (d < best_any_dist) {
            best_any_dist = d;
            best_any = cand;
        }
        if (in_bounds(cand) && d < best_bounded_dist) {
            best_bounded_dist = d;
            best_bounded = cand;
            found_bounded = true;
        }
    }
    return found_bounded ? best_bounded : clamp_opt(best_any, lo, hi);
}

void UiGestureStore::reset() {
    frame_seq_ = 0;
    gesture_seq_ = 0;
    capture_kind_ = CaptureKind::None;
    capture_scope_.clear();
    capture_id_.clear();
    capture_touched_frame_ = 0;
    active_drag_ = ActiveDragState{};
    brushes_.clear();
    lassos_.clear();
    current_marks_.clear();
    prev_marks_.clear();
    scopes_with_region_cur_.clear();
    scopes_with_region_prev_.clear();
    scopes_with_hovered_drag_cur_.clear();
    scopes_with_hovered_drag_prev_.clear();
}

void UiGestureStore::begin_frame() {
    ++frame_seq_;
    current_marks_.clear();
    scopes_with_region_cur_.clear();
    scopes_with_hovered_drag_cur_.clear();
}

void UiGestureStore::cancel_active_capture() {
    if (capture_kind_ == CaptureKind::None)
        return;

    if (capture_kind_ == CaptureKind::Brush) {
        const auto it = brushes_.find(GestureKey{capture_scope_, capture_id_});
        if (it != brushes_.end()) {
            BrushEntry& entry = it->second;
            entry.active = false;
            entry.has_selection = entry.prev_has_selection;
            entry.x0 = entry.prev_x0;
            entry.y0 = entry.prev_y0;
            entry.x1 = entry.prev_x1;
            entry.y1 = entry.prev_y1;
        }
    } else if (capture_kind_ == CaptureKind::Lasso) {
        const auto it = lassos_.find(GestureKey{capture_scope_, capture_id_});
        if (it != lassos_.end()) {
            LassoEntry& entry = it->second;
            entry.active = false;
            entry.has_selection = entry.prev_has_selection;
            entry.vertices = entry.prev_vertices;
            entry.x0 = entry.prev_x0;
            entry.y0 = entry.prev_y0;
            entry.x1 = entry.prev_x1;
            entry.y1 = entry.prev_y1;
        }
    }

    capture_kind_ = CaptureKind::None;
    capture_scope_.clear();
    capture_id_.clear();
    capture_touched_frame_ = 0;
    active_drag_ = ActiveDragState{};
}

void UiGestureStore::end_frame() {
    // Drop stale active capture if the script stopped calling that gesture on this frame.
    if (capture_kind_ != CaptureKind::None && capture_touched_frame_ != frame_seq_)
        cancel_active_capture();

    scopes_with_region_prev_ = scopes_with_region_cur_;
    scopes_with_hovered_drag_prev_ = scopes_with_hovered_drag_cur_;
}

void UiGestureStore::begin_scope(std::string_view scope_key) {
    current_marks_[std::string(scope_key)].clear();
}

void UiGestureStore::end_scope(std::string_view scope_key) {
    const std::string key(scope_key);
    auto it = current_marks_.find(key);
    if (it != current_marks_.end())
        prev_marks_[key] = it->second;
    else
        prev_marks_[key].clear();
}

void UiGestureStore::add_mark(std::string_view scope_key, UiRegisteredMark mark) {
    auto& dst = current_marks_[std::string(scope_key)];
    if (dst.size() >= limits::kCanvasPrimitivesMax)
        return;
    dst.push_back(std::move(mark));
}

bool UiGestureStore::scope_suppresses_navigation(std::string_view scope_key) const {
    const std::string key(scope_key);
    if (capture_kind_ != CaptureKind::None && capture_scope_ == key)
        return true;
    if (scopes_with_region_prev_.count(key) > 0 || scopes_with_region_cur_.count(key) > 0)
        return true;
    if (scopes_with_hovered_drag_prev_.count(key) > 0 || scopes_with_hovered_drag_cur_.count(key) > 0)
        return true;
    return false;
}

bool UiGestureStore::scope_has_active_capture(std::string_view scope_key) const {
    return capture_kind_ != CaptureKind::None && capture_scope_ == scope_key;
}

const std::vector<UiRegisteredMark>& UiGestureStore::resolve_marks_for_region(
    std::string_view scope_key,
    const UiRegionOptions& opts) const {
    if (opts.has_explicit_marks)
        return opts.explicit_marks;
    const std::string key(scope_key);
    if (const auto it = current_marks_.find(key); it != current_marks_.end() && !it->second.empty())
        return it->second;
    if (const auto pit = prev_marks_.find(key); pit != prev_marks_.end() && !pit->second.empty())
        return pit->second;
    static const std::vector<UiRegisteredMark> kEmpty;
    return kEmpty;
}

void UiGestureStore::apply_drag_constraints(
    double raw_x,
    double raw_y,
    double origin_x,
    double origin_y,
    const UiDragOptions& opts,
    double* out_x,
    double* out_y,
    std::optional<double>* out_t) const {
    double nx = raw_x;
    double ny = raw_y;
    out_t->reset();

    if (opts.path.size() >= 2) {
        const bool has_bounds =
            opts.min_x.has_value() || opts.max_x.has_value() ||
            opts.min_y.has_value() || opts.max_y.has_value();
        std::optional<double> x_lo = opts.min_x;
        std::optional<double> x_hi = opts.max_x;
        std::optional<double> y_lo = opts.min_y;
        std::optional<double> y_hi = opts.max_y;
        normalize_bounds(x_lo, x_hi);
        normalize_bounds(y_lo, y_hi);

        double px = nx;
        double py = ny;
        double pt = 0.0;
        if (has_bounds) {
            project_onto_polyline_bounded(nx, ny, opts.path, x_lo, x_hi, y_lo, y_hi, &px, &py, &pt);
        } else {
            gesture_project_onto_polyline(nx, ny, opts.path, &px, &py, &pt);
        }

        if (!opts.snap_values.empty()) {
            if (!has_bounds) {
                pt = gesture_snap_to_values(pt, opts.snap_values, 0.0, 1.0);
                gesture_eval_polyline_at_t(opts.path, pt, &px, &py);
            } else {
                bool found_in_bounds = false;
                double best_dist = std::numeric_limits<double>::infinity();
                double best_t = pt;
                double best_x = px;
                double best_y = py;
                for (double cand : opts.snap_values) {
                    if (cand < 0.0 || cand > 1.0)
                        continue;
                    double ex = 0.0;
                    double ey = 0.0;
                    if (!gesture_eval_polyline_at_t(opts.path, cand, &ex, &ey))
                        continue;
                    if (!in_opt_bounds(ex, x_lo, x_hi) || !in_opt_bounds(ey, y_lo, y_hi))
                        continue;
                    const double d = std::fabs(cand - pt);
                    if (d < best_dist) {
                        found_in_bounds = true;
                        best_dist = d;
                        best_t = cand;
                        best_x = ex;
                        best_y = ey;
                    }
                }
                if (found_in_bounds) {
                    pt = best_t;
                    px = best_x;
                    py = best_y;
                }
            }
        } else if (opts.snap_x.has_value() && *opts.snap_x > 0.0 && !opts.snap_y.has_value()) {
            const double snapped_t = std::clamp(std::round(pt / *opts.snap_x) * (*opts.snap_x), 0.0, 1.0);
            double sx = px;
            double sy = py;
            gesture_eval_polyline_at_t(opts.path, snapped_t, &sx, &sy);
            if (!has_bounds || (in_opt_bounds(sx, x_lo, x_hi) && in_opt_bounds(sy, y_lo, y_hi))) {
                pt = snapped_t;
                px = sx;
                py = sy;
            } else {
                project_onto_polyline_bounded(sx, sy, opts.path, x_lo, x_hi, y_lo, y_hi, &px, &py, &pt);
            }
        }
        *out_x = px;
        *out_y = py;
        *out_t = pt;
        return;
    }

    if (opts.axis == UiDragAxis::X) {
        ny = origin_y;
    } else if (opts.axis == UiDragAxis::Y) {
        nx = origin_x;
    }

    nx = clamp_opt(nx, opts.min_x, opts.max_x);
    ny = clamp_opt(ny, opts.min_y, opts.max_y);

    if (!opts.snap_values.empty()) {
        if (opts.axis == UiDragAxis::Y) {
            ny = gesture_snap_to_values(ny, opts.snap_values, opts.min_y, opts.max_y);
        } else if (opts.axis == UiDragAxis::X) {
            nx = gesture_snap_to_values(nx, opts.snap_values, opts.min_x, opts.max_x);
        } else {
            nx = gesture_snap_to_values(nx, opts.snap_values, opts.min_x, opts.max_x);
            ny = gesture_snap_to_values(ny, opts.snap_values, opts.min_y, opts.max_y);
        }
    } else {
        if (opts.snap_x.has_value() && *opts.snap_x > 0.0 && opts.axis != UiDragAxis::Y) {
            nx = clamp_opt(std::round(nx / *opts.snap_x) * (*opts.snap_x), opts.min_x, opts.max_x);
        }
        if (opts.snap_y.has_value() && *opts.snap_y > 0.0 && opts.axis != UiDragAxis::X) {
            ny = clamp_opt(std::round(ny / *opts.snap_y) * (*opts.snap_y), opts.min_y, opts.max_y);
        }
    }

    *out_x = nx;
    *out_y = ny;
}

UiDragResult UiGestureStore::step_drag(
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
    const std::function<void(double* refresh_ptr_x, double* refresh_ptr_y)>& on_capture) {
    UiDragResult res;
    res.x = x;
    res.y = y;

    const std::string scope_str(scope_key);
    const std::string id_str(id);

    const bool is_this_active =
        (capture_kind_ == CaptureKind::Drag && capture_scope_ == scope_str && capture_id_ == id_str);
    const bool other_active = (capture_kind_ != CaptureKind::None && !is_this_active);

    const bool right_button = is_this_active ? active_drag_.right_button : opts.right_button;
    const bool button_pressed = right_button ? ptr.right_pressed : ptr.left_pressed;
    const bool button_down = right_button ? ptr.right_down : ptr.left_down;
    const bool button_released = right_button ? ptr.right_released : ptr.left_released;

    bool radius_hit = false;
    if (opts.radius.has_value() && ptr.valid && (ptr.hovered || ptr.surface_active)) {
        const double dx_px = static_cast<double>(ptr.screen_x) - static_cast<double>(handle_screen_x);
        const double dy_px = static_cast<double>(ptr.screen_y) - static_cast<double>(handle_screen_y);
        const double r = std::max(0.0, *opts.radius);
        radius_hit = (dx_px * dx_px + dy_px * dy_px) <= (r * r);
    }

    const bool hit_now = id_hit || radius_hit;

    if (!is_this_active) {
        const bool can_interact = !other_active && ptr.valid && (ptr.hovered || ptr.surface_active);
        res.state.hovered = can_interact && hit_now && ptr.hovered;
        if (res.state.hovered)
            scopes_with_hovered_drag_cur_.insert(scope_str);

        if (can_interact && button_pressed && hit_now) {
            if (on_capture)
                on_capture(&ptr_space_x, &ptr_space_y);

            capture_kind_ = CaptureKind::Drag;
            capture_scope_ = scope_str;
            capture_id_ = id_str;
            capture_touched_frame_ = frame_seq_;

            active_drag_ = ActiveDragState{};
            active_drag_.right_button = right_button;
            active_drag_.scope = scope_str;
            active_drag_.id = id_str;
            active_drag_.origin_x = x;
            active_drag_.origin_y = y;
            active_drag_.grab_offset_x = x - ptr_space_x;
            active_drag_.grab_offset_y = y - ptr_space_y;
            active_drag_.last_x = x;
            active_drag_.last_y = y;
            active_drag_.touched_frame = frame_seq_;

            res.suppress_navigation = true;
            res.state.started = true;
            res.state.hovered = true;

            if (ptr.escape_pressed) {
                capture_kind_ = CaptureKind::None;
                capture_scope_.clear();
                capture_id_.clear();
                active_drag_ = ActiveDragState{};
                res.x = x;
                res.y = y;
                res.state.active = false;
                res.state.cancelled = true;
                res.state.changed = true;
                if (opts.path.size() >= 2) {
                    double px = 0.0, py = 0.0, pt = 0.0;
                    gesture_project_onto_polyline(x, y, opts.path, &px, &py, &pt);
                    res.state.t = pt;
                }
                return res;
            }

            if (opts.path.size() >= 2) {
                double px = 0.0, py = 0.0, pt = 0.0;
                gesture_project_onto_polyline(x, y, opts.path, &px, &py, &pt);
                active_drag_.last_t = pt;
                res.state.t = pt;
            }

            res.state.active = true;
            return res;
        }

        if (opts.path.size() >= 2) {
            double px = 0.0, py = 0.0, pt = 0.0;
            gesture_project_onto_polyline(x, y, opts.path, &px, &py, &pt);
            res.state.t = pt;
        }
        return res;
    }

    // Active drag continuation.
    capture_touched_frame_ = frame_seq_;
    active_drag_.touched_frame = frame_seq_;
    res.suppress_navigation = true;

    if (ptr.escape_pressed) {
        const double ox = active_drag_.origin_x;
        const double oy = active_drag_.origin_y;
        const double prev_x = active_drag_.last_x;
        const double prev_y = active_drag_.last_y;

        capture_kind_ = CaptureKind::None;
        capture_scope_.clear();
        capture_id_.clear();
        active_drag_ = ActiveDragState{};

        res.x = ox;
        res.y = oy;
        res.state.active = false;
        res.state.cancelled = true;
        res.state.changed = true;
        res.state.released = false;
        res.state.hovered = ptr.hovered && hit_now;
        res.state.dx = ox - prev_x;
        res.state.dy = oy - prev_y;
        if (opts.path.size() >= 2) {
            double px = 0.0, py = 0.0, pt = 0.0;
            gesture_project_onto_polyline(ox, oy, opts.path, &px, &py, &pt);
            res.state.t = pt;
        }
        return res;
    }

    const double raw_x = ptr.valid ? (ptr_space_x + active_drag_.grab_offset_x) : active_drag_.last_x;
    const double raw_y = ptr.valid ? (ptr_space_y + active_drag_.grab_offset_y) : active_drag_.last_y;
    double nx = active_drag_.last_x;
    double ny = active_drag_.last_y;
    std::optional<double> nt;
    apply_drag_constraints(
        raw_x,
        raw_y,
        active_drag_.origin_x,
        active_drag_.origin_y,
        opts,
        &nx,
        &ny,
        &nt);

    const double dx = nx - active_drag_.last_x;
    const double dy = ny - active_drag_.last_y;
    const bool moved = (std::fabs(dx) > kDeltaEps) || (std::fabs(dy) > kDeltaEps) ||
                       (std::fabs(nx - x) > kDeltaEps) || (std::fabs(ny - y) > kDeltaEps);

    res.x = nx;
    res.y = ny;
    res.state.dx = dx;
    res.state.dy = dy;
    res.state.changed = moved;
    res.state.t = nt;

    if (button_released || !button_down) {
        capture_kind_ = CaptureKind::None;
        capture_scope_.clear();
        capture_id_.clear();
        active_drag_ = ActiveDragState{};
        res.state.active = false;
        res.state.released = true;
        res.state.hovered = ptr.hovered && hit_now;
        return res;
    }

    active_drag_.last_x = nx;
    active_drag_.last_y = ny;
    active_drag_.last_t = nt;
    res.state.active = true;
    res.state.hovered = true;
    return res;
}

UiRegionResult UiGestureStore::step_brush(
    std::string_view scope_key,
    std::string_view id,
    const UiRegionOptions& opts,
    const UiGesturePointer& ptr,
    bool is_scene_scope) {
    UiRegionResult res;
    const std::string scope_str(scope_key);
    const std::string id_str(id);
    scopes_with_region_cur_.insert(scope_str);

    BrushEntry& entry = brushes_[GestureKey{scope_str, id_str}];
    entry.touched_frame = frame_seq_;

    const bool is_this_active =
        (capture_kind_ == CaptureKind::Brush && capture_scope_ == scope_str && capture_id_ == id_str);
    const bool other_active = (capture_kind_ != CaptureKind::None && !is_this_active);

    const std::vector<UiRegisteredMark>& marks = resolve_marks_for_region(scope_key, opts);

    bool publish_scene = false;
    UiRegionGestureKind scene_kind = UiRegionGestureKind::None;

    if (!is_this_active) {
        entry.active = false;
        const bool can_start = !other_active && ptr.valid && ptr.left_pressed &&
                               (ptr.hovered || ptr.surface_active);
        if (can_start) {
            capture_kind_ = CaptureKind::Brush;
            capture_scope_ = scope_str;
            capture_id_ = id_str;
            capture_touched_frame_ = frame_seq_;

            entry.prev_has_selection = entry.has_selection;
            entry.prev_x0 = entry.x0;
            entry.prev_y0 = entry.y0;
            entry.prev_x1 = entry.x1;
            entry.prev_y1 = entry.y1;

            const auto [cx, cy] = clamp_to_surface(ptr.local_x, ptr.local_y, ptr);
            entry.active = true;
            entry.anchor_x = cx;
            entry.anchor_y = cy;
            entry.cur_x = cx;
            entry.cur_y = cy;
            entry.x0 = cx;
            entry.y0 = cy;
            entry.x1 = cx;
            entry.y1 = cy;
            entry.has_selection = false;

            res.suppress_navigation = true;
            res.state.started = true;

            if (ptr.escape_pressed) {
                capture_kind_ = CaptureKind::None;
                capture_scope_.clear();
                capture_id_.clear();
                entry.active = false;
                entry.has_selection = entry.prev_has_selection;
                entry.x0 = entry.prev_x0;
                entry.y0 = entry.prev_y0;
                entry.x1 = entry.prev_x1;
                entry.y1 = entry.prev_y1;
                res.state.cancelled = true;
                res.state.changed = true;
                publish_scene = is_scene_scope;
                scene_kind = entry.has_selection ? UiRegionGestureKind::Brush : UiRegionGestureKind::Clear;
            } else {
                res.state.active = true;
                publish_scene = is_scene_scope;
                scene_kind = UiRegionGestureKind::Brush;
            }
        }
    } else {
        capture_touched_frame_ = frame_seq_;
        res.suppress_navigation = true;

        if (ptr.escape_pressed) {
            capture_kind_ = CaptureKind::None;
            capture_scope_.clear();
            capture_id_.clear();
            entry.active = false;
            entry.has_selection = entry.prev_has_selection;
            entry.x0 = entry.prev_x0;
            entry.y0 = entry.prev_y0;
            entry.x1 = entry.prev_x1;
            entry.y1 = entry.prev_y1;

            res.state.active = false;
            res.state.cancelled = true;
            res.state.changed = true;
            publish_scene = is_scene_scope;
            scene_kind = entry.has_selection ? UiRegionGestureKind::Brush : UiRegionGestureKind::Clear;
        } else {
            const float prev_x0 = entry.x0;
            const float prev_y0 = entry.y0;
            const float prev_x1 = entry.x1;
            const float prev_y1 = entry.y1;

            if (ptr.valid) {
                const auto [cx, cy] = clamp_to_surface(ptr.local_x, ptr.local_y, ptr);
                entry.cur_x = cx;
                entry.cur_y = cy;
            }
            const float nx0 = std::min(entry.anchor_x, entry.cur_x);
            const float ny0 = std::min(entry.anchor_y, entry.cur_y);
            const float nx1 = std::max(entry.anchor_x, entry.cur_x);
            const float ny1 = std::max(entry.anchor_y, entry.cur_y);
            const float drag_dist = std::hypot(entry.cur_x - entry.anchor_x, entry.cur_y - entry.anchor_y);

            if (ptr.left_released || !ptr.left_down) {
                capture_kind_ = CaptureKind::None;
                capture_scope_.clear();
                capture_id_.clear();
                entry.active = false;
                res.state.active = false;
                res.state.released = true;

                if (drag_dist < kClickSlopPx) {
                    if (opts.clear_on_click) {
                        const bool had_sel = entry.prev_has_selection || entry.has_selection;
                        entry.has_selection = false;
                        entry.x0 = entry.y0 = entry.x1 = entry.y1 = 0.0f;
                        res.state.cleared = true;
                        res.state.changed = had_sel;
                        publish_scene = is_scene_scope;
                        scene_kind = UiRegionGestureKind::Clear;
                    } else {
                        entry.has_selection = entry.prev_has_selection;
                        entry.x0 = entry.prev_x0;
                        entry.y0 = entry.prev_y0;
                        entry.x1 = entry.prev_x1;
                        entry.y1 = entry.prev_y1;
                        publish_scene = is_scene_scope;
                        scene_kind = entry.has_selection ? UiRegionGestureKind::Brush : UiRegionGestureKind::Clear;
                    }
                } else {
                    entry.has_selection = true;
                    entry.x0 = nx0;
                    entry.y0 = ny0;
                    entry.x1 = nx1;
                    entry.y1 = ny1;
                    res.state.changed = (nx0 != prev_x0 || ny0 != prev_y0 || nx1 != prev_x1 || ny1 != prev_y1);
                    publish_scene = is_scene_scope;
                    scene_kind = UiRegionGestureKind::Brush;
                }
            } else {
                entry.x0 = nx0;
                entry.y0 = ny0;
                entry.x1 = nx1;
                entry.y1 = ny1;
                entry.has_selection = (drag_dist >= kClickSlopPx);
                res.state.active = true;
                res.state.changed = (nx0 != prev_x0 || ny0 != prev_y0 || nx1 != prev_x1 || ny1 != prev_y1);
                publish_scene = is_scene_scope;
                scene_kind = UiRegionGestureKind::Brush;
            }
        }
    }

    if (entry.has_selection) {
        res.keys = collect_marks_in_rect(marks, opts.key_space, entry.x0, entry.y0, entry.x1, entry.y1);
    }

    if (res.keys != entry.last_keys &&
        (res.state.active || res.state.released || res.state.cancelled || res.state.cleared)) {
        res.state.changed = true;
    }
    entry.last_keys = res.keys;

    res.state.has_selection = entry.has_selection;
    res.state.x0 = entry.has_selection || entry.active ? entry.x0 : 0.0f;
    res.state.y0 = entry.has_selection || entry.active ? entry.y0 : 0.0f;
    res.state.x1 = entry.has_selection || entry.active ? entry.x1 : 0.0f;
    res.state.y1 = entry.has_selection || entry.active ? entry.y1 : 0.0f;

    if (publish_scene) {
        UiRegionGesture g;
        g.kind = scene_kind;
        g.id = id_str;
        g.x0 = res.state.x0;
        g.y0 = res.state.y0;
        g.x1 = res.state.x1;
        g.y1 = res.state.y1;
        g.active = res.state.active;
        g.released = res.state.released;
        g.cancelled = res.state.cancelled;
        g.space = opts.key_space;
        g.seq = ++gesture_seq_;
        res.scene_gesture = std::move(g);
    }

    return res;
}

UiRegionResult UiGestureStore::step_lasso(
    std::string_view scope_key,
    std::string_view id,
    const UiRegionOptions& opts,
    const UiGesturePointer& ptr,
    bool is_scene_scope) {
    UiRegionResult res;
    res.state.is_lasso = true;
    const std::string scope_str(scope_key);
    const std::string id_str(id);
    scopes_with_region_cur_.insert(scope_str);

    LassoEntry& entry = lassos_[GestureKey{scope_str, id_str}];
    entry.touched_frame = frame_seq_;

    const bool is_this_active =
        (capture_kind_ == CaptureKind::Lasso && capture_scope_ == scope_str && capture_id_ == id_str);
    const bool other_active = (capture_kind_ != CaptureKind::None && !is_this_active);

    const std::vector<UiRegisteredMark>& marks = resolve_marks_for_region(scope_key, opts);

    bool publish_scene = false;
    UiRegionGestureKind scene_kind = UiRegionGestureKind::None;

    if (!is_this_active) {
        entry.active = false;
        const bool can_start = !other_active && ptr.valid && ptr.left_pressed &&
                               (ptr.hovered || ptr.surface_active);
        if (can_start) {
            capture_kind_ = CaptureKind::Lasso;
            capture_scope_ = scope_str;
            capture_id_ = id_str;
            capture_touched_frame_ = frame_seq_;

            entry.prev_has_selection = entry.has_selection;
            entry.prev_vertices = entry.vertices;
            entry.prev_x0 = entry.x0;
            entry.prev_y0 = entry.y0;
            entry.prev_x1 = entry.x1;
            entry.prev_y1 = entry.y1;

            const auto [cx, cy] = clamp_to_surface(ptr.local_x, ptr.local_y, ptr);
            entry.active = true;
            entry.anchor_x = cx;
            entry.anchor_y = cy;
            entry.vertices.clear();
            entry.vertices.emplace_back(cx, cy);
            entry.x0 = entry.x1 = cx;
            entry.y0 = entry.y1 = cy;
            entry.has_selection = false;

            res.suppress_navigation = true;
            res.state.started = true;

            if (ptr.escape_pressed) {
                capture_kind_ = CaptureKind::None;
                capture_scope_.clear();
                capture_id_.clear();
                entry.active = false;
                entry.has_selection = entry.prev_has_selection;
                entry.vertices = entry.prev_vertices;
                entry.x0 = entry.prev_x0;
                entry.y0 = entry.prev_y0;
                entry.x1 = entry.prev_x1;
                entry.y1 = entry.prev_y1;
                res.state.cancelled = true;
                res.state.changed = true;
                publish_scene = is_scene_scope;
                scene_kind = entry.has_selection ? UiRegionGestureKind::Lasso : UiRegionGestureKind::Clear;
            } else {
                res.state.active = true;
                publish_scene = is_scene_scope;
                scene_kind = UiRegionGestureKind::Lasso;
            }
        }
    } else {
        capture_touched_frame_ = frame_seq_;
        res.suppress_navigation = true;

        if (ptr.escape_pressed) {
            capture_kind_ = CaptureKind::None;
            capture_scope_.clear();
            capture_id_.clear();
            entry.active = false;
            entry.has_selection = entry.prev_has_selection;
            entry.vertices = entry.prev_vertices;
            entry.x0 = entry.prev_x0;
            entry.y0 = entry.prev_y0;
            entry.x1 = entry.prev_x1;
            entry.y1 = entry.prev_y1;

            res.state.active = false;
            res.state.cancelled = true;
            res.state.changed = true;
            publish_scene = is_scene_scope;
            scene_kind = entry.has_selection ? UiRegionGestureKind::Lasso : UiRegionGestureKind::Clear;
        } else {
            bool appended = false;
            if (ptr.valid) {
                const auto [cx, cy] = clamp_to_surface(ptr.local_x, ptr.local_y, ptr);
                if (entry.vertices.empty()) {
                    entry.vertices.emplace_back(cx, cy);
                    appended = true;
                } else {
                    const float dx = cx - entry.vertices.back().first;
                    const float dy = cy - entry.vertices.back().second;
                    if (dx * dx + dy * dy >= kLassoDecimateSq) {
                        res.lasso_vertices_attempted = entry.vertices.size() + 1;
                        if (entry.vertices.size() < limits::kGestureLassoVerticesMax) {
                            entry.vertices.emplace_back(cx, cy);
                            appended = true;
                        }
                    }
                }
            }
            compute_polygon_bounds(entry.vertices, &entry.x0, &entry.y0, &entry.x1, &entry.y1);
            const float diag = std::hypot(entry.x1 - entry.x0, entry.y1 - entry.y0);

            if (ptr.left_released || !ptr.left_down) {
                capture_kind_ = CaptureKind::None;
                capture_scope_.clear();
                capture_id_.clear();
                entry.active = false;
                res.state.active = false;
                res.state.released = true;

                if (entry.vertices.size() < 3 || diag < kClickSlopPx) {
                    if (opts.clear_on_click) {
                        const bool had_sel = entry.prev_has_selection || entry.has_selection;
                        entry.has_selection = false;
                        entry.vertices.clear();
                        entry.x0 = entry.y0 = entry.x1 = entry.y1 = 0.0f;
                        res.state.cleared = true;
                        res.state.changed = had_sel;
                        publish_scene = is_scene_scope;
                        scene_kind = UiRegionGestureKind::Clear;
                    } else {
                        entry.has_selection = entry.prev_has_selection;
                        entry.vertices = entry.prev_vertices;
                        entry.x0 = entry.prev_x0;
                        entry.y0 = entry.prev_y0;
                        entry.x1 = entry.prev_x1;
                        entry.y1 = entry.prev_y1;
                        publish_scene = is_scene_scope;
                        scene_kind = entry.has_selection ? UiRegionGestureKind::Lasso : UiRegionGestureKind::Clear;
                    }
                } else {
                    entry.has_selection = true;
                    res.state.changed = appended;
                    publish_scene = is_scene_scope;
                    scene_kind = UiRegionGestureKind::Lasso;
                }
            } else {
                entry.has_selection = (entry.vertices.size() >= 3 && diag >= kClickSlopPx);
                res.state.active = true;
                res.state.changed = appended;
                publish_scene = is_scene_scope;
                scene_kind = UiRegionGestureKind::Lasso;
            }
        }
    }

    if (entry.has_selection && entry.vertices.size() >= 3) {
        res.keys = collect_marks_in_polygon(
            marks, opts.key_space, entry.vertices, entry.x0, entry.y0, entry.x1, entry.y1);
    }

    if (res.keys != entry.last_keys &&
        (res.state.active || res.state.released || res.state.cancelled || res.state.cleared)) {
        res.state.changed = true;
    }
    entry.last_keys = res.keys;

    res.state.has_selection = entry.has_selection;
    res.state.x0 = entry.has_selection || entry.active ? entry.x0 : 0.0f;
    res.state.y0 = entry.has_selection || entry.active ? entry.y0 : 0.0f;
    res.state.x1 = entry.has_selection || entry.active ? entry.x1 : 0.0f;
    res.state.y1 = entry.has_selection || entry.active ? entry.y1 : 0.0f;
    res.state.points = entry.vertices;

    if (publish_scene) {
        UiRegionGesture g;
        g.kind = scene_kind;
        g.id = id_str;
        g.x0 = res.state.x0;
        g.y0 = res.state.y0;
        g.x1 = res.state.x1;
        g.y1 = res.state.y1;
        if (scene_kind == UiRegionGestureKind::Lasso)
            g.vertices = entry.vertices;
        g.active = res.state.active;
        g.released = res.state.released;
        g.cancelled = res.state.cancelled;
        g.space = opts.key_space;
        g.seq = ++gesture_seq_;
        res.scene_gesture = std::move(g);
    }

    return res;
}

}  // namespace caliper_ui
