#include "ui_piece/ui_vector.h"

#include <imgui.h>
#include <imgui_internal.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <string_view>
#include <vector>

namespace caliper_ui {
namespace {

constexpr float kPi = 3.14159265358979323846f;
constexpr float kTwoPi = 6.28318530717958647692f;
constexpr float kHalfPi = 1.57079265358979323846f;
constexpr double kTwoPiD = 6.28318530717958647692;
constexpr double kQuarterPiD = 0.78539816339744830962;
constexpr float kFlatnessTolPx = 0.35f;
constexpr int kMaxCurveDepth = 10;
constexpr std::size_t kBatchVerticesMax = vector_limits::kVectorBatchTrianglesMax * 3;
static_assert(kBatchVerticesMax < 65536, "kBatchVerticesMax must stay within 16-bit ImDrawIdx");

inline float cross2(ImVec2 a, ImVec2 b, ImVec2 c) {
    return (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x);
}

inline double cross2d(ImVec2 a, ImVec2 b, ImVec2 c) {
    return (static_cast<double>(b.x) - a.x) * (static_cast<double>(c.y) - a.y) -
           (static_cast<double>(b.y) - a.y) * (static_cast<double>(c.x) - a.x);
}

inline float dot2(ImVec2 a, ImVec2 b) {
    return a.x * b.x + a.y * b.y;
}

inline float dist_sq(ImVec2 a, ImVec2 b) {
    const float dx = b.x - a.x;
    const float dy = b.y - a.y;
    return dx * dx + dy * dy;
}

inline double dist_sq_d(ImVec2 a, ImVec2 b) {
    const double dx = static_cast<double>(b.x) - static_cast<double>(a.x);
    const double dy = static_cast<double>(b.y) - static_cast<double>(a.y);
    return dx * dx + dy * dy;
}

inline ImVec2 vec_add(ImVec2 a, ImVec2 b) {
    return ImVec2(a.x + b.x, a.y + b.y);
}

inline ImVec2 vec_sub(ImVec2 a, ImVec2 b) {
    return ImVec2(a.x - b.x, a.y - b.y);
}

inline ImVec2 vec_mul(ImVec2 a, float s) {
    return ImVec2(a.x * s, a.y * s);
}

inline ImVec2 vec_mid(ImVec2 a, ImVec2 b) {
    const double mx = 0.5 * (static_cast<double>(a.x) + static_cast<double>(b.x));
    const double my = 0.5 * (static_cast<double>(a.y) + static_cast<double>(b.y));
    return ImVec2(static_cast<float>(mx), static_cast<float>(my));
}

inline bool is_finite_pt(float x, float y) {
    return std::isfinite(x) && std::isfinite(y);
}

inline bool is_finite_affine(const Affine2D& m) {
    return std::isfinite(m.a) && std::isfinite(m.b) &&
           std::isfinite(m.c) && std::isfinite(m.d) &&
           std::isfinite(m.tx) && std::isfinite(m.ty);
}

inline ImU32 color_transparent(std::uint32_t rgba8) {
    return static_cast<ImU32>(rgba8 & ~IM_COL32_A_MASK);
}

inline ImU32 scale_alpha(std::uint32_t rgba8, float factor) {
    const float a = static_cast<float>((rgba8 >> 24) & 0xFFu) * factor;
    const float clamped = std::max(0.0f, std::min(255.0f, a));
    const std::uint32_t ai = static_cast<std::uint32_t>(std::floor(clamped + 0.5f));
    return static_cast<ImU32>((rgba8 & 0x00FFFFFFu) | (ai << 24));
}

inline double point_segment_dist_sq_d(ImVec2 p, ImVec2 a, ImVec2 b) {
    const double vx = static_cast<double>(b.x) - static_cast<double>(a.x);
    const double vy = static_cast<double>(b.y) - static_cast<double>(a.y);
    const double len_sq = vx * vx + vy * vy;
    if (len_sq <= 1e-18)
        return dist_sq_d(p, a);
    double t = ((static_cast<double>(p.x) - static_cast<double>(a.x)) * vx +
                (static_cast<double>(p.y) - static_cast<double>(a.y)) * vy) /
               len_sq;
    t = std::max(0.0, std::min(1.0, t));
    const double proj_x = static_cast<double>(a.x) + t * vx;
    const double proj_y = static_cast<double>(a.y) + t * vy;
    const double dx = static_cast<double>(p.x) - proj_x;
    const double dy = static_cast<double>(p.y) - proj_y;
    return dx * dx + dy * dy;
}

inline bool point_on_polygon_boundary(
    ImVec2 p,
    const std::vector<ImVec2>& poly,
    double eps_sq = 1e-8) {
    const std::size_t n = poly.size();
    for (std::size_t i = 0; i < n; ++i) {
        if (point_segment_dist_sq_d(p, poly[i], poly[(i + 1) % n]) <= eps_sq)
            return true;
    }
    return false;
}

inline bool point_in_triangle_cw(ImVec2 p, ImVec2 a, ImVec2 b, ImVec2 c, double eps = 1e-7) {
    return cross2d(a, b, p) >= -eps &&
           cross2d(b, c, p) >= -eps &&
           cross2d(c, a, p) >= -eps;
}

inline bool point_in_triangle_unoriented(ImVec2 p, ImVec2 a, ImVec2 b, ImVec2 c, double eps = 1e-7) {
    if (!is_finite_pt(p.x, p.y) || !is_finite_pt(a.x, a.y) ||
        !is_finite_pt(b.x, b.y) || !is_finite_pt(c.x, c.y)) {
        return false;
    }
    const double px = static_cast<double>(p.x);
    const double py = static_cast<double>(p.y);
    const double ax = static_cast<double>(a.x);
    const double ay = static_cast<double>(a.y);
    const double bx = static_cast<double>(b.x);
    const double by = static_cast<double>(b.y);
    const double cx = static_cast<double>(c.x);
    const double cy = static_cast<double>(c.y);
    const double min_x = std::min(ax, std::min(bx, cx)) - eps;
    const double max_x = std::max(ax, std::max(bx, cx)) + eps;
    const double min_y = std::min(ay, std::min(by, cy)) - eps;
    const double max_y = std::max(ay, std::max(by, cy)) + eps;
    if (px < min_x || px > max_x || py < min_y || py > max_y)
        return false;
    const double area2 = cross2d(a, b, c);
    if (!std::isfinite(area2) || std::fabs(area2) <= eps)
        return false;
    const double c1 = cross2d(a, b, p);
    const double c2 = cross2d(b, c, p);
    const double c3 = cross2d(c, a, p);
    const bool has_neg = (c1 < -eps) || (c2 < -eps) || (c3 < -eps);
    const bool has_pos = (c1 > eps) || (c2 > eps) || (c3 > eps);
    return !(has_neg && has_pos);
}

inline double signed_area_2(const std::vector<ImVec2>& poly) {
    const std::size_t n = poly.size();
    if (n < 3)
        return 0.0;
    const double ox = static_cast<double>(poly[0].x);
    const double oy = static_cast<double>(poly[0].y);
    double area = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        const ImVec2& p0 = poly[i];
        const ImVec2& p1 = poly[(i + 1) % n];
        const double x0 = static_cast<double>(p0.x) - ox;
        const double y0 = static_cast<double>(p0.y) - oy;
        const double x1 = static_cast<double>(p1.x) - ox;
        const double y1 = static_cast<double>(p1.y) - oy;
        area += x0 * y1 - x1 * y0;
    }
    return area;
}

inline bool point_in_polygon_evenodd(ImVec2 p, const std::vector<ImVec2>& poly) {
    const std::size_t n = poly.size();
    if (n < 3)
        return false;
    bool inside = false;
    for (std::size_t i = 0, j = n - 1; i < n; j = i++) {
        const ImVec2& a = poly[j];
        const ImVec2& b = poly[i];
        if ((a.y > p.y) != (b.y > p.y)) {
            const double x_int = static_cast<double>(a.x) +
                                 (static_cast<double>(p.y) - a.y) *
                                     (static_cast<double>(b.x) - a.x) /
                                     (static_cast<double>(b.y) - a.y);
            if (static_cast<double>(p.x) < x_int)
                inside = !inside;
        }
    }
    return inside;
}

inline int polygon_winding_number(ImVec2 p, const std::vector<ImVec2>& poly) {
    const std::size_t n = poly.size();
    if (n < 3)
        return 0;
    int winding = 0;
    for (std::size_t i = 0; i < n; ++i) {
        const ImVec2& a = poly[i];
        const ImVec2& b = poly[(i + 1) % n];
        if (a.y <= p.y) {
            if (b.y > p.y && cross2d(a, b, p) > 0.0)
                ++winding;
        } else {
            if (b.y <= p.y && cross2d(a, b, p) < 0.0)
                --winding;
        }
    }
    return winding;
}

inline bool is_in_interior_cone_cw(ImVec2 p_prev, ImVec2 p_curr, ImVec2 p_next, ImVec2 target) {
    const double turn = cross2d(p_prev, p_curr, p_next);
    if (turn >= 0.0) {
        return cross2d(p_prev, p_curr, target) >= -1e-7 &&
               cross2d(p_curr, p_next, target) >= -1e-7;
    }
    return cross2d(p_prev, p_curr, target) > 1e-7 ||
           cross2d(p_curr, p_next, target) > 1e-7;
}

bool contour_inside_contour(const std::vector<ImVec2>& inner, const std::vector<ImVec2>& outer) {
    const std::size_t n = inner.size();
    if (n < 3 || outer.size() < 3)
        return false;
    constexpr double kBoundaryEpsSq = 1e-8;
    for (const ImVec2& p : inner) {
        if (!point_on_polygon_boundary(p, outer, kBoundaryEpsSq))
            return point_in_polygon_evenodd(p, outer);
    }
    for (std::size_t i = 0; i < n; ++i) {
        const ImVec2 mid = vec_mid(inner[i], inner[(i + 1) % n]);
        if (is_finite_pt(mid.x, mid.y) && !point_on_polygon_boundary(mid, outer, kBoundaryEpsSq))
            return point_in_polygon_evenodd(mid, outer);
    }
    // Every vertex and edge midpoint lies on outer's boundary (for example identical contours).
    double cx = 0.0;
    double cy = 0.0;
    for (const ImVec2& p : inner) {
        cx += static_cast<double>(p.x);
        cy += static_cast<double>(p.y);
    }
    const ImVec2 centroid(
        static_cast<float>(cx / static_cast<double>(n)),
        static_cast<float>(cy / static_cast<double>(n)));
    if (is_finite_pt(centroid.x, centroid.y) &&
        point_in_polygon_evenodd(centroid, inner) &&
        !point_on_polygon_boundary(centroid, inner, kBoundaryEpsSq) &&
        !point_on_polygon_boundary(centroid, outer, kBoundaryEpsSq)) {
        return point_in_polygon_evenodd(centroid, outer);
    }
    const double area2 = signed_area_2(inner);
    const double orient = (area2 >= 0.0) ? 1.0 : -1.0;
    for (std::size_t i = 0; i < n; ++i) {
        const ImVec2 a = inner[i];
        const ImVec2 b = inner[(i + 1) % n];
        const double dx = static_cast<double>(b.x) - static_cast<double>(a.x);
        const double dy = static_cast<double>(b.y) - static_cast<double>(a.y);
        const double len = std::sqrt(dx * dx + dy * dy);
        if (len <= 1e-9)
            continue;
        const double in_x = orient * (-dy / len);
        const double in_y = orient * (dx / len);
        const double mx = 0.5 * (static_cast<double>(a.x) + static_cast<double>(b.x));
        const double my = 0.5 * (static_cast<double>(a.y) + static_cast<double>(b.y));
        double best_t = std::numeric_limits<double>::infinity();
        for (std::size_t j = 0; j < n; ++j) {
            if (j == i)
                continue;
            const ImVec2 e0 = inner[j];
            const ImVec2 e1 = inner[(j + 1) % n];
            const double ex = static_cast<double>(e1.x) - static_cast<double>(e0.x);
            const double ey = static_cast<double>(e1.y) - static_cast<double>(e0.y);
            const double denom = in_x * ey - in_y * ex;
            if (std::fabs(denom) <= 1e-12)
                continue;
            const double rx = static_cast<double>(e0.x) - mx;
            const double ry = static_cast<double>(e0.y) - my;
            const double t = (rx * ey - ry * ex) / denom;
            const double u = (rx * in_y - ry * in_x) / denom;
            if (t > 1e-7 && u >= -1e-7 && u <= 1.0 + 1e-7 && t < best_t)
                best_t = t;
        }
        if (std::isfinite(best_t) && best_t > 1e-6) {
            const ImVec2 probe(
                static_cast<float>(mx + 0.5 * best_t * in_x),
                static_cast<float>(my + 0.5 * best_t * in_y));
            if (is_finite_pt(probe.x, probe.y) &&
                !point_on_polygon_boundary(probe, outer, kBoundaryEpsSq)) {
                return point_in_polygon_evenodd(probe, outer);
            }
        }
    }
    return point_in_polygon_evenodd(inner[0], outer);
}

std::vector<ImVec2> clean_contour_for_fill(const std::vector<ImVec2>& raw) {
    std::vector<ImVec2> pts;
    pts.reserve(raw.size());
    constexpr double kDupSq = 1e-10;
    for (const ImVec2& p : raw) {
        if (!is_finite_pt(p.x, p.y))
            continue;
        if (pts.empty() || dist_sq_d(pts.back(), p) > kDupSq)
            pts.push_back(p);
    }
    while (pts.size() >= 2 && dist_sq_d(pts.front(), pts.back()) <= kDupSq)
        pts.pop_back();
    if (pts.size() < 3)
        return {};

    // Remove consecutive duplicate vertices and strictly interior collinear vertices.
    bool changed = true;
    while (changed && pts.size() >= 3) {
        changed = false;
        std::vector<ImVec2> next;
        next.reserve(pts.size());
        const std::size_t n = pts.size();
        for (std::size_t i = 0; i < n; ++i) {
            const ImVec2& a = pts[(i + n - 1) % n];
            const ImVec2& b = pts[i];
            const ImVec2& c = pts[(i + 1) % n];
            if (!next.empty() && dist_sq_d(next.back(), b) <= kDupSq) {
                changed = true;
                continue;
            }
            const double abx = static_cast<double>(b.x) - static_cast<double>(a.x);
            const double aby = static_cast<double>(b.y) - static_cast<double>(a.y);
            const double bcx = static_cast<double>(c.x) - static_cast<double>(b.x);
            const double bcy = static_cast<double>(c.y) - static_cast<double>(b.y);
            const double len_ab = std::sqrt(abx * abx + aby * aby);
            const double len_bc = std::sqrt(bcx * bcx + bcy * bcy);
            const double cr = std::fabs(abx * bcy - aby * bcx);
            const double dp = abx * bcx + aby * bcy;
            if (len_ab > 0.0 && len_bc > 0.0 &&
                cr <= 1e-6 * len_ab * len_bc && dp > 0.0) {
                changed = true;
                continue;
            }
            next.push_back(b);
        }
        while (next.size() >= 2 && dist_sq_d(next.front(), next.back()) <= kDupSq) {
            next.pop_back();
            changed = true;
        }
        pts.swap(next);
    }
    if (pts.size() < 3)
        return {};
    const double area2 = signed_area_2(pts);
    if (!std::isfinite(area2) || std::fabs(area2) < 1e-12)
        return {};
    return pts;
}

bool is_convex_cw(const std::vector<ImVec2>& poly) {
    const std::size_t n = poly.size();
    if (n < 3)
        return false;
    double total_turn = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        const ImVec2& a = poly[(i + n - 1) % n];
        const ImVec2& b = poly[i];
        const ImVec2& c = poly[(i + 1) % n];
        const double abx = static_cast<double>(b.x) - static_cast<double>(a.x);
        const double aby = static_cast<double>(b.y) - static_cast<double>(a.y);
        const double bcx = static_cast<double>(c.x) - static_cast<double>(b.x);
        const double bcy = static_cast<double>(c.y) - static_cast<double>(b.y);
        if ((abx == 0.0 && aby == 0.0) || (bcx == 0.0 && bcy == 0.0))
            return false;
        const double cr = abx * bcy - aby * bcx;
        if (cr < -1e-6)
            return false;
        const double dp = abx * bcx + aby * bcy;
        if (cr <= 0.0 && dp < 0.0)
            return false;
        total_turn += std::atan2(cr, dp);
    }
    return total_turn > 0.0 && std::fabs(std::fabs(total_turn) - kTwoPiD) < 0.05;
}

// Bridge a CCW hole contour into a CW outer contour using rightmost-vertex visibility.
bool bridge_hole_into_outer(std::vector<ImVec2>& outer, const std::vector<ImVec2>& hole) {
    const std::size_t n_outer = outer.size();
    const std::size_t n_hole = hole.size();
    if (n_outer < 3 || n_hole < 3)
        return false;

    // 1. Find rightmost vertex M of the hole (tie-break smallest y).
    std::size_t idx_m = 0;
    for (std::size_t i = 1; i < n_hole; ++i) {
        if (hole[i].x > hole[idx_m].x ||
            (hole[i].x == hole[idx_m].x && hole[i].y < hole[idx_m].y)) {
            idx_m = i;
        }
    }
    const ImVec2 m = hole[idx_m];

    // 2. Cast +x ray from M to find closest boundary intersection on outer.
    double best_ix = std::numeric_limits<double>::infinity();
    std::size_t best_edge = n_outer;
    int hit_vertex = -1;

    for (std::size_t i = 0; i < n_outer; ++i) {
        const std::size_t j = (i + 1) % n_outer;
        const ImVec2 a = outer[i];
        const ImVec2 b = outer[j];
        if ((a.y < m.y && b.y < m.y) || (a.y > m.y && b.y > m.y))
            continue;

        if (a.y == b.y) {
            if (a.y == m.y) {
                const double ax = a.x;
                const double bx = b.x;
                const double mx = m.x;
                if ((ax < mx - 1e-6 && bx > mx + 1e-6) ||
                    (bx < mx - 1e-6 && ax > mx + 1e-6)) {
                    if (mx < best_ix - 1e-6) {
                        best_ix = mx;
                        best_edge = i;
                        hit_vertex = -1;
                    }
                } else {
                    if (ax >= mx - 1e-6 && ax < best_ix - 1e-6) {
                        best_ix = ax;
                        best_edge = i;
                        hit_vertex = static_cast<int>(i);
                    }
                    if (bx >= mx - 1e-6 && bx < best_ix - 1e-6) {
                        best_ix = bx;
                        best_edge = i;
                        hit_vertex = static_cast<int>(j);
                    }
                }
            }
            continue;
        }

        const double t = (static_cast<double>(m.y) - a.y) / (static_cast<double>(b.y) - a.y);
        if (t < -1e-7 || t > 1.0 + 1e-7)
            continue;
        const double ix = static_cast<double>(a.x) + t * (static_cast<double>(b.x) - a.x);
        if (ix < static_cast<double>(m.x) - 1e-6)
            continue;

        int cand_v = -1;
        if (t <= 1e-6)
            cand_v = static_cast<int>(i);
        else if (t >= 1.0 - 1e-6)
            cand_v = static_cast<int>(j);

        if (ix < best_ix - 1e-6) {
            best_ix = ix;
            best_edge = i;
            hit_vertex = cand_v;
        } else if (std::fabs(ix - best_ix) <= 1e-6 && cand_v >= 0) {
            const std::size_t cv = static_cast<std::size_t>(cand_v);
            const ImVec2 vp = outer[(cv + n_outer - 1) % n_outer];
            const ImVec2 vn = outer[(cv + 1) % n_outer];
            if (is_in_interior_cone_cw(vp, outer[cv], vn, m)) {
                best_ix = ix;
                best_edge = i;
                hit_vertex = cand_v;
            }
        }
    }

    if (best_edge == n_outer)
        return false;

    auto choose_best_copy = [&](std::size_t idx) -> std::size_t {
        const ImVec2 target = outer[idx];
        const ImVec2 probe = (dist_sq_d(target, m) <= 1e-10)
            ? hole[(idx_m + 1) % n_hole]
            : m;
        for (std::size_t k = 0; k < n_outer; ++k) {
            if (dist_sq_d(outer[k], target) <= 1e-10) {
                const ImVec2 vp = outer[(k + n_outer - 1) % n_outer];
                const ImVec2 vn = outer[(k + 1) % n_outer];
                if (is_in_interior_cone_cw(vp, outer[k], vn, probe))
                    return k;
            }
        }
        return idx;
    };

    // Direct splice when rightmost hole vertex M lies strictly inside an outer edge.
    if (hit_vertex < 0 && std::fabs(best_ix - static_cast<double>(m.x)) <= 1e-6) {
        std::vector<ImVec2> merged;
        merged.reserve(n_outer + n_hole + 1);
        for (std::size_t i = 0; i <= best_edge; ++i)
            merged.push_back(outer[i]);
        for (std::size_t k = 0; k < n_hole; ++k)
            merged.push_back(hole[(idx_m + k) % n_hole]);
        merged.push_back(hole[idx_m]);
        for (std::size_t i = best_edge + 1; i < n_outer; ++i)
            merged.push_back(outer[i]);
        outer.swap(merged);
        return true;
    }

    std::size_t best_v = 0;
    if (hit_vertex >= 0) {
        best_v = choose_best_copy(static_cast<std::size_t>(hit_vertex));
    } else {
        const std::size_t i0 = best_edge;
        const std::size_t i1 = (best_edge + 1) % n_outer;
        const std::size_t idx_p = (outer[i0].x >= outer[i1].x) ? i0 : i1;
        const ImVec2 p_cand = outer[idx_p];
        const ImVec2 i_pt(static_cast<float>(best_ix), m.y);

        bool found_reflex = false;
        std::size_t best_reflex = idx_p;
        double best_tan = std::numeric_limits<double>::infinity();
        double best_d2 = std::numeric_limits<double>::infinity();

        for (std::size_t k = 0; k < n_outer; ++k) {
            if (k == idx_p)
                continue;
            const ImVec2 r = outer[k];
            if (static_cast<double>(r.x) < static_cast<double>(m.x) - 1e-6)
                continue;
            if (dist_sq_d(r, m) <= 1e-10 || dist_sq_d(r, p_cand) <= 1e-10)
                continue;
            const ImVec2 rp = outer[(k + n_outer - 1) % n_outer];
            const ImVec2 rn = outer[(k + 1) % n_outer];
            // Only reflex vertices can obstruct visibility inside triangle (M, I, P).
            if (cross2d(rp, r, rn) > 1e-7)
                continue;
            if (!point_in_triangle_unoriented(r, m, i_pt, p_cand, 1e-6))
                continue;
            if (!is_in_interior_cone_cw(rp, r, rn, m))
                continue;

            const double dx = std::max(1e-9, static_cast<double>(r.x) - m.x);
            const double dy = std::fabs(static_cast<double>(r.y) - m.y);
            const double tan_angle = dy / dx;
            const double d2 = dist_sq_d(m, r);
            if (!found_reflex || tan_angle < best_tan - 1e-9 ||
                (std::fabs(tan_angle - best_tan) <= 1e-9 && d2 < best_d2)) {
                found_reflex = true;
                best_reflex = k;
                best_tan = tan_angle;
                best_d2 = d2;
            }
        }
        best_v = choose_best_copy(found_reflex ? best_reflex : idx_p);
    }

    // 3. Splice hole into outer at (best_v, idx_m).
    std::vector<ImVec2> merged;
    merged.reserve(n_outer + n_hole + 2);
    if (dist_sq_d(outer[best_v], m) <= 1e-10) {
        for (std::size_t i = 0; i <= best_v; ++i)
            merged.push_back(outer[i]);
        for (std::size_t k = 1; k < n_hole; ++k)
            merged.push_back(hole[(idx_m + k) % n_hole]);
        for (std::size_t i = best_v; i < n_outer; ++i)
            merged.push_back(outer[i]);
    } else {
        for (std::size_t i = 0; i <= best_v; ++i)
            merged.push_back(outer[i]);
        for (std::size_t k = 0; k < n_hole; ++k)
            merged.push_back(hole[(idx_m + k) % n_hole]);
        merged.push_back(hole[idx_m]);
        for (std::size_t i = best_v; i < n_outer; ++i)
            merged.push_back(outer[i]);
    }
    outer.swap(merged);
    return true;
}

struct TriIndex {
    std::size_t i0;
    std::size_t i1;
    std::size_t i2;
};

void triangulate_simple_cw(const std::vector<ImVec2>& poly, std::vector<TriIndex>& out_tris) {
    const std::size_t n = poly.size();
    if (n < 3)
        return;

    // Fast path for convex contours (rects, circles, ellipses).
    if (is_convex_cw(poly)) {
        out_tris.reserve(out_tris.size() + (n - 2));
        for (std::size_t i = 1; i + 1 < n; ++i) {
            if (cross2d(poly[0], poly[i], poly[i + 1]) > 1e-7)
                out_tris.push_back(TriIndex{0, i, i + 1});
        }
        return;
    }

    std::vector<int> prev(n);
    std::vector<int> next(n);
    std::vector<unsigned char> alive(n, 1);
    std::vector<unsigned char> is_reflex(n, 0);
    std::vector<unsigned char> is_dup(n, 0);
    for (std::size_t i = 0; i < n; ++i) {
        prev[i] = static_cast<int>((i + n - 1) % n);
        next[i] = static_cast<int>((i + 1) % n);
    }

    // Mark vertices that coincide with another vertex (such as hole bridge endpoints)
    // so ear validation always checks them even when locally convex.
    {
        std::vector<int> order(n);
        for (std::size_t i = 0; i < n; ++i)
            order[i] = static_cast<int>(i);
        std::sort(order.begin(), order.end(), [&](int u, int v) {
            if (poly[u].x != poly[v].x)
                return poly[u].x < poly[v].x;
            return poly[u].y < poly[v].y;
        });
        for (std::size_t i = 0; i < n; ++i) {
            const int u = order[i];
            const std::size_t j_end = std::min(n, i + 33u);
            for (std::size_t j = i + 1; j < j_end; ++j) {
                const int v = order[j];
                if (static_cast<double>(poly[v].x) - static_cast<double>(poly[u].x) > 1e-5)
                    break;
                if (poly[v].x == poly[u].x &&
                    static_cast<double>(poly[v].y) - static_cast<double>(poly[u].y) > 1e-5) {
                    break;
                }
                if (dist_sq_d(poly[u], poly[v]) <= 1e-10) {
                    is_dup[u] = 1;
                    is_dup[v] = 1;
                }
            }
        }
    }

    // Spatial X-bins over active reflex and coincident vertices.
    constexpr int kBins = 64;
    double poly_min_x = static_cast<double>(poly[0].x);
    double poly_max_x = poly_min_x;
    for (std::size_t i = 1; i < n; ++i) {
        const double x = static_cast<double>(poly[i].x);
        if (x < poly_min_x) poly_min_x = x;
        if (x > poly_max_x) poly_max_x = x;
    }
    const double x_span = poly_max_x - poly_min_x;
    auto x_to_bin = [&](double x) -> int {
        if (!(x_span > 0.0) || !std::isfinite(x_span))
            return 0;
        const double t = (x - poly_min_x) / x_span;
        if (!(t > 0.0))
            return 0;
        if (t >= 1.0)
            return kBins - 1;
        return static_cast<int>(t * static_cast<double>(kBins));
    };

    int bin_head[kBins];
    for (int b = 0; b < kBins; ++b)
        bin_head[b] = -1;
    std::vector<int> s_prev(n, -1);
    std::vector<int> s_next(n, -1);
    std::vector<int> s_bin(n, -1);
    std::vector<unsigned char> in_suspect(n, 0);

    auto suspect_add = [&](int v) {
        if (in_suspect[v])
            return;
        const int b = x_to_bin(static_cast<double>(poly[v].x));
        s_bin[v] = b;
        s_prev[v] = -1;
        s_next[v] = bin_head[b];
        if (bin_head[b] != -1)
            s_prev[bin_head[b]] = v;
        bin_head[b] = v;
        in_suspect[v] = 1;
    };

    auto suspect_remove = [&](int v) {
        if (!in_suspect[v])
            return;
        const int b = s_bin[v];
        const int sp = s_prev[v];
        const int sn = s_next[v];
        if (sp != -1)
            s_next[sp] = sn;
        else
            bin_head[b] = sn;
        if (sn != -1)
            s_prev[sn] = sp;
        s_prev[v] = -1;
        s_next[v] = -1;
        s_bin[v] = -1;
        in_suspect[v] = 0;
    };

    auto update_vertex_reflex = [&](int v) {
        if (!alive[v]) {
            is_reflex[v] = 0;
            suspect_remove(v);
            return;
        }
        const bool reflex = (cross2d(poly[prev[v]], poly[v], poly[next[v]]) <= 1e-7);
        is_reflex[v] = reflex ? 1 : 0;
        if (reflex || is_dup[v])
            suspect_add(v);
        else
            suspect_remove(v);
    };

    for (std::size_t i = 0; i < n; ++i)
        update_vertex_reflex(static_cast<int>(i));

    auto remove_node = [&](int idx, int& head, int& remaining) {
        const int p = prev[idx];
        const int nx = next[idx];
        next[p] = nx;
        prev[nx] = p;
        alive[idx] = 0;
        is_reflex[idx] = 0;
        suspect_remove(idx);
        if (head == idx)
            head = nx;
        --remaining;
        if (remaining >= 3) {
            update_vertex_reflex(p);
            update_vertex_reflex(nx);
        }
    };

    auto is_fold_node = [&](int v) -> bool {
        if (!alive[v])
            return false;
        const int ia = prev[v];
        const int ic = next[v];
        return dist_sq_d(poly[ia], poly[ic]) <= 1e-10 ||
               dist_sq_d(poly[ia], poly[v]) <= 1e-10 ||
               dist_sq_d(poly[v], poly[ic]) <= 1e-10;
    };

    std::vector<int> fold_stack;
    auto drain_folds = [&](int& head, int& remaining, int& curr) {
        while (!fold_stack.empty() && remaining > 3) {
            const int v = fold_stack.back();
            fold_stack.pop_back();
            if (!alive[v] || !is_fold_node(v))
                continue;
            const int p = prev[v];
            const int nx = next[v];
            remove_node(v, head, remaining);
            if (curr == v)
                curr = nx;
            fold_stack.push_back(p);
            fold_stack.push_back(nx);
        }
        fold_stack.clear();
    };

    const std::size_t max_probes = std::min<std::size_t>(n * 64u + 4096u, 500000u);
    std::size_t probes = 0;
    bool budget_exceeded = false;

    auto is_valid_ear = [&](int curr) -> bool {
        if (is_reflex[curr])
            return false;
        const int ia = prev[curr];
        const int ic = next[curr];
        const ImVec2 a = poly[ia];
        const ImVec2 b = poly[curr];
        const ImVec2 c = poly[ic];
        if (cross2d(a, b, c) <= 1e-7)
            return false;

        const double min_x = std::min(static_cast<double>(a.x),
                                      std::min(static_cast<double>(b.x), static_cast<double>(c.x))) - 1e-4;
        const double max_x = std::max(static_cast<double>(a.x),
                                      std::max(static_cast<double>(b.x), static_cast<double>(c.x))) + 1e-4;
        const double min_y = std::min(static_cast<double>(a.y),
                                      std::min(static_cast<double>(b.y), static_cast<double>(c.y))) - 1e-4;
        const double max_y = std::max(static_cast<double>(a.y),
                                      std::max(static_cast<double>(b.y), static_cast<double>(c.y))) + 1e-4;

        const int b0 = x_to_bin(min_x);
        const int b1 = x_to_bin(max_x);
        for (int bin = b0; bin <= b1; ++bin) {
            for (int p = bin_head[bin]; p != -1; p = s_next[p]) {
                if (p == ia || p == curr || p == ic)
                    continue;
                if (++probes > max_probes) {
                    budget_exceeded = true;
                    return false;
                }
                const ImVec2 pt = poly[p];
                const double ptx = static_cast<double>(pt.x);
                const double pty = static_cast<double>(pt.y);
                if (ptx < min_x || ptx > max_x || pty < min_y || pty > max_y)
                    continue;
                const bool same_a = dist_sq_d(pt, a) <= 1e-10;
                const bool same_b = dist_sq_d(pt, b) <= 1e-10;
                const bool same_c = dist_sq_d(pt, c) <= 1e-10;
                if (same_a) {
                    const ImVec2 pp = poly[prev[p]];
                    const ImVec2 pn = poly[next[p]];
                    if ((cross2d(c, a, pp) > 1e-6 && cross2d(a, b, pp) > 1e-6) ||
                        (cross2d(c, a, pn) > 1e-6 && cross2d(a, b, pn) > 1e-6)) {
                        return false;
                    }
                } else if (same_b) {
                    const ImVec2 pp = poly[prev[p]];
                    const ImVec2 pn = poly[next[p]];
                    if ((cross2d(a, b, pp) > 1e-6 && cross2d(b, c, pp) > 1e-6) ||
                        (cross2d(a, b, pn) > 1e-6 && cross2d(b, c, pn) > 1e-6) ||
                        (dist_sq_d(pp, c) <= 1e-10 && dist_sq_d(pn, a) <= 1e-10)) {
                        return false;
                    }
                } else if (same_c) {
                    const ImVec2 pp = poly[prev[p]];
                    const ImVec2 pn = poly[next[p]];
                    if ((cross2d(b, c, pp) > 1e-6 && cross2d(c, a, pp) > 1e-6) ||
                        (cross2d(b, c, pn) > 1e-6 && cross2d(c, a, pn) > 1e-6)) {
                        return false;
                    }
                } else {
                    if (point_in_triangle_cw(pt, a, b, c, 1e-6))
                        return false;
                }
            }
        }
        return true;
    };

    int head = 0;
    int remaining = static_cast<int>(n);
    int curr = head;

    for (std::size_t i = 0; i < n; ++i) {
        if (is_fold_node(static_cast<int>(i)))
            fold_stack.push_back(static_cast<int>(i));
    }
    drain_folds(head, remaining, curr);

    int guard = 0;
    const int max_steps = remaining * 3 + 16;

    while (remaining > 3 && !budget_exceeded) {
        bool clipped = false;
        int iter = curr;
        for (int k = 0; k < remaining; ++k) {
            if (++probes > max_probes) {
                budget_exceeded = true;
                break;
            }
            if (is_valid_ear(iter)) {
                const int ia = prev[iter];
                const int ic = next[iter];
                out_tris.push_back(TriIndex{
                    static_cast<std::size_t>(ia),
                    static_cast<std::size_t>(iter),
                    static_cast<std::size_t>(ic),
                });
                remove_node(iter, head, remaining);
                curr = ic;
                fold_stack.push_back(ia);
                fold_stack.push_back(ic);
                drain_folds(head, remaining, curr);
                clipped = true;
                break;
            }
            if (budget_exceeded)
                break;
            iter = next[iter];
        }

        if (budget_exceeded)
            break;

        if (clipped) {
            if (++guard > max_steps)
                break;
            continue;
        }

        // Pass 1: prune degenerate zero-area / folded vertices (e.g. collinear or a == c).
        bool pruned = false;
        iter = head;
        for (int k = 0; k < remaining; ++k) {
            if (++probes > max_probes) {
                budget_exceeded = true;
                break;
            }
            const int ia = prev[iter];
            const int ic = next[iter];
            if (dist_sq_d(poly[ia], poly[ic]) <= 1e-10 ||
                dist_sq_d(poly[ia], poly[iter]) <= 1e-10 ||
                dist_sq_d(poly[iter], poly[ic]) <= 1e-10 ||
                std::fabs(cross2d(poly[ia], poly[iter], poly[ic])) <= 1e-7) {
                const int nxt = next[iter];
                remove_node(iter, head, remaining);
                curr = nxt;
                fold_stack.push_back(ia);
                fold_stack.push_back(ic);
                drain_folds(head, remaining, curr);
                pruned = true;
                break;
            }
            iter = next[iter];
        }
        if (budget_exceeded)
            break;
        if (pruned)
            continue;

        // Pass 2: fallback on self-intersecting / near-degenerate input — pick sharpest convex tip.
        int best_node = -1;
        double best_area = std::numeric_limits<double>::infinity();
        iter = head;
        for (int k = 0; k < remaining; ++k) {
            if (++probes > max_probes) {
                budget_exceeded = true;
                break;
            }
            const int ia = prev[iter];
            const int ic = next[iter];
            const double area = cross2d(poly[ia], poly[iter], poly[ic]);
            if (area > 0.0 && area < best_area) {
                best_area = area;
                best_node = iter;
            }
            iter = next[iter];
        }
        if (budget_exceeded)
            break;
        if (best_node < 0)
            best_node = head;
        const int ia = prev[best_node];
        const int ic = next[best_node];
        if (cross2d(poly[ia], poly[best_node], poly[ic]) > 1e-7) {
            out_tris.push_back(TriIndex{
                static_cast<std::size_t>(ia),
                static_cast<std::size_t>(best_node),
                static_cast<std::size_t>(ic),
            });
        }
        remove_node(best_node, head, remaining);
        curr = ic;
        fold_stack.push_back(ia);
        fold_stack.push_back(ic);
        drain_folds(head, remaining, curr);
    }

    if (budget_exceeded && remaining > 3) {
        // Bounded O(n) fan fallback when probe budget is exhausted on pathological contours.
        const int anchor = head;
        int a = next[anchor];
        int b = next[a];
        while (b != anchor) {
            if (cross2d(poly[anchor], poly[a], poly[b]) > 1e-7) {
                out_tris.push_back(TriIndex{
                    static_cast<std::size_t>(anchor),
                    static_cast<std::size_t>(a),
                    static_cast<std::size_t>(b),
                });
            }
            a = b;
            b = next[b];
        }
        return;
    }

    if (remaining == 3) {
        const int a = head;
        const int b = next[a];
        const int c = next[b];
        if (cross2d(poly[a], poly[b], poly[c]) > 1e-7) {
            out_tris.push_back(TriIndex{
                static_cast<std::size_t>(a),
                static_cast<std::size_t>(b),
                static_cast<std::size_t>(c),
            });
        }
    }
}

// Decode one UTF-8 codepoint from [p, end), advancing p by at least 1 byte.
std::uint32_t decode_utf8(const char*& p, const char* end) {
    if (p >= end)
        return 0;
    const unsigned char b0 = static_cast<unsigned char>(*p++);
    if (b0 < 0x80u)
        return b0;
    if ((b0 & 0xE0u) == 0xC0u) {
        if (p < end && (static_cast<unsigned char>(*p) & 0xC0u) == 0x80u) {
            const std::uint32_t cp =
                (static_cast<std::uint32_t>(b0 & 0x1Fu) << 6) |
                static_cast<std::uint32_t>(static_cast<unsigned char>(*p++) & 0x3Fu);
            if (cp >= 0x80u)
                return cp;
        }
        return 0xFFFDu;
    }
    if ((b0 & 0xF0u) == 0xE0u) {
        if ((end - p) >= 2 &&
            (static_cast<unsigned char>(p[0]) & 0xC0u) == 0x80u &&
            (static_cast<unsigned char>(p[1]) & 0xC0u) == 0x80u) {
            const std::uint32_t cp =
                (static_cast<std::uint32_t>(b0 & 0x0Fu) << 12) |
                (static_cast<std::uint32_t>(static_cast<unsigned char>(p[0]) & 0x3Fu) << 6) |
                static_cast<std::uint32_t>(static_cast<unsigned char>(p[1]) & 0x3Fu);
            p += 2;
            if (cp >= 0x800u && (cp < 0xD800u || cp > 0xDFFFu))
                return cp;
        }
        return 0xFFFDu;
    }
    if ((b0 & 0xF8u) == 0xF0u) {
        if ((end - p) >= 3 &&
            (static_cast<unsigned char>(p[0]) & 0xC0u) == 0x80u &&
            (static_cast<unsigned char>(p[1]) & 0xC0u) == 0x80u &&
            (static_cast<unsigned char>(p[2]) & 0xC0u) == 0x80u) {
            const std::uint32_t cp =
                (static_cast<std::uint32_t>(b0 & 0x07u) << 18) |
                (static_cast<std::uint32_t>(static_cast<unsigned char>(p[0]) & 0x3Fu) << 12) |
                (static_cast<std::uint32_t>(static_cast<unsigned char>(p[1]) & 0x3Fu) << 6) |
                static_cast<std::uint32_t>(static_cast<unsigned char>(p[2]) & 0x3Fu);
            p += 3;
            if (cp >= 0x10000u && cp <= 0x10FFFFu)
                return cp;
        }
        return 0xFFFDu;
    }
    return 0xFFFDu;
}

inline ImWchar to_imgui_wchar(std::uint32_t cp) {
    if constexpr (sizeof(ImWchar) == 2) {
        if (cp > 0xFFFFu)
            return static_cast<ImWchar>(0xFFFDu);
    }
    return static_cast<ImWchar>(cp);
}

int compute_arc_steps(double screen_radius, float abs_delta) {
    if (!std::isfinite(abs_delta) || abs_delta <= 0.0f)
        return 1;
    const double abs_delta_d = static_cast<double>(abs_delta);
    const int min_steps = std::max(1, static_cast<int>(std::ceil(abs_delta_d / kQuarterPiD)));
    if (!std::isfinite(screen_radius))
        return std::max(min_steps, 512);
    const double r = std::max(1.0, screen_radius);
    double max_step = kQuarterPiD;
    if (r > static_cast<double>(kFlatnessTolPx)) {
        const double ratio = static_cast<double>(kFlatnessTolPx) / r;
        const double cos_val = std::max(-1.0, std::min(1.0, 1.0 - ratio));
        double dtheta = 2.0 * std::acos(cos_val);
        if (dtheta <= 0.0) {
            // Preserve precision for extreme radii where 1.0 - ratio rounds to 1.0 in double.
            const double half_sin = std::min(1.0, std::sqrt(0.5 * ratio));
            dtheta = 4.0 * std::asin(half_sin);
        }
        if (std::isfinite(dtheta) && dtheta > 0.0)
            max_step = std::min(max_step, dtheta);
    }
    const double steps_d = std::ceil(abs_delta_d / max_step);
    const int steps = (std::isfinite(steps_d) && steps_d < 512.0) ? static_cast<int>(steps_d) : 512;
    return std::max(min_steps, std::min(512, steps));
}

int compute_round_steps(double radius, float abs_angle) {
    if (!std::isfinite(abs_angle) || abs_angle <= 1e-4f)
        return 1;
    if (!std::isfinite(radius))
        return 64;
    const double r = std::max(1.0, radius);
    const double abs_angle_d = static_cast<double>(abs_angle);
    double max_step = kQuarterPiD;
    if (r > static_cast<double>(kFlatnessTolPx)) {
        const double ratio = static_cast<double>(kFlatnessTolPx) / r;
        const double cos_val = std::max(-1.0, std::min(1.0, 1.0 - ratio));
        double dtheta = 2.0 * std::acos(cos_val);
        if (dtheta <= 0.0) {
            const double half_sin = std::min(1.0, std::sqrt(0.5 * ratio));
            dtheta = 4.0 * std::asin(half_sin);
        }
        if (std::isfinite(dtheta) && dtheta > 0.0)
            max_step = std::min(max_step, dtheta);
    }
    const double steps_d = std::ceil(abs_angle_d / max_step);
    const int steps = (std::isfinite(steps_d) && steps_d < 64.0) ? static_cast<int>(steps_d) : 64;
    return std::max(2, std::min(64, steps));
}

inline ImVec2 rotate_vec(ImVec2 v, float angle) {
    const float cs = std::cos(angle);
    const float sn = std::sin(angle);
    return ImVec2(v.x * cs - v.y * sn, v.x * sn + v.y * cs);
}

struct ScopedDrawListTexture {
    ImDrawList* dl = nullptr;
    int base_size = 0;

    ScopedDrawListTexture(ImDrawList* draw_list, ImTextureRef tex_ref)
        : dl(draw_list) {
        if (dl != nullptr) {
            base_size = dl->_TextureStack.Size;
            dl->PushTexture(tex_ref);
        }
    }

    ~ScopedDrawListTexture() {
        if (dl != nullptr && dl->_TextureStack.Size > base_size)
            dl->PopTexture();
    }

    ScopedDrawListTexture(const ScopedDrawListTexture&) = delete;
    ScopedDrawListTexture& operator=(const ScopedDrawListTexture&) = delete;
};

void capture_draw_list_cursors(
    const ImDrawList* dl,
    int* out_vtx_size,
    int* out_idx_size,
    int* out_cmd_size,
    unsigned int* out_tail_elem_count,
    ImDrawCmd* out_tail_cmd,
    unsigned int* out_vtx_current_idx,
    int* out_vtx_write_offset,
    int* out_idx_write_offset,
    ImDrawCmdHeader* out_cmd_header,
    int* out_clip_stack_size,
    int* out_tex_stack_size) {
    *out_vtx_size = dl->VtxBuffer.Size;
    *out_idx_size = dl->IdxBuffer.Size;
    *out_cmd_size = dl->CmdBuffer.Size;
    if (dl->CmdBuffer.Size > 0) {
        *out_tail_cmd = dl->CmdBuffer[dl->CmdBuffer.Size - 1];
        *out_tail_elem_count = out_tail_cmd->ElemCount;
    } else {
        *out_tail_cmd = ImDrawCmd{};
        *out_tail_elem_count = 0;
    }
    *out_vtx_current_idx = dl->_VtxCurrentIdx;
    if (dl->_VtxWritePtr != nullptr && dl->VtxBuffer.Data != nullptr) {
        const std::ptrdiff_t off = dl->_VtxWritePtr - dl->VtxBuffer.Data;
        *out_vtx_write_offset = (off >= 0 && off <= dl->VtxBuffer.Size)
            ? static_cast<int>(off)
            : dl->VtxBuffer.Size;
    } else {
        *out_vtx_write_offset = -1;
    }
    if (dl->_IdxWritePtr != nullptr && dl->IdxBuffer.Data != nullptr) {
        const std::ptrdiff_t off = dl->_IdxWritePtr - dl->IdxBuffer.Data;
        *out_idx_write_offset = (off >= 0 && off <= dl->IdxBuffer.Size)
            ? static_cast<int>(off)
            : dl->IdxBuffer.Size;
    } else {
        *out_idx_write_offset = -1;
    }
    *out_cmd_header = dl->_CmdHeader;
    *out_clip_stack_size = dl->_ClipRectStack.Size;
    *out_tex_stack_size = dl->_TextureStack.Size;
}

void restore_draw_list_cursors(
    ImDrawList* dl,
    int vtx_size,
    int idx_size,
    int cmd_size,
    unsigned int tail_elem_count,
    const ImDrawCmd& tail_cmd,
    unsigned int vtx_current_idx,
    int vtx_write_offset,
    int idx_write_offset,
    const ImDrawCmdHeader& cmd_header,
    int clip_stack_size,
    int tex_stack_size) {
    while (dl->_TextureStack.Size > tex_stack_size)
        dl->PopTexture();
    while (dl->_ClipRectStack.Size > clip_stack_size)
        dl->PopClipRect();

    if (vtx_size >= 0 && vtx_size <= dl->VtxBuffer.Size)
        dl->VtxBuffer.resize(vtx_size);
    if (idx_size >= 0 && idx_size <= dl->IdxBuffer.Size)
        dl->IdxBuffer.resize(idx_size);

    dl->_VtxCurrentIdx = vtx_current_idx;
    if (dl->VtxBuffer.Data != nullptr && vtx_write_offset >= 0 &&
        vtx_write_offset <= dl->VtxBuffer.Size) {
        dl->_VtxWritePtr = dl->VtxBuffer.Data + vtx_write_offset;
    } else {
        dl->_VtxWritePtr = (dl->VtxBuffer.Size > 0 && dl->VtxBuffer.Data != nullptr)
            ? (dl->VtxBuffer.Data + dl->VtxBuffer.Size)
            : nullptr;
    }
    if (dl->IdxBuffer.Data != nullptr && idx_write_offset >= 0 &&
        idx_write_offset <= dl->IdxBuffer.Size) {
        dl->_IdxWritePtr = dl->IdxBuffer.Data + idx_write_offset;
    } else {
        dl->_IdxWritePtr = (dl->IdxBuffer.Size > 0 && dl->IdxBuffer.Data != nullptr)
            ? (dl->IdxBuffer.Data + dl->IdxBuffer.Size)
            : nullptr;
    }

    ImDrawCmdHeader restored_header = cmd_header;
    if (dl->_ClipRectStack.Size < clip_stack_size) {
        restored_header.ClipRect = (dl->_ClipRectStack.Size > 0)
            ? dl->_ClipRectStack.Data[dl->_ClipRectStack.Size - 1]
            : (dl->_Data != nullptr ? dl->_Data->ClipRectFullscreen : cmd_header.ClipRect);
    }
    if (dl->_TextureStack.Size < tex_stack_size) {
        restored_header.TexRef = (dl->_TextureStack.Size > 0)
            ? dl->_TextureStack.Data[dl->_TextureStack.Size - 1]
            : ImTextureRef();
    }
    dl->_CmdHeader = restored_header;

    if (cmd_size > 0) {
        if (dl->CmdBuffer.Size >= cmd_size) {
            dl->CmdBuffer.resize(cmd_size);
        } else if (dl->CmdBuffer.Size == cmd_size - 1) {
            dl->CmdBuffer.push_back(tail_cmd);
        }
        if (dl->CmdBuffer.Size == cmd_size) {
            ImDrawCmd& tail = dl->CmdBuffer[cmd_size - 1];
            tail = tail_cmd;
            tail.ElemCount = tail_elem_count;
            if (dl->_ClipRectStack.Size < clip_stack_size)
                tail.ClipRect = dl->_CmdHeader.ClipRect;
            if (dl->_TextureStack.Size < tex_stack_size)
                tail.TexRef = dl->_CmdHeader.TexRef;
        }
    } else {
        dl->CmdBuffer.resize(0);
    }
}

}  // namespace

// ---- Affine2D ---------------------------------------------------------------

Affine2D Affine2D::identity() {
    return Affine2D{};
}

Affine2D Affine2D::translation(float dx, float dy) {
    return Affine2D{1.0f, 0.0f, 0.0f, 1.0f, dx, dy};
}

Affine2D Affine2D::rotation(float radians) {
    const float cs = std::cos(radians);
    const float sn = std::sin(radians);
    return Affine2D{cs, sn, -sn, cs, 0.0f, 0.0f};
}

Affine2D Affine2D::scaling(float sx, float sy) {
    return Affine2D{sx, 0.0f, 0.0f, sy, 0.0f, 0.0f};
}

Affine2D Affine2D::multiply(const Affine2D& rhs) const {
    return Affine2D{
        a * rhs.a + c * rhs.b,
        b * rhs.a + d * rhs.b,
        a * rhs.c + c * rhs.d,
        b * rhs.c + d * rhs.d,
        a * rhs.tx + c * rhs.ty + tx,
        b * rhs.tx + d * rhs.ty + ty,
    };
}

ImVec2 Affine2D::apply(float lx, float ly) const {
    return ImVec2(a * lx + c * ly + tx, b * lx + d * ly + ty);
}

float Affine2D::determinant() const {
    return a * d - b * c;
}

bool Affine2D::invert(Affine2D* out) const {
    const double det = static_cast<double>(a) * static_cast<double>(d) -
                       static_cast<double>(b) * static_cast<double>(c);
    if (!std::isfinite(det) || std::fabs(det) < 1e-12)
        return false;
    const double inv = 1.0 / det;
    if (out) {
        out->a = static_cast<float>(static_cast<double>(d) * inv);
        out->b = static_cast<float>(-static_cast<double>(b) * inv);
        out->c = static_cast<float>(-static_cast<double>(c) * inv);
        out->d = static_cast<float>(static_cast<double>(a) * inv);
        out->tx = static_cast<float>((static_cast<double>(c) * static_cast<double>(ty) -
                                      static_cast<double>(d) * static_cast<double>(tx)) * inv);
        out->ty = static_cast<float>((static_cast<double>(b) * static_cast<double>(tx) -
                                      static_cast<double>(a) * static_cast<double>(ty)) * inv);
        if (!std::isfinite(out->a) || !std::isfinite(out->b) ||
            !std::isfinite(out->c) || !std::isfinite(out->d) ||
            !std::isfinite(out->tx) || !std::isfinite(out->ty)) {
            return false;
        }
    }
    return true;
}

ImVec2 Affine2D::apply_inverse(float sx, float sy) const {
    Affine2D inv;
    if (!invert(&inv))
        return ImVec2(0.0f, 0.0f);
    const ImVec2 res = inv.apply(sx, sy);
    if (!is_finite_pt(res.x, res.y))
        return ImVec2(0.0f, 0.0f);
    return res;
}

float Affine2D::scale_metric() const {
    const double sum_sq =
        static_cast<double>(a) * static_cast<double>(a) +
        static_cast<double>(b) * static_cast<double>(b) +
        static_cast<double>(c) * static_cast<double>(c) +
        static_cast<double>(d) * static_cast<double>(d);
    if (!std::isfinite(sum_sq) || sum_sq <= 0.0)
        return 0.0f;
    const double m = std::sqrt(0.5 * sum_sq);
    if (!std::isfinite(m))
        return 0.0f;
    const float mf = static_cast<float>(m);
    return std::isfinite(mf) ? mf : 0.0f;
}

// ---- VectorSurface lifecycle ------------------------------------------------

VectorSurface::~VectorSurface() {
    unwind();
}

void VectorSurface::begin(
    ImDrawList* dl,
    ImVec2 clip_min,
    ImVec2 clip_max,
    ImVec2 origin,
    const VectorPointerScreen& pointer) {
    if (active_)
        unwind();

    const bool finite_origin = is_finite_pt(origin.x, origin.y);
    const bool finite_clip = is_finite_pt(clip_min.x, clip_min.y) &&
                             is_finite_pt(clip_max.x, clip_max.y);
    const ImVec2 safe_origin = finite_origin ? origin : ImVec2(0.0f, 0.0f);
    const ImVec2 safe_clip_min = finite_clip ? clip_min : ImVec2(0.0f, 0.0f);
    const ImVec2 safe_clip_max = finite_clip ? clip_max : ImVec2(0.0f, 0.0f);

    dl_ = dl;
    clip_min_ = safe_clip_min;
    clip_max_ = safe_clip_max;
    origin_ = safe_origin;
    pointer_ = pointer;

    pointer_inside_clip_ = finite_clip && pointer.hit_enabled &&
        safe_clip_max.x > safe_clip_min.x && safe_clip_max.y > safe_clip_min.y &&
        is_finite_pt(pointer.screen_pos.x, pointer.screen_pos.y) &&
        pointer.screen_pos.x >= safe_clip_min.x && pointer.screen_pos.x <= safe_clip_max.x &&
        pointer.screen_pos.y >= safe_clip_min.y && pointer.screen_pos.y <= safe_clip_max.y;

    live_hit_id_.clear();
    last_error_.clear();
    primitives_ = 0;
    peak_path_points_ = 0;
    peak_subpaths_ = 0;
    peak_transform_depth_ = 0;
    vertices_emitted_ = 0;
    triangles_emitted_ = 0;

    transform_stack_.clear();
    root_transform_ = Affine2D::translation(safe_origin.x, safe_origin.y);
    current_transform_ = root_transform_;

    subpaths_.clear();
    total_path_points_ = 0;
    scratch_subpaths_.clear();
    batch_verts_.clear();
    batch_indices_.clear();
    last_emit_source_ = LastEmitSource::None;
    last_emit_was_fill_ = false;

    active_ = true;
    clip_pushed_ = false;
    clip_stack_base_ = 0;
    entry_dl_snapshot_ = DrawListSnapshot{};
    if (dl_ != nullptr) {
        entry_dl_snapshot_.valid = true;
        capture_draw_list_cursors(
            dl_,
            &entry_dl_snapshot_.vtx_buffer_size,
            &entry_dl_snapshot_.idx_buffer_size,
            &entry_dl_snapshot_.cmd_buffer_size,
            &entry_dl_snapshot_.tail_cmd_elem_count,
            &entry_dl_snapshot_.tail_cmd,
            &entry_dl_snapshot_.vtx_current_idx,
            &entry_dl_snapshot_.vtx_write_offset,
            &entry_dl_snapshot_.idx_write_offset,
            &entry_dl_snapshot_.cmd_header,
            &entry_dl_snapshot_.clip_rect_stack_size,
            &entry_dl_snapshot_.texture_stack_size);

        if (dl_->CmdBuffer.Size == 0)
            dl_->AddDrawCmd();
        const ImVec2 safe_max(
            std::max(safe_clip_min.x, safe_clip_max.x),
            std::max(safe_clip_min.y, safe_clip_max.y));
        clip_stack_base_ = dl_->_ClipRectStack.Size;
        const bool intersect = (dl_->_ClipRectStack.Size > 0);
        dl_->PushClipRect(safe_clip_min, safe_max, intersect);
        clip_pushed_ = true;
    }
}

void VectorSurface::flush() {
    if (active_)
        flush_batch();
}

std::string VectorSurface::finish() {
    flush_batch();
    std::string hit = live_hit_id_;
    unwind();
    return hit;
}

void VectorSurface::unwind() {
    batch_verts_.clear();
    batch_indices_.clear();
    if (clip_pushed_ && dl_ != nullptr) {
        if (dl_->_ClipRectStack.Size > clip_stack_base_)
            dl_->PopClipRect();
        clip_pushed_ = false;
    }
    dl_ = nullptr;
    clip_stack_base_ = 0;
    entry_dl_snapshot_ = DrawListSnapshot{};
    active_ = false;
    pointer_inside_clip_ = false;
    live_hit_id_.clear();
    transform_stack_.clear();
    current_transform_ = root_transform_;
    subpaths_.clear();
    total_path_points_ = 0;
    scratch_subpaths_.clear();
}

VectorCheckpoint VectorSurface::checkpoint() const {
    VectorCheckpoint cp;
    cp.active = active_;
    cp.clip_pushed = clip_pushed_;
    cp.clip_stack_base = clip_stack_base_;
    cp.clip_min = clip_min_;
    cp.clip_max = clip_max_;
    cp.origin = origin_;
    cp.pointer = pointer_;
    cp.pointer_inside_clip = pointer_inside_clip_;

    cp.transform_depth = transform_stack_.size();
    cp.root_transform = root_transform_;
    cp.current_transform = current_transform_;
    cp.transform_stack = transform_stack_;

    cp.subpath_count = subpaths_.size();
    cp.tail_subpath_points = subpaths_.empty() ? 0u : subpaths_.back().points.size();
    cp.tail_subpath_closed = subpaths_.empty() ? false : subpaths_.back().closed;
    cp.total_path_points = total_path_points_;
    cp.saved_subpaths_.reserve(subpaths_.size());
    for (const Subpath& sub : subpaths_) {
        cp.saved_subpaths_.push_back(VectorCheckpoint::SavedSubpath{sub.points, sub.closed});
    }

    cp.live_hit_id = live_hit_id_;
    cp.primitives = primitives_;
    cp.vertices_emitted = vertices_emitted_;
    cp.triangles_emitted = triangles_emitted_;
    cp.last_error = last_error_;

    cp.draw_list = dl_;
    if (dl_ != nullptr) {
        capture_draw_list_cursors(
            dl_,
            &cp.vtx_buffer_size,
            &cp.idx_buffer_size,
            &cp.cmd_buffer_size,
            &cp.tail_cmd_elem_count,
            &cp.tail_cmd,
            &cp.vtx_current_idx,
            &cp.vtx_write_offset,
            &cp.idx_write_offset,
            &cp.cmd_header,
            &cp.clip_rect_stack_size,
            &cp.texture_stack_size);
    }
    return cp;
}

void VectorSurface::rewind_to(const VectorCheckpoint& cp) {
    batch_verts_.clear();
    batch_indices_.clear();
    scratch_subpaths_.clear();

    if (!cp.active) {
        if (active_ && dl_ != nullptr) {
            if (entry_dl_snapshot_.valid) {
                restore_draw_list_cursors(
                    dl_,
                    entry_dl_snapshot_.vtx_buffer_size,
                    entry_dl_snapshot_.idx_buffer_size,
                    entry_dl_snapshot_.cmd_buffer_size,
                    entry_dl_snapshot_.tail_cmd_elem_count,
                    entry_dl_snapshot_.tail_cmd,
                    entry_dl_snapshot_.vtx_current_idx,
                    entry_dl_snapshot_.vtx_write_offset,
                    entry_dl_snapshot_.idx_write_offset,
                    entry_dl_snapshot_.cmd_header,
                    entry_dl_snapshot_.clip_rect_stack_size,
                    entry_dl_snapshot_.texture_stack_size);
            } else if (clip_pushed_ && dl_->_ClipRectStack.Size > clip_stack_base_) {
                dl_->PopClipRect();
            }
        }
        dl_ = nullptr;
        active_ = false;
        clip_pushed_ = false;
        clip_stack_base_ = 0;
        entry_dl_snapshot_ = DrawListSnapshot{};
    } else if (active_) {
        if (dl_ != nullptr && dl_ == cp.draw_list) {
            restore_draw_list_cursors(
                dl_,
                cp.vtx_buffer_size,
                cp.idx_buffer_size,
                cp.cmd_buffer_size,
                cp.tail_cmd_elem_count,
                cp.tail_cmd,
                cp.vtx_current_idx,
                cp.vtx_write_offset,
                cp.idx_write_offset,
                cp.cmd_header,
                cp.clip_rect_stack_size,
                cp.texture_stack_size);
            clip_stack_base_ = cp.clip_stack_base;
            clip_pushed_ = cp.clip_pushed && (dl_->_ClipRectStack.Size > clip_stack_base_);
        } else if (dl_ == nullptr && cp.draw_list == nullptr) {
            clip_pushed_ = false;
            clip_stack_base_ = 0;
        }
    }

    clip_min_ = cp.clip_min;
    clip_max_ = cp.clip_max;
    origin_ = cp.origin;
    pointer_ = cp.pointer;
    pointer_inside_clip_ = cp.pointer_inside_clip;

    root_transform_ = cp.root_transform;
    current_transform_ = cp.current_transform;
    transform_stack_ = cp.transform_stack;

    subpaths_.clear();
    subpaths_.reserve(cp.saved_subpaths_.size());
    for (const auto& saved : cp.saved_subpaths_) {
        Subpath sub;
        sub.points = saved.points;
        sub.closed = saved.closed;
        subpaths_.push_back(std::move(sub));
    }
    total_path_points_ = cp.total_path_points;

    live_hit_id_ = cp.live_hit_id;
    primitives_ = cp.primitives;
    vertices_emitted_ = cp.vertices_emitted;
    triangles_emitted_ = cp.triangles_emitted;
    last_error_ = cp.last_error;
}

// ---- Transform stack --------------------------------------------------------

bool VectorSurface::push_transform() {
    if (transform_stack_.size() >= limits_.max_transform_depth) {
        if (frame_usage_) frame_usage_->exceeded = true;
        last_error_ =
            "vector transform stack limit exceeded (max " +
            std::to_string(limits_.max_transform_depth) + ")";
        return false;
    }
    transform_stack_.push_back(current_transform_);
    if (transform_stack_.size() > peak_transform_depth_)
        peak_transform_depth_ = transform_stack_.size();
    return true;
}

bool VectorSurface::pop_transform() {
    if (transform_stack_.empty()) {
        last_error_ = "vector transform stack underflow";
        return false;
    }
    current_transform_ = transform_stack_.back();
    transform_stack_.pop_back();
    return true;
}

void VectorSurface::reset_transform() {
    current_transform_ = root_transform_;
}

void VectorSurface::translate(float dx, float dy) {
    if (!is_finite_pt(dx, dy)) {
        last_error_ = "vector transform translate arguments must be finite";
        return;
    }
    const Affine2D next = current_transform_.multiply(Affine2D::translation(dx, dy));
    if (!is_finite_affine(next)) {
        last_error_ = "vector transform matrix overflow";
        return;
    }
    current_transform_ = next;
}

void VectorSurface::rotate(float radians) {
    if (!std::isfinite(radians)) {
        last_error_ = "vector transform rotate argument must be finite";
        return;
    }
    const Affine2D next = current_transform_.multiply(Affine2D::rotation(radians));
    if (!is_finite_affine(next)) {
        last_error_ = "vector transform matrix overflow";
        return;
    }
    current_transform_ = next;
}

void VectorSurface::scale(float sx, float sy) {
    if (!is_finite_pt(sx, sy)) {
        last_error_ = "vector transform scale arguments must be finite";
        return;
    }
    const Affine2D next = current_transform_.multiply(Affine2D::scaling(sx, sy));
    if (!is_finite_affine(next)) {
        last_error_ = "vector transform matrix overflow";
        return;
    }
    current_transform_ = next;
}

ImVec2 VectorSurface::to_screen(float lx, float ly) const {
    return current_transform_.apply(lx, ly);
}

ImVec2 VectorSurface::to_local(float sx, float sy) const {
    return current_transform_.apply_inverse(sx, sy);
}

VectorLocalPointer VectorSurface::local_pointer() const {
    VectorLocalPointer out;
    const ImVec2 cur = to_local(pointer_.screen_pos.x, pointer_.screen_pos.y);
    const ImVec2 prev = to_local(
        pointer_.screen_pos.x - pointer_.screen_delta.x,
        pointer_.screen_pos.y - pointer_.screen_delta.y);
    const ImVec2 press_orig = to_local(pointer_.screen_press_origin.x, pointer_.screen_press_origin.y);

    out.x = cur.x;
    out.y = cur.y;
    out.dx = cur.x - prev.x;
    out.dy = cur.y - prev.y;
    out.origin_x = press_orig.x;
    out.origin_y = press_orig.y;
    out.drag_x = cur.x - press_orig.x;
    out.drag_y = cur.y - press_orig.y;
    out.hovered = pointer_.hovered;
    out.active = pointer_.active;
    out.down = pointer_.down;
    out.pressed = pointer_.pressed;
    const float sdx = pointer_.screen_pos.x - pointer_.screen_press_origin.x;
    const float sdy = pointer_.screen_pos.y - pointer_.screen_press_origin.y;
    out.dragging = pointer_.down && (pointer_.active || (sdx * sdx + sdy * sdy) > 0.0f);
    out.released = pointer_.released;
    out.clicked = pointer_.clicked;
    out.double_clicked = pointer_.double_clicked;
    return out;
}

// ---- Path builder -----------------------------------------------------------

bool VectorSurface::consume_frame(std::size_t& used, std::size_t limit, const char* label) {
    if (used < std::numeric_limits<std::size_t>::max()) ++used;
    if (used <= limit) return true;
    frame_usage_->exceeded = true;
    last_error_ = std::string(label) + " limit exceeded (max " + std::to_string(limit) + ")";
    return false;
}

bool VectorSurface::consume_primitive() {
    if (frame_usage_ && !consume_frame(frame_usage_->primitives, limits_.max_primitives, "vector primitive"))
        return false;
    if (primitives_ >= limits_.max_primitives) {
        last_error_ =
            "vector primitive limit exceeded (max " +
            std::to_string(limits_.max_primitives) + ")";
        return false;
    }
    ++primitives_;
    return true;
}

bool VectorSurface::start_subpath(
    std::vector<Subpath>& target,
    std::size_t& point_counter,
    ImVec2 sp) {
    if (!is_finite_pt(sp.x, sp.y)) {
        last_error_ = "vector path point must be finite";
        return false;
    }
    if (frame_usage_ &&
        (!consume_frame(frame_usage_->subpaths, limits_.max_subpaths, "vector subpath") ||
         !consume_frame(frame_usage_->path_points, limits_.max_path_points, "vector path point")))
        return false;
    if (target.size() >= limits_.max_subpaths) {
        last_error_ =
            "vector subpath limit exceeded (max " +
            std::to_string(limits_.max_subpaths) + ")";
        return false;
    }
    if (point_counter >= limits_.max_path_points) {
        last_error_ =
            "vector path point limit exceeded (max " +
            std::to_string(limits_.max_path_points) + ")";
        return false;
    }
    Subpath sub;
    sub.points.push_back(sp);
    sub.closed = false;
    target.push_back(std::move(sub));
    ++point_counter;
    if (target.size() > peak_subpaths_)
        peak_subpaths_ = target.size();
    if (point_counter > peak_path_points_)
        peak_path_points_ = point_counter;
    return true;
}

bool VectorSurface::append_point(
    std::vector<Subpath>& target,
    std::size_t& point_counter,
    ImVec2 sp) {
    if (!is_finite_pt(sp.x, sp.y)) {
        last_error_ = "vector path point must be finite";
        return false;
    }
    if (target.empty())
        return start_subpath(target, point_counter, sp);
    if (target.back().closed) {
        const ImVec2 restart = target.back().points.empty() ? sp : target.back().points.front();
        if (!start_subpath(target, point_counter, restart))
            return false;
    }
    if (frame_usage_ && !consume_frame(frame_usage_->path_points, limits_.max_path_points, "vector path point"))
        return false;
    if (point_counter >= limits_.max_path_points) {
        last_error_ =
            "vector path point limit exceeded (max " +
            std::to_string(limits_.max_path_points) + ")";
        return false;
    }
    target.back().points.push_back(sp);
    ++point_counter;
    if (point_counter > peak_path_points_)
        peak_path_points_ = point_counter;
    return true;
}

bool VectorSurface::flatten_quad_into(
    std::vector<Subpath>& target,
    std::size_t& point_counter,
    ImVec2 p0,
    ImVec2 p1,
    ImVec2 p2,
    int depth) {
    if (!is_finite_pt(p0.x, p0.y) || !is_finite_pt(p1.x, p1.y) || !is_finite_pt(p2.x, p2.y)) {
        last_error_ = "vector path point must be finite";
        return false;
    }
    // Exact maximum deviation of B(t) from chord L(t) is 0.25 * ||p0 - 2*p1 + p2||.
    const double dx = static_cast<double>(p0.x) - 2.0 * static_cast<double>(p1.x) + static_cast<double>(p2.x);
    const double dy = static_cast<double>(p0.y) - 2.0 * static_cast<double>(p1.y) + static_cast<double>(p2.y);
    const double thresh = 4.0 * static_cast<double>(kFlatnessTolPx);
    if (depth >= kMaxCurveDepth || (dx * dx + dy * dy) <= thresh * thresh)
        return append_point(target, point_counter, p2);

    const ImVec2 p01 = vec_mid(p0, p1);
    const ImVec2 p12 = vec_mid(p1, p2);
    const ImVec2 p012 = vec_mid(p01, p12);
    if (!flatten_quad_into(target, point_counter, p0, p01, p012, depth + 1))
        return false;
    return flatten_quad_into(target, point_counter, p012, p12, p2, depth + 1);
}

bool VectorSurface::flatten_cubic_into(
    std::vector<Subpath>& target,
    std::size_t& point_counter,
    ImVec2 p0,
    ImVec2 p1,
    ImVec2 p2,
    ImVec2 p3,
    int depth) {
    if (!is_finite_pt(p0.x, p0.y) || !is_finite_pt(p1.x, p1.y) ||
        !is_finite_pt(p2.x, p2.y) || !is_finite_pt(p3.x, p3.y)) {
        last_error_ = "vector path point must be finite";
        return false;
    }
    // Upper bound on max ||B(t) - L(t)|| is 0.25 * max(||u||, ||v||) with
    // u = 3*p1 - 2*p0 - p3 and v = 3*p2 - p0 - 2*p3.
    const double ux = 3.0 * static_cast<double>(p1.x) - 2.0 * static_cast<double>(p0.x) - static_cast<double>(p3.x);
    const double uy = 3.0 * static_cast<double>(p1.y) - 2.0 * static_cast<double>(p0.y) - static_cast<double>(p3.y);
    const double vx = 3.0 * static_cast<double>(p2.x) - static_cast<double>(p0.x) - 2.0 * static_cast<double>(p3.x);
    const double vy = 3.0 * static_cast<double>(p2.y) - static_cast<double>(p0.y) - 2.0 * static_cast<double>(p3.y);
    const double u_sq = ux * ux + uy * uy;
    const double v_sq = vx * vx + vy * vy;
    const double thresh = 4.0 * static_cast<double>(kFlatnessTolPx);
    if (depth >= kMaxCurveDepth || std::max(u_sq, v_sq) <= thresh * thresh)
        return append_point(target, point_counter, p3);

    const ImVec2 p01 = vec_mid(p0, p1);
    const ImVec2 p12 = vec_mid(p1, p2);
    const ImVec2 p23 = vec_mid(p2, p3);
    const ImVec2 p012 = vec_mid(p01, p12);
    const ImVec2 p123 = vec_mid(p12, p23);
    const ImVec2 p0123 = vec_mid(p012, p123);
    if (!flatten_cubic_into(target, point_counter, p0, p01, p012, p0123, depth + 1))
        return false;
    return flatten_cubic_into(target, point_counter, p0123, p123, p23, p3, depth + 1);
}

bool VectorSurface::append_arc_into(
    std::vector<Subpath>& target,
    std::size_t& point_counter,
    float cx,
    float cy,
    float radius,
    float a0,
    float a1,
    bool ccw,
    bool connect_to_existing) {
    if (!is_finite_pt(cx, cy) || !std::isfinite(radius) ||
        !std::isfinite(a0) || !std::isfinite(a1) || radius < 0.0f) {
        last_error_ = "vector arc parameters must be finite with non-negative radius";
        return false;
    }
    if (radius == 0.0f) {
        const ImVec2 center_s = to_screen(cx, cy);
        if (!is_finite_pt(center_s.x, center_s.y)) {
            last_error_ = "vector path point must be finite";
            return false;
        }
        return connect_to_existing
            ? append_point(target, point_counter, center_s)
            : start_subpath(target, point_counter, center_s);
    }

    double delta_d = static_cast<double>(a1) - static_cast<double>(a0);
    if (!std::isfinite(delta_d)) {
        last_error_ = "vector arc angle delta must be finite";
        return false;
    }
    if (std::fabs(delta_d) >= kTwoPiD) {
        delta_d = ccw ? -kTwoPiD : kTwoPiD;
    } else if (!ccw) {
        if (delta_d < 0.0) {
            delta_d = std::fmod(delta_d, kTwoPiD);
            if (delta_d <= 0.0)
                delta_d += kTwoPiD;
        }
    } else {
        if (delta_d > 0.0) {
            delta_d = std::fmod(delta_d, kTwoPiD);
            if (delta_d >= 0.0)
                delta_d -= kTwoPiD;
        }
    }
    if (!std::isfinite(delta_d)) {
        last_error_ = "vector arc angle delta must be finite";
        return false;
    }

    const double a0_mod = std::fmod(static_cast<double>(a0), kTwoPiD);
    if (!std::isfinite(a0_mod)) {
        last_error_ = "vector arc start angle must be finite";
        return false;
    }

    const double frob = std::sqrt(
        static_cast<double>(current_transform_.a) * current_transform_.a +
        static_cast<double>(current_transform_.b) * current_transform_.b +
        static_cast<double>(current_transform_.c) * current_transform_.c +
        static_cast<double>(current_transform_.d) * current_transform_.d);
    const double screen_r = static_cast<double>(radius) * std::max(1e-3, frob);
    const int steps = (delta_d == 0.0) ? 0 : compute_arc_steps(screen_r, static_cast<float>(std::fabs(delta_d)));

    const float first_lx = static_cast<float>(static_cast<double>(cx) + static_cast<double>(radius) * std::cos(a0_mod));
    const float first_ly = static_cast<float>(static_cast<double>(cy) + static_cast<double>(radius) * std::sin(a0_mod));
    const ImVec2 p_first = is_finite_pt(first_lx, first_ly)
        ? to_screen(first_lx, first_ly)
        : ImVec2(std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::quiet_NaN());
    if (!is_finite_pt(p_first.x, p_first.y)) {
        last_error_ = "vector path point must be finite";
        return false;
    }

    if (connect_to_existing && !target.empty() && !target.back().closed) {
        if (!append_point(target, point_counter, p_first))
            return false;
    } else {
        if (!start_subpath(target, point_counter, p_first))
            return false;
    }

    for (int i = 1; i <= steps; ++i) {
        const double angle = a0_mod + delta_d * (static_cast<double>(i) / static_cast<double>(steps));
        const float lx = static_cast<float>(static_cast<double>(cx) + static_cast<double>(radius) * std::cos(angle));
        const float ly = static_cast<float>(static_cast<double>(cy) + static_cast<double>(radius) * std::sin(angle));
        if (!is_finite_pt(lx, ly)) {
            last_error_ = "vector path point must be finite";
            return false;
        }
        const ImVec2 sp = to_screen(lx, ly);
        if (!append_point(target, point_counter, sp))
            return false;
    }
    return true;
}

void VectorSurface::begin_path() {
    subpaths_.clear();
    total_path_points_ = 0;
}

bool VectorSurface::move_to(float x, float y) {
    if (!is_finite_pt(x, y)) {
        last_error_ = "vector move_to coordinates must be finite";
        return false;
    }
    return start_subpath(subpaths_, total_path_points_, to_screen(x, y));
}

bool VectorSurface::line_to(float x, float y) {
    if (!is_finite_pt(x, y)) {
        last_error_ = "vector line_to coordinates must be finite";
        return false;
    }
    return append_point(subpaths_, total_path_points_, to_screen(x, y));
}

bool VectorSurface::quad_to(float cx, float cy, float x, float y) {
    if (!is_finite_pt(cx, cy) || !is_finite_pt(x, y)) {
        last_error_ = "vector quad_to coordinates must be finite";
        return false;
    }
    const ImVec2 p1 = to_screen(cx, cy);
    const ImVec2 p2 = to_screen(x, y);
    if (!is_finite_pt(p1.x, p1.y) || !is_finite_pt(p2.x, p2.y)) {
        last_error_ = "vector path point must be finite";
        return false;
    }
    if (subpaths_.empty() || subpaths_.back().points.empty()) {
        if (!start_subpath(subpaths_, total_path_points_, p1))
            return false;
        return append_point(subpaths_, total_path_points_, p2);
    }
    if (subpaths_.back().closed) {
        const ImVec2 restart = subpaths_.back().points.front();
        if (!start_subpath(subpaths_, total_path_points_, restart))
            return false;
    }
    const ImVec2 p0 = subpaths_.back().points.back();
    return flatten_quad_into(subpaths_, total_path_points_, p0, p1, p2, 0);
}

bool VectorSurface::cubic_to(
    float c1x,
    float c1y,
    float c2x,
    float c2y,
    float x,
    float y) {
    if (!is_finite_pt(c1x, c1y) || !is_finite_pt(c2x, c2y) || !is_finite_pt(x, y)) {
        last_error_ = "vector cubic_to coordinates must be finite";
        return false;
    }
    const ImVec2 p1 = to_screen(c1x, c1y);
    const ImVec2 p2 = to_screen(c2x, c2y);
    const ImVec2 p3 = to_screen(x, y);
    if (!is_finite_pt(p1.x, p1.y) || !is_finite_pt(p2.x, p2.y) || !is_finite_pt(p3.x, p3.y)) {
        last_error_ = "vector path point must be finite";
        return false;
    }
    if (subpaths_.empty() || subpaths_.back().points.empty()) {
        if (!start_subpath(subpaths_, total_path_points_, p1))
            return false;
        return flatten_cubic_into(subpaths_, total_path_points_, p1, p1, p2, p3, 0);
    }
    if (subpaths_.back().closed) {
        const ImVec2 restart = subpaths_.back().points.front();
        if (!start_subpath(subpaths_, total_path_points_, restart))
            return false;
    }
    const ImVec2 p0 = subpaths_.back().points.back();
    return flatten_cubic_into(subpaths_, total_path_points_, p0, p1, p2, p3, 0);
}

bool VectorSurface::arc_to(
    float cx,
    float cy,
    float radius,
    float a0,
    float a1,
    bool ccw) {
    return append_arc_into(subpaths_, total_path_points_, cx, cy, radius, a0, a1, ccw, true);
}

bool VectorSurface::close_path() {
    if (subpaths_.empty() || subpaths_.back().points.empty())
        return true;
    subpaths_.back().closed = true;
    return true;
}

// ---- Batch emission ---------------------------------------------------------

ImVec2 VectorSurface::white_uv() const {
    if (dl_ != nullptr && dl_->_Data != nullptr)
        return dl_->_Data->TexUvWhitePixel;
    return ImVec2(0.0f, 0.0f);
}

float VectorSurface::fringe_scale() const {
    if (dl_ != nullptr && dl_->_FringeScale > 0.0f)
        return dl_->_FringeScale;
    return 1.0f;
}

void VectorSurface::flush_batch() {
    if (batch_indices_.empty()) {
        batch_verts_.clear();
        return;
    }
    const std::size_t vtx_count = batch_verts_.size();
    const std::size_t idx_count = batch_indices_.size();

    if (dl_ != nullptr) {
        const bool allow_vtx_offset = (dl_->Flags & ImDrawListFlags_AllowVtxOffset) != 0;
        if constexpr (sizeof(ImDrawIdx) == 2) {
            if (!allow_vtx_offset &&
                static_cast<std::size_t>(dl_->_VtxCurrentIdx) + vtx_count > 65535u) {
                batch_verts_.clear();
                batch_indices_.clear();
                return;
            }
        }
        dl_->PrimReserve(static_cast<int>(idx_count), static_cast<int>(vtx_count));
        const unsigned int base_idx = dl_->_VtxCurrentIdx;
        std::memcpy(dl_->_VtxWritePtr, batch_verts_.data(), vtx_count * sizeof(ImDrawVert));
        dl_->_VtxWritePtr += vtx_count;

        ImDrawIdx* dst_idx = dl_->_IdxWritePtr;
        for (std::size_t i = 0; i < idx_count; ++i)
            dst_idx[i] = static_cast<ImDrawIdx>(base_idx + batch_indices_[i]);
        dl_->_IdxWritePtr += idx_count;
        dl_->_VtxCurrentIdx += static_cast<unsigned int>(vtx_count);
    }

    vertices_emitted_ += vtx_count;
    triangles_emitted_ += idx_count / 3;
    batch_verts_.clear();
    batch_indices_.clear();
}

void VectorSurface::push_tri(
    ImVec2 p0,
    ImU32 c0,
    ImVec2 p1,
    ImU32 c1,
    ImVec2 p2,
    ImU32 c2,
    ImVec2 uv) {
    if (!is_finite_pt(p0.x, p0.y) || !is_finite_pt(p1.x, p1.y) || !is_finite_pt(p2.x, p2.y))
        return;
    if ((batch_indices_.size() / 3) + 1 > vector_limits::kVectorBatchTrianglesMax ||
        batch_verts_.size() + 3 > kBatchVerticesMax) {
        flush_batch();
    }
    const std::uint16_t base = static_cast<std::uint16_t>(batch_verts_.size());
    batch_verts_.push_back(ImDrawVert{p0, uv, c0});
    batch_verts_.push_back(ImDrawVert{p1, uv, c1});
    batch_verts_.push_back(ImDrawVert{p2, uv, c2});
    batch_indices_.push_back(base);
    batch_indices_.push_back(static_cast<std::uint16_t>(base + 1));
    batch_indices_.push_back(static_cast<std::uint16_t>(base + 2));
}

void VectorSurface::push_quad(
    ImVec2 p0,
    ImU32 c0,
    ImVec2 p1,
    ImU32 c1,
    ImVec2 p2,
    ImU32 c2,
    ImVec2 p3,
    ImU32 c3,
    ImVec2 uv) {
    if (!is_finite_pt(p0.x, p0.y) || !is_finite_pt(p1.x, p1.y) ||
        !is_finite_pt(p2.x, p2.y) || !is_finite_pt(p3.x, p3.y)) {
        return;
    }
    if ((batch_indices_.size() / 3) + 2 > vector_limits::kVectorBatchTrianglesMax ||
        batch_verts_.size() + 4 > kBatchVerticesMax) {
        flush_batch();
    }
    const std::uint16_t base = static_cast<std::uint16_t>(batch_verts_.size());
    batch_verts_.push_back(ImDrawVert{p0, uv, c0});
    batch_verts_.push_back(ImDrawVert{p1, uv, c1});
    batch_verts_.push_back(ImDrawVert{p2, uv, c2});
    batch_verts_.push_back(ImDrawVert{p3, uv, c3});
    batch_indices_.push_back(base);
    batch_indices_.push_back(static_cast<std::uint16_t>(base + 1));
    batch_indices_.push_back(static_cast<std::uint16_t>(base + 2));
    batch_indices_.push_back(base);
    batch_indices_.push_back(static_cast<std::uint16_t>(base + 2));
    batch_indices_.push_back(static_cast<std::uint16_t>(base + 3));
}

void VectorSurface::push_textured_quad(
    ImVec2 p0,
    ImVec2 uv0,
    ImVec2 p1,
    ImVec2 uv1,
    ImVec2 p2,
    ImVec2 uv2,
    ImVec2 p3,
    ImVec2 uv3,
    ImU32 col) {
    if (!is_finite_pt(p0.x, p0.y) || !is_finite_pt(p1.x, p1.y) ||
        !is_finite_pt(p2.x, p2.y) || !is_finite_pt(p3.x, p3.y)) {
        return;
    }
    if ((batch_indices_.size() / 3) + 2 > vector_limits::kVectorBatchTrianglesMax ||
        batch_verts_.size() + 4 > kBatchVerticesMax) {
        flush_batch();
    }
    const std::uint16_t base = static_cast<std::uint16_t>(batch_verts_.size());
    batch_verts_.push_back(ImDrawVert{p0, uv0, col});
    batch_verts_.push_back(ImDrawVert{p1, uv1, col});
    batch_verts_.push_back(ImDrawVert{p2, uv2, col});
    batch_verts_.push_back(ImDrawVert{p3, uv3, col});
    batch_indices_.push_back(base);
    batch_indices_.push_back(static_cast<std::uint16_t>(base + 1));
    batch_indices_.push_back(static_cast<std::uint16_t>(base + 2));
    batch_indices_.push_back(base);
    batch_indices_.push_back(static_cast<std::uint16_t>(base + 2));
    batch_indices_.push_back(static_cast<std::uint16_t>(base + 3));
}

// ---- Hit testing ------------------------------------------------------------

bool VectorSurface::hit_test_fill(
    const std::vector<Subpath>& paths,
    const FillOptions& opts) const {
    if (!pointer_inside_clip_ || (opts.id.empty() && !opts.test_hit) || paths.empty())
        return false;

    const ImVec2 p = pointer_.screen_pos;
    const float pad = (std::isfinite(opts.hit_padding) && opts.hit_padding > 0.0f)
        ? opts.hit_padding
        : 0.0f;

    float min_x = std::numeric_limits<float>::infinity();
    float min_y = std::numeric_limits<float>::infinity();
    float max_x = -std::numeric_limits<float>::infinity();
    float max_y = -std::numeric_limits<float>::infinity();
    bool has_pts = false;
    for (const Subpath& sub : paths) {
        for (const ImVec2& pt : sub.points) {
            if (!is_finite_pt(pt.x, pt.y))
                continue;
            min_x = std::min(min_x, pt.x);
            min_y = std::min(min_y, pt.y);
            max_x = std::max(max_x, pt.x);
            max_y = std::max(max_y, pt.y);
            has_pts = true;
        }
    }
    if (!has_pts)
        return false;
    if (p.x < min_x - pad || p.x > max_x + pad || p.y < min_y - pad || p.y > max_y + pad)
        return false;

    bool inside = false;
    if (opts.rule == FillRule::EvenOdd) {
        for (const Subpath& sub : paths) {
            if (sub.points.size() >= 3 && point_in_polygon_evenodd(p, sub.points))
                inside = !inside;
        }
    } else {
        int winding = 0;
        for (const Subpath& sub : paths) {
            if (sub.points.size() >= 3)
                winding += polygon_winding_number(p, sub.points);
        }
        inside = (winding != 0);
    }

    if (inside)
        return true;

    if (pad > 0.0f) {
        const double pad_sq = static_cast<double>(pad) * static_cast<double>(pad);
        for (const Subpath& sub : paths) {
            const std::size_t n = sub.points.size();
            if (n < 2)
                continue;
            for (std::size_t i = 0; i < n; ++i) {
                if (point_segment_dist_sq_d(p, sub.points[i], sub.points[(i + 1) % n]) <= pad_sq)
                    return true;
            }
        }
    }
    return false;
}

bool VectorSurface::hit_test_stroke(
    const std::vector<Subpath>& paths,
    float geom_width,
    const StrokeOptions& opts) const {
    if (!pointer_inside_clip_ || (opts.id.empty() && !opts.test_hit) || paths.empty() ||
        !std::isfinite(geom_width) || geom_width <= 0.0f) {
        return false;
    }

    const ImVec2 p = pointer_.screen_pos;
    const float half_w = 0.5f * geom_width;
    const float pad = (std::isfinite(opts.hit_padding) && opts.hit_padding > 0.0f)
        ? opts.hit_padding
        : 0.0f;
    const double r = static_cast<double>(half_w) + static_cast<double>(pad);
    const double r_sq = r * r;
    const double pad_sq = static_cast<double>(pad) * static_cast<double>(pad);
    const float miter_limit = std::isfinite(opts.miter_limit)
        ? std::max(1.0f, opts.miter_limit)
        : 4.0f;
    const double aabb_pad = r +
        ((opts.join == LineJoin::Miter && miter_limit > 1.0f)
             ? (static_cast<double>(miter_limit) - 1.0) * r
             : 0.0);

    float min_x = std::numeric_limits<float>::infinity();
    float min_y = std::numeric_limits<float>::infinity();
    float max_x = -std::numeric_limits<float>::infinity();
    float max_y = -std::numeric_limits<float>::infinity();
    bool has_pts = false;
    for (const Subpath& sub : paths) {
        for (const ImVec2& pt : sub.points) {
            if (!is_finite_pt(pt.x, pt.y))
                continue;
            min_x = std::min(min_x, pt.x);
            min_y = std::min(min_y, pt.y);
            max_x = std::max(max_x, pt.x);
            max_y = std::max(max_y, pt.y);
            has_pts = true;
        }
    }
    if (!has_pts)
        return false;
    if (static_cast<double>(p.x) < static_cast<double>(min_x) - aabb_pad ||
        static_cast<double>(p.x) > static_cast<double>(max_x) + aabb_pad ||
        static_cast<double>(p.y) < static_cast<double>(min_y) - aabb_pad ||
        static_cast<double>(p.y) > static_cast<double>(max_y) + aabb_pad) {
        return false;
    }

    for (const Subpath& sub : paths) {
        std::vector<ImVec2> pts;
        pts.reserve(sub.points.size());
        for (const ImVec2& pt : sub.points) {
            if (!is_finite_pt(pt.x, pt.y))
                continue;
            if (pts.empty() || dist_sq_d(pts.back(), pt) > 1e-8)
                pts.push_back(pt);
        }
        if (sub.closed && pts.size() >= 2 && dist_sq_d(pts.front(), pts.back()) <= 1e-8)
            pts.pop_back();
        const std::size_t n = pts.size();
        if (n == 0)
            continue;

        if (n == 1) {
            if (opts.cap == LineCap::Round && dist_sq_d(p, pts[0]) <= r_sq)
                return true;
            if (opts.cap == LineCap::Square &&
                std::fabs(static_cast<double>(p.x) - pts[0].x) <= static_cast<double>(r) &&
                std::fabs(static_cast<double>(p.y) - pts[0].y) <= static_cast<double>(r)) {
                return true;
            }
            continue;
        }

        const std::size_t seg_count = sub.closed ? n : (n - 1);
        std::vector<ImVec2> seg_t(seg_count);
        std::vector<ImVec2> seg_n(seg_count);
        for (std::size_t i = 0; i < seg_count; ++i) {
            const ImVec2 a = pts[i];
            const ImVec2 b = pts[(i + 1) % n];
            const double dx = static_cast<double>(b.x) - static_cast<double>(a.x);
            const double dy = static_cast<double>(b.y) - static_cast<double>(a.y);
            const double len_d = std::sqrt(dx * dx + dy * dy);
            seg_t[i] = (len_d > 1e-9)
                ? ImVec2(static_cast<float>(dx / len_d), static_cast<float>(dy / len_d))
                : ImVec2(1.0f, 0.0f);
            seg_n[i] = ImVec2(-seg_t[i].y, seg_t[i].x);

            // Segment body rectangle test (flush with endpoints for exact Butt cap behavior).
            const double rx = static_cast<double>(p.x) - static_cast<double>(a.x);
            const double ry = static_cast<double>(p.y) - static_cast<double>(a.y);
            const double proj = rx * seg_t[i].x + ry * seg_t[i].y;
            const double perp = std::fabs(rx * seg_n[i].x + ry * seg_n[i].y);
            if (proj >= 0.0 && proj <= len_d && perp <= static_cast<double>(r))
                return true;
            if (pad > 0.0f && !sub.closed && opts.cap == LineCap::Butt) {
                const bool at_start_end = (i == 0 && proj < 0.0);
                const bool at_finish_end = (i + 1 == seg_count && proj > len_d);
                if (at_start_end || at_finish_end) {
                    // Rounded-box distance from open Butt cap endpoints when hit_padding > 0.
                    const double clamped_proj = std::max(0.0, std::min(len_d, proj));
                    const double clamped_perp = std::min(static_cast<double>(half_w), perp);
                    const double ex = proj - clamped_proj;
                    const double ey = perp - clamped_perp;
                    if (ex * ex + ey * ey <= pad_sq)
                        return true;
                }
            }
        }

        // Open endpoint caps.
        if (!sub.closed) {
            // Start cap at pts[0], outward tangent = -seg_t[0].
            if (opts.cap == LineCap::Round) {
                if (dist_sq_d(p, pts[0]) <= r_sq)
                    return true;
            } else if (opts.cap == LineCap::Square) {
                const double rx = static_cast<double>(p.x) - static_cast<double>(pts[0].x);
                const double ry = static_cast<double>(p.y) - static_cast<double>(pts[0].y);
                const double proj = rx * seg_t[0].x + ry * seg_t[0].y;
                const double perp = std::fabs(rx * seg_n[0].x + ry * seg_n[0].y);
                if (proj >= -static_cast<double>(r) && proj <= 0.0 &&
                    perp <= static_cast<double>(r)) {
                    return true;
                }
            }

            // End cap at pts[n - 1], outward tangent = +seg_t[seg_count - 1].
            const std::size_t last = seg_count - 1;
            if (opts.cap == LineCap::Round) {
                if (dist_sq_d(p, pts[n - 1]) <= r_sq)
                    return true;
            } else if (opts.cap == LineCap::Square) {
                const double rx = static_cast<double>(p.x) - static_cast<double>(pts[n - 1].x);
                const double ry = static_cast<double>(p.y) - static_cast<double>(pts[n - 1].y);
                const double proj = rx * seg_t[last].x + ry * seg_t[last].y;
                const double perp = std::fabs(rx * seg_n[last].x + ry * seg_n[last].y);
                if (proj >= 0.0 && proj <= static_cast<double>(r) &&
                    perp <= static_cast<double>(r)) {
                    return true;
                }
            }
        }

        // Joins at interior vertices (and all vertices of closed subpaths).
        const std::size_t join_start = sub.closed ? 0 : 1;
        const std::size_t join_end = sub.closed ? n : (n - 1);
        for (std::size_t i = join_start; i < join_end; ++i) {
            const std::size_t prev_seg = (i + seg_count - 1) % seg_count;
            const std::size_t next_seg = i % seg_count;
            const ImVec2 v = pts[i];
            const ImVec2 t0 = seg_t[prev_seg];
            const ImVec2 t1 = seg_t[next_seg];
            const float turn = t0.x * t1.y - t0.y * t1.x;
            const float cos_a = std::max(-1.0f, std::min(1.0f, dot2(t0, t1)));
            if (std::fabs(turn) < 1e-5f && cos_a > 0.0f)
                continue;

            if (opts.join == LineJoin::Round) {
                if (dist_sq_d(p, v) <= r_sq)
                    return true;
                continue;
            }

            const float outer_sign = (turn > 0.0f) ? -1.0f : 1.0f;
            const ImVec2 on0 = vec_mul(seg_n[prev_seg], outer_sign);
            const ImVec2 on1 = vec_mul(seg_n[next_seg], outer_sign);
            const float rf = static_cast<float>(r);
            if (std::isfinite(rf)) {
                const ImVec2 q0 = vec_add(v, vec_mul(on0, rf));
                const ImVec2 q1 = vec_add(v, vec_mul(on1, rf));

                if (opts.join == LineJoin::Miter && (1.0f + cos_a) > 1e-4f) {
                    const float miter_ratio = 1.0f / std::sqrt(0.5f * (1.0f + cos_a));
                    if (miter_ratio <= miter_limit) {
                        const ImVec2 miter_dir = vec_mul(vec_add(on0, on1), 1.0f / (1.0f + cos_a));
                        const ImVec2 m_pt = vec_add(v, vec_mul(miter_dir, rf));
                        if (is_finite_pt(m_pt.x, m_pt.y)) {
                            if (point_in_triangle_unoriented(p, v, q0, m_pt) ||
                                point_in_triangle_unoriented(p, v, m_pt, q1)) {
                                return true;
                            }
                            continue;
                        }
                    }
                }
                if (point_in_triangle_unoriented(p, v, q0, q1))
                    return true;
            }
            if (pad > 0.0f) {
                const ImVec2 b0 = vec_add(v, vec_mul(on0, half_w));
                const ImVec2 b1 = vec_add(v, vec_mul(on1, half_w));
                if (is_finite_pt(b0.x, b0.y) && is_finite_pt(b1.x, b1.y) &&
                    point_segment_dist_sq_d(p, b0, b1) <= pad_sq) {
                    return true;
                }
            }
        }
    }
    return false;
}

// ---- Fill emission ----------------------------------------------------------

bool VectorSurface::emit_fill(
    const std::vector<Subpath>& paths,
    std::uint32_t rgba8,
    const FillOptions& opts) {
    const bool has_pad = std::isfinite(opts.hit_padding) && opts.hit_padding > 0.0f;
    const std::size_t min_pts = has_pad ? 2u : 3u;
    bool has_fillable = false;
    for (const Subpath& sub : paths) {
        if (sub.points.size() >= min_pts) {
            has_fillable = true;
            break;
        }
    }
    if (!has_fillable)
        return false;
    if (!consume_primitive())
        return false;

    last_emit_source_ = (&paths == &subpaths_) ? LastEmitSource::Subpaths : LastEmitSource::Scratch;
    last_emit_was_fill_ = true;

    const bool hit = hit_test_fill(paths, opts);
    if (hit && !opts.id.empty())
        live_hit_id_ = opts.id;

    if ((rgba8 & IM_COL32_A_MASK) == 0)
        return hit;

    struct ContourInfo {
        std::vector<ImVec2> pts;
        double abs_area = 0.0;
        int orig_wind = 1;
        bool is_outer = false;
        bool is_hole = false;
        int parent_outer = -1;
    };

    std::vector<ContourInfo> contours;
    contours.reserve(paths.size());
    for (const Subpath& sub : paths) {
        std::vector<ImVec2> cleaned = clean_contour_for_fill(sub.points);
        if (cleaned.size() < 3)
            continue;
        const double area2 = signed_area_2(cleaned);
        if (!std::isfinite(area2) || std::fabs(area2) < 1e-12)
            continue;
        ContourInfo ci;
        ci.pts = std::move(cleaned);
        ci.abs_area = std::fabs(area2);
        ci.orig_wind = (area2 > 0.0) ? 1 : -1;
        contours.push_back(std::move(ci));
    }
    if (contours.empty())
        return hit;

    const std::size_t k = contours.size();
    std::vector<std::vector<std::size_t>> enclosing(k);
    for (std::size_t i = 0; i < k; ++i) {
        for (std::size_t j = 0; j < k; ++j) {
            if (i == j)
                continue;
            const bool j_larger_or_earlier =
                (contours[j].abs_area > contours[i].abs_area) ||
                (contours[j].abs_area == contours[i].abs_area && j < i);
            if (!j_larger_or_earlier)
                continue;
            if (contour_inside_contour(contours[i].pts, contours[j].pts))
                enclosing[i].push_back(j);
        }
    }

    // First classify which contours are OUTER.
    for (std::size_t i = 0; i < k; ++i) {
        if (opts.rule == FillRule::EvenOdd) {
            contours[i].is_outer = ((enclosing[i].size() % 2) == 0);
            contours[i].is_hole = !contours[i].is_outer;
        } else {
            int ambient_w = 0;
            for (std::size_t p : enclosing[i])
                ambient_w += contours[p].orig_wind;
            const int inside_w = ambient_w + contours[i].orig_wind;
            contours[i].is_outer = (ambient_w == 0 && inside_w != 0);
            contours[i].is_hole = (ambient_w != 0 && inside_w == 0);
        }
    }

    // Attach each hole to its smallest enclosing OUTER contour (tie-break lowest index).
    for (std::size_t i = 0; i < k; ++i) {
        if (!contours[i].is_hole)
            continue;
        double best_area = std::numeric_limits<double>::infinity();
        int best_parent = -1;
        for (std::size_t p : enclosing[i]) {
            if (contours[p].is_outer &&
                (contours[p].abs_area < best_area ||
                 (contours[p].abs_area == best_area &&
                  (best_parent < 0 || static_cast<int>(p) < best_parent)))) {
                best_area = contours[p].abs_area;
                best_parent = static_cast<int>(p);
            }
        }
        contours[i].parent_outer = best_parent;
    }

    const ImVec2 uv = white_uv();
    const ImU32 col = static_cast<ImU32>(rgba8);
    const ImU32 col_trans = color_transparent(rgba8);
    const float aa = opts.anti_aliased ? fringe_scale() : 0.0f;

    auto emit_contour_aa_fringe = [&](const std::vector<ImVec2>& ring) {
        if (aa <= 0.0f || ring.size() < 3)
            return;
        const std::size_t rn = ring.size();
        std::vector<ImVec2> edge_n(rn);
        for (std::size_t i = 0; i < rn; ++i) {
            const ImVec2& a = ring[i];
            const ImVec2& b = ring[(i + 1) % rn];
            const double dx = static_cast<double>(b.x) - static_cast<double>(a.x);
            const double dy = static_cast<double>(b.y) - static_cast<double>(a.y);
            const double len = std::sqrt(dx * dx + dy * dy);
            if (len > 1e-12) {
                // Outward normal (t.y, -t.x) points outside CW outer and inside CCW hole.
                edge_n[i] = ImVec2(static_cast<float>(dy / len), static_cast<float>(-dx / len));
            } else {
                edge_n[i] = ImVec2(0.0f, 0.0f);
            }
        }
        std::vector<ImVec2> outer_pts(rn);
        for (std::size_t i = 0; i < rn; ++i) {
            const ImVec2 n0 = edge_n[(i + rn - 1) % rn];
            const ImVec2 n1 = edge_n[i];
            ImVec2 dm(0.5f * (n0.x + n1.x), 0.5f * (n0.y + n1.y));
            const float d2 = dm.x * dm.x + dm.y * dm.y;
            if (d2 > 1e-6f) {
                const float scale_inv = std::min(4.0f / std::sqrt(d2), 1.0f / d2);
                dm = vec_mul(dm, scale_inv * aa);
            } else {
                dm = vec_mul(n1, aa);
            }
            const ImVec2 candidate = vec_add(ring[i], dm);
            outer_pts[i] = is_finite_pt(candidate.x, candidate.y) ? candidate : ring[i];
        }
        for (std::size_t i = 0; i < rn; ++i) {
            const std::size_t j = (i + 1) % rn;
            push_quad(ring[i], col, ring[j], col, outer_pts[j], col_trans, outer_pts[i], col_trans, uv);
        }
    };

    std::vector<TriIndex> tris;
    for (std::size_t i = 0; i < k; ++i) {
        if (!contours[i].is_outer)
            continue;

        std::vector<ImVec2> outer_ring = contours[i].pts;
        if (signed_area_2(outer_ring) < 0.0)
            std::reverse(outer_ring.begin(), outer_ring.end());

        // Collect all holes owned by outer contour i.
        struct HoleItem {
            std::vector<ImVec2> ring;
            float max_x = -std::numeric_limits<float>::infinity();
            float min_y = std::numeric_limits<float>::infinity();
        };
        std::vector<HoleItem> holes;
        for (std::size_t h = 0; h < k; ++h) {
            if (contours[h].is_hole && contours[h].parent_outer == static_cast<int>(i)) {
                HoleItem hi;
                hi.ring = contours[h].pts;
                if (signed_area_2(hi.ring) > 0.0)
                    std::reverse(hi.ring.begin(), hi.ring.end());
                for (const ImVec2& pt : hi.ring) {
                    hi.max_x = std::max(hi.max_x, pt.x);
                    hi.min_y = std::min(hi.min_y, pt.y);
                }
                holes.push_back(std::move(hi));
            }
        }

        // Bridge holes from rightmost to leftmost into outer_ring, skipping any failed bridge.
        std::sort(holes.begin(), holes.end(), [](const HoleItem& a, const HoleItem& b) {
            if (a.max_x != b.max_x)
                return a.max_x > b.max_x;
            return a.min_y < b.min_y;
        });
        std::vector<ImVec2> merged = outer_ring;
        std::vector<const HoleItem*> bridged_holes;
        bridged_holes.reserve(holes.size());
        for (const HoleItem& hi : holes) {
            std::vector<ImVec2> candidate = merged;
            if (bridge_hole_into_outer(candidate, hi.ring)) {
                merged.swap(candidate);
                bridged_holes.push_back(&hi);
            }
        }

        // Emit AA fringe along original un-bridged outer and successfully bridged hole contours.
        if (aa > 0.0f) {
            emit_contour_aa_fringe(outer_ring);
            for (const HoleItem* hi : bridged_holes)
                emit_contour_aa_fringe(hi->ring);
        }

        tris.clear();
        triangulate_simple_cw(merged, tris);
        for (const TriIndex& t : tris)
            push_tri(merged[t.i0], col, merged[t.i1], col, merged[t.i2], col, uv);
    }

    flush_batch();
    return hit;
}

// ---- Stroke emission --------------------------------------------------------

bool VectorSurface::emit_stroke(
    const std::vector<Subpath>& paths,
    std::uint32_t rgba8,
    float width,
    const StrokeOptions& opts) {
    if (!std::isfinite(width) || width <= 0.0f || paths.empty())
        return false;
    bool has_points = false;
    for (const Subpath& sub : paths) {
        if (!sub.points.empty()) {
            has_points = true;
            break;
        }
    }
    if (!has_points)
        return false;

    const float scale_m = opts.screen_space_width ? 1.0f : current_transform_.scale_metric();
    const float eff_width = width * scale_m;
    if (!std::isfinite(eff_width) || eff_width <= 0.0f)
        return false;

    if (!consume_primitive())
        return false;

    ImU32 draw_col = static_cast<ImU32>(rgba8);
    float geom_width = eff_width;
    if (geom_width < 1.0f) {
        draw_col = scale_alpha(rgba8, geom_width);
        geom_width = 1.0f;
    }

    last_emit_source_ = (&paths == &subpaths_) ? LastEmitSource::Subpaths : LastEmitSource::Scratch;
    last_emit_was_fill_ = false;

    const bool hit = hit_test_stroke(paths, geom_width, opts);
    if (hit && !opts.id.empty())
        live_hit_id_ = opts.id;

    if ((draw_col & IM_COL32_A_MASK) == 0)
        return hit;

    emit_stroke_geometry(paths, draw_col, geom_width, opts, /*force_close_polys=*/false);
    return hit;
}

void VectorSurface::emit_stroke_geometry(
    const std::vector<Subpath>& paths,
    ImU32 draw_col,
    float geom_width,
    const StrokeOptions& opts,
    bool force_close_polys) {
    if ((draw_col & IM_COL32_A_MASK) == 0 || !std::isfinite(geom_width) || geom_width <= 0.0f)
        return;

    const float half_w = 0.5f * geom_width;
    const float aa = opts.anti_aliased ? fringe_scale() : 0.0f;
    const float r_in = std::max(0.0f, half_w - 0.5f * aa);
    const float r_out = half_w + 0.5f * aa;
    if (!std::isfinite(r_in) || !std::isfinite(r_out))
        return;
    const float miter_limit = std::isfinite(opts.miter_limit)
        ? std::max(1.0f, opts.miter_limit)
        : 4.0f;
    const ImU32 col_trans = color_transparent(draw_col);
    const ImVec2 uv = white_uv();

    auto emit_round_fan = [&](ImVec2 center, ImVec2 pivot, ImVec2 dir0, float sweep_angle) {
        if (!is_finite_pt(center.x, center.y) || !is_finite_pt(pivot.x, pivot.y))
            return;
        const int steps = compute_round_steps(r_out, std::fabs(sweep_angle));
        ImVec2 prev_dir = dir0;
        ImVec2 prev_in = vec_add(center, vec_mul(prev_dir, r_in));
        ImVec2 prev_out = vec_add(center, vec_mul(prev_dir, r_out));

        if (r_in > 0.0f && dist_sq_d(pivot, center) > 1e-8) {
            const ImVec2 end_dir = rotate_vec(dir0, sweep_angle);
            const ImVec2 end_in = vec_add(center, vec_mul(end_dir, r_in));
            if (is_finite_pt(prev_in.x, prev_in.y))
                push_tri(pivot, draw_col, center, draw_col, prev_in, draw_col, uv);
            if (is_finite_pt(end_in.x, end_in.y))
                push_tri(pivot, draw_col, end_in, draw_col, center, draw_col, uv);
        }

        for (int s = 1; s <= steps; ++s) {
            const float a = sweep_angle * (static_cast<float>(s) / static_cast<float>(steps));
            const ImVec2 cur_dir = rotate_vec(dir0, a);
            const ImVec2 cur_in = vec_add(center, vec_mul(cur_dir, r_in));
            const ImVec2 cur_out = vec_add(center, vec_mul(cur_dir, r_out));
            if (r_in > 0.0f && is_finite_pt(prev_in.x, prev_in.y) && is_finite_pt(cur_in.x, cur_in.y))
                push_tri(center, draw_col, prev_in, draw_col, cur_in, draw_col, uv);
            if (aa > 0.0f && is_finite_pt(prev_out.x, prev_out.y) && is_finite_pt(cur_out.x, cur_out.y)) {
                if (r_in > 0.0f && is_finite_pt(prev_in.x, prev_in.y) && is_finite_pt(cur_in.x, cur_in.y)) {
                    push_quad(
                        prev_in, draw_col, cur_in, draw_col,
                        cur_out, col_trans, prev_out, col_trans, uv);
                } else {
                    push_tri(center, draw_col, prev_out, col_trans, cur_out, col_trans, uv);
                }
            }
            prev_dir = cur_dir;
            prev_in = cur_in;
            prev_out = cur_out;
        }
    };

    auto emit_flat_aa_cap = [&](ImVec2 p_core, ImVec2 p_aa, ImVec2 n) {
        if (aa <= 0.0f || !is_finite_pt(p_core.x, p_core.y) || !is_finite_pt(p_aa.x, p_aa.y))
            return;
        const ImVec2 cl = vec_add(p_core, vec_mul(n, r_in));
        const ImVec2 cr = vec_sub(p_core, vec_mul(n, r_in));
        const ImVec2 al = vec_add(p_core, vec_mul(n, r_out));
        const ImVec2 ar = vec_sub(p_core, vec_mul(n, r_out));
        const ImVec2 el = vec_add(p_aa, vec_mul(n, r_out));
        const ImVec2 er = vec_sub(p_aa, vec_mul(n, r_out));
        if (!is_finite_pt(cl.x, cl.y) || !is_finite_pt(cr.x, cr.y) ||
            !is_finite_pt(al.x, al.y) || !is_finite_pt(ar.x, ar.y) ||
            !is_finite_pt(el.x, el.y) || !is_finite_pt(er.x, er.y)) {
            return;
        }
        if (r_in > 0.0f) {
            push_quad(cl, draw_col, cr, draw_col, er, col_trans, el, col_trans, uv);
            push_tri(cl, draw_col, al, col_trans, el, col_trans, uv);
            push_tri(cr, draw_col, er, col_trans, ar, col_trans, uv);
        } else {
            push_tri(p_core, draw_col, al, col_trans, el, col_trans, uv);
            push_tri(p_core, draw_col, el, col_trans, er, col_trans, uv);
            push_tri(p_core, draw_col, er, col_trans, ar, col_trans, uv);
        }
    };

    for (const Subpath& sub : paths) {
        std::vector<ImVec2> pts;
        pts.reserve(sub.points.size());
        for (const ImVec2& pt : sub.points) {
            if (!is_finite_pt(pt.x, pt.y))
                continue;
            if (pts.empty() || dist_sq_d(pts.back(), pt) > 1e-8)
                pts.push_back(pt);
        }
        const bool is_closed = sub.closed || (force_close_polys && sub.points.size() >= 3);
        if (is_closed && pts.size() >= 2 && dist_sq_d(pts.front(), pts.back()) <= 1e-8)
            pts.pop_back();

        const std::size_t n = pts.size();
        if (n == 0)
            continue;

        // Zero-length single-point subpath: draw dot for Round/Square caps.
        if (n == 1) {
            const ImVec2 c = pts[0];
            if (opts.cap == LineCap::Round) {
                emit_round_fan(c, c, ImVec2(1.0f, 0.0f), kTwoPi);
            } else if (opts.cap == LineCap::Square) {
                const ImVec2 p0(c.x - r_in, c.y - r_in);
                const ImVec2 p1(c.x + r_in, c.y - r_in);
                const ImVec2 p2(c.x + r_in, c.y + r_in);
                const ImVec2 p3(c.x - r_in, c.y + r_in);
                if (r_in > 0.0f)
                    push_quad(p0, draw_col, p1, draw_col, p2, draw_col, p3, draw_col, uv);
                if (aa > 0.0f) {
                    const ImVec2 q0(c.x - r_out, c.y - r_out);
                    const ImVec2 q1(c.x + r_out, c.y - r_out);
                    const ImVec2 q2(c.x + r_out, c.y + r_out);
                    const ImVec2 q3(c.x - r_out, c.y + r_out);
                    push_quad(p0, draw_col, p1, draw_col, q1, col_trans, q0, col_trans, uv);
                    push_quad(p1, draw_col, p2, draw_col, q2, col_trans, q1, col_trans, uv);
                    push_quad(p2, draw_col, p3, draw_col, q3, col_trans, q2, col_trans, uv);
                    push_quad(p3, draw_col, p0, draw_col, q0, col_trans, q3, col_trans, uv);
                }
            }
            continue;
        }

        const std::size_t seg_count = is_closed ? n : (n - 1);
        std::vector<ImVec2> seg_t(seg_count);
        std::vector<ImVec2> seg_n(seg_count);
        std::vector<float> seg_len(seg_count);
        for (std::size_t i = 0; i < seg_count; ++i) {
            const ImVec2& a = pts[i];
            const ImVec2& b = pts[(i + 1) % n];
            const double dx = static_cast<double>(b.x) - static_cast<double>(a.x);
            const double dy = static_cast<double>(b.y) - static_cast<double>(a.y);
            const double len_d = std::sqrt(dx * dx + dy * dy);
            seg_len[i] = static_cast<float>(
                std::min(len_d, static_cast<double>(std::numeric_limits<float>::max())));
            seg_t[i] = (len_d > 1e-9)
                ? ImVec2(static_cast<float>(dx / len_d), static_cast<float>(dy / len_d))
                : ImVec2(1.0f, 0.0f);
            seg_n[i] = ImVec2(-seg_t[i].y, seg_t[i].x);
        }

        struct VertexAnchors {
            ImVec2 arr_l_in, arr_r_in, arr_l_out, arr_r_out;
            ImVec2 dep_l_in, dep_r_in, dep_l_out, dep_r_out;
        };
        std::vector<VertexAnchors> anchors(n);

        // Compute open start and end caps.
        if (!is_closed) {
            // Start vertex 0
            {
                const ImVec2 p0 = pts[0];
                const ImVec2 t0 = seg_t[0];
                const ImVec2 n0 = seg_n[0];
                ImVec2 p_core = p0;
                if (opts.cap == LineCap::Butt) {
                    const float inset = std::min(0.5f * aa, 0.25f * seg_len[0]);
                    p_core = vec_add(p0, vec_mul(t0, inset));
                    const ImVec2 p_aa = vec_sub(p0, vec_mul(t0, 0.5f * aa));
                    emit_flat_aa_cap(p_core, p_aa, n0);
                } else if (opts.cap == LineCap::Square) {
                    p_core = vec_sub(p0, vec_mul(t0, r_in));
                    const ImVec2 p_aa = vec_sub(p0, vec_mul(t0, r_out));
                    emit_flat_aa_cap(p_core, p_aa, n0);
                } else if (opts.cap == LineCap::Round) {
                    emit_round_fan(p0, p0, n0, kPi);
                }
                anchors[0].dep_l_in = vec_add(p_core, vec_mul(n0, r_in));
                anchors[0].dep_r_in = vec_sub(p_core, vec_mul(n0, r_in));
                anchors[0].dep_l_out = vec_add(p_core, vec_mul(n0, r_out));
                anchors[0].dep_r_out = vec_sub(p_core, vec_mul(n0, r_out));
            }
            // End vertex n - 1
            {
                const std::size_t last_seg = seg_count - 1;
                const ImVec2 pe = pts[n - 1];
                const ImVec2 te = seg_t[last_seg];
                const ImVec2 ne = seg_n[last_seg];
                ImVec2 p_core = pe;
                if (opts.cap == LineCap::Butt) {
                    const float inset = std::min(0.5f * aa, 0.25f * seg_len[last_seg]);
                    p_core = vec_sub(pe, vec_mul(te, inset));
                    const ImVec2 p_aa = vec_add(pe, vec_mul(te, 0.5f * aa));
                    emit_flat_aa_cap(p_core, p_aa, ne);
                } else if (opts.cap == LineCap::Square) {
                    p_core = vec_add(pe, vec_mul(te, r_in));
                    const ImVec2 p_aa = vec_add(pe, vec_mul(te, r_out));
                    emit_flat_aa_cap(p_core, p_aa, ne);
                } else if (opts.cap == LineCap::Round) {
                    emit_round_fan(pe, pe, vec_mul(ne, -1.0f), kPi);
                }
                anchors[n - 1].arr_l_in = vec_add(p_core, vec_mul(ne, r_in));
                anchors[n - 1].arr_r_in = vec_sub(p_core, vec_mul(ne, r_in));
                anchors[n - 1].arr_l_out = vec_add(p_core, vec_mul(ne, r_out));
                anchors[n - 1].arr_r_out = vec_sub(p_core, vec_mul(ne, r_out));
            }
        }

        // Compute interior joins (and all joins for closed subpaths).
        const std::size_t j_begin = is_closed ? 0 : 1;
        const std::size_t j_end = is_closed ? n : (n - 1);
        for (std::size_t i = j_begin; i < j_end; ++i) {
            const std::size_t prev_s = (i + seg_count - 1) % seg_count;
            const std::size_t next_s = i % seg_count;
            const ImVec2 v = pts[i];
            const ImVec2 t0 = seg_t[prev_s];
            const ImVec2 t1 = seg_t[next_s];
            const ImVec2 n0 = seg_n[prev_s];
            const ImVec2 n1 = seg_n[next_s];
            const float turn = t0.x * t1.y - t0.y * t1.x;
            const float cos_a = std::max(-1.0f, std::min(1.0f, dot2(t0, t1)));

            // Nearly collinear straight continuation.
            if (std::fabs(turn) < 1e-5f && cos_a > 0.0f) {
                ImVec2 nm = vec_add(n0, n1);
                const float nl = std::sqrt(nm.x * nm.x + nm.y * nm.y);
                nm = (nl > 1e-6f) ? vec_mul(nm, 1.0f / nl) : n0;
                anchors[i].arr_l_in = anchors[i].dep_l_in = vec_add(v, vec_mul(nm, r_in));
                anchors[i].arr_r_in = anchors[i].dep_r_in = vec_sub(v, vec_mul(nm, r_in));
                anchors[i].arr_l_out = anchors[i].dep_l_out = vec_add(v, vec_mul(nm, r_out));
                anchors[i].arr_r_out = anchors[i].dep_r_out = vec_sub(v, vec_mul(nm, r_out));
                continue;
            }

            const float outer_sign = (turn > 0.0f) ? -1.0f : 1.0f;
            const float inner_sign = -outer_sign;
            const ImVec2 on0 = vec_mul(n0, outer_sign);
            const ImVec2 on1 = vec_mul(n1, outer_sign);
            const ImVec2 in0 = vec_mul(n0, inner_sign);
            const ImVec2 in1 = vec_mul(n1, inner_sign);

            const float one_plus_cos = 1.0f + cos_a;
            const bool can_miter_math = (one_plus_cos > 1e-4f);
            const float miter_ratio = can_miter_math
                ? (1.0f / std::sqrt(0.5f * one_plus_cos))
                : std::numeric_limits<float>::infinity();

            // Inner side: single shared miter vertex if it stays finite and within both segment lengths.
            ImVec2 arr_in_core, dep_in_core, arr_in_aa, dep_in_aa;
            ImVec2 pivot = v;
            bool inner_miter_ok = false;
            if (can_miter_math) {
                const double d_miter = static_cast<double>(r_out) *
                    std::sqrt(std::max(0.0, (1.0 - static_cast<double>(cos_a)) / static_cast<double>(one_plus_cos)));
                if (std::isfinite(d_miter) &&
                    d_miter < 0.5 * static_cast<double>(std::min(seg_len[prev_s], seg_len[next_s]))) {
                    const ImVec2 inner_miter = vec_mul(vec_add(in0, in1), 1.0f / one_plus_cos);
                    const ImVec2 cand_core = vec_add(v, vec_mul(inner_miter, r_in));
                    const ImVec2 cand_aa = vec_add(v, vec_mul(inner_miter, r_out));
                    if (is_finite_pt(cand_core.x, cand_core.y) &&
                        is_finite_pt(cand_aa.x, cand_aa.y)) {
                        arr_in_core = dep_in_core = cand_core;
                        arr_in_aa = dep_in_aa = cand_aa;
                        pivot = arr_in_core;
                        inner_miter_ok = true;
                    }
                }
            }
            if (!inner_miter_ok) {
                arr_in_core = vec_add(v, vec_mul(in0, r_in));
                arr_in_aa = vec_add(v, vec_mul(in0, r_out));
                dep_in_core = vec_add(v, vec_mul(in1, r_in));
                dep_in_aa = vec_add(v, vec_mul(in1, r_out));
                pivot = v;
            }

            // Outer side: Miter (falling back to Bevel on overflow), Bevel, or Round.
            ImVec2 arr_out_core, dep_out_core, arr_out_aa, dep_out_aa;
            bool use_outer_miter = false;
            ImVec2 outer_miter_core(0.0f, 0.0f);
            ImVec2 outer_miter_aa(0.0f, 0.0f);
            if (opts.join == LineJoin::Miter && can_miter_math && miter_ratio <= miter_limit) {
                const ImVec2 outer_miter = vec_mul(vec_add(on0, on1), 1.0f / one_plus_cos);
                outer_miter_core = vec_add(v, vec_mul(outer_miter, r_in));
                outer_miter_aa = vec_add(v, vec_mul(outer_miter, r_out));
                if (is_finite_pt(outer_miter_core.x, outer_miter_core.y) &&
                    is_finite_pt(outer_miter_aa.x, outer_miter_aa.y)) {
                    use_outer_miter = true;
                }
            }
            if (use_outer_miter) {
                arr_out_core = dep_out_core = outer_miter_core;
                arr_out_aa = dep_out_aa = outer_miter_aa;
            } else if (opts.join == LineJoin::Round) {
                arr_out_core = vec_add(v, vec_mul(on0, r_in));
                arr_out_aa = vec_add(v, vec_mul(on0, r_out));
                dep_out_core = vec_add(v, vec_mul(on1, r_in));
                dep_out_aa = vec_add(v, vec_mul(on1, r_out));
                float sweep = std::atan2(
                    on0.x * on1.y - on0.y * on1.x,
                    on0.x * on1.x + on0.y * on1.y);
                if (!can_miter_math)
                    sweep = (outer_sign < 0.0f) ? kPi : -kPi;
                emit_round_fan(v, pivot, on0, sweep);
            } else {
                // Bevel join (or Miter fallback when miter_ratio > miter_limit, overflow, or 180-deg reversal).
                arr_out_core = vec_add(v, vec_mul(on0, r_in));
                arr_out_aa = vec_add(v, vec_mul(on0, r_out));
                dep_out_core = vec_add(v, vec_mul(on1, r_in));
                dep_out_aa = vec_add(v, vec_mul(on1, r_out));

                if (r_in > 0.0f &&
                    is_finite_pt(pivot.x, pivot.y) &&
                    is_finite_pt(arr_out_core.x, arr_out_core.y) &&
                    is_finite_pt(dep_out_core.x, dep_out_core.y)) {
                    push_tri(pivot, draw_col, arr_out_core, draw_col, dep_out_core, draw_col, uv);
                }

                if (aa > 0.0f &&
                    is_finite_pt(arr_out_aa.x, arr_out_aa.y) &&
                    is_finite_pt(dep_out_aa.x, dep_out_aa.y)) {
                    if (!can_miter_math) {
                        // 180-degree reversal: bevel straight across vertex tip along t0.
                        const ImVec2 tip_a = vec_add(arr_out_aa, vec_mul(t0, aa));
                        const ImVec2 tip_d = vec_add(dep_out_aa, vec_mul(t0, aa));
                        if (is_finite_pt(tip_a.x, tip_a.y) && is_finite_pt(tip_d.x, tip_d.y)) {
                            if (r_in > 0.0f &&
                                is_finite_pt(arr_out_core.x, arr_out_core.y) &&
                                is_finite_pt(dep_out_core.x, dep_out_core.y)) {
                                push_quad(
                                    arr_out_core, draw_col, dep_out_core, draw_col,
                                    tip_d, col_trans, tip_a, col_trans, uv);
                                push_tri(arr_out_core, draw_col, arr_out_aa, col_trans, tip_a, col_trans, uv);
                                push_tri(dep_out_core, draw_col, tip_d, col_trans, dep_out_aa, col_trans, uv);
                            } else {
                                push_tri(v, draw_col, arr_out_aa, col_trans, tip_a, col_trans, uv);
                                push_tri(v, draw_col, tip_a, col_trans, tip_d, col_trans, uv);
                                push_tri(v, draw_col, tip_d, col_trans, dep_out_aa, col_trans, uv);
                            }
                        }
                    } else if (r_in > 0.0f &&
                               is_finite_pt(arr_out_core.x, arr_out_core.y) &&
                               is_finite_pt(dep_out_core.x, dep_out_core.y)) {
                        push_quad(
                            arr_out_core, draw_col, dep_out_core, draw_col,
                            dep_out_aa, col_trans, arr_out_aa, col_trans, uv);
                    } else {
                        push_tri(v, draw_col, arr_out_aa, col_trans, dep_out_aa, col_trans, uv);
                    }
                }
            }

            if (outer_sign > 0.0f) {
                // +n is outer (left), -n is inner (right).
                anchors[i].arr_l_in = arr_out_core;
                anchors[i].arr_l_out = arr_out_aa;
                anchors[i].dep_l_in = dep_out_core;
                anchors[i].dep_l_out = dep_out_aa;
                anchors[i].arr_r_in = arr_in_core;
                anchors[i].arr_r_out = arr_in_aa;
                anchors[i].dep_r_in = dep_in_core;
                anchors[i].dep_r_out = dep_in_aa;
            } else {
                // -n is outer (right), +n is inner (left).
                anchors[i].arr_r_in = arr_out_core;
                anchors[i].arr_r_out = arr_out_aa;
                anchors[i].dep_r_in = dep_out_core;
                anchors[i].dep_r_out = dep_out_aa;
                anchors[i].arr_l_in = arr_in_core;
                anchors[i].arr_l_out = arr_in_aa;
                anchors[i].dep_l_in = dep_in_core;
                anchors[i].dep_l_out = dep_in_aa;
            }
        }

        // Emit all segment quads connecting dep[i] to arr[i + 1].
        for (std::size_t i = 0; i < seg_count; ++i) {
            const VertexAnchors& a = anchors[i];
            const VertexAnchors& b = anchors[(i + 1) % n];
            if (r_in > 0.0f) {
                push_quad(
                    a.dep_l_in, draw_col, b.arr_l_in, draw_col,
                    b.arr_r_in, draw_col, a.dep_r_in, draw_col, uv);
            }
            if (aa > 0.0f) {
                push_quad(
                    a.dep_l_in, draw_col, b.arr_l_in, draw_col,
                    b.arr_l_out, col_trans, a.dep_l_out, col_trans, uv);
                push_quad(
                    a.dep_r_in, draw_col, b.arr_r_in, draw_col,
                    b.arr_r_out, col_trans, a.dep_r_out, col_trans, uv);
            }
        }
    }

    flush_batch();
}

void VectorSurface::emit_highlight_last(
    std::uint32_t ring_rgba8,
    std::uint32_t halo_rgba8,
    float ring_width,
    float halo_width) {
    if (!active_ || last_emit_source_ == LastEmitSource::None)
        return;
    StrokeOptions hl_opts;
    hl_opts.join = LineJoin::Round;
    hl_opts.cap = LineCap::Round;
    hl_opts.screen_space_width = true;
    hl_opts.anti_aliased = true;

    std::vector<Subpath> text_paths;
    const std::vector<Subpath>* target = nullptr;
    bool force_close = last_emit_was_fill_;
    if (last_emit_source_ == LastEmitSource::Subpaths) {
        target = &subpaths_;
    } else if (last_emit_source_ == LastEmitSource::Scratch) {
        target = &scratch_subpaths_;
    } else if (last_emit_source_ == LastEmitSource::TextBox) {
        Subpath sp;
        sp.closed = true;
        sp.points.assign(last_text_quad_, last_text_quad_ + 4);
        text_paths.push_back(std::move(sp));
        target = &text_paths;
        force_close = true;
    }
    if (!target || target->empty())
        return;
    if ((halo_rgba8 & IM_COL32_A_MASK) != 0 && halo_width > 0.0f) {
        if (!consume_primitive()) return;
        emit_stroke_geometry(*target, static_cast<ImU32>(halo_rgba8), halo_width, hl_opts, force_close);
    }
    if ((ring_rgba8 & IM_COL32_A_MASK) != 0 && ring_width > 0.0f) {
        if (!consume_primitive()) return;
        emit_stroke_geometry(*target, static_cast<ImU32>(ring_rgba8), ring_width, hl_opts, force_close);
    }
}

bool VectorSurface::fill(std::uint32_t rgba8, const FillOptions& opts) {
    return emit_fill(subpaths_, rgba8, opts);
}

bool VectorSurface::stroke(std::uint32_t rgba8, float width, const StrokeOptions& opts) {
    return emit_stroke(subpaths_, rgba8, width, opts);
}

// ---- Convenience shapes -----------------------------------------------------

bool VectorSurface::polygon_filled(
    const ImVec2* pts,
    std::size_t count,
    std::uint32_t rgba8,
    const FillOptions& opts) {
    if (!pts || count < 3)
        return false;
    scratch_subpaths_.clear();
    std::size_t counter = 0;
    for (std::size_t i = 0; i < count; ++i) {
        if (!is_finite_pt(pts[i].x, pts[i].y)) {
            last_error_ = "vector polygon point must be finite";
            return false;
        }
        const ImVec2 sp = to_screen(pts[i].x, pts[i].y);
        const bool ok = (i == 0)
            ? start_subpath(scratch_subpaths_, counter, sp)
            : append_point(scratch_subpaths_, counter, sp);
        if (!ok)
            return false;
    }
    scratch_subpaths_.back().closed = true;
    return emit_fill(scratch_subpaths_, rgba8, opts);
}

bool VectorSurface::polygon_filled(
    const std::vector<ImVec2>& pts,
    std::uint32_t rgba8,
    const FillOptions& opts) {
    return polygon_filled(pts.data(), pts.size(), rgba8, opts);
}

bool VectorSurface::polyline_stroked(
    const ImVec2* pts,
    std::size_t count,
    bool closed,
    std::uint32_t rgba8,
    float width,
    const StrokeOptions& opts) {
    if (!pts || count == 0 || !std::isfinite(width) || width <= 0.0f)
        return false;
    scratch_subpaths_.clear();
    std::size_t counter = 0;
    for (std::size_t i = 0; i < count; ++i) {
        if (!is_finite_pt(pts[i].x, pts[i].y)) {
            last_error_ = "vector polyline point must be finite";
            return false;
        }
        const ImVec2 sp = to_screen(pts[i].x, pts[i].y);
        const bool ok = (i == 0)
            ? start_subpath(scratch_subpaths_, counter, sp)
            : append_point(scratch_subpaths_, counter, sp);
        if (!ok)
            return false;
    }
    scratch_subpaths_.back().closed = closed;
    return emit_stroke(scratch_subpaths_, rgba8, width, opts);
}

bool VectorSurface::polyline_stroked(
    const std::vector<ImVec2>& pts,
    bool closed,
    std::uint32_t rgba8,
    float width,
    const StrokeOptions& opts) {
    return polyline_stroked(pts.data(), pts.size(), closed, rgba8, width, opts);
}

bool VectorSurface::rect_filled(
    float x,
    float y,
    float w,
    float h,
    std::uint32_t rgba8,
    const FillOptions& opts) {
    if (!is_finite_pt(x, y) || !is_finite_pt(w, h))
        return false;
    const float x0 = std::min(x, x + w);
    const float x1 = std::max(x, x + w);
    const float y0 = std::min(y, y + h);
    const float y1 = std::max(y, y + h);
    if (!is_finite_pt(x0, y0) || !is_finite_pt(x1, y1))
        return false;
    if (x1 <= x0 || y1 <= y0)
        return false;
    const ImVec2 quad[4] = {
        ImVec2(x0, y0),
        ImVec2(x1, y0),
        ImVec2(x1, y1),
        ImVec2(x0, y1),
    };
    return polygon_filled(quad, 4, rgba8, opts);
}

bool VectorSurface::rect_stroked(
    float x,
    float y,
    float w,
    float h,
    std::uint32_t rgba8,
    float width,
    const StrokeOptions& opts) {
    if (!is_finite_pt(x, y) || !is_finite_pt(w, h) || !std::isfinite(width) || width <= 0.0f)
        return false;
    const float x0 = std::min(x, x + w);
    const float x1 = std::max(x, x + w);
    const float y0 = std::min(y, y + h);
    const float y1 = std::max(y, y + h);
    if (!is_finite_pt(x0, y0) || !is_finite_pt(x1, y1))
        return false;
    if (x1 <= x0 && y1 <= y0)
        return false;
    const ImVec2 quad[4] = {
        ImVec2(x0, y0),
        ImVec2(x1, y0),
        ImVec2(x1, y1),
        ImVec2(x0, y1),
    };
    return polyline_stroked(quad, 4, true, rgba8, width, opts);
}

bool VectorSurface::rounded_rect_filled(
    float x,
    float y,
    float w,
    float h,
    float radius,
    std::uint32_t rgba8,
    const FillOptions& opts) {
    if (!is_finite_pt(x, y) || !is_finite_pt(w, h) || !std::isfinite(radius))
        return false;
    const float x0 = std::min(x, x + w);
    const float x1 = std::max(x, x + w);
    const float y0 = std::min(y, y + h);
    const float y1 = std::max(y, y + h);
    if (!is_finite_pt(x0, y0) || !is_finite_pt(x1, y1))
        return false;
    if (x1 <= x0 || y1 <= y0)
        return false;
    const float dx = x1 - x0;
    const float dy = y1 - y0;
    if (!is_finite_pt(dx, dy))
        return false;
    const float r = std::max(0.0f, std::min(radius, 0.5f * std::min(dx, dy)));
    if (r <= 1e-4f)
        return rect_filled(x0, y0, dx, dy, rgba8, opts);

    scratch_subpaths_.clear();
    std::size_t counter = 0;
    if (!append_arc_into(scratch_subpaths_, counter, x1 - r, y0 + r, r, -kHalfPi, 0.0f, false, false))
        return false;
    if (!append_arc_into(scratch_subpaths_, counter, x1 - r, y1 - r, r, 0.0f, kHalfPi, false, true))
        return false;
    if (!append_arc_into(scratch_subpaths_, counter, x0 + r, y1 - r, r, kHalfPi, kPi, false, true))
        return false;
    if (!append_arc_into(scratch_subpaths_, counter, x0 + r, y0 + r, r, kPi, kPi + kHalfPi, false, true))
        return false;
    scratch_subpaths_.back().closed = true;
    return emit_fill(scratch_subpaths_, rgba8, opts);
}

bool VectorSurface::rounded_rect_stroked(
    float x,
    float y,
    float w,
    float h,
    float radius,
    std::uint32_t rgba8,
    float width,
    const StrokeOptions& opts) {
    if (!is_finite_pt(x, y) || !is_finite_pt(w, h) || !std::isfinite(radius) ||
        !std::isfinite(width) || width <= 0.0f) {
        return false;
    }
    const float x0 = std::min(x, x + w);
    const float x1 = std::max(x, x + w);
    const float y0 = std::min(y, y + h);
    const float y1 = std::max(y, y + h);
    if (!is_finite_pt(x0, y0) || !is_finite_pt(x1, y1))
        return false;
    if (x1 <= x0 && y1 <= y0)
        return false;
    const float dx = x1 - x0;
    const float dy = y1 - y0;
    if (!is_finite_pt(dx, dy))
        return false;
    const float r = std::max(0.0f, std::min(radius, 0.5f * std::min(dx, dy)));
    if (r <= 1e-4f)
        return rect_stroked(x0, y0, dx, dy, rgba8, width, opts);

    scratch_subpaths_.clear();
    std::size_t counter = 0;
    if (!append_arc_into(scratch_subpaths_, counter, x1 - r, y0 + r, r, -kHalfPi, 0.0f, false, false))
        return false;
    if (!append_arc_into(scratch_subpaths_, counter, x1 - r, y1 - r, r, 0.0f, kHalfPi, false, true))
        return false;
    if (!append_arc_into(scratch_subpaths_, counter, x0 + r, y1 - r, r, kHalfPi, kPi, false, true))
        return false;
    if (!append_arc_into(scratch_subpaths_, counter, x0 + r, y0 + r, r, kPi, kPi + kHalfPi, false, true))
        return false;
    scratch_subpaths_.back().closed = true;
    return emit_stroke(scratch_subpaths_, rgba8, width, opts);
}

bool VectorSurface::circle_filled(
    float cx,
    float cy,
    float radius,
    std::uint32_t rgba8,
    const FillOptions& opts) {
    return ellipse_filled(cx, cy, radius, radius, rgba8, opts);
}

bool VectorSurface::circle_stroked(
    float cx,
    float cy,
    float radius,
    std::uint32_t rgba8,
    float width,
    const StrokeOptions& opts) {
    return ellipse_stroked(cx, cy, radius, radius, rgba8, width, opts);
}

bool VectorSurface::ellipse_filled(
    float cx,
    float cy,
    float rx,
    float ry,
    std::uint32_t rgba8,
    const FillOptions& opts) {
    if (!is_finite_pt(cx, cy) || !is_finite_pt(rx, ry) || rx <= 0.0f || ry <= 0.0f)
        return false;
    const double frob = std::sqrt(
        static_cast<double>(current_transform_.a) * current_transform_.a +
        static_cast<double>(current_transform_.b) * current_transform_.b +
        static_cast<double>(current_transform_.c) * current_transform_.c +
        static_cast<double>(current_transform_.d) * current_transform_.d);
    const double screen_r = static_cast<double>(std::max(rx, ry)) * std::max(1e-3, frob);
    const int steps = std::max(8, compute_arc_steps(screen_r, kTwoPi));

    scratch_subpaths_.clear();
    std::size_t counter = 0;
    for (int i = 0; i < steps; ++i) {
        const float angle = kTwoPi * (static_cast<float>(i) / static_cast<float>(steps));
        const ImVec2 sp = to_screen(cx + rx * std::cos(angle), cy + ry * std::sin(angle));
        const bool ok = (i == 0)
            ? start_subpath(scratch_subpaths_, counter, sp)
            : append_point(scratch_subpaths_, counter, sp);
        if (!ok)
            return false;
    }
    scratch_subpaths_.back().closed = true;
    return emit_fill(scratch_subpaths_, rgba8, opts);
}

bool VectorSurface::ellipse_stroked(
    float cx,
    float cy,
    float rx,
    float ry,
    std::uint32_t rgba8,
    float width,
    const StrokeOptions& opts) {
    if (!is_finite_pt(cx, cy) || !is_finite_pt(rx, ry) || rx <= 0.0f || ry <= 0.0f ||
        !std::isfinite(width) || width <= 0.0f) {
        return false;
    }
    const double frob = std::sqrt(
        static_cast<double>(current_transform_.a) * current_transform_.a +
        static_cast<double>(current_transform_.b) * current_transform_.b +
        static_cast<double>(current_transform_.c) * current_transform_.c +
        static_cast<double>(current_transform_.d) * current_transform_.d);
    const double screen_r = static_cast<double>(std::max(rx, ry)) * std::max(1e-3, frob);
    const int steps = std::max(8, compute_arc_steps(screen_r, kTwoPi));

    scratch_subpaths_.clear();
    std::size_t counter = 0;
    for (int i = 0; i < steps; ++i) {
        const float angle = kTwoPi * (static_cast<float>(i) / static_cast<float>(steps));
        const ImVec2 sp = to_screen(cx + rx * std::cos(angle), cy + ry * std::sin(angle));
        const bool ok = (i == 0)
            ? start_subpath(scratch_subpaths_, counter, sp)
            : append_point(scratch_subpaths_, counter, sp);
        if (!ok)
            return false;
    }
    scratch_subpaths_.back().closed = true;
    return emit_stroke(scratch_subpaths_, rgba8, width, opts);
}

bool VectorSurface::line(
    float x1,
    float y1,
    float x2,
    float y2,
    std::uint32_t rgba8,
    float width,
    const StrokeOptions& opts) {
    const ImVec2 seg[2] = {ImVec2(x1, y1), ImVec2(x2, y2)};
    return polyline_stroked(seg, 2, false, rgba8, width, opts);
}

bool VectorSurface::bezier_cubic(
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
    const StrokeOptions& opts) {
    if (!is_finite_pt(x0, y0) || !is_finite_pt(c1x, c1y) ||
        !is_finite_pt(c2x, c2y) || !is_finite_pt(x3, y3) ||
        !std::isfinite(width) || width <= 0.0f) {
        return false;
    }
    const ImVec2 p0 = to_screen(x0, y0);
    const ImVec2 p1 = to_screen(c1x, c1y);
    const ImVec2 p2 = to_screen(c2x, c2y);
    const ImVec2 p3 = to_screen(x3, y3);
    if (!is_finite_pt(p0.x, p0.y) || !is_finite_pt(p1.x, p1.y) ||
        !is_finite_pt(p2.x, p2.y) || !is_finite_pt(p3.x, p3.y)) {
        last_error_ = "vector path point must be finite";
        return false;
    }
    scratch_subpaths_.clear();
    std::size_t counter = 0;
    if (!start_subpath(scratch_subpaths_, counter, p0))
        return false;
    if (!flatten_cubic_into(scratch_subpaths_, counter, p0, p1, p2, p3, 0))
        return false;
    return emit_stroke(scratch_subpaths_, rgba8, width, opts);
}

bool VectorSurface::bezier_quad(
    float x0,
    float y0,
    float cx,
    float cy,
    float x2,
    float y2,
    std::uint32_t rgba8,
    float width,
    const StrokeOptions& opts) {
    if (!is_finite_pt(x0, y0) || !is_finite_pt(cx, cy) || !is_finite_pt(x2, y2) ||
        !std::isfinite(width) || width <= 0.0f) {
        return false;
    }
    const ImVec2 p0 = to_screen(x0, y0);
    const ImVec2 p1 = to_screen(cx, cy);
    const ImVec2 p2 = to_screen(x2, y2);
    if (!is_finite_pt(p0.x, p0.y) || !is_finite_pt(p1.x, p1.y) || !is_finite_pt(p2.x, p2.y)) {
        last_error_ = "vector path point must be finite";
        return false;
    }
    scratch_subpaths_.clear();
    std::size_t counter = 0;
    if (!start_subpath(scratch_subpaths_, counter, p0))
        return false;
    if (!flatten_quad_into(scratch_subpaths_, counter, p0, p1, p2, 0))
        return false;
    return emit_stroke(scratch_subpaths_, rgba8, width, opts);
}

// ---- Text measurement and transformed rendering -----------------------------

void VectorSurface::resolve_font(
    const TextOptions& opts,
    ImFont** out_font,
    float* out_size) const {
    ImFont* font = opts.font;
    if (!font && dl_ != nullptr && dl_->_Data != nullptr)
        font = dl_->_Data->Font;
    if (!font && ImGui::GetCurrentContext() != nullptr)
        font = ImGui::GetFont();

    float font_size = (std::isfinite(opts.font_size) && opts.font_size > 0.0f)
        ? opts.font_size
        : 0.0f;
    if (font_size <= 0.0f && dl_ != nullptr && dl_->_Data != nullptr && dl_->_Data->FontSize > 0.0f)
        font_size = dl_->_Data->FontSize;
    if (font_size <= 0.0f && ImGui::GetCurrentContext() != nullptr && ImGui::GetFontSize() > 0.0f)
        font_size = ImGui::GetFontSize();
    if (font_size <= 0.0f && font != nullptr && font->LegacySize > 0.0f)
        font_size = font->LegacySize;
    if (font_size <= 0.0f || !std::isfinite(font_size))
        font_size = 13.0f;

    *out_font = font;
    *out_size = font_size;
}

ImVec2 VectorSurface::measure_text(std::string_view text, const TextOptions& opts) const {
    if (text.empty())
        return ImVec2(0.0f, 0.0f);

    ImFont* font = nullptr;
    float font_size = 13.0f;
    resolve_font(opts, &font, &font_size);

    const float bake_size = std::max(1.0f, std::min(font_size, IMGUI_FONT_SIZE_MAX));
    ImFontBaked* baked = (font != nullptr) ? font->GetFontBaked(bake_size) : nullptr;
    const double scale = (baked != nullptr && baked->Size > 0.0f)
        ? (static_cast<double>(font_size) / static_cast<double>(baked->Size))
        : 1.0;
    const double fallback_adv = static_cast<double>(font_size) * 0.6;

    double line_w = 0.0;
    double max_w = 0.0;
    int lines = 1;
    const char* p = text.data();
    const char* end = text.data() + text.size();
    while (p < end) {
        const std::uint32_t cp = decode_utf8(p, end);
        if (cp == '\n') {
            max_w = std::max(max_w, line_w);
            line_w = 0.0;
            ++lines;
            continue;
        }
        if (cp == '\r')
            continue;
        if (baked != nullptr) {
            line_w += static_cast<double>(baked->GetCharAdvance(to_imgui_wchar(cp))) * scale;
        } else {
            line_w += fallback_adv;
        }
    }
    max_w = std::max(max_w, line_w);
    const double total_h = static_cast<double>(lines) * static_cast<double>(font_size);
    const double kMaxF = static_cast<double>(std::numeric_limits<float>::max());
    const float out_w = std::isfinite(max_w) ? static_cast<float>(std::min(max_w, kMaxF)) : 0.0f;
    const float out_h = std::isfinite(total_h) ? static_cast<float>(std::min(total_h, kMaxF)) : 0.0f;
    return ImVec2(out_w, out_h);
}

bool VectorSurface::draw_text(
    float x,
    float y,
    std::string_view text,
    std::uint32_t rgba8,
    const TextOptions& opts) {
    if (!is_finite_pt(x, y) || text.empty())
        return false;
    if (!consume_primitive())
        return false;

    const float align_x = std::isfinite(opts.align_x) ? opts.align_x : 0.0f;
    const float align_y = std::isfinite(opts.align_y) ? opts.align_y : 0.0f;

    ImFont* font = nullptr;
    float font_size = 13.0f;
    resolve_font(opts, &font, &font_size);

    // Compute per-line widths and total size in one pass.
    const float bake_size = std::max(1.0f, std::min(font_size, IMGUI_FONT_SIZE_MAX));
    ImFontBaked* baked = (font != nullptr) ? font->GetFontBaked(bake_size) : nullptr;
    const float init_scale = (baked != nullptr && baked->Size > 0.0f) ? (font_size / baked->Size) : 1.0f;
    const float fallback_adv = font_size * 0.6f;

    std::vector<float> line_widths;
    float cur_line_w = 0.0f;
    float max_w = 0.0f;
    {
        const char* p = text.data();
        const char* end = text.data() + text.size();
        while (p < end) {
            const std::uint32_t cp = decode_utf8(p, end);
            if (cp == '\n') {
                line_widths.push_back(cur_line_w);
                max_w = std::max(max_w, cur_line_w);
                cur_line_w = 0.0f;
                continue;
            }
            if (cp == '\r')
                continue;
            if (baked != nullptr) {
                // Pre-load glyph so atlas texture and UVs stay immutable during emission.
                const ImFontGlyph* g = baked->FindGlyph(to_imgui_wchar(cp));
                cur_line_w += (g != nullptr ? g->AdvanceX : baked->FallbackAdvanceX) * init_scale;
            } else {
                cur_line_w += fallback_adv;
            }
        }
        line_widths.push_back(cur_line_w);
        max_w = std::max(max_w, cur_line_w);
    }

    const float total_h = static_cast<float>(line_widths.size()) * font_size;
    const float lx0 = x - max_w * align_x;
    const float ly0 = y - total_h * align_y;
    const bool layout_finite =
        std::isfinite(max_w) && std::isfinite(total_h) &&
        is_finite_pt(lx0, ly0) &&
        std::isfinite(lx0 + max_w) && std::isfinite(ly0 + total_h);

    bool hit = false;
    if (layout_finite) {
        constexpr float kTextPad = 2.0f;
        last_text_quad_[0] = to_screen(lx0 - kTextPad, ly0 - kTextPad);
        last_text_quad_[1] = to_screen(lx0 + max_w + kTextPad, ly0 - kTextPad);
        last_text_quad_[2] = to_screen(lx0 + max_w + kTextPad, ly0 + total_h + kTextPad);
        last_text_quad_[3] = to_screen(lx0 - kTextPad, ly0 + total_h + kTextPad);
        last_emit_source_ = LastEmitSource::TextBox;
        last_emit_was_fill_ = true;
    } else {
        last_emit_source_ = LastEmitSource::None;
    }
    if (layout_finite && pointer_inside_clip_ && (!opts.id.empty() || opts.test_hit)) {
        Affine2D inv;
        if (current_transform_.invert(&inv)) {
            const ImVec2 lp = inv.apply(pointer_.screen_pos.x, pointer_.screen_pos.y);
            if (is_finite_pt(lp.x, lp.y) &&
                lp.x >= lx0 && lp.x <= lx0 + max_w &&
                lp.y >= ly0 && lp.y <= ly0 + total_h) {
                if (!opts.id.empty())
                    live_hit_id_ = opts.id;
                hit = true;
            }
        }
    }

    if (!layout_finite || (rgba8 & IM_COL32_A_MASK) == 0 || font == nullptr)
        return hit;

    // Re-fetch baked data after pre-loading all glyphs.
    baked = font->GetFontBaked(bake_size);
    if (!baked)
        return hit;
    const float scale = (baked->Size > 0.0f) ? (font_size / baked->Size) : 1.0f;
    if (!std::isfinite(scale) || scale <= 0.0f)
        return hit;

    const bool pure_translation =
        std::fabs(current_transform_.a - 1.0f) < 1e-5f &&
        std::fabs(current_transform_.d - 1.0f) < 1e-5f &&
        std::fabs(current_transform_.b) < 1e-5f &&
        std::fabs(current_transform_.c) < 1e-5f;

    ImVec2 snapped_origin(0.0f, 0.0f);
    if (pure_translation) {
        const ImVec2 screen_orig = to_screen(lx0, ly0);
        if (!is_finite_pt(screen_orig.x, screen_orig.y))
            return hit;
        snapped_origin.x = std::floor(screen_orig.x + 0.5f);
        snapped_origin.y = std::floor(screen_orig.y + 0.5f);
        if (!is_finite_pt(snapped_origin.x, snapped_origin.y))
            return hit;
    }

    auto map_text_pt = [&](float lx, float ly) -> ImVec2 {
        if (pure_translation)
            return ImVec2(snapped_origin.x + (lx - lx0), snapped_origin.y + (ly - ly0));
        return current_transform_.apply(lx, ly);
    };

    const bool push_tex =
        (dl_ != nullptr && font->OwnerAtlas != nullptr &&
         dl_->_CmdHeader.TexRef != font->OwnerAtlas->TexRef);
    ScopedDrawListTexture tex_guard(
        push_tex ? dl_ : nullptr,
        push_tex ? font->OwnerAtlas->TexRef : ImTextureRef());

    const ImU32 col = static_cast<ImU32>(rgba8);
    const ImU32 col_untinted = col | ~IM_COL32_A_MASK;

    std::size_t line_idx = 0;
    float pen_x = lx0 + (max_w - line_widths[0]) * align_x;
    float pen_y = ly0;

    const char* p = text.data();
    const char* end = text.data() + text.size();
    while (p < end) {
        const std::uint32_t cp = decode_utf8(p, end);
        if (cp == '\n') {
            ++line_idx;
            pen_x = lx0 + (max_w - line_widths[line_idx]) * align_x;
            pen_y += font_size;
            continue;
        }
        if (cp == '\r')
            continue;

        const ImFontGlyph* glyph = baked->FindGlyph(to_imgui_wchar(cp));
        if (!glyph)
            continue;

        if (glyph->Visible && is_finite_pt(pen_x, pen_y)) {
            const float gx0 = pen_x + glyph->X0 * scale;
            const float gy0 = pen_y + glyph->Y0 * scale;
            const float gx1 = pen_x + glyph->X1 * scale;
            const float gy1 = pen_y + glyph->Y1 * scale;

            if (is_finite_pt(gx0, gy0) && is_finite_pt(gx1, gy1)) {
                const ImVec2 q0 = map_text_pt(gx0, gy0);
                const ImVec2 q1 = map_text_pt(gx1, gy0);
                const ImVec2 q2 = map_text_pt(gx1, gy1);
                const ImVec2 q3 = map_text_pt(gx0, gy1);
                if (is_finite_pt(q0.x, q0.y) && is_finite_pt(q1.x, q1.y) &&
                    is_finite_pt(q2.x, q2.y) && is_finite_pt(q3.x, q3.y)) {
                    const ImU32 gcol = glyph->Colored ? col_untinted : col;
                    push_textured_quad(
                        q0, ImVec2(glyph->U0, glyph->V0),
                        q1, ImVec2(glyph->U1, glyph->V0),
                        q2, ImVec2(glyph->U1, glyph->V1),
                        q3, ImVec2(glyph->U0, glyph->V1),
                        gcol);
                }
            }
        }
        pen_x += glyph->AdvanceX * scale;
    }

    flush_batch();
    return hit;
}

}  // namespace caliper_ui
