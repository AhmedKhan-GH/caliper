#include "live/ui_scene_host.h"

#include "caliper/live_net.h"
#include "live/camera_drag.h"
#include "live/camera_input.h"
#include "live/live_scene.h"
#include "live/live_views_scene.h"
#include "live/scene_overlays.h"
#include "net/wire.h"
#include "scene/camera.h"
#include "scene/path.h"
#include "scene/pick.h"
#include "ui/sternbild_theme.h"

#if defined(CALIPER_HAVE_DRAW)
#include "draw/draw_host.h"
#include "draw/draw_runtime.h"
#endif

#include <imgui.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <optional>
#include <set>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace caliper_live_views {
namespace {

constexpr int kMaxViewportTargetPx = 8192;
constexpr int kViewportResizeHysteresisPx = 8;
constexpr double kHoverPickIntervalMs = 33.0;  // ~30 Hz hover picking
constexpr int kViewportIdleEvictFrames = 2;
constexpr std::size_t kMaxCachedViewports = 32;

std::uint64_t fnv1a_init() {
    return 14695981039346656037ull;
}

void fnv1a_mix_bytes(std::uint64_t& h, const void* data, std::size_t n) {
    const auto* p = static_cast<const std::uint8_t*>(data);
    for (std::size_t i = 0; i < n; ++i) {
        h ^= static_cast<std::uint64_t>(p[i]);
        h *= 1099511628211ull;
    }
}

template <class T>
void fnv1a_mix(std::uint64_t& h, const T& v) {
    fnv1a_mix_bytes(h, &v, sizeof(T));
}

std::string hex_u64(std::uint64_t v) {
    char buf[17];
    std::snprintf(buf, sizeof buf, "%016llx", static_cast<unsigned long long>(v));
    return std::string(buf);
}

// SceneTree entity paths forbid leading '/' and restrict segments to [A-Za-z0-9_.-]{1,63}.
std::string luau_part_entity_path(std::string_view part_id) {
    std::string candidate = "luau/";
    candidate.append(part_id.data(), part_id.size());
    if (part_id.find('/') == std::string_view::npos && caliper_scene::valid_path(candidate))
        return candidate;
    std::uint64_t h = fnv1a_init();
    fnv1a_mix_bytes(h, part_id.data(), part_id.size());
    return "luau/id_" + hex_u64(h);
}

caliper_net::Json unpack_color_json(std::uint32_t c) {
    caliper_net::Json arr = caliper_net::Json::array();
    arr.push(caliper_net::Json(static_cast<std::int64_t>(c & 0xffu)));
    arr.push(caliper_net::Json(static_cast<std::int64_t>((c >> 8) & 0xffu)));
    arr.push(caliper_net::Json(static_cast<std::int64_t>((c >> 16) & 0xffu)));
    arr.push(caliper_net::Json(static_cast<std::int64_t>((c >> 24) & 0xffu)));
    return arr;
}

std::vector<std::uint8_t> unpack_color_bytes(const std::uint32_t* colors, std::size_t n) {
    std::vector<std::uint8_t> out(n * 4);
    for (std::size_t i = 0; i < n; ++i) {
        const std::uint32_t c = colors[i];
        out[i * 4 + 0] = static_cast<std::uint8_t>(c & 0xffu);
        out[i * 4 + 1] = static_cast<std::uint8_t>((c >> 8) & 0xffu);
        out[i * 4 + 2] = static_cast<std::uint8_t>((c >> 16) & 0xffu);
        out[i * 4 + 3] = static_cast<std::uint8_t>((c >> 24) & 0xffu);
    }
    return out;
}

#if defined(CALIPER_HAVE_DRAW)
class FilteredDrawFeed final : public caliper_draw::DrawFeed {
public:
    void configure(caliper_draw::DrawFeed* base, const std::string& program_filter) {
        if (base_ != base || filter_ != program_filter) {
            base_ = base;
            filter_ = program_filter;
            ++salt_;
        }
    }

    std::uint64_t revision() const override {
        const std::uint64_t r = base_ ? base_->revision() : 0ull;
        return r ^ (salt_ * 0x9e3779b97f4a7c15ull);
    }

    std::vector<caliper_draw::PanelProgram> programs() const override {
        std::vector<caliper_draw::PanelProgram> out;
        if (!base_)
            return out;
        for (caliper_draw::PanelProgram& p : base_->programs()) {
            if (filter_.empty() || p.instance.program == filter_)
                out.push_back(std::move(p));
        }
        return out;
    }

    void frame(caliper_draw::DrawRuntime& runtime, caliper_draw::FrameInputs* in) override {
        if (base_)
            base_->frame(runtime, in);
    }

    void status(const caliper_draw::DrawRuntime& runtime) override {
        if (base_)
            base_->status(runtime);
    }

    caliper_draw::DrawChecks checks() const override {
        return base_ ? base_->checks() : caliper_draw::DrawChecks::pieces();
    }

private:
    caliper_draw::DrawFeed* base_ = nullptr;
    std::string filter_;
    std::uint64_t salt_ = 1;
};
#endif

caliper_host::LabelRect draw_viewport_axes_mark(ImDrawList* dl, const SceneView& view, ImVec2 corner) {
    const caliper_scene::ViewCamera cam = view.effective_camera();
    if (std::holds_alternative<caliper_scene::PanZoom>(cam) || !view.width() || !view.height())
        return {};
    const caliper_scene::CameraMatrices m =
        caliper_scene::camera_matrices(cam, view.tree(), view.width(), view.height());
    if (!m.ok)
        return {};
    const float font = ImGui::GetFontSize();
    const float len = std::round(1.6f * font);
    const float margin = std::round(0.8f * font);
    const ImVec2 c(corner.x - margin - len - font * 0.5f, corner.y - margin - len - font * 0.5f);
    struct Arrow {
        float dx, dy, depth;
        const char* name;
        ImU32 color;
    };
    Arrow arrows[3] = {
        {0, 0, 0, "x", sternbild::col::axis_x},
        {0, 0, 0, "y", sternbild::col::axis_y},
        {0, 0, 0, "z", sternbild::col::axis_z},
    };
    for (int i = 0; i < 3; ++i) {
        arrows[i].dx = static_cast<float>(m.view.at(0, i));
        arrows[i].dy = -static_cast<float>(m.view.at(1, i));
        arrows[i].depth = static_cast<float>(m.view.at(2, i));
        if (!std::isfinite(arrows[i].dx) || !std::isfinite(arrows[i].dy) || !std::isfinite(arrows[i].depth))
            return {};
    }
    std::sort(std::begin(arrows), std::end(arrows), [](const Arrow& a, const Arrow& b) {
        return a.depth < b.depth;
    });
    const ImU32 shade = sternbild::col::shade(140);
    dl->AddCircleFilled(c, len + font * 0.5f, sternbild::col::shade(70));
    for (const Arrow& a : arrows) {
        const ImVec2 tip(c.x + a.dx * len, c.y + a.dy * len);
        dl->AddLine(c, tip, shade, 4.0f);
        dl->AddLine(c, tip, a.color, 2.0f);
        const ImVec2 ts = ImGui::CalcTextSize(a.name);
        const ImVec2 at(
            std::round(c.x + a.dx * (len + font * 0.45f) - ts.x * 0.5f),
            std::round(c.y + a.dy * (len + font * 0.45f) - ts.y * 0.5f));
        dl->AddText(ImVec2(at.x + 1.0f, at.y + 1.0f), shade, a.name);
        dl->AddText(at, a.color, a.name);
    }
    const float r = len + font;
    return {c.x - r, c.y - r, c.x + r, c.y + r};
}

caliper_scene::Aabb default_orbit_bounds() {
    caliper_scene::Aabb b;
    b.lo[0] = b.lo[1] = b.lo[2] = -1.0;
    b.hi[0] = b.hi[1] = b.hi[2] = 1.0;
    b.valid = true;
    return b;
}

bool has_explicit_camera_opts(const caliper_ui::UiSceneOpts& opts) {
    return !opts.camera.empty() ||
           opts.y_down.has_value() ||
           opts.center_x.has_value() ||
           opts.center_y.has_value() ||
           opts.half_height.has_value() ||
           opts.target.has_value() ||
           opts.distance.has_value() ||
           opts.azimuth.has_value() ||
           opts.elevation.has_value() ||
           !opts.up.empty();
}

caliper_scene::ViewCamera build_initial_camera(
    const caliper_ui::UiSceneOpts& opts,
    bool want_3d,
    bool has_pan_zoom_program) {
    if (want_3d) {
        caliper_scene::Orbit o;
        o.up = (opts.up == "z") ? caliper_scene::Axis::PosZ : caliper_scene::Axis::PosY;
        if (opts.target.has_value()) {
            o.target[0] = (*opts.target)[0];
            o.target[1] = (*opts.target)[1];
            o.target[2] = (*opts.target)[2];
        }
        o.distance = opts.distance.value_or(3.0);
        if (opts.azimuth.has_value())
            o.azimuth = (*opts.azimuth) * caliper_scene::kPi / 180.0;
        if (opts.elevation.has_value())
            o.elevation = std::clamp(*opts.elevation, -89.0, 89.0) * caliper_scene::kPi / 180.0;
        return o;
    }

    caliper_scene::PanZoom pz;
    pz.y_down = opts.y_down.value_or(false);
    pz.center[0] = opts.center_x.value_or(0.0);
    pz.center[1] = opts.center_y.value_or(0.0);
    if (opts.half_height.has_value())
        pz.half_height = *opts.half_height;
    else
        pz.half_height = has_pan_zoom_program ? 1.0 : 1.25;
    return pz;
}

}  // namespace

struct UiSceneHost::Impl {
    struct ViewportKey {
        std::string panel_id;
        std::string viewport_id;
        bool operator<(const ViewportKey& o) const {
            if (panel_id != o.panel_id) return panel_id < o.panel_id;
            return viewport_id < o.viewport_id;
        }
    };

    struct PartKey {
        std::string path;
        bool is_lines = false;
        bool operator<(const PartKey& o) const {
            if (path != o.path) return path < o.path;
            return is_lines < o.is_lines;
        }
    };

    enum class PickKind { None, Click, Hover };

    struct ViewportEntry {
        std::unique_ptr<SceneView> owned_view;
        bool described = false;
        bool is_3d = false;
        std::string up_applied;
        bool camera_initialized = false;
        caliper_scene::ViewCamera initial_camera = caliper_scene::PanZoom{};
        std::uint64_t next_seq = 0;

        // Interactive camera drag state.
        bool drag_down = false;
        int drag_button = 0;
        CameraPress<SceneCameraState> press;

        // Cached Luau staged batches (owned viewports only).
        std::map<PartKey, std::uint64_t> part_digests;
        std::map<std::string, std::string> path_to_part;
        std::set<PartKey> emitted_this_frame;

#if defined(CALIPER_HAVE_DRAW)
        FilteredDrawFeed filtered_feed;
#endif

        // GPU click + 30 Hz hover picking state.
        std::uint64_t view_serial = 0;
        PickKind pending_kind = PickKind::None;
        bool entity_pending = false;
        bool program_pending = false;
        std::uint64_t program_ticket = 0;
        float pick_x_phys = 0.0f;
        float pick_y_phys = 0.0f;
        std::optional<caliper_ui::UiPickData> entity_pick;
        float entity_depth = 1.0f;
        std::optional<caliper_ui::UiPickData> program_pick;
        float program_depth = 1.0f;
        std::optional<caliper_ui::UiPickData> frame_click_pick;
        std::optional<caliper_ui::UiPickData> hover_pick;
        bool has_hover_attempt = false;
        std::chrono::steady_clock::time_point last_hover_request{};
        int last_used_frame = 0;
        std::uint64_t last_used_seq = 0;
    };

    struct ActiveViewport {
        bool open = false;
        ViewportEntry* entry = nullptr;
        SceneView* view = nullptr;
        bool borrowed = false;
        bool saved_borrowed_state = false;
        bool prev_scale_bar = false;
        caliper_draw::DrawFeed* prev_draw_feed = nullptr;
        caliper_draw::DrawFeed* feed = nullptr;
        bool has_pan_zoom_program = false;
        bool has_orbit_program = false;
        ImVec2 rmin{0.0f, 0.0f};
        ImVec2 rmax{0.0f, 0.0f};
        int want_w = 1;
        int want_h = 1;
        caliper_ui::UiSceneOpts opts;
        caliper_ui::UiCanvasInput canvas_input;
        caliper_ui::UiLookColors look;
    };

    caliper_gfx::Backend* gfx = nullptr;
    const caliper_gfx::ProgramDesc* programs = nullptr;
    BackendOpener opener;
    float pixel_scale = 1.0f;
    DrawFeedResolver draw_feed_resolver;
    PanelSceneResolver panel_scene_resolver;
    LiveSceneResolver live_scene_resolver;
    BeforeDrawHook before_draw_hook;
    PreRenderWritesHook pre_render_writes_hook;

    std::map<ViewportKey, std::unique_ptr<ViewportEntry>> viewports;
    ActiveViewport active;
    int fallback_frame = 0;
    std::uint64_t use_seq = 0;

    void restore_borrowed_view() {
        if (active.open && active.borrowed && active.view && active.saved_borrowed_state) {
            active.view->set_scale_bar(active.prev_scale_bar);
            active.view->set_draw_feed(active.prev_draw_feed);
        }
        active.saved_borrowed_state = false;
    }

    void evict_stale_viewports(int cur_frame, const ViewportKey& keep_key) {
        for (auto it = viewports.begin(); it != viewports.end();) {
            const bool is_keep = (it->first.panel_id == keep_key.panel_id &&
                                  it->first.viewport_id == keep_key.viewport_id);
            const bool is_active = (active.open && it->second && it->second.get() == active.entry);
            if (!is_keep && !is_active && it->second) {
                const int last = it->second->last_used_frame;
                if (cur_frame < last || (cur_frame - last) > kViewportIdleEvictFrames) {
                    it = viewports.erase(it);
                    continue;
                }
            }
            ++it;
        }
        while (viewports.size() > kMaxCachedViewports) {
            auto victim = viewports.end();
            for (auto it = viewports.begin(); it != viewports.end(); ++it) {
                const bool is_keep = (it->first.panel_id == keep_key.panel_id &&
                                      it->first.viewport_id == keep_key.viewport_id);
                const bool is_active = (active.open && it->second && it->second.get() == active.entry);
                if (is_keep || is_active || !it->second)
                    continue;
                if (victim == viewports.end() ||
                    it->second->last_used_seq < victim->second->last_used_seq) {
                    victim = it;
                }
            }
            if (victim == viewports.end())
                break;
            viewports.erase(victim);
        }
    }

    bool ensure_backend() {
        if (gfx && programs)
            return true;
        if (!opener)
            return false;
        caliper_gfx::Backend* b = nullptr;
        const caliper_gfx::ProgramDesc* p = nullptr;
        if (opener(&b, &p) && b && p) {
            gfx = b;
            programs = p;
            return true;
        }
        return false;
    }

    void adopt_view_serial(ViewportEntry& vp, const SceneView& view) {
        if (vp.view_serial == view.serial())
            return;
        vp.view_serial = view.serial();
        vp.pending_kind = PickKind::None;
        vp.entity_pending = false;
        vp.program_pending = false;
        vp.program_ticket = 0;
        vp.entity_pick.reset();
        vp.program_pick.reset();
        vp.frame_click_pick.reset();
        vp.hover_pick.reset();
        vp.drag_down = false;
        vp.press = {};
    }

    bool compute_viewport_clip(
        const SceneView& view,
        bool has_pan_zoom_program,
        ImVec2 rmin,
        ImVec2 rmax,
        int fb_w,
        int fb_h,
        caliper_scene::Mat4* out_clip,
        double* out_panzoom_aspect) const {
        const double w = std::max(1.0, static_cast<double>(rmax.x - rmin.x));
        const double h = std::max(1.0, static_cast<double>(rmax.y - rmin.y));
        const double aspect = w / h;
        const caliper_scene::ViewCamera cam = view.effective_camera();

        if (const auto* pz = std::get_if<caliper_scene::PanZoom>(&cam)) {
            const bool normalized =
                !view.tree().scene_bounds().valid &&
                (view.normalized_program_camera() || has_pan_zoom_program);
            const double eff_aspect = normalized ? 1.0 : aspect;
            if (out_panzoom_aspect)
                *out_panzoom_aspect = eff_aspect;
            if (out_clip)
                *out_clip = caliper_scene::panzoom_projection(*pz, eff_aspect);
            return true;
        }

        if (out_panzoom_aspect)
            *out_panzoom_aspect = aspect;

        const uint32_t pw = static_cast<uint32_t>(std::max(1, view.width() ? int(view.width()) : fb_w));
        const uint32_t ph = static_cast<uint32_t>(std::max(1, view.height() ? int(view.height()) : fb_h));
        caliper_scene::CameraMatrices cm = caliper_scene::camera_matrices(cam, view.tree(), pw, ph);
        if (!cm.ok) {
            if (const auto* o = std::get_if<caliper_scene::Orbit>(&cam)) {
                cm.view = caliper_scene::orbit_view(*o);
                cm.proj = caliper_scene::orbit_projection(*o, default_orbit_bounds(), aspect);
                cm.ok = true;
            }
        }
        if (!cm.ok)
            return false;
        if (out_clip)
            *out_clip = cm.proj * cm.view;
        return true;
    }

    std::pair<float, float> project_world_to_pixels(
        const SceneView& view,
        bool has_pan_zoom_program,
        ImVec2 rmin,
        ImVec2 rmax,
        int fb_w,
        int fb_h,
        double x,
        double y,
        double z) const {
        const double w = std::max(1.0, static_cast<double>(rmax.x - rmin.x));
        const double h = std::max(1.0, static_cast<double>(rmax.y - rmin.y));
        caliper_scene::Mat4 clip;
        if (!compute_viewport_clip(view, has_pan_zoom_program, rmin, rmax, fb_w, fb_h, &clip, nullptr))
            return {static_cast<float>(w * 0.5), static_cast<float>(h * 0.5)};
        double hp[4] = {};
        caliper_scene::transform_h(clip, {x, y, z}, hp);
        if (!std::isfinite(hp[3]) || std::fabs(hp[3]) < 1e-12)
            return {static_cast<float>(w * 0.5), static_cast<float>(h * 0.5)};
        const double nx = hp[0] / hp[3];
        const double ny = hp[1] / hp[3];
        const float px = static_cast<float>((nx + 1.0) * 0.5 * w);
        const float py = static_cast<float>((1.0 - ny) * 0.5 * h);
        return {px, py};
    }

    std::tuple<double, double, double> unproject_pixels_to_world(
        const SceneView& view,
        bool has_pan_zoom_program,
        ImVec2 rmin,
        ImVec2 rmax,
        int fb_w,
        int fb_h,
        float px,
        float py,
        double z) const {
        const double w = std::max(1.0, static_cast<double>(rmax.x - rmin.x));
        const double h = std::max(1.0, static_cast<double>(rmax.y - rmin.y));
        const double nx = (static_cast<double>(px) / w) * 2.0 - 1.0;
        const double ny = 1.0 - (static_cast<double>(py) / h) * 2.0;

        const caliper_scene::ViewCamera cam = view.effective_camera();
        if (const auto* pz = std::get_if<caliper_scene::PanZoom>(&cam)) {
            const bool normalized =
                !view.tree().scene_bounds().valid &&
                (view.normalized_program_camera() || has_pan_zoom_program);
            const double eff_aspect = normalized ? 1.0 : (w / h);
            const double half_w = pz->half_height * eff_aspect;
            const double wx = pz->center[0] + nx * half_w;
            const double wy = pz->y_down
                ? (pz->center[1] - ny * pz->half_height)
                : (pz->center[1] + ny * pz->half_height);
            return {wx, wy, z};
        }

        caliper_scene::Mat4 clip;
        if (!compute_viewport_clip(view, has_pan_zoom_program, rmin, rmax, fb_w, fb_h, &clip, nullptr))
            return {0.0, 0.0, z};
        caliper_scene::Mat4 inv;
        if (!caliper_scene::inverse(clip, &inv))
            return {0.0, 0.0, z};

        auto unproject_ndc = [&](double ndc_z) -> std::optional<caliper_scene::Vec3> {
            double p[4] = {};
            for (int r = 0; r < 4; ++r) {
                p[r] = inv.at(r, 0) * nx + inv.at(r, 1) * ny + inv.at(r, 2) * ndc_z + inv.at(r, 3);
            }
            if (!std::isfinite(p[3]) || std::fabs(p[3]) < 1e-12)
                return std::nullopt;
            return caliper_scene::Vec3{p[0] / p[3], p[1] / p[3], p[2] / p[3]};
        };

        const auto p0 = unproject_ndc(0.0);
        const auto p1 = unproject_ndc(1.0);
        if (!p0 || !p1)
            return {0.0, 0.0, z};
        const caliper_scene::Vec3 d{p1->x - p0->x, p1->y - p0->y, p1->z - p0->z};
        if (std::fabs(d.z) > 1e-9) {
            const double t = (z - p0->z) / d.z;
            return {p0->x + t * d.x, p0->y + t * d.y, z};
        }
        // Ray nearly parallel to plane world.z == z: project orbit target onto ray.
        caliper_scene::Vec3 tgt{0.0, 0.0, z};
        if (const auto* o = std::get_if<caliper_scene::Orbit>(&cam))
            tgt = {o->target[0], o->target[1], o->target[2]};
        const double dd = d.x * d.x + d.y * d.y + d.z * d.z;
        if (dd > 1e-12) {
            const double t = ((tgt.x - p0->x) * d.x + (tgt.y - p0->y) * d.y + (tgt.z - p0->z) * d.z) / dd;
            return {p0->x + t * d.x, p0->y + t * d.y, p0->z + t * d.z};
        }
        return {p0->x, p0->y, z};
    }

    caliper_ui::UiPickData build_entity_pick_data(
        const ViewportEntry& vp,
        const SceneView& view,
        const caliper_scene::Hit& hit) const {
        caliper_ui::UiPickData out;
        const std::string raw_path = view.tree().path(hit.entity);
        if (const auto it = vp.path_to_part.find(raw_path); it != vp.path_to_part.end()) {
            out.entity = it->second;
        } else if (raw_path.rfind("luau/", 0) == 0) {
            out.entity = raw_path.substr(5);
        } else if (!raw_path.empty() && raw_path[0] == '/') {
            out.entity = raw_path.substr(1);
        } else {
            out.entity = raw_path;
        }

        std::int64_t idx = static_cast<std::int64_t>(hit.item);
        if (hit.primitive == caliper_scene::Primitive::Image &&
            hit.part == caliper_scene::DrawPart::Batch) {
            const caliper_scene::Batch* b = view.tree().batch(hit.entity, caliper_scene::Primitive::Image);
            idx = (hit.has_pixel && b)
                ? static_cast<std::int64_t>(hit.pixel[1]) * b->image_width + hit.pixel[0]
                : 0;
        }
        out.index = idx;
        out.row_id = view.row_id(raw_path, hit.primitive, idx);

        if (hit.has_position) {
            out.x = hit.position.x;
            out.y = hit.position.y;
            out.z = hit.position.z;
        } else if (view.width() > 0 && view.height() > 0 && active.open) {
            const caliper_scene::PickWindow win = caliper_scene::pick_window(
                vp.pick_x_phys, vp.pick_y_phys, caliper_scene::PickWindow{}.radius, view.width(), view.height());
            const double px_phys = static_cast<double>(win.x0) + static_cast<double>(hit.texel[0]) + 0.5;
            const double py_phys = static_cast<double>(win.y0) + static_cast<double>(hit.texel[1]) + 0.5;
            const float rect_w = std::max(1.0f, active.rmax.x - active.rmin.x);
            const float rect_h = std::max(1.0f, active.rmax.y - active.rmin.y);
            const float lx = static_cast<float>(px_phys * rect_w / view.width());
            const float ly = static_cast<float>(py_phys * rect_h / view.height());
            const auto [wx, wy, wz] = unproject_pixels_to_world(
                view,
                active.has_pan_zoom_program,
                active.rmin,
                active.rmax,
                active.want_w,
                active.want_h,
                lx,
                ly,
                0.0);
            out.x = wx;
            out.y = wy;
            out.z = wz;
        }
        return out;
    }

#if defined(CALIPER_HAVE_DRAW)
    caliper_ui::UiPickData build_program_pick_data(const caliper_draw::PickedItem& picked) const {
        caliper_ui::UiPickData out;
        out.program = picked.program;
        out.item = static_cast<std::int64_t>(picked.item);
        out.step = picked.step;
        for (const auto& kv : picked.fields)
            out.fields[kv.first] = kv.second;
        if (const auto it = out.fields.find("index"); it != out.fields.end() && std::isfinite(it->second))
            out.index = static_cast<std::int64_t>(std::llround(it->second));
        else
            out.index = static_cast<std::int64_t>(picked.item);
        return out;
    }
#endif

    void request_pick_at(ViewportEntry& vp, SceneView& view, PickKind kind, float mx_phys, float my_phys) {
        std::string why;
        vp.pending_kind = kind;
        vp.pick_x_phys = mx_phys;
        vp.pick_y_phys = my_phys;
        vp.entity_pick.reset();
        vp.program_pick.reset();
        vp.entity_depth = 1.0f;
        vp.program_depth = 1.0f;

        vp.entity_pending = view.request_pick(mx_phys, my_phys, &why);
        vp.program_ticket = view.request_program_pick(mx_phys, my_phys, &why);
        vp.program_pending = (vp.program_ticket != 0);
        if (!vp.entity_pending && !vp.program_pending) {
            if (kind == PickKind::Hover)
                vp.hover_pick.reset();
            vp.pending_kind = PickKind::None;
        }
    }

    void poll_pending_pick(ViewportEntry& vp, SceneView& view) {
        if (vp.pending_kind == PickKind::None)
            return;

        if (vp.entity_pending) {
            caliper_scene::Hit hit;
            const caliper_scene::PickResult pr = view.poll_pick(&hit);
            if (pr != caliper_scene::PickResult::Pending) {
                vp.entity_pending = false;
                if (pr == caliper_scene::PickResult::Hit &&
                    hit.part != caliper_scene::DrawPart::Frustum &&
                    hit.part != caliper_scene::DrawPart::Axes) {
                    vp.entity_pick = build_entity_pick_data(vp, view, hit);
                    vp.entity_depth = hit.depth;
                }
            }
        }

        if (vp.program_pending) {
#if defined(CALIPER_HAVE_DRAW)
            caliper_draw::PickedItem picked;
            float depth = 1.0f;
            const caliper_scene::PickResult pr = view.poll_program_pick(vp.program_ticket, &picked, &depth);
            if (pr != caliper_scene::PickResult::Pending) {
                vp.program_pending = false;
                vp.program_ticket = 0;
                if (pr == caliper_scene::PickResult::Hit) {
                    vp.program_pick = build_program_pick_data(picked);
                    vp.program_depth = depth;
                }
            }
#else
            vp.program_pending = false;
            vp.program_ticket = 0;
#endif
        }

        if (vp.entity_pending || vp.program_pending)
            return;

        std::optional<caliper_ui::UiPickData> winner;
        if (vp.program_pick.has_value() &&
            (!vp.entity_pick.has_value() || !(vp.entity_depth < vp.program_depth))) {
            winner = std::move(vp.program_pick);
        } else if (vp.entity_pick.has_value()) {
            winner = std::move(vp.entity_pick);
        }
        vp.entity_pick.reset();
        vp.program_pick.reset();

        const PickKind resolved_kind = vp.pending_kind;
        vp.pending_kind = PickKind::None;

        if (resolved_kind == PickKind::Click) {
            vp.frame_click_pick = winner;
            if (winner.has_value())
                vp.hover_pick = winner;
        } else if (resolved_kind == PickKind::Hover) {
            vp.hover_pick = winner;
        }
    }

    void cancel_pending_hover_pick(ViewportEntry& vp, SceneView& view) {
        vp.hover_pick.reset();
        if (vp.pending_kind != PickKind::Hover)
            return;
        if (vp.entity_pending) {
            caliper_scene::Hit hit;
            (void)view.poll_pick(&hit);
        }
        if (vp.program_pending) {
#if defined(CALIPER_HAVE_DRAW)
            caliper_draw::PickedItem picked;
            float depth = 1.0f;
            (void)view.poll_program_pick(vp.program_ticket, &picked, &depth);
#endif
        }
        vp.pending_kind = PickKind::None;
        vp.entity_pending = false;
        vp.program_pending = false;
        vp.program_ticket = 0;
        vp.entity_pick.reset();
        vp.program_pick.reset();
        vp.entity_depth = 1.0f;
        vp.program_depth = 1.0f;
    }

    void draw_viewport_overlays(
        ImDrawList* dl,
        const SceneView& view,
        ImVec2 p0,
        ImVec2 p1,
        const caliper_ui::UiSceneOpts& opts,
        const caliper_ui::UiLookColors& look) {
        const ImVec2 size(p1.x - p0.x, p1.y - p0.y);
        std::vector<caliper_host::LabelRect> keep_clear;

        if (!view.notes().empty()) {
            const std::string& message = view.notes().back();
            const float pad = 5.0f;
            const ImVec2 text = ImGui::CalcTextSize(message.c_str());
            const ImVec2 top(p0.x + pad, std::max(p0.y, p1.y - text.y - 2.0f * pad));
            const ImU32 bg = look.deep ? look.deep : sternbild::col::deep;
            dl->AddRectFilled(top, p1, bg);
            dl->AddText(ImVec2(top.x + pad, top.y + pad), sternbild::col::warning, message.c_str());
            keep_clear.push_back({top.x, top.y, p1.x, p1.y});
        }

        const ImU32 ink = look.text ? look.text : sternbild::col::parchment;
        const ImU32 shade = sternbild::col::shade(160);

        if (opts.scale_bar.value_or(false)) {
            if (const caliper_scene::ScaleBar bar = view.scale_bar(size.x, size.y); bar.visible) {
                const float len = static_cast<float>(bar.pixels);
                const float m = 12.0f;
                const ImVec2 a(p0.x + m, p1.y - m);
                const ImVec2 b(p0.x + m + len, p1.y - m);
                dl->AddLine(a, b, ink, 2.0f);
                dl->AddLine(a, ImVec2(a.x, a.y - 5.0f), ink, 2.0f);
                dl->AddLine(b, ImVec2(b.x, b.y - 5.0f), ink, 2.0f);
                const ImVec2 at(a.x, a.y - 6.0f - ImGui::GetTextLineHeight());
                dl->AddText(at, ink, bar.label.c_str());
                const float label_w = ImGui::CalcTextSize(bar.label.c_str()).x;
                keep_clear.push_back({a.x - 2.0f, at.y - 2.0f, std::max(b.x, at.x + label_w) + 2.0f, a.y + 2.0f});
            }
        }

        if (opts.axes.value_or(false)) {
            const caliper_host::LabelRect mark = draw_viewport_axes_mark(dl, view, p1);
            if (mark.x1 > mark.x0)
                keep_clear.push_back(mark);
        }

        if (opts.labels.value_or(true) && view.width() > 0 && view.height() > 0) {
            std::vector<caliper_scene::LabelAnchor> labels;
            std::vector<caliper_scene::LabelAnchor> items;
            std::vector<bool> annotations;
            std::vector<bool> rings;

            for (caliper_scene::LabelAnchor& a : view.labels()) {
                const std::string& path = view.tree().path(a.entity);
                if (path.rfind("blueprint-overlay/", 0) != 0) {
                    items.push_back(std::move(a));
                    continue;
                }
                rings.push_back(path.rfind("blueprint-overlay/marker/", 0) == 0);
                labels.push_back(std::move(a));
            }

            std::vector<int> priorities;
            for (std::size_t i = 0; i < labels.size(); ++i)
                priorities.push_back(static_cast<int>(i));

#if defined(CALIPER_HAVE_DRAW)
            struct RankedLabel {
                float priority = 0.0f;
                caliper_scene::LabelAnchor anchor;
            };
            std::vector<RankedLabel> prog_labels;
            const caliper_scene::Mat4 identity;
            for (const caliper_draw::DrawRuntime* rt : view.draw_runtimes()) {
                const bool clip_space = rt->camera() == caliper_builder::blueprint::CameraMode::none;
                const caliper_scene::Mat4& clip = clip_space ? identity : view.program_clip();
                for (caliper_draw::Label& l : rt->labels(nullptr)) {
                    double hp[4] = {};
                    caliper_scene::transform_h(clip, {l.position[0], l.position[1], l.position[2]}, hp);
                    if (!(hp[3] > 0.0))
                        continue;
                    const double nx = hp[0] / hp[3];
                    const double ny = hp[1] / hp[3];
                    if (!std::isfinite(nx) || !std::isfinite(ny) || std::fabs(nx) > 1.0 || std::fabs(ny) > 1.0)
                        continue;
                    caliper_scene::LabelAnchor a;
                    a.x = static_cast<float>((nx + 1.0) * 0.5 * view.width());
                    a.y = static_cast<float>((1.0 - ny) * 0.5 * view.height());
                    a.depth = static_cast<float>(hp[3]);
                    a.text = std::move(l.text);
                    a.pin = static_cast<std::uint8_t>(l.align);
                    prog_labels.push_back({l.priority, std::move(a)});
                }
            }
            std::stable_sort(prog_labels.begin(), prog_labels.end(), [](const RankedLabel& a, const RankedLabel& b) {
                return a.priority > b.priority;
            });
            for (std::size_t i = 0; i < prog_labels.size() && i < caliper_host::kMaxLabels; ++i) {
                priorities.push_back(static_cast<int>(caliper_host::kMaxLabels + labels.size()));
                labels.push_back(std::move(prog_labels[i].anchor));
            }
#endif

            annotations.assign(rings.size(), true);
            for (caliper_scene::LabelAnchor& a : items) {
                priorities.push_back(static_cast<int>(2 * caliper_host::kMaxLabels + labels.size()));
                labels.push_back(std::move(a));
            }
            annotations.resize(labels.size(), false);
            rings.resize(labels.size(), false);

            if (!labels.empty()) {
                SceneOverlayInput ov;
                ov.annotations = &annotations;
                ov.rings = &rings;
                ov.priorities = &priorities;
                ov.accent = look.accent ? look.accent : sternbild::col::bronze;
                ov.draw = dl;
                ov.origin = p0;
                ov.scale_x = size.x / static_cast<float>(view.width());
                ov.scale_y = size.y / static_cast<float>(view.height());
                ov.labels = &labels;
                ov.ink = ink;
                ov.shade = shade;
                ov.keep_clear = &keep_clear;
                draw_scene_overlays(ov);
            }
        }
    }
};

UiSceneHost::UiSceneHost() : impl_(std::make_unique<Impl>()) {}

UiSceneHost::~UiSceneHost() {
    reset();
}

void UiSceneHost::set_backend(caliper_gfx::Backend* gfx, const caliper_gfx::ProgramDesc* programs) {
    if (impl_->gfx != gfx || impl_->programs != programs)
        reset();
    impl_->gfx = gfx;
    impl_->programs = programs;
}

void UiSceneHost::set_backend_opener(BackendOpener opener) {
    impl_->opener = std::move(opener);
}

void UiSceneHost::set_pixel_scale(float scale) {
    impl_->pixel_scale = (scale > 0.0f && std::isfinite(scale)) ? scale : 1.0f;
}

void UiSceneHost::set_draw_feed_resolver(DrawFeedResolver fn) {
    impl_->draw_feed_resolver = std::move(fn);
}

void UiSceneHost::set_panel_scene_resolver(PanelSceneResolver fn) {
    impl_->panel_scene_resolver = std::move(fn);
}

void UiSceneHost::set_live_scene_resolver(LiveSceneResolver fn) {
    impl_->live_scene_resolver = std::move(fn);
}

void UiSceneHost::set_before_draw_hook(BeforeDrawHook fn) {
    impl_->before_draw_hook = std::move(fn);
}

void UiSceneHost::set_pre_render_writes_hook(PreRenderWritesHook fn) {
    impl_->pre_render_writes_hook = std::move(fn);
}

void UiSceneHost::reset() {
    impl_->restore_borrowed_view();
    impl_->active = Impl::ActiveViewport{};
    impl_->viewports.clear();
}

SceneView* UiSceneHost::viewport_scene(const std::string& panel_id, const std::string& viewport_id) const {
    const auto it = impl_->viewports.find(Impl::ViewportKey{panel_id, viewport_id});
    if (it == impl_->viewports.end() || !it->second)
        return nullptr;
    return it->second->owned_view.get();
}

bool UiSceneHost::has_pending_click_pick() const {
    for (const auto& [key, vp] : impl_->viewports) {
        (void)key;
        if (vp && vp->pending_kind == Impl::PickKind::Click && (vp->entity_pending || vp->program_pending))
            return true;
    }
    return false;
}

caliper_ui::UiSceneProvider::BeginResult UiSceneHost::begin_viewport(
    std::string_view panel_id,
    std::string_view viewport_id,
    ImVec2 rmin,
    ImVec2 rmax,
    const caliper_ui::UiSceneOpts& opts,
    const caliper_ui::UiCanvasInput& canvas_input,
    const caliper_ui::UiLookColors& look) {
    BeginResult res;
    res.ok = false;
    res.input.canvas = canvas_input;

    const float rect_w = rmax.x - rmin.x;
    const float rect_h = rmax.y - rmin.y;
    if (rect_w < 2.0f || rect_h < 2.0f)
        return res;

    const int cur_frame = ImGui::GetCurrentContext() ? ImGui::GetFrameCount() : ++impl_->fallback_frame;
    Impl::ViewportKey key{std::string(panel_id), std::string(viewport_id)};
    impl_->evict_stale_viewports(cur_frame, key);
    std::unique_ptr<Impl::ViewportEntry>& slot = impl_->viewports[key];
    if (!slot)
        slot = std::make_unique<Impl::ViewportEntry>();
    Impl::ViewportEntry& vp = *slot;
    vp.last_used_frame = cur_frame;
    vp.last_used_seq = ++impl_->use_seq;
    impl_->evict_stale_viewports(cur_frame, key);

    // Resolve view source and draw feed.
    SceneView* view = nullptr;
    caliper_draw::DrawFeed* base_feed = nullptr;
    bool borrowed = false;

    if (!opts.panel.empty()) {
        borrowed = true;
        if (impl_->panel_scene_resolver) {
            const BorrowedScene b = impl_->panel_scene_resolver(opts.panel);
            view = b.view;
            base_feed = b.feed;
        }
    } else if (!opts.live_scene.empty()) {
        borrowed = true;
        if (impl_->live_scene_resolver)
            view = impl_->live_scene_resolver(opts.live_scene);
    } else {
        if (!vp.owned_view) {
            if (impl_->ensure_backend()) {
                auto owned = std::make_unique<SceneView>(*impl_->gfx, impl_->programs);
                std::string err;
                if (owned->init(&err)) {
                    vp.owned_view = std::move(owned);
                    vp.described = false;
                    vp.camera_initialized = false;
                    vp.part_digests.clear();
                    vp.path_to_part.clear();
                }
            }
        }
        view = vp.owned_view.get();
        if (impl_->draw_feed_resolver)
            base_feed = impl_->draw_feed_resolver(key.panel_id);
    }

    caliper_draw::DrawFeed* effective_feed = base_feed;
    bool has_pan_zoom_program = false;
    bool has_orbit_program = false;
#if defined(CALIPER_HAVE_DRAW)
    if (base_feed && !opts.program.empty()) {
        vp.filtered_feed.configure(base_feed, opts.program);
        effective_feed = &vp.filtered_feed;
    }
    if (effective_feed) {
        for (const caliper_draw::PanelProgram& p : effective_feed->programs()) {
            if (!p.refused.ok() || !p.piece.draw.has_value())
                continue;
            const auto mode = p.piece.draw->camera;
            if (mode == caliper_builder::blueprint::CameraMode::pan_zoom)
                has_pan_zoom_program = true;
            else if (mode == caliper_builder::blueprint::CameraMode::orbit)
                has_orbit_program = true;
        }
    }
#endif

    const float scale = impl_->pixel_scale > 0.0f ? impl_->pixel_scale : 1.0f;
    int want_w = std::clamp(static_cast<int>(std::round(rect_w * scale)), 1, kMaxViewportTargetPx);
    int want_h = std::clamp(static_cast<int>(std::round(rect_h * scale)), 1, kMaxViewportTargetPx);
    if (view && view->has_target() &&
        std::abs(want_w - static_cast<int>(view->width())) <= kViewportResizeHysteresisPx &&
        std::abs(want_h - static_cast<int>(view->height())) <= kViewportResizeHysteresisPx) {
        want_w = static_cast<int>(view->width());
        want_h = static_cast<int>(view->height());
    }

    if (view) {
        impl_->adopt_view_serial(vp, *view);

        if (!borrowed) {
            const bool want_3d = (opts.camera == "orbit") || (opts.camera.empty() && has_orbit_program);
            const std::string want_up = (opts.up == "z") ? "+z" : "+y";
            if (!vp.described || vp.is_3d != want_3d || vp.up_applied != want_up) {
                caliper_net::wire::SceneView desc;
                desc.space = want_3d ? CALIPER_NET_SPACE_3D : CALIPER_NET_SPACE_2D;
                desc.up = want_up;
                view->describe(desc);
                vp.described = true;
                vp.is_3d = want_3d;
                vp.up_applied = want_up;
                vp.camera_initialized = false;
                vp.part_digests.clear();
                vp.path_to_part.clear();
            }

            if (!vp.camera_initialized || opts.lock_view) {
                const caliper_scene::ViewCamera cam =
                    build_initial_camera(opts, vp.is_3d, has_pan_zoom_program);
                vp.initial_camera = cam;
                if (!vp.camera_initialized || !same_camera(view->camera(), cam) || !view->moved())
                    view->restore_camera(cam, /*moved=*/true);
                vp.camera_initialized = true;
            }
        } else if (opts.lock_view || (!vp.camera_initialized && has_explicit_camera_opts(opts))) {
            const bool want_3d = (opts.camera == "orbit") ||
                                 (opts.camera.empty() && view->tree().space() == caliper_scene::Space::k3D);
            const caliper_scene::ViewCamera cam =
                build_initial_camera(opts, want_3d, has_pan_zoom_program);
            vp.initial_camera = cam;
            if (!vp.camera_initialized || !same_camera(view->camera(), cam))
                view->restore_camera(cam, /*moved=*/true);
            vp.camera_initialized = true;
        }

        // Interactive camera input (skipped when interactive == false or lock_view == true).
        const bool interactive = opts.interactive.value_or(true) && !opts.lock_view;
        if (interactive) {
            const ImGuiIO& io = ImGui::GetIO();
            const bool valid = ImGui::IsMousePosValid(&io.MousePos);
            if (ImGui::IsItemActivated() && valid) {
                vp.drag_down = true;
                vp.drag_button = ImGui::IsMouseClicked(ImGuiMouseButton_Right)    ? 1
                                 : ImGui::IsMouseClicked(ImGuiMouseButton_Middle) ? 2
                                                                                  : 0;
                vp.press = {};
                camera_press_begin(vp.press, ScenePress{*view}, io.MousePos.x, io.MousePos.y);
            }
            const bool is_pan =
                vp.drag_button != 0 || io.KeyAlt || io.KeyCtrl ||
                std::holds_alternative<caliper_scene::PanZoom>(view->camera());
            ScenePress press_view{*view, rect_h, is_pan};
            if (vp.drag_down) {
                const bool released = !ImGui::IsMouseDown(vp.drag_button);
                camera_press_input(vp.press, press_view, vp.drag_button, released);
                if (released)
                    vp.drag_down = false;
            }
            if (canvas_input.hovered && canvas_input.wheel != 0.0f) {
                const float mx = (canvas_input.x / rect_w) * 2.0f - 1.0f;
                const float my = 1.0f - (canvas_input.y / rect_h) * 2.0f;
                camera_press_change(vp.press, press_view, [&] {
                    view->zoom(canvas_input.wheel, mx, my, rect_w, rect_h);
                });
            }
            if (canvas_input.double_clicked.left) {
                camera_press_change(vp.press, press_view, [&] {
                    if (!borrowed && has_explicit_camera_opts(opts))
                        view->restore_camera(vp.initial_camera, /*moved=*/true);
                    else
                        view->fit();
                });
            }
        } else {
            vp.drag_down = false;
            vp.press = {};
        }
    }

    bool saved_borrowed_state = false;
    bool prev_scale_bar = false;
    caliper_draw::DrawFeed* prev_draw_feed = nullptr;
    if (view) {
        if (borrowed) {
            saved_borrowed_state = true;
            prev_scale_bar = view->scale_bar_on();
            prev_draw_feed = view->draw_feed();
        }
        view->set_scale_bar(opts.scale_bar.value_or(false));
        view->set_draw_feed(effective_feed);
        view->poll();
    }

    vp.emitted_this_frame.clear();

    impl_->active = Impl::ActiveViewport{};
    impl_->active.open = true;
    impl_->active.entry = &vp;
    impl_->active.view = view;
    impl_->active.borrowed = borrowed;
    impl_->active.saved_borrowed_state = saved_borrowed_state;
    impl_->active.prev_scale_bar = prev_scale_bar;
    impl_->active.prev_draw_feed = prev_draw_feed;
    impl_->active.feed = effective_feed;
    impl_->active.has_pan_zoom_program = has_pan_zoom_program;
    impl_->active.has_orbit_program = has_orbit_program;
    impl_->active.rmin = rmin;
    impl_->active.rmax = rmax;
    impl_->active.want_w = want_w;
    impl_->active.want_h = want_h;
    impl_->active.opts = opts;
    impl_->active.canvas_input = canvas_input;
    impl_->active.look = look;

    // Poll any in-flight GPU pick from the previous frame before scene.input() is read.
    if (view) {
        if (!canvas_input.hovered)
            impl_->cancel_pending_hover_pick(vp, *view);
        impl_->poll_pending_pick(vp, *view);
    }

    res.ok = true;
    res.input.canvas = canvas_input;
    res.input.pick = vp.frame_click_pick;
    res.input.hover_pick = vp.hover_pick;
    return res;
}

void UiSceneHost::stage_points(std::string_view part_id, const caliper_ui::UiScenePoints& pts) {
    if (!impl_->active.open || !impl_->active.entry || !impl_->active.view || impl_->active.borrowed)
        return;
    Impl::ViewportEntry& vp = *impl_->active.entry;
    SceneView& view = *impl_->active.view;

    const std::string path = luau_part_entity_path(part_id);
    const Impl::PartKey pkey{path, /*is_lines=*/false};

    if (pts.count == 0 || !pts.xs || !pts.ys) {
        // Omitting from emitted_this_frame causes finish_viewport to clear any previous batch.
        return;
    }

    vp.path_to_part[path] = std::string(part_id);
    vp.emitted_this_frame.insert(pkey);

    const bool is_3d = vp.is_3d;
    const std::uint32_t default_col =
        impl_->active.look.flat_point ? impl_->active.look.flat_point : sternbild::col::flat_point;
    const std::uint32_t uniform_col = pts.color.value_or(default_col);
    const float size_px = std::clamp(pts.size.value_or(5.0f), 1.0f, 64.0f);

    std::uint64_t digest = fnv1a_init();
    const std::uint8_t tag = 1u;
    fnv1a_mix(digest, tag);
    fnv1a_mix(digest, is_3d);
    fnv1a_mix(digest, pts.count);
    fnv1a_mix_bytes(digest, pts.xs, pts.count * sizeof(float));
    fnv1a_mix_bytes(digest, pts.ys, pts.count * sizeof(float));
    const bool has_zs = is_3d && pts.zs != nullptr;
    fnv1a_mix(digest, has_zs);
    if (has_zs)
        fnv1a_mix_bytes(digest, pts.zs, pts.count * sizeof(float));
    const bool has_colors = pts.colors != nullptr;
    fnv1a_mix(digest, has_colors);
    if (has_colors)
        fnv1a_mix_bytes(digest, pts.colors, pts.count * sizeof(std::uint32_t));
    else
        fnv1a_mix(digest, uniform_col);
    const bool has_radii = pts.radii != nullptr;
    fnv1a_mix(digest, has_radii);
    if (has_radii)
        fnv1a_mix_bytes(digest, pts.radii, pts.count * sizeof(float));
    else
        fnv1a_mix(digest, size_px);

    if (const auto it = vp.part_digests.find(pkey); it != vp.part_digests.end() && it->second == digest)
        return;

    const std::size_t comps = is_3d ? 3u : 2u;
    std::vector<float> pos(pts.count * comps);
    for (std::size_t i = 0; i < pts.count; ++i) {
        pos[i * comps + 0] = pts.xs[i];
        pos[i * comps + 1] = pts.ys[i];
        if (is_3d)
            pos[i * comps + 2] = pts.zs ? pts.zs[i] : 0.0f;
    }

    std::vector<std::uint8_t> col_bytes;
    caliper_net::wire::SceneUpdate u;
    u.seq = ++vp.next_seq;
    u.path = path;
    u.part = CALIPER_NET_PART_POINTS;
    u.params = caliper_net::Json::object();
    u.arrays.push_back(caliper_net::wire::Section::make(
        "positions",
        CALIPER_NET_DTYPE_F32,
        {static_cast<std::int64_t>(pts.count), static_cast<std::int64_t>(comps)},
        pos.data(),
        pos.size() * sizeof(float)));

    if (has_colors) {
        col_bytes = unpack_color_bytes(pts.colors, pts.count);
        u.arrays.push_back(caliper_net::wire::Section::make(
            "colors",
            CALIPER_NET_DTYPE_U8,
            {static_cast<std::int64_t>(pts.count), 4},
            col_bytes.data(),
            col_bytes.size()));
    } else {
        u.params.set("color", unpack_color_json(uniform_col));
    }

    if (has_radii) {
        u.arrays.push_back(caliper_net::wire::Section::make(
            "radii",
            CALIPER_NET_DTYPE_F32,
            {static_cast<std::int64_t>(pts.count)},
            pts.radii,
            pts.count * sizeof(float)));
    }

    std::string why;
    if (view.apply(u, &why)) {
        SceneView::BatchStyle st;
        st.size_px = has_radii ? 0.0f : size_px;
        st.point_shape = caliper_scene::PointShape::Disc;
        view.set_style(path, st);
        vp.part_digests[pkey] = digest;
    }
}

void UiSceneHost::stage_lines(std::string_view part_id, const caliper_ui::UiSceneLines& lines) {
    if (!impl_->active.open || !impl_->active.entry || !impl_->active.view || impl_->active.borrowed)
        return;
    Impl::ViewportEntry& vp = *impl_->active.entry;
    SceneView& view = *impl_->active.view;

    const std::string path = luau_part_entity_path(part_id);
    const Impl::PartKey pkey{path, /*is_lines=*/true};

    std::size_t n = lines.count;
    if (!lines.strip)
        n = (n / 2) * 2;
    if (n < 2 || !lines.xs || !lines.ys) {
        // Fewer than 2 vertices cannot form a segment or strip; clear any previous batch.
        return;
    }

    vp.path_to_part[path] = std::string(part_id);
    vp.emitted_this_frame.insert(pkey);

    const bool is_3d = vp.is_3d;
    const std::uint32_t default_col =
        impl_->active.look.line ? impl_->active.look.line : sternbild::col::parchment;
    const std::uint32_t uniform_col = lines.color.value_or(default_col);
    const double width_px = std::clamp(static_cast<double>(lines.width.value_or(2.0f)), 0.5, 128.0);

    std::uint64_t digest = fnv1a_init();
    const std::uint8_t tag = 2u;
    fnv1a_mix(digest, tag);
    fnv1a_mix(digest, is_3d);
    fnv1a_mix(digest, n);
    fnv1a_mix(digest, lines.strip);
    fnv1a_mix(digest, width_px);
    fnv1a_mix_bytes(digest, lines.xs, n * sizeof(float));
    fnv1a_mix_bytes(digest, lines.ys, n * sizeof(float));
    const bool has_zs = is_3d && lines.zs != nullptr;
    fnv1a_mix(digest, has_zs);
    if (has_zs)
        fnv1a_mix_bytes(digest, lines.zs, n * sizeof(float));
    const bool has_colors = lines.colors != nullptr;
    fnv1a_mix(digest, has_colors);
    if (has_colors)
        fnv1a_mix_bytes(digest, lines.colors, n * sizeof(std::uint32_t));
    else
        fnv1a_mix(digest, uniform_col);

    if (const auto it = vp.part_digests.find(pkey); it != vp.part_digests.end() && it->second == digest)
        return;

    const std::size_t comps = is_3d ? 3u : 2u;
    std::vector<float> pos(n * comps);
    for (std::size_t i = 0; i < n; ++i) {
        pos[i * comps + 0] = lines.xs[i];
        pos[i * comps + 1] = lines.ys[i];
        if (is_3d)
            pos[i * comps + 2] = lines.zs ? lines.zs[i] : 0.0f;
    }

    std::vector<std::uint8_t> col_bytes;
    const std::int32_t strip_len = static_cast<std::int32_t>(n);

    caliper_net::wire::SceneUpdate u;
    u.seq = ++vp.next_seq;
    u.path = path;
    u.part = CALIPER_NET_PART_LINES;
    u.params = caliper_net::Json::object();
    u.params.set("mode", caliper_net::Json(lines.strip ? CALIPER_NET_LINES_STRIPS : CALIPER_NET_LINES_SEGMENTS));
    u.params.set("width", caliper_net::Json(width_px));

    u.arrays.push_back(caliper_net::wire::Section::make(
        "positions",
        CALIPER_NET_DTYPE_F32,
        {static_cast<std::int64_t>(n), static_cast<std::int64_t>(comps)},
        pos.data(),
        pos.size() * sizeof(float)));

    if (lines.strip) {
        u.arrays.push_back(caliper_net::wire::Section::make(
            "strip_lengths",
            CALIPER_NET_DTYPE_I32,
            {1},
            &strip_len,
            sizeof(strip_len)));
    }

    if (has_colors) {
        col_bytes = unpack_color_bytes(lines.colors, n);
        u.arrays.push_back(caliper_net::wire::Section::make(
            "colors",
            CALIPER_NET_DTYPE_U8,
            {static_cast<std::int64_t>(n), 4},
            col_bytes.data(),
            col_bytes.size()));
    } else {
        u.params.set("color", unpack_color_json(uniform_col));
    }

    std::string why;
    if (view.apply(u, &why))
        vp.part_digests[pkey] = digest;
}

std::pair<float, float> UiSceneHost::world_to_pixels(double x, double y, double z) const {
    if (!impl_->active.open || !impl_->active.view)
        return {0.0f, 0.0f};
    return impl_->project_world_to_pixels(
        *impl_->active.view,
        impl_->active.has_pan_zoom_program,
        impl_->active.rmin,
        impl_->active.rmax,
        impl_->active.want_w,
        impl_->active.want_h,
        x,
        y,
        z);
}

std::tuple<double, double, double> UiSceneHost::pixels_to_world(float px, float py, double z) const {
    if (!impl_->active.open || !impl_->active.view)
        return {0.0, 0.0, z};
    return impl_->unproject_pixels_to_world(
        *impl_->active.view,
        impl_->active.has_pan_zoom_program,
        impl_->active.rmin,
        impl_->active.rmax,
        impl_->active.want_w,
        impl_->active.want_h,
        px,
        py,
        z);
}

void UiSceneHost::pre_render_writes(
    std::string_view panel_id,
    const std::vector<caliper_ui::UiStateWrite>& state_writes,
    const std::optional<caliper_ui::UiPickWrite>& pick_write,
    const std::vector<caliper_ui::UiCursorWrite>& cursor_writes) {
    if (impl_->pre_render_writes_hook)
        impl_->pre_render_writes_hook(std::string(panel_id), state_writes, pick_write, cursor_writes);
}

caliper_ui::UiSceneInput UiSceneHost::finish_viewport(ImDrawList* dl) {
    caliper_ui::UiSceneInput out;
    if (!impl_->active.open || !impl_->active.entry)
        return out;

    Impl::ViewportEntry& vp = *impl_->active.entry;
    SceneView* view = impl_->active.view;
    const ImVec2 p0 = impl_->active.rmin;
    const ImVec2 p1 = impl_->active.rmax;
    const float rect_w = std::max(1.0f, p1.x - p0.x);
    const float rect_h = std::max(1.0f, p1.y - p0.y);
    const caliper_ui::UiCanvasInput canvas_inp = impl_->active.canvas_input;

    out.canvas = canvas_inp;

    if (view) {
        // Clear any stale Luau-staged parts that were not re-emitted this frame.
        if (!impl_->active.borrowed) {
            for (auto it = vp.part_digests.begin(); it != vp.part_digests.end();) {
                if (vp.emitted_this_frame.find(it->first) == vp.emitted_this_frame.end()) {
                    caliper_net::wire::SceneClear c;
                    c.seq = ++vp.next_seq;
                    c.path = it->first.path;
                    c.parts = std::vector<std::string>{
                        it->first.is_lines ? CALIPER_NET_PART_LINES : CALIPER_NET_PART_POINTS};
                    std::string why;
                    view->apply(c, &why);
                    const std::string cleared_path = it->first.path;
                    it = vp.part_digests.erase(it);
                    const bool still_used =
                        vp.part_digests.find(Impl::PartKey{cleared_path, false}) != vp.part_digests.end() ||
                        vp.part_digests.find(Impl::PartKey{cleared_path, true}) != vp.part_digests.end();
                    if (!still_used)
                        vp.path_to_part.erase(cleared_path);
                } else {
                    ++it;
                }
            }
        }

        if (impl_->before_draw_hook)
            impl_->before_draw_hook();

        // Update program pointer prelude in physical pixels.
        const uint32_t pw = static_cast<uint32_t>(impl_->active.want_w);
        const uint32_t ph = static_cast<uint32_t>(impl_->active.want_h);
        const std::uint32_t buttons =
            (canvas_inp.down.left ? 1u : 0u) |
            (canvas_inp.down.right ? 2u : 0u) |
            (canvas_inp.down.middle ? 4u : 0u);
        view->set_pointer(
            canvas_inp.x * static_cast<float>(pw) / rect_w,
            canvas_inp.y * static_cast<float>(ph) / rect_h,
            canvas_inp.hovered ? buttons : 0u,
            canvas_inp.hovered);

        const std::uint32_t clear =
            (impl_->active.look.deep ? impl_->active.look.deep : sternbild::col::deep) | 0xff000000u;
        const float scale = impl_->pixel_scale > 0.0f ? impl_->pixel_scale : 1.0f;
        std::string why;
        if (!view->render(pw, ph, scale, clear, &why) && !why.empty())
            view->note(why);

        if (dl) {
            if (const std::uint64_t tex = view->imgui_texture()) {
                dl->AddImage(static_cast<ImTextureID>(tex), p0, p1);
            } else {
                const ImU32 bg = impl_->active.look.deep ? impl_->active.look.deep : sternbild::col::deep;
                dl->AddRectFilled(p0, p1, bg);
            }
            impl_->draw_viewport_overlays(dl, *view, p0, p1, impl_->active.opts, impl_->active.look);
        }

        // Issue GPU click or 30 Hz hover pick against the freshly rendered target.
        const float kx = view->width() ? static_cast<float>(view->width()) / rect_w : 1.0f;
        const float ky = view->height() ? static_cast<float>(view->height()) / rect_h : 1.0f;
        const float mx_phys = std::clamp(canvas_inp.x * kx, 0.0f, static_cast<float>(std::max<uint32_t>(view->width(), 1)));
        const float my_phys = std::clamp(canvas_inp.y * ky, 0.0f, static_cast<float>(std::max<uint32_t>(view->height(), 1)));

        if (canvas_inp.clicked.left && view->width() > 0 && view->height() > 0) {
            impl_->request_pick_at(vp, *view, Impl::PickKind::Click, mx_phys, my_phys);
            impl_->poll_pending_pick(vp, *view);
        } else if (canvas_inp.hovered && !vp.drag_down &&
                   !canvas_inp.down.left && !canvas_inp.down.right && !canvas_inp.down.middle &&
                   vp.pending_kind != Impl::PickKind::Click &&
                   view->width() > 0 && view->height() > 0) {
            const auto now = std::chrono::steady_clock::now();
            const double elapsed_ms = vp.has_hover_attempt
                ? std::chrono::duration<double, std::milli>(now - vp.last_hover_request).count()
                : kHoverPickIntervalMs;
            if (vp.pending_kind == Impl::PickKind::None && elapsed_ms >= kHoverPickIntervalMs) {
                vp.has_hover_attempt = true;
                vp.last_hover_request = now;
                impl_->request_pick_at(vp, *view, Impl::PickKind::Hover, mx_phys, my_phys);
                impl_->poll_pending_pick(vp, *view);
            } else if (vp.pending_kind == Impl::PickKind::Hover) {
                impl_->poll_pending_pick(vp, *view);
            }
        } else if (vp.pending_kind == Impl::PickKind::Click) {
            impl_->poll_pending_pick(vp, *view);
        }

        out.pick = vp.frame_click_pick;
        out.hover_pick = vp.hover_pick;
        vp.frame_click_pick.reset();  // 1-frame delivery guarantee for click picks
    } else if (dl) {
        const ImU32 bg = impl_->active.look.deep ? impl_->active.look.deep : sternbild::col::deep;
        const ImU32 rule = impl_->active.look.rule_faint ? impl_->active.look.rule_faint : sternbild::col::rule_faint;
        dl->AddRectFilled(p0, p1, bg);
        // Dear ImGui 1.92.8+ AddRect signature: (p_min, p_max, col, rounding, thickness, flags).
        dl->AddRect(p0, p1, rule, 0.0f, 1.0f, ImDrawFlags_None);
    }

    impl_->restore_borrowed_view();
    impl_->active.open = false;
    impl_->active.entry = nullptr;
    impl_->active.view = nullptr;
    return out;
}

void UiSceneHost::abort_viewport() {
    impl_->restore_borrowed_view();
    impl_->active.open = false;
    impl_->active.entry = nullptr;
    impl_->active.view = nullptr;
}

}  // namespace caliper_live_views
