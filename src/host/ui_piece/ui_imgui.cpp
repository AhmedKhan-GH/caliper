#include "../pages/load_frame.h"
#include "ui_piece/ui_clock.h"
#include "pages/loading_run.h"
#include "pages/view_loading.h"
#include "ui_piece/ui_imgui_internal.h"
#include "ui_piece/ui_piece_context.h"
#ifndef __EMSCRIPTEN__
#include "ui_piece/ui_piece_live.h"
#endif
#include "ui_piece/ui_piece_input.h"
#include "ui_piece/ui_piece_render_owner.h"
#include "ui_piece/ui_piece_replay.h"
#include "ui_piece/ui_snapshot_filter.h"

#include "caliper_codes.gen.h"
#include "ui/frame_textures.h"
#include "ui/sternbild_fonts.h"
#include "ui/sternbild_theme.h"
#include "ui/ui_recovery.h"

#include <imgui.h>
#include <implot_internal.h>
#include <implot3d_internal.h>

#include <algorithm>
#include <cctype>
#include <cfloat>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace caliper_ui {
namespace {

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

std::uint64_t source_image_request_digest(const UiSourceImageRequest& req) {
    std::uint64_t h = fnv1a_init();
    fnv1a_mix_bytes(h, req.source.source_id.data(), req.source.source_id.size());
    fnv1a_mix(h, req.source.serial);
    fnv1a_mix(h, req.source.step);
    const std::uintptr_t ptr_val = reinterpret_cast<std::uintptr_t>(req.source.data);
    fnv1a_mix(h, ptr_val);
    fnv1a_mix(h, req.source.byte_len);
    const std::uint8_t dt = static_cast<std::uint8_t>(req.source.dtype);
    fnv1a_mix(h, dt);
    const std::size_t rank = req.source.shape.size();
    fnv1a_mix(h, rank);
    for (std::int64_t d : req.source.shape)
        fnv1a_mix(h, d);
    fnv1a_mix_bytes(h, req.colormap.data(), req.colormap.size());
    const bool has_min = req.min_val.has_value();
    const bool has_max = req.max_val.has_value();
    const double vmin = req.min_val.value_or(0.0);
    const double vmax = req.max_val.value_or(0.0);
    fnv1a_mix(h, has_min);
    fnv1a_mix(h, vmin);
    fnv1a_mix(h, has_max);
    fnv1a_mix(h, vmax);
    fnv1a_mix(h, req.col_major);
    return h;
}

std::uint8_t to_u8_channel(double v, bool is_float_dtype) {
    if (!std::isfinite(v))
        return 0u;
    const double scaled = is_float_dtype ? (v * 255.0) : v;
    return static_cast<std::uint8_t>(std::clamp(std::lround(scaled), 0l, 255l));
}

bool render_source_image_cpu_rgba(
    const UiSourceImageRequest& req,
    int* out_w,
    int* out_h,
    std::vector<std::uint8_t>* out_rgba) {
    int width = 0;
    int height = 0;
    int channels = 0;
    bool chw = false;
    if (!parse_ui_source_image_dims(req.source, /*scalar_only=*/false, &width, &height, &channels, &chw))
        return false;
    const std::size_t npix = static_cast<std::size_t>(width) * static_cast<std::size_t>(height);
    const std::size_t esz = ui_raw_dtype_size(req.source.dtype);
    if (npix == 0 || esz == 0 || !req.source.data || npix > limits::kSourceTextureTexelsMax)
        return false;
    out_rgba->assign(npix * 4u, 255u);
    std::uint8_t* dst = out_rgba->data();

    if (channels == 1) {
        double lo = req.min_val.value_or(std::numeric_limits<double>::infinity());
        double hi = req.max_val.value_or(-std::numeric_limits<double>::infinity());
        if (!req.min_val.has_value() || !req.max_val.has_value()) {
            double auto_lo = std::numeric_limits<double>::infinity();
            double auto_hi = -std::numeric_limits<double>::infinity();
            for (std::size_t i = 0; i < npix; ++i) {
                const double v = ui_raw_read_scalar(req.source.data + i * esz, req.source.dtype);
                if (std::isfinite(v)) {
                    auto_lo = std::min(auto_lo, v);
                    auto_hi = std::max(auto_hi, v);
                }
            }
            if (!req.min_val.has_value())
                lo = auto_lo;
            if (!req.max_val.has_value())
                hi = auto_hi;
        }
        if (!std::isfinite(lo) || !std::isfinite(hi)) {
            lo = 0.0;
            hi = 1.0;
        } else if (lo == hi) {
            lo -= 0.5;
            hi += 0.5;
        }
        const double inv_span = 1.0 / (hi - lo);
        const std::uint32_t* lut = lookup_ui_colormap_lut(req.colormap.empty() ? "viridis" : req.colormap);
        if (!lut)
            lut = lookup_ui_colormap_lut("viridis");
        for (int r = 0; r < height; ++r) {
            for (int c = 0; c < width; ++c) {
                const std::size_t src_idx = req.col_major
                    ? (static_cast<std::size_t>(c) * static_cast<std::size_t>(height) + static_cast<std::size_t>(r))
                    : (static_cast<std::size_t>(r) * static_cast<std::size_t>(width) + static_cast<std::size_t>(c));
                const double v = ui_raw_read_scalar(req.source.data + src_idx * esz, req.source.dtype);
                std::uint32_t px = lut ? lut[0] : 0xff000000u;
                if (std::isfinite(v) && lut) {
                    const double t = std::clamp((v - lo) * inv_span, 0.0, 1.0);
                    const int idx = std::clamp(static_cast<int>(t * 255.0 + 0.5), 0, 255);
                    px = lut[idx];
                }
                const std::size_t dst_off =
                    (static_cast<std::size_t>(r) * static_cast<std::size_t>(width) + static_cast<std::size_t>(c)) * 4u;
                std::memcpy(dst + dst_off, &px, 4u);
            }
        }
    } else {
        const bool is_float = ui_raw_dtype_is_float(req.source.dtype);
        const std::size_t plane = npix;
        for (std::size_t p = 0; p < npix; ++p) {
            std::uint8_t rgba[4] = {0u, 0u, 0u, 255u};
            for (int ch = 0; ch < channels; ++ch) {
                const std::size_t elem_idx = chw
                    ? (static_cast<std::size_t>(ch) * plane + p)
                    : (p * static_cast<std::size_t>(channels) + static_cast<std::size_t>(ch));
                rgba[ch] = to_u8_channel(
                    ui_raw_read_scalar(req.source.data + elem_idx * esz, req.source.dtype),
                    is_float);
            }
            std::memcpy(dst + p * 4u, rgba, 4u);
        }
    }

    *out_w = width;
    *out_h = height;
    return true;
}

ImFont* font_or_current(ImFont* font) {
    return font ? font : ImGui::GetFont();
}

// Draw data of one window.
std::size_t window_draw_bytes(const ImGuiWindow* window) {
    if (!window || !window->DrawList)
        return 0;
    const ImDrawList* dl = window->DrawList;
    return static_cast<std::size_t>(dl->VtxBuffer.Size) * sizeof(ImDrawVert) +
           static_cast<std::size_t>(dl->IdxBuffer.Size) * sizeof(ImDrawIdx) +
           static_cast<std::size_t>(dl->CmdBuffer.Size) * sizeof(ImDrawCmd);
}

bool window_in_piece(const ImGuiWindow* window, const ImGuiWindow* body, bool include_overlays) {
    for (const ImGuiWindow* w = window; w; w = w->ParentWindow) {
        if (w == body || (include_overlays && (w->Flags & (ImGuiWindowFlags_Popup | ImGuiWindowFlags_Tooltip))))
            return true;
    }
    return false;
}

bool triangle_overlaps(const ImRect& clip, ImVec2 a, ImVec2 b, ImVec2 c) {
    ImRect bounds(a, a);
    bounds.Add(b);
    bounds.Add(c);
    if (!clip.Overlaps(bounds) || ImTriangleArea(a, b, c) == 0.0f)
        return false;

    // The rectangle axes passed. For each triangle edge, the innermost
    // corner of the clip must be strictly on the interior side.
    if (!ImTriangleIsClockwise(a, b, c))
        std::swap(b, c);
    const auto reaches_inside = [&](ImVec2 p, ImVec2 q) {
        const ImVec2 normal(p.y - q.y, q.x - p.x);
        const ImVec2 corner(normal.x > 0 ? clip.Max.x : clip.Min.x,
                            normal.y > 0 ? clip.Max.y : clip.Min.y);
        return ImDot(normal, ImVec2(corner.x - p.x, corner.y - p.y)) > 0;
    };
    return reaches_inside(a, b) && reaches_inside(b, c) && reaches_inside(c, a);
}

bool limits_equal(const UiFrameLimits& a, const UiFrameLimits& b) {
    return a.max_source_bytes == b.max_source_bytes &&
           a.max_memory_bytes == b.max_memory_bytes &&
           a.max_frame_host_bytes == b.max_frame_host_bytes &&
           a.quality_frame_ms == b.quality_frame_ms &&
           a.max_commands == b.max_commands &&
           a.max_cmd_array_values == b.max_cmd_array_values &&
           a.max_cmd_buffer_bytes == b.max_cmd_buffer_bytes &&
           a.max_tensor_values == b.max_tensor_values &&
           a.max_table_rows == b.max_table_rows &&
           a.max_resource_elements == b.max_resource_elements &&
           a.max_scene_views == b.max_scene_views &&
           a.max_anim_channels == b.max_anim_channels &&
           a.max_area_depth == b.max_area_depth &&
           a.max_source_texture_side == b.max_source_texture_side &&
           a.max_source_texture_texels == b.max_source_texture_texels &&
           a.max_source_scene_points == b.max_source_scene_points;
}

}  // namespace

// The context keeps retired user textures registered until the renderer destroys them.
struct UiTextureRetirement {
    ImGuiContext* context = nullptr;
    std::vector<ImTextureData*> textures;

    void collect(bool shutdown) {
        for (auto it = textures.begin(); it != textures.end();) {
            ImTextureData* texture = *it;
            if (shutdown || texture->Status == ImTextureStatus_Destroyed) {
                ImGui::UnregisterUserTexture(texture);
                context->PlatformIO.Textures.find_erase(texture);
                IM_DELETE(texture);
                it = textures.erase(it);
            } else ++it;
        }
    }
};

namespace {
using RetirementOwner = std::shared_ptr<UiTextureRetirement>;
void collect_retired_textures(ImGuiContext*, ImGuiContextHook* hook) {
    auto* owner = static_cast<RetirementOwner*>(hook->UserData);
    const bool shutdown = hook->Type == ImGuiContextHookType_Shutdown;
    (*owner)->collect(shutdown);
    if (shutdown) {
        (*owner)->context = nullptr;
        delete owner;
    }
}

RetirementOwner texture_retirement() {
    ImGuiContext* context = ImGui::GetCurrentContext();
    for (const auto& hook : context->Hooks)
        if (hook.Type == ImGuiContextHookType_NewFramePre && hook.Callback == collect_retired_textures)
            return *static_cast<RetirementOwner*>(hook.UserData);
    auto state = std::make_shared<UiTextureRetirement>();
    state->context = context;
    auto* owner = new RetirementOwner(state);
    ImGuiContextHook hook;
    hook.Type = ImGuiContextHookType_NewFramePre;
    hook.Callback = collect_retired_textures;
    hook.UserData = owner;
    ImGui::AddContextHook(context, &hook);
    hook.Type = ImGuiContextHookType_Shutdown;
    ImGui::AddContextHook(context, &hook);
    return state;
}
}  // namespace

UiImageTexturePool::~UiImageTexturePool() {
    clear();
}

void UiImageTexturePool::clear() {
    used_source_textures_.clear();
    frame_bytes_ = 0;
    pinned_source_textures_.clear();
    discard_pending();
    auto retire = [&](ImTextureData* texture) {
        if (!texture) return;
        if (retirement_ && retirement_->context) {
            texture->WantDestroyNextFrame = true;
            retirement_->textures.push_back(texture);
        } else {
            // Context teardown follows renderer shutdown, which releases GPU objects.
            IM_DELETE(texture);
        }
    };
    for (Entry& entry : live_) retire(entry.tex);
    for (ImTextureData* texture : dying_) retire(texture);
    live_.clear();
    dying_.clear();
    retirement_.reset();
}

void UiImageTexturePool::prepare(ImGuiContext* destination) {
    if (retirement_ && retirement_->context != destination)
        clear();
}

void UiImageTexturePool::unpin_all() {
    pinned_source_textures_.clear();
    discard_pending();
    for (Entry& e : live_)
        e.pinned_by_cache = false;
}

void UiImageTexturePool::promote_pending() {
    pinned_source_textures_ = std::move(pending_source_textures_);
    for (auto& entry : live_) {
        entry.pinned_by_cache = entry.pinned_by_pending;
        entry.pinned_by_pending = false;
    }
}

void UiImageTexturePool::discard_pending() {
    pending_source_textures_.clear();
    for (auto& entry : live_) entry.pinned_by_pending = false;
}

void UiImageTexturePool::begin_frame() {
    used_source_textures_.clear();
    for (Entry& e : live_)
        e.used_this_frame = false;
    frame_bytes_ = 0;
}

void UiImageTexturePool::mark_used(Entry& e) {
    if (e.used_this_frame)
        return;
    e.used_this_frame = true;
    frame_bytes_ += static_cast<std::size_t>(e.w) * static_cast<std::size_t>(e.h) * sizeof(std::uint32_t);
}

ImTextureData* UiImageTexturePool::acquire(int w, int h, const std::uint32_t* rgba_pixels) {
    if (w <= 0 || h <= 0 || w > 8192 || h > 8192 || !rgba_pixels)
        return nullptr;
    ImGuiContext* owner = UiPieceRenderOwner::context();
    if (!owner || !(owner->IO.BackendFlags & ImGuiBackendFlags_RendererHasTextures))
        return nullptr;

    // The renderer checks and retires image uploads on its own context.
    ImGuiContext* piece = ImGui::GetCurrentContext();
    ImGui::SetCurrentContext(owner);
    if (!retirement_) retirement_ = texture_retirement();
    ImGui::SetCurrentContext(piece);

    const std::size_t byte_count =
        static_cast<std::size_t>(w) * static_cast<std::size_t>(h) * sizeof(std::uint32_t);
    // 1. Prefer an exact pixel match (including textures pinned by last_good_frame)
    //    because read-only reuse neither mutates cached pixels nor allocates.
    for (Entry& e : live_) {
        if (!e.used_this_frame && e.w == w && e.h == h && e.tex != nullptr &&
            std::memcmp(e.tex->GetPixels(), rgba_pixels, byte_count) == 0) {
            mark_used(e);
            e.idle_frames = 0;
            return e.tex;
        }
    }

    // 2. Overwrite only an unpinned texture of matching dimensions so tentative
    //    attempts never mutate textures referenced by last_good_frame.
    for (Entry& e : live_) {
        if (!e.used_this_frame && !e.pinned_by_cache && !e.pinned_by_pending && e.w == w && e.h == h && e.tex != nullptr) {
            mark_used(e);
            e.idle_frames = 0;
            e.source_key.clear();
            e.source_digest = 0;
            std::memcpy(e.tex->GetPixels(), rgba_pixels, byte_count);
            if (e.tex->Status != ImTextureStatus_WantCreate) {
                const ImTextureRect full{
                    0,
                    0,
                    static_cast<unsigned short>(w),
                    static_cast<unsigned short>(h),
                };
                e.tex->UpdateRect = full;
                e.tex->Updates.clear();
                e.tex->Updates.push_back(full);
                e.tex->SetStatus(ImTextureStatus_WantUpdates);
            }
            return e.tex;
        }
    }

    ImTextureData* t = IM_NEW(ImTextureData)();
    t->Create(ImTextureFormat_RGBA32, w, h);
    std::memcpy(t->GetPixels(), rgba_pixels, byte_count);
    t->UseColors = true;
    ImGui::SetCurrentContext(owner);
    ImGui::RegisterUserTexture(t);
    ImGui::SetCurrentContext(piece);
    live_.push_back(Entry{t, w, h, false, false, false, 0});
    mark_used(live_.back());
    return t;
}

void UiImageTexturePool::retain_source_texture(std::shared_ptr<const void> lease) {
    if (lease)
        used_source_textures_.push_back(std::move(lease));
}

bool UiImageTexturePool::uploads_ready() const {
    for (const auto& e : live_)
        if ((e.pinned_by_cache || e.pinned_by_pending || e.used_this_frame) && e.tex && e.tex->Status != ImTextureStatus_OK) return false;
    return true;
}

void UiImageTexturePool::end_frame(bool keep_existing_pins, bool pin_used) {
    if (keep_existing_pins && pin_used)
        pending_source_textures_ = std::move(used_source_textures_);
    if (!keep_existing_pins)
        pinned_source_textures_ = pin_used ? std::move(used_source_textures_)
                                          : std::vector<std::shared_ptr<const void>>{};
    used_source_textures_.clear();
    if (pin_used)
        source_texture_bank_ ^= 1u;
    const int max_idle = (keep_existing_pins || pin_used) ? 1 : 0;
    for (std::size_t i = 0; i < live_.size();) {
        Entry& e = live_[i];
        bool keep = false;
        if (keep_existing_pins) {
            if (pin_used && e.used_this_frame) e.pinned_by_pending = true;
            if (e.pinned_by_cache || e.pinned_by_pending) {
                e.idle_frames = 0;
                keep = true;
            } else {
                ++e.idle_frames;
                keep = (e.idle_frames <= max_idle);
            }
        } else if (e.used_this_frame) {
            e.pinned_by_cache = pin_used;
            e.idle_frames = 0;
            keep = true;
        } else {
            e.pinned_by_cache = false;
            ++e.idle_frames;
            keep = (e.idle_frames <= max_idle);
        }

        if (!keep) {
            ImTextureData* t = e.tex;
            live_.erase(live_.begin() + static_cast<std::ptrdiff_t>(i));
            if (t) {
                t->WantDestroyNextFrame = true;
                dying_.push_back(t);
            }
        } else {
            ++i;
        }
    }
    const bool has_ctx = ImGui::GetCurrentContext() != nullptr;
    for (std::size_t i = 0; i < dying_.size();) {
        ImTextureData* t = dying_[i];
        const bool gone =
            !t ||
            t->Status == ImTextureStatus_Destroyed ||
            (t->TexID == ImTextureID_Invalid && t->Status != ImTextureStatus_OK);
        if (gone) {
            if (t) {
                if (has_ctx)
                    ImGui::UnregisterUserTexture(t);
                IM_DELETE(t);
            }
            dying_.erase(dying_.begin() + static_cast<std::ptrdiff_t>(i));
        } else {
            ++i;
        }
    }
}

bool imgui_mouse_dragged_before_release(const ImGuiIO& io, int button) {
    if (button < 0 || button >= IM_ARRAYSIZE(io.MouseDragMaxDistanceSqr))
        return false;
    const float thresh = io.MouseDragThreshold;
    const float thresh_sq = thresh * thresh;
    if (io.MouseDragMaxDistanceSqr[button] >= thresh_sq)
        return true;
    if (ImGui::IsMousePosValid(&io.MousePos) && ImGui::IsMousePosValid(&io.MouseClickedPos[button])) {
        const float dx = io.MousePos.x - io.MouseClickedPos[button].x;
        const float dy = io.MousePos.y - io.MouseClickedPos[button].y;
        if (dx * dx + dy * dy >= thresh_sq)
            return true;
    }
    return false;
}

ImTextureData* UiImageTexturePool::resolve(
    std::string_view widget_key,
    const UiSourceImageRequest& req,
    int* out_w,
    int* out_h) {
    const std::uint64_t digest = source_image_request_digest(req);
    for (Entry& e : live_) {
        if (e.tex && e.source_key == widget_key && e.source_digest == digest) {
            e.idle_frames = 0;
            mark_used(e);
            if (out_w) *out_w = e.w;
            if (out_h) *out_h = e.h;
            return e.tex;
        }
    }
    int w = 0;
    int h = 0;
    std::vector<std::uint8_t> rgba;
    if (!render_source_image_cpu_rgba(req, &w, &h, &rgba))
        return nullptr;
    ImTextureData* tex = acquire(w, h, reinterpret_cast<const std::uint32_t*>(rgba.data()));
    if (!tex)
        return nullptr;
    for (Entry& e : live_) {
        if (e.tex == tex) {
            e.source_key = widget_key;
            e.source_digest = digest;
            break;
        }
    }
    if (out_w) *out_w = w;
    if (out_h) *out_h = h;
    return tex;
}

void UiPieceBody::start(ImGuiWindow& root) {
    // The private body has no background or border. Only its first BeginChild
    // can supply a scrollbar before the script starts.
    if ((!root.DrawList->VtxBuffer.empty() || !root.DrawList->IdxBuffer.empty()) &&
        (root.BeginCount != 1 || !(root.ScrollbarX || root.ScrollbarY)))
        return;
    root_ = &root;
    resume();
}

void UiPieceBody::resume() {
    if (root_)
        first_ = ImGui::GetCurrentWindowRead()->DrawList->VtxBuffer.Size;
}

void UiPieceBody::pause() {
    if (!root_) return;
    auto* window = ImGui::GetCurrentWindowRead();
    const auto* list = window->DrawList;
    const unsigned end = list->VtxBuffer.Size;
    if (end <= first_ || !ImGui::IsWindowChildOf(window, root_, false, false)) return;
    spans_[list].push_back({first_, end});
    bytes_ += sizeof(Span);
}

bool UiPieceBody::visible(const ImDrawData& data) const {
    for (const ImDrawList* list : data.CmdLists) {
        const auto found = spans_.find(list);
        if (found == spans_.end()) continue;
        const auto& spans = found->second;
        const unsigned index_count = list->IdxBuffer.Size;
        const unsigned vertex_count = list->VtxBuffer.Size;
        for (const auto& cmd : list->CmdBuffer) {
            if (cmd.UserCallback || !cmd.ElemCount) continue;
            if (cmd.IdxOffset > index_count || cmd.ElemCount > index_count - cmd.IdxOffset ||
                cmd.VtxOffset >= vertex_count) continue;
            ImRect clip(cmd.ClipRect);
            clip.ClipWith(root_->OuterRectClipped);
            if (clip.GetWidth() <= 0 || clip.GetHeight() <= 0) continue;
            const auto* indices = list->IdxBuffer.Data + cmd.IdxOffset;
            for (unsigned i = 0; i + 2 < cmd.ElemCount; i += 3) {
                const unsigned a = cmd.VtxOffset + indices[i];
                const unsigned b = cmd.VtxOffset + indices[i + 1];
                const unsigned c = cmd.VtxOffset + indices[i + 2];
                const unsigned first = std::min({a, b, c});
                const auto span = std::upper_bound(spans.begin(), spans.end(), first,
                    [](unsigned index, const Span& s) { return index < s.end; });
                if (span == spans.end() || first < span->first ||
                    std::max({a, b, c}) >= std::min(span->end, vertex_count))
                    continue;
                const auto& v = list->VtxBuffer;
                if (((v[a].col | v[b].col | v[c].col) & IM_COL32_A_MASK) &&
                    triangle_overlaps(clip, v[a].pos, v[b].pos, v[c].pos))
                    return true;
            }
        }
    }
    return false;
}

ImGuiUiBackend::ImGuiUiBackend(
    const UiLookColors& look,
    ImVec2 panel_min,
    ImVec2 panel_max,
    std::vector<UiWidgetRect>& widgets,
    std::string panel_id,
    UiSceneProvider* scene_provider,
    UiImageTexturePool* image_pool,
    bool include_overlays)
    : look_(look),
      panel_min_(panel_min),
      panel_max_(panel_max),
      widgets_(widgets),
      include_overlays_(include_overlays),
      panel_id_(std::move(panel_id)),
      scene_provider_(scene_provider),
      image_pool_(image_pool) {
    root_window_ = ImGui::GetCurrentContext() ? ImGui::GetCurrentWindow() : nullptr;
    root_base_bytes_ = window_draw_bytes(root_window_);
}

std::size_t ImGuiUiBackend::frame_host_bytes(bool exact) const {
    if (exact) {
        std::size_t draw = 0;
        if (root_window_) {
            // Popup and tooltip windows can be outside the panel's child tree.
            for (const ImGuiWindow* window : root_window_->Ctx->Windows) {
                if (window->Active && window_in_piece(window, root_window_, include_overlays_))
                    draw += window_draw_bytes(window);
            }
        }
        draw_bytes_ = draw > root_base_bytes_ ? draw - root_base_bytes_ : 0;
    } else if (ImGuiWindow* current = ImGui::GetCurrentContext() ? ImGui::GetCurrentWindow() : nullptr;
               root_window_ && window_in_piece(current, root_window_, include_overlays_)) {
        const std::size_t base = current == root_window_ ? root_base_bytes_ : 0;
        const std::size_t now = std::max(window_draw_bytes(current), base) - base;
        auto [it, inserted] = seen_draw_bytes_.try_emplace(current, 0);
        draw_bytes_ = draw_bytes_ - it->second + now;
        it->second = now;
    }
    std::size_t bytes = draw_bytes_ + widget_bytes_ + scene_staged_bytes_ + body_capture.bytes();
    bytes += vector_surface_.path_point_count() * sizeof(ImVec2);
    bytes += vector_surface_.transform_depth() * sizeof(Affine2D);
    if (image_pool_)
        bytes += image_pool_->frame_bytes();
    return bytes;
}

std::size_t ImGuiUiBackend::quad_bytes() const {
    return 4 * sizeof(ImDrawVert) + 6 * sizeof(ImDrawIdx);
}

std::size_t ImGuiUiBackend::text_bytes(std::string_view content, bool mono) {
    const std::size_t quad = quad_bytes();
    const auto quads = [quad](std::size_t bytes) {
        return bytes > static_cast<std::size_t>(-1) / quad ? static_cast<std::size_t>(-1) : bytes * quad;
    };
    // The same choice as text() below. Dear ImGui's TextEx draws a wrapped text, or one of at most
    // 2,000 bytes, with one RenderText call, which reserves one quad for each byte from the first
    // visible line to the end of the text (third_party/imgui/imgui_widgets.cpp, imgui_draw.cpp).
    // When the top line is visible, that is every byte. A wrap position that a container pushed
    // wraps the text too.
    const bool wrap = !mono && !manual_same_line_pending_ && (flow_stack_.empty() || !flow_stack_.back().is_row);
    ImGuiWindow* window = ImGui::GetCurrentWindowRead();
    if (wrap || content.size() <= 2000 || window == nullptr || window->DC.TextWrapPos >= 0.0f)
        return quads(content.size());
    // A longer text without wrapping draws only the lines that meet the clip rectangle, one RenderText
    // call for each line. The count takes those lines and two more on each side, because before_item()
    // can move the cursor by up to one row before the text draws.
    ImFont* font = mono ? look_.mono_font : look_.ui_font;
    const float size = mono ? (look_.mono_size > 0.0f ? look_.mono_size : 13.0f)
                            : (look_.ui_size > 0.0f ? look_.ui_size : 15.0f);
    if (font)
        ImGui::PushFont(font, size);
    const float line_height = ImGui::GetTextLineHeight();
    if (font)
        ImGui::PopFont();
    if (!(line_height > 0.0f))
        return quads(content.size());
    const double top = window->DC.CursorPos.y;
    const double first = std::floor((window->ClipRect.Min.y - top) / line_height) - 2.0;
    const double last = std::ceil((window->ClipRect.Max.y - top) / line_height) + 2.0;
    std::size_t bytes = 0;
    double line = 0.0;
    for (std::size_t pos = 0; pos <= content.size() && line <= last; line += 1.0) {
        std::size_t end = content.find('\n', pos);
        if (end == std::string_view::npos)
            end = content.size();
        if (line >= first)
            bytes += end - pos;
        pos = end + 1;
    }
    return quads(bytes);
}

ImGuiUiBackend::~ImGuiUiBackend() {
    if (key_mask_frame_active_) finish_key_mask_frame(false);
    scene_abort();
    canvas_unwind();
    if (plot_style_active_ && ImGui::GetCurrentContext() && ImGui::GetCurrentContext()->WithinFrameScope)
        plot_finish();
    restore_plot_input_map();
}

void ImGuiUiBackend::before_item() {
    clear_last_field_item();
    finish_open_canvas_for_imgui();
    if (manual_same_line_pending_) {
        manual_same_line_pending_ = false;
        if (!flow_stack_.empty())
            ++flow_stack_.back().item_count;
        return;
    }
    if (!flow_stack_.empty() && flow_stack_.back().is_row) {
        if (flow_stack_.back().item_count > 0)
            ImGui::SameLine();
        ++flow_stack_.back().item_count;
    }
}

void ImGuiUiBackend::record_last_item(const char* kind, const std::string& label) {
    const ImVec2 rmin = ImGui::GetItemRectMin();
    const ImVec2 rmax = ImGui::GetItemRectMax();
    record_rect_item(kind, label, rmin, rmax);
}

void ImGuiUiBackend::record_rect_item(const char* kind, const std::string& label, ImVec2 rmin, ImVec2 rmax) {
    widgets_.push_back(UiWidgetRect{
        kind,
        label,
        {rmin.x, rmin.y, rmax.x - rmin.x, rmax.y - rmin.y},
    });
    // Each record keeps a full copy of its label, also for an item out of view that draws nothing.
    const UiWidgetRect& w = widgets_.back();
    widget_bytes_ += sizeof(UiWidgetRect) + w.kind.capacity() + w.label.capacity();
}

namespace {

bool is_all_whitespace(std::string_view s) {
    for (unsigned char c : s) {
        if (!std::isspace(c))
            return false;
    }
    return true;
}

std::string sanitize_text_label(std::string_view s) {
    std::string out;
    out.reserve(std::min<std::size_t>(s.size(), 52));
    bool prev_space = true;
    for (unsigned char c : s) {
        if (std::isspace(c)) {
            if (!prev_space && out.size() < 48) {
                out.push_back(' ');
                prev_space = true;
            }
            continue;
        }
        if (out.size() >= 48) {
            out += "...";
            return out;
        }
        out.push_back(static_cast<char>(c));
        prev_space = false;
    }
    while (!out.empty() && out.back() == ' ')
        out.pop_back();
    return out;
}

void push_unique_capped(std::vector<std::string>& dst, std::string msg, std::size_t cap = 64) {
    if (msg.empty() || dst.size() >= cap)
        return;
    if (std::find(dst.begin(), dst.end(), msg) == dst.end())
        dst.push_back(std::move(msg));
}

}  // namespace

void ImGuiUiBackend::record_text_item(
    std::string_view text,
    float x0,
    float y0,
    float x1,
    float y1,
    ImVec2 clip_min,
    ImVec2 clip_max,
    int region_id,
    bool check_vertical_clip,
    bool allow_outside_viewport) {
    if (text.empty() || is_all_whitespace(text))
        return;
    if (!std::isfinite(x0) || !std::isfinite(y0) || !std::isfinite(x1) || !std::isfinite(y1))
        return;
    if (x1 < x0)
        std::swap(x0, x1);
    if (y1 < y0)
        std::swap(y0, y1);
    if ((x1 - x0) <= 1.0f || (y1 - y0) <= 1.0f)
        return;
    if (text_items_.size() >= 2048)
        return;
    UiTextItem item;
    item.text = sanitize_text_label(text);
    if (item.text.empty())
        return;
    item.x0 = x0;
    item.y0 = y0;
    item.x1 = x1;
    item.y1 = y1;
    item.clip_x0 = clip_min.x;
    item.clip_y0 = clip_min.y;
    item.clip_x1 = clip_max.x;
    item.clip_y1 = clip_max.y;
    item.region_id = region_id;
    item.check_vertical_clip = check_vertical_clip;
    item.allow_outside_viewport = allow_outside_viewport;
    text_items_.push_back(std::move(item));
}

void ImGuiUiBackend::analyze_text_layout(
    std::vector<std::string>& clipped_out,
    std::vector<std::string>& overlap_out) const {
    const float clip_tol = static_cast<float>(limits::kLintTextClipTolerancePx);
    const float overlap_min = static_cast<float>(limits::kLintTextOverlapRatioMin);
    constexpr float kOverlapInsetPx = 1.5f;

    auto is_outside_viewport = [](const UiTextItem& item) -> bool {
        if (!item.allow_outside_viewport)
            return false;
        if (item.clip_x1 <= item.clip_x0 || item.clip_y1 <= item.clip_y0)
            return true;
        return item.x1 <= item.clip_x0 || item.x0 >= item.clip_x1 ||
               item.y1 <= item.clip_y0 || item.y0 >= item.clip_y1;
    };

    // 1. Clipped text check.
    for (const UiTextItem& item : text_items_) {
        if ((item.x1 - item.x0) <= 1.0f || (item.y1 - item.y0) <= 1.0f)
            continue;
        if (item.clip_x1 <= item.clip_x0 || item.clip_y1 <= item.clip_y0)
            continue;
        if (is_outside_viewport(item))
            continue;
        const float left_over = item.clip_x0 - item.x0;
        const float right_over = item.x1 - item.clip_x1;
        const float top_over = item.check_vertical_clip ? (item.clip_y0 - item.y0) : 0.0f;
        const float bottom_over = item.check_vertical_clip ? (item.y1 - item.clip_y1) : 0.0f;

        float best = left_over;
        const char* edge = "left";
        if (right_over > best) {
            best = right_over;
            edge = "right";
        }
        if (top_over > best) {
            best = top_over;
            edge = "top";
        }
        if (bottom_over > best) {
            best = bottom_over;
            edge = "bottom";
        }
        if (best > clip_tol) {
            char buf[256];
            std::snprintf(buf, sizeof buf, "\"%s\" extends %.1f px past %s edge", item.text.c_str(), best, edge);
            push_unique_capped(clipped_out, buf);
        }
    }

    // 2. Overlapping text check within the same region.
    const std::size_t n = text_items_.size();
    for (std::size_t i = 0; i < n; ++i) {
        const UiTextItem& a = text_items_[i];
        if (is_outside_viewport(a))
            continue;
        const float ax0 = a.x0 + kOverlapInsetPx;
        const float ay0 = a.y0 + kOverlapInsetPx;
        const float ax1 = a.x1 - kOverlapInsetPx;
        const float ay1 = a.y1 - kOverlapInsetPx;
        const float aw = ax1 - ax0;
        const float ah = ay1 - ay0;
        if (aw <= 1.0f || ah <= 1.0f)
            continue;
        const float area_a = aw * ah;

        for (std::size_t j = i + 1; j < n; ++j) {
            const UiTextItem& b = text_items_[j];
            if (is_outside_viewport(b))
                continue;
            if (a.region_id != b.region_id)
                continue;
            // Skip drop-shadow / faux-outline duplicate draws of identical text within 2 px.
            if (a.text == b.text &&
                std::fabs(a.x0 - b.x0) <= 2.0f &&
                std::fabs(a.y0 - b.y0) <= 2.0f) {
                continue;
            }
            const float bx0 = b.x0 + kOverlapInsetPx;
            const float by0 = b.y0 + kOverlapInsetPx;
            const float bx1 = b.x1 - kOverlapInsetPx;
            const float by1 = b.y1 - kOverlapInsetPx;
            const float bw = bx1 - bx0;
            const float bh = by1 - by0;
            if (bw <= 1.0f || bh <= 1.0f)
                continue;

            const float ix0 = std::max(ax0, bx0);
            const float iy0 = std::max(ay0, by0);
            const float ix1 = std::min(ax1, bx1);
            const float iy1 = std::min(ay1, by1);
            if (ix1 <= ix0 || iy1 <= iy0)
                continue;

            const float inter_area = (ix1 - ix0) * (iy1 - iy0);
            const float min_area = std::min(area_a, bw * bh);
            if (min_area > 0.0f && (inter_area / min_area) >= overlap_min) {
                push_unique_capped(overlap_out, "\"" + a.text + "\" overlaps \"" + b.text + "\"");
            }
        }
    }
}

UiCanvasInput ImGuiUiBackend::capture_canvas_input_from_flags(
    ImVec2 rmin,
    ImVec2 /*rmax*/,
    bool hovered,
    bool active,
    bool activated,
    bool deactivated,
    bool owns_wheel_y,
    bool owns_wheel_x) const {
    const ImGuiIO& io = ImGui::GetIO();
    const bool valid_mouse = ImGui::IsMousePosValid(&io.MousePos);

    UiCanvasInput inp;
    inp.hovered = hovered;
    inp.active = active;
    inp.x = valid_mouse ? (io.MousePos.x - rmin.x) : 0.0f;
    inp.y = valid_mouse ? (io.MousePos.y - rmin.y) : 0.0f;
    inp.dx = (hovered || active || deactivated) ? io.MouseDelta.x : 0.0f;
    inp.dy = (hovered || active || deactivated) ? io.MouseDelta.y : 0.0f;

    if (active || deactivated) {
        ImGuiMouseButton btn = ImGuiMouseButton_Left;
        if (active) {
            if (ImGui::IsMouseDown(ImGuiMouseButton_Left))
                btn = ImGuiMouseButton_Left;
            else if (ImGui::IsMouseDown(ImGuiMouseButton_Right))
                btn = ImGuiMouseButton_Right;
            else if (ImGui::IsMouseDown(ImGuiMouseButton_Middle))
                btn = ImGuiMouseButton_Middle;
        } else {
            if (ImGui::IsMouseReleased(ImGuiMouseButton_Left))
                btn = ImGuiMouseButton_Left;
            else if (ImGui::IsMouseReleased(ImGuiMouseButton_Right))
                btn = ImGuiMouseButton_Right;
            else if (ImGui::IsMouseReleased(ImGuiMouseButton_Middle))
                btn = ImGuiMouseButton_Middle;
        }
        if (ImGui::IsMousePosValid(&io.MouseClickedPos[btn])) {
            inp.origin_x = io.MouseClickedPos[btn].x - rmin.x;
            inp.origin_y = io.MouseClickedPos[btn].y - rmin.y;
            if (valid_mouse) {
                inp.drag_x = io.MousePos.x - io.MouseClickedPos[btn].x;
                inp.drag_y = io.MousePos.y - io.MouseClickedPos[btn].y;
            }
        } else {
            inp.origin_x = inp.x;
            inp.origin_y = inp.y;
        }
    } else {
        inp.origin_x = inp.x;
        inp.origin_y = inp.y;
    }

    inp.wheel = (owns_wheel_y && (hovered || active)) ? io.MouseWheel : 0.0f;
    inp.wheel_x = (owns_wheel_x && (hovered || active)) ? io.MouseWheelH : 0.0f;

    inp.down.left = (hovered || active) && ImGui::IsMouseDown(ImGuiMouseButton_Left);
    inp.down.right = (hovered || active) && ImGui::IsMouseDown(ImGuiMouseButton_Right);
    inp.down.middle = (hovered || active) && ImGui::IsMouseDown(ImGuiMouseButton_Middle);

    const bool press_focus = hovered || active || activated;
    inp.pressed.left = press_focus && ImGui::IsMouseClicked(ImGuiMouseButton_Left);
    inp.pressed.right = press_focus && ImGui::IsMouseClicked(ImGuiMouseButton_Right);
    inp.pressed.middle = press_focus && ImGui::IsMouseClicked(ImGuiMouseButton_Middle);

    inp.dragging = inp.down.left &&
        (inp.active || (inp.drag_x * inp.drag_x + inp.drag_y * inp.drag_y) > 0.0f);

    auto is_clicked = [&](ImGuiMouseButton btn) -> bool {
        return deactivated && hovered && ImGui::IsMouseReleased(btn) &&
               !imgui_mouse_dragged_before_release(io, btn);
    };
    inp.clicked.left = is_clicked(ImGuiMouseButton_Left);
    inp.clicked.right = is_clicked(ImGuiMouseButton_Right);
    inp.clicked.middle = is_clicked(ImGuiMouseButton_Middle);

    inp.double_clicked.left = hovered && ImGui::IsMouseDoubleClicked(ImGuiMouseButton_Left);
    inp.double_clicked.right = hovered && ImGui::IsMouseDoubleClicked(ImGuiMouseButton_Right);
    inp.double_clicked.middle = hovered && ImGui::IsMouseDoubleClicked(ImGuiMouseButton_Middle);

    inp.released.left = (deactivated || hovered) && ImGui::IsMouseReleased(ImGuiMouseButton_Left);
    inp.released.right = (deactivated || hovered) && ImGui::IsMouseReleased(ImGuiMouseButton_Right);
    inp.released.middle = (deactivated || hovered) && ImGui::IsMouseReleased(ImGuiMouseButton_Middle);

    inp.mods.ctrl = (io.KeyMods & ImGuiMod_Ctrl) != 0;
    inp.mods.shift = (io.KeyMods & ImGuiMod_Shift) != 0;
    inp.mods.alt = (io.KeyMods & ImGuiMod_Alt) != 0;
    inp.mods.super = (io.KeyMods & ImGuiMod_Super) != 0;
    return inp;
}

UiCanvasInput ImGuiUiBackend::capture_last_item_canvas_input(ImVec2 rmin, ImVec2 rmax) const {
    const bool hovered = ImGui::IsItemHovered();
    const bool active = ImGui::IsItemActive();
    const bool activated = ImGui::IsItemActivated();
    const bool deactivated = ImGui::IsItemDeactivated();
    const bool owns_wheel_y = ImGui::SetItemKeyOwner(ImGuiKey_MouseWheelY);
    const bool owns_wheel_x = ImGui::SetItemKeyOwner(ImGuiKey_MouseWheelX);
    return capture_canvas_input_from_flags(
        rmin, rmax, hovered, active, activated, deactivated, owns_wheel_y, owns_wheel_x);
}

void ImGuiUiBackend::draw_rgba_image(
    ImDrawList* dl,
    ImVec2 clip_min,
    ImVec2 clip_max,
    ImVec2 rmin,
    ImVec2 rmax,
    int img_w,
    int img_h,
    const std::uint32_t* rgba_pixels,
    bool border) const {
    if (!dl || !rgba_pixels || img_w <= 0 || img_h <= 0)
        return;
    if (clip_max.x <= clip_min.x || clip_max.y <= clip_min.y)
        return;
    const float disp_w = rmax.x - rmin.x;
    const float disp_h = rmax.y - rmin.y;
    if (disp_w <= 0.0f || disp_h <= 0.0f)
        return;

    const std::size_t total_pixels =
        static_cast<std::size_t>(img_w) * static_cast<std::size_t>(img_h);
    dl->PushClipRect(clip_min, clip_max, true);
    if (total_pixels > kTextureUploadMinPixels && image_pool_ != nullptr) {
        if (ImTextureData* tex = image_pool_->acquire(img_w, img_h, rgba_pixels)) {
            dl->AddImage(tex->GetTexRef(), rmin, rmax);
            if (border) {
                const ImU32 rule_col = look_.rule ? look_.rule : sternbild::col::rule;
                dl->AddRect(rmin, rmax, rule_col, 0.0f, 1.0f);
            }
            dl->PopClipRect();
            return;
        }
    }

    const float cw = disp_w / static_cast<float>(img_w);
    const float ch = disp_h / static_cast<float>(img_h);
    const bool allow_vtx_offset = (dl->Flags & ImDrawListFlags_AllowVtxOffset) != 0;

    for (int r = 0; r < img_h; ++r) {
        const float y0 = std::round(rmin.y + static_cast<float>(r) * ch);
        const float y1 = std::round(rmin.y + static_cast<float>(r + 1) * ch);
        if (y1 <= y0)
            continue;
        const std::uint32_t* row =
            rgba_pixels + static_cast<std::size_t>(r) * static_cast<std::size_t>(img_w);
        int c = 0;
        while (c < img_w) {
            const std::uint32_t col = row[c];
            int c_end = c + 1;
            while (c_end < img_w && row[c_end] == col)
                ++c_end;
            if ((col & 0xff000000u) != 0u) {
                if constexpr (sizeof(ImDrawIdx) == 2) {
                    if (!allow_vtx_offset &&
                        static_cast<std::size_t>(dl->_VtxCurrentIdx) + 4u > 65535u) {
                        c = img_w;
                        r = img_h;
                        break;
                    }
                }
                const float x0 = std::round(rmin.x + static_cast<float>(c) * cw);
                const float x1 = std::round(rmin.x + static_cast<float>(c_end) * cw);
                if (x1 > x0)
                    dl->AddRectFilled(ImVec2(x0, y0), ImVec2(x1, y1), static_cast<ImU32>(col));
            }
            c = c_end;
        }
    }
    if (border) {
        const ImU32 rule_col = look_.rule ? look_.rule : sternbild::col::rule;
        dl->AddRect(rmin, rmax, rule_col, 0.0f, 1.0f);
    }
    dl->PopClipRect();
}

bool ImGuiUiBackend::resolve_source_texture_ref(
    std::string_view widget_key,
    const UiSourceImageRequest& req,
    ImTextureRef* out_ref,
    int* out_w,
    int* out_h) const {
    if (!out_ref || !out_w || !out_h)
        return false;
    if (req.source.external_texture && req.source.shape.size() >= 2) {
        const int ew = static_cast<int>(req.source.shape[1]);
        const int eh = static_cast<int>(req.source.shape[0]);
        if (ew > 0 && eh > 0) {
            *out_ref = static_cast<ImTextureData*>(req.source.external_texture)->GetTexRef();
            *out_w = ew;
            *out_h = eh;
            return true;
        }
    }
    if (scene_provider_) {
        // A tentative frame uses the other GPU cache bank until its draw succeeds.
        // Thus a source update cannot alter textures in the last good frame.
        const std::string gpu_key = image_pool_ && !req.source.owner
            ? std::string(widget_key) + ":bank:" + std::to_string(image_pool_->source_texture_bank())
            : std::string(widget_key);
        const UiSceneProvider::ResolvedTexture gpu =
            scene_provider_->resolve_source_texture(panel_id_, gpu_key, req);
        if (gpu.ok()) {
            if (image_pool_)
                image_pool_->retain_source_texture(gpu.cache_lease);
            *out_ref = ImTextureRef(gpu.tex_id);
            *out_w = gpu.width;
            *out_h = gpu.height;
            return true;
        }
        if (scene_provider_->source_texture_guard_exceeded()) return false;
    }
    if (image_pool_) {
        int w = 0;
        int h = 0;
        if (ImTextureData* tex = image_pool_->resolve(widget_key, req, &w, &h)) {
            *out_ref = ImTextureRef(tex);
            *out_w = w;
            *out_h = h;
            return true;
        }
    }
    return false;
}

UiPickData ImGuiUiBackend::build_source_texel_pick(
    const UiSourceImageRequest& req,
    std::string_view fallback_entity,
    int img_w,
    int img_h,
    int channels,
    int tx,
    int ty) const {
    const int cx = std::clamp(tx, 0, std::max(0, img_w - 1));
    const int cy = std::clamp(ty, 0, std::max(0, img_h - 1));
    const std::int64_t texel_index =
        static_cast<std::int64_t>(cy) * static_cast<std::int64_t>(img_w) + static_cast<std::int64_t>(cx);

    const std::string resolved_space = !req.key_space.empty() ? req.key_space : req.source.source_id;
    UiPickData pk;
    pk.key = req.key.has_value() ? *req.key : UiPickKey::from_int(texel_index);
    pk.panel = panel_id_;
    pk.entity = req.source.source_id.empty() ? std::string(fallback_entity) : req.source.source_id;
    pk.space = resolved_space.empty() ? std::string("default") : resolved_space;
    pk.index = texel_index;
    pk.row = static_cast<std::int64_t>(cy);
    pk.column = static_cast<std::int64_t>(cx);
    pk.x = static_cast<double>(cx);
    pk.y = static_cast<double>(cy);
    pk.step = req.source.step;
    const std::size_t esz = ui_raw_dtype_size(req.source.dtype);
    if (channels == 1 && req.source.data && esz > 0) {
        const std::size_t src_idx = req.col_major
            ? (static_cast<std::size_t>(cx) * static_cast<std::size_t>(img_h) + static_cast<std::size_t>(cy))
            : static_cast<std::size_t>(texel_index);
        if ((src_idx + 1u) * esz <= req.source.byte_len) {
            const double val = ui_raw_read_scalar(req.source.data + src_idx * esz, req.source.dtype);
            if (std::isfinite(val))
                pk.value = val;
        }
    }
    return pk;
}

void ImGuiUiBackend::set_key_space_view(const std::map<std::string, UiKeySpaceSnapshot>* spaces) {
    key_spaces_ = spaces;
    if (scene_provider_)
        scene_provider_->set_key_spaces(spaces);
}

bool ImGuiUiBackend::begin_key_mask_frame() {
    key_mask_frame_active_ = !scene_provider_ || scene_provider_->begin_key_mask_frame();
    return key_mask_frame_active_;
}

void ImGuiUiBackend::finish_key_mask_frame(bool commit) {
    if (!key_mask_frame_active_ || (commit && defer_key_mask_commit)) return;
    if (scene_provider_) scene_provider_->finish_key_mask_frame(commit);
    key_mask_frame_active_ = false;
}

void ImGuiUiBackend::commit_key_mask_frame() {
    defer_key_mask_commit = false;
    finish_key_mask_frame(true);
}

bool ImGuiUiBackend::release_key_mask_frame() {
    defer_key_mask_commit = false;
    return std::exchange(key_mask_frame_active_, false);
}

std::uint64_t ImGuiUiBackend::key_mask_readback_bytes() const {
    return scene_provider_ ? scene_provider_->key_mask_readback_bytes() : 0;
}

UiSourceMarkPick ImGuiUiBackend::consume_last_mark_pick() {
    UiSourceMarkPick out = std::move(last_mark_pick_);
    last_mark_pick_ = UiSourceMarkPick{};
    return out;
}

void ImGuiUiBackend::mark_highlight_colors(
    bool hovered,
    bool selected,
    ImU32* ring_out,
    ImU32* halo_out) const {
    const ImU32 accent = look_.accent ? look_.accent : sternbild::col::bronze;
    const ImU32 focus = sternbild::col::focus;
    if (selected && hovered) {
        if (ring_out) *ring_out = accent;
        if (halo_out) *halo_out = sternbild::with_alpha(accent, 150);
    } else if (selected) {
        if (ring_out) *ring_out = accent;
        if (halo_out) *halo_out = sternbild::with_alpha(accent, 130);
    } else {
        if (ring_out) *ring_out = focus;
        if (halo_out) *halo_out = sternbild::with_alpha(focus, 72);
    }
}

std::shared_ptr<const caliper_pick::MaskSnapshot> ImGuiUiBackend::key_mask_snapshot(std::string_view space) {
    return scene_provider_ ? scene_provider_->key_mask_snapshot(space) : nullptr;
}

void ImGuiUiBackend::draw_key_highlight(
    ImDrawList* dl, std::string_view space, const UiPickKey& key, bool just_hovered, bool just_clicked,
    const std::function<void(bool, bool)>& emit) const {
    bool hovered = false, selected = false;
    query_key_highlight(space, key, just_hovered, just_clicked, &hovered, &selected);
    const auto number = key.as_int();
    if (!scene_provider_ || !dl || !number || *number < 0 || *number >= caliper_pick::kMaskKeysMax) {
        if (hovered || selected) emit(hovered, selected);
        return;
    }
    // Keep both outlines in the draw list. A later GPU gesture can change their colors
    // before ImGui submits the frame, without another script evaluation.
    const int first = dl->VtxBuffer.Size;
    emit(false, true);
    const int middle = dl->VtxBuffer.Size;
    emit(true, false);
    const int last = dl->VtxBuffer.Size;
    std::vector<ImU32> colors;
    colors.reserve(last - first);
    for (int i = first; i < last; ++i) colors.push_back(dl->VtxBuffer[i].col);
    const bool private_frame = UiPieceRenderOwner::context() != ImGui::GetCurrentContext();
    const auto live_vertices = private_frame
        ? UiPieceReplay::track_color_updates(dl) : std::weak_ptr<const void>{};
    auto update = [dl, first, middle, last, private_frame, live_vertices,
                   colors = std::move(colors)](bool hov, bool sel) {
        if ((private_frame && live_vertices.expired()) || dl->VtxBuffer.Size < last) return;
        for (int i = first; i < last; ++i) {
            const bool visible = i < middle ? sel : hov && !sel;
            dl->VtxBuffer[i].col = visible ? colors[i - first] : colors[i - first] & ~IM_COL32_A_MASK;
        }
    };
    update(hovered, selected);
    scene_provider_->track_key_highlight(space, key, std::move(update));
}

void ImGuiUiBackend::query_key_highlight(
    std::string_view space,
    const UiPickKey& key,
    bool just_hovered,
    bool just_clicked,
    bool* hovered_out,
    bool* selected_out) const {
    bool is_hov = just_hovered;
    bool is_sel = just_clicked;
    if (key_spaces_ && !space.empty() && !key.empty()) {
        const auto it = key_spaces_->find(std::string(space));
        if (it != key_spaces_->end()) {
            if (it->second.is_key_hovered(key))
                is_hov = true;
            if (it->second.is_key_selected(key))
                is_sel = true;
        }
    }
    if (scene_provider_) {
        if (const auto mask = scene_provider_->key_mask_snapshot(space); mask && mask->version) {
            if (const auto value = key.as_int(); value && *value >= 0 && *value < caliper_pick::kMaskKeysMax) {
                is_hov = just_hovered || mask->hovered == std::uint32_t(*value);
                is_sel = just_clicked || mask->selected(std::uint32_t(*value));
            }
        }
    }
    if (hovered_out) *hovered_out = is_hov;
    if (selected_out) *selected_out = is_sel;
}

void ImGuiUiBackend::draw_image_rect_highlights(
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
    const std::optional<UiPickData>& just_clicked) const {
    if (!dl || !auto_highlight || space.empty())
        return;
    if (clip_max.x <= clip_min.x || clip_max.y <= clip_min.y)
        return;
    const float disp_w = rmax.x - rmin.x;
    const float disp_h = rmax.y - rmin.y;
    if (disp_w <= 0.0f || disp_h <= 0.0f)
        return;

    auto draw_box = [&](ImVec2 bmin, ImVec2 bmax, bool hov, bool sel) {
        ImU32 ring = 0;
        ImU32 halo = 0;
        mark_highlight_colors(hov, sel, &ring, &halo);
        const float halo_pad = sel ? 2.5f : 1.5f;
        const float halo_w = sel ? 6.0f : 4.0f;
        const float ring_w = sel ? 2.6f : 1.8f;
        dl->AddRect(
            ImVec2(bmin.x - halo_pad, bmin.y - halo_pad),
            ImVec2(bmax.x + halo_pad, bmax.y + halo_pad),
            halo,
            0.0f,
            ImDrawFlags_None,
            halo_w);
        dl->AddRect(bmin, bmax, ring, 0.0f, ImDrawFlags_None, ring_w);
        if (sel) {
            dl->AddRect(
                ImVec2(bmin.x - 3.5f, bmin.y - 3.5f),
                ImVec2(bmax.x + 3.5f, bmax.y + 3.5f),
                sternbild::with_alpha(sternbild::col::parchment, 210),
                0.0f,
                ImDrawFlags_None,
                1.2f);
        }
    };

    if (single_key.has_value()) {
        const bool jh = just_hovered.has_value() && just_hovered->key == *single_key;
        const bool jc = just_clicked.has_value() && just_clicked->key == *single_key;
        dl->PushClipRect(clip_min, clip_max, true);
        draw_key_highlight(dl, space, *single_key, jh, jc,
            [&](bool hovered, bool selected) { draw_box(rmin, rmax, hovered, selected); });
        dl->PopClipRect();
        return;
    }

    if (img_w <= 0 || img_h <= 0)
        return;
    const std::int64_t total_texels = static_cast<std::int64_t>(img_w) * static_cast<std::int64_t>(img_h);
    std::map<std::int64_t, std::pair<bool, bool>> active_texels;
    auto mark_pk = [&](const std::optional<UiPickData>& pk, bool is_sel) {
        if (!pk.has_value())
            return;
        auto add_k = [&](const UiPickKey& k) {
            if (auto iv = k.as_int(); iv.has_value() && *iv >= 0 && *iv < total_texels) {
                auto& flags = active_texels[*iv];
                if (is_sel)
                    flags.second = true;
                else
                    flags.first = true;
            }
        };
        if (!pk->keys.empty()) {
            for (const UiPickKey& k : pk->keys)
                add_k(k);
        } else if (pk->key.has_value()) {
            add_k(*pk->key);
        } else if (pk->index.has_value()) {
            add_k(UiPickKey::from_int(*pk->index));
        }
    };
    if (key_spaces_) {
        if (const auto it = key_spaces_->find(std::string(space)); it != key_spaces_->end()) {
            mark_pk(it->second.hovered, false);
            mark_pk(it->second.selection, true);
        }
    }
    mark_pk(just_hovered, false);
    mark_pk(just_clicked, true);
    if (active_texels.empty())
        return;

    const float cw = disp_w / static_cast<float>(img_w);
    const float ch = disp_h / static_cast<float>(img_h);
    dl->PushClipRect(clip_min, clip_max, true);
    for (const auto& [idx, flags] : active_texels) {
        const int tx = static_cast<int>(idx % img_w);
        const int ty = static_cast<int>(idx / img_w);
        const ImVec2 bmin(rmin.x + static_cast<float>(tx) * cw, rmin.y + static_cast<float>(ty) * ch);
        const ImVec2 bmax(rmin.x + static_cast<float>(tx + 1) * cw, rmin.y + static_cast<float>(ty + 1) * ch);
        draw_box(bmin, bmax, flags.first, flags.second);
    }
    dl->PopClipRect();
}

void ImGuiUiBackend::draw_image_quad_highlights(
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
    const std::optional<UiPickData>& just_clicked) const {
    if (!dl || !auto_highlight || space.empty())
        return;
    if (clip_max.x <= clip_min.x || clip_max.y <= clip_min.y)
        return;

    auto bilerp = [&](float u, float v) -> ImVec2 {
        const float top_x = p0.x + (p1.x - p0.x) * u;
        const float top_y = p0.y + (p1.y - p0.y) * u;
        const float bot_x = p3.x + (p2.x - p3.x) * u;
        const float bot_y = p3.y + (p2.y - p3.y) * u;
        return ImVec2(top_x + (bot_x - top_x) * v, top_y + (bot_y - top_y) * v);
    };
    auto draw_quad_hl = [&](ImVec2 q0, ImVec2 q1, ImVec2 q2, ImVec2 q3, bool hov, bool sel) {
        ImU32 ring = 0;
        ImU32 halo = 0;
        mark_highlight_colors(hov, sel, &ring, &halo);
        dl->AddQuad(q0, q1, q2, q3, halo, sel ? 7.0f : 4.5f);
        dl->AddQuad(q0, q1, q2, q3, ring, sel ? 2.6f : 1.8f);
        if (sel) {
            dl->AddQuad(q0, q1, q2, q3, sternbild::with_alpha(sternbild::col::parchment, 200), 1.0f);
        }
    };

    if (single_key.has_value()) {
        const bool jh = just_hovered.has_value() && just_hovered->key == *single_key;
        const bool jc = just_clicked.has_value() && just_clicked->key == *single_key;
        bool is_hov = false;
        bool is_sel = false;
        query_key_highlight(space, *single_key, jh, jc, &is_hov, &is_sel);
        if (is_hov || is_sel) {
            dl->PushClipRect(clip_min, clip_max, true);
            draw_quad_hl(p0, p1, p2, p3, is_hov, is_sel);
            dl->PopClipRect();
        }
        return;
    }

    if (img_w <= 0 || img_h <= 0)
        return;
    const std::int64_t total_texels = static_cast<std::int64_t>(img_w) * static_cast<std::int64_t>(img_h);
    std::map<std::int64_t, std::pair<bool, bool>> active_texels;
    auto mark_pk = [&](const std::optional<UiPickData>& pk, bool is_sel) {
        if (!pk.has_value())
            return;
        auto add_k = [&](const UiPickKey& k) {
            if (auto iv = k.as_int(); iv.has_value() && *iv >= 0 && *iv < total_texels) {
                auto& flags = active_texels[*iv];
                if (is_sel)
                    flags.second = true;
                else
                    flags.first = true;
            }
        };
        if (!pk->keys.empty()) {
            for (const UiPickKey& k : pk->keys)
                add_k(k);
        } else if (pk->key.has_value()) {
            add_k(*pk->key);
        } else if (pk->index.has_value()) {
            add_k(UiPickKey::from_int(*pk->index));
        }
    };
    if (key_spaces_) {
        if (const auto it = key_spaces_->find(std::string(space)); it != key_spaces_->end()) {
            mark_pk(it->second.hovered, false);
            mark_pk(it->second.selection, true);
        }
    }
    mark_pk(just_hovered, false);
    mark_pk(just_clicked, true);
    if (active_texels.empty())
        return;

    dl->PushClipRect(clip_min, clip_max, true);
    for (const auto& [idx, flags] : active_texels) {
        const int tx = static_cast<int>(idx % img_w);
        const int ty = static_cast<int>(idx / img_w);
        const float u0 = static_cast<float>(tx) / static_cast<float>(img_w);
        const float u1 = static_cast<float>(tx + 1) / static_cast<float>(img_w);
        const float v0 = static_cast<float>(ty) / static_cast<float>(img_h);
        const float v1 = static_cast<float>(ty + 1) / static_cast<float>(img_h);
        draw_quad_hl(bilerp(u0, v0), bilerp(u1, v0), bilerp(u1, v1), bilerp(u0, v1), flags.first, flags.second);
    }
    dl->PopClipRect();
}

void ImGuiUiBackend::draw_source_texture_rect(
    ImDrawList* dl,
    ImVec2 clip_min,
    ImVec2 clip_max,
    ImVec2 rmin,
    ImVec2 rmax,
    ImTextureRef tex_ref,
    int img_w,
    int img_h,
    bool border) const {
    if (!dl || img_w <= 0 || img_h <= 0)
        return;
    if (clip_max.x <= clip_min.x || clip_max.y <= clip_min.y)
        return;
    const float disp_w = rmax.x - rmin.x;
    const float disp_h = rmax.y - rmin.y;
    if (disp_w <= 0.0f || disp_h <= 0.0f)
        return;

    const float fb_scale =
        ImGui::GetIO().DisplayFramebufferScale.x > 0.0f ? ImGui::GetIO().DisplayFramebufferScale.x : 1.0f;
    const bool magnify =
        std::min(disp_w / static_cast<float>(img_w), disp_h / static_cast<float>(img_h)) * fb_scale >= 1.0f;
    const ImGuiPlatformIO& pio = ImGui::GetPlatformIO();

    dl->PushClipRect(clip_min, clip_max, true);
    if (magnify && pio.DrawCallback_SetSamplerNearest)
        dl->AddCallback(pio.DrawCallback_SetSamplerNearest, nullptr);
    dl->AddImage(tex_ref, rmin, rmax);
    if (magnify && pio.DrawCallback_SetSamplerLinear)
        dl->AddCallback(pio.DrawCallback_SetSamplerLinear, nullptr);
    if (border) {
        const ImU32 rule_col = look_.rule ? look_.rule : sternbild::col::rule;
        dl->AddRect(rmin, rmax, rule_col, 0.0f, 1.0f, ImDrawFlags_None);
    }
    dl->PopClipRect();
}

void ImGuiUiBackend::draw_source_texture_quad(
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
    bool border) const {
    if (!dl || img_w <= 0 || img_h <= 0)
        return;
    if (clip_max.x <= clip_min.x || clip_max.y <= clip_min.y)
        return;
    const float edge_w = std::hypot(p1.x - p0.x, p1.y - p0.y);
    const float edge_h = std::hypot(p3.x - p0.x, p3.y - p0.y);
    const float fb_scale =
        ImGui::GetIO().DisplayFramebufferScale.x > 0.0f ? ImGui::GetIO().DisplayFramebufferScale.x : 1.0f;
    const bool magnify =
        std::min(edge_w / static_cast<float>(img_w), edge_h / static_cast<float>(img_h)) * fb_scale >= 1.0f;
    const ImGuiPlatformIO& pio = ImGui::GetPlatformIO();

    dl->PushClipRect(clip_min, clip_max, true);
    if (magnify && pio.DrawCallback_SetSamplerNearest)
        dl->AddCallback(pio.DrawCallback_SetSamplerNearest, nullptr);
    dl->AddImageQuad(
        tex_ref,
        p0, p1, p2, p3,
        ImVec2(0.0f, 0.0f), ImVec2(1.0f, 0.0f), ImVec2(1.0f, 1.0f), ImVec2(0.0f, 1.0f));
    if (magnify && pio.DrawCallback_SetSamplerLinear)
        dl->AddCallback(pio.DrawCallback_SetSamplerLinear, nullptr);
    if (border) {
        const ImU32 rule_col = look_.rule ? look_.rule : sternbild::col::rule;
        dl->AddQuad(p0, p1, p2, p3, rule_col, 1.0f);
    }
    dl->PopClipRect();
}

UiLookColors sternbild_ui_look() {
    UiLookColors l;
    l.ui_font = sternbild::fonts().ui;
    l.mono_font = sternbild::fonts().mono;
    l.ui_size = sternbild::font_size::ui;
    l.small_size = sternbild::font_size::ui_small;
    l.mono_size = sternbild::font_size::ui_small;
    l.text_scale = 1.0f;
    l.ground = sternbild::col::ground;
    l.deep = sternbild::col::deep;
    l.plate = sternbild::col::plate;
    l.plate_hover = sternbild::col::plate_hover;
    l.rule = sternbild::col::rule;
    l.rule_faint = sternbild::col::rule_faint;
    l.text = sternbild::col::parchment;
    l.secondary = sternbild::col::secondary;
    l.faint = sternbild::col::faint;
    l.accent = sternbild::col::bronze;
    l.line = sternbild::col::parchment;
    l.flat_point = sternbild::col::flat_point;
    return l;
}

void draw_activity_mark(ImDrawList* dl, ImVec2 start, ImVec2 end, ImU32 color, float scale) {
    const float width = end.x - start.x;
    const float phase = static_cast<float>(0.5 - 0.5 * std::cos(ImGui::GetTime() * 2.4));
    const float segment = std::min(width, std::max(28.0f * scale, std::round(width * 0.30f)));
    const float x = start.x + phase * (width - segment);
    dl->AddRectFilled(ImVec2(x, start.y), ImVec2(x + segment, end.y), color);
}

void draw_ui_loading_state(ImVec2 rect_min, ImVec2 rect_max,
                           const caliper::SourceGate& gate, const UiLookColors& look,
                           const caliper::LoadStage* work, bool held) {
    const auto* run_stage = caliper_host::ViewLoading::panel_run_stage();
    const bool prefer_run_stage = run_stage != nullptr && (!work || work->id == caliper::LoadStageId::frame);
    const auto* run = gate.unavailable ? caliper_host::LoadingRun::snapshot() : nullptr;
    const caliper::RunPhase phase = run ? caliper::run_phase(run->attached, run->state) : caliper::RunPhase::none;
    const bool active_launch =
        gate.unavailable && !gate.fault && phase != caliper::RunPhase::ended && prefer_run_stage && run_stage->active_run;
    if (work) caliper_host::ViewLoading::observe(*work, held);
    if (prefer_run_stage && (!gate.unavailable || active_launch))
        caliper_host::ViewLoading::observe(run_stage->stage, held);
    caliper_host::ViewLoading::observe(gate, held);
    if (held && !gate.unavailable) return;
    if (const caliper_host::LoadSurface* instead = caliper_host::LoadingRun::instead()) {
        draw_load_surface(rect_min, rect_max, *instead, look);
        return;
    }
    if (!gate.unavailable && caliper_host::ViewLoading::project()) {
        caliper_host::ViewLoading::note_panel_loading_surface();
        return;
    }
    if (!caliper_host::ViewLoading::project()) {
        if (const auto action = caliper_host::run_action(caliper_host::LoadingRun::state())) {
            draw_load_surface(rect_min, rect_max, *action, look);
            return;
        }
    }
    if (gate.unavailable) {
        // The page's run decides what a source without data means: a run to wait for, or a run that ended without it.
        if (!active_launch) {
            draw_load_surface(rect_min, rect_max,
                              {caliper::source_gate_title(gate, phase), caliper::source_gate_detail(gate, phase), 0, 0, false, true},
                              look);
            return;
        }
        if (caliper_host::ViewLoading::project()) {
            caliper_host::ViewLoading::note_panel_loading_surface();
            return;
        }
    }
    // Standalone gates (including WebAssembly mounts) live in their panel's ImGui window.
    ImGuiStorage* store = ImGui::GetStateStorage();
    const auto frame_id = ImGui::GetID("##loading-frame");
    const auto stage_id = ImGui::GetID("##loading-stage");
    const auto since_id = ImGui::GetID("##loading-since");
    const auto fill_id = ImGui::GetID("##loading-fill");
    const int frame = ImGui::GetFrameCount();
    const auto stage = prefer_run_stage ? run_stage->stage : (work ? *work : caliper::source_load_stage(gate));
    const int previous = store->GetInt(frame_id, -1);
    const bool fresh = previous < frame - 1;
    if (fresh || store->GetInt(stage_id, -1) != static_cast<int>(stage.id))
        store->SetFloat(since_id, static_cast<float>(ImGui::GetTime()));
    store->SetInt(frame_id, frame);
    store->SetInt(stage_id, static_cast<int>(stage.id));
    auto fraction = stage.fraction();
    if (!fraction && prefer_run_stage && !gate.unavailable && gate.total > 0 && gate.ready > 0)
        fraction = caliper::source_load_stage(gate).fraction();
    const float clamped_fraction = fraction ? std::clamp(static_cast<float>(*fraction), 0.0f, 1.0f) : 0.0f;
    const float fill = fraction
        ? std::max(fresh ? 0.0f : store->GetFloat(fill_id), clamped_fraction)
        : 0.0f;
    store->SetFloat(fill_id, fill);
    const char* title = gate.unavailable ? "View Loading" : caliper::source_gate_title(gate);
    const std::string detail = prefer_run_stage ? caliper_host::format_panel_run_reason(*run_stage) : stage.description();
    const bool show_elapsed =
        !(prefer_run_stage && std::isfinite(run_stage->elapsed_s) && run_stage->elapsed_s >= 0.0);
    draw_load_surface(rect_min, rect_max,
                      {title, detail, fill, ImGui::GetTime() - store->GetFloat(since_id),
                       !fraction || *fraction == 0, false, false, show_elapsed},
                      look);
}

void draw_load_surface(ImVec2 rect_min, ImVec2 rect_max,
                       const caliper_host::LoadSurface& surface, const UiLookColors& look) {
    caliper_host::ViewLoading::note_panel_loading_surface();
    ImDrawList* dl = ImGui::GetWindowDrawList();
    const float width = std::max(1.0f, std::min(360.0f, rect_max.x - rect_min.x - 32.0f));
    const float x = rect_min.x + (rect_max.x - rect_min.x - width) * 0.5f;
    const float y = rect_min.y + (rect_max.y - rect_min.y) * 0.5f - 36.0f;
    ImFont* font = font_or_current(look.ui_font);
    const float size = look.ui_size;
    const ImU32 ground = look.ground ? look.ground : sternbild::col::ground;
    const ImU32 text = look.text ? look.text : sternbild::col::parchment;
    const ImU32 secondary = look.secondary ? look.secondary : sternbild::col::secondary;
    dl->PushClipRect(rect_min, rect_max, true);
    dl->AddRectFilled(rect_min, rect_max, ground);
    dl->AddText(font, size, ImVec2(x, y), text, surface.title.c_str());
    std::string detail = surface.detail;
    if (!surface.stopped) {
        const ImVec2 start{x, y + 30}, end{x + width, y + 36};
        const ImU32 accent = look.accent ? look.accent : sternbild::col::bronze;
        dl->AddRectFilled(start, end, look.rule ? look.rule : sternbild::col::rule);
        const float clamped_fill = std::clamp(static_cast<float>(surface.fill), 0.0f, 1.0f);
        const float filled = x + width * clamped_fill;
        if (filled > x) dl->AddRectFilled(start, ImVec2(filled, end.y), accent);
        if (surface.activity) {
            // Keep the measured fill visible while the activity mark travels on its own track.
            const float offset = filled > x ? end.y - start.y : 0.0f;
            draw_activity_mark(dl, ImVec2(x, start.y + offset), ImVec2(end.x, end.y + offset),
                               accent, look.text_scale);
            if (surface.show_elapsed) {
                char elapsed[48];
                std::snprintf(elapsed, sizeof elapsed, "  (%.1f s)", surface.elapsed);
                detail += elapsed;
            }
        }
    }
    dl->AddText(font, look.small_size, ImVec2(x, y + 48), secondary, detail.c_str(), nullptr, width);
    dl->PopClipRect();
}

void draw_ui_held_mark(ImVec2 rect_min, ImVec2 rect_max, std::int64_t shown_step,
                       const caliper::LoadStage& stage, const UiLookColors& look, ImDrawList* dl) {
    if (!dl) dl = ImGui::GetWindowDrawList();
    if (!dl || rect_max.x - rect_min.x < 24.0f || rect_max.y - rect_min.y < 16.0f) return;
    ImFont* font = font_or_current(look.ui_font);
    const float size = look.small_size;
    const float s = look.text_scale;
    const std::string text = "Step " + std::to_string(shown_step) + "  \xC2\xB7  " + stage.description();
    const float pad_x = std::round(8.0f * s), pad_y = std::round(4.0f * s), dot = std::round(3.0f * s);
    const float inset = std::round(6.0f * s);
    const float max_text = std::max(0.0f, rect_max.x - rect_min.x - 2.0f * inset - 3.0f * pad_x - 2.0f * dot);
    const ImVec2 ts = font->CalcTextSizeA(size, max_text, 0.0f, text.c_str());
    const float w = std::min(ts.x, max_text) + 3.0f * pad_x + 2.0f * dot;
    const float h = ts.y + 2.0f * pad_y;
    const ImVec2 a(std::round(rect_max.x - inset - w), std::round(rect_max.y - inset - h));
    const ImVec2 b(std::round(rect_max.x - inset), std::round(rect_max.y - inset));
    dl->PushClipRect(rect_min, rect_max, true);
    dl->AddRectFilled(a, b, look.plate ? look.plate : sternbild::col::plate);
    dl->AddRect(a, b, look.rule ? look.rule : sternbild::col::rule);
    dl->AddCircleFilled(ImVec2(a.x + pad_x + dot, (a.y + b.y) * 0.5f), dot, sternbild::col::status_wait);
    const ImVec4 clip(a.x, a.y, b.x - pad_x, b.y);
    dl->AddText(font, size, ImVec2(a.x + 2.0f * pad_x + 2.0f * dot, a.y + pad_y),
                look.secondary ? look.secondary : sternbild::col::secondary, text.c_str(), nullptr, 0.0f, &clip);
    dl->PopClipRect();
}

void draw_ui_recompute_bar(ImVec2 rect_min, ImVec2 rect_max,
                           const caliper::LoadStage& stage, const UiLookColors& look,
                           ImDrawList* dl = nullptr) {
    if (!dl) dl = ImGui::GetWindowDrawList();
    if (!dl || rect_max.x - rect_min.x < 8.0f || rect_max.y - rect_min.y < 8.0f) return;
    caliper_host::ViewLoading::note_panel_loading_surface();
    const float s = look.text_scale > 0.0f ? look.text_scale : 1.0f;
    const float h = std::max(2.0f, std::round(3.0f * s));
    const ImVec2 start = rect_min;
    const ImVec2 end(rect_max.x, std::min(rect_max.y, rect_min.y + h));
    dl->PushClipRect(rect_min, rect_max, true);
    dl->AddRectFilled(start, end, look.plate ? look.plate : sternbild::col::plate);
    const auto frac = stage.fraction();
    if (frac && *frac > 0.0) {
        const float filled = start.x + (end.x - start.x) * static_cast<float>(std::clamp(*frac, 0.0, 1.0));
        if (filled > start.x) dl->AddRectFilled(start, ImVec2(filled, end.y), sternbild::col::status_wait);
    } else {
        draw_activity_mark(dl, start, end, sternbild::col::status_wait, s);
    }
    dl->PopClipRect();
}

void draw_ui_error_card(
    ImVec2 rect_min,
    ImVec2 rect_max,
    const UiDiagnostic& diag,
    const UiLookColors& look,
    std::string_view heading) {
    if (caliper_load::file) caliper_host::load_frame().error_card();
    const float w = rect_max.x - rect_min.x;
    const float h = rect_max.y - rect_min.y;
    if (w <= 1.0f || h <= 1.0f)
        return;

    ImDrawList* dl = ImGui::GetWindowDrawList();
    if (!dl)
        return;
    caliper_host::ViewLoading::note_panel_loading_surface();

    const ImU32 ground = look.ground ? look.ground : sternbild::col::ground;
    const ImU32 plate = look.plate ? look.plate : sternbild::col::plate;
    const ImU32 secondary = look.secondary ? look.secondary : sternbild::col::secondary;

    ImFont* ui_font = font_or_current(look.ui_font);
    ImFont* mono_font = font_or_current(look.mono_font);
    const float ui_size = look.ui_size > 0.0f ? look.ui_size : 15.0f;
    const float small_size = look.small_size > 0.0f ? look.small_size : 13.0f;
    const float mono_size = look.mono_size > 0.0f ? look.mono_size : 13.0f;

    dl->PushClipRect(rect_min, rect_max, true);
    dl->AddRectFilled(rect_min, rect_max, ground);

    const std::string heading_str = heading.empty() ? std::string("UI piece error") : std::string(heading);
    std::string meta_str = diag.code.empty() ? std::string(caliper_codes::kProgramUiError) : diag.code;
    if (diag.line > 0) {
        meta_str += "  line " + std::to_string(diag.line);
        if (diag.column > 0)
            meta_str += ":" + std::to_string(diag.column);
    }

    const float outer_inset = std::min(16.0f, std::min(w, h) * 0.1f);
    const float max_card_w = std::max(32.0f, std::min(w - 2.0f * outer_inset, 480.0f));
    const float pad_x = 14.0f;
    const float pad_y = 12.0f;
    const float accent_h = 4.0f;
    const float inner_w = std::max(16.0f, max_card_w - 2.0f * pad_x);

    const ImVec2 head_sz = ui_font->CalcTextSizeA(ui_size, FLT_MAX, inner_w, heading_str.c_str());
    const ImVec2 meta_sz = mono_font->CalcTextSizeA(mono_size, FLT_MAX, inner_w, meta_str.c_str());
    const ImVec2 msg_sz = diag.message.empty()
        ? ImVec2(0.0f, 0.0f)
        : ui_font->CalcTextSizeA(small_size, FLT_MAX, inner_w, diag.message.c_str());

    const float gap1 = 6.0f;
    const float gap2 = diag.message.empty() ? 0.0f : 8.0f;
    const float card_w = std::min(
        w - 2.0f * outer_inset,
        std::ceil(std::max({head_sz.x, meta_sz.x, std::min(msg_sz.x, inner_w), 180.0f})) + 2.0f * pad_x + 2.0f);
    const float wrap_w_est = std::max(16.0f, std::round(card_w) - 2.0f * pad_x);
    const ImVec2 msg_sz_final = diag.message.empty()
        ? ImVec2(0.0f, 0.0f)
        : ui_font->CalcTextSizeA(small_size, FLT_MAX, wrap_w_est, diag.message.c_str());
    const float content_h = head_sz.y + gap1 + meta_sz.y + gap2 + std::min(msg_sz_final.y, small_size * 8.0f);
    const float card_h = std::min(
        h - 2.0f * outer_inset,
        std::ceil(accent_h + 2.0f * pad_y + content_h));

    const float card_x = std::round(rect_min.x + std::max(outer_inset, (w - card_w) * 0.5f));
    const float card_y = std::round(rect_min.y + std::max(outer_inset, (h - card_h) * 0.5f));
    const ImVec2 card_min(card_x, card_y);
    const ImVec2 card_max(std::min(rect_max.x - 1.0f, card_x + std::round(card_w)),
                          std::min(rect_max.y - 1.0f, card_y + std::round(card_h)));

    dl->AddRectFilled(card_min, card_max, plate);
    dl->AddRectFilled(
        card_min,
        ImVec2(card_max.x, std::min(card_max.y, card_min.y + accent_h)),
        sternbild::col::status_error);
    dl->AddRect(card_min, card_max, sternbild::col::status_error, 0.0f, 1.0f);

    const float text_x = card_min.x + pad_x;
    const float wrap_w = std::max(16.0f, (card_max.x - card_min.x) - 2.0f * pad_x);
    float y = card_min.y + accent_h + pad_y;

    dl->AddText(ui_font, ui_size, ImVec2(text_x, y), sternbild::col::error_text,
                heading_str.c_str(), heading_str.c_str() + heading_str.size(), wrap_w);
    y += head_sz.y + gap1;

    dl->AddText(mono_font, mono_size, ImVec2(text_x, y), sternbild::col::error_text,
                meta_str.c_str(), meta_str.c_str() + meta_str.size(), wrap_w);
    y += meta_sz.y + gap2;

    if (!diag.message.empty() && y < card_max.y - 4.0f) {
        dl->PushClipRect(ImVec2(text_x, y), ImVec2(card_max.x - pad_x, card_max.y - 4.0f), true);
        dl->AddText(ui_font, small_size, ImVec2(text_x, y), secondary,
                    diag.message.c_str(), diag.message.c_str() + diag.message.size(), wrap_w);
        dl->PopClipRect();
    }

    dl->PopClipRect();
}

void draw_ui_slow_frame_mark(
    ImVec2 rect_min,
    ImVec2 rect_max,
    double frame_ms,
    const UiLookColors& look,
    ImDrawList* draw_list) {
    const float w = rect_max.x - rect_min.x;
    const float h = rect_max.y - rect_min.y;
    if (w <= 24.0f || h <= 16.0f)
        return;

    ImDrawList* dl = draw_list ? draw_list : ImGui::GetWindowDrawList();
    if (!dl)
        return;

    char label[48];
    const long long rounded_ms = std::max<long long>(1, static_cast<long long>(std::llround(frame_ms)));
    std::snprintf(label, sizeof label, "Slow %lld ms", rounded_ms);

    ImFont* mono_font = font_or_current(look.mono_font);
    const float mono_size = look.mono_size > 0.0f ? look.mono_size : 13.0f;
    const ImVec2 text_sz = mono_font->CalcTextSizeA(mono_size, FLT_MAX, 0.0f, label);

    const float pad_x = 7.0f;
    const float pad_y = 3.0f;
    const float inset = 6.0f;
    const float pill_w = std::ceil(text_sz.x + 2.0f * pad_x);
    const float pill_h = std::ceil(text_sz.y + 2.0f * pad_y);
    const float x1 = std::floor(rect_max.x - inset);
    const float y0 = std::floor(rect_min.y + inset);
    const float x0 = std::max(rect_min.x + 2.0f, x1 - pill_w);
    const float y1 = std::min(rect_max.y - 2.0f, y0 + pill_h);
    if (x1 <= x0 + 4.0f || y1 <= y0 + 4.0f)
        return;

    const ImU32 plate = look.plate ? look.plate : sternbild::col::plate;
    const ImU32 warn = sternbild::col::warning;

    dl->PushClipRect(rect_min, rect_max, true);
    dl->AddRectFilled(ImVec2(x0, y0), ImVec2(x1, y1), plate);
    dl->AddRect(ImVec2(x0, y0), ImVec2(x1, y1), warn, 0.0f, 1.0f);
    dl->AddText(mono_font, mono_size, ImVec2(x0 + pad_x, y0 + pad_y), warn, label);
    dl->PopClipRect();
}

bool draw_ui_foreign_review_card(
    ImVec2 rect_min,
    ImVec2 rect_max,
    const UiForeignReviewInfo& info,
    const UiLookColors& look,
    std::vector<UiWidgetRect>* widgets_out) {
    if (caliper_load::file) caliper_host::load_frame().error_card();
    const float w = rect_max.x - rect_min.x;
    const float h = rect_max.y - rect_min.y;
    if (w <= 1.0f || h <= 1.0f)
        return false;
    caliper_host::ViewLoading::note_panel_loading_surface();

    const ImU32 ground = look.ground ? look.ground : sternbild::col::ground;
    const ImU32 deep = look.deep ? look.deep : sternbild::col::deep;
    const ImU32 plate = look.plate ? look.plate : sternbild::col::plate;
    const ImU32 plate_hover = look.plate_hover ? look.plate_hover : sternbild::col::plate_hover;
    const ImU32 rule_faint = look.rule_faint ? look.rule_faint : sternbild::col::rule_faint;
    const ImU32 text_col = look.text ? look.text : sternbild::col::parchment;
    const ImU32 secondary = look.secondary ? look.secondary : sternbild::col::secondary;
    const ImU32 faint = look.faint ? look.faint : sternbild::col::faint;
    const ImU32 accent = look.accent ? look.accent : sternbild::col::bronze;

    const float ui_size = look.ui_size > 0.0f ? look.ui_size : 15.0f;
    const float small_size = look.small_size > 0.0f ? look.small_size : 13.0f;
    const float mono_size = look.mono_size > 0.0f ? look.mono_size : 13.0f;

    const float outer_inset = std::min(12.0f, std::min(w, h) * 0.06f);
    const float avail_w = std::max(16.0f, w - 2.0f * outer_inset);
    const float avail_h = std::max(16.0f, h - 2.0f * outer_inset);
    const float card_w = std::floor(std::min(avail_w, 680.0f));
    const float card_h = std::floor(info.source_preview.empty() ? std::min(avail_h, 240.0f) : avail_h);
    const float card_x = std::floor(rect_min.x + std::max(outer_inset, (w - card_w) * 0.5f));
    const float card_y = std::floor(rect_min.y + std::max(outer_inset, (h - card_h) * 0.5f));
    const ImVec2 card_min(card_x, card_y);
    const ImVec2 card_max(
        std::min(rect_max.x - 1.0f, card_x + card_w),
        std::min(rect_max.y - 1.0f, card_y + card_h));
    const float accent_h = 3.0f;

    bool approved = false;

    ImGui::PushID(info.program_id.empty() ? "##foreign_review" : info.program_id.c_str());
    ImGui::SetCursorScreenPos(rect_min);
    ImGui::PushStyleColor(ImGuiCol_ChildBg, ground);
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(0.0f, 0.0f));
    ImGui::PushStyleVar(ImGuiStyleVar_ChildRounding, 0.0f);
    ImGui::PushStyleVar(ImGuiStyleVar_ChildBorderSize, 0.0f);

    if (ImGui::BeginChild(
            "##foreign_review_bg",
            ImVec2(w, h),
            ImGuiChildFlags_None,
            ImGuiWindowFlags_NoScrollbar | ImGuiWindowFlags_NoScrollWithMouse)) {
        if (ImDrawList* bg_dl = ImGui::GetWindowDrawList()) {
            bg_dl->AddRectFilled(card_min, card_max, plate);
            bg_dl->AddRectFilled(
                card_min,
                ImVec2(card_max.x, std::min(card_max.y, card_min.y + accent_h)),
                accent);
            bg_dl->AddRect(card_min, card_max, accent, 0.0f, 1.0f);
        }

        const ImVec2 body_pos(card_min.x, std::min(card_max.y, card_min.y + accent_h));
        const ImVec2 body_size(
            std::max(1.0f, card_max.x - card_min.x),
            std::max(1.0f, card_max.y - body_pos.y));
        ImGui::SetCursorScreenPos(body_pos);
        ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(12.0f, 10.0f));
        ImGui::PushStyleVar(ImGuiStyleVar_ItemSpacing, ImVec2(8.0f, 5.0f));
        ImGui::PushStyleVar(ImGuiStyleVar_FrameRounding, 0.0f);
        ImGui::PushStyleVar(ImGuiStyleVar_FrameBorderSize, 1.0f);

        if (ImGui::BeginChild(
                "##foreign_review_body",
                body_size,
                ImGuiChildFlags_AlwaysUseWindowPadding,
                ImGuiWindowFlags_NoBackground | ImGuiWindowFlags_NoScrollbar |
                    ImGuiWindowFlags_NoScrollWithMouse)) {
            if (look.ui_font)
                ImGui::PushFont(look.ui_font, ui_size);
            ImGui::PushStyleColor(ImGuiCol_Text, accent);
            ImGui::TextUnformatted("Foreign piece requires review");
            ImGui::PopStyleColor();

            std::string title_line = info.program_id;
            if (!info.piece_pin.empty()) {
                if (!title_line.empty())
                    title_line += "  \xC2\xB7  ";
                title_line += info.piece_pin;
            }
            if (!info.piece_from.empty())
                title_line += " (" + info.piece_from + ")";
            if (!title_line.empty()) {
                ImGui::PushStyleColor(ImGuiCol_Text, text_col);
                ImGui::TextUnformatted(title_line.data(), title_line.data() + title_line.size());
                ImGui::PopStyleColor();
            }
            if (look.ui_font)
                ImGui::PopFont();

            if (look.mono_font)
                ImGui::PushFont(look.mono_font, mono_size);
            ImGui::PushStyleColor(ImGuiCol_Text, secondary);

            const std::string origin_line =
                "from: " + (info.origin.empty() ? std::string("foreign blueprint") : info.origin);
            ImGui::TextUnformatted(origin_line.data(), origin_line.data() + origin_line.size());

            if (!info.piece_hash.empty()) {
                ImGui::TextUnformatted(
                    info.piece_hash.data(),
                    info.piece_hash.data() + info.piece_hash.size());
            }

            std::string limits_line = info.limits_summary;
            if (limits_line.empty()) {
                char lbuf[160];
                std::snprintf(
                    lbuf,
                    sizeof lbuf,
                    "frame_ms <= %.1f ms, memory <= %zu MiB",
                    info.frame_ms,
                    limits::kMemoryBytesMax >> 20);
                limits_line = lbuf;
            }
            ImGui::TextUnformatted(limits_line.data(), limits_line.data() + limits_line.size());

            ImGui::PopStyleColor();
            if (look.mono_font)
                ImGui::PopFont();

            ImGui::Spacing();

            const float footer_h = info.allow_approve
                ? (std::max(ui_size + 10.0f, ImGui::GetFrameHeight()) + 10.0f)
                : (small_size + 14.0f);

            if (!info.source_preview.empty()) {
                const float src_h = ImGui::GetContentRegionAvail().y - footer_h;
                if (src_h >= mono_size * 2.5f) {
                    ImGui::PushStyleColor(ImGuiCol_ChildBg, deep);
                    ImGui::PushStyleColor(ImGuiCol_Border, rule_faint);
                    ImGui::PushStyleVar(ImGuiStyleVar_ChildRounding, 0.0f);
                    ImGui::PushStyleVar(ImGuiStyleVar_ChildBorderSize, 1.0f);
                    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(8.0f, 6.0f));
                    if (ImGui::BeginChild(
                            "##foreign_piece_src",
                            ImVec2(-1.0f, src_h),
                            ImGuiChildFlags_Borders | ImGuiChildFlags_AlwaysUseWindowPadding,
                            ImGuiWindowFlags_HorizontalScrollbar)) {
                        if (look.mono_font)
                            ImGui::PushFont(look.mono_font, mono_size);
                        ImGui::PushStyleColor(ImGuiCol_Text, secondary);
                        ImGui::TextUnformatted(
                            info.source_preview.data(),
                            info.source_preview.data() + info.source_preview.size());
                        ImGui::PopStyleColor();
                        if (look.mono_font)
                            ImGui::PopFont();
                    }
                    ImGui::EndChild();
                    ImGui::PopStyleVar(3);
                    ImGui::PopStyleColor(2);
                    ImGui::Spacing();
                }
            }

            if (info.allow_approve) {
                ImGui::PushStyleColor(ImGuiCol_Button, plate);
                ImGui::PushStyleColor(ImGuiCol_ButtonHovered, plate_hover);
                ImGui::PushStyleColor(ImGuiCol_ButtonActive, accent);
                ImGui::PushStyleColor(ImGuiCol_Border, accent);
                ImGui::PushStyleColor(ImGuiCol_Text, text_col);
                if (look.ui_font)
                    ImGui::PushFont(look.ui_font, ui_size);
                if (ImGui::Button("Approve piece"))
                    approved = true;
                if (widgets_out) {
                    const ImVec2 bmin = ImGui::GetItemRectMin();
                    const ImVec2 bmax = ImGui::GetItemRectMax();
                    widgets_out->push_back(UiWidgetRect{
                        "button",
                        "Approve piece",
                        {bmin.x, bmin.y, bmax.x - bmin.x, bmax.y - bmin.y},
                    });
                }
                if (look.ui_font)
                    ImGui::PopFont();
                ImGui::PopStyleColor(5);
            } else {
                if (look.ui_font)
                    ImGui::PushFont(look.ui_font, small_size);
                ImGui::PushStyleColor(ImGuiCol_Text, faint);
                ImGui::TextWrapped("Approve this piece in Caliper App to run it.");
                ImGui::PopStyleColor();
                if (look.ui_font)
                    ImGui::PopFont();
            }
        }
        ImGui::EndChild();
        ImGui::PopStyleVar(4);
    }
    ImGui::EndChild();
    ImGui::PopStyleVar(3);
    ImGui::PopStyleColor(1);
    ImGui::PopID();

    return approved;
}

namespace {

struct DrawListMark {
    ImDrawList* dl = nullptr;
    int cmd_size = 0;
    int idx_size = 0;
    int vtx_size = 0;
    unsigned int vtx_current_idx = 0;
    unsigned int last_cmd_elem_count = 0;
    int clip_stack_size = 0;
    int tex_stack_size = 0;
    int path_size = 0;
    int cb_data_size = 0;
    ImDrawCmdHeader cmd_header{};
};

DrawListMark mark_draw_list(ImDrawList* dl) {
    DrawListMark m;
    m.dl = dl;
    if (!dl)
        return m;
    m.cmd_size = dl->CmdBuffer.Size;
    m.idx_size = dl->IdxBuffer.Size;
    m.vtx_size = dl->VtxBuffer.Size;
    m.vtx_current_idx = dl->_VtxCurrentIdx;
    m.last_cmd_elem_count = (dl->CmdBuffer.Size > 0) ? dl->CmdBuffer.back().ElemCount : 0u;
    m.clip_stack_size = dl->_ClipRectStack.Size;
    m.tex_stack_size = dl->_TextureStack.Size;
    m.path_size = dl->_Path.Size;
    m.cb_data_size = dl->_CallbacksDataBuf.Size;
    m.cmd_header = dl->_CmdHeader;
    return m;
}

void restore_draw_list(const DrawListMark& m) {
    ImDrawList* dl = m.dl;
    if (!dl)
        return;
    if (dl->_Splitter._Count > 1)
        dl->_Splitter.Merge(dl);
    if (m.cmd_size <= dl->CmdBuffer.Size)
        dl->CmdBuffer.Size = m.cmd_size;
    if (dl->CmdBuffer.Size > 0 && dl->CmdBuffer.Size == m.cmd_size)
        dl->CmdBuffer.back().ElemCount = m.last_cmd_elem_count;
    if (m.idx_size <= dl->IdxBuffer.Size)
        dl->IdxBuffer.Size = m.idx_size;
    if (m.vtx_size <= dl->VtxBuffer.Size)
        dl->VtxBuffer.Size = m.vtx_size;
    dl->_VtxCurrentIdx = m.vtx_current_idx;
    dl->_VtxWritePtr = dl->VtxBuffer.Data + dl->VtxBuffer.Size;
    dl->_IdxWritePtr = dl->IdxBuffer.Data + dl->IdxBuffer.Size;
    if (m.clip_stack_size <= dl->_ClipRectStack.Size)
        dl->_ClipRectStack.Size = m.clip_stack_size;
    if (m.tex_stack_size <= dl->_TextureStack.Size)
        dl->_TextureStack.Size = m.tex_stack_size;
    if (m.path_size <= dl->_Path.Size)
        dl->_Path.Size = m.path_size;
    if (m.cb_data_size <= dl->_CallbacksDataBuf.Size)
        dl->_CallbacksDataBuf.Size = m.cb_data_size;
    dl->_CmdHeader = m.cmd_header;
}

void clear_draw_list_output(ImDrawList* dl) {
    if (!dl)
        return;
    if (dl->_Splitter._Count > 1)
        dl->_Splitter.Merge(dl);
    dl->IdxBuffer.Size = 0;
    dl->VtxBuffer.Size = 0;
    dl->_VtxCurrentIdx = 0;
    dl->_VtxWritePtr = dl->VtxBuffer.Data;
    dl->_IdxWritePtr = dl->IdxBuffer.Data;
    dl->_Path.Size = 0;
    dl->_CallbacksDataBuf.Size = 0;
    if (dl->CmdBuffer.Size > 0) {
        dl->CmdBuffer.Size = 1;
        dl->CmdBuffer[0].ElemCount = 0;
        dl->CmdBuffer[0].IdxOffset = 0;
        dl->CmdBuffer[0].VtxOffset = 0;
        dl->CmdBuffer[0].UserCallback = nullptr;
        dl->CmdBuffer[0].UserCallbackData = nullptr;
        dl->CmdBuffer[0].UserCallbackDataSize = 0;
        dl->CmdBuffer[0].UserCallbackDataOffset = -1;
        dl->_CmdHeader.VtxOffset = 0;
    }
}

void unwind_sub_children(ImGuiWindow* win, int prev_count) {
    if (!win)
        return;
    for (int i = prev_count; i < win->DC.ChildWindows.Size; ++i) {
        if (ImGuiWindow* sub = win->DC.ChildWindows[i]) {
            unwind_sub_children(sub, 0);
            clear_draw_list_output(sub->DrawList);
            sub->Active = false;
            sub->WriteAccessed = false;
            sub->LastFrameActive = -1;
            sub->BeginCount = 0;
        }
    }
    if (prev_count >= 0 && prev_count <= win->DC.ChildWindows.Size)
        win->DC.ChildWindows.Size = prev_count;
}

struct SavedWindowLayout {
    ImVec2 cursor_pos{};
    ImVec2 cursor_pos_prev_line{};
    ImVec2 cursor_max_pos{};
    ImVec2 ideal_max_pos{};
    ImVec2 curr_line_size{};
    ImVec2 prev_line_size{};
    float curr_line_text_base_offset = 0.0f;
    float prev_line_text_base_offset = 0.0f;
    ImVec1 indent{};
    ImVec1 group_offset{};
    bool is_same_line = false;
    bool is_set_pos = false;
    int child_windows_size = 0;
};

SavedWindowLayout save_window_layout(const ImGuiWindow* win) {
    SavedWindowLayout s;
    if (!win)
        return s;
    s.cursor_pos = win->DC.CursorPos;
    s.cursor_pos_prev_line = win->DC.CursorPosPrevLine;
    s.cursor_max_pos = win->DC.CursorMaxPos;
    s.ideal_max_pos = win->DC.IdealMaxPos;
    s.curr_line_size = win->DC.CurrLineSize;
    s.prev_line_size = win->DC.PrevLineSize;
    s.curr_line_text_base_offset = win->DC.CurrLineTextBaseOffset;
    s.prev_line_text_base_offset = win->DC.PrevLineTextBaseOffset;
    s.indent = win->DC.Indent;
    s.group_offset = win->DC.GroupOffset;
    s.is_same_line = win->DC.IsSameLine;
    s.is_set_pos = win->DC.IsSetPos;
    s.child_windows_size = win->DC.ChildWindows.Size;
    return s;
}

void restore_window_layout(ImGuiWindow* win, const SavedWindowLayout& s) {
    if (!win)
        return;
    unwind_sub_children(win, s.child_windows_size);
    win->DC.CursorPos = s.cursor_pos;
    win->DC.CursorPosPrevLine = s.cursor_pos_prev_line;
    win->DC.CursorMaxPos = s.cursor_max_pos;
    win->DC.IdealMaxPos = s.ideal_max_pos;
    win->DC.CurrLineSize = s.curr_line_size;
    win->DC.PrevLineSize = s.prev_line_size;
    win->DC.CurrLineTextBaseOffset = s.curr_line_text_base_offset;
    win->DC.PrevLineTextBaseOffset = s.prev_line_text_base_offset;
    win->DC.Indent = s.indent;
    win->DC.GroupOffset = s.group_offset;
    win->DC.IsSameLine = s.is_same_line;
    win->DC.IsSetPos = s.is_set_pos;
}

using PlotHistoryOwner = std::shared_ptr<UiPlotAppearanceHistory>;

void release_plot_history(ImGuiContext*, ImGuiContextHook* hook) {
    delete static_cast<PlotHistoryOwner*>(hook->UserData);
}

PlotHistoryOwner destination_plot_history(ImGuiContext& destination) {
    for (const ImGuiContextHook& hook : destination.Hooks)
        if (hook.Callback == release_plot_history)
            return *static_cast<PlotHistoryOwner*>(hook.UserData);

    auto* owner = new PlotHistoryOwner(std::make_shared<UiPlotAppearanceHistory>());
    ImGuiContextHook hook;
    hook.Type = ImGuiContextHookType_Shutdown;
    hook.Callback = release_plot_history;
    hook.UserData = owner;
    ImGui::AddContextHook(&destination, &hook);
    return *owner;
}

#ifdef __EMSCRIPTEN__
bool audio_actions_match_clips(const UiAudioInfo& before,
                               const UiAudioInfo& now,
                               const std::vector<UiAudioAction>& actions) {
    if (actions.empty()) return true;
    if (!before.enabled || !now.enabled) return false;

    // A play action selects the clip for any pause or seek that follows.
    std::string_view active = now.active_source;
    for (const auto& action : actions) {
        if (action.kind == UiAudioAction::Kind::play) {
            active = action.source;
        } else if (active != action.source) {
            return false;
        }

        if (action.source.empty()) continue;
        const auto previous = before.clips.find(action.source);
        const auto current = now.clips.find(action.source);
        if (previous == before.clips.end() || current == now.clips.end()) return false;
        const auto& a = previous->second;
        const auto& b = current->second;
        if (a.key != b.key || a.sample_rate != b.sample_rate ||
            a.channels != b.channels || a.frames != b.frames) return false;
    }
    return true;
}
#endif

} // namespace

struct UiPanelHost::Impl {
    struct PanelFrame;
    std::optional<PieceContext> context{std::in_place};
    UiPieceInput input;
    std::unique_ptr<UiVm> vm;
#ifndef __EMSCRIPTEN__
    std::unique_ptr<UiLivePanel> live;
#else
    struct Browser {
        bool load = false;
        bool stopped = false;
        std::unique_ptr<PanelFrame> paused;
        UiAudioInfo pending_audio;
        double started_ms = 0;
        double previous_tick = -1;
        double cadence_ms = caliper_ui::limits::kQualityFrameMs;
        ImRect button;
        int control_frame = -1;

        double deadline();
        bool pressed() const;
        void control(ImVec2 min, ImVec2 max, const UiLookColors& look, UiPanelDrawOutput& out,
                     std::optional<float> close_left = {});
    };
    std::unique_ptr<Browser> browser;
    void discard_browser_work();
#endif
    UiImageTexturePool image_pool;
    UiPieceReplay last_good_frame;
    UiPieceReplay pending_frame;
    std::shared_ptr<UiFrameInput> shown_input;
    std::shared_ptr<UiFrameInput> pending_input;
    std::shared_ptr<const UiSceneProvider::SourceSnapshot> shown_scene_sources;
    std::shared_ptr<const UiSceneProvider::SourceSnapshot> pending_scene_sources;
    UiPanelDrawOutput pending_output;
    // Display snapshot at the script frame of a pending upload, its read
    // dependencies, and any staged scan state.
    nlohmann::json pending_states;
    std::map<std::string, double> pending_params;
    std::map<std::string, UiKeySpaceSnapshot> pending_key_spaces;
    nlohmann::json pending_selections;
    std::string pending_run;
    std::optional<std::int64_t> pending_cursor_step;
    std::set<std::string> pending_state_reads;
    std::set<std::string> pending_param_reads;
    std::set<std::string> pending_key_space_reads;
    std::set<std::string> pending_mutated_mask_spaces;
    std::map<std::string, std::shared_ptr<const void>> pending_mask_captures;
    UiStagedScan pending_staged_scan;
    UiStagedScan active_scan;

    void clear_pending_upload() {
#ifdef __EMSCRIPTEN__
        if (browser) browser->pending_audio = {};
#endif
        pending_states = nullptr;
        pending_params.clear();
        pending_key_spaces.clear();
        pending_selections = nullptr;
        pending_run.clear();
        pending_cursor_step.reset();
        pending_state_reads.clear();
        pending_param_reads.clear();
        pending_key_space_reads.clear();
        pending_mutated_mask_spaces.clear();
        pending_mask_captures.clear();
        pending_staged_scan.clear();
    }
    std::int64_t upload_start = 0;
    std::function<bool()> uploads_done;
    std::optional<std::int64_t> shown_step;
    std::uint64_t shown_revision = 0;
    std::uint64_t pending_revision = 0;
    bool holding_last_good_frame = false;
    nlohmann::json scan_writes = nlohmann::json::object();
    std::string program_id;
    std::string piece_hash;
    std::string source;
    UiFrameLimits limits;
    UiSceneProvider* scene_provider = nullptr;
    bool has_piece = false;
    bool refused = false;
    UiDiagnostic refusal;
    std::optional<UiForeignReviewInfo> foreign_review;
    std::uint64_t frames = 0;
};

// The backend borrows the look, widgets and input for the entire private
// frame. Keep the recovery marks with their windows until Render or rollback.
struct UiPanelHost::Impl::PanelFrame {
    std::optional<UiFrameInput> input;
    std::function<void(std::string_view)> source_read;
    std::vector<caliper::BoundSource> bound_sources;
    std::optional<caliper::SourceGate> waiting_gate;
    bool has_external_sources = false;
    bool retainable = true;
    std::map<std::string, UiRawSource> retained_sources;
    UiLookColors piece_look;
    ImFont* table_font = nullptr;
    PlotHistoryOwner plot_history;
    ImGuiID body_id = 0;
    ImVec2 content_min, content_max;
    int control_colors_pushed = 0;
    int control_vars_pushed = 0;
    bool control_font_pushed = false;
    ImGuiWindow* child_win = nullptr;
    DrawListMark child_dl_mark;
    SavedWindowLayout saved_layout;
    caliper_host::UiCheckpoint inner_cp;
    ImVector<ImGuiPopupData> open_popups;
    int tooltip_count = 0;
    ImGuiWindow* previous_tooltip = nullptr;
    ImGuiWindow* nav_window = nullptr;
    static constexpr ImGuiWindowFlags overlay_flags = ImGuiWindowFlags_Popup | ImGuiWindowFlags_Tooltip;
    struct OverlayState {
        ImGuiWindow* window;
        int last_frame_active;
        ImS8 hidden_skip;
        ImS8 hidden_measure;
        ImS8 hidden_render;
        bool hidden;
    };
    ImVector<OverlayState> overlays;
    std::vector<UiWidgetRect> widgets;
    std::map<std::string, UiGuardEntry> attempt_usage;
    std::unique_ptr<ImGuiUiBackend> backend;
#ifdef __EMSCRIPTEN__
    int render_frame = UiPieceRenderOwner::frame();
    double active_ms = 0;
    bool scene_open = false;
    bool retried = false;
    std::uint64_t dismissal = 0;
    nlohmann::json display_states;

    void retain_raw_sources() {
        auto resolve = [&](const std::string& slot) {
            UiRawSource raw;
            if (!input->raw_sources.count(slot) && input->source_resolver(slot, &raw))
                input->raw_sources.emplace(slot, std::move(raw));
        };
        if (input->source_resolver) {
            for (const auto& source : bound_sources) resolve(source.slot);
            for (const auto& entry : input->slot_to_source) resolve(entry.first);
            for (const auto& entry : input->resources) resolve(entry.first);
            input->source_resolver = {};
        }
        source_read = {};
        for (auto& [slot, raw] : input->raw_sources) {
            if (raw.owner) continue;
            if (raw.table_rows) {
                auto rows = std::make_shared<nlohmann::json>(*raw.table_rows);
                raw.table_rows = rows.get();
                raw.owner = std::move(rows);
            } else if (raw.data) {
                auto bytes = std::make_shared<std::vector<std::uint8_t>>(raw.data, raw.data + raw.byte_len);
                raw.data = bytes->data();
                raw.owner = std::move(bytes);
            }
        }
    }

    void select(PieceContext& context) {
        context.select();
        if (scene_open)
            caliper_host::UiCheckpoint::set_active_scene(true, &ImGuiUiBackend::abort_from_checkpoint, backend.get());
    }
#endif

    void begin(Impl& host, const UiPieceContextScope& parent, const ImGuiViewport& viewport,
               const ImRect& body_clip, const UiLookColors& look, ImVec2 size, bool stock_plot_selection) {
        auto& context = *host.context;
        auto& router = host.input;
        host.image_pool.begin_frame();
        if (host.scene_provider) {
            host.scene_provider->begin_panel_frame();
            if (waiting_gate) host.scene_provider->use_source_snapshot(host.shown_scene_sources);
        }
        piece_look = look;
        piece_look.ui_font = context.fonts.remap(look.ui_font);
        piece_look.mono_font = context.fonts.remap(look.mono_font);
        table_font = context.fonts.remap(sternbild::fonts().ui);
        router.begin(*parent.imgui, *context.imgui);
        if (stock_plot_selection) {
            // The router has observed the current clipped body and collected this frame's input.
            auto& display = *parent.imgui;
            const auto& io = display.IO;
            const bool popup_press = UiPieceInput::popup_owns_pointer(display);
            const bool owns_left = !popup_press && router.owns_body_button(display, ImGuiMouseButton_Left);
            const bool hovered = !popup_press && router.body_hovered(display);
            const bool clicked = owns_left && io.MouseClicked[ImGuiMouseButton_Left];
            // Stock selection disables ImPlot input and owns its left drag explicitly.
            if (io.KeyShift && hovered && clicked)
                router.capture_body_button(display, ImGuiMouseButton_Left);
            auto& props = input->props;
            props["shift_down"] = io.KeyShift;
            props["hover_content"] = hovered;
            props["mouse_left_clicked"] = clicked;
            props["mouse_left_down"] = owns_left && io.MouseDown[ImGuiMouseButton_Left];
        }
        context.imgui->IO.DisplaySize = viewport.Size;
        if (viewport.FramebufferScale.x > 0.0f && viewport.FramebufferScale.y > 0.0f)
            context.imgui->IO.DisplayFramebufferScale = viewport.FramebufferScale;
        plot_history = destination_plot_history(*parent.imgui);
        context.select();
        context.bind_plot_history(plot_history, body_id);
        ImGui::NewFrame();

        ImGui::SetNextWindowPos(viewport.Pos);
        ImGui::SetNextWindowSize(viewport.Size);
        ImGui::Begin("##ui_piece_surface", nullptr,
            ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_NoSavedSettings | ImGuiWindowFlags_NoMove |
            ImGuiWindowFlags_NoBackground | ImGuiWindowFlags_NoBringToFrontOnFocus |
            ImGuiWindowFlags_NoFocusOnAppearing | ImGuiWindowFlags_NoScrollWithMouse |
            ImGuiWindowFlags_NoScrollbar | ImGuiWindowFlags_NoMouseInputs);
        ImGui::PushClipRect(body_clip.Min, body_clip.Max, true);
        ImGui::SetCursorScreenPos(content_min);
        if (input->control_chrome) {
            if (piece_look.ui_font) {
                const float sz = piece_look.ui_size > 0.0f ? piece_look.ui_size : ImGui::GetFontSize();
                ImGui::PushFont(piece_look.ui_font, sz);
                control_font_pushed = true;
            }
            auto push_col = [&](ImGuiCol idx, ImU32 fallback, ImU32 custom) {
                ImGui::PushStyleColor(idx, custom ? custom : fallback);
                ++control_colors_pushed;
            };
            push_col(ImGuiCol_Text, sternbild::col::parchment, piece_look.text);
            push_col(ImGuiCol_TextDisabled, sternbild::col::faint, piece_look.faint);
            push_col(ImGuiCol_FrameBg, sternbild::col::plate, piece_look.plate);
            push_col(ImGuiCol_FrameBgHovered, sternbild::col::plate_hover, piece_look.plate_hover);
            push_col(ImGuiCol_FrameBgActive, sternbild::col::plate_hover, piece_look.plate_hover);
            push_col(ImGuiCol_SliderGrab, sternbild::col::bronze, piece_look.accent);
            push_col(ImGuiCol_SliderGrabActive, sternbild::col::parchment, piece_look.line);
            push_col(ImGuiCol_Button, sternbild::col::plate, piece_look.plate);
            push_col(ImGuiCol_ButtonHovered, sternbild::col::plate_hover, piece_look.plate_hover);
            push_col(ImGuiCol_ButtonActive, sternbild::col::rule, piece_look.rule);
            push_col(ImGuiCol_Border, sternbild::col::rule_faint, piece_look.rule_faint);
            ImGui::PushStyleVar(ImGuiStyleVar_FrameBorderSize, 1.0f);
            ++control_vars_pushed;
        }

        ImGui::PushID(host.program_id.c_str());
        begin_piece_body(size, input->flush_padding, false);
        child_win = ImGui::GetCurrentWindow();
        router.prepare_body(*context.imgui, *child_win);
        child_dl_mark = mark_draw_list(child_win->DrawList);
        saved_layout = save_window_layout(child_win);
        inner_cp = caliper_host::UiCheckpoint::store();
        auto& piece_context = *context.imgui;
        open_popups = piece_context.OpenPopupStack;
        tooltip_count = piece_context.TooltipOverrideCount;
        previous_tooltip = piece_context.TooltipPreviousWindow;
        nav_window = piece_context.NavWindow;
        for (auto* window : piece_context.Windows) {
            if (window->Flags & overlay_flags) {
                overlays.push_back({window, window->LastFrameActive, window->HiddenFramesCanSkipItems,
                                    window->HiddenFramesCannotSkipItems, window->HiddenFramesForRenderOnly,
                                    window->Hidden});
            }
        }
    }

    void make_backend(Impl& host) {
        backend = std::make_unique<ImGuiUiBackend>(
            piece_look,
            content_min,
            content_max,
            widgets,
            input->panel_id,
            host.scene_provider,
            &host.image_pool,
            /*include_overlays=*/true);
        backend->defer_key_mask_commit = true;
        backend->set_control_chrome(input->control_chrome);
        backend->set_plot_appearance_history(*plot_history, body_id);
        if (input->plot_overlay_hook)
            backend->set_plot_overlay_hook(&input->plot_overlay_hook);
        if (input->scene_delegate_hook)
            backend->set_scene_delegate_hook(&input->scene_delegate_hook);
        backend->plot3d_store = &host.context->plots3d;
        backend->set_table_font(table_font ? table_font : ImGui::GetFont());
        if (host.scene_provider) {
            const auto heap = host.vm->current_memory_bytes() + host.scene_provider->key_mask_memory();
            const auto limit = host.limits.max_memory_bytes;
            host.scene_provider->set_source_texture_budget(limit - std::min<std::uint64_t>(heap, limit));
        }
        // A retry gets a new backend. A resumed draw keeps its original vertex spans.
        backend->body_capture.start(*child_win);
    }

    void unwind(bool keep_popup_dismissal = false) {
        auto& piece_context = *child_win->Ctx;
        const auto& current_popups = piece_context.OpenPopupStack;
        const bool popup_closed = keep_popup_dismissal && !open_popups.empty() &&
            (current_popups.empty() || current_popups.front().PopupId != open_popups.front().PopupId ||
             current_popups.front().OpenFrameCount != open_popups.front().OpenFrameCount);
        backend->scene_abort();
        backend->canvas_unwind();
        backend->plot_finish();
        inner_cp.recover();
        restore_draw_list(child_dl_mark);
        // The private frame starts with no active overlay windows. Tooltips
        // are independent windows and do not appear in OpenPopupStack.
        for (auto* window : piece_context.Windows) {
            if (!window->Active || !(window->Flags & overlay_flags))
                continue;
            unwind_sub_children(window, 0);
            clear_draw_list_output(window->DrawList);
            window->Active = false;
            window->WriteAccessed = false;
            window->LastFrameActive = -1;
            window->BeginCount = 0;
        }
        restore_window_layout(child_win, saved_layout);
        for (const auto& overlay : overlays) {
            auto& window = *overlay.window;
            window.LastFrameActive = overlay.last_frame_active;
            window.HiddenFramesCanSkipItems = overlay.hidden_skip;
            window.HiddenFramesCannotSkipItems = overlay.hidden_measure;
            window.HiddenFramesForRenderOnly = overlay.hidden_render;
            window.Hidden = overlay.hidden;
        }
        piece_context.OpenPopupStack = open_popups;
        piece_context.TooltipOverrideCount = tooltip_count;
        piece_context.TooltipPreviousWindow = previous_tooltip;
        if (piece_context.NavWindow && !piece_context.NavWindow->Active && piece_context.NavWindow != nav_window)
            ImGui::FocusWindow(nav_window);
        if (popup_closed)
            UiPieceInput::close_popups(piece_context);
        widgets.clear();
    }

    bool finish(ImGuiContext* destination, UiPieceReplay* frame = nullptr) {
        UiPieceBody content;
        if (frame) {
            backend->body_capture.pause();
            content = std::move(backend->body_capture);
            backend.reset();
        }
        if (child_win->DC.IsSetPos) {
            ImGui::SetCursorScreenPos(content_min);
            ImGui::Dummy(ImVec2(0.0f, 0.0f));
        }
        ImGui::EndChild();
        ImGui::PopStyleVar(2);
        ImGui::PopID();
        if (control_vars_pushed > 0)
            ImGui::PopStyleVar(control_vars_pushed);
        if (control_colors_pushed > 0)
            ImGui::PopStyleColor(control_colors_pushed);
        if (control_font_pushed)
            ImGui::PopFont();
        ImGui::PopClipRect();
        ImGui::End();
        if (frame) {
            ImGui::Render();
            frame->capture(child_win, content_min, destination);
            return frame->cacheable() && content.visible(*ImGui::GetDrawData());
        }
        ImGui::EndFrame();
        return false;
    }
};

#ifdef __EMSCRIPTEN__
double UiPanelHost::Impl::Browser::deadline() {
    // Emscripten dispatches this tick from requestAnimationFrame. The document
    // timeline shares its timestamp, even when an earlier callback ran late.
    const double tick = EM_ASM_DOUBLE({
        var stamp = document.timeline && document.timeline.currentTime;
        return typeof stamp === "number" ? stamp : performance.now();
    });
    // A missed refresh must not inflate the next slice, especially on return
    // from a hidden tab. Start with the existing frame reference.
    if (previous_tick >= 0 && tick > previous_tick)
        cadence_ms = std::min(cadence_ms, tick - previous_tick);
    previous_tick = tick;
    return tick + cadence_ms;
}

bool UiPanelHost::Impl::Browser::pressed() const {
    const auto& io = ImGui::GetIO();
    if (control_frame < 0 || ImGui::GetFrameCount() != control_frame + 1 ||
        !io.MouseClicked[ImGuiMouseButton_Left] || !button.Contains(io.MousePos)) return false;
    const auto* hovered = ImGui::GetCurrentContext()->HoveredWindow;
    if (hovered && (hovered->RootWindow->Flags & ImGuiWindowFlags_Popup)) return false;
    UiPieceInput::claim_control(*ImGui::GetCurrentContext());
    return true;
}

void UiPanelHost::Impl::Browser::control(ImVec2 min, ImVec2 max, const UiLookColors& look, UiPanelDrawOutput& out,
                                         std::optional<float> close_left) {
    out.running = out.held_mark = !stopped;
    out.stopped = stopped;
    if (!stopped) out.elapsed_ms = emscripten_get_now() - started_ms;
    auto* list = UiPieceReplay::control_draw_list();
    const char* action = stopped ? "Restart" : "Stop";
    char status[80];
    if (stopped) std::snprintf(status, sizeof(status), "Stopped");
    else std::snprintf(status, sizeof(status), "Held  %.0f ms", out.elapsed_ms);
    const auto& style = ImGui::GetStyle();
    const float pad = style.FramePadding.x;
    const float height = ImGui::GetFrameHeight();
    const float width = ImGui::CalcTextSize(action).x + 2 * pad;
    if (close_left) {
        const float right = std::min(max.x, *close_left);
        if (right - min.x >= width + pad) {
            max.x = right;
            out.browser_close_reserved = true;
        }
    }
    const float left = std::max(min.x, max.x - width - pad);
    const float top = min.y + std::max(0.f, (std::min(max.y - min.y, height + 2 * pad) - height) / 2);
    button = ImRect(left, top, std::min(max.x, left + width), top + height);
    control_frame = ImGui::GetFrameCount();
    const float label = left - 2 * pad - ImGui::CalcTextSize(status).x;
    list->AddRectFilled({std::max(min.x, label - pad), top}, button.Max, look.plate | IM_COL32_A_MASK);
    if (label >= min.x) list->AddText({label, top + style.FramePadding.y}, look.text, status);
    list->AddRectFilled(button.Min, button.Max, look.accent, style.FrameRounding);
    list->AddText({left + pad, top + style.FramePadding.y}, look.deep, action);
    out.widgets.push_back({"button", action, {left, top, button.GetWidth(), height}});
}

void UiPanelHost::Impl::discard_browser_work() {
    if (!browser) return;
    input.reset();
    if (auto frame = std::move(browser->paused)) {
        UiPieceContextScope parent;
        UiPieceRenderOwner owner(parent.imgui, frame->render_frame);
        caliper_host::UiCheckpoint::SceneScope scene;
        frame->select(*context);
        frame->backend->set_key_space_view(nullptr);
        frame->backend->finish_key_mask_frame(false);
        frame->unwind();
        frame->backend.reset();
        frame->finish(parent.imgui);
        parent.restore();
        image_pool.end_frame(true, false);
    }
    vm.reset();
    context.emplace();
    last_good_frame.dismiss_overlays();
    shown_input.reset();
    shown_scene_sources.reset();
    pending_frame.clear();
    clear_pending_upload();
    image_pool.discard_pending();
    pending_input.reset();
    pending_scene_sources.reset();
    pending_output = {};
    uploads_done = {};
    scan_writes = nlohmann::json::object();
    active_scan.clear();
    holding_last_good_frame = false;
    if (scene_provider) scene_provider->retire_piece();
    browser->control_frame = -1;
    browser->load = false;
    browser->stopped = false;
}
#endif

void UiPieceContextScope::select(const UiPanelHost& host) const {
    host.impl_->context->select();
}

void UiPieceContextScope::restore() const {
    ImGui::SetCurrentContext(imgui);
    ImPlot::SetCurrentContext(implot);
    ImPlot3D::SetCurrentContext(implot3d);
}

UiPanelHost::UiPanelHost(Mode mode) : impl_(std::make_unique<Impl>()) {
#ifndef __EMSCRIPTEN__
    if (mode == Mode::Live) {
        impl_->live = std::make_unique<UiLivePanel>(impl_->input);
        return;
    }
#else
    if (mode == Mode::Live) impl_->browser = std::make_unique<Impl::Browser>();
#endif
    impl_->vm = std::make_unique<UiVm>();
}
UiPanelHost::~UiPanelHost() {
#ifdef __EMSCRIPTEN__
    impl_->discard_browser_work();
#endif
}

void UiPanelHost::set_scene_provider(UiSceneProvider* provider) {
    if (impl_->scene_provider != provider) {
#ifndef __EMSCRIPTEN__
        if (impl_->live) {
            const bool replace = impl_->scene_provider && impl_->has_piece && !impl_->live->stopped;
            impl_->live->set_provider(provider);
            if (replace) impl_->live->load(impl_->program_id, impl_->source, impl_->limits);
        } else
#endif
        {
            impl_->pending_frame.clear();
            impl_->clear_pending_upload();
            impl_->image_pool.discard_pending();
            impl_->pending_input.reset();
            impl_->pending_scene_sources.reset();
            impl_->pending_output = {};
            impl_->uploads_done = {};
        }
    }
    impl_->scene_provider = provider;
}

void UiPanelHost::set_piece(
    std::string program_id,
    std::string piece_hash,
    std::string source,
    const UiFrameLimits& lim) {
    if (impl_->has_piece && !impl_->refused && !impl_->foreign_review.has_value() &&
        impl_->program_id == program_id &&
        impl_->piece_hash == piece_hash &&
        impl_->source == source &&
        limits_equal(impl_->limits, lim)) {
        return;
    }

#ifdef __EMSCRIPTEN__
    if (impl_->browser) {
        impl_->discard_browser_work();
        impl_->vm = std::make_unique<UiVm>();
        impl_->browser->load = true;
    }
#endif
    impl_->program_id = std::move(program_id);
    impl_->piece_hash = std::move(piece_hash);
    impl_->source = std::move(source);
    impl_->limits = lim;
    impl_->has_piece = true;
    impl_->refused = false;
    impl_->refusal = UiDiagnostic{};
    impl_->foreign_review.reset();
    impl_->frames = 0;
    impl_->input.reset();
    impl_->last_good_frame.clear();
    impl_->pending_frame.clear();
    impl_->clear_pending_upload();
    impl_->active_scan.clear();
    impl_->shown_input.reset();
    impl_->shown_scene_sources.reset();
    impl_->pending_input.reset();
    impl_->pending_scene_sources.reset();
    impl_->uploads_done = {};
    impl_->shown_step.reset();
    impl_->image_pool.unpin_all();
    impl_->holding_last_good_frame = false;
    impl_->scan_writes.clear();
#ifndef __EMSCRIPTEN__
    if (impl_->live) {
        impl_->live->load(impl_->program_id, impl_->source, impl_->limits);
        return;
    }
#else
    if (impl_->browser) return;
#endif
    impl_->vm->load(impl_->source, impl_->limits, impl_->program_id);
}

void UiPanelHost::set_refused(std::string program_id, UiDiagnostic refusal) {
#ifndef __EMSCRIPTEN__
    if (impl_->live) impl_->live->clear();
#else
    if (impl_->browser) {
        impl_->discard_browser_work();
        impl_->vm = std::make_unique<UiVm>();
    }
#endif
    impl_->program_id = std::move(program_id);
    impl_->has_piece = false;
    impl_->refused = true;
    impl_->foreign_review.reset();
    impl_->input.reset();
    impl_->last_good_frame.clear();
    impl_->pending_frame.clear();
    impl_->clear_pending_upload();
    impl_->active_scan.clear();
    impl_->shown_input.reset();
    impl_->shown_scene_sources.reset();
    impl_->pending_input.reset();
    impl_->pending_scene_sources.reset();
    impl_->uploads_done = {};
    impl_->shown_step.reset();
    impl_->image_pool.unpin_all();
    impl_->holding_last_good_frame = false;
    impl_->scan_writes.clear();
    impl_->refusal = std::move(refusal);
    if (impl_->refusal.code.empty())
        impl_->refusal.code = caliper_codes::kProgramUiError;
}

void UiPanelHost::set_foreign_review(UiForeignReviewInfo info) {
#ifndef __EMSCRIPTEN__
    if (impl_->live) impl_->live->clear();
#else
    if (impl_->browser) {
        impl_->discard_browser_work();
        impl_->vm = std::make_unique<UiVm>();
    }
#endif
    impl_->program_id = info.program_id;
    impl_->has_piece = false;
    impl_->refused = true;
    impl_->input.reset();
    impl_->last_good_frame.clear();
    impl_->pending_frame.clear();
    impl_->clear_pending_upload();
    impl_->active_scan.clear();
    impl_->shown_input.reset();
    impl_->shown_scene_sources.reset();
    impl_->pending_input.reset();
    impl_->pending_scene_sources.reset();
    impl_->uploads_done = {};
    impl_->shown_step.reset();
    impl_->image_pool.unpin_all();
    impl_->holding_last_good_frame = false;
    impl_->scan_writes.clear();
    impl_->refusal = UiDiagnostic{};
    impl_->refusal.code = caliper_codes::kProgramNeedsReview;
    impl_->refusal.message = info.piece_pin.empty()
        ? std::string("Foreign UI piece requires review before execution.")
        : ("Foreign piece " + info.piece_pin + " requires review before execution.");
    impl_->foreign_review = std::move(info);
}

#ifndef __EMSCRIPTEN__
bool UiPanelHost::has_ready_live_frame() const {
    return impl_->live && impl_->has_piece && !impl_->refused && !impl_->foreign_review.has_value() &&
        impl_->live->ready_to_publish();
}

bool UiPanelHost::kick_live(
    ImVec2 content_min,
    ImVec2 content_max,
    const UiFrameInput& input,
    const UiLookColors& look) {
    if (!impl_->live || !impl_->has_piece || impl_->refused || impl_->foreign_review.has_value())
        return false;
    return impl_->live->kick(content_min, content_max, input, look);
}
#endif

UiPanelDrawOutput UiPanelHost::draw(
    ImVec2 content_min,
    ImVec2 content_max,
    const UiFrameInput& input,
    const UiLookColors& look,
    bool stock_plot_selection,
    UiLiveFrameBudget* display_budget) {
    (void)display_budget;
    UiPanelDrawOutput out;
    out.frames = impl_->frames;

#ifdef __EMSCRIPTEN__
    auto* browser = impl_->browser.get();
    const bool viewer = browser && input.viewer_only;
    if (browser && (content_max.x <= content_min.x || content_max.y <= content_min.y)) {
        // A hidden canvas has no display frame. Keep the private frame open,
        // but retire its input and prevent a late popup from reopening.
        impl_->input.release();
        impl_->last_good_frame.dismiss_overlays();
        impl_->pending_frame.dismiss_overlays();
        browser->control_frame = -1;
        return out;
    }
#else
    constexpr bool viewer = false;
#endif
    if (impl_->foreign_review.has_value()) {
        const bool clicked = draw_ui_foreign_review_card(
            content_min, content_max, *impl_->foreign_review, look, &out.widgets);
        out.error = impl_->refusal;
        out.error_card = true;
        out.foreign_approved = clicked;
        return out;
    }

    if (impl_->refused) {
        draw_ui_error_card(content_min, content_max, impl_->refusal, look);
        out.error = impl_->refusal;
        out.error_card = true;
        return out;
    }

#ifndef __EMSCRIPTEN__
    if (impl_->live) {
        control_press();
        out = impl_->live->draw(content_min, content_max, input, look, display_budget);
        impl_->frames = out.frames;
        return out;
    }
#else
    if (browser && impl_->has_piece) {
        control_press();
        const double deadline = browser->deadline();
        const double late_slice = input.browser_panels > 0 ? browser->cadence_ms / double(input.browser_panels) : 0;
        impl_->vm->slice_until(deadline, late_slice);
        if (!impl_->vm->suspended()) browser->started_ms = emscripten_get_now();
        if (browser->load) {
            browser->load = false;
            impl_->vm->load(impl_->source, impl_->limits, impl_->program_id);
        } else if (!impl_->vm->ready() && impl_->vm->suspended()) {
            impl_->vm->resume_module();
        }
    }
#endif
    const bool ready = impl_->vm->ready();
#ifdef __EMSCRIPTEN__
    const bool waiting = browser && (browser->stopped || (!ready && impl_->vm->suspended()));
#else
    constexpr bool waiting = false;
#endif
    if (!ready && !waiting) {
        UiDiagnostic diag = impl_->vm->diagnostic();
        if (diag.ok()) {
            diag.code = caliper_codes::kProgramUiError;
            diag.message = "UI piece is not loaded.";
        }
        draw_ui_error_card(content_min, content_max, diag, look);
        out.error = std::move(diag);
        out.error_card = true;
        out.memory_bytes = impl_->vm->current_memory_bytes();
        return out;
    }

    const ImVec2 size(
        std::max(1.0f, content_max.x - content_min.x),
        std::max(1.0f, content_max.y - content_min.y));

    const auto draw_t0 = caliper_ui::UiClock::now();
    ImGui::SetCursorScreenPos(content_min);

    UiPieceContextScope parent;
#ifdef __EMSCRIPTEN__
    UiPieceRenderOwner render_owner(parent.imgui, browser && browser->paused ? browser->paused->render_frame : -1);
#else
    UiPieceRenderOwner render_owner(parent.imgui);
#endif
    impl_->image_pool.prepare(parent.imgui);
    if (impl_->last_good_frame.valid() && !impl_->last_good_frame.belongs_to(parent.imgui)) {
        impl_->last_good_frame.clear();
        impl_->image_pool.unpin_all();
        impl_->shown_input.reset();
        impl_->shown_scene_sources.reset();
        impl_->shown_step.reset();
        impl_->holding_last_good_frame = false;
    }
    const ImGuiViewport& viewport = *ImGui::GetWindowViewport();
    const ImRect surface_clip(viewport.Pos, ImVec2(viewport.Pos.x + viewport.Size.x,
                                                  viewport.Pos.y + viewport.Size.y));
    ImGui::PushID(impl_->program_id.c_str());
    begin_piece_body(size, input.flush_padding, true);
    ImGuiWindow* const host_child = ImGui::GetCurrentWindow();
    ImDrawList* const host_dl = host_child->DrawList;
    const ImRect body_clip = host_child->OuterRectClipped;
#ifdef __EMSCRIPTEN__
    if (!browser || !browser->stopped)
#endif
        impl_->input.observe(*parent.imgui, *host_child, content_min);

    auto finish_child_scope = [&] {
        ImGui::EndChild();
        ImGui::PopStyleVar(2);
        ImGui::PopID();
    };
    auto project_popup = [&](UiPieceReplay& frame, std::vector<UiPieceInput::HitRect>& popup_rects) {
        if (!frame.belongs_to(parent.imgui))
            return UiPiecePopup::None;
        std::vector<UiPieceOverlay> overlays;
        UiPiecePopup popup;
#ifdef __EMSCRIPTEN__
        if (browser && (impl_->vm->suspended() || !impl_->context->imgui)) {
            popup = frame.recorded_popup(content_min, surface_clip, overlays);
        } else
#endif
        {
            auto& piece = *impl_->context->imgui;
            popup = frame.project_popup(piece, content_min, surface_clip, overlays);
            if (popup == UiPiecePopup::Clipped) {
                UiPieceInput::close_popups(piece);
                frame.dismiss_popups();
            }
        }
        for (const auto& overlay : overlays)
            popup_rects.push_back({overlay.rect.Min, overlay.rect.Max});
        return popup;
    };
    auto present = [&](UiPieceReplay& frame, bool publish_input = false) {
        std::vector<UiPieceInput::HitRect> popup_rects;
        const auto popup = project_popup(frame, popup_rects);
        if (!frame.replay(host_child, content_min, body_clip, surface_clip)) {
            impl_->input.release();
            return false;
        }
        impl_->input.accept_hits(popup_rects, popup);
        if (publish_input)
            impl_->input.finish(*parent.imgui, *impl_->context->imgui);
        return true;
    };

#ifdef __EMSCRIPTEN__
    if (browser && !browser->stopped) {
        std::vector<UiPieceInput::HitRect> hits;
        const auto popup = project_popup(impl_->last_good_frame, hits);
        impl_->input.update_popup_hits(hits, popup);
        const auto before = impl_->input.dismissal();
        const bool hidden = host_child->Hidden || body_clip.GetWidth() <= 0 || body_clip.GetHeight() <= 0;
        impl_->input.collect_live(*parent.imgui, hidden || popup == UiPiecePopup::Clipped);
        if (before != impl_->input.dismissal()) {
            impl_->last_good_frame.dismiss_overlays();
            impl_->pending_frame.dismiss_overlays();
        }
    }
    auto present_browser_hold = [&] {
        out.shown_step = impl_->shown_step;
        if (impl_->last_good_frame.valid()) {
            out.kept_last_good_frame = browser->stopped
                ? impl_->last_good_frame.replay(host_child, content_min, body_clip, surface_clip)
                : present(impl_->last_good_frame);
        }
        finish_child_scope();
        if (!input.held_mark_in_chrome) {
            browser->control(content_min, content_max, look, out);
            return;
        }
        auto bounds = body_clip;
        std::optional<float> close_left;
        const auto& panel = *ImGui::GetCurrentWindow();
        if (content_min.y - panel.Pos.y >= ImGui::GetFrameHeight()) {
            ImRect strip(panel.Pos, ImVec2(panel.Pos.x + panel.Size.x, content_min.y));
            // Close occupies a square at the right edge of the unclipped title strip.
            const float close_x = strip.Max.x - strip.GetHeight();
            strip.ClipWith(panel.OuterRectClipped);
            if (strip.GetHeight() >= ImGui::GetFrameHeight()) {
                bounds = strip;
                close_left = close_x;
            }
        }
        if (!host_child->Hidden && bounds.GetWidth() > 0.0f && bounds.GetHeight() > 0.0f)
            browser->control(bounds.Min, bounds.Max, look, out, close_left);
        else {
            browser->control_frame = -1;
            out.running = out.held_mark = !browser->stopped;
            out.stopped = browser->stopped;
        }
    };
    if (waiting) {
        present_browser_hold();
        return out;
    }
    const bool resuming = browser && browser->paused;
    auto work = resuming ? std::move(browser->paused) : std::make_unique<Impl::PanelFrame>();
    auto& frame = *work;
#else
    constexpr bool resuming = false;
    Impl::PanelFrame frame;
#endif
    const auto current_snapshot = make_dispatch_snapshot(input);
    const auto held_step = resuming ? ui_cursor_step(*frame.input) : current_snapshot.cursor_step;
    const auto after_cursor = [&](std::optional<std::int64_t> step) {
        return current_snapshot.cursor_step && step && *step > *current_snapshot.cursor_step;
    };
    auto& bound_sources = frame.bound_sources;
    if (!resuming) bound_sources = input.bound_sources;
    auto& has_external_sources = frame.has_external_sources;
    if (!resuming && impl_->scene_provider) {
        auto sources = impl_->scene_provider->panel_sources(input.panel_id);
        if (impl_->shown_scene_sources) {
            const auto borrowed = impl_->scene_provider->current_sources(impl_->shown_scene_sources);
            sources.insert(sources.end(), borrowed.begin(), borrowed.end());
        }
        has_external_sources = !sources.empty();
        bound_sources.insert(bound_sources.end(), sources.begin(), sources.end());
    }
    auto check_sources = [&] {
        caliper_load::Span span{"gate.decision", input.panel_id};
        return caliper::source_gate(bound_sources, held_step);
    };
    out.source_gate = check_sources();
    out.shown_step = impl_->shown_step;
    // A retained frame of another step is marked from its first held frame when a placed cursor asks
    // for another step. While a live run is followed the frame stays unmarked: a newer step that is
    // still arriving is the normal flow, and sources of mixed cadence would toggle a mark per step.
    auto held_on_other_step = [&](const caliper::SourceGate&, std::int64_t shown) {
        return input.snapshot_pending || (current_snapshot.cursor_step && *current_snapshot.cursor_step != shown);
    };
    auto hold_frame = [&](const caliper::LoadStage* scan = nullptr) {
        out.kept_last_good_frame = !out.source_gate.unavailable &&
            present(impl_->last_good_frame);
        out.loading = !out.source_gate.unavailable;
        out.empty_state = out.source_gate.unavailable;
        if (out.source_gate.unavailable) {
            impl_->scan_writes.clear();
            impl_->active_scan.clear();
            impl_->last_good_frame.clear();
            impl_->shown_input.reset();
            impl_->shown_scene_sources.reset();
            impl_->shown_step.reset();
            impl_->input.release();
        }
        out.widgets.clear();
        out.state_writes.clear();
        out.pick_write.reset();
        out.pick_writes.clear();
        out.hover_pick.reset();
        out.hover_writes.clear();
        out.cursor_writes.clear();
        out.audio_actions.clear();
        out.commands.clear();
        out.commands_queued = 0;
        if (out.kept_last_good_frame) {
            ImDrawList* overlay = host_dl;
            const ImVec2 mark_clip_min = body_clip.Min;
            const ImVec2 mark_clip_max = body_clip.Max;
            if (scan) {
                out.held_mark = true;
                out.held_stage = *scan;
                if (overlay) {
                    overlay->PushClipRect(mark_clip_min, mark_clip_max, false);
                    draw_ui_recompute_bar(content_min, content_max, *scan, look, overlay);
                    if (!input.held_mark_in_chrome && impl_->shown_step)
                        draw_ui_held_mark(content_min, content_max, *impl_->shown_step, out.held_stage, look, overlay);
                    overlay->PopClipRect();
                }
            } else if (impl_->shown_step &&
                       (out.held_mark = held_on_other_step(out.source_gate, *impl_->shown_step))) {
                out.held_stage = input.snapshot_pending
                    ? caliper::LoadStage{caliper::LoadStageId::sources, "Receiving sources"}
                    : caliper::source_load_stage(out.source_gate);
                if (!input.held_mark_in_chrome && overlay) {
                    overlay->PushClipRect(mark_clip_min, mark_clip_max, false);
                    draw_ui_held_mark(content_min, content_max, *impl_->shown_step, out.held_stage, look, overlay);
                    overlay->PopClipRect();
                }
            }
        }
        finish_child_scope();
        if (scan || !out.kept_last_good_frame)
            draw_ui_loading_state(content_min, content_max, out.source_gate, look, scan, out.kept_last_good_frame);
        else
            caliper_host::ViewLoading::observe(out.source_gate, true);
    };
    if (input.snapshot_pending && !resuming) {
        out.source_gate = {};
        hold_frame();
        return out;
    }
    // A candidate owns its textures until the uploads complete. No script runs while it waits.
    const bool pending_run_or_cursor_changed =
        current_snapshot.run != impl_->pending_run || current_snapshot.cursor_step != impl_->pending_cursor_step;
    if (impl_->pending_frame.valid() && (!impl_->pending_frame.belongs_to(parent.imgui) ||
        out.source_gate.unavailable || pending_run_or_cursor_changed ||
        after_cursor(impl_->pending_output.source_gate.step) ||
        (out.source_gate.complete() && out.source_gate.step != impl_->pending_output.source_gate.step))) {
        // A destination change, run switch, or cursor move can invalidate an outstanding upload.
        impl_->pending_frame.clear();
        impl_->clear_pending_upload();
        impl_->image_pool.discard_pending();
        impl_->pending_input.reset();
        impl_->pending_scene_sources.reset();
        impl_->pending_output = {};
        impl_->uploads_done = {};
        if (pending_run_or_cursor_changed) {
            impl_->scan_writes.clear();
            impl_->active_scan.clear();
        }
    }
    const bool upload_pending = impl_->pending_frame.valid();
    const bool source_wait = !out.source_gate.complete() &&
        (out.source_gate.unavailable || !impl_->last_good_frame.valid() || !impl_->shown_input ||
         (has_external_sources && !impl_->shown_scene_sources));
    if (!resuming && (upload_pending || source_wait)) {
        // Route dismissal against the visible frame before replay or promotion.
        if (impl_->context->imgui) {
            std::vector<UiPieceInput::HitRect> popup_rects;
            const auto popup = out.source_gate.unavailable || host_child->Hidden
                ? UiPiecePopup::None : project_popup(impl_->last_good_frame, popup_rects);
            impl_->input.update_popup_hits(popup_rects, popup);
            impl_->input.collect_hold(*parent.imgui, *impl_->context->imgui);
        }
#ifdef __EMSCRIPTEN__
        else if (browser) {
            impl_->input.release();
        }
#endif
        if (upload_pending && (!impl_->uploads_done || impl_->uploads_done()) &&
            impl_->image_pool.uploads_ready() &&
            impl_->pending_frame.uploads_ready()) {
            if (caliper_load::file) caliper_load::record("gpu.upload_wait", impl_->program_id, impl_->upload_start, caliper_load::now());
            impl_->image_pool.promote_pending();
            impl_->last_good_frame = std::move(impl_->pending_frame);
            impl_->pending_frame.clear();
            impl_->shown_input = std::move(impl_->pending_input);
            impl_->shown_scene_sources = std::move(impl_->pending_scene_sources);
            out = std::move(impl_->pending_output);
            // Keep display edits made while the frame waited. Compare against
            // pre-overlay display states and keep staged scan writes separate.
            const UiDispatchSnapshot pending_snapshot{
                impl_->pending_states,
                impl_->pending_params,
                impl_->pending_key_spaces,
                impl_->pending_selections,
                impl_->pending_run,
                impl_->pending_cursor_step,
            };
            const auto filter = filter_published_outputs(
                pending_snapshot,
                make_dispatch_snapshot(input),
                impl_->pending_state_reads,
                impl_->pending_param_reads,
                impl_->pending_key_space_reads,
                impl_->pending_staged_scan.active() ? &impl_->pending_staged_scan : nullptr,
                out.state_writes,
                out.pick_writes,
                out.pick_write,
                out.cursor_writes,
                out.commands,
                out.commands_queued,
                impl_->pending_mutated_mask_spaces,
                viewer && !out.hover_pick && out.hover_writes.empty() && out.audio_actions.empty());
#ifdef __EMSCRIPTEN__
            if (browser && (filter.dropped_effects ||
                            !audio_actions_match_clips(browser->pending_audio, input.audio, out.audio_actions))) {
                out.audio_actions.clear();
            }
#endif
            const bool commit_masks = !filter.dropped_effects && !filter.dropped_picks && !filter.key_space_conflict;
            if (commit_masks && impl_->scene_provider && !impl_->pending_mask_captures.empty()) {
                impl_->scene_provider->set_key_spaces(&input.key_spaces);
                for (const auto& [space, cap] : impl_->pending_mask_captures) {
                    if (cap) impl_->scene_provider->apply_captured_key_mask(space, cap);
                }
                impl_->pending_mask_captures.clear();
                impl_->scene_provider->set_key_spaces(nullptr);
            }
            impl_->clear_pending_upload();
            impl_->shown_step = out.source_gate.step;
            impl_->shown_revision = impl_->pending_revision;
            out.shown_step = impl_->shown_step;
            present(impl_->last_good_frame, true);
            if (!impl_->last_good_frame.cacheable()) impl_->last_good_frame.clear();
            finish_child_scope();
            out.frames = ++impl_->frames;
#ifdef __EMSCRIPTEN__
            out.published = browser != nullptr;
            if (browser && impl_->scene_provider) {
                if (!commit_masks) impl_->scene_provider->skip_key_mask_merge({""});
                impl_->scene_provider->skip_key_mask_merge(filter.skipped_mask_spaces);
            }
            if (browser && filter.dropped_effects) {
                out.hover_pick.reset();
                out.hover_writes.clear();
            }
#endif
        } else {
            hold_frame();
        }
        return out;
    }
    auto& waiting_gate = frame.waiting_gate;
    auto& retained_sources = frame.retained_sources;
    auto& retainable = frame.retainable;
    caliper_host::UiCheckpoint::SceneScope scene_scope;
#ifdef __EMSCRIPTEN__
    if (resuming) {
        frame.select(*impl_->context);
    } else
#endif
    {
        auto& adjusted_input = frame.input;
        adjusted_input = input;
#ifdef __EMSCRIPTEN__
        if (browser) frame.display_states = input.states;
#endif
        if (adjusted_input->width <= 0.0f) adjusted_input->width = size.x;
        if (adjusted_input->height <= 0.0f) adjusted_input->height = size.y;
        const UiFrameInput* source_input = &input;
        if (!out.source_gate.complete()) {
            // Controls use the complete displayed snapshot while newer sources wait.
            waiting_gate = out.source_gate;
            source_input = impl_->shown_input.get();
            adjusted_input->series = source_input->series;
            adjusted_input->tensors = source_input->tensors;
            adjusted_input->tables = source_input->tables;
            adjusted_input->resources = source_input->resources;
            adjusted_input->raw_sources = source_input->raw_sources;
            adjusted_input->source_resolver = {};
            adjusted_input->step = source_input->step;
            adjusted_input->source_revision = source_input->source_revision;
            adjusted_input->bound_sources = source_input->bound_sources;
            bound_sources = adjusted_input->bound_sources;
            out.source_gate = check_sources();
        }
        if (impl_->active_scan.active() &&
            staged_scan_stale(impl_->active_scan, make_dispatch_snapshot(input))) {
            impl_->scan_writes.clear();
            impl_->active_scan.clear();
        }
        if (!impl_->scan_writes.empty()) {
            for (const auto& [id, value] : impl_->scan_writes.items())
                adjusted_input->states[id] = value;
        }
        if (out.source_gate.step) adjusted_input->step = out.source_gate.step;
        frame.source_read = source_input->source_read;
        const auto* sources = &*adjusted_input;
        adjusted_input->source_read = [sources, &frame,
                                        &retained_sources, &retainable, &bound_sources](std::string_view slot) {
            if (frame.source_read) frame.source_read(slot);
            const std::string key(slot);
            UiRawSource raw;
            bool has_raw = sources->source_resolver && sources->source_resolver(slot, &raw);
            if (!has_raw) {
                if (const auto it = sources->raw_sources.find(key); it != sources->raw_sources.end()) {
                    raw = it->second;
                    has_raw = true;
                }
            }
            if (has_raw) {
                retainable &= bool(raw.owner);
                if (raw.owner) retained_sources[key] = raw;
            }
            for (const auto& source : bound_sources) if (source.slot == slot) return;
            caliper::BoundSource source{key, key, caliper::SourceState::ready, {}};
            if (const auto it = sources->resources.find(key); it != sources->resources.end()) {
                source.step = it->second.step;
            } else if (has_raw) source.step = raw.step;
            bound_sources.push_back(std::move(source));
        };
        impl_->context->create();
        impl_->context->prepare(parent);
        if (!impl_->context->fonts.prepare(*parent.imgui, *impl_->context->imgui)) {
            impl_->input.release();
            impl_->last_good_frame.clear();
            impl_->shown_input.reset();
            impl_->shown_scene_sources.reset();
            finish_child_scope();
            out.error.code = caliper_codes::kProgramUiError;
            out.error.message = "The piece could not load the panel fonts.";
            out.error_card = true;
            draw_ui_error_card(content_min, content_max, out.error, look);
            return out;
        }
        frame.content_min = content_min;
        frame.content_max = content_max;
        frame.body_id = host_child->ID;
        frame.begin(*impl_, parent, viewport, body_clip, look, size, stock_plot_selection);
#ifdef __EMSCRIPTEN__
        frame.dismissal = impl_->input.dismissal();
#endif
    }
    const auto* active_input = &*frame.input;
    auto& backend = frame.backend;
    auto unwind_attempt = [&](bool keep_popup_dismissal = false) {
        frame.unwind(keep_popup_dismissal);
        impl_->image_pool.begin_frame();
        backend.reset();
    };
    // A newly built caller input can change while the private frame is held.
    const auto dispatch_snapshot =
#ifdef __EMSCRIPTEN__
        browser ? make_dispatch_snapshot(*active_input, frame.display_states) :
#endif
        current_snapshot;
    auto finish_piece_frame = [&](UiPieceReplay* replay = nullptr) {
        const bool visible = frame.finish(parent.imgui, replay);
        parent.restore();
        impl_->input.finish(*parent.imgui, *impl_->context->imgui, false);
        return visible;
    };
    auto run_attempt = [&](UiFrameResult& res_out) {
        if (!backend)
            frame.make_backend(*impl_);
        res_out = impl_->vm->frame(*active_input, *backend);
#ifdef __EMSCRIPTEN__
        if (impl_->vm->suspended()) return;
#endif
        if (impl_->scene_provider) {
            const auto total_bytes = res_out.memory_bytes +
                impl_->scene_provider->source_texture_memory(active_input->panel_id) +
                impl_->scene_provider->key_mask_memory();
            auto& memory_usage = res_out.guard_usage["memory_bytes"];
            memory_usage.used = std::max<std::uint64_t>(memory_usage.used, total_bytes);
            memory_usage.limit = impl_->limits.max_memory_bytes;
            memory_usage.ratio = memory_usage.limit ? double(memory_usage.used) / double(memory_usage.limit) : 0.0;
            if (res_out.ok() && (total_bytes > impl_->limits.max_memory_bytes ||
                impl_->scene_provider->source_texture_guard_exceeded())) {
                res_out.error.code = caliper_codes::kProgramUiOverMemory;
                res_out.error.message = "Source textures and GPU masks exceed the cache or UI memory guard.";
            }
        }
        for (const auto& [key, value] : res_out.guard_usage) {
            auto& peak = frame.attempt_usage[key];
            if (value.used >= peak.used)
                peak = value;
        }
        res_out.guard_usage = frame.attempt_usage;
    };

    UiFrameResult res;
    out.retried_after_gc = impl_->holding_last_good_frame;
#ifdef __EMSCRIPTEN__
    if (resuming) out.retried_after_gc = frame.retried;
#endif
    run_attempt(res);
    out.recovered_after_gc = out.retried_after_gc && res.ok();

    if (!res.ok()) {
        const bool is_guard = is_ui_runaway_guard_code(res.error.code);
        unwind_attempt();

        // With a cached frame, the single post-GC retry runs on the next frame.
        const bool allow_same_frame_retry =
            is_guard && !impl_->last_good_frame.valid() && !out.retried_after_gc;

        if (allow_same_frame_retry && impl_->vm->collect_garbage_and_recover()) {
            out.retried_after_gc = true;
            run_attempt(res);
            if (res.ok()) {
                out.recovered_after_gc = true;
            } else {
                unwind_attempt();
            }
        }
    }

    double elapsed_ms = std::chrono::duration<double, std::milli>(UiClock::now() - draw_t0).count();
#ifdef __EMSCRIPTEN__
    elapsed_ms += frame.active_ms;
    if (browser && impl_->vm->suspended()) {
        frame.active_ms = elapsed_ms;
        frame.retried = out.retried_after_gc;
        frame.scene_open = caliper_host::UiCheckpoint::in_scene();
        browser->paused = std::move(work);
        parent.restore();
        if (!resuming) frame.retain_raw_sources();
        present_browser_hold();
        return out;
    }
#endif

    // Keep an older slice private once the cursor moves or its snapshot is pending.
    if (resuming && (input.snapshot_pending || dispatch_snapshot.run != current_snapshot.run ||
                     dispatch_snapshot.cursor_step != current_snapshot.cursor_step)) {
        impl_->scan_writes.clear();
        impl_->active_scan.clear();
        if (backend) {
            backend->finish_key_mask_frame(false);
            unwind_attempt(true);
        }
        finish_piece_frame();
        impl_->image_pool.end_frame(true, false);
        out.source_gate = input.snapshot_pending ? caliper::SourceGate{} :
            caliper::source_gate(input.bound_sources, current_snapshot.cursor_step);
        hold_frame();
        return out;
    }

    out.memory_bytes = res.memory_bytes;
    out.peak_memory_bytes = std::max(res.peak_memory_bytes, impl_->vm->peak_memory_bytes());
    out.widgets_drawn = res.widgets_drawn;
    out.plot_points_drawn = res.plot_points_drawn;
    out.canvas_primitives_drawn = res.canvas_primitives_drawn;
    out.scene_views_drawn = res.scene_views_drawn;
    out.frame_ms = elapsed_ms;
    out.anim_settled = res.anim_settled;
    out.slow_frame =
        res.slow_frame ||
        (impl_->limits.quality_frame_ms > 0.0 && elapsed_ms > impl_->limits.quality_frame_ms);
    out.guard_usage = std::move(res.guard_usage);
    out.missing_sources = std::move(res.missing_sources);
    out.empty_sources = std::move(res.empty_sources);
    out.nan_sources = std::move(res.nan_sources);

    if (!res.ok()) {
        const bool can_hold_last_good =
            is_ui_runaway_guard_code(res.error.code) &&
            impl_->last_good_frame.valid() &&
            !impl_->holding_last_good_frame;
        finish_piece_frame();
        if (can_hold_last_good && present(impl_->last_good_frame)) {
            finish_child_scope();
            // Keep pooled textures pinned for the replayed frame and allow the
            // next frame to retry after a full collection.
            impl_->image_pool.end_frame(/*keep_existing_pins=*/true, /*pin_used=*/false);
            impl_->holding_last_good_frame = true;
            impl_->vm->collect_garbage_and_recover();
            out.kept_last_good_frame = true;
            out.error = std::move(res.error);
            out.error_card = false;
            return out;
        }

        finish_child_scope();
        impl_->last_good_frame.clear();
        impl_->input.release();
        impl_->shown_input.reset();
        impl_->shown_scene_sources.reset();
        impl_->image_pool.end_frame(/*keep_existing_pins=*/false, /*pin_used=*/false);
        impl_->holding_last_good_frame = false;
        out.error = std::move(res.error);
        out.error_card = true;
        draw_ui_error_card(content_min, content_max, out.error, look);
        return out;
    }

    if (impl_->scene_provider) {
        auto sources = impl_->scene_provider->frame_sources();
        bound_sources.insert(bound_sources.end(), sources.begin(), sources.end());
    }
    out.source_gate = check_sources();
    if (!out.source_gate.complete()) {
        backend->finish_key_mask_frame(false);
        unwind_attempt(true);
        finish_piece_frame();
        impl_->image_pool.end_frame(true, false);
        hold_frame();
        return out;
    }
    // A source chosen by the script is discovered before any candidate pixels escape.
    if (!out.missing_sources.empty()) {
        out.source_gate.total += out.missing_sources.size();
        out.source_gate.missing = out.missing_sources.front();
        out.source_gate.unavailable = true;
        out.source_gate.fault = true;
        backend->finish_key_mask_frame(false);
        unwind_attempt(true);
        finish_piece_frame();
        impl_->image_pool.end_frame(true, false);
        hold_frame();
        return out;
    }

    if (res.scan) {
        const bool stale = resuming && scan_stage_stale(dispatch_snapshot, current_snapshot,
                impl_->active_scan.active() ? &impl_->active_scan : nullptr,
                res.state_reads, res.param_reads, res.key_space_reads, res.state_writes);
        if (stale) {
            impl_->scan_writes.clear();
            impl_->active_scan.clear();
        } else {
            impl_->active_scan.record_stage(dispatch_snapshot,
                                            res.state_reads, res.param_reads,
                                            res.key_space_reads, res.state_writes);
            for (const auto& write : res.state_writes) impl_->scan_writes[write.id] = write.value;
        }
        backend->finish_key_mask_frame(false);
        unwind_attempt(true);
        finish_piece_frame();
        impl_->image_pool.end_frame(true, false);
        hold_frame(stale ? nullptr : &*res.scan);
        // Evaluations supply the next batch. Hold all other output until the scan is complete.
        if (!stale) {
            for (auto& command : res.commands)
                if (command.name == "run.eval") out.commands.push_back(std::move(command));
        }
        out.commands_queued = out.commands.size();
        return out;
    }
    out.plots3d = std::move(backend->plots3d);
    struct PendingMaskGuard {
        UiSceneProvider* provider = nullptr;
        bool active = false;
        void finish(bool commit) {
            if (std::exchange(active, false) && provider) provider->finish_key_mask_frame(commit);
        }
        ~PendingMaskGuard() { finish(false); }
    } key_mask_guard{impl_->scene_provider, impl_->scene_provider && backend->release_key_mask_frame()};
    backend->finalize_areas();
    out.area_links = std::move(backend->area_links);
    backend->analyze_text_layout(out.clipped_text, out.overlapping_text);
    const auto scene_snapshot = impl_->scene_provider
        ? impl_->scene_provider->snapshot_sources(input.panel_id) : nullptr;
    retainable &= !has_external_sources || bool(scene_snapshot);
    auto retain_input = [&]() -> std::shared_ptr<UiFrameInput> {
        if (!retainable || bound_sources.empty()) return {};
        auto retained = std::make_shared<UiFrameInput>(*active_input);
        retained->bound_sources = bound_sources;
        retained->raw_sources = std::move(retained_sources);
        retained->source_resolver = {};
        retained->source_read = {};
        return retained;
    };
    auto flush_scan_writes = [&]() {
        for (const auto& [id, value] : impl_->scan_writes.items()) {
            const std::string write_id = id;
            auto current = std::find_if(out.state_writes.begin(), out.state_writes.end(),
                                        [&](const auto& write) { return write.id == write_id; });
            if (current == out.state_writes.end()) out.state_writes.push_back({write_id, value});
        }
        impl_->scan_writes.clear();
        impl_->active_scan.clear();
    };
    // GPU queue order is the barrier for source textures and scene buffers.
    // The destination acknowledges registered image uploads.
    const bool new_source = out.source_gate.total > 0 &&
        (!impl_->last_good_frame.valid() || impl_->shown_revision != active_input->source_revision ||
         impl_->shown_step != out.source_gate.step);
    auto done = new_source && impl_->scene_provider
        ? impl_->scene_provider->end_panel_frame() : std::function<bool()>{};
    const bool wait_for_sources = new_source &&
        ((done && !done()) || !impl_->image_pool.uploads_ready());
    UiPieceReplay candidate;
    const bool cacheable = finish_piece_frame(&candidate);
    out.widgets = std::move(frame.widgets);
#ifdef __EMSCRIPTEN__
    const bool publish_input = !browser || frame.dismissal == impl_->input.dismissal();
    if (!publish_input) {
        candidate.dismiss_overlays();
        UiPieceInput::close_popups(*impl_->context->imgui);
    }
#else
    constexpr bool publish_input = true;
#endif

    if (!candidate.valid() || (new_source && !cacheable)) {
        impl_->image_pool.end_frame(true, false);
        out.partial_frame = true;
        out.source_gate.unavailable = true;
        out.source_gate.fault = true;
        out.source_gate.missing = "View Frame Cache Unavailable";
        hold_frame();
        return out;
    }

    if (wait_for_sources) {
        impl_->pending_frame = std::move(candidate);
        impl_->image_pool.end_frame(true, true);
        impl_->pending_revision = active_input->source_revision;
        impl_->pending_input = retain_input();
        impl_->pending_scene_sources = scene_snapshot;
        if (caliper_load::file) impl_->upload_start = caliper_load::now();
        impl_->uploads_done = std::move(done);
        out.state_writes = std::move(res.state_writes);
        impl_->pending_states = dispatch_snapshot.states;
        impl_->pending_params = dispatch_snapshot.params;
        impl_->pending_key_spaces = dispatch_snapshot.key_spaces;
        impl_->pending_selections = dispatch_snapshot.selections;
        impl_->pending_run = dispatch_snapshot.run;
        impl_->pending_cursor_step = dispatch_snapshot.cursor_step;
        impl_->pending_state_reads = std::move(res.state_reads);
        impl_->pending_param_reads = std::move(res.param_reads);
        impl_->pending_key_space_reads = std::move(res.key_space_reads);
        impl_->pending_mutated_mask_spaces = impl_->scene_provider
            ? impl_->scene_provider->mutated_key_mask_spaces() : std::set<std::string>{};
        impl_->pending_mask_captures.clear();
        if (impl_->scene_provider) {
            for (const auto& space : impl_->pending_mutated_mask_spaces) {
                if (auto cap = impl_->scene_provider->capture_key_mask_selection(space))
                    impl_->pending_mask_captures.emplace(space, std::move(cap));
            }
        }
        key_mask_guard.finish(false);
        impl_->pending_staged_scan = std::move(impl_->active_scan);
        impl_->active_scan.clear();
        impl_->scan_writes.clear();
        out.pick_write = std::move(res.pick_write);
        out.pick_writes = std::move(res.pick_writes);
        out.hover_pick = std::move(res.hover_pick);
        out.hover_writes = std::move(res.hover_writes);
        out.cursor_writes = std::move(res.cursor_writes);
        out.audio_actions = std::move(res.audio_actions);
#ifdef __EMSCRIPTEN__
        if (browser && !out.audio_actions.empty()) browser->pending_audio = active_input->audio;
#endif
        out.commands = std::move(res.commands);
        out.commands_queued = res.commands_queued;
        impl_->pending_output = out;
        hold_frame();
        return out;
    }

    bool commit_masks = true;
    if (resuming) {
        const auto filter = filter_published_outputs(
            dispatch_snapshot, current_snapshot, res.state_reads, res.param_reads, res.key_space_reads,
            impl_->active_scan.active() ? &impl_->active_scan : nullptr, res.state_writes, res.pick_writes,
            res.pick_write, res.cursor_writes, res.commands, res.commands_queued,
            impl_->scene_provider ? impl_->scene_provider->mutated_key_mask_spaces() : std::set<std::string>{},
            viewer && !res.hover_pick && res.hover_writes.empty() && res.audio_actions.empty());
#ifdef __EMSCRIPTEN__
        if (filter.dropped_effects ||
            !audio_actions_match_clips(active_input->audio, input.audio, res.audio_actions)) {
            res.audio_actions.clear();
        }
#endif
        commit_masks = !filter.dropped_effects && !filter.dropped_picks && !filter.key_space_conflict;
        if (impl_->scene_provider) {
            if (!commit_masks) impl_->scene_provider->skip_key_mask_merge({""});
            impl_->scene_provider->skip_key_mask_merge(filter.skipped_mask_spaces);
        }
        if (filter.dropped_effects) {
            res.hover_pick.reset();
            res.hover_writes.clear();
        }
        impl_->scan_writes.clear();
        impl_->active_scan.clear();
    }
    key_mask_guard.finish(commit_masks);
    impl_->shown_step = out.source_gate.step;
    impl_->shown_revision = active_input->source_revision;
    impl_->shown_input = retain_input();
    impl_->shown_scene_sources = scene_snapshot;
    out.shown_step = impl_->shown_step;
    impl_->holding_last_good_frame = false;
    present(candidate, publish_input);
    if (cacheable)
        impl_->last_good_frame = std::move(candidate);
    else
        impl_->last_good_frame.clear();

    if (out.slow_frame) {
        host_dl->PushClipRect(body_clip.Min, body_clip.Max, false);
        draw_ui_slow_frame_mark(content_min, content_max, out.frame_ms, look, host_dl);
        host_dl->PopClipRect();
    }

    if (waiting_gate && impl_->shown_step && held_on_other_step(*waiting_gate, *impl_->shown_step)) {
        out.held_mark = true;
        out.held_stage = caliper::source_load_stage(*waiting_gate);
        if (!input.held_mark_in_chrome)
            draw_ui_held_mark(content_min, content_max, *impl_->shown_step, out.held_stage, look, host_dl);
    }

    finish_child_scope();
    impl_->image_pool.end_frame(/*keep_existing_pins=*/false, /*pin_used=*/cacheable);

    ++impl_->frames;
    out.frames = impl_->frames;
#ifdef __EMSCRIPTEN__
    out.published = browser != nullptr;
#endif
    out.state_writes = std::move(res.state_writes);
    flush_scan_writes();
    out.pick_write = std::move(res.pick_write);
    out.pick_writes = std::move(res.pick_writes);
    out.hover_pick = std::move(res.hover_pick);
    out.hover_writes = std::move(res.hover_writes);
    out.cursor_writes = std::move(res.cursor_writes);
    out.audio_actions = std::move(res.audio_actions);
    out.commands = std::move(res.commands);
    out.commands_queued = res.commands_queued;
    if (waiting_gate) {
        out.source_gate = *waiting_gate;
        out.loading = true;
        out.kept_last_good_frame = true;
        caliper_host::ViewLoading::observe(out.source_gate, true);
    }
    return out;
}

#ifndef __EMSCRIPTEN__
void UiLivePanel::cancel_actions(UiPanelHost& host) {
    host.impl_->input.cancel_actions();
    if (host.impl_->live) host.impl_->live->queued_action_ = false;
}

const UiFrameInput* UiLivePanel::linked_frame(const UiPanelHost& host, int frame) {
    const auto& panel = host.impl_->live;
    return panel && frame >= 0 && panel->linked_frame_ == frame ? panel->shown_.sources.get() : nullptr;
}

UiPanelDrawOutput UiLivePanel::draw_linked(UiPanelHost& host, ImVec2 min, ImVec2 max, const UiFrameInput& input,
                                          const UiLookColors& look, Placement& placement,
                                          UiLiveFrameBudget* display_budget) {
    auto& impl = *host.impl_;
    if (!impl.live || impl.refused || impl.foreign_review)
        return host.draw(min, max, input, look, false, display_budget);
    host.control_press();
    placement.frame_count = &impl.frames;
    auto out = impl.live->draw(min, max, input, look, display_budget, &placement);
    impl.frames = out.frames;
    return out;
}

void UiPanelHost::stop() {
    if (impl_->live && impl_->has_piece) impl_->live->stop();
}

void UiPanelHost::restart() {
    if (impl_->live && impl_->has_piece)
        impl_->live->load(impl_->program_id, impl_->source, impl_->limits, true);
}

bool UiPanelHost::busy() const { return impl_->live && impl_->live->busy(); }
#else
bool UiPanelHost::frame_suspended() const { return impl_->browser && impl_->browser->paused; }
#endif

bool UiPanelHost::stopped() const {
#ifdef __EMSCRIPTEN__
    return impl_->browser && impl_->browser->stopped;
#else
    return impl_->live && impl_->live->stopped;
#endif
}

std::optional<bool> UiPanelHost::compiled() const {
    if (!impl_->has_piece || stopped()) return std::nullopt;
#ifndef __EMSCRIPTEN__
    if (impl_->live) return impl_->live->compiled();
#else
    if (impl_->browser &&
        (impl_->browser->load || (!impl_->vm->ready() && impl_->vm->suspended()))) return false;
#endif
    if (impl_->vm->ready()) return true;
    return std::nullopt;
}

bool UiPanelHost::control_press() {
#ifdef __EMSCRIPTEN__
    auto* browser = impl_->browser.get();
    if (!browser || !impl_->has_piece || !browser->pressed()) return false;
    const bool restart = browser->stopped;
    impl_->discard_browser_work();
    impl_->vm = std::make_unique<UiVm>();
    browser->stopped = !restart;
    browser->load = restart;
#else
    if (!impl_->live || !impl_->has_piece || !impl_->live->pressed()) return false;
    if (stopped()) restart();
    else stop();
#endif
    return true;
}

void UiPanelHost::reset_frames() {
#ifdef __EMSCRIPTEN__
    if (impl_->browser) {
        impl_->discard_browser_work();
        impl_->vm = std::make_unique<UiVm>();
        impl_->browser->load = impl_->has_piece;
        impl_->frames = 0;
    }
#else
    if (impl_->live && impl_->has_piece) {
        impl_->live->load(impl_->program_id, impl_->source, impl_->limits);
        return;
    }
#endif
    impl_->input.reset();
    impl_->last_good_frame.clear();
    impl_->pending_frame.clear();
    impl_->clear_pending_upload();
    impl_->active_scan.clear();
    impl_->image_pool.discard_pending();
    impl_->shown_input.reset();
    impl_->pending_input.reset();
    impl_->shown_scene_sources.reset();
    impl_->pending_scene_sources.reset();
    impl_->pending_output = {};
    impl_->uploads_done = {};
    impl_->shown_step.reset();
    impl_->holding_last_good_frame = false;
    impl_->scan_writes = nlohmann::json::object();
}

const UiDiagnostic& UiPanelHost::diagnostic() const {
#ifndef __EMSCRIPTEN__
    if (impl_->live && !impl_->refused) return impl_->live->diagnostic;
#endif
    return impl_->refused ? impl_->refusal : impl_->vm->diagnostic();
}

std::uint64_t UiPanelHost::frames_drawn() const {
    return impl_->frames;
}

std::size_t UiPanelHost::collect_garbage() {
    return impl_->vm ? impl_->vm->collect_garbage() : current_memory_bytes();
}

std::size_t UiPanelHost::current_memory_bytes() const {
#ifndef __EMSCRIPTEN__
    if (impl_->live) return impl_->live->current_memory_bytes;
#endif
    return impl_->vm->current_memory_bytes();
}

std::size_t UiPanelHost::peak_memory_bytes() const {
#ifndef __EMSCRIPTEN__
    if (impl_->live) return impl_->live->peak_memory_bytes;
#endif
    return impl_->vm->peak_memory_bytes();
}

const UiPieceInput& UiPanelHost::piece_input() const {
    return impl_->input;
}

}  // namespace caliper_ui
