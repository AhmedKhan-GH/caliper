// live_views.cpp: embed ABI v1.3 typed live views (caliper/live_views.h): the
// C entry points, per-kind apply, slot-claim bookkeeping and lifetime. The
// ImGui/ImPlot windows live in live_views_draw.cpp.
//
// ONE VIEW LAYER, TRANSPORT-BLIND. Both transports (the shm session of another
// process, the in-process window's caliper-made shared MTLBuffers) end in
// caliper_core_live_apply on the frame thread. Nothing here waits on the GPU
// unless CALIPER_LIVE_APPLY_WAIT_GPU asks (tests): every completion question is
// a status poll of a retained command buffer.
//
// SLOT-CLAIM RULE PER KIND (what read_done() answers; 1 = the transport may
// rewrite every slot this view was given, except as noted):
//   HEATMAP / IMAGE  the colormap/blit kernel of each apply reads the payload
//                    once, into the view's own texture. read_done = 1 once the
//                    device update of EVERY apply so far has completed. The hover
//                    still reads the payload that the view shows, thus a transport
//                    keeps its claim on that one (live_core.cpp, python/src/_native.mm).
//                    CPU payloads are copied at apply (always 1).
//   POINTS           the current payload is re-read by the GPU whenever the
//                    view redraws, so it stays claimed for as long as it is
//                    current. read_done = 1 once the last frame that drew any
//                    SUPERSEDED payload has completed in the graphics layer
//                    (their imports are released then). A CPU payload is copied
//                    by the layer at apply and is free at once.
//   SERIES/HISTOGRAM copied at apply; always 1.
#include "caliper/live_net.h"
#include "caliper/live_views.h"

#include "embed/embed_core.h"
#include "embed/render_stats.h"   // copy counters
#include "env_gen.h"
#include "live/live_points.h"
#include "live/live_scene.h"
#include "live/live_views_scene.h"
#include "live/live_views_state.h"
#include "renderer/host_renderer.h"
#include "tensor_bridge.h"   // colormap_lut

#include <caliper/services/tensor_bridge_v1_2.h>   // CALIPER_ALLOC_HANDLE_MTLBUFFER

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>

using caliper_embed_views::TensorView;
using caliper_host::HostRenderer;

#ifndef __APPLE__
namespace caliper_live_views {
BufferInfo metal_buffer_info(void*) { return {}; }
uint64_t now_ns() {
    return (uint64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(
               std::chrono::steady_clock::now().time_since_epoch()).count();
}
}  // namespace caliper_live_views
#endif

namespace caliper_live_views {

PointsHolder::~PointsHolder() {
    scene.reset();   // its targets and resources go back to the layer before the layer goes
    gfx.reset();
}

namespace {

constexpr uint32_t kKnownFlags = CALIPER_LIVE_APPLY_RAW | CALIPER_LIVE_APPLY_AUTO_VMIN |
                                 CALIPER_LIVE_APPLY_AUTO_VMAX | CALIPER_LIVE_APPLY_WAIT_GPU |
                                 CALIPER_LIVE_APPLY_STAMP_RELATIVE | CALIPER_LIVE_APPLY_HAS_STEP;
constexpr int64_t kMaxTexDim = 16384;

const char* kind_name(int32_t k) {
    switch (k) {
        case CALIPER_LIVE_KIND_HEATMAP:   return "heatmap";
        case CALIPER_LIVE_KIND_IMAGE:     return "image";
        case CALIPER_LIVE_KIND_POINTS:    return "points";
        case CALIPER_LIVE_KIND_SERIES:    return "series";
        case CALIPER_LIVE_KIND_HISTOGRAM: return "histogram";
        case kKindScene:                  return "scene";
        case kKindAudio:                  return "audio";
        default:                          return "?";
    }
}

bool texture_kind(int32_t k) {
    return k == CALIPER_LIVE_KIND_HEATMAP || k == CALIPER_LIVE_KIND_IMAGE;
}

const char* dtype_name(CaliperDType d) {
    switch (d) {
        case CALIPER_DT_F32:  return "f32";
        case CALIPER_DT_F16:  return "f16";
        case CALIPER_DT_BF16: return "bf16";
        case CALIPER_DT_I64:  return "i64";
        case CALIPER_DT_I32:  return "i32";
        case CALIPER_DT_U8:   return "u8";
    }
    return "unknown";
}

std::string shape_str(const CaliperTensor& t) {
    std::string s = "(";
    for (int i = 0; i < t.ndim && i < 8; ++i) {
        if (i) s += ",";
        s += std::to_string(t.shape[i]);
    }
    return s + ")";
}

std::string describe(const CaliperTensor& t) {
    return "ndim=" + std::to_string(t.ndim) + " shape=" + shape_str(t) +
           " dtype=" + dtype_name(t.dtype);
}

bool contiguous(const CaliperTensor& t) {
    int64_t expect = 1;
    for (int i = t.ndim - 1; i >= 0; --i) {
        if (t.shape[i] != 1 && t.strides[i] != expect) return false;
        expect *= t.shape[i];
    }
    return true;
}

CaliperLiveViewsState* state(CaliperCore* core) {
    if (!core->live_views) core->live_views = new CaliperLiveViewsState();
    return core->live_views;
}

TensorView* find_v12(CaliperCore* core, const std::string& name) {
    for (auto& v : core->views)
        if (v.name == name) return &v;
    return nullptr;
}

// ---- releases ------------------------------------------------------------
void unref_import(CaliperCore*, View& v, Import* im) {
    if (!im || --im->refs > 0) return;
    if (v.points && v.points->scene && im->buffer) v.points->scene->gfx().release(im->buffer);
    v.imports.erase(std::remove_if(v.imports.begin(), v.imports.end(),
                                   [&](const std::unique_ptr<Import>& p) { return p.get() == im; }),
                    v.imports.end());
}

void release_payload(CaliperCore* core, View& v, PointsPayload& p) {
    unref_import(core, v, p.pos);
    unref_import(core, v, p.aux);
    p = PointsPayload{};
}

// Every GPU resource and handle of a view (telemetry and placement stay).
void release_typed(CaliperCore* core, View& v) {
    if (v.scene) scene_remember(core, v);   // its up mode and scale bar option, for when it opens again
    v.scene.reset();   // a scene view's buffers and targets go back to its layer, then the layer
    HostRenderer* r = core->renderer.get();
    for (void* h : v.pending)
        if (r) r->device_update_release(h);
    v.pending.clear();
    if (v.have_cur) release_payload(core, v, v.cur);
    v.have_cur = false;
    if (v.have_sel_draw) release_payload(core, v, v.sel_draw);
    v.have_sel_draw = false;
    for (auto& p : v.retired) release_payload(core, v, p);
    v.retired.clear();
    for (auto& im : v.imports)   // empty unless a payload leaked a ref
        if (v.points && v.points->scene && im->buffer) v.points->scene->gfx().release(im->buffer);
    v.imports.clear();
    v.points.reset();   // the scene's targets go back to the layer, then the layer
    v.tex_w = v.tex_h = 0;
    if (v.owns_v12 && find_v12(core, v.name)) caliper_core_view_remove(core, v.name.c_str());
    v.owns_v12 = false;
    v.values.clear();
    v.xs.clear();
    v.ys.clear();
    v.tex_copy = {};
    v.tex_cpu = nullptr;
}

void erase_view(CaliperCore* core, CaliperLiveViewsState* S, View* v) {
    release_typed(core, *v);
    S->views.erase(std::remove_if(S->views.begin(), S->views.end(),
                                  [&](const std::unique_ptr<View>& p) { return p.get() == v; }),
                   S->views.end());
}

// ---- mapping range -------------------------------------------------------
// AUTO ends from stats[0..1] (the producer's GPU aminmax), fixed ends from the
// snapshot. A non-finite AUTO range (an all-NaN tensor) keeps the previous
// finite one; a flat AUTO range widens by +-0.5 (like _convert.py).
bool resolve_range(View& v, const CaliperLiveSnapshot& s, float* lo, float* hi,
                   std::string* why) {
    const bool amin = (s.flags & CALIPER_LIVE_APPLY_AUTO_VMIN) != 0;
    const bool amax = (s.flags & CALIPER_LIVE_APPLY_AUTO_VMAX) != 0;
    float a = s.vmin, b = s.vmax;
    if (amin) {
        if (!s.stats || s.stats_count < 1) {
            *why = "AUTO_VMIN needs stats[0] (stats is NULL or stats_count < 1)";
            return false;
        }
        a = s.stats[0];
    }
    if (amax) {
        if (!s.stats || s.stats_count < 2) {
            *why = "AUTO_VMAX needs stats[1] (stats is NULL or stats_count < 2)";
            return false;
        }
        b = s.stats[1];
    }
    if (!amin && !std::isfinite(a)) { *why = "vmin must be finite"; return false; }
    if (!amax && !std::isfinite(b)) { *why = "vmax must be finite"; return false; }
    if (amin || amax) {
        if (!std::isfinite(a) || !std::isfinite(b)) {
            a = v.have_range ? v.vmin : 0.0f;
            b = v.have_range ? v.vmax : 1.0f;
        } else {
            if (a == b) { a -= 0.5f; b += 0.5f; }
            v.vmin = a;
            v.vmax = b;
            v.have_range = true;
        }
    }
    *lo = a;
    *hi = b;
    return true;
}

// ---- per-kind apply ------------------------------------------------------
bool apply_texture(CaliperCore* core, View& v, const CaliperLiveSnapshot& s,
                   std::string* why) {
    // Canonical row-major strides (validate() accepted any stride on a size-1
    // dim, which the v1.2 gate would refuse).
    CaliperTensor t = *s.data;
    t.struct_size = sizeof t;
    int64_t st = 1;
    for (int i = t.ndim - 1; i >= 0; --i) { t.strides[i] = st; st *= t.shape[i]; }
    CaliperViewDesc d{};
    d.struct_size = sizeof d;
    d.name = s.name;
    d.tensor = &t;
    d.byte_offset = s.data_offset;
    d.flags = ((s.flags & CALIPER_LIVE_APPLY_RAW) ? CALIPER_VIEW_FLAG_RAW : 0u) |
              ((s.flags & CALIPER_LIVE_APPLY_WAIT_GPU) ? CALIPER_VIEW_FLAG_WAIT_GPU : 0u);
    if (s.kind == CALIPER_LIVE_KIND_HEATMAP) {
        d.colormap = s.colormap;
        if (!resolve_range(v, s, &d.vmin, &d.vmax, why)) return false;
    } else {
        d.colormap = 0;
        d.vmin = 0.0f;
        d.vmax = 1.0f;
    }
    if (!caliper_core_view_tensor(core, &d)) {
        std::string e = core->last_error;
        const std::string pre = "view_tensor('" + v.name + "'): ";
        if (e.compare(0, pre.size(), pre) == 0) e = e.substr(pre.size());
        *why = e + " (embed v1.2 view_tensor)";
        return false;
    }
    v.owns_v12 = true;
    const TensorView* tv = find_v12(core, v.name);
    v.imported = tv && tv->imported;
    v.path = tv ? tv->path : "";
    v.count = 0;
    // Hover values: a copy of a CPU payload (the caller may free its bytes on
    // return), or the CPU side of a METAL payload (NULL for private storage),
    // read only while the v1.2 view still imports this very buffer.
    v.tex_buf = nullptr;
    v.tex_cpu = nullptr;
    if (s.data->device == CALIPER_DEV_CPU) {
        // (H,W) f32 and (H,W,4) u8 are both H * W * 4 bytes (validate()); the
        // copy keeps its capacity between applies.
        const size_t bytes = (size_t)t.shape[0] * (size_t)t.shape[1] * 4u;
        const uint8_t* src = (const uint8_t*)s.data->data + s.data_offset;
        v.tex_copy.assign(src, src + bytes);
        v.tex_cpu = v.tex_copy.data();
    } else if (s.data->device == CALIPER_DEV_METAL) {
        v.tex_copy.clear();
        const BufferInfo bi = metal_buffer_info(s.data->data);
        if (bi.contents) {
            v.tex_buf = s.data->data;
            v.tex_cpu = (const uint8_t*)bi.contents + s.data_offset;
        }
    }
    // The device update was committed on the renderer's queue and not waited
    // on: keep a +1 handle on its command buffer until it retires (WAIT_GPU
    // already waited, and dropped the renderer's own reference).
    if (v.imported && !(s.flags & CALIPER_LIVE_APPLY_WAIT_GPU)) {
        if (void* h = core->renderer->device_update_retain_last()) v.pending.push_back(h);
    }
    return true;
}

// The path label of a points payload from the route its import took: "points-imported" in place,
// "points-cpu-staged" for a copy of host memory, as the old view named them.
const char* points_path(caliper_gfx::Route r) {
    switch (r) {
        case caliper_gfx::Route::InPlace: return "points-imported";
        case caliper_gfx::Route::CopiedFromHost: return "points-cpu-staged";
        case caliper_gfx::Route::CopiedOnGpu: return "points-gpu-copied";
        case caliper_gfx::Route::Refused: break;
    }
    return "points-refused";
}

// Bind one points buffer (positions or aux) with one import of the graphics layer: an MTLBuffer is
// imported in place, up to the end of the window (cached by buffer, so that every slot of a shm
// segment before it shares the import), and the layer refuses a window past the buffer's end or a
// buffer of another device; host memory is copied (transient: the caller's bytes are free on
// return), and the copy counts in the view's copy counters.
bool bind_buffer(CaliperCore* core, View& v, const CaliperTensor& t, uint64_t off,
                 uint64_t bytes, const char* what, Import** out, uint64_t* out_off,
                 const uint8_t** out_cpu, std::string* why) {
    PointsScene* sc = points_scene(core, v, why);
    if (!sc) return false;
    caliper_gfx::Backend& g = sc->gfx();
    const bool metal = t.device == CALIPER_DEV_METAL;
    const uint64_t end = metal ? off + bytes : bytes;
    if (metal)
        for (auto& p : v.imports)
            if (p->key == t.data && p->bytes >= end) {
                ++p->refs;
                *out = p.get();
                *out_off = off;
                *out_cpu = p->cpu ? p->cpu + off : nullptr;
                return true;
            }
    caliper_gfx::ExternalBuffer e;
    e.kind = metal ? caliper_gfx::ExternalKind::MetalBuffer : caliper_gfx::ExternalKind::HostMemory;
    e.handle = metal ? t.data : (void*)((const uint8_t*)t.data + off);
    e.size = end;
    // kCopySrc: the points view copies a payload that the CPU cannot read into textures and reads it
    // back for points@1's resource (live_points.h).
    e.usage = caliper_gfx::kVertex | caliper_gfx::kCopySrc;
    e.transient = !metal;
    e.label = what;
    const caliper_gfx::ImportResult r = g.import_buffer(e);
    if (!r.buffer) {
        *why = std::string(what) + ": window [" + std::to_string(off) + ", " + std::to_string(off + bytes) + ") of the " +
               (metal ? "MTLBuffer" : "host memory") + " cannot be imported: " + r.reason;
        return false;
    }
    if (r.bytes_copied) caliper_stats::note_copy(core, v.name, r.bytes_copied);   // the layer's copy of host bytes
    auto p = std::make_unique<Import>();
    p->key = metal ? t.data : nullptr;
    p->buffer = r.buffer;
    p->bytes = end;
    p->route = r.route;
    p->refs = 1;
    p->cpu = static_cast<const uint8_t*>(g.mapped(r.buffer));
    if (!p->cpu && !metal) {   // the layer maps nothing here (a browser): our own copy for hover
        p->host.assign((const uint8_t*)t.data + off, (const uint8_t*)t.data + off + bytes);
        p->cpu = p->host.data();
    }
    *out = p.get();
    *out_off = metal ? off : 0;
    *out_cpu = p->cpu ? p->cpu + *out_off : nullptr;
    v.imports.push_back(std::move(p));
    return true;
}

bool apply_points(CaliperCore* core, View& v, const CaliperLiveSnapshot& s,
                  std::string* why) {
    const CaliperTensor& d = *s.data;
    const uint64_t n = (uint64_t)d.shape[0];
    const bool has_aux = s.aux != nullptr;
    const bool categorical = has_aux && s.label_count > 0;

    // Mapping first (pure validation), so a refusal acquires nothing.
    float lo = 0.0f, hi = 255.0f;
    if (has_aux && !categorical && !resolve_range(v, s, &lo, &hi, why)) return false;

    PointsPayload p;
    p.n = n;
    if (!bind_buffer(core, v, d, s.data_offset, n * 12u, "positions", &p.pos, &p.pos_off,
                     &p.pos_cpu, why)) {
        return false;
    }
    if (has_aux && !bind_buffer(core, v, *s.aux, s.aux_offset, n * 4u, "aux", &p.aux,
                                &p.aux_off, &p.aux_cpu, why)) {
        release_payload(core, v, p);
        return false;
    }

    // Commit: the current payload becomes superseded (still claimed until the
    // last frame that drew it retires); the new one is drawn from the next frame.
    if (v.have_cur) v.retired.push_back(v.cur);
    const bool first = !v.have_cur;
    v.cur = p;
    v.have_cur = true;
    if (v.dims != s.points_dims) v.fit_pending = true;   // 2-D <-> 3-D: new camera model
    if (!v.selected.empty() && v.selected.size() != n) {
        // Another sample size: the indices no longer name the same points.
        v.selected.clear();
        v.sel_count = 0;
        ++v.sel_version;
    }
    v.dims = s.points_dims;
    v.label_count = has_aux ? s.label_count : 0;
    v.colormap = s.colormap;
    if (categorical) {
        // Label L (an integer 0..255 stored as f32) maps through the shader's
        // idx = (uint)(clamp((L - 0) / (255 - 0), 0, 1) * 255 + 0.5) == L
        // exactly (the f32 error of L/255*255 is far below 0.5), and LUT entry
        // L holds palette colour L mod 16. Labels above 255 clamp to entry 255.
        for (int i = 0; i < 256; ++i) v.lut[i] = kPalette[i % 16];
        v.pvmin = 0.0f;
        v.pvmax = 255.0f;
    } else if (has_aux) {
        std::memcpy(v.lut, caliper_host::colormap_lut(s.colormap), sizeof v.lut);
        v.pvmin = lo;
        v.pvmax = hi;
    }
    if (s.stats && s.stats_count >= 8) {
        bool fin = true;
        for (int i = 0; i < 6; ++i) fin = fin && std::isfinite(s.stats[2 + i]);
        if (fin) {
            std::memcpy(v.bbox, s.stats + 2, sizeof v.bbox);
            if (!v.has_bbox) v.fit_pending = true;   // first bbox seen: fit to it
            v.has_bbox = true;
        }
    }
    if (first) v.fit_pending = true;
    v.dirty = true;
    v.hover_dirty = true;
    v.count = (int64_t)n;
    // The label and the flag come from the route the layer took, never from the tensor's device.
    v.imported = p.pos->route == caliper_gfx::Route::InPlace;
    v.path = points_path(p.pos->route);
    v.content_dirty = true;

    poll_handles(core, v);   // a superseded payload that was never drawn retires now
    if (s.flags & CALIPER_LIVE_APPLY_WAIT_GPU) {
        // Tests only: spin on the completion probe until every superseded
        // payload's last frame retired (bounded; never on a default path).
        const auto t_end = std::chrono::steady_clock::now() + std::chrono::seconds(5);
        while (!v.retired.empty() && std::chrono::steady_clock::now() < t_end) {
            std::this_thread::sleep_for(std::chrono::microseconds(100));
            poll_handles(core, v);
        }
    }
    return true;
}

// CPU pointer to `bytes` of a SERIES/HISTOGRAM payload, or NULL with *why.
const uint8_t* cpu_view(const CaliperTensor& t, uint64_t off, uint64_t bytes,
                        int32_t kind, std::string* why) {
    if (t.device == CALIPER_DEV_CPU) return (const uint8_t*)t.data + off;
    const BufferInfo bi = metal_buffer_info(t.data);
    if (!bi.ok) { *why = "not an MTLBuffer"; return nullptr; }
    if (!bi.contents) {
        *why = std::string(kind_name(kind)) + " needs a CPU-visible payload: the MTLBuffer has "
               "private storage ([buffer contents] is NULL); hand over a shared-storage slot";
        return nullptr;
    }
    if (off > bi.length || bytes > bi.length - off) {
        *why = "window [" + std::to_string(off) + ", " + std::to_string(off + bytes) +
               ") exceeds the MTLBuffer length " + std::to_string(bi.length);
        return nullptr;
    }
    return (const uint8_t*)bi.contents + off;
}

bool apply_series(View& v, const CaliperLiveSnapshot& s, std::string* why) {
    const CaliperTensor& d = *s.data;
    const uint64_t M = (uint64_t)d.shape[0];
    const uint8_t* base = cpu_view(d, s.data_offset, M * 4u, s.kind, why);
    if (!base) return false;
    const float* ring = (const float*)base;
    const uint64_t total = s.series_total;
    const uint64_t count = std::min(total, M);
    const uint64_t first = total - count;
    v.values.resize((size_t)count);
    for (uint64_t j = 0; j < count; ++j) v.values[(size_t)j] = ring[(first + j) % M];
    v.first = first;
    v.count = (int64_t)count;
    v.path = "cpu-read";
    v.imported = false;
    v.draw_dirty = true;
    return true;
}

bool apply_histogram(View& v, const CaliperLiveSnapshot& s, std::string* why) {
    const CaliperTensor& d = *s.data;
    const uint64_t B = (uint64_t)d.shape[0];
    const uint8_t* base = cpu_view(d, s.data_offset, B * 4u, s.kind, why);
    if (!base) return false;
    const float* bins = (const float*)base;
    v.values.assign(bins, bins + B);
    // Range: stats[0..1] (lo, hi). Missing or non-finite: bin indices [0, B).
    float lo = 0.0f, hi = (float)B;
    if (s.stats && s.stats_count >= 2 && std::isfinite(s.stats[0]) &&
        std::isfinite(s.stats[1])) {
        lo = s.stats[0];
        hi = s.stats[1];
        if (hi < lo) std::swap(lo, hi);
        if (hi == lo) { lo -= 0.5f; hi += 0.5f; }
    }
    v.lo = lo;
    v.hi = hi;
    v.count = (int64_t)B;
    v.path = "cpu-read";
    v.imported = false;
    v.draw_dirty = true;
    return true;
}

// ---- validation ------------------------------------------------------------
// Every gate that does not need GPU state, with a specific reason.
bool validate(CaliperCore* core, const CaliperLiveSnapshot& s, std::string* why) {
    auto no = [&](const std::string& w) { *why = w; return false; };
    if (s.kind == kKindScene)
        return no("bad kind 6 for a snapshot: a scene view takes the scene messages of Caliper Net wire protocol 3.2");
    if (s.kind < CALIPER_LIVE_KIND_HEATMAP || s.kind > CALIPER_LIVE_KIND_HISTOGRAM)
        return no("bad kind " + std::to_string(s.kind) +
                  " (1 heatmap, 2 image, 3 points, 4 series, 5 histogram)");
    if (s.flags & ~kKnownFlags) {
        char b[96];
        std::snprintf(b, sizeof b, "unknown flag bits 0x%x (CALIPER_LIVE_APPLY_* only)",
                      (unsigned)(s.flags & ~kKnownFlags));
        return no(b);
    }
    if (s.stats_count < 0) return no("stats_count must be >= 0");
    if (s.stats_count > 0 && !s.stats) return no("stats is NULL but stats_count > 0");
    if (!s.data) return no("null data tensor");
    const CaliperTensor& d = *s.data;
    const char* kn = kind_name(s.kind);
    if (d.ndim < 1 || d.ndim > 8) return no("data ndim must be 1..8; got " + std::to_string(d.ndim));
    if (d.device != CALIPER_DEV_CPU && d.device != CALIPER_DEV_METAL)
        return no("device must be CPU or METAL; got device kind " + std::to_string(d.device));
    const bool metal = d.device == CALIPER_DEV_METAL;
    if (!d.data) return no(metal ? "null MTLBuffer (data->data)" : "null data pointer");
    if (metal && core->renderer->interop_device() != CALIPER_DEV_METAL)
        return no("METAL payload, but the active renderer is not Metal");
    for (int i = 0; i < d.ndim; ++i)
        if (d.shape[i] < 1) return no(std::string("every dim must be >= 1; got shape ") + shape_str(d));
    if (!contiguous(d))
        return no("payload must be row-major contiguous (strides in elements); make it "
                  "contiguous first");
    const bool f32 = d.dtype == CALIPER_DT_F32;
    if ((f32 || metal) && s.data_offset % 4 != 0)
        return no("data_offset must be a multiple of 4; got " + std::to_string(s.data_offset));

    switch (s.kind) {
        case CALIPER_LIVE_KIND_HEATMAP:
            if (!f32 || d.ndim != 2)
                return no(std::string(kn) + " wants a 2-D f32 (H,W) payload; got " + describe(d));
            if (d.shape[0] > kMaxTexDim || d.shape[1] > kMaxTexDim)
                return no("dims must be in 1..16384; got " + shape_str(d));
            if (!caliper_host::colormap_lut(s.colormap))
                return no("bad colormap " + std::to_string(s.colormap) + " (expected 0..15)");
            break;
        case CALIPER_LIVE_KIND_IMAGE:
            if (d.dtype != CALIPER_DT_U8 || d.ndim != 3 || d.shape[2] != 4)
                return no(std::string(kn) + " wants a 3-D u8 (H,W,4) RGBA payload; got " + describe(d));
            if (d.shape[0] > kMaxTexDim || d.shape[1] > kMaxTexDim)
                return no("dims must be in 1..16384; got " + shape_str(d));
            break;
        case CALIPER_LIVE_KIND_POINTS: {
            if (!f32 || d.ndim != 2 || d.shape[1] != 3)
                return no(std::string(kn) + " wants a 2-D f32 (N,3) payload (2-D callers pad "
                          "z = 0); got " + describe(d));
            if ((uint64_t)d.shape[0] > 0xffffffffull)
                return no("points: N must be <= 2^32-1; got " + std::to_string(d.shape[0]));
            if (s.points_dims != 2 && s.points_dims != 3)
                return no("points_dims must be 2 or 3; got " + std::to_string(s.points_dims));
            if (s.label_count < 0)
                return no("label_count must be >= 0; got " + std::to_string(s.label_count));
            if (metal && s.data_offset / 4 > 0xffffffffull)
                return no("points: data_offset / 4 must fit 32 bits");
            if (s.label_count > 0 && !s.aux)
                return no("label_count > 0 needs aux labels (N,) f32; aux is NULL");
            if (s.aux) {
                const CaliperTensor& a = *s.aux;
                if (a.dtype != CALIPER_DT_F32 || a.ndim != 1 || a.shape[0] != d.shape[0])
                    return no("aux must be (N,) f32 with N = " + std::to_string(d.shape[0]) +
                              "; got " + describe(a));
                if (!contiguous(a)) return no("aux must be contiguous");
                if (a.device != d.device)
                    return no("aux must live on the same device as data (both CPU or both METAL)");
                if (!a.data) return no(metal ? "null aux MTLBuffer" : "null aux pointer");
                if (s.aux_offset % 4 != 0)
                    return no("aux_offset must be a multiple of 4; got " + std::to_string(s.aux_offset));
                if (metal && s.aux_offset / 4 > 0xffffffffull)
                    return no("points: aux_offset / 4 must fit 32 bits");
                if (s.label_count == 0 && !caliper_host::colormap_lut(s.colormap))
                    return no("bad colormap " + std::to_string(s.colormap) +
                              " (expected 0..15)");
            }
            break;
        }
        case CALIPER_LIVE_KIND_SERIES:
        case CALIPER_LIVE_KIND_HISTOGRAM:
            if (!f32 || d.ndim != 1)
                return no(std::string(kn) + " wants a 1-D f32 payload; got " + describe(d));
            break;
    }
    return true;
}

double ms_since(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

}  // namespace

// ---- shared with live_views_draw.cpp -----------------------------------
PointsScene* points_scene(CaliperCore* core, View& v, std::string* why) {
    if (!v.points) {
        auto h = std::make_shared<PointsHolder>();
        caliper_gfx::Backend* g = nullptr;
        const caliper_gfx::ProgramDesc* programs = nullptr;
        if (open_layer(core, "points", &h->gfx, &g, &programs, &h->notice)) {
            h->scene = std::make_unique<PointsScene>(*g, programs);
            std::string err;
            if (!h->scene->init(&err)) {
                h->scene.reset();
                h->gfx.reset();
                h->notice = "the points view could not start: " + err;
            }
        }
        v.points = std::move(h);
    }
    if (!v.points->scene && why) *why = "points: " + v.points->notice;
    return v.points->scene.get();
}


View* find(CaliperCore* core, const char* name) {
    if (!core->live_views || !name) return nullptr;
    for (auto& v : core->live_views->views)
        if (v->name == name) return v.get();
    return nullptr;
}

void set_event_sink(CaliperCore* core, EventSink sink) {
    if (core) state(core)->events = std::move(sink);
}

void set_look(CaliperCore* core, const Look& look) {
    if (core) state(core)->look = look;
}

void set_under_header(CaliperCore* core, std::function<float(View&, float)> fn) {
    if (core) state(core)->under_header = std::move(fn);
}

void set_stream_state(CaliperCore* core, int stream) {
    if (core && core->live_views) core->live_views->stream = stream;
}

bool views_debug(const CaliperCore* core) {
    static const bool env = [] {
        const char* e = std::getenv(caliper_env::kViewsDebug);
        return e && std::strcmp(e, "1") == 0;
    }();
    return env || (core && core->views_debug);
}

// ---- the grid ----------------------------------------------------------------------------
namespace {
constexpr float kMinCellW = 340.0f, kMinCellH = 240.0f;   // the size a view wants at least
constexpr float kGap = 8.0f;

// The columns that give the worst cell the most room against kMinCell (the
// rows follow): no cell is squeezed to a strip while another has room.
int grid_columns(int n, float w, float h) {
    int best = 1;
    float score = -1.0f;
    for (int cols = 1; cols <= n; ++cols) {
        const int rows = (n + cols - 1) / cols;
        const float cw = (w - kGap * (float)(cols + 1)) / (float)cols;
        const float ch = (h - kGap * (float)(rows + 1)) / (float)rows;
        const float sc = std::min(cw / kMinCellW, ch / kMinCellH);
        if (sc > score + 1e-4f) {
            score = sc;
            best = cols;
        }
    }
    return best;
}
}  // namespace

void layout_views(CaliperCore* core) {
    if (!core || !core->live_views || core->views_bare) return;
    CaliperLiveViewsState* S = core->live_views;
    const int n = (int)S->views.size();
    if (n == 0) return;
    const float x = core->hosted ? core->area_x : 0.0f, y = core->hosted ? core->area_y : 0.0f;
    const float w = (float)core->canvas_w / core->scale, h = (float)core->canvas_h / core->scale;
    const float sig[5] = {x, y, w, h, (float)n};
    if (S->grid_gen && std::equal(sig, sig + 5, S->grid_sig)) return;
    std::copy(sig, sig + 5, S->grid_sig);
    ++S->grid_gen;
    const int cols = grid_columns(n, w, h);
    const int rows = (n + cols - 1) / cols;
    const float cw = std::max(120.0f, (w - kGap * (float)(cols + 1)) / (float)cols);
    const float ch = std::max(90.0f, (h - kGap * (float)(rows + 1)) / (float)rows);
    for (int i = 0; i < n; ++i) {
        View& v = *S->views[(size_t)i];
        const int r = i / cols, c = i % cols;
        v.cell[0] = std::floor(x + kGap + (float)c * (cw + kGap));
        v.cell[1] = std::floor(y + kGap + (float)r * (ch + kGap));
        v.cell[2] = std::floor(cw);
        v.cell[3] = std::floor(ch);
        v.cell_gen = S->grid_gen;
    }
}

bool window_before(CaliperCore* core, const std::string& name) {
    if (!core || core->views_bare) return false;
    View* v = find(core, name.c_str());
    if (!v || !v->cell_gen) return false;
    v->applied_now = false;
    if (v->off_grid) return true;   // the person's place, kept by ImGui
    if (v->applied_gen != v->cell_gen) {
        ImGui::SetNextWindowPos(ImVec2(v->cell[0], v->cell[1]), ImGuiCond_Always);
        ImGui::SetNextWindowSize(ImVec2(v->cell[2], v->cell[3]), ImGuiCond_Always);
        std::copy(v->cell, v->cell + 4, v->applied);
        v->applied_gen = v->cell_gen;
        v->applied_now = true;
    }
    return true;
}

void window_after(CaliperCore* core, const std::string& name) {
    if (!core || core->views_bare) return;
    View* v = find(core, name.c_str());
    if (!v || !v->cell_gen || v->off_grid || v->applied_now || !v->applied_gen) return;
    const ImVec2 p = ImGui::GetWindowPos(), sz = ImGui::GetWindowSize();
    const bool moved = std::fabs(p.x - v->applied[0]) > 0.5f || std::fabs(p.y - v->applied[1]) > 0.5f ||
                       std::fabs(sz.x - v->applied[2]) > 0.5f || std::fabs(sz.y - v->applied[3]) > 0.5f;
    if (moved || ImGui::IsWindowDocked()) v->off_grid = true;
}

int window_flags() { return kWindowFlags; }

bool set_toggle(CaliperCore* core, const char* name, const char* toggle, bool on) {
    View* v = core ? find(core, name) : nullptr;
    if (!v || !toggle) return false;
    const bool plot = v->kind == CALIPER_LIVE_KIND_SERIES || v->kind == CALIPER_LIVE_KIND_HISTOGRAM;
    if (std::strcmp(toggle, "follow") == 0 && plot) {
        v->follow = on;
    } else if (std::strcmp(toggle, "log") == 0 && plot) {
        v->log_y = on;
        v->fit_once = true;   // a new scale: fit y once, as the browser views do
    } else if (std::strcmp(toggle, "rotate") == 0 && v->kind == CALIPER_LIVE_KIND_POINTS) {
        v->auto_rotate = on;
    } else if (std::strcmp(toggle, "depth") == 0 && v->kind == CALIPER_LIVE_KIND_POINTS) {
        v->depth_cues = on;
        v->dirty = true;
    } else {
        return false;
    }
    return true;
}

bool set_link(CaliperCore* core, const char* name, const char* axis, std::vector<int64_t> items) {
    View* v = core ? find(core, name) : nullptr;
    if (!v) return false;
    const std::string a = axis ? axis : "";
    const int old = v->link_axis;
    v->link_axis = a == "points" ? 1 : a == "rows" ? 2 : a == "columns" ? 3 : a == "steps" ? 4 : 0;
    if (old == 1 && v->link_axis != 1 && v->sel_count) {
        // The linked selection of the points went; a selection made here stays
        // until it does.
        v->selected.clear();
        v->sel_count = 0;
        ++v->sel_version;
    }
    std::sort(items.begin(), items.end());
    items.erase(std::unique(items.begin(), items.end()), items.end());
    v->link_items = v->link_axis ? std::move(items) : std::vector<int64_t>();
    ++v->link_version;
    v->dirty = true;
    return true;
}

bool set_payload_map(CaliperCore* core, const char* name, const caliper_live::PayloadMap& map) {
    View* v = core ? find(core, name) : nullptr;
    if (!v) return false;
    v->map = map;
    return true;
}

bool audio_apply(CaliperCore* core, const std::string& name, const caliper_live::Snapshot& snap,
                 std::string* why) {
    auto afail = [&](const std::string& w) {
        if (why) *why = w;
        return false;
    };
    if (!core) return afail("audio_apply: null core");
    if (name.empty()) return afail("audio_apply: name must be non-empty");
    if (snap.kind != CALIPER_LIVE_KIND_AUDIO) return afail("audio_apply: kind must be CALIPER_LIVE_KIND_AUDIO");
    if (snap.dtype != CALIPER_DT_F32 || snap.ndim != 2)
        return afail("audio_apply: audio payload must be 2-D f32 (F, C)");
    const int64_t frames = snap.shape[0];
    const int64_t channels = snap.shape[1];
    if (frames < 1 || frames > (int64_t)CALIPER_NET_AUDIO_MAX_FRAMES ||
        channels < 1 || channels > (int64_t)CALIPER_NET_AUDIO_MAX_CHANNELS)
        return afail("audio_apply: invalid frames or channels");
    if ((uint64_t)frames > CALIPER_NET_RESOURCE_MAX_BYTES / ((uint64_t)channels * sizeof(float)))
        return afail("audio_apply: payload exceeds CALIPER_NET_RESOURCE_MAX_BYTES");
    if (snap.sample_rate < CALIPER_NET_AUDIO_MIN_RATE_HZ || snap.sample_rate > CALIPER_NET_AUDIO_MAX_RATE_HZ)
        return afail("audio_apply: sample_rate must be in 8000..192000");
    if (!snap.host_base) return afail("audio_apply: host_base is null");

    const auto t0 = std::chrono::steady_clock::now();
    CaliperLiveViewsState* S = state(core);
    View* v = find(core, name.c_str());
    if (S->paused) {
        if (!v) {
            auto nv = std::make_unique<View>();
            nv->name = name;
            nv->kind = kKindAudio;
            v = nv.get();
            S->views.push_back(std::move(nv));
        }
        ++v->dropped;
        return true;
    }

    std::unique_ptr<View> fresh;
    View* target = v;
    if (!v || v->kind != kKindAudio) {
        fresh = std::make_unique<View>();
        fresh->name = name;
        fresh->kind = kKindAudio;
        if (v) {
            fresh->placed = v->placed;
            fresh->pos_x = v->pos_x;
            fresh->pos_y = v->pos_y;
            fresh->size_x = v->size_x;
            fresh->size_y = v->size_y;
        }
        target = fresh.get();
    }

    const size_t total_floats = static_cast<size_t>(frames) * static_cast<size_t>(channels);
    const uint8_t* src = static_cast<const uint8_t*>(snap.host_base) + snap.byte_offset;
    target->audio_samples.resize(total_floats);
    std::memcpy(target->audio_samples.data(), src, total_floats * sizeof(float));
    target->audio_sample_rate = snap.sample_rate;
    target->audio_frames = frames;
    target->audio_channels = static_cast<int32_t>(channels);
    target->count = frames;
    target->path = "cpu-read";
    target->imported = false;

    caliper_stats::begin_update(core, name);
    caliper_stats::note_copy(core, name, static_cast<uint64_t>(total_floats) * sizeof(float));

    if (fresh) {
        if (v) {
            release_typed(core, *v);
            for (auto& p : S->views)
                if (p.get() == v) {
                    p = std::move(fresh);
                    break;
                }
        } else {
            S->views.push_back(std::move(fresh));
        }
    }
    View& t = *find(core, name.c_str());
    if (t.creates == 0) t.creates = 1;
    ++t.updates;
    t.seq = snap.seq;
    t.stamp_ns = snap.stamp_ns;
    t.step = snap.step;
    const uint64_t now = now_ns();
    t.latency_ms = (snap.stamp_ns && now > snap.stamp_ns) ? (double)(now - snap.stamp_ns) * 1e-6 : 0.0;
    t.last_apply_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return true;
}

bool stage_host(CaliperCore* core, View& v, const void* bytes, uint64_t len, Import** out,
                const uint8_t** cpu, std::string* why) {
    CaliperTensor t{};
    t.struct_size = sizeof t;
    t.device = CALIPER_DEV_CPU;
    t.data = const_cast<void*>(bytes);
    uint64_t off = 0;
    return bind_buffer(core, v, t, 0, len, "selection", out, &off, cpu, why);
}

void drop_payload(CaliperCore* core, View& v, PointsPayload& p) { release_payload(core, v, p); }

void poll_handles(CaliperCore* core, View& v) {
    HostRenderer* r = core->renderer.get();
    if (!r) return;
    for (size_t i = 0; i < v.pending.size();) {
        if (r->device_update_is_done(v.pending[i])) {
            r->device_update_release(v.pending[i]);
            v.pending.erase(v.pending.begin() + (std::ptrdiff_t)i);
        } else {
            ++i;
        }
    }
    caliper_gfx::Backend* g = v.points && v.points->scene ? &v.points->scene->gfx() : nullptr;
    for (size_t i = 0; i < v.retired.size();) {
        if (v.retired[i].last_draw == 0 || !g || g->completed(v.retired[i].last_draw)) {   // never drawn = done
            PointsPayload p = v.retired[i];
            v.retired.erase(v.retired.begin() + (std::ptrdiff_t)i);
            release_payload(core, v, p);
        } else {
            ++i;
        }
    }
}

void fit_points(View& v, float aspect) {
    // The scene core's fit to the scene's bounds, at the default three-quarter view in 3-D, as every
    // renderer fits.
    if (v.points && v.points->scene) v.points->scene->fit(aspect > 0.0f ? double(aspect) : 1.0);
    v.fit_pending = false;
    v.dirty = true;
    v.hover_dirty = true;
}

}  // namespace caliper_live_views

using namespace caliper_live_views;

// ===========================================================================
// C ABI
// ===========================================================================
extern "C" int caliper_core_live_apply(CaliperCore* core, const CaliperLiveSnapshot* snap) {
    if (!core) return 0;
    const auto t0 = std::chrono::steady_clock::now();
    if (!snap || snap->struct_size < sizeof(CaliperLiveSnapshot)) {
        core->fail("live_apply: null/short CaliperLiveSnapshot (struct_size " +
                   std::to_string(snap ? snap->struct_size : 0) + " < " +
                   std::to_string(sizeof(CaliperLiveSnapshot)) + ")");
        return 0;
    }
    if (!snap->name || !snap->name[0]) {
        core->fail("live_apply: name must be a non-empty string");
        return 0;
    }
    const CaliperLiveSnapshot& s = *snap;
    const std::string name = s.name;
    auto lfail = [&](const std::string& why) {
        core->fail("live_apply('" + name + "'): " + why);
        return 0;
    };
    if (!core->canvas_ready || !core->renderer)
        return lfail("attach a canvas first (the renderer's device exists only after attach_canvas)");
    std::string why;
    if (!validate(core, s, &why)) return lfail(why);

    CaliperLiveViewsState* S = state(core);
    View* v = find(core, name.c_str());
    if (!texture_kind(s.kind) && (!v || !v->owns_v12) && find_v12(core, name))
        return lfail("the name is taken by an embed v1.2 view (caliper.show); remove it or "
                     "pick another name");

    if (S->paused) {
        // Display frozen: accept, count, drop. The view keeps what it shows, and an attached session
        // (live_core.cpp) keeps the claim on it.
        if (!v) {
            auto nv = std::make_unique<View>();
            nv->name = name;
            nv->kind = s.kind;
            v = nv.get();
            S->views.push_back(std::move(nv));
        }
        ++v->dropped;
        core->last_error.clear();
        return 1;
    }

    // A new view, or a kind change between non-texture kinds, is built in a
    // fresh record and swapped in only on success (a failed first apply leaves
    // no view; a failed update keeps the previous one). heatmap <-> image stays
    // in place: the v1.2 view handles that dtype change itself.
    std::unique_ptr<View> fresh;
    View* target = v;
    if (!v || (v->kind != s.kind && !(texture_kind(v->kind) && texture_kind(s.kind)))) {
        fresh = std::make_unique<View>();
        fresh->name = name;
        fresh->kind = s.kind;
        if (v) {   // keep the window where the user put it
            fresh->placed = v->placed;
            fresh->pos_x = v->pos_x; fresh->pos_y = v->pos_y;
            fresh->size_x = v->size_x; fresh->size_y = v->size_y;
        }
        target = fresh.get();
    } else if (v->kind != s.kind) {
        v->kind = s.kind;   // heatmap <-> image
    }

    // Copy counters (embed/render_stats.h): this apply's copies are the view's
    // `last`; a heatmap or image counts in its v1.2 view_tensor call (same name).
    caliper_stats::begin_update(core, name);
    bool ok = false;
    switch (s.kind) {
        case CALIPER_LIVE_KIND_HEATMAP:
        case CALIPER_LIVE_KIND_IMAGE:     ok = apply_texture(core, *target, s, &why); break;
        case CALIPER_LIVE_KIND_POINTS:    ok = apply_points(core, *target, s, &why); break;
        case CALIPER_LIVE_KIND_SERIES:    ok = apply_series(*target, s, &why); break;
        case CALIPER_LIVE_KIND_HISTOGRAM: ok = apply_histogram(*target, s, &why); break;
    }
    // Series and histogram values are copied into the view at apply (path "cpu-read").
    if (ok && (s.kind == CALIPER_LIVE_KIND_SERIES || s.kind == CALIPER_LIVE_KIND_HISTOGRAM))
        caliper_stats::note_copy(core, name, (uint64_t)target->values.size() * sizeof(float));
    if (!ok) {
        if (fresh) {
            // Don't let the fresh record's release remove a v1.2 view the old
            // record still owns (texture apply failed before adopting it).
            if (v && v->owns_v12) fresh->owns_v12 = false;
            release_typed(core, *fresh);
        }
        return lfail(why);
    }

    if (fresh) {
        if (v) {
            // Old kind out: when the new kind is a texture kind it now owns the
            // v1.2 view of this name, so the old record must not remove it.
            if (texture_kind(s.kind)) v->owns_v12 = false;
            release_typed(core, *v);
            for (auto& p : S->views)
                if (p.get() == v) { p = std::move(fresh); break; }
        } else {
            S->views.push_back(std::move(fresh));
        }
    }
    View& t = *find(core, name.c_str());
    if (!texture_kind(t.kind) && t.creates == 0 && t.kind != CALIPER_LIVE_KIND_POINTS) t.creates = 1;
    ++t.updates;
    t.seq = s.seq;
    t.stamp_ns = s.stamp_ns;
    t.step = (s.flags & CALIPER_LIVE_APPLY_HAS_STEP) ? s.step : INT64_MIN;
    const uint64_t now = now_ns();
    t.latency_ms = (s.stamp_ns && now > s.stamp_ns) ? (double)(now - s.stamp_ns) * 1e-6 : 0.0;
    t.latency_relative = (s.flags & CALIPER_LIVE_APPLY_STAMP_RELATIVE) != 0;
    t.last_apply_ms = ms_since(t0);
    core->last_error.clear();
    return 1;
}

extern "C" int caliper_core_live_view_remove(CaliperCore* core, const char* name) {
    if (!core) return 0;
    View* v = find(core, name);
    if (!v) {
        core->fail(std::string("live_view_remove: no live view named '") + (name ? name : "") + "'");
        return 0;
    }
    erase_view(core, core->live_views, v);
    return 1;
}

extern "C" int caliper_core_live_view_count(CaliperCore* core) {
    return (core && core->live_views) ? (int)core->live_views->views.size() : 0;
}

extern "C" int caliper_core_live_view_info(CaliperCore* core, const char* name,
                                           CaliperLiveViewInfo* out) {
    if (!core) return 0;
    if (!name || !out || out->struct_size < sizeof(CaliperLiveViewInfo)) {
        core->fail("live_view_info: null name or null/short CaliperLiveViewInfo");
        return 0;
    }
    View* v = find(core, name);
    if (!v) {
        core->fail(std::string("live_view_info: no live view named '") + name + "'");
        return 0;
    }
    poll_handles(core, *v);
    const size_t sz = out->struct_size;
    std::memset(out, 0, sizeof(CaliperLiveViewInfo));
    out->struct_size = sz;
    out->kind = v->kind;
    out->path = v->path.c_str();
    out->updates = v->updates;
    out->creates = v->creates;
    out->dropped = v->dropped;
    out->seq = v->seq;
    out->stamp_ns = v->stamp_ns;
    out->last_apply_ms = v->last_apply_ms;
    out->latency_ms = v->latency_ms;
    out->imported = v->imported ? 1 : 0;
    out->read_done = (v->pending.empty() && v->retired.empty()) ? 1 : 0;
    out->count = v->count;
    out->step = v->step;
    if (texture_kind(v->kind)) {
        if (const TensorView* tv = find_v12(core, v->name)) {
            out->width = tv->w;
            out->height = tv->h;
            out->creates = tv->creates;
        }
    } else if (v->kind == CALIPER_LIVE_KIND_POINTS) {
        out->width = v->tex_w;
        out->height = v->tex_h;
    } else if (v->kind == kKindScene) {
        if (const SceneView* sv = scene_view(*v)) {
            out->width = (int32_t)sv->width();
            out->height = (int32_t)sv->height();
            out->creates = sv->target_creates();
            out->count = (int64_t)sv->counts().items;
        }
    }
    return 1;
}

extern "C" int caliper_core_live_view_read_done(CaliperCore* core, const char* name) {
    if (!core || !name) return 1;
    View* v = find(core, name);
    if (!v) return 1;
    poll_handles(core, *v);
    return (v->pending.empty() && v->retired.empty()) ? 1 : 0;
}

extern "C" int caliper_core_live_view_readback(CaliperCore* core, const char* name, void* buf,
                                               size_t buf_bytes) {
    if (!core) return 0;
    if (!name || !buf) {
        core->fail("live_view_readback: null name/buffer");
        return 0;
    }
    View* v = find(core, name);
    if (!v) {
        core->fail(std::string("live_view_readback: no live view named '") + name + "'");
        return 0;
    }
    if (texture_kind(v->kind)) {
        if (!find_v12(core, v->name)) {
            core->fail(std::string("live_view_readback('") + name + "'): no pixels yet (nothing applied while unpaused)");
            return 0;
        }
        return caliper_core_view_readback(core, name, buf, buf_bytes);
    }
    if (v->kind == kKindScene) {
        SceneView* sv = scene_view(*v);
        std::vector<uint8_t> px;
        std::string why;
        if (!sv || !sv->read_pixels(&px, &why)) {
            core->fail(std::string("live_view_readback('") + name + "'): " +
                       (sv ? why : std::string("the scene view draws nothing here")));
            return 0;
        }
        if (buf_bytes < px.size()) {
            core->fail("live_view_readback: buffer too small (need " + std::to_string(px.size()) + " bytes)");
            return 0;
        }
        std::memcpy(buf, px.data(), px.size());
        return 1;
    }
    if (v->kind != CALIPER_LIVE_KIND_POINTS) {
        core->fail(std::string("live_view_readback('") + name + "'): a " + kind_name(v->kind) +
                   " view has no texture; use caliper_core_live_view_values");
        return 0;
    }
    PointsScene* ps = v->points ? v->points->scene.get() : nullptr;
    if (!ps || !ps->has_target()) {
        core->fail(std::string("live_view_readback('") + name +
                   "'): no render target yet (run a frame after the first apply)");
        return 0;
    }
    const size_t need = (size_t)ps->width() * (size_t)ps->height() * 4;
    if (buf_bytes < need) {
        core->fail("live_view_readback: buffer too small (need " + std::to_string(need) + " bytes)");
        return 0;
    }
    std::vector<uint8_t> px;
    std::string why;
    if (!ps->read_pixels(&px, &why) || px.size() != need) {
        core->fail("live_view_readback: " + why);
        return 0;
    }
    std::memcpy(buf, px.data(), need);
    return 1;
}

extern "C" int caliper_core_live_view_values(CaliperCore* core, const char* name, float* out,
                                             size_t cap, size_t* count) {
    if (!core) return 0;
    if (!name || (!out && cap > 0)) {
        core->fail("live_view_values: null name, or null out with cap > 0");
        return 0;
    }
    View* v = find(core, name);
    if (!v) {
        core->fail(std::string("live_view_values: no live view named '") + name + "'");
        return 0;
    }
    if (v->kind != CALIPER_LIVE_KIND_SERIES && v->kind != CALIPER_LIVE_KIND_HISTOGRAM) {
        core->fail(std::string("live_view_values('") + name + "'): a " + kind_name(v->kind) +
                   " view holds no values (series and histogram only)");
        return 0;
    }
    const size_t n = v->values.size();
    if (out && cap) std::memcpy(out, v->values.data(), std::min(cap, n) * sizeof(float));
    if (count) *count = n;
    return 1;
}

extern "C" void caliper_core_live_set_paused(CaliperCore* core, int paused) {
    if (core) state(core)->paused = paused != 0;
}

extern "C" int caliper_core_live_paused(CaliperCore* core) {
    return (core && core->live_views && core->live_views->paused) ? 1 : 0;
}

// ===========================================================================
// embed_core.cpp hooks
// ===========================================================================
void caliper_live_views_frame(CaliperCore* core) {
    if (!core || !core->live_views) return;
    CaliperLiveViewsState* S = core->live_views;
    for (auto& v : S->views) {
        poll_handles(core, *v);
        draw_view(core, S, *v);
    }
}

// Called by caliper_core_shutdown BEFORE the v1.2 views are destroyed and
// while the renderer is alive: every typed resource goes back through it.
void caliper_live_views_shutdown(CaliperCore* core) {
    if (!core || !core->live_views) return;
    for (auto& v : core->live_views->views) release_typed(core, *v);
    delete core->live_views;
    core->live_views = nullptr;
}
