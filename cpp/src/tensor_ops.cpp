// tensor_ops.cpp: CPU tensor casting, snapshot preparation, and data views.
#include "tensor_ops.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <limits>
#include <map>
#include <numeric>
#include <set>
#include <stdexcept>

namespace caliper {

size_t dtype_size(DType dt) noexcept {
    switch (dt) {
        case DType::F32: return 4;
        case DType::F16: return 2;
        case DType::BF16: return 2;
        case DType::I64: return 8;
        case DType::I32: return 4;
        case DType::U8: return 1;
        case DType::U16: return 2;
        case DType::U32: return 4;
    }
    return 0;
}

const char* dtype_name(DType dt) noexcept {
    switch (dt) {
        case DType::F32: return "f32";
        case DType::F16: return "f16";
        case DType::BF16: return "bf16";
        case DType::I64: return "i64";
        case DType::I32: return "i32";
        case DType::U8: return "u8";
        case DType::U16: return "u16";
        case DType::U32: return "u32";
    }
    return "f32";
}

int32_t colormap_index(const std::string& name) {
    std::string low;
    low.reserve(name.size());
    for (unsigned char c : name) low.push_back(static_cast<char>(std::tolower(c)));
    if (low == "viridis") return CALIPER_NET_COLORMAP_VIRIDIS;
    if (low == "magma") return CALIPER_NET_COLORMAP_MAGMA;
    if (low == "rdbu") return CALIPER_NET_COLORMAP_RDBU;
    if (low == "greys" || low == "gray" || low == "grey") return CALIPER_NET_COLORMAP_GREYS;
    if (low == "cividis") return CALIPER_NET_COLORMAP_CIVIDIS;
    if (low == "inferno") return CALIPER_NET_COLORMAP_INFERNO;
    if (low == "plasma") return CALIPER_NET_COLORMAP_PLASMA;
    if (low == "turbo") return CALIPER_NET_COLORMAP_TURBO;
    if (low == "twilight") return CALIPER_NET_COLORMAP_TWILIGHT;
    if (low == "coolwarm") return CALIPER_NET_COLORMAP_COOLWARM;
    if (low == "batlow") return CALIPER_NET_COLORMAP_BATLOW;
    if (low == "vik") return CALIPER_NET_COLORMAP_VIK;
    if (low == "roma") return CALIPER_NET_COLORMAP_ROMA;
    if (low == "oslo") return CALIPER_NET_COLORMAP_OSLO;
    if (low == "lajolla") return CALIPER_NET_COLORMAP_LAJOLLA;
    if (low == "berlin") return CALIPER_NET_COLORMAP_BERLIN;
    throw std::invalid_argument("unknown colormap: " + name);
}

namespace detail {

using caliper_net::Json;

namespace {

uint64_t isqrt_u64(uint64_t n) {
    if (n == 0) return 0;
    uint64_t r = static_cast<uint64_t>(std::sqrt(static_cast<double>(n)));
    while ((r + 1) * (r + 1) <= n) ++r;
    while (r * r > n) --r;
    return r;
}

void range_flags(std::optional<double> vmin, std::optional<double> vmax, uint64_t* flags, double* lo,
                 double* hi) {
    *flags = 0;
    if (vmin.has_value()) {
        if (!std::isfinite(*vmin)) throw std::invalid_argument("vmin must be finite");
        *lo = *vmin;
    } else {
        *flags |= CALIPER_NET_SNAP_AUTO_VMIN;
        *lo = 0.0;
    }
    if (vmax.has_value()) {
        if (!std::isfinite(*vmax)) throw std::invalid_argument("vmax must be finite");
        *hi = *vmax;
    } else {
        *flags |= CALIPER_NET_SNAP_AUTO_VMAX;
        *hi = 1.0;
    }
}

void finite_minmax(const float* p, size_t n, double* out_min, double* out_max) {
    float lo = std::numeric_limits<float>::infinity();
    float hi = -std::numeric_limits<float>::infinity();
    bool any = false;
    for (size_t i = 0; i < n; ++i) {
        const float v = p[i];
        if (!std::isfinite(v)) continue;
        if (!any || v < lo) lo = v;
        if (!any || v > hi) hi = v;
        any = true;
    }
    if (any) {
        *out_min = static_cast<double>(lo);
        *out_max = static_cast<double>(hi);
    } else {
        *out_min = std::nan("");
        *out_max = std::nan("");
    }
}

uint8_t clamp_u8_float(float v) noexcept {
    if (!std::isfinite(v) || v <= 0.0f) return 0;
    if (v >= 1.0f) return 255;
    return static_cast<uint8_t>(v * 255.0f + 0.5f);
}

uint8_t clamp_u8_int(int64_t v) noexcept {
    if (v <= 0) return 0;
    if (v >= 255) return 255;
    return static_cast<uint8_t>(v);
}

bool is_floating_dtype(DType dt) noexcept {
    return dt == DType::F32 || dt == DType::F16 || dt == DType::BF16;
}

template <typename Fn>
void iterate_nd(const std::vector<int64_t>& shape, const std::vector<int64_t>& strides, Fn&& fn) {
    const size_t nd = shape.size();
    if (nd == 0) {
        fn(0, 0);
        return;
    }
    int64_t total = 1;
    for (int64_t d : shape) {
        if (d <= 0) return;
        total *= d;
    }
    std::vector<int64_t> idx(nd, 0);
    int64_t off = 0;
    for (int64_t flat = 0; flat < total; ++flat) {
        fn(flat, off);
        for (size_t k = nd; k-- > 0;) {
            ++idx[k];
            off += strides[k];
            if (idx[k] < shape[k]) break;
            off -= idx[k] * strides[k];
            idx[k] = 0;
        }
    }
}

PreparedSnapshot make_heatmap_from_f32(const std::vector<float>& vals, int64_t h, int64_t w,
                                       int32_t colormap, std::optional<double> vmin,
                                       std::optional<double> vmax, bool raw) {
    PreparedSnapshot s;
    s.kind = CALIPER_NET_KIND_HEATMAP;
    s.dtype = CALIPER_NET_DTYPE_F32;
    s.shape = {h, w};
    s.colormap = colormap;
    range_flags(vmin, vmax, &s.flags, &s.vmin, &s.vmax);
    if (raw) s.flags |= CALIPER_NET_SNAP_RAW;
    s.data.resize(vals.size() * sizeof(float));
    if (!vals.empty()) std::memcpy(s.data.data(), vals.data(), s.data.size());
    double lo = 0.0, hi = 0.0;
    finite_minmax(vals.data(), vals.size(), &lo, &hi);
    s.stats = {lo, hi};
    return s;
}

PreparedSnapshot make_mosaic_from_chw(const std::vector<float>& chw, int64_t c, int64_t h, int64_t w,
                                      int32_t colormap, std::optional<double> vmin,
                                      std::optional<double> vmax, bool raw, int64_t* out_rows = nullptr,
                                      int64_t* out_cols = nullptr) {
    const int64_t cols = static_cast<int64_t>(isqrt_u64(static_cast<uint64_t>(c - 1))) + 1;
    const int64_t rows = (c + cols - 1) / cols;
    if (out_rows) *out_rows = rows;
    if (out_cols) *out_cols = cols;
    const int64_t mh = rows * h;
    const int64_t mw = cols * w;
    std::vector<float> grid(static_cast<size_t>(mh * mw), std::numeric_limits<float>::quiet_NaN());
    for (int64_t ch = 0; ch < c; ++ch) {
        const int64_t tr = ch / cols;
        const int64_t tc = ch % cols;
        for (int64_t y = 0; y < h; ++y) {
            const float* src = chw.data() + static_cast<size_t>((ch * h + y) * w);
            float* dst = grid.data() + static_cast<size_t>((tr * h + y) * mw + tc * w);
            std::memcpy(dst, src, static_cast<size_t>(w) * sizeof(float));
        }
    }
    PreparedSnapshot s = make_heatmap_from_f32(grid, mh, mw, colormap, vmin, vmax, raw);
    double lo = 0.0, hi = 0.0;
    finite_minmax(chw.data(), chw.size(), &lo, &hi);
    s.stats = {lo, hi};
    return s;
}

PreparedSnapshot make_image_rgba_from_hwc(const TensorView& cpu, bool raw) {
    if (cpu.shape.size() != 3) throw std::invalid_argument("image HWC tensor must have rank 3");
    const int64_t h = cpu.shape[0];
    const int64_t w = cpu.shape[1];
    const int64_t c = cpu.shape[2];
    if (h <= 0 || w <= 0 || (c != 3 && c != 4))
        throw std::invalid_argument("image HWC tensor must have shape (H, W, 3|4) with positive H, W");
    const auto st = effective_strides(cpu);
    const auto* base = static_cast<const uint8_t*>(cpu.data) + cpu.byte_offset;
    const bool is_flt = is_floating_dtype(cpu.dtype);
    PreparedSnapshot s;
    s.kind = CALIPER_NET_KIND_IMAGE;
    s.dtype = CALIPER_NET_DTYPE_U8;
    s.shape = {h, w, 4};
    s.flags = raw ? CALIPER_NET_SNAP_RAW : 0;
    s.data.resize(static_cast<size_t>(h * w * 4));
    for (int64_t y = 0; y < h; ++y) {
        for (int64_t x = 0; x < w; ++x) {
            uint8_t* dst = s.data.data() + static_cast<size_t>((y * w + x) * 4);
            for (int64_t ch = 0; ch < c; ++ch) {
                const int64_t off = y * st[0] + x * st[1] + ch * st[2];
                dst[ch] = is_flt ? clamp_u8_float(read_f32(base, cpu.dtype, off))
                                 : clamp_u8_int(read_i64(base, cpu.dtype, off));
            }
            if (c == 3) dst[3] = 255;
        }
    }
    return s;
}

PreparedSnapshot make_image_rgba_from_chw(const TensorView& cpu, bool raw) {
    if (cpu.shape.size() != 3) throw std::invalid_argument("image CHW tensor must have rank 3");
    const int64_t c = cpu.shape[0];
    const int64_t h = cpu.shape[1];
    const int64_t w = cpu.shape[2];
    if (h <= 0 || w <= 0 || (c != 3 && c != 4))
        throw std::invalid_argument("image CHW tensor must have shape (3|4, H, W) with positive H, W");
    const auto st = effective_strides(cpu);
    const auto* base = static_cast<const uint8_t*>(cpu.data) + cpu.byte_offset;
    const bool is_flt = is_floating_dtype(cpu.dtype);
    PreparedSnapshot s;
    s.kind = CALIPER_NET_KIND_IMAGE;
    s.dtype = CALIPER_NET_DTYPE_U8;
    s.shape = {h, w, 4};
    s.flags = raw ? CALIPER_NET_SNAP_RAW : 0;
    s.data.resize(static_cast<size_t>(h * w * 4));
    for (int64_t y = 0; y < h; ++y) {
        for (int64_t x = 0; x < w; ++x) {
            uint8_t* dst = s.data.data() + static_cast<size_t>((y * w + x) * 4);
            for (int64_t ch = 0; ch < c; ++ch) {
                const int64_t off = ch * st[0] + y * st[1] + x * st[2];
                dst[ch] = is_flt ? clamp_u8_float(read_f32(base, cpu.dtype, off))
                                 : clamp_u8_int(read_i64(base, cpu.dtype, off));
            }
            if (c == 3) dst[3] = 255;
        }
    }
    return s;
}

std::vector<float> pool_2d_f32(const std::vector<float>& in, int64_t in_h, int64_t in_w, int64_t out_h,
                               int64_t out_w, const std::string& op) {
    if (in_h == out_h && in_w == out_w) return in;
    std::vector<float> out(static_cast<size_t>(out_h * out_w), 0.0f);
    for (int64_t oy = 0; oy < out_h; ++oy) {
        const int64_t y0 = (oy * in_h) / out_h;
        const int64_t y1 = std::min(in_h, ((oy + 1) * in_h + out_h - 1) / out_h);
        for (int64_t ox = 0; ox < out_w; ++ox) {
            const int64_t x0 = (ox * in_w) / out_w;
            const int64_t x1 = std::min(in_w, ((ox + 1) * in_w + out_w - 1) / out_w);
            double acc = 0.0;
            float best = (op == "max") ? -std::numeric_limits<float>::infinity()
                                       : std::numeric_limits<float>::infinity();
            int64_t cnt = 0;
            for (int64_t y = y0; y < y1; ++y) {
                for (int64_t x = x0; x < x1; ++x) {
                    const float v = in[static_cast<size_t>(y * in_w + x)];
                    if (std::isnan(v)) continue;
                    if (op == "max") {
                        if (v > best) best = v;
                    } else if (op == "min") {
                        if (v < best) best = v;
                    } else {
                        acc += static_cast<double>(v);
                    }
                    ++cnt;
                }
            }
            float res = std::numeric_limits<float>::quiet_NaN();
            if (cnt > 0) {
                if (op == "max" || op == "min") res = best;
                else res = static_cast<float>(acc / static_cast<double>(cnt));
            }
            out[static_cast<size_t>(oy * out_w + ox)] = res;
        }
    }
    return out;
}

std::vector<uint8_t> pool_2d_rgba(const std::vector<uint8_t>& in, int64_t in_h, int64_t in_w, int64_t out_h,
                                  int64_t out_w) {
    if (in_h == out_h && in_w == out_w) return in;
    std::vector<uint8_t> out(static_cast<size_t>(out_h * out_w * 4), 0);
    for (int64_t oy = 0; oy < out_h; ++oy) {
        const int64_t y0 = (oy * in_h) / out_h;
        const int64_t y1 = std::min(in_h, ((oy + 1) * in_h + out_h - 1) / out_h);
        for (int64_t ox = 0; ox < out_w; ++ox) {
            const int64_t x0 = (ox * in_w) / out_w;
            const int64_t x1 = std::min(in_w, ((ox + 1) * in_w + out_w - 1) / out_w);
            double sum[4] = {0, 0, 0, 0};
            int64_t cnt = 0;
            for (int64_t y = y0; y < y1; ++y) {
                for (int64_t x = x0; x < x1; ++x) {
                    const uint8_t* p = in.data() + static_cast<size_t>((y * in_w + x) * 4);
                    for (int ch = 0; ch < 4; ++ch) sum[ch] += p[ch];
                    ++cnt;
                }
            }
            uint8_t* dst = out.data() + static_cast<size_t>((oy * out_w + ox) * 4);
            if (cnt > 0) {
                for (int ch = 0; ch < 4; ++ch)
                    dst[ch] = static_cast<uint8_t>(std::min(255.0, sum[ch] / cnt + 0.5));
            }
        }
    }
    return out;
}

bool valid_reduce_op(const std::string& op) {
    return op == CALIPER_NET_REDUCE_MEAN || op == CALIPER_NET_REDUCE_SUM || op == CALIPER_NET_REDUCE_MAX ||
           op == CALIPER_NET_REDUCE_MIN || op == CALIPER_NET_REDUCE_NORM;
}

bool valid_pool_op(const std::string& op) {
    return op == CALIPER_NET_POOL_MEAN || op == CALIPER_NET_POOL_MAX || op == CALIPER_NET_POOL_MIN;
}

int64_t budget_int(const Json& budget, const char* key, int64_t def, int64_t lim) {
    const Json* v = budget.find(key);
    if (!v || v->is_null()) return def;
    int64_t x = 0;
    if (!v->is_int() || !v->get_i64(&x) || x < 1)
        throw DataViewError(std::string("budget ") + key + " must be a positive integer");
    return std::min(x, lim);
}

struct LayoutResult {
    std::vector<int64_t> extent;
    Json axes = Json::array();
    Json tile;
    int64_t tile_rows = 0;
    int64_t tile_cols = 0;
};

LayoutResult compute_layout(const SourceDesc& src, int64_t kind, const Json& resolved) {
    LayoutResult res;
    if (kind == CALIPER_NET_KIND_SERIES || kind == CALIPER_NET_KIND_HISTOGRAM) return res;
    if (src.dims.size() != src.sizes.size()) throw DataViewError("source dims and sizes lengths differ");
    const Json* idx = resolved.find("index");
    const Json* red = resolved.find("reduce");
    const Json* tile_v = resolved.find("tile");
    const std::string tile_dim = (tile_v && tile_v->is_string()) ? tile_v->as_string() : "";
    const Json* budget = resolved.find("budget");

    struct Axis {
        std::string dim;
        int64_t start = 0;
        int64_t step = 1;
        int64_t count = 0;
        int64_t size = 0;
    };
    std::vector<Axis> axes;
    for (size_t i = 0; i < src.dims.size(); ++i) {
        const std::string& dn = src.dims[i];
        const int64_t sz = src.sizes[i];
        if (red && red->find(dn)) continue;
        int64_t start = 0, stop = sz, step = 1;
        if (idx) {
            if (const Json* sel = idx->find(dn)) {
                if (sel->is_int()) continue;   // dropped
                if (sel->is_array() && sel->size() == 3) {
                    sel->at(0).get_i64(&start);
                    sel->at(1).get_i64(&stop);
                    sel->at(2).get_i64(&step);
                }
            }
        }
        if (step < 1) throw DataViewError("range step must be at least 1");
        const int64_t count = stop > start ? (stop - start + step - 1) / step : 0;
        if (count < 1) throw DataViewError("range for dim '" + dn + "' selects nothing");
        axes.push_back(Axis{dn, start, step, count, count});
    }

    auto axis_json = [](const Axis& a) {
        Json o = Json::object();
        o.set("dim", a.dim);
        o.set("start", a.start);
        o.set("step", a.step);
        o.set("count", a.count);
        o.set("size", a.size);
        return o;
    };

    if (kind == CALIPER_NET_KIND_POINTS) {
        if (axes.size() != 1)
            throw DataViewError("points keep 1 dim, got " + std::to_string(axes.size()));
        int64_t mp = CALIPER_NET_DEFAULT_MAX_POINTS;
        if (budget && budget->find("max_points")) budget->find("max_points")->get_i64(&mp);
        mp = std::max<int64_t>(1, mp);
        axes[0].size = std::min(axes[0].count, mp);
        res.extent = {axes[0].size};
        res.axes.push(axis_json(axes[0]));
        return res;
    }

    int64_t ext = CALIPER_NET_DEFAULT_MAX_EXTENT;
    if (budget && budget->find("max_extent")) budget->find("max_extent")->get_i64(&ext);
    ext = std::max<int64_t>(1, ext);
    if (!tile_dim.empty()) {
        Axis t;
        bool found_tile = false;
        std::vector<Axis> rem;
        for (const auto& a : axes) {
            if (a.dim == tile_dim) {
                t = a;
                found_tile = true;
            } else {
                rem.push_back(a);
            }
        }
        if (!found_tile || rem.size() != 2)
            throw DataViewError("tiled heatmap keeps 3 dims including tile dim");
        t.size = t.count;
        const int64_t cols = static_cast<int64_t>(isqrt_u64(static_cast<uint64_t>(std::max<int64_t>(1, t.count) - 1))) + 1;
        const int64_t rows = (t.count + cols - 1) / cols;
        rem[0].size = std::min(rem[0].count, std::max<int64_t>(1, ext / rows));
        rem[1].size = std::min(rem[1].count, std::max<int64_t>(1, ext / cols));
        res.extent = {rows * rem[0].size, cols * rem[1].size};
        if (std::max(res.extent[0], res.extent[1]) > CALIPER_NET_LIMIT_MAX_EXTENT)
            throw DataViewError("tiled mosaic exceeds max extent limit");
        res.axes.push(axis_json(t));
        res.axes.push(axis_json(rem[0]));
        res.axes.push(axis_json(rem[1]));
        res.tile = Json::object();
        res.tile.set("dim", tile_dim);
        res.tile.set("rows", rows);
        res.tile.set("cols", cols);
        res.tile_rows = rows;
        res.tile_cols = cols;
        return res;
    }

    if (axes.size() != 2)
        throw DataViewError("view keeps 2 dims, got " + std::to_string(axes.size()));
    axes[0].size = std::min(axes[0].count, ext);
    axes[1].size = std::min(axes[1].count, ext);
    res.extent = {axes[0].size, axes[1].size};
    res.axes.push(axis_json(axes[0]));
    res.axes.push(axis_json(axes[1]));
    return res;
}

void slice_and_reduce_f32(const TensorView& cpu, const std::vector<std::string>& dim_names,
                          const std::vector<int64_t>& dim_sizes, const std::vector<int64_t>& dim_strides,
                          int64_t base_elem_offset, const Json* idx, const Json* red,
                          std::vector<float>* out_vals, std::vector<int64_t>* out_shape,
                          std::vector<std::string>* out_names) {
    if (dim_names.size() != dim_sizes.size() || dim_sizes.size() != dim_strides.size())
        throw DataViewError("tensor rank does not match source dims");
    const auto* base = static_cast<const uint8_t*>(cpu.data) + cpu.byte_offset;
    struct SliceDim {
        std::string name;
        int64_t start = 0;
        int64_t step = 1;
        int64_t len = 1;
        int64_t stride = 0;
    };
    std::vector<SliceDim> sdims;
    int64_t fixed_off = base_elem_offset;
    for (size_t i = 0; i < dim_names.size(); ++i) {
        const std::string& dn = dim_names[i];
        const int64_t sz = dim_sizes[i];
        const Json* sel = idx ? idx->find(dn) : nullptr;
        if (sel && sel->is_int()) {
            int64_t pos = 0;
            sel->get_i64(&pos);
            if (pos < 0) pos += sz;
            if (pos < 0 || pos >= sz)
                throw DataViewError("index out of range for dim '" + dn + "'");
            fixed_off += pos * dim_strides[i];
            continue;
        }
        int64_t start = 0, stop = sz, step = 1;
        if (sel && sel->is_array() && sel->size() == 3) {
            sel->at(0).get_i64(&start);
            sel->at(1).get_i64(&stop);
            sel->at(2).get_i64(&step);
            if (step < 1) throw DataViewError("range step must be at least 1");
            start = std::max<int64_t>(0, std::min(start, sz));
            stop = std::max<int64_t>(0, std::min(stop, sz));
            if (stop <= start) throw DataViewError("range for dim '" + dn + "' selects nothing");
        }
        const int64_t len = (stop - start + step - 1) / step;
        sdims.push_back(SliceDim{dn, start, step, len, dim_strides[i]});
    }

    std::vector<int64_t> cur_shape;
    std::vector<std::string> cur_names;
    int64_t cur_total = 1;
    for (const auto& sd : sdims) {
        cur_shape.push_back(sd.len);
        cur_names.push_back(sd.name);
        cur_total *= sd.len;
    }
    std::vector<float> cur(static_cast<size_t>(cur_total));
    {
        std::vector<int64_t> coords(sdims.size(), 0);
        for (int64_t flat = 0; flat < cur_total; ++flat) {
            int64_t off = fixed_off;
            for (size_t k = 0; k < sdims.size(); ++k)
                off += (sdims[k].start + coords[k] * sdims[k].step) * sdims[k].stride;
            cur[static_cast<size_t>(flat)] = read_f32(base, cpu.dtype, off);
            for (size_t k = sdims.size(); k-- > 0;) {
                if (++coords[k] < sdims[k].len) break;
                coords[k] = 0;
            }
        }
    }

    if (red && red->is_object()) {
        for (const auto& dn : dim_names) {
            const Json* opv = red->find(dn);
            if (!opv || !opv->is_string()) continue;
            const std::string& op = opv->as_string();
            auto it = std::find(cur_names.begin(), cur_names.end(), dn);
            if (it == cur_names.end()) continue;
            const size_t axis = static_cast<size_t>(it - cur_names.begin());
            int64_t outer = 1, inner = 1;
            for (size_t i = 0; i < axis; ++i) outer *= cur_shape[i];
            const int64_t axis_len = cur_shape[axis];
            for (size_t i = axis + 1; i < cur_shape.size(); ++i) inner *= cur_shape[i];
            std::vector<float> next(static_cast<size_t>(outer * inner));
            for (int64_t o = 0; o < outer; ++o) {
                for (int64_t in_i = 0; in_i < inner; ++in_i) {
                    double acc = 0.0;
                    float best = (op == CALIPER_NET_REDUCE_MAX) ? -std::numeric_limits<float>::infinity()
                                                                : std::numeric_limits<float>::infinity();
                    int64_t cnt = 0;
                    for (int64_t a = 0; a < axis_len; ++a) {
                        const float v = cur[static_cast<size_t>((o * axis_len + a) * inner + in_i)];
                        if (std::isnan(v)) continue;
                        if (op == CALIPER_NET_REDUCE_MAX) {
                            if (v > best) best = v;
                        } else if (op == CALIPER_NET_REDUCE_MIN) {
                            if (v < best) best = v;
                        } else if (op == CALIPER_NET_REDUCE_NORM) {
                            acc += static_cast<double>(v) * static_cast<double>(v);
                        } else {
                            acc += static_cast<double>(v);
                        }
                        ++cnt;
                    }
                    float r = std::numeric_limits<float>::quiet_NaN();
                    if (cnt > 0) {
                        if (op == CALIPER_NET_REDUCE_MAX || op == CALIPER_NET_REDUCE_MIN) r = best;
                        else if (op == CALIPER_NET_REDUCE_SUM) r = static_cast<float>(acc);
                        else if (op == CALIPER_NET_REDUCE_NORM) r = static_cast<float>(std::sqrt(acc));
                        else r = static_cast<float>(acc / static_cast<double>(cnt));
                    }
                    next[static_cast<size_t>(o * inner + in_i)] = r;
                }
            }
            cur = std::move(next);
            cur_shape.erase(cur_shape.begin() + static_cast<std::ptrdiff_t>(axis));
            cur_names.erase(cur_names.begin() + static_cast<std::ptrdiff_t>(axis));
        }
    }

    *out_vals = std::move(cur);
    *out_shape = std::move(cur_shape);
    *out_names = std::move(cur_names);
}

}  // namespace

Json OfferDesc::to_view_json(uint64_t id) const {
    Json d = Json::object();
    d.set("id", id);
    d.set("name", name);
    d.set("kind", kind);
    Json srcs = Json::array();
    for (const auto& s : sources) {
        Json so = Json::object();
        so.set("name", s.name);
        Json dims = Json::array();
        for (size_t i = 0; i < s.dims.size(); ++i) {
            Json dm = Json::object();
            dm.set("name", s.dims[i]);
            dm.set("size", s.sizes[i]);
            dims.push(std::move(dm));
        }
        so.set("dims", std::move(dims));
        if (!s.dtype.empty()) so.set("dtype", s.dtype);
        srcs.push(std::move(so));
    }
    d.set("sources", std::move(srcs));
    if (default_view.is_object() && default_view.size() > 0) d.set("default", default_view);
    return d;
}

TensorView ensure_cpu(const TensorView& tv, const std::function<const void*(void*)>& mtl_contents_fn) {
    if (tv.device.is_cpu()) {
        if (!tv.data && !tv.empty()) throw std::invalid_argument("CPU TensorView has null data pointer");
        return tv;
    }
    if (tv.to_cpu) {
        TensorView cpu = tv.to_cpu();
        if (!cpu.device.is_cpu() || (!cpu.data && !cpu.empty()))
            throw std::runtime_error("to_cpu callback did not return a valid CPU TensorView");
        return cpu;
    }
    if (tv.device.is_metal() && tv.native_handle && mtl_contents_fn) {
        const void* ptr = mtl_contents_fn(tv.native_handle);
        if (ptr) {
            TensorView cpu = tv;
            cpu.data = ptr;
            cpu.device = Device::cpu();
            return cpu;
        }
    }
    if (tv.data) {
        TensorView cpu = tv;
        cpu.device = Device::cpu();
        return cpu;
    }
    throw std::runtime_error("cannot read GPU TensorView on CPU without a to_cpu staging callback");
}

std::vector<int64_t> effective_strides(const TensorView& tv) {
    if (!tv.strides.empty()) {
        if (tv.strides.size() != tv.shape.size())
            throw std::invalid_argument("TensorView strides length must match shape rank");
        return tv.strides;
    }
    std::vector<int64_t> st(tv.shape.size(), 1);
    int64_t s = 1;
    for (size_t k = tv.shape.size(); k-- > 0;) {
        st[k] = s;
        s *= tv.shape[k];
    }
    return st;
}

float half_to_float(uint16_t h) noexcept {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x03FFu;
    uint32_t bits = 0;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            uint32_t m = mant;
            int32_t e = -14;
            while ((m & 0x0400u) == 0) {
                m <<= 1;
                --e;
            }
            m &= 0x03FFu;
            bits = sign | (static_cast<uint32_t>(e + 127) << 23) | (m << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

float bf16_to_float(uint16_t b) noexcept {
    const uint32_t bits = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

float read_f32(const uint8_t* base, DType dt, int64_t elem_offset) noexcept {
    switch (dt) {
        case DType::F32: {
            float v = 0;
            std::memcpy(&v, base + elem_offset * 4, 4);
            return v;
        }
        case DType::F16: {
            uint16_t h = 0;
            std::memcpy(&h, base + elem_offset * 2, 2);
            return half_to_float(h);
        }
        case DType::BF16: {
            uint16_t b = 0;
            std::memcpy(&b, base + elem_offset * 2, 2);
            return bf16_to_float(b);
        }
        case DType::I64: {
            int64_t v = 0;
            std::memcpy(&v, base + elem_offset * 8, 8);
            return static_cast<float>(v);
        }
        case DType::I32: {
            int32_t v = 0;
            std::memcpy(&v, base + elem_offset * 4, 4);
            return static_cast<float>(v);
        }
        case DType::U8: return static_cast<float>(base[elem_offset]);
        case DType::U16: {
            uint16_t v = 0;
            std::memcpy(&v, base + elem_offset * 2, 2);
            return static_cast<float>(v);
        }
        case DType::U32: {
            uint32_t v = 0;
            std::memcpy(&v, base + elem_offset * 4, 4);
            return static_cast<float>(v);
        }
    }
    return 0.0f;
}

int64_t read_i64(const uint8_t* base, DType dt, int64_t elem_offset) noexcept {
    switch (dt) {
        case DType::I64: {
            int64_t v = 0;
            std::memcpy(&v, base + elem_offset * 8, 8);
            return v;
        }
        case DType::I32: {
            int32_t v = 0;
            std::memcpy(&v, base + elem_offset * 4, 4);
            return static_cast<int64_t>(v);
        }
        case DType::U8: return static_cast<int64_t>(base[elem_offset]);
        case DType::U16: {
            uint16_t v = 0;
            std::memcpy(&v, base + elem_offset * 2, 2);
            return static_cast<int64_t>(v);
        }
        case DType::U32: {
            uint32_t v = 0;
            std::memcpy(&v, base + elem_offset * 4, 4);
            return static_cast<int64_t>(v);
        }
        default: return static_cast<int64_t>(read_f32(base, dt, elem_offset));
    }
}

std::vector<float> copy_to_f32(const TensorView& cpu) {
    const int64_t n = cpu.numel();
    if (n <= 0) return {};
    const auto* base = static_cast<const uint8_t*>(cpu.data) + cpu.byte_offset;
    std::vector<float> out(static_cast<size_t>(n));
    if (cpu.is_contiguous() && cpu.dtype == DType::F32) {
        std::memcpy(out.data(), base, static_cast<size_t>(n) * sizeof(float));
        return out;
    }
    if (cpu.is_contiguous()) {
        for (int64_t i = 0; i < n; ++i) out[static_cast<size_t>(i)] = read_f32(base, cpu.dtype, i);
        return out;
    }
    const auto st = effective_strides(cpu);
    iterate_nd(cpu.shape, st, [&](int64_t flat, int64_t off) {
        out[static_cast<size_t>(flat)] = read_f32(base, cpu.dtype, off);
    });
    return out;
}

std::vector<uint8_t> copy_to_u8(const TensorView& cpu, bool float_unit_scale) {
    const int64_t n = cpu.numel();
    if (n <= 0) return {};
    const auto* base = static_cast<const uint8_t*>(cpu.data) + cpu.byte_offset;
    std::vector<uint8_t> out(static_cast<size_t>(n));
    if (cpu.is_contiguous() && cpu.dtype == DType::U8) {
        std::memcpy(out.data(), base, static_cast<size_t>(n));
        return out;
    }
    const bool is_flt = is_floating_dtype(cpu.dtype);
    const auto st = effective_strides(cpu);
    iterate_nd(cpu.shape, st, [&](int64_t flat, int64_t off) {
        if (is_flt) {
            const float f = read_f32(base, cpu.dtype, off);
            out[static_cast<size_t>(flat)] =
                float_unit_scale ? clamp_u8_float(f) : clamp_u8_int(static_cast<int64_t>(f + 0.5f));
        } else {
            out[static_cast<size_t>(flat)] = clamp_u8_int(read_i64(base, cpu.dtype, off));
        }
    });
    return out;
}

std::vector<int32_t> copy_to_i32(const TensorView& cpu) {
    const int64_t n = cpu.numel();
    if (n <= 0) return {};
    const auto* base = static_cast<const uint8_t*>(cpu.data) + cpu.byte_offset;
    std::vector<int32_t> out(static_cast<size_t>(n));
    if (cpu.is_contiguous() && cpu.dtype == DType::I32) {
        std::memcpy(out.data(), base, static_cast<size_t>(n) * sizeof(int32_t));
        return out;
    }
    const auto st = effective_strides(cpu);
    iterate_nd(cpu.shape, st, [&](int64_t flat, int64_t off) {
        out[static_cast<size_t>(flat)] = static_cast<int32_t>(read_i64(base, cpu.dtype, off));
    });
    return out;
}

std::vector<uint16_t> copy_to_u16(const TensorView& cpu) {
    const int64_t n = cpu.numel();
    if (n <= 0) return {};
    const auto* base = static_cast<const uint8_t*>(cpu.data) + cpu.byte_offset;
    std::vector<uint16_t> out(static_cast<size_t>(n));
    if (cpu.is_contiguous() && cpu.dtype == DType::U16) {
        std::memcpy(out.data(), base, static_cast<size_t>(n) * sizeof(uint16_t));
        return out;
    }
    const auto st = effective_strides(cpu);
    iterate_nd(cpu.shape, st, [&](int64_t flat, int64_t off) {
        const int64_t v = read_i64(base, cpu.dtype, off);
        out[static_cast<size_t>(flat)] =
            static_cast<uint16_t>(std::max<int64_t>(0, std::min<int64_t>(65535, v)));
    });
    return out;
}

bool is_image_hwc(const TensorView& tv) {
    if (tv.shape.size() != 3) return false;
    const int64_t c = tv.shape[2];
    if (c != 3 && c != 4) return false;
    return tv.dtype == DType::U8 || (tv.shape[0] != 1 && tv.shape[0] != 3 && tv.shape[0] != 4);
}

int image_channel_axis(const std::vector<int64_t>& shape, bool dtype_u8) {
    const size_t nd = shape.size();
    if (nd < 3) return -1;
    const int64_t last = shape[nd - 1];
    const int64_t c3 = shape[nd - 3];
    if ((last == 3 || last == 4) && (dtype_u8 || (c3 != 1 && c3 != 3 && c3 != 4))) {
        return static_cast<int>(nd - 1);
    }
    if (c3 == 3 || c3 == 4) {
        return static_cast<int>(nd - 3);
    }
    return -1;
}

std::optional<std::vector<int64_t>> dim_sizes_for_kind(int64_t kind, const std::vector<int64_t>& shape,
                                                       bool dtype_u8) {
    if (kind == CALIPER_NET_KIND_IMAGE) {
        const int ch = image_channel_axis(shape, dtype_u8);
        if (ch < 0) return std::nullopt;
        std::vector<int64_t> out;
        out.reserve(shape.size() - 1);
        for (size_t i = 0; i < shape.size(); ++i) {
            if (static_cast<int>(i) != ch) out.push_back(shape[i]);
        }
        return out;
    }
    if (kind == CALIPER_NET_KIND_POINTS) {
        if (shape.empty() || (shape.back() != 2 && shape.back() != 3)) return std::nullopt;
        return std::vector<int64_t>(shape.begin(), shape.end() - 1);
    }
    return shape;
}

PreparedSnapshot prepare_image_rgba(const TensorView& cpu, bool allow_gray, bool raw,
                                    uint32_t* out_source_channels) {
    if (cpu.empty()) throw std::invalid_argument("image: empty tensor");
    if (cpu.shape.size() == 2) {
        if (!allow_gray) throw std::invalid_argument("image: expected (H, W, 3|4) or (3|4, H, W) color image");
        const int64_t h = cpu.shape[0];
        const int64_t w = cpu.shape[1];
        if (h <= 0 || w <= 0) throw std::invalid_argument("image: dimensions must be positive");
        std::vector<uint8_t> g = copy_to_u8(cpu, true);
        PreparedSnapshot s;
        s.kind = CALIPER_NET_KIND_IMAGE;
        s.dtype = CALIPER_NET_DTYPE_U8;
        s.shape = {h, w, 4};
        s.flags = raw ? CALIPER_NET_SNAP_RAW : 0;
        s.data.resize(static_cast<size_t>(h * w * 4));
        for (size_t i = 0; i < g.size(); ++i) {
            s.data[i * 4 + 0] = g[i];
            s.data[i * 4 + 1] = g[i];
            s.data[i * 4 + 2] = g[i];
            s.data[i * 4 + 3] = 255;
        }
        if (out_source_channels) *out_source_channels = 1;
        return s;
    }
    if (cpu.shape.size() == 3) {
        const int ch = image_channel_axis(cpu.shape, cpu.dtype == DType::U8);
        if (ch == 2) {
            if (out_source_channels) *out_source_channels = static_cast<uint32_t>(cpu.shape[2]);
            return make_image_rgba_from_hwc(cpu, raw);
        }
        if (ch == 0) {
            if (out_source_channels) *out_source_channels = static_cast<uint32_t>(cpu.shape[0]);
            return make_image_rgba_from_chw(cpu, raw);
        }
    }
    throw std::invalid_argument(allow_gray ? "image: expected (H, W), (H, W, 3|4), or (3|4, H, W)"
                                           : "image: expected (H, W, 3|4) or (3|4, H, W)");
}

PreparedSnapshot prepare_show(const TensorView& cpu, int32_t colormap, std::optional<double> vmin,
                              std::optional<double> vmax, bool raw) {
    if (cpu.empty()) throw std::invalid_argument("show: empty tensor");
    TensorView t = cpu;
    if (t.shape.empty()) {
        t.shape = {1, 1};
        t.strides = {1, 1};
    } else if (t.shape.size() == 1) {
        const auto st = effective_strides(t);
        t.shape = {1, t.shape[0]};
        t.strides = {st[0] * t.shape[1], st[0]};
    } else if (t.shape.size() == 4) {
        // item 0
        const auto st = effective_strides(t);
        t.shape = {t.shape[1], t.shape[2], t.shape[3]};
        t.strides = {st[1], st[2], st[3]};
    } else if (t.shape.size() > 4) {
        // flatten leading dims into channels
        std::vector<float> flat = copy_to_f32(t);
        const int64_t h = t.shape[t.shape.size() - 2];
        const int64_t w = t.shape[t.shape.size() - 1];
        const int64_t c = static_cast<int64_t>(flat.size()) / (h * w);
        if (c == 1) return make_heatmap_from_f32(flat, h, w, colormap, vmin, vmax, raw);
        return make_mosaic_from_chw(flat, c, h, w, colormap, vmin, vmax, raw);
    }

    if (t.shape.size() == 2) {
        std::vector<float> vals = copy_to_f32(t);
        return make_heatmap_from_f32(vals, t.shape[0], t.shape[1], colormap, vmin, vmax, raw);
    }
    if (is_image_hwc(t)) return make_image_rgba_from_hwc(t, raw);
    const int64_t c = t.shape[0];
    const int64_t h = t.shape[1];
    const int64_t w = t.shape[2];
    if (c == 1) {
        const auto st = effective_strides(t);
        t.shape = {h, w};
        t.strides = {st[1], st[2]};
        std::vector<float> vals = copy_to_f32(t);
        return make_heatmap_from_f32(vals, h, w, colormap, vmin, vmax, raw);
    }
    if (c == 3 || c == 4) return make_image_rgba_from_chw(t, raw);
    std::vector<float> chw = copy_to_f32(t);
    return make_mosaic_from_chw(chw, c, h, w, colormap, vmin, vmax, raw);
}

PreparedSnapshot prepare_points(const TensorView& xyz_cpu, const TensorView* aux_cpu,
                                std::optional<int> classes, int32_t colormap, std::optional<double> vmin,
                                std::optional<double> vmax, bool pad_z_to_3) {
    if (xyz_cpu.shape.size() != 2 || (xyz_cpu.shape[1] != 2 && xyz_cpu.shape[1] != 3))
        throw std::invalid_argument("points: expected an (N, 2) or (N, 3) tensor");
    const int64_t n = xyz_cpu.shape[0];
    const int64_t d = xyz_cpu.shape[1];
    if (n <= 0) throw std::invalid_argument("points: empty point set");

    std::vector<float> coords = copy_to_f32(xyz_cpu);
    std::vector<float> aux_vals;
    if (aux_cpu && !aux_cpu->empty()) {
        if (aux_cpu->numel() != n) throw std::invalid_argument("points: aux count does not match point count");
        aux_vals = copy_to_f32(*aux_cpu);
    }
    if (classes.has_value()) {
        if (*classes < 1) throw std::invalid_argument("points: classes must be >= 1");
        if (aux_vals.empty()) throw std::invalid_argument("points: classes requires labels");
    }

    PreparedSnapshot s;
    s.kind = CALIPER_NET_KIND_POINTS;
    s.dtype = CALIPER_NET_DTYPE_F32;
    s.colormap = colormap;
    s.points_dims = d;
    const uint64_t lcount = classes.has_value() ? static_cast<uint64_t>(*classes) : 0;
    s.label_count = lcount;
    if (!aux_vals.empty() && lcount == 0) range_flags(vmin, vmax, &s.flags, &s.vmin, &s.vmax);

    const int64_t out_d = pad_z_to_3 ? 3 : d;
    s.shape = {n, out_d};
    std::vector<float> payload(static_cast<size_t>(n * out_d), 0.0f);
    double ax_min[3] = {std::numeric_limits<double>::infinity(), std::numeric_limits<double>::infinity(),
                        std::numeric_limits<double>::infinity()};
    double ax_max[3] = {-std::numeric_limits<double>::infinity(), -std::numeric_limits<double>::infinity(),
                        -std::numeric_limits<double>::infinity()};
    bool any_ax[3] = {false, false, false};
    for (int64_t i = 0; i < n; ++i) {
        for (int64_t k = 0; k < d; ++k) {
            const float v = coords[static_cast<size_t>(i * d + k)];
            payload[static_cast<size_t>(i * out_d + k)] = v;
            if (std::isfinite(v)) {
                if (!any_ax[k] || v < ax_min[k]) ax_min[k] = v;
                if (!any_ax[k] || v > ax_max[k]) ax_max[k] = v;
                any_ax[k] = true;
            }
        }
    }
    s.data.resize(payload.size() * sizeof(float));
    std::memcpy(s.data.data(), payload.data(), s.data.size());

    s.stats.assign(8, 0.0);
    if (!aux_vals.empty()) {
        s.has_aux = true;
        s.aux.resize(aux_vals.size() * sizeof(float));
        std::memcpy(s.aux.data(), aux_vals.data(), s.aux.size());
        finite_minmax(aux_vals.data(), aux_vals.size(), &s.stats[0], &s.stats[1]);
    }
    for (int64_t k = 0; k < d; ++k) {
        s.stats[2 + 2 * k] = any_ax[k] ? ax_min[k] : std::nan("");
        s.stats[3 + 2 * k] = any_ax[k] ? ax_max[k] : std::nan("");
    }
    return s;
}

PreparedSnapshot prepare_histogram(const TensorView& vals_cpu, int bins, std::optional<double> lo_opt,
                                   std::optional<double> hi_opt) {
    if (bins < 1 || bins > static_cast<int>(CALIPER_NET_MAX_BINS))
        throw std::invalid_argument("histogram: bins must be in [1, 65536]");
    if (vals_cpu.empty()) throw std::invalid_argument("histogram: empty tensor");
    std::vector<float> vals = copy_to_f32(vals_cpu);
    double lo = 0.0, hi = 0.0;
    finite_minmax(vals.data(), vals.size(), &lo, &hi);
    if (lo_opt.has_value()) {
        if (!std::isfinite(*lo_opt)) throw std::invalid_argument("histogram: min must be finite");
        lo = *lo_opt;
    }
    if (hi_opt.has_value()) {
        if (!std::isfinite(*hi_opt)) throw std::invalid_argument("histogram: max must be finite");
        hi = *hi_opt;
    }
    if (!std::isfinite(lo) || !std::isfinite(hi)) {
        lo = 0.0;
        hi = 1.0;
    }
    if (hi < lo) throw std::invalid_argument("histogram: min must be <= max");
    if (hi == lo) {
        lo -= 1.0;
        hi += 1.0;
    }

    std::vector<float> counts(static_cast<size_t>(bins), 0.0f);
    const double span = hi - lo;
    for (float v : vals) {
        if (!std::isfinite(v)) continue;
        if (v < lo || v > hi) {
            if (lo_opt.has_value() || hi_opt.has_value()) continue;
        }
        int b = static_cast<int>(std::floor((static_cast<double>(v) - lo) * static_cast<double>(bins) / span));
        if (b < 0) b = 0;
        if (b >= bins) b = bins - 1;
        counts[static_cast<size_t>(b)] += 1.0f;
    }

    PreparedSnapshot s;
    s.kind = CALIPER_NET_KIND_HISTOGRAM;
    s.dtype = CALIPER_NET_DTYPE_F32;
    s.shape = {bins};
    s.data.resize(counts.size() * sizeof(float));
    std::memcpy(s.data.data(), counts.data(), s.data.size());
    s.stats = {lo, hi};
    return s;
}

std::vector<std::string> default_dim_names(size_t rank, int64_t kind) {
    if (kind == CALIPER_NET_KIND_POINTS) {
        std::vector<std::string> out;
        if (rank <= 1) return {"point"};
        for (size_t i = 0; i + 1 < rank; ++i) out.push_back("dim" + std::to_string(i));
        out.push_back("point");
        return out;
    }
    if (kind == CALIPER_NET_KIND_IMAGE) {
        if (rank == 2) return {"height", "width"};
        std::vector<std::string> out;
        for (size_t i = 0; i + 2 < rank; ++i) out.push_back("dim" + std::to_string(i));
        out.push_back("height");
        out.push_back("width");
        return out;
    }
    if (rank == 0) return {};
    if (rank == 1) return {"x"};
    if (rank == 2) return {"row", "col"};
    if (rank == 3) return {"channel", "height", "width"};
    if (rank == 4) return {"batch", "channel", "height", "width"};
    std::vector<std::string> out;
    for (size_t i = 0; i < rank; ++i) out.push_back("dim" + std::to_string(i));
    return out;
}

Json auto_default_data_view(const OfferDesc& offer) {
    if (offer.default_view.is_object() && offer.default_view.size() > 0) return offer.default_view;
    if (offer.sources.empty() || offer.kind == CALIPER_NET_KIND_SERIES ||
        offer.kind == CALIPER_NET_KIND_HISTOGRAM)
        return Json::object();
    const SourceDesc& src = offer.sources[0];
    const size_t need = (offer.kind == CALIPER_NET_KIND_POINTS) ? 1 : 2;
    if (src.dims.size() <= need) return Json::object();
    Json dv = Json::object();
    Json idx = Json::object();
    for (size_t i = 0; i + need < src.dims.size(); ++i) idx.set(src.dims[i], int64_t(0));
    dv.set("index", std::move(idx));
    return dv;
}

Json resolve_data_view(const OfferDesc& offer, const Json& request, size_t series_retain) {
    if (!request.is_null() && !request.is_object())
        throw DataViewError("a data view must be a JSON object");

    const Json def = auto_default_data_view(offer);
    Json dv = Json::object();
    for (const char* key : {"source", "index", "reduce", "tile"}) {
        if (request.is_object() && request.find(key)) dv.set(key, *request.find(key));
        else if (def.is_object() && def.find(key)) dv.set(key, *def.find(key));
    }
    Json budget = Json::object();
    if (def.is_object()) {
        if (const Json* db = def.find("budget"); db && db->is_object()) {
            for (const auto& kv : db->members()) budget.set(kv.first, kv.second);
        }
    }
    if (request.is_object()) {
        if (const Json* rb = request.find("budget")) {
            if (!rb->is_null() && !rb->is_object()) throw DataViewError("budget must be an object");
            if (rb->is_object()) {
                for (const auto& kv : rb->members()) budget.set(kv.first, kv.second);
            }
        }
    }

    if (offer.kind == CALIPER_NET_KIND_SERIES) {
        for (const char* k : {"index", "reduce", "tile"}) {
            if (const Json* v = dv.find(k); v && !v->is_null() && !(v->is_object() && v->size() == 0))
                throw DataViewError(std::string("a series takes no ") + k);
        }
        int64_t mb = static_cast<int64_t>(series_retain);
        if (const Json* v = budget.find("max_backfill"); v && !v->is_null()) {
            int64_t x = 0;
            if (!v->is_int() || !v->get_i64(&x) || x < 0)
                throw DataViewError("budget max_backfill must be a non-negative integer");
            mb = std::min<int64_t>(x, static_cast<int64_t>(series_retain));
        }
        Json out = Json::object();
        Json b = Json::object();
        b.set("max_backfill", mb);
        out.set("budget", std::move(b));
        return out;
    }

    if (offer.sources.empty()) throw DataViewError("this view has no source with data yet");
    const SourceDesc* src = &offer.sources[0];
    bool explicit_source = false;
    if (const Json* sv = dv.find("source"); sv && !sv->is_null()) {
        if (!sv->is_string()) throw DataViewError("source must be a string");
        explicit_source = request.is_object() && request.find("source") != nullptr;
        src = nullptr;
        for (const auto& s : offer.sources) {
            if (s.name == sv->as_string()) {
                src = &s;
                break;
            }
        }
        if (!src) throw DataViewError("no source '" + sv->as_string() + "'");
    }

    // If the caller omitted "index", derive the default index for the selected source
    // (dropping any dim that the request tiles or reduces).
    const bool explicit_index = request.is_object() && request.find("index") != nullptr;
    if (!explicit_index) {
        Json auto_idx = Json::object();
        const size_t need = (offer.kind == CALIPER_NET_KIND_POINTS) ? 1 : 2;
        std::string req_tile;
        if (const Json* tv = dv.find("tile"); tv && tv->is_string()) req_tile = tv->as_string();
        const Json* req_red = dv.find("reduce");
        if (src->dims.size() > need) {
            size_t to_index = src->dims.size() - need;
            if (!req_tile.empty() && to_index > 0) --to_index;
            for (size_t i = 0; i < src->dims.size() && auto_idx.size() < to_index; ++i) {
                const std::string& dn = src->dims[i];
                if (dn == req_tile) continue;
                if (req_red && req_red->is_object() && req_red->find(dn)) continue;
                auto_idx.set(dn, int64_t(0));
            }
        }
        if (explicit_source || !req_tile.empty() || (req_red && req_red->is_object() && req_red->size() > 0)) {
            dv.set("index", std::move(auto_idx));
        }
    }

    std::map<std::string, int64_t> sizes;
    for (size_t i = 0; i < src->dims.size(); ++i) sizes[src->dims[i]] = src->sizes[i];

    Json rindex = Json::object();
    if (const Json* iv = dv.find("index"); iv && !iv->is_null()) {
        if (!iv->is_object()) throw DataViewError("index must be an object");
        for (const auto& [dim, sel] : iv->members()) {
            auto sit = sizes.find(dim);
            if (sit == sizes.end()) throw DataViewError("source '" + src->name + "' has no dim '" + dim + "'");
            const int64_t size = sit->second;
            int64_t pos = 0;
            if (sel.is_int() && sel.get_i64(&pos)) {
                if (pos < 0) pos += size;
                if (pos < 0 || pos >= size)
                    throw DataViewError("index out of range for dim '" + dim + "'");
                rindex.set(dim, pos);
            } else if (sel.is_array() && (sel.size() == 2 || sel.size() == 3)) {
                int64_t start = 0, stop = size, step = 1;
                if (!sel.at(0).is_null()) {
                    if (!sel.at(0).is_int() || !sel.at(0).get_i64(&start))
                        throw DataViewError("range start must be an integer or null");
                    if (start < 0) start += size;
                }
                if (!sel.at(1).is_null()) {
                    if (!sel.at(1).is_int() || !sel.at(1).get_i64(&stop))
                        throw DataViewError("range stop must be an integer or null");
                    if (stop < 0) stop += size;
                }
                if (sel.size() == 3 && !sel.at(2).is_null()) {
                    if (!sel.at(2).is_int() || !sel.at(2).get_i64(&step))
                        throw DataViewError("range step must be an integer or null");
                }
                if (step < 1) throw DataViewError("range step must be at least 1");
                start = std::max<int64_t>(0, std::min(start, size));
                stop = std::max<int64_t>(0, std::min(stop, size));
                if (stop <= start) throw DataViewError("range for dim '" + dim + "' selects nothing");
                Json arr = Json::array();
                arr.push(start);
                arr.push(stop);
                arr.push(step);
                rindex.set(dim, std::move(arr));
            } else {
                throw DataViewError("invalid index selector for dim '" + dim + "'");
            }
        }
    }

    Json rreduce = Json::object();
    if (const Json* rv = dv.find("reduce"); rv && !rv->is_null()) {
        if (!rv->is_object()) throw DataViewError("reduce must be an object");
        for (const auto& [dim, opv] : rv->members()) {
            if (!sizes.count(dim)) throw DataViewError("source '" + src->name + "' has no dim '" + dim + "'");
            if (const Json* ix = rindex.find(dim); ix && ix->is_int())
                throw DataViewError("dim '" + dim + "' is indexed with an integer and cannot be reduced");
            if (!opv.is_string() || !valid_reduce_op(opv.as_string()))
                throw DataViewError("invalid reduce op for dim '" + dim + "'");
            rreduce.set(dim, opv.as_string());
        }
    }

    std::vector<std::string> kept;
    for (const auto& d : src->dims) {
        const Json* ix = rindex.find(d);
        if ((ix && ix->is_int()) || rreduce.find(d)) continue;
        kept.push_back(d);
    }

    std::string tile_dim;
    if (const Json* tv = dv.find("tile"); tv && !tv->is_null()) {
        if (offer.kind != CALIPER_NET_KIND_HEATMAP) throw DataViewError("only a heatmap can tile");
        if (!tv->is_string()) throw DataViewError("tile must be a dim name");
        tile_dim = tv->as_string();
        if (std::find(kept.begin(), kept.end(), tile_dim) == kept.end())
            throw DataViewError("tile dim '" + tile_dim + "' is not kept");
    }

    if (offer.kind == CALIPER_NET_KIND_HEATMAP) {
        const size_t need = tile_dim.empty() ? 2 : 3;
        if (kept.size() != need)
            throw DataViewError("heatmap keeps " + std::to_string(need) + " dims, got " +
                                std::to_string(kept.size()));
    } else if (offer.kind == CALIPER_NET_KIND_IMAGE) {
        if (kept.size() != 2) throw DataViewError("image keeps 2 dims");
    } else if (offer.kind == CALIPER_NET_KIND_POINTS) {
        if (kept.size() != 1) throw DataViewError("points keep 1 dim");
    }

    Json rbudget = Json::object();
    if (offer.kind == CALIPER_NET_KIND_HEATMAP || offer.kind == CALIPER_NET_KIND_IMAGE) {
        rbudget.set("max_extent",
                    budget_int(budget, "max_extent", CALIPER_NET_DEFAULT_MAX_EXTENT, CALIPER_NET_LIMIT_MAX_EXTENT));
        if (offer.kind == CALIPER_NET_KIND_HEATMAP) {
            std::string pool = CALIPER_NET_POOL_MEAN;
            if (const Json* pv = budget.find("pool"); pv && !pv->is_null()) {
                if (!pv->is_string() || !valid_pool_op(pv->as_string()))
                    throw DataViewError("budget pool must be mean, max or min");
                pool = pv->as_string();
            }
            rbudget.set("pool", pool);
        }
    } else if (offer.kind == CALIPER_NET_KIND_POINTS) {
        rbudget.set("max_points",
                    budget_int(budget, "max_points", CALIPER_NET_DEFAULT_MAX_POINTS, CALIPER_NET_LIMIT_MAX_POINTS));
    }

    Json out = Json::object();
    out.set("source", src->name);
    out.set("index", std::move(rindex));
    out.set("reduce", std::move(rreduce));
    out.set("budget", std::move(rbudget));
    if (!tile_dim.empty()) out.set("tile", tile_dim);

    (void)compute_layout(*src, offer.kind, out);
    return out;
}

#ifdef __linux__
std::optional<CudaPlan> cuda_heatmap(const SourceDesc& src, int64_t kind, const Json& resolved,
                                     int32_t colormap, std::optional<double> vmin,
                                     std::optional<double> vmax, bool raw) {
    if (kind != CALIPER_NET_KIND_HEATMAP) return {};
    for (auto* key : {"index", "reduce"}) {
        const auto* selection = resolved.find(key);
        if (selection && selection->size()) return {};
    }
    const auto layout = compute_layout(src, kind, resolved);
    for (size_t axis = 0; axis < layout.axes.size(); ++axis) {
        const auto& a = layout.axes.at(axis);
        int64_t count = 0, size = 0;
        a.find("count")->get_i64(&count);
        a.find("size")->get_i64(&size);
        if (count != size) return {};  // Keep the host adaptive pooling rules.
    }
    CudaPlan plan;
    auto& s = plan.meta;
    s.shape = layout.extent;
    s.colormap = colormap;
    range_flags(vmin, vmax, &s.flags, &s.vmin, &s.vmax);
    if (raw) s.flags |= CALIPER_NET_SNAP_RAW;
    s.stats.resize(2);
    if (layout.tile_cols) {
        const auto& tile = resolved.find("tile")->as_string();
        plan.slot.tile_axis = std::find(src.dims.begin(), src.dims.end(), tile) - src.dims.begin();
        plan.slot.rows = layout.tile_rows;
        plan.slot.cols = layout.tile_cols;
    }
    return plan;
}

CudaPlan cuda_points(const TensorView& xyz, const TensorView* aux, const PointsOptions& opts, int32_t cmap) {
    const auto n = xyz.shape[0];
    if (n <= 0) throw std::invalid_argument("points: empty point set");
    const bool labels = aux && !aux->empty();
    if (labels && aux->numel() != n) throw std::invalid_argument("points: aux count does not match point count");
    if (opts.classes && (*opts.classes < 1 || !labels))
        throw std::invalid_argument("points: classes requires labels and a positive class count");
    CudaPlan plan;
    plan.slot.kind = CudaSlot::Kind::Points;
    auto& s = plan.meta;
    s.kind = CALIPER_NET_KIND_POINTS;
    s.shape = {n, 3};
    s.points_dims = xyz.shape[1];
    s.has_aux = labels;
    s.label_count = opts.classes.value_or(0);
    s.colormap = cmap;
    if (labels && !opts.classes) range_flags(opts.vmin, opts.vmax, &s.flags, &s.vmin, &s.vmax);
    s.stats.resize(8);
    return plan;
}

CudaPlan cuda_histogram(const TensorView& tensor, const HistogramOptions& opts) {
    if (opts.bins < 1 || opts.bins > static_cast<int>(CALIPER_NET_MAX_BINS))
        throw std::invalid_argument("histogram: bins must be in [1, 65536]");
    if (tensor.empty()) throw std::invalid_argument("histogram: empty tensor");
    if ((opts.min && !std::isfinite(*opts.min)) || (opts.max && !std::isfinite(*opts.max)) ||
        (opts.min && opts.max && *opts.min > *opts.max))
        throw std::invalid_argument("histogram: invalid range");
    CudaPlan plan;
    plan.meta.kind = CALIPER_NET_KIND_HISTOGRAM;
    plan.meta.shape = {opts.bins};
    plan.meta.stats.resize(2);
    plan.slot.kind = CudaSlot::Kind::Histogram;
    plan.slot.minimum = opts.min;
    plan.slot.maximum = opts.max;
    return plan;
}
#endif

PreparedSnapshot apply_data_view(const TensorView& cpu, const SourceDesc& src, int64_t kind,
                                 const Json& resolved, int32_t colormap, std::optional<double> vmin,
                                 std::optional<double> vmax, bool raw, const TensorView* aux_cpu,
                                 std::optional<int> classes, int hist_bins,
                                 std::optional<double> hist_min, std::optional<double> hist_max) {
    const Json* idx = resolved.find("index");
    const Json* red = resolved.find("reduce");
    const Json* tile_v = resolved.find("tile");
    const std::string tile_dim = (tile_v && tile_v->is_string()) ? tile_v->as_string() : "";
    const Json* budget = resolved.find("budget");

    if (kind == CALIPER_NET_KIND_HISTOGRAM) {
        const bool has_idx = idx && idx->is_object() && idx->size() > 0;
        const bool has_red = red && red->is_object() && red->size() > 0;
        if ((has_idx || has_red) && src.dims.size() == cpu.shape.size() && src.sizes == cpu.shape) {
            const auto st = effective_strides(cpu);
            std::vector<float> cur;
            std::vector<int64_t> cur_shape;
            std::vector<std::string> cur_names;
            slice_and_reduce_f32(cpu, src.dims, src.sizes, st, 0, idx, red, &cur, &cur_shape, &cur_names);
            TensorView sliced = TensorView::from_vector(cur, cur_shape.empty() ? std::vector<int64_t>{1} : cur_shape);
            return prepare_histogram(sliced, hist_bins, hist_min, hist_max);
        }
        return prepare_histogram(cpu, hist_bins, hist_min, hist_max);
    }

    const LayoutResult lay = compute_layout(src, kind, resolved);

    if (kind == CALIPER_NET_KIND_POINTS) {
        const size_t dim_rank = src.dims.size();
        if (dim_rank == 0 || cpu.shape.size() != dim_rank + 1)
            throw DataViewError("points tensor shape does not match source dims");
        const int64_t coords_d = cpu.shape.back();
        if (coords_d != 2 && coords_d != 3)
            throw DataViewError("points tensor last axis must have 2 or 3 coordinates");
        if (lay.extent.size() != 1 || lay.extent[0] < 1)
            throw DataViewError("points layout produced empty extent");
        const auto st = effective_strides(cpu);
        const auto* base = static_cast<const uint8_t*>(cpu.data) + cpu.byte_offset;
        const size_t pt_dim = dim_rank - 1;
        int64_t base_off = 0;
        for (size_t i = 0; i + 1 < dim_rank; ++i) {
            int64_t pos = 0;
            if (idx && idx->find(src.dims[i])) idx->find(src.dims[i])->get_i64(&pos);
            if (pos < 0) pos += src.sizes[i];
            if (pos < 0 || pos >= src.sizes[i])
                throw DataViewError("index out of range for points dim '" + src.dims[i] + "'");
            base_off += pos * st[i];
        }
        int64_t start = 0, stop = src.sizes[pt_dim], step = 1;
        if (idx && idx->find(src.dims[pt_dim]) && idx->find(src.dims[pt_dim])->is_array()) {
            idx->find(src.dims[pt_dim])->at(0).get_i64(&start);
            idx->find(src.dims[pt_dim])->at(1).get_i64(&stop);
            idx->find(src.dims[pt_dim])->at(2).get_i64(&step);
            if (step < 1) throw DataViewError("range step must be at least 1");
            start = std::max<int64_t>(0, std::min(start, src.sizes[pt_dim]));
            stop = std::max<int64_t>(0, std::min(stop, src.sizes[pt_dim]));
            if (stop <= start) throw DataViewError("points range selects nothing");
        }
        const int64_t count = (stop - start + step - 1) / step;
        const int64_t out_n = lay.extent[0];
        std::vector<float> pts(static_cast<size_t>(out_n * coords_d));
        std::vector<float> aux_sampled;
        const bool has_aux = aux_cpu && !aux_cpu->empty();
        std::vector<float> aux_all;
        if (has_aux) aux_all = copy_to_f32(*aux_cpu);
        if (has_aux) aux_sampled.resize(static_cast<size_t>(out_n));

        for (int64_t i = 0; i < out_n; ++i) {
            const int64_t src_idx = start + ((i * count) / out_n) * step;
            const int64_t row_off = base_off + src_idx * st[pt_dim];
            for (int64_t c = 0; c < coords_d; ++c) {
                pts[static_cast<size_t>(i * coords_d + c)] = read_f32(base, cpu.dtype, row_off + c * st[dim_rank]);
            }
            if (has_aux && src_idx < static_cast<int64_t>(aux_all.size())) {
                aux_sampled[static_cast<size_t>(i)] = aux_all[static_cast<size_t>(src_idx)];
            }
        }
        TensorView pts_tv = TensorView::from_vector(pts, {out_n, coords_d});
        TensorView aux_tv;
        if (has_aux) aux_tv = TensorView::from_vector(aux_sampled, {out_n});
        PreparedSnapshot snap =
            prepare_points(pts_tv, has_aux ? &aux_tv : nullptr, classes, colormap, vmin, vmax, false);
        snap.axes = lay.axes;
        return snap;
    }

    if (kind == CALIPER_NET_KIND_IMAGE) {
        if (lay.extent.size() != 2 || lay.extent[0] < 1 || lay.extent[1] < 1)
            throw DataViewError("image layout requires positive 2-D extent");
        const int ch_ax = image_channel_axis(cpu.shape, cpu.dtype == DType::U8);
        if (ch_ax < 0) throw DataViewError("image tensor must have shape (..., H, W, 3|4) or (..., 3|4, H, W)");
        const int64_t channels = cpu.shape[static_cast<size_t>(ch_ax)];
        if (channels != 3 && channels != 4)
            throw DataViewError("image tensor channel axis must be 3 or 4");

        const auto full_st = effective_strides(cpu);
        std::vector<int64_t> non_ch_shape;
        std::vector<int64_t> non_ch_strides;
        non_ch_shape.reserve(cpu.shape.size() - 1);
        non_ch_strides.reserve(cpu.shape.size() - 1);
        for (size_t i = 0; i < cpu.shape.size(); ++i) {
            if (static_cast<int>(i) == ch_ax) continue;
            non_ch_shape.push_back(cpu.shape[i]);
            non_ch_strides.push_back(full_st[i]);
        }
        const int64_t ch_stride = full_st[static_cast<size_t>(ch_ax)];
        if (non_ch_shape != src.sizes || src.dims.size() != src.sizes.size())
            throw DataViewError("image tensor shape does not match source dims");

        const bool has_red = red && red->is_object() && red->size() > 0;
        const bool is_flt = is_floating_dtype(cpu.dtype);
        const int64_t oh = lay.extent[0];
        const int64_t ow = lay.extent[1];
        std::vector<uint8_t> sliced;
        int64_t sh = 0, sw = 0;

        if (!has_red) {
            struct ImgAxis {
                int64_t start = 0;
                int64_t step = 1;
                int64_t len = 0;
                int64_t stride = 0;
            };
            std::vector<ImgAxis> kept_axes;
            int64_t fixed_off = 0;
            for (size_t i = 0; i < src.dims.size(); ++i) {
                const std::string& dn = src.dims[i];
                const int64_t sz = src.sizes[i];
                const Json* sel = idx ? idx->find(dn) : nullptr;
                if (sel && sel->is_int()) {
                    int64_t pos = 0;
                    sel->get_i64(&pos);
                    if (pos < 0) pos += sz;
                    if (pos < 0 || pos >= sz)
                        throw DataViewError("index out of range for image dim '" + dn + "'");
                    fixed_off += pos * non_ch_strides[i];
                    continue;
                }
                int64_t start = 0, stop = sz, step = 1;
                if (sel && sel->is_array() && sel->size() == 3) {
                    sel->at(0).get_i64(&start);
                    sel->at(1).get_i64(&stop);
                    sel->at(2).get_i64(&step);
                    if (step < 1) throw DataViewError("range step must be at least 1");
                    start = std::max<int64_t>(0, std::min(start, sz));
                    stop = std::max<int64_t>(0, std::min(stop, sz));
                    if (stop <= start) throw DataViewError("image range selects nothing");
                }
                const int64_t len = (stop - start + step - 1) / step;
                kept_axes.push_back(ImgAxis{start, step, len, non_ch_strides[i]});
            }
            if (kept_axes.size() != 2) throw DataViewError("image keeps 2 dims");
            sh = kept_axes[0].len;
            sw = kept_axes[1].len;
            sliced.resize(static_cast<size_t>(sh * sw * 4));
            const auto* base = static_cast<const uint8_t*>(cpu.data) + cpu.byte_offset;
            for (int64_t iy = 0; iy < sh; ++iy) {
                const int64_t y_off = fixed_off + (kept_axes[0].start + iy * kept_axes[0].step) * kept_axes[0].stride;
                for (int64_t ix = 0; ix < sw; ++ix) {
                    const int64_t px_off = y_off + (kept_axes[1].start + ix * kept_axes[1].step) * kept_axes[1].stride;
                    uint8_t* dst = sliced.data() + static_cast<size_t>((iy * sw + ix) * 4);
                    for (int64_t c = 0; c < channels; ++c) {
                        const int64_t off = px_off + c * ch_stride;
                        dst[c] = is_flt ? clamp_u8_float(read_f32(base, cpu.dtype, off))
                                        : clamp_u8_int(read_i64(base, cpu.dtype, off));
                    }
                    if (channels == 3) dst[3] = 255;
                }
            }
        } else {
            // Apply index and reductions per channel, then pack RGBA.
            std::vector<std::vector<float>> ch_planes(static_cast<size_t>(channels));
            std::vector<int64_t> cur_shape;
            std::vector<std::string> cur_names;
            for (int64_t c = 0; c < channels; ++c) {
                slice_and_reduce_f32(cpu, src.dims, src.sizes, non_ch_strides, c * ch_stride, idx, red,
                                     &ch_planes[static_cast<size_t>(c)], &cur_shape, &cur_names);
            }
            if (cur_shape.size() != 2) throw DataViewError("image keeps 2 dims after reduction");
            sh = cur_shape[0];
            sw = cur_shape[1];
            sliced.resize(static_cast<size_t>(sh * sw * 4));
            const size_t npix = static_cast<size_t>(sh * sw);
            for (size_t i = 0; i < npix; ++i) {
                uint8_t* dst = sliced.data() + i * 4;
                for (int64_t c = 0; c < channels; ++c) {
                    const float v = ch_planes[static_cast<size_t>(c)][i];
                    dst[c] = is_flt ? clamp_u8_float(v)
                                    : clamp_u8_int(std::isfinite(v) ? static_cast<int64_t>(std::llround(v)) : 0);
                }
                if (channels == 3) dst[3] = 255;
            }
        }

        PreparedSnapshot img;
        img.kind = CALIPER_NET_KIND_IMAGE;
        img.dtype = CALIPER_NET_DTYPE_U8;
        img.flags = raw ? CALIPER_NET_SNAP_RAW : 0;
        img.data = pool_2d_rgba(sliced, sh, sw, oh, ow);
        img.shape = {oh, ow, 4};
        img.axes = lay.axes;
        return img;
    }

    // Heatmap (general N-D index + reduce + optional tile + budget pool).
    if (cpu.shape != src.sizes || src.dims.size() != src.sizes.size())
        throw DataViewError("heatmap tensor shape does not match source dims");
    const auto st = effective_strides(cpu);
    std::vector<float> cur;
    std::vector<int64_t> cur_shape;
    std::vector<std::string> cur_names;
    slice_and_reduce_f32(cpu, src.dims, src.sizes, st, 0, idx, red, &cur, &cur_shape, &cur_names);

    const std::string pool_op =
        (budget && budget->find("pool") && budget->find("pool")->is_string())
            ? budget->find("pool")->as_string()
            : std::string(CALIPER_NET_POOL_MEAN);

    // Step 3: tile or plain 2D + adaptive pool to budget.
    if (!tile_dim.empty()) {
        if (cur_shape.size() != 3) throw DataViewError("tiled heatmap keeps 3 dims");
        // Permute so tile_dim is axis 0.
        auto tit = std::find(cur_names.begin(), cur_names.end(), tile_dim);
        if (tit == cur_names.end()) throw DataViewError("tile dim '" + tile_dim + "' is not kept");
        const size_t t_ax = static_cast<size_t>(tit - cur_names.begin());
        const size_t r_ax = (t_ax == 0) ? 1 : 0;
        const size_t c_ax = (t_ax == 2) ? 1 : 2;
        const int64_t tc = cur_shape[t_ax];
        const int64_t rh = cur_shape[r_ax];
        const int64_t cw = cur_shape[c_ax];
        int64_t out_rh = rh, out_cw = cw;
        lay.axes.at(1).find("size")->get_i64(&out_rh);
        lay.axes.at(2).find("size")->get_i64(&out_cw);
        const int64_t st0 = cur_shape[1] * cur_shape[2];
        const int64_t st1 = cur_shape[2];
        const int64_t st2 = 1;
        const int64_t st_arr[3] = {st0, st1, st2};
        std::vector<float> tiled_chw(static_cast<size_t>(tc * out_rh * out_cw));
        std::vector<float> slice_buf(static_cast<size_t>(rh * cw));
        for (int64_t t = 0; t < tc; ++t) {
            for (int64_t r = 0; r < rh; ++r) {
                for (int64_t c = 0; c < cw; ++c) {
                    const int64_t idx3 = t * st_arr[t_ax] + r * st_arr[r_ax] + c * st_arr[c_ax];
                    slice_buf[static_cast<size_t>(r * cw + c)] = cur[static_cast<size_t>(idx3)];
                }
            }
            std::vector<float> pooled = pool_2d_f32(slice_buf, rh, cw, out_rh, out_cw, pool_op);
            std::memcpy(tiled_chw.data() + static_cast<size_t>(t * out_rh * out_cw), pooled.data(),
                        pooled.size() * sizeof(float));
        }
        PreparedSnapshot snap = make_mosaic_from_chw(tiled_chw, tc, out_rh, out_cw, colormap, vmin, vmax, raw);
        snap.axes = lay.axes;
        snap.tile = lay.tile;
        return snap;
    }

    if (cur_shape.size() != 2 || lay.extent.size() != 2)
        throw DataViewError("heatmap keeps 2 dims, got " + std::to_string(cur_shape.size()));
    const int64_t in_h = cur_shape[0];
    const int64_t in_w = cur_shape[1];
    const int64_t out_h = lay.extent[0];
    const int64_t out_w = lay.extent[1];
    std::vector<float> pooled = pool_2d_f32(cur, in_h, in_w, out_h, out_w, pool_op);
    PreparedSnapshot snap = make_heatmap_from_f32(pooled, out_h, out_w, colormap, vmin, vmax, raw);
    snap.axes = lay.axes;
    return snap;
}

bool valid_view_name(const std::string& name) {
    return !name.empty() && name.size() <= CALIPER_NET_NAME_MAX;
}

bool valid_publish_name(const std::string& name) {
    if (name.empty() || name.size() > CALIPER_NET_TENSOR_NAME_MAX) return false;
    auto is_first = [](char c) {
        return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '_';
    };
    auto is_rest = [&](char c) { return is_first(c) || c == '.' || c == '-'; };
    if (!is_first(name[0])) return false;
    for (size_t i = 1; i < name.size(); ++i)
        if (!is_rest(name[i])) return false;
    return true;
}

}  // namespace detail
}  // namespace caliper
