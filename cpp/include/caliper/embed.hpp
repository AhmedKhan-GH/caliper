#pragma once
// caliper/embed.hpp: thin, header-only C++17 RAII helpers for Caliper::Embed.
//
// Wraps the C ABI of caliper/embed.h, caliper/live.h, and caliper/live_views.h
// alongside Caliper::Caliper (caliper/caliper.hpp) so a C++ host can render
// live views into its own native window or offscreen (including PNG export)
// without linking ImGui, renderer internals, or any image-encoding library.
//
// Ownership and threading follow the underlying C ABI:
// - One live CaliperCore per process at a time (Core is move-only RAII).
// - All Core calls run on the frame thread except api_version(),
//   colormap_lut(), and any-thread service tables from get_service().
#include <caliper/caliper.hpp>
#include <caliper/embed.h>
#include <caliper/live.h>
#include <caliper/live_views.h>
#include <caliper/tensor.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace caliper::embed {

// ---- Free C ABI helpers -----------------------------------------------------

inline uint32_t api_version() noexcept { return caliper_embed_api_version(); }

inline bool colormap_lut(int32_t colormap, std::array<uint32_t, 256>& out) noexcept {
    return caliper_core_colormap_lut(colormap, out.data()) == 1;
}

// ---- Self-contained 8-bit RGBA PNG encoder (RFC 1950 / 1951 / 2083) ---------

namespace detail {

inline uint32_t crc32_update(uint32_t crc, const uint8_t* data, size_t len) noexcept {
    static const std::array<uint32_t, 256> kTable = []() {
        std::array<uint32_t, 256> t{};
        for (uint32_t n = 0; n < 256u; ++n) {
            uint32_t c = n;
            for (int k = 0; k < 8; ++k) {
                c = (c & 1u) ? (0xEDB88320u ^ (c >> 1)) : (c >> 1);
            }
            t[n] = c;
        }
        return t;
    }();
    uint32_t c = crc ^ 0xFFFFFFFFu;
    for (size_t i = 0; i < len; ++i) {
        c = kTable[(c ^ data[i]) & 0xFFu] ^ (c >> 8);
    }
    return c ^ 0xFFFFFFFFu;
}

inline uint32_t adler32(const uint8_t* data, size_t len) noexcept {
    constexpr uint32_t kMod = 65521u;
    uint32_t s1 = 1u;
    uint32_t s2 = 0u;
    size_t i = 0;
    while (i < len) {
        const size_t end = (std::min)(len, i + static_cast<size_t>(4096u));
        for (; i < end; ++i) {
            s1 += data[i];
            s2 += s1;
        }
        s1 %= kMod;
        s2 %= kMod;
    }
    return (s2 << 16) | s1;
}

inline void append_be32(std::vector<uint8_t>& out, uint32_t v) {
    out.push_back(static_cast<uint8_t>((v >> 24) & 0xFFu));
    out.push_back(static_cast<uint8_t>((v >> 16) & 0xFFu));
    out.push_back(static_cast<uint8_t>((v >> 8) & 0xFFu));
    out.push_back(static_cast<uint8_t>(v & 0xFFu));
}

inline void append_png_chunk(std::vector<uint8_t>& out, const char type[4], const uint8_t* data, size_t len) {
    append_be32(out, static_cast<uint32_t>(len));
    const auto* type_bytes = reinterpret_cast<const uint8_t*>(type);
    out.insert(out.end(), type_bytes, type_bytes + 4);
    if (len > 0 && data != nullptr) {
        out.insert(out.end(), data, data + len);
    }
    uint32_t crc = crc32_update(0u, type_bytes, 4u);
    if (len > 0 && data != nullptr) {
        crc = crc32_update(crc, data, len);
    }
    append_be32(out, crc);
}

inline bool to_caliper_dtype(caliper::DType dt, CaliperDType* out) noexcept {
    switch (dt) {
        case caliper::DType::F32:  *out = CALIPER_DT_F32;  return true;
        case caliper::DType::F16:  *out = CALIPER_DT_F16;  return true;
        case caliper::DType::BF16: *out = CALIPER_DT_BF16; return true;
        case caliper::DType::I64:  *out = CALIPER_DT_I64;  return true;
        case caliper::DType::I32:  *out = CALIPER_DT_I32;  return true;
        case caliper::DType::U8:   *out = CALIPER_DT_U8;   return true;
        default:                   return false;
    }
}

inline bool to_caliper_device(caliper::DeviceType dev, CaliperDeviceKind* out) noexcept {
    switch (dev) {
        case caliper::DeviceType::CPU:   *out = CALIPER_DEV_CPU;   return true;
        case caliper::DeviceType::Metal: *out = CALIPER_DEV_METAL; return true;
        case caliper::DeviceType::CUDA:  *out = CALIPER_DEV_CUDA;  return true;
        default:                         return false;
    }
}

inline bool checked_rgba_bytes(int width, int height, size_t* out_bytes, int* out_stride = nullptr) noexcept {
    if (width <= 0 || height <= 0) return false;
    const uint64_t w64 = static_cast<uint64_t>(width);
    const uint64_t h64 = static_cast<uint64_t>(height);
    if (w64 > static_cast<uint64_t>((std::numeric_limits<int>::max)()) / 4ull) return false;
    const uint64_t row64 = w64 * 4ull;
    const uint64_t max_sz = static_cast<uint64_t>((std::numeric_limits<size_t>::max)());
    if (h64 > max_sz / row64) return false;
    *out_bytes = static_cast<size_t>(h64 * row64);
    if (out_stride != nullptr) *out_stride = static_cast<int>(row64);
    return true;
}

inline bool to_caliper_tensor(const caliper::TensorView& tv, CaliperTensor* out, uint64_t* out_offset,
                              std::string* err) {
    CaliperTensor t{};
    t.struct_size = static_cast<uint32_t>(sizeof(CaliperTensor));
    if (!to_caliper_dtype(tv.dtype, &t.dtype)) {
        if (err) *err = std::string("unsupported tensor dtype: ") + caliper::dtype_name(tv.dtype);
        return false;
    }
    if (!to_caliper_device(tv.device.type, &t.device)) {
        if (err) *err = "unsupported tensor device";
        return false;
    }
    if (tv.shape.empty() || tv.shape.size() > 8u) {
        if (err) *err = "tensor ndim must be in 1..8";
        return false;
    }
    t.ndim = static_cast<int32_t>(tv.shape.size());
    for (int32_t i = 0; i < t.ndim; ++i) {
        const int64_t dim = tv.shape[static_cast<size_t>(i)];
        if (dim < 0) {
            if (err) *err = "tensor shape dimensions must be non-negative";
            return false;
        }
        t.shape[i] = dim;
    }
    if (tv.strides.empty()) {
        int64_t st = 1;
        for (int32_t i = t.ndim - 1; i >= 0; --i) {
            t.strides[i] = st;
            const int64_t dim = t.shape[i] == 0 ? 1 : t.shape[i];
            if (st > (std::numeric_limits<int64_t>::max)() / dim) {
                if (err) *err = "tensor stride calculation overflowed int64";
                return false;
            }
            st *= dim;
        }
    } else if (tv.strides.size() != tv.shape.size()) {
        if (err) *err = "tensor strides length does not match shape length";
        return false;
    } else {
        for (int32_t i = 0; i < t.ndim; ++i) {
            t.strides[i] = tv.strides[static_cast<size_t>(i)];
        }
    }
    if (tv.device.is_cpu()) {
        t.data = const_cast<void*>(tv.data);
    } else if (tv.device.is_metal()) {
        t.data = tv.native_handle;
    } else {
        t.data = tv.native_handle != nullptr ? tv.native_handle : const_cast<void*>(tv.data);
    }
    t.device_index = tv.device.index;
    t.stream = nullptr;
    *out = t;
    *out_offset = tv.byte_offset;
    return true;
}

inline bool compute_cpu_f32_minmax(const caliper::TensorView& tv, float* out_min, float* out_max) noexcept {
    if (!tv.device.is_cpu() || tv.dtype != caliper::DType::F32 || tv.data == nullptr || !tv.is_contiguous()) {
        return false;
    }
    const int64_t n = tv.numel();
    if (n <= 0) return false;
    const auto* base = static_cast<const uint8_t*>(tv.data) + tv.byte_offset;
    float lo = std::numeric_limits<float>::infinity();
    float hi = -std::numeric_limits<float>::infinity();
    bool any = false;
    for (int64_t i = 0; i < n; ++i) {
        float v = 0.0f;
        std::memcpy(&v, base + static_cast<size_t>(i) * sizeof(float), sizeof(float));
        if (!std::isfinite(v)) continue;
        if (!any || v < lo) lo = v;
        if (!any || v > hi) hi = v;
        any = true;
    }
    if (!any) {
        *out_min = std::numeric_limits<float>::quiet_NaN();
        *out_max = std::numeric_limits<float>::quiet_NaN();
    } else {
        *out_min = lo;
        *out_max = hi;
    }
    return true;
}

}  // namespace detail

// Encode tightly packed or strided 8-bit RGBA pixels into a standards-compliant
// PNG byte stream using RFC 1950 zlib + RFC 1951 stored deflate blocks.
inline std::vector<uint8_t> encode_png(const uint8_t* rgba, int width, int height, int stride_bytes = 0) {
    if (rgba == nullptr || width <= 0 || height <= 0) return {};
    const uint64_t w64 = static_cast<uint64_t>(width);
    const uint64_t h64 = static_cast<uint64_t>(height);
    if (w64 > 0x7FFFFFFFull / 4ull) return {};
    const size_t row_bytes = static_cast<size_t>(w64 * 4ull);
    if (stride_bytes < 0) return {};
    const size_t stride = stride_bytes == 0 ? row_bytes : static_cast<size_t>(stride_bytes);
    if (stride < row_bytes) return {};

    const uint64_t scanline_bytes = 1ull + static_cast<uint64_t>(row_bytes);
    const uint64_t max_size = static_cast<uint64_t>((std::numeric_limits<size_t>::max)());
    if (h64 > max_size / scanline_bytes) return {};
    const size_t raw_len = static_cast<size_t>(h64 * scanline_bytes);

    std::vector<uint8_t> raw;
    raw.reserve(raw_len);
    for (int y = 0; y < height; ++y) {
        raw.push_back(0x00u);  // PNG filter type 0 (None)
        const uint8_t* row = rgba + static_cast<size_t>(y) * stride;
        raw.insert(raw.end(), row, row + row_bytes);
    }

    constexpr size_t kMaxStoredBlock = 65535u;
    const size_t num_blocks = raw.size() / kMaxStoredBlock + 1u;
    if (raw.size() > max_size - 6u || num_blocks > (max_size - 6u - raw.size()) / 5u) return {};
    std::vector<uint8_t> zlib_stream;
    zlib_stream.reserve(2u + raw.size() + num_blocks * 5u + 4u);
    zlib_stream.push_back(0x78u);  // CMF: deflate, 32 KiB window
    zlib_stream.push_back(0x01u);  // FLG: no dict, fastest level, FCHECK (0x7801 % 31 == 0)

    size_t pos = 0;
    while (pos < raw.size()) {
        const size_t chunk = (std::min)(kMaxStoredBlock, raw.size() - pos);
        const bool is_final = (pos + chunk == raw.size());
        const uint16_t len16 = static_cast<uint16_t>(chunk);
        const uint16_t nlen16 = static_cast<uint16_t>(~len16);
        zlib_stream.push_back(is_final ? 0x01u : 0x00u);
        zlib_stream.push_back(static_cast<uint8_t>(len16 & 0xFFu));
        zlib_stream.push_back(static_cast<uint8_t>((len16 >> 8) & 0xFFu));
        zlib_stream.push_back(static_cast<uint8_t>(nlen16 & 0xFFu));
        zlib_stream.push_back(static_cast<uint8_t>((nlen16 >> 8) & 0xFFu));
        zlib_stream.insert(zlib_stream.end(), raw.data() + pos, raw.data() + pos + chunk);
        pos += chunk;
    }
    detail::append_be32(zlib_stream, detail::adler32(raw.data(), raw.size()));

    std::vector<uint8_t> png;
    png.reserve(8u + 25u + zlib_stream.size() + 24u + 12u);
    static const uint8_t kSignature[8] = {0x89u, 0x50u, 0x4Eu, 0x47u, 0x0Du, 0x0Au, 0x1Au, 0x0Au};
    png.insert(png.end(), kSignature, kSignature + 8);

    std::vector<uint8_t> ihdr;
    ihdr.reserve(13u);
    detail::append_be32(ihdr, static_cast<uint32_t>(width));
    detail::append_be32(ihdr, static_cast<uint32_t>(height));
    ihdr.push_back(8u);  // 8-bit depth
    ihdr.push_back(6u);  // RGBA truecolor with alpha
    ihdr.push_back(0u);  // deflate compression
    ihdr.push_back(0u);  // adaptive filtering
    ihdr.push_back(0u);  // no interlace
    detail::append_png_chunk(png, "IHDR", ihdr.data(), ihdr.size());

    constexpr size_t kMaxIdatChunk = 0x40000000u;
    size_t zpos = 0;
    while (zpos < zlib_stream.size()) {
        const size_t chunk = (std::min)(kMaxIdatChunk, zlib_stream.size() - zpos);
        detail::append_png_chunk(png, "IDAT", zlib_stream.data() + zpos, chunk);
        zpos += chunk;
    }
    detail::append_png_chunk(png, "IEND", nullptr, 0u);
    return png;
}

inline bool write_png(const std::string& path, const uint8_t* rgba, int width, int height,
                      int stride_bytes = 0) {
    if (path.empty()) return false;
    const std::vector<uint8_t> png = encode_png(rgba, width, height, stride_bytes);
    if (png.empty()) return false;
    std::ofstream out(std::filesystem::u8path(path), std::ios::binary | std::ios::trunc);
    if (!out) return false;
    out.write(reinterpret_cast<const char*>(png.data()), static_cast<std::streamsize>(png.size()));
    out.flush();
    return out.good();
}

// ---- RGBA8 image container --------------------------------------------------

struct RgbaImage {
    int width = 0;
    int height = 0;
    std::vector<uint8_t> pixels;

    bool empty() const noexcept {
        size_t need = 0;
        if (!detail::checked_rgba_bytes(width, height, &need)) return true;
        return pixels.size() < need;
    }

    int stride_bytes() const noexcept {
        size_t need = 0;
        int stride = 0;
        return detail::checked_rgba_bytes(width, height, &need, &stride) ? stride : 0;
    }

    size_t pixel_count() const noexcept {
        size_t need = 0;
        return detail::checked_rgba_bytes(width, height, &need) ? (need / 4u) : 0u;
    }

    const uint8_t* data() const noexcept { return pixels.data(); }
    uint8_t* data() noexcept { return pixels.data(); }

    bool save_png(const std::string& path) const {
        if (empty()) return false;
        return write_png(path, pixels.data(), width, height, stride_bytes());
    }
};

// ---- Core & view option structs ---------------------------------------------

struct CoreOptions {
    CaliperRenderer renderer = CALIPER_RENDERER_DEFAULT;
    std::string data_dir;
    std::string instruments_dir;
    std::function<void(int, const char*)> on_log;
    std::function<void(const char*, const char*)> on_crash;
};

struct EmbedViewOptions {
    int32_t colormap = static_cast<int32_t>(caliper::Colormap::Viridis);
    std::string cmap;  // optional colormap name override ("viridis", "magma", ...)
    float vmin = 0.0f;
    float vmax = 1.0f;
    bool raw = false;
    bool wait_gpu = false;
};

struct LiveApplyOptions {
    int32_t colormap = static_cast<int32_t>(caliper::Colormap::Viridis);
    std::string cmap;            // optional colormap name override ("viridis", "magma", ...)
    std::optional<float> vmin;   // unset => auto-range when stats exist or CPU f32 tensor
    std::optional<float> vmax;   // unset => auto-range when stats exist or CPU f32 tensor
    bool raw = false;
    bool wait_gpu = false;
    bool stamp_relative = false;
    uint64_t seq = 0;
    uint64_t stamp_ns = 0;
    std::optional<int64_t> step;
    std::vector<float> stats;    // optional explicit producer stats ([vmin, vmax, ...])
};

struct LivePointsOptions : LiveApplyOptions {
    int32_t points_dims = 3;
    int32_t label_count = 0;
};

namespace detail {

struct CoreCallbackState {
    std::function<void(int, const char*)> on_log;
    std::function<void(const char*, const char*)> on_crash;
};

extern "C" inline void caliper_embed_cpp_log_trampoline(void* userdata, int level, const char* message) noexcept {
    if (userdata == nullptr) return;
    const auto* cb = static_cast<const CoreCallbackState*>(userdata);
    if (!cb->on_log) return;
    try {
        cb->on_log(level, message != nullptr ? message : "");
    } catch (...) {
    }
}

extern "C" inline void caliper_embed_cpp_crash_trampoline(void* userdata, const char* instrument_id,
                                                          const char* fault) noexcept {
    if (userdata == nullptr) return;
    const auto* cb = static_cast<const CoreCallbackState*>(userdata);
    if (!cb->on_crash) return;
    try {
        cb->on_crash(instrument_id != nullptr ? instrument_id : "", fault != nullptr ? fault : "");
    } catch (...) {
    }
}

}  // namespace detail

// ---- Move-only RAII wrapper over CaliperCore* -------------------------------

class Core {
public:
    explicit Core(const CoreOptions& opts = {}) {
        auto created = try_create(opts);
        if (!created) {
            throw std::runtime_error("caliper::embed::Core: caliper_core_create failed");
        }
        *this = std::move(*created);
    }

    static std::optional<Core> try_create(const CoreOptions& opts = {}) {
        std::unique_ptr<detail::CoreCallbackState> cb;
        CaliperCoreDesc desc{};
        desc.struct_size = static_cast<uint32_t>(sizeof(CaliperCoreDesc));
        desc.renderer = opts.renderer;
        desc.data_dir = opts.data_dir.empty() ? nullptr : opts.data_dir.c_str();
        desc.instruments_dir = opts.instruments_dir.empty() ? nullptr : opts.instruments_dir.c_str();
        if (opts.on_log || opts.on_crash) {
            cb = std::make_unique<detail::CoreCallbackState>();
            cb->on_log = opts.on_log;
            cb->on_crash = opts.on_crash;
            desc.userdata = cb.get();
            if (cb->on_log) desc.log_fn = &detail::caliper_embed_cpp_log_trampoline;
            if (cb->on_crash) desc.crash_fn = &detail::caliper_embed_cpp_crash_trampoline;
        }
        CaliperCore* raw_core = caliper_core_create(&desc);
        if (raw_core == nullptr) {
            return std::nullopt;
        }
        return Core(raw_core, std::move(cb));
    }

    Core(const Core&) = delete;
    Core& operator=(const Core&) = delete;

    Core(Core&& other) noexcept
        : core_(other.core_),
          callbacks_(std::move(other.callbacks_)),
          canvas_attached_(other.canvas_attached_),
          canvas_offscreen_(other.canvas_offscreen_),
          live_attached_(other.live_attached_),
          canvas_width_(other.canvas_width_),
          canvas_height_(other.canvas_height_),
          rendered_width_(other.rendered_width_),
          rendered_height_(other.rendered_height_),
          content_scale_(other.content_scale_),
          local_error_(std::move(other.local_error_)) {
        other.core_ = nullptr;
        other.canvas_attached_ = false;
        other.canvas_offscreen_ = false;
        other.live_attached_ = false;
        other.canvas_width_ = 0;
        other.canvas_height_ = 0;
        other.rendered_width_ = 0;
        other.rendered_height_ = 0;
        other.content_scale_ = 1.0f;
    }

    Core& operator=(Core&& other) noexcept {
        if (this != &other) {
            shutdown();
            core_ = other.core_;
            callbacks_ = std::move(other.callbacks_);
            canvas_attached_ = other.canvas_attached_;
            canvas_offscreen_ = other.canvas_offscreen_;
            live_attached_ = other.live_attached_;
            canvas_width_ = other.canvas_width_;
            canvas_height_ = other.canvas_height_;
            rendered_width_ = other.rendered_width_;
            rendered_height_ = other.rendered_height_;
            content_scale_ = other.content_scale_;
            local_error_ = std::move(other.local_error_);
            other.core_ = nullptr;
            other.canvas_attached_ = false;
            other.canvas_offscreen_ = false;
            other.live_attached_ = false;
            other.canvas_width_ = 0;
            other.canvas_height_ = 0;
            other.rendered_width_ = 0;
            other.rendered_height_ = 0;
            other.content_scale_ = 1.0f;
        }
        return *this;
    }

    ~Core() { shutdown(); }

    void shutdown() noexcept {
        if (core_ != nullptr) {
            if (live_attached_) {
                caliper_core_live_detach(core_);
                live_attached_ = false;
            }
            caliper_core_shutdown(core_);
            core_ = nullptr;
        }
        // Destroy callback state strictly after caliper_core_shutdown returns,
        // once worker threads have joined and log/crash sinks are detached.
        callbacks_.reset();
        canvas_attached_ = false;
        canvas_offscreen_ = false;
        canvas_width_ = 0;
        canvas_height_ = 0;
        rendered_width_ = 0;
        rendered_height_ = 0;
        content_scale_ = 1.0f;
        local_error_.clear();
    }

    explicit operator bool() const noexcept { return core_ != nullptr; }
    bool valid() const noexcept { return core_ != nullptr; }
    CaliperCore* raw() noexcept { return core_; }
    const CaliperCore* raw() const noexcept { return core_; }

    // ---- Canvas attachment --------------------------------------------------

    bool attach_window(void* native_view, int width, int height, float content_scale = 1.0f) {
        if (core_ == nullptr) return false;
        local_error_.clear();
        CaliperCanvasDesc desc{};
        desc.struct_size = static_cast<uint32_t>(sizeof(CaliperCanvasDesc));
        desc.mode = CALIPER_CANVAS_WINDOW;
        desc.width = width;
        desc.height = height;
        desc.content_scale = content_scale;
        if (caliper_core_attach_canvas(core_, native_view, &desc) != 1) {
            return false;
        }
        canvas_attached_ = true;
        canvas_offscreen_ = false;
        canvas_width_ = width;
        canvas_height_ = height;
        rendered_width_ = 0;
        rendered_height_ = 0;
        content_scale_ = content_scale > 0.0f ? content_scale : 1.0f;
        return true;
    }

    bool attach_offscreen(int width, int height, float content_scale = 1.0f) {
        if (core_ == nullptr) return false;
        local_error_.clear();
        CaliperCanvasDesc desc{};
        desc.struct_size = static_cast<uint32_t>(sizeof(CaliperCanvasDesc));
        desc.mode = CALIPER_CANVAS_OFFSCREEN;
        desc.width = width;
        desc.height = height;
        desc.content_scale = content_scale;
        if (caliper_core_attach_canvas(core_, nullptr, &desc) != 1) {
            return false;
        }
        canvas_attached_ = true;
        canvas_offscreen_ = true;
        canvas_width_ = width;
        canvas_height_ = height;
        rendered_width_ = 0;
        rendered_height_ = 0;
        content_scale_ = content_scale > 0.0f ? content_scale : 1.0f;
        return true;
    }

    bool canvas_attached() const noexcept { return canvas_attached_; }
    bool is_offscreen() const noexcept { return canvas_attached_ && canvas_offscreen_; }
    int canvas_width() const noexcept { return canvas_width_; }
    int canvas_height() const noexcept { return canvas_height_; }
    float content_scale() const noexcept { return content_scale_; }

    // ---- Frame & input helpers ----------------------------------------------

    void frame() {
        if (core_ == nullptr) return;
        local_error_.clear();
        if (live_attached_) {
            if (caliper_core_live_poll(core_) < 0) {
                live_attached_ = false;
            }
        }
        caliper_core_frame(core_);
        if (canvas_attached_) {
            rendered_width_ = canvas_width_;
            rendered_height_ = canvas_height_;
        }
    }

    void pump_frames(int count) {
        for (int i = 0; i < count; ++i) {
            frame();
        }
    }

    void event(CaliperInputEvent ev) {
        if (core_ == nullptr) return;
        ev.struct_size = static_cast<uint32_t>(sizeof(CaliperInputEvent));
        if (canvas_attached_) {
            if (ev.type == CALIPER_EVENT_RESIZE && ev.width > 0 && ev.height > 0) {
                canvas_width_ = ev.width;
                canvas_height_ = ev.height;
                rendered_width_ = 0;
                rendered_height_ = 0;
            } else if (ev.type == CALIPER_EVENT_CONTENT_SCALE && ev.scale > 0.0f) {
                content_scale_ = ev.scale;
            }
        }
        caliper_core_event(core_, &ev);
    }

    void resize(int width, int height, float scale = 0.0f) {
        if (scale > 0.0f) {
            CaliperInputEvent sc{};
            sc.type = CALIPER_EVENT_CONTENT_SCALE;
            sc.scale = scale;
            event(sc);
        }
        CaliperInputEvent rz{};
        rz.type = CALIPER_EVENT_RESIZE;
        rz.width = width;
        rz.height = height;
        event(rz);
    }

    void mouse_move(float x, float y) {
        CaliperInputEvent ev{};
        ev.type = CALIPER_EVENT_MOUSE_MOVE;
        ev.x = x;
        ev.y = y;
        event(ev);
    }

    void mouse_button(int button, bool down, float x, float y) {
        mouse_move(x, y);
        CaliperInputEvent ev{};
        ev.type = CALIPER_EVENT_MOUSE_BUTTON;
        ev.button = button;
        ev.down = down ? 1 : 0;
        event(ev);
    }

    void mouse_scroll(float dx, float dy) {
        CaliperInputEvent ev{};
        ev.type = CALIPER_EVENT_MOUSE_SCROLL;
        ev.dx = dx;
        ev.dy = dy;
        event(ev);
    }

    void key(int key_code, bool down, uint32_t mods = 0) {
        CaliperInputEvent ev{};
        ev.type = CALIPER_EVENT_KEY;
        ev.key = key_code;
        ev.down = down ? 1 : 0;
        ev.mods = static_cast<int>(mods);
        event(ev);
    }

    void text(uint32_t codepoint) {
        CaliperInputEvent ev{};
        ev.type = CALIPER_EVENT_TEXT;
        ev.codepoint = static_cast<unsigned int>(codepoint);
        event(ev);
    }

    void focus(bool focused) {
        CaliperInputEvent ev{};
        ev.type = CALIPER_EVENT_FOCUS;
        ev.focused = focused ? 1 : 0;
        event(ev);
    }

    // ---- Instruments & services ---------------------------------------------

    bool load_instrument(const std::string& id) {
        if (core_ == nullptr) return false;
        local_error_.clear();
        return caliper_core_load_instrument(core_, id.c_str()) == 1;
    }

    void unload_instrument() {
        if (core_ == nullptr) return;
        local_error_.clear();
        caliper_core_unload_instrument(core_);
    }

    const void* get_service(const std::string& id) const {
        if (core_ == nullptr) return nullptr;
        return caliper_core_get_service(core_, id.c_str());
    }

    std::string last_error() const {
        if (!local_error_.empty()) return local_error_;
        if (core_ == nullptr) return {};
        const char* err = caliper_core_last_error(core_);
        return err != nullptr ? std::string(err) : std::string();
    }

    // ---- Live stream attachment ---------------------------------------------

    bool attach_session(const std::string& session_name) {
        if (core_ == nullptr) return false;
        local_error_.clear();
        if (caliper_core_live_attach(core_, session_name.c_str()) != 1) {
            return false;
        }
        live_attached_ = true;
        return true;
    }

    bool attach_pid(int32_t pid, const std::string& data_root = "") {
        if (core_ == nullptr) return false;
        local_error_.clear();
        const char* root = data_root.empty() ? nullptr : data_root.c_str();
        if (caliper_core_live_attach_pid(core_, pid, root) != 1) {
            return false;
        }
        live_attached_ = true;
        return true;
    }

    bool attach_url(const std::string& url) {
        if (core_ == nullptr) return false;
        local_error_.clear();
        if (caliper_core_live_attach_url(core_, url.c_str()) != 1) {
            return false;
        }
        live_attached_ = true;
        return true;
    }

    bool attach(const caliper::Session& session) {
        if (core_ == nullptr) return false;
        local_error_.clear();
        if (session.serving()) {
            return attach_url(session.stream_url());
        }
        if (session.local_open()) {
            return attach_session(session.local_session());
        }
        local_error_ = "attach: session is neither serving nor locally open";
        return false;
    }

    void detach() {
        if (core_ == nullptr) return;
        local_error_.clear();
        caliper_core_live_detach(core_);
        live_attached_ = false;
    }

    int poll() {
        if (core_ == nullptr) return -1;
        local_error_.clear();
        const int r = caliper_core_live_poll(core_);
        if (r < 0) live_attached_ = false;
        return r;
    }

    bool live_attached() const noexcept { return live_attached_; }

    CaliperLiveStatus live_status(bool reset_window = false) {
        CaliperLiveStatus st{};
        st.struct_size = static_cast<uint32_t>(sizeof(CaliperLiveStatus));
        if (core_ != nullptr) {
            local_error_.clear();
            caliper_core_live_status(core_, &st, reset_window ? 1 : 0);
        }
        return st;
    }

    // ---- Direct in-process views (embed.h & live_views.h) -------------------

    bool view_tensor(const std::string& name, const caliper::TensorView& tensor,
                     const EmbedViewOptions& opts = {}) {
        if (core_ == nullptr) return false;
        local_error_.clear();
        CaliperTensor ct{};
        uint64_t byte_offset = 0;
        if (!detail::to_caliper_tensor(tensor, &ct, &byte_offset, &local_error_)) {
            return false;
        }
        int32_t cmap_id = opts.colormap;
        if (!opts.cmap.empty()) {
            if (!resolve_colormap(opts.cmap, &cmap_id)) return false;
        }
        CaliperViewDesc desc{};
        desc.struct_size = static_cast<uint32_t>(sizeof(CaliperViewDesc));
        desc.name = name.c_str();
        desc.tensor = &ct;
        desc.byte_offset = byte_offset;
        desc.colormap = cmap_id;
        desc.vmin = opts.vmin;
        desc.vmax = opts.vmax;
        desc.flags = (opts.raw ? static_cast<uint32_t>(CALIPER_VIEW_FLAG_RAW) : 0u) |
                     (opts.wait_gpu ? static_cast<uint32_t>(CALIPER_VIEW_FLAG_WAIT_GPU) : 0u);
        return caliper_core_view_tensor(core_, &desc) == 1;
    }

    bool show_heatmap(const std::string& name, const caliper::TensorView& tensor_2d,
                      const LiveApplyOptions& opts = {}) {
        if (core_ == nullptr) return false;
        local_error_.clear();
        CaliperTensor ct{};
        uint64_t byte_offset = 0;
        if (!detail::to_caliper_tensor(tensor_2d, &ct, &byte_offset, &local_error_)) {
            return false;
        }
        CaliperLiveSnapshot snap{};
        std::array<float, 2> auto_stats = {0.0f, 1.0f};
        if (!fill_live_snapshot(&snap, name, CALIPER_LIVE_KIND_HEATMAP, &ct, byte_offset, opts, &tensor_2d,
                                auto_stats.data())) {
            return false;
        }
        return caliper_core_live_apply(core_, &snap) == 1;
    }

    bool show_image(const std::string& name, const caliper::TensorView& rgba_u8,
                    const LiveApplyOptions& opts = {}) {
        if (core_ == nullptr) return false;
        local_error_.clear();
        CaliperTensor ct{};
        uint64_t byte_offset = 0;
        if (!detail::to_caliper_tensor(rgba_u8, &ct, &byte_offset, &local_error_)) {
            return false;
        }
        CaliperLiveSnapshot snap{};
        if (!fill_live_snapshot(&snap, name, CALIPER_LIVE_KIND_IMAGE, &ct, byte_offset, opts, nullptr,
                                nullptr)) {
            return false;
        }
        return caliper_core_live_apply(core_, &snap) == 1;
    }

    bool show_points(const std::string& name, const caliper::TensorView& xyz,
                     const std::optional<caliper::TensorView>& aux = std::nullopt,
                     const LivePointsOptions& opts = {}) {
        if (core_ == nullptr) return false;
        local_error_.clear();

        // Convenience: pad CPU (N, 2) f32 points with z = 0 to (N, 3).
        std::vector<float> padded_xyz;
        caliper::TensorView pts_view = xyz;
        int32_t dims = opts.points_dims;
        if (xyz.device.is_cpu() && xyz.dtype == caliper::DType::F32 && xyz.shape.size() == 2u &&
            xyz.shape[1] == 2 && xyz.shape[0] > 0 && xyz.data != nullptr && xyz.is_contiguous()) {
            const int64_t n = xyz.shape[0];
            if (static_cast<uint64_t>(n) > static_cast<uint64_t>(padded_xyz.max_size() / 3u)) {
                local_error_ = "show_points: point count overflowed size_t";
                return false;
            }
            padded_xyz.assign(static_cast<size_t>(n) * 3u, 0.0f);
            const auto* src = static_cast<const uint8_t*>(xyz.data) + xyz.byte_offset;
            for (int64_t i = 0; i < n; ++i) {
                float xy[2] = {0.0f, 0.0f};
                std::memcpy(xy, src + static_cast<size_t>(i) * 2u * sizeof(float), 2u * sizeof(float));
                padded_xyz[static_cast<size_t>(i) * 3u + 0u] = xy[0];
                padded_xyz[static_cast<size_t>(i) * 3u + 1u] = xy[1];
            }
            pts_view = caliper::TensorView::from_cpu(padded_xyz.data(), caliper::DType::F32, {n, 3});
            if (dims == 3) dims = 2;
        }

        CaliperTensor ct{};
        uint64_t byte_offset = 0;
        if (!detail::to_caliper_tensor(pts_view, &ct, &byte_offset, &local_error_)) {
            return false;
        }

        CaliperTensor aux_ct{};
        uint64_t aux_offset = 0;
        const caliper::TensorView* range_src = nullptr;
        if (aux.has_value()) {
            if (!detail::to_caliper_tensor(*aux, &aux_ct, &aux_offset, &local_error_)) {
                return false;
            }
            if (opts.label_count == 0) {
                range_src = &(*aux);
            }
        }

        CaliperLiveSnapshot snap{};
        std::array<float, 2> auto_stats = {0.0f, 1.0f};
        if (!fill_live_snapshot(&snap, name, CALIPER_LIVE_KIND_POINTS, &ct, byte_offset, opts, range_src,
                                auto_stats.data())) {
            return false;
        }
        if (aux.has_value()) {
            snap.aux = &aux_ct;
            snap.aux_offset = aux_offset;
        }
        snap.points_dims = dims;
        snap.label_count = opts.label_count;
        return caliper_core_live_apply(core_, &snap) == 1;
    }

    bool show_series(const std::string& name, const caliper::TensorView& values_1d,
                     uint64_t series_total = 0, const LiveApplyOptions& opts = {}) {
        if (core_ == nullptr) return false;
        local_error_.clear();
        CaliperTensor ct{};
        uint64_t byte_offset = 0;
        if (!detail::to_caliper_tensor(values_1d, &ct, &byte_offset, &local_error_)) {
            return false;
        }
        CaliperLiveSnapshot snap{};
        if (!fill_live_snapshot(&snap, name, CALIPER_LIVE_KIND_SERIES, &ct, byte_offset, opts, nullptr,
                                nullptr)) {
            return false;
        }
        if (series_total == 0 && values_1d.shape.size() == 1u && values_1d.shape[0] > 0) {
            snap.series_total = static_cast<uint64_t>(values_1d.shape[0]);
        } else {
            snap.series_total = series_total;
        }
        return caliper_core_live_apply(core_, &snap) == 1;
    }

    bool show_histogram(const std::string& name, const caliper::TensorView& bins_1d, float lo, float hi,
                        const LiveApplyOptions& opts = {}) {
        if (core_ == nullptr) return false;
        local_error_.clear();
        CaliperTensor ct{};
        uint64_t byte_offset = 0;
        if (!detail::to_caliper_tensor(bins_1d, &ct, &byte_offset, &local_error_)) {
            return false;
        }
        CaliperLiveSnapshot snap{};
        if (!fill_live_snapshot(&snap, name, CALIPER_LIVE_KIND_HISTOGRAM, &ct, byte_offset, opts, nullptr,
                                nullptr)) {
            return false;
        }
        const float range_stats[2] = {lo, hi};
        snap.stats = range_stats;
        snap.stats_count = 2;
        return caliper_core_live_apply(core_, &snap) == 1;
    }

    // ---- Readback, inspection & PNG export ----------------------------------

    RgbaImage read_pixels() const {
        if (core_ == nullptr || !canvas_attached_ || !canvas_offscreen_) {
            local_error_ = "read_pixels: requires an attached offscreen canvas";
            return {};
        }
        if (rendered_width_ <= 0 || rendered_height_ <= 0) {
            local_error_ = "caliper::embed::Core::read_pixels: no frame rendered since attach or resize";
            return {};
        }
        size_t total_bytes = 0;
        int stride = 0;
        if (!detail::checked_rgba_bytes(rendered_width_, rendered_height_, &total_bytes, &stride)) {
            local_error_ = "read_pixels: frame dimensions overflowed buffer size";
            return {};
        }
        local_error_.clear();
        RgbaImage img;
        img.width = rendered_width_;
        img.height = rendered_height_;
        img.pixels.resize(total_bytes, 0u);
        if (caliper_core_read_pixels(core_, img.pixels.data(), stride) != 1) {
            return {};
        }
        return img;
    }

    bool render_png(const std::string& path, int settle_frames = 3) {
        if (core_ == nullptr || !canvas_attached_ || !canvas_offscreen_) {
            local_error_ = "render_png: requires an attached offscreen canvas";
            return false;
        }
        if (settle_frames > 0) {
            pump_frames(settle_frames);
        }
        const RgbaImage img = read_pixels();
        if (img.empty()) {
            if (last_error().empty()) local_error_ = "render_png: read_pixels returned empty image";
            return false;
        }
        if (!img.save_png(path)) {
            local_error_ = "render_png: failed to write PNG file '" + path + "'";
            return false;
        }
        return true;
    }

    std::optional<CaliperViewInfo> view_info(const std::string& name) const {
        if (core_ == nullptr) return std::nullopt;
        local_error_.clear();
        CaliperViewInfo vi{};
        vi.struct_size = static_cast<uint32_t>(sizeof(CaliperViewInfo));
        if (caliper_core_view_info(core_, name.c_str(), &vi) != 1) {
            return std::nullopt;
        }
        return vi;
    }

    RgbaImage view_readback(const std::string& name) const {
        const auto info = view_info(name);
        if (!info || info->width <= 0 || info->height <= 0) return {};
        size_t total_bytes = 0;
        if (!detail::checked_rgba_bytes(info->width, info->height, &total_bytes)) return {};
        RgbaImage img;
        img.width = info->width;
        img.height = info->height;
        img.pixels.resize(total_bytes, 0u);
        if (caliper_core_view_readback(core_, name.c_str(), img.pixels.data(), img.pixels.size()) != 1) {
            return {};
        }
        return img;
    }

    std::optional<CaliperLiveViewInfo> live_view_info(const std::string& name) const {
        if (core_ == nullptr) return std::nullopt;
        local_error_.clear();
        CaliperLiveViewInfo vi{};
        vi.struct_size = static_cast<uint32_t>(sizeof(CaliperLiveViewInfo));
        if (caliper_core_live_view_info(core_, name.c_str(), &vi) != 1) {
            return std::nullopt;
        }
        return vi;
    }

    RgbaImage live_view_readback(const std::string& name) const {
        const auto info = live_view_info(name);
        if (!info || info->width <= 0 || info->height <= 0) return {};
        size_t total_bytes = 0;
        if (!detail::checked_rgba_bytes(info->width, info->height, &total_bytes)) return {};
        RgbaImage img;
        img.width = info->width;
        img.height = info->height;
        img.pixels.resize(total_bytes, 0u);
        if (caliper_core_live_view_readback(core_, name.c_str(), img.pixels.data(), img.pixels.size()) != 1) {
            return {};
        }
        return img;
    }

    std::vector<float> live_view_values(const std::string& name) const {
        if (core_ == nullptr) return {};
        local_error_.clear();
        size_t count = 0;
        if (caliper_core_live_view_values(core_, name.c_str(), nullptr, 0u, &count) != 1 || count == 0u) {
            return {};
        }
        std::vector<float> values(count, 0.0f);
        size_t actual = 0;
        if (caliper_core_live_view_values(core_, name.c_str(), values.data(), values.size(), &actual) != 1) {
            return {};
        }
        values.resize((std::min)(actual, values.size()));
        return values;
    }

    bool live_view_read_done(const std::string& name) const {
        if (core_ == nullptr) return true;
        return caliper_core_live_view_read_done(core_, name.c_str()) == 1;
    }

    void set_paused(bool paused_state) {
        if (core_ != nullptr) {
            caliper_core_live_set_paused(core_, paused_state ? 1 : 0);
        }
    }

    bool paused() const { return core_ != nullptr && caliper_core_live_paused(core_) == 1; }

    bool remove_view(const std::string& name) {
        if (core_ == nullptr) return false;
        local_error_.clear();
        return caliper_core_view_remove(core_, name.c_str()) == 1;
    }

    bool remove_live_view(const std::string& name) {
        if (core_ == nullptr) return false;
        local_error_.clear();
        return caliper_core_live_view_remove(core_, name.c_str()) == 1;
    }

    int view_count() const { return core_ != nullptr ? caliper_core_view_count(core_) : 0; }

    int live_view_count() const { return core_ != nullptr ? caliper_core_live_view_count(core_) : 0; }

private:
    Core(CaliperCore* raw_core, std::unique_ptr<detail::CoreCallbackState> callbacks) noexcept
        : core_(raw_core), callbacks_(std::move(callbacks)) {}

    bool resolve_colormap(const std::string& cmap_name, int32_t* out) {
        try {
            *out = caliper::colormap_index(cmap_name);
            return true;
        } catch (const std::exception& e) {
            local_error_ = e.what();
            return false;
        }
    }

    bool fill_live_snapshot(CaliperLiveSnapshot* snap, const std::string& name, int32_t kind,
                            const CaliperTensor* data, uint64_t data_offset, const LiveApplyOptions& opts,
                            const caliper::TensorView* auto_range_src, float* auto_stats_buf) {
        int32_t cmap_id = opts.colormap;
        if (!opts.cmap.empty()) {
            if (!resolve_colormap(opts.cmap, &cmap_id)) return false;
        }

        snap->struct_size = static_cast<uint32_t>(sizeof(CaliperLiveSnapshot));
        snap->name = name.c_str();
        snap->kind = kind;
        snap->data = data;
        snap->data_offset = data_offset;
        snap->aux = nullptr;
        snap->aux_offset = 0;
        snap->stats = opts.stats.empty() ? nullptr : opts.stats.data();
        snap->stats_count = static_cast<int32_t>(opts.stats.size());
        snap->colormap = cmap_id;
        snap->vmin = opts.vmin.value_or(0.0f);
        snap->vmax = opts.vmax.value_or(1.0f);
        snap->flags = 0u;
        if (opts.raw) snap->flags |= CALIPER_LIVE_APPLY_RAW;
        if (opts.wait_gpu) snap->flags |= CALIPER_LIVE_APPLY_WAIT_GPU;
        if (opts.stamp_relative) snap->flags |= CALIPER_LIVE_APPLY_STAMP_RELATIVE;
        snap->series_total = 0;
        snap->points_dims = 3;
        snap->label_count = 0;
        snap->seq = opts.seq;
        snap->stamp_ns = opts.stamp_ns;
        if (opts.step.has_value()) {
            snap->flags |= CALIPER_LIVE_APPLY_HAS_STEP;
            snap->step = *opts.step;
        } else {
            snap->step = 0;
        }

        const bool want_auto_min = !opts.vmin.has_value();
        const bool want_auto_max = !opts.vmax.has_value();
        if (auto_range_src != nullptr && (want_auto_min || want_auto_max)) {
            bool have_stats = !opts.stats.empty();
            if (!have_stats && auto_stats_buf != nullptr &&
                detail::compute_cpu_f32_minmax(*auto_range_src, &auto_stats_buf[0], &auto_stats_buf[1])) {
                snap->stats = auto_stats_buf;
                snap->stats_count = 2;
                have_stats = true;
            }
            if (have_stats) {
                if (want_auto_min && snap->stats_count >= 1) snap->flags |= CALIPER_LIVE_APPLY_AUTO_VMIN;
                if (want_auto_max && snap->stats_count >= 2) snap->flags |= CALIPER_LIVE_APPLY_AUTO_VMAX;
            }
        }
        return true;
    }

    CaliperCore* core_ = nullptr;
    std::unique_ptr<detail::CoreCallbackState> callbacks_;
    bool canvas_attached_ = false;
    bool canvas_offscreen_ = false;
    bool live_attached_ = false;
    int canvas_width_ = 0;
    int canvas_height_ = 0;
    int rendered_width_ = 0;
    int rendered_height_ = 0;
    float content_scale_ = 1.0f;
    mutable std::string local_error_;
};

}  // namespace caliper::embed
