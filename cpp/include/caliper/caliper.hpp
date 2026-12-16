#pragma once
// caliper/caliper.hpp: public C++17 sending API for Caliper (Caliper::Caliper).
//
// Headless, pure C++17, zero GPU, window, or LibTorch headers. All internal
// transport, protocol, and optional lazy GPU-producer state sits behind PIMPL
// boundaries in libcaliper_cpp.
#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

#if defined(_WIN32)
#  if defined(CALIPER_CPP_EXPORTS)
#    define CALIPER_CPP_API __declspec(dllexport)
#    define CALIPER_CPP_EXTERN_TEMPLATE_API
#  else
#    define CALIPER_CPP_API __declspec(dllimport)
#    define CALIPER_CPP_EXTERN_TEMPLATE_API __declspec(dllimport)
#  endif
#else
#  define CALIPER_CPP_API __attribute__((visibility("default")))
#  define CALIPER_CPP_EXTERN_TEMPLATE_API __attribute__((visibility("default")))
#endif

namespace caliper {

constexpr size_t kSeriesLocalCapacity = 4096;
constexpr size_t kSeriesNetworkRetain = size_t(1) << 20;
constexpr double kDefaultRateHz = 60.0;
constexpr int kDefaultMaxConnections = 64;
constexpr int kDefaultHistogramBins = 64;
constexpr int kDefaultWaitConnectedMs = 10000;
constexpr int kAudioMinSampleRateHz = 8000;
constexpr int kAudioMaxSampleRateHz = 192000;
constexpr int kAudioMaxChannels = 2;
constexpr size_t kAudioMaxFrames = 16760832;
constexpr size_t kAudioMaxBytes = 67043328;
constexpr size_t kViewNameMaxBytes = 63;

// ---- Tensor types and views -------------------------------------------------

enum class DType : uint8_t {
    F32 = 0,
    F16 = 1,
    BF16 = 2,
    I64 = 3,
    I32 = 4,
    U8 = 5,
    U16 = 6,
    U32 = 7,
};

CALIPER_CPP_API size_t dtype_size(DType dt) noexcept;
CALIPER_CPP_API const char* dtype_name(DType dt) noexcept;

enum class DeviceType : uint8_t {
    CPU = 0,
    Metal = 1,
    CUDA = 2,
};

struct Device {
    DeviceType type = DeviceType::CPU;
    int index = 0;

    static Device cpu() noexcept { return Device{DeviceType::CPU, 0}; }
    static Device metal(int idx = 0) noexcept { return Device{DeviceType::Metal, idx}; }
    static Device cuda(int idx = 0) noexcept { return Device{DeviceType::CUDA, idx}; }

    bool is_cpu() const noexcept { return type == DeviceType::CPU; }
    bool is_metal() const noexcept { return type == DeviceType::Metal; }
    bool is_cuda() const noexcept { return type == DeviceType::CUDA; }

    bool operator==(const Device& o) const noexcept { return type == o.type && index == o.index; }
    bool operator!=(const Device& o) const noexcept { return !(*this == o); }
};

struct TensorView {
    const void* data = nullptr;              // host pointer for CPU tensors
    void* native_handle = nullptr;           // e.g. id<MTLBuffer> for Metal tensors
    uint64_t byte_offset = 0;                // byte offset into data / native_handle
    DType dtype = DType::F32;
    std::vector<int64_t> shape;
    std::vector<int64_t> strides;            // in elements; empty means C-contiguous
    Device device = Device::cpu();
    std::shared_ptr<const void> owner;       // keeps backing storage alive
    std::function<TensorView()> to_cpu;      // optional lazy CPU staging callback for GPU tensors

    int64_t numel() const noexcept {
        if (shape.empty()) return 1;
        int64_t n = 1;
        for (int64_t d : shape) {
            if (d <= 0) return 0;
            n *= d;
        }
        return n;
    }

    size_t nbytes() const noexcept {
        const int64_t n = numel();
        return n > 0 ? static_cast<size_t>(n) * dtype_size(dtype) : 0;
    }

    bool empty() const noexcept { return numel() == 0; }
    size_t ndim() const noexcept { return shape.size(); }

    bool is_contiguous() const noexcept {
        if (strides.empty()) return true;
        if (strides.size() != shape.size()) return false;
        int64_t expected = 1;
        for (size_t k = shape.size(); k-- > 0;) {
            if (shape[k] != 1 && strides[k] != expected) return false;
            expected *= shape[k];
        }
        return true;
    }

    static TensorView from_cpu(const void* ptr, DType dt, std::vector<int64_t> shape,
                               std::vector<int64_t> strides = {},
                               std::shared_ptr<const void> owner = {}) {
        TensorView tv;
        tv.data = ptr;
        tv.dtype = dt;
        tv.shape = std::move(shape);
        tv.strides = std::move(strides);
        tv.device = Device::cpu();
        tv.owner = std::move(owner);
        return tv;
    }

    static TensorView from_metal(void* mtl_buffer, uint64_t byte_offset, DType dt,
                                 std::vector<int64_t> shape, std::vector<int64_t> strides = {},
                                 std::shared_ptr<const void> owner = {},
                                 std::function<TensorView()> to_cpu = {}) {
        TensorView tv;
        tv.native_handle = mtl_buffer;
        tv.byte_offset = byte_offset;
        tv.dtype = dt;
        tv.shape = std::move(shape);
        tv.strides = std::move(strides);
        tv.device = Device::metal();
        tv.owner = std::move(owner);
        tv.to_cpu = std::move(to_cpu);
        return tv;
    }

    static TensorView from_vector(const std::vector<float>& v, std::vector<int64_t> shape = {}) {
        if (shape.empty()) shape = {static_cast<int64_t>(v.size())};
        return from_cpu(v.data(), DType::F32, std::move(shape));
    }

    static TensorView from_vector(const std::vector<int32_t>& v, std::vector<int64_t> shape = {}) {
        if (shape.empty()) shape = {static_cast<int64_t>(v.size())};
        return from_cpu(v.data(), DType::I32, std::move(shape));
    }

    static TensorView from_vector(const std::vector<uint8_t>& v, std::vector<int64_t> shape = {}) {
        if (shape.empty()) shape = {static_cast<int64_t>(v.size())};
        return from_cpu(v.data(), DType::U8, std::move(shape));
    }
};

// ---- Colormaps and view options ---------------------------------------------

enum class Colormap : int32_t {
    Viridis = 0,
    Magma = 1,
    RdBu = 2,
    Greys = 3,
    Cividis = 4,
    Inferno = 5,
    Plasma = 6,
    Turbo = 7,
    Twilight = 8,
    Coolwarm = 9,
    Batlow = 10,
    Vik = 11,
    Roma = 12,
    Oslo = 13,
    Lajolla = 14,
    Berlin = 15,
};

CALIPER_CPP_API int32_t colormap_index(const std::string& name);

enum class ViewKind : int32_t {
    Heatmap = 1,
    Image = 2,
    Points = 3,
    Series = 4,
    Histogram = 5,
    Scene = 6,
    Audio = 9,
};

struct ShowOptions {
    std::string cmap = "viridis";
    std::optional<double> vmin;
    std::optional<double> vmax;
    bool raw = false;
    std::optional<double> rate_hz;
    std::vector<std::string> dims;
    std::string data_view_json;
    std::string items;
    std::map<std::string, std::string> dim_items;
};

struct PointsOptions {
    std::optional<int> classes;
    std::string cmap = "viridis";
    std::optional<double> vmin;
    std::optional<double> vmax;
    std::optional<double> rate_hz;
    std::string items;
};

struct SeriesOptions {
    std::optional<double> rate_hz;
    std::string items;
};

struct HistogramOptions {
    int bins = kDefaultHistogramBins;
    std::optional<double> min;
    std::optional<double> max;
    std::optional<double> rate_hz;
};

struct AudioOptions {
    std::optional<double> rate_hz;
};

struct OfferSource {
    std::string name;
    std::vector<std::string> dims;
    std::vector<int64_t> sizes;
    std::optional<DType> dtype;
    std::function<TensorView()> getter;
};

struct OfferOptions {
    ViewKind kind = ViewKind::Heatmap;
    std::string cmap = "viridis";
    std::optional<double> vmin;
    std::optional<double> vmax;
    std::optional<double> rate_hz;
    std::string default_data_view_json;
    std::map<std::string, std::string> dim_items;
};

// ---- Transport options ------------------------------------------------------

struct LocalOptions {
    std::string session;
    std::string script;
    std::string data_dir;
    bool write_session_file = true;
};

struct ServeOptions {
    uint16_t port = 0;
    std::string token;
    std::string script;
    std::string session_id;
    bool control = true;
    bool programs = true;
    int max_connections = kDefaultMaxConnections;
    size_t series_retain = kSeriesNetworkRetain;
    std::string assets_dir;
    std::optional<bool> audio;
};

struct ConnectOptions {
    std::string token;
    std::string script;
    std::string session_id;
    bool control = true;
    bool programs = true;
    size_t series_retain = kSeriesNetworkRetain;
    std::optional<bool> audio;
};

// ---- Run control and linked selection ---------------------------------------

struct ParamOptions {
    std::optional<double> min;
    std::optional<double> max;
    bool log = false;
    std::vector<std::string> choices;
    std::string help;
};

struct ActionOptions {
    std::string help;
};

struct ItemSpaceOptions {
    std::function<void(const std::vector<int64_t>&)> on_select;
    std::function<std::string(const std::vector<int64_t>&)> details_json;
};

class Session;

namespace detail {
struct SessionImpl;
struct ParamImpl;
struct ActionImpl;
struct ItemSpaceImpl;
struct SceneImpl;
class WeakSession;
class SessionLease;
}  // namespace detail

template <typename T>
class ParamHandle {
public:
    ParamHandle() = default;
    explicit ParamHandle(std::shared_ptr<detail::ParamImpl> impl) : impl_(std::move(impl)) {}

    std::string name() const;
    T value() const;
    std::optional<T> pending() const;
    T set(const T& v);
    bool remove();
    uint64_t version() const;
    bool removed() const;
    explicit operator bool() const noexcept { return static_cast<bool>(impl_); }

private:
    std::shared_ptr<detail::ParamImpl> impl_;
};

class CALIPER_CPP_API ActionHandle {
public:
    ActionHandle() = default;
    explicit ActionHandle(std::shared_ptr<detail::ActionImpl> impl) : impl_(std::move(impl)) {}

    std::string name() const;
    std::string operator()() const;
    bool remove();
    bool removed() const;
    explicit operator bool() const noexcept { return static_cast<bool>(impl_); }

private:
    std::shared_ptr<detail::ActionImpl> impl_;
};

class CALIPER_CPP_API ItemSpace {
public:
    ItemSpace() = default;
    explicit ItemSpace(std::shared_ptr<detail::ItemSpaceImpl> impl) : impl_(std::move(impl)) {}

    std::string name() const;
    std::vector<int64_t> selection() const;
    bool truncated() const;
    std::vector<int64_t> select(const std::vector<int64_t>& items);
    void clear();
    explicit operator bool() const noexcept { return static_cast<bool>(impl_); }

private:
    std::shared_ptr<detail::ItemSpaceImpl> impl_;
};

// ---- Scenes (3.2 piece form) ------------------------------------------------

struct SceneOptions {
    bool is_3d = true;
    std::string up;
    std::string units = "m";
    std::optional<double> rate_hz;
    std::string view_camera_json;
};

struct SceneBoxesOptions {
    std::optional<TensorView> rotations;
    std::optional<TensorView> colors;
    std::optional<std::array<uint8_t, 4>> color;
    std::optional<TensorView> class_ids;
    std::vector<std::string> labels;
    bool fill = false;
    std::optional<double> width;
    bool is_static = false;
    std::optional<double> rate_hz;
};

struct ScenePointsOptions {
    std::optional<TensorView> colors;
    std::optional<TensorView> values;
    std::optional<TensorView> class_ids;
    std::optional<TensorView> radii;
    std::optional<std::array<uint8_t, 4>> color;
    std::optional<double> radius;
    std::vector<std::string> labels;
    std::string cmap = "viridis";
    std::optional<double> vmin;
    std::optional<double> vmax;
    bool is_static = false;
    std::optional<double> rate_hz;
};

struct SceneLinesOptions {
    std::string mode = "segments";
    std::optional<TensorView> strip_lengths;
    std::optional<TensorView> indices;
    std::optional<TensorView> colors;
    std::optional<TensorView> values;
    std::string color_per;
    std::optional<std::array<uint8_t, 4>> color;
    std::optional<double> width;
    std::string cmap = "viridis";
    std::optional<double> vmin;
    std::optional<double> vmax;
    bool is_static = false;
    std::optional<double> rate_hz;
};

struct SceneArrowsOptions {
    std::optional<TensorView> colors;
    std::optional<TensorView> values;
    std::optional<std::array<uint8_t, 4>> color;
    std::optional<double> width;
    std::string cmap = "viridis";
    std::optional<double> vmin;
    std::optional<double> vmax;
    bool is_static = false;
    std::optional<double> rate_hz;
};

struct SceneMeshOptions {
    std::optional<TensorView> indices;
    std::optional<TensorView> normals;
    std::optional<TensorView> colors;
    std::optional<TensorView> values;
    std::optional<TensorView> uvs;
    std::optional<TensorView> texture;
    std::optional<std::array<uint8_t, 4>> color;
    std::string cmap = "viridis";
    std::optional<double> vmin;
    std::optional<double> vmax;
    bool is_static = false;
    std::optional<double> rate_hz;
};

struct SceneImageOptions {
    double opacity = 1.0;
    bool is_static = false;
    std::optional<double> rate_hz;
};

struct SceneDepthOptions {
    std::optional<double> scale;
    bool cloud = false;
    std::string cmap = "viridis";
    std::optional<double> vmin;
    std::optional<double> vmax;
    bool is_static = false;
    std::optional<double> rate_hz;
};

struct SceneSegmentationOptions {
    double opacity = 0.6;
    bool is_static = false;
    std::optional<double> rate_hz;
};

struct SceneCameraOptions {
    double fx = 0.0;
    double fy = 0.0;
    double cx = 0.0;
    double cy = 0.0;
    int width = 0;
    int height = 0;
    std::string convention = "rdf";
    std::optional<double> plane_distance;
    bool is_static = false;
};

struct SceneClassEntry {
    int32_t id = 0;
    std::string label;
    std::optional<std::array<uint8_t, 4>> color;
};

class CALIPER_CPP_API Scene {
public:
    Scene() = default;
    explicit Scene(std::shared_ptr<detail::SceneImpl> impl) : impl_(std::move(impl)) {}

    std::string name() const;
    bool is_3d() const;
    bool watched() const;

    bool boxes(const std::string& path, const TensorView& centers, const TensorView& half_sizes,
               const SceneBoxesOptions& opts = {});
    bool points(const std::string& path, const TensorView& positions, const ScenePointsOptions& opts = {});
    bool lines(const std::string& path, const TensorView& positions, const SceneLinesOptions& opts = {});
    bool arrows(const std::string& path, const TensorView& origins, const TensorView& vectors,
                const SceneArrowsOptions& opts = {});
    bool mesh(const std::string& path, const TensorView& positions, const SceneMeshOptions& opts = {});
    bool image(const std::string& path, const TensorView& pixels, const SceneImageOptions& opts = {});
    bool depth(const std::string& path, const TensorView& pixels, const SceneDepthOptions& opts = {});
    bool segmentation(const std::string& path, const TensorView& pixels,
                      const SceneSegmentationOptions& opts = {});
    bool camera(const std::string& path, const SceneCameraOptions& opts);
    bool transform(const std::string& path, const std::array<float, 16>& col_major_4x4,
                   bool is_static = false);
    bool classes(const std::vector<SceneClassEntry>& entries, bool is_static = false);
    bool clear(const std::string& path = "", bool recursive = true, bool is_static = false);

    explicit operator bool() const noexcept { return static_cast<bool>(impl_); }

private:
    std::shared_ptr<detail::SceneImpl> impl_;
};

// ---- Session ----------------------------------------------------------------

class CALIPER_CPP_API Session {
public:
    Session();
    ~Session();
    Session(const Session&) = delete;
    Session& operator=(const Session&) = delete;
    Session(Session&&) noexcept;
    Session& operator=(Session&&) noexcept;

    // Transports
    void open_local(const LocalOptions& opts = {});
    void close_local();
    bool local_open() const;
    // Only the local reader heartbeat counts here, even when serve() is active.
    bool local_attached() const;
    std::string local_session() const;
    std::string local_session_file() const;

    void serve(const ServeOptions& opts = {});
    void connect(const std::string& hub_url, const ConnectOptions& opts = {});
    void disconnect();
    void close();

    bool serving() const;
    uint16_t port() const;
    std::string url() const;
    std::string stream_url() const;
    std::string token() const;
    std::string session_id() const;
    int attached() const;
    bool connected() const;
    bool wait_connected(int timeout_ms = kDefaultWaitConnectedMs) const;

    // Views and data views
    bool show(const TensorView& tensor, const std::string& name, const ShowOptions& opts = {});
    bool points(const TensorView& xyz, const std::string& name, const PointsOptions& opts = {});
    bool points(const TensorView& xyz, const TensorView& aux_or_labels, const std::string& name,
                const PointsOptions& opts = {});
    bool series(double value, const std::string& name, const SeriesOptions& opts = {});
    bool series(const float* values, size_t count, const std::string& name, const SeriesOptions& opts = {});
    bool series(const TensorView& values, const std::string& name, const SeriesOptions& opts = {});
    bool histogram(const TensorView& values, const std::string& name, const HistogramOptions& opts = {});
    bool audio(const std::string& name, const float* samples, size_t frames, int channels,
               int sample_rate, const AudioOptions& opts = {});
    bool audio(const std::string& name, const TensorView& samples, int sample_rate,
               const AudioOptions& opts = {});

    void offer(const std::string& view_name, const std::vector<OfferSource>& sources,
               const OfferOptions& opts = {});
    void update_source(const std::string& view_name, const std::string& source_name,
                       const TensorView& tensor);
    void trigger_source(const std::string& view_name, const std::string& source_name);
    void set_data_view(const std::string& view_name, const std::string& data_view_json);
    std::string data_view(const std::string& view_name) const;
    void remove(const std::string& name);

    // Named tensor publication and GPU program runtime
    void publish(const std::string& name, const TensorView& tensor);
    void unpublish(const std::string& name);
    void enable_programs(bool enabled);
    void enable_interventions(bool enabled);
    void enable_audio(bool enabled);
    bool audio_enabled() const;
    void set_pre_program_sync(std::function<void()> fn);
    bool producer_loaded() const;

    // Scenes
    Scene scene(const std::string& name = "scene", const SceneOptions& opts = {});
    Scene scene(const std::string& name, bool is_3d);

    // Run control and selection
    ParamHandle<double> param(const std::string& name, double value, const ParamOptions& opts = {});
    ParamHandle<int64_t> param(const std::string& name, int64_t value, const ParamOptions& opts = {});
    ParamHandle<bool> param(const std::string& name, bool value, const ParamOptions& opts = {});
    ParamHandle<std::string> param(const std::string& name, const std::string& value,
                                   const ParamOptions& opts = {});
    ParamHandle<std::string> param(const std::string& name, const char* value,
                                   const ParamOptions& opts = {});

    ActionHandle register_action_impl(const std::string& name, std::function<std::string()> fn,
                                      const ActionOptions& opts = {});

    template <typename Fn,
              typename R = std::invoke_result_t<Fn&>,
              typename = std::enable_if_t<std::is_void_v<R> || std::is_convertible_v<R, std::string>>>
    ActionHandle action(const std::string& name, Fn&& fn, const ActionOptions& opts = {}) {
        if constexpr (std::is_void_v<R>) {
            return register_action_impl(
                name,
                [f = std::forward<Fn>(fn)]() mutable -> std::string {
                    f();
                    return {};
                },
                opts);
        } else {
            return register_action_impl(
                name, [f = std::forward<Fn>(fn)]() mutable -> std::string { return std::string(f()); }, opts);
        }
    }

    ItemSpace items(const std::string& name, const ItemSpaceOptions& opts = {});

    bool pause();
    void resume();
    bool paused() const;
    int64_t current_step() const;
    void step(std::optional<int64_t> step_number = std::nullopt);
    // Set an explicit controller absence grace in milliseconds (negative values become zero).
    // Without this call, a route holds a pause without an elapsed release limit.
    void set_release_grace_ms(int ms);

private:
    friend class detail::WeakSession;
    std::shared_ptr<detail::SessionImpl> impl_;
};

namespace detail {

// Non-closing temporary lease to a live SessionImpl, used by header-only adapters
// such as caliper::watch so callbacks never dereference a destroyed Session.
class CALIPER_CPP_API SessionLease {
public:
    SessionLease() = default;
    explicit SessionLease(std::shared_ptr<SessionImpl> impl);
    ~SessionLease();
    SessionLease(SessionLease&&) noexcept;
    SessionLease& operator=(SessionLease&&) noexcept;
    SessionLease(const SessionLease&) = delete;
    SessionLease& operator=(const SessionLease&) = delete;

    explicit operator bool() const noexcept { return static_cast<bool>(impl_); }

    bool serving() const;
    bool connected() const;
    void serve(const ServeOptions& opts = {});
    bool show(const TensorView& tensor, const std::string& name, const ShowOptions& opts = {});
    bool series(double value, const std::string& name, const SeriesOptions& opts = {});
    void offer(const std::string& view_name, const std::vector<OfferSource>& sources,
               const OfferOptions& opts = {});
    void update_source(const std::string& view_name, const std::string& source_name,
                       const TensorView& tensor);
    void trigger_source(const std::string& view_name, const std::string& source_name);
    void remove(const std::string& name);
    void publish(const std::string& name, const TensorView& tensor);
    void unpublish(const std::string& name);
    void enable_programs(bool enabled);
    void set_pre_program_sync(std::function<void()> fn);
    Scene scene(const std::string& name, const SceneOptions& opts = {});
    ParamHandle<double> param(const std::string& name, double value, const ParamOptions& opts = {});
    void step(std::optional<int64_t> step_number = std::nullopt);

private:
    std::shared_ptr<SessionImpl> impl_;
};

class CALIPER_CPP_API WeakSession {
public:
    WeakSession() = default;
    explicit WeakSession(const Session& s);
    ~WeakSession();
    WeakSession(const WeakSession&);
    WeakSession& operator=(const WeakSession&);
    WeakSession(WeakSession&&) noexcept;
    WeakSession& operator=(WeakSession&&) noexcept;

    SessionLease lock() const;
    bool expired() const noexcept;

private:
    std::weak_ptr<SessionImpl> weak_;
};

}  // namespace detail

// Explicit template instantiations exported from libcaliper_cpp.
extern template class CALIPER_CPP_EXTERN_TEMPLATE_API ParamHandle<double>;
extern template class CALIPER_CPP_EXTERN_TEMPLATE_API ParamHandle<int64_t>;
extern template class CALIPER_CPP_EXTERN_TEMPLATE_API ParamHandle<bool>;
extern template class CALIPER_CPP_EXTERN_TEMPLATE_API ParamHandle<std::string>;

// ---- Process default session convenience functions --------------------------

CALIPER_CPP_API Session& default_session();

inline void open_local(const LocalOptions& opts = {}) { default_session().open_local(opts); }
inline void close_local() { default_session().close_local(); }
inline void serve(const ServeOptions& opts = {}) { default_session().serve(opts); }
inline void connect(const std::string& hub_url, const ConnectOptions& opts = {}) {
    default_session().connect(hub_url, opts);
}
inline void disconnect() { default_session().disconnect(); }
inline void close() { default_session().close(); }

inline bool show(const TensorView& tensor, const std::string& name, const ShowOptions& opts = {}) {
    return default_session().show(tensor, name, opts);
}
inline bool points(const TensorView& xyz, const std::string& name, const PointsOptions& opts = {}) {
    return default_session().points(xyz, name, opts);
}
inline bool points(const TensorView& xyz, const TensorView& aux_or_labels, const std::string& name,
                   const PointsOptions& opts = {}) {
    return default_session().points(xyz, aux_or_labels, name, opts);
}
inline bool series(double value, const std::string& name, const SeriesOptions& opts = {}) {
    return default_session().series(value, name, opts);
}
inline bool series(const float* values, size_t count, const std::string& name,
                   const SeriesOptions& opts = {}) {
    return default_session().series(values, count, name, opts);
}
inline bool series(const TensorView& values, const std::string& name, const SeriesOptions& opts = {}) {
    return default_session().series(values, name, opts);
}
inline bool histogram(const TensorView& values, const std::string& name,
                      const HistogramOptions& opts = {}) {
    return default_session().histogram(values, name, opts);
}
inline bool audio(const std::string& name, const float* samples, size_t frames, int channels,
                  int sample_rate, const AudioOptions& opts = {}) {
    return default_session().audio(name, samples, frames, channels, sample_rate, opts);
}
inline bool audio(const std::string& name, const TensorView& samples, int sample_rate,
                  const AudioOptions& opts = {}) {
    return default_session().audio(name, samples, sample_rate, opts);
}
inline void offer(const std::string& view_name, const std::vector<OfferSource>& sources,
                  const OfferOptions& opts = {}) {
    default_session().offer(view_name, sources, opts);
}
inline void set_data_view(const std::string& view_name, const std::string& data_view_json) {
    default_session().set_data_view(view_name, data_view_json);
}
inline std::string data_view(const std::string& view_name) {
    return default_session().data_view(view_name);
}
inline void remove(const std::string& name) { default_session().remove(name); }

inline void publish(const std::string& name, const TensorView& tensor) {
    default_session().publish(name, tensor);
}
inline void unpublish(const std::string& name) { default_session().unpublish(name); }
inline bool producer_loaded() { return default_session().producer_loaded(); }

inline Scene scene(const std::string& name = "scene", const SceneOptions& opts = {}) {
    return default_session().scene(name, opts);
}
inline Scene scene(const std::string& name, bool is_3d) { return default_session().scene(name, is_3d); }

inline ParamHandle<double> param(const std::string& name, double value, const ParamOptions& opts = {}) {
    return default_session().param(name, value, opts);
}
inline ParamHandle<int64_t> param(const std::string& name, int64_t value, const ParamOptions& opts = {}) {
    return default_session().param(name, value, opts);
}
inline ParamHandle<bool> param(const std::string& name, bool value, const ParamOptions& opts = {}) {
    return default_session().param(name, value, opts);
}
inline ParamHandle<std::string> param(const std::string& name, const std::string& value,
                                      const ParamOptions& opts = {}) {
    return default_session().param(name, value, opts);
}
inline ParamHandle<std::string> param(const std::string& name, const char* value,
                                      const ParamOptions& opts = {}) {
    return default_session().param(name, value, opts);
}
template <typename Fn,
          typename R = std::invoke_result_t<Fn&>,
          typename = std::enable_if_t<std::is_void_v<R> || std::is_convertible_v<R, std::string>>>
inline ActionHandle action(const std::string& name, Fn&& fn, const ActionOptions& opts = {}) {
    return default_session().action(name, std::forward<Fn>(fn), opts);
}
inline ItemSpace items(const std::string& name, const ItemSpaceOptions& opts = {}) {
    return default_session().items(name, opts);
}
inline bool pause() { return default_session().pause(); }
inline void resume() { default_session().resume(); }
inline bool paused() { return default_session().paused(); }
inline int64_t current_step() { return default_session().current_step(); }
inline void step(std::optional<int64_t> step_number = std::nullopt) { default_session().step(step_number); }

}  // namespace caliper
