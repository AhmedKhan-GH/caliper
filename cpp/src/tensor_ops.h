#pragma once
// tensor_ops.h: CPU tensor casting, strided reads, snapshot preparation
// (show/points/histogram), and data-view resolution & execution for caliper_cpp.
#include "caliper/caliper.hpp"
#include "caliper/live_net.h"
#ifdef __linux__
#include "caliper/detail/local_cuda.hpp"
#endif
#include "net/json.h"

#include <cstdint>
#include <functional>
#include <optional>
#include <string>
#include <vector>

namespace caliper::detail {

struct PreparedSnapshot {
    int64_t kind = CALIPER_NET_KIND_HEATMAP;
    int64_t dtype = CALIPER_NET_DTYPE_F32;
    std::vector<int64_t> shape;
    std::vector<uint8_t> data;
    bool has_aux = false;
    std::vector<uint8_t> aux;
    std::vector<double> stats;
    caliper_net::Json axes = caliper_net::Json::array();
    caliper_net::Json tile;
    std::optional<int64_t> points_dims;
    std::optional<uint64_t> label_count;
    int64_t colormap = CALIPER_NET_COLORMAP_VIRIDIS;
    uint64_t flags = 0;
    double vmin = 0.0;
    double vmax = 1.0;
};

struct SourceDesc {
    std::string name;
    std::vector<std::string> dims;
    std::vector<int64_t> sizes;
    std::string dtype;   // "f32", "u8", ...
};

struct OfferDesc {
    std::string name;
    int64_t kind = CALIPER_NET_KIND_HEATMAP;
    std::vector<SourceDesc> sources;
    caliper_net::Json default_view;   // object or null
    caliper_net::Json to_view_json(uint64_t id) const;
};

struct DataViewError : std::runtime_error {
    using std::runtime_error::runtime_error;
};

// Stage a TensorView to CPU memory. If already CPU, returns as-is (zero-copy).
// If Metal/CUDA with `to_cpu`, calls `to_cpu()`. If Metal with `mtl_contents_fn`,
// maps shared contents directly.
TensorView ensure_cpu(const TensorView& tv,
                      const std::function<const void*(void*)>& mtl_contents_fn = nullptr);

// Effective element strides (computed as C-contiguous when tv.strides is empty).
std::vector<int64_t> effective_strides(const TensorView& tv);

// Element conversions from any CPU TensorView (handles arbitrary strides and byte_offset).
float half_to_float(uint16_t h) noexcept;
float bf16_to_float(uint16_t b) noexcept;
float read_f32(const uint8_t* base, DType dt, int64_t elem_offset) noexcept;
int64_t read_i64(const uint8_t* base, DType dt, int64_t elem_offset) noexcept;

std::vector<float> copy_to_f32(const TensorView& cpu);
std::vector<uint8_t> copy_to_u8(const TensorView& cpu, bool float_unit_scale = true);
std::vector<int32_t> copy_to_i32(const TensorView& cpu);
std::vector<uint16_t> copy_to_u16(const TensorView& cpu);

// Snapshot builders (matching python/caliper/_convert.py).
PreparedSnapshot prepare_show(const TensorView& cpu, int32_t colormap, std::optional<double> vmin,
                              std::optional<double> vmax, bool raw);
PreparedSnapshot prepare_image_rgba(const TensorView& cpu, bool allow_gray, bool raw,
                                    uint32_t* out_source_channels = nullptr);
PreparedSnapshot prepare_points(const TensorView& xyz_cpu, const TensorView* aux_cpu,
                                std::optional<int> classes, int32_t colormap, std::optional<double> vmin,
                                std::optional<double> vmax, bool pad_z_to_3);
PreparedSnapshot prepare_histogram(const TensorView& vals_cpu, int bins, std::optional<double> lo_opt,
                                   std::optional<double> hi_opt);

#ifdef __linux__
struct CudaPlan {
    PreparedSnapshot meta;
    CudaSlot slot;
};

std::optional<CudaPlan> cuda_heatmap(const SourceDesc& src, int64_t kind, const caliper_net::Json& resolved,
                                     int32_t colormap, std::optional<double> vmin,
                                     std::optional<double> vmax, bool raw);
CudaPlan cuda_points(const TensorView& xyz, const TensorView* aux, const PointsOptions& opts, int32_t cmap);
CudaPlan cuda_histogram(const TensorView& tensor, const HistogramOptions& opts);
#endif

// Data-view helpers (matching python/caliper/_dataview.py).
bool is_image_hwc(const TensorView& tv);
int image_channel_axis(const std::vector<int64_t>& shape, bool dtype_u8);
std::optional<std::vector<int64_t>> dim_sizes_for_kind(int64_t kind, const std::vector<int64_t>& shape,
                                                       bool dtype_u8);
std::vector<std::string> default_dim_names(size_t rank, int64_t kind);
caliper_net::Json auto_default_data_view(const OfferDesc& offer);
caliper_net::Json resolve_data_view(const OfferDesc& offer, const caliper_net::Json& request,
                                    size_t series_retain = CALIPER_NET_SERIES_RETAIN_MIN);
PreparedSnapshot apply_data_view(const TensorView& cpu, const SourceDesc& src, int64_t kind,
                                 const caliper_net::Json& resolved, int32_t colormap,
                                 std::optional<double> vmin, std::optional<double> vmax, bool raw,
                                 const TensorView* aux_cpu = nullptr,
                                 std::optional<int> classes = std::nullopt,
                                 int hist_bins = kDefaultHistogramBins,
                                 std::optional<double> hist_min = std::nullopt,
                                 std::optional<double> hist_max = std::nullopt);

// Name validation helpers.
bool valid_view_name(const std::string& name);
bool valid_publish_name(const std::string& name);

}  // namespace caliper::detail
