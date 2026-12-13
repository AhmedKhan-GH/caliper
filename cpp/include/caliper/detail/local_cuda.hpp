#pragma once
// Optional Linux producer boundary. Neither the sender nor TensorView needs a
// framework type. Only this exact callable in to_cpu supplies a stream contract.
#include <caliper/caliper.hpp>

namespace caliper::detail {

struct CudaSlot {
    std::shared_ptr<void> mapping;
    float* payload = nullptr;
    float* aux = nullptr;
    float* stats = nullptr;
    int64_t values = 0;
    int64_t labels = 0;
    int64_t ranges = 0;

    enum class Kind { Heatmap, Points, Histogram } kind = Kind::Heatmap;
    int64_t tile_axis = -1;
    int64_t rows = 0;
    int64_t cols = 0;
    std::optional<double> minimum, maximum;
};

enum class Completion { Ready, Failed, Unknown };

struct CudaWrite {
    virtual ~CudaWrite() = default;
    // Replace the source views with immutable, lazily readable observations.
    // A null slot still needs that observation for network subscribers.
    virtual void enqueue(const CudaSlot* slot, TensorView& source, TensorView* aux) = 0;
    virtual Completion wait() noexcept = 0;
};

struct CALIPER_CPP_API CudaStage {
    std::function<TensorView()> host;
    std::function<std::unique_ptr<CudaWrite>(const TensorView&, const TensorView*)> begin;

    TensorView operator()() const { return host(); }
};

inline const CudaStage* cuda_stage(const TensorView& t) {
    return t.device.is_cuda() ? t.to_cpu.target<CudaStage>() : nullptr;
}

}  // namespace caliper::detail
