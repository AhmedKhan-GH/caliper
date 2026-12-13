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

// Pending: the device has not finished, or the write has not started.
// Ready: the slot and the observation hold the snapshot. Failed: the work ended,
// but the slot is not valid. Unknown: no query can prove that the work ended.
enum class Completion { Pending, Ready, Failed, Unknown };

struct CudaWrite {
    virtual ~CudaWrite() = default;
    // Launch the slot write on the caller stream. Replace the source views with
    // immutable device observations. After a return or a throw, query() covers
    // every kernel that this call launched.
    virtual void enqueue(const CudaSlot& slot, TensorView& source, TensorView* aux) = 0;
    // Never waits. Any thread can call it, also during enqueue().
    virtual Completion query() noexcept = 0;
};

// The to_cpu callable of an observation that a slot write made. The host read
// is valid on the caller thread at once, because it uses the writer stream.
// Another thread reads only after query() reports Ready.
struct CALIPER_CPP_API CudaObservation {
    std::function<TensorView()> host;
    std::function<Completion()> query;

    TensorView operator()() const { return host(); }
};

inline const CudaObservation* cuda_observation(const TensorView& t) {
    return t.device.is_cuda() ? t.to_cpu.target<CudaObservation>() : nullptr;
}

struct CALIPER_CPP_API CudaStage {
    std::function<TensorView()> host;
    std::function<std::unique_ptr<CudaWrite>(const TensorView&, const TensorView*)> begin;

    TensorView operator()() const { return host(); }
};

inline const CudaStage* cuda_stage(const TensorView& t) {
    return t.device.is_cuda() ? t.to_cpu.target<CudaStage>() : nullptr;
}

}  // namespace caliper::detail
