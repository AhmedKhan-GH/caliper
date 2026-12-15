#pragma once
#include <caliper/detail/local_cuda.hpp>

#include <ATen/DLConvertor.h>
#include <ATen/core/grad_mode.h>
#include <ATen/record_function.h>
#include <c10/core/Event.h>
#include <c10/core/StreamGuard.h>

#include <limits>
#include <mutex>
#include <type_traits>

namespace caliper::detail {

// The current stream belongs to the calling thread, not the thread that
// constructed the TensorView. Older LibTorch lacks the capture query.
template<class Stream, class = void>
struct CaptureCheck {
    static constexpr bool available = false;
    static void check(const Stream&) {}
};

template<class Stream>
struct CaptureCheck<Stream, std::void_t<decltype(std::declval<Stream>().is_capturing())>> {
    static constexpr bool available = true;
    static void check(const Stream& stream) {
        if (stream.is_capturing())
            throw std::invalid_argument("CUDA graph capture cannot retain a live snapshot slot");
    }
};

inline c10::Stream writer_stream(const at::Tensor& tensor) {
    auto stream = c10::impl::VirtualGuardImpl(c10::kCUDA).getStream(tensor.device());
    if (stream.device() != tensor.device()) throw std::invalid_argument("CUDA writer device mismatch");
    CaptureCheck<c10::Stream>::check(stream);
    return stream;
}

struct TorchInput {
    at::Tensor tensor;
    DType dtype;

    // The host route of the base: a synchronous copy on the caller thread.
    TensorView operator()() const {
        at::DisableRecordFunctionGuard no_rf;
        auto owner = std::make_shared<at::Tensor>(tensor.cpu().contiguous());
        return TensorView::from_cpu(owner->data_ptr(), dtype, owner->sizes().vec(), {}, owner);
    }

    void validate(const TensorView& tv) const {
        if (tv.device != Device::cuda(tensor.get_device()) || tv.native_handle != tensor.data_ptr() ||
            tv.byte_offset || tv.dtype != dtype || tv.shape != tensor.sizes().vec() ||
            tv.strides != tensor.strides().vec())
            throw std::invalid_argument("CUDA TensorView no longer matches its LibTorch tensor");
    }
};

// The completion proof of one write. The event covers every kernel of the
// write. When no event exists, only the writer stream can prove that the
// kernels ended. No member waits for the device.
struct TorchFence {
    explicit TorchFence(c10::Stream stream) : writer(stream) {}
    const c10::Stream writer;

    // Record the event after the last kernel. With failed set, the work threw
    // and the event covers the kernels that it launched before the throw.
    void record(bool failed = false) {
        std::lock_guard<std::mutex> lock(mutex);
        if (proof != Proof::None) return;
        failure = failed;
        try {
            event.record(writer);
            proof = Proof::Event;
        } catch (...) {
            failure = true;
            proof = Proof::Stream;
            if (!failed) throw;
        }
    }

    Completion query() noexcept {
        std::lock_guard<std::mutex> lock(mutex);
        // A new CUDA event reports completion before its first record.
        if (result != Completion::Pending || proof == Proof::None) return result;
        if (proof == Proof::Event) {
            try {
                if (!event.query()) return result;
                return result = failure ? Completion::Failed : Completion::Ready;
            } catch (...) {
                failure = true;
                proof = Proof::Stream;
            }
        }
        try {
            if (writer.query()) result = Completion::Failed;
        } catch (...) {
            result = Completion::Unknown;
        }
        return result;
    }

private:
    enum class Proof { None, Event, Stream };
    std::mutex mutex;
    c10::Event event{c10::kCUDA};
    Proof proof = Proof::None;
    bool failure = false;
    Completion result = Completion::Pending;
};

struct TorchWrite final : CudaWrite {
    explicit TorchWrite(const TorchInput& input, const TensorView& tv, const TensorView* aux)
        : source(input.tensor), fence(std::make_shared<TorchFence>(writer_stream(source))) {
        input.validate(tv);
        if (!aux || aux->empty()) return;
        if (aux->device.is_cpu()) {
            // The caller of begin supplies a private contiguous float copy.
            host_labels = *aux;
        } else {
            const auto* stage = cuda_stage(*aux);
            const auto* labels = stage ? stage->host.target<TorchInput>() : nullptr;
            if (!labels || tv.device != aux->device)
                throw std::invalid_argument("points require CPU labels or LibTorch labels on the point device");
            labels->validate(*aux);
            label_source = labels->tensor;
        }
    }

    at::Tensor source, label_source, upload, payload, labels, stats;
    at::Tensor saved, saved_labels;
    TensorView host_labels;
    std::shared_ptr<TorchFence> fence;

    at::Tensor alias(const CudaSlot& slot, float* data, int64_t count) const {
        DLManagedTensor dl{};
        auto& t = dl.dl_tensor;
        t.data = data;
        t.device = {kDLCUDA, source.get_device()};
        t.ndim = 1;
        t.dtype = {kDLFloat, 32, 1};
        t.shape = &count;
        auto tensor = at::fromDLPack(&dl, [owner = slot.mapping](void*) {});
        if (tensor.device() != source.device() || tensor.data_ptr() != data || tensor.numel() != count)
            throw std::runtime_error("LibTorch did not alias the CUDA slot");
        return tensor;
    }

    static at::Tensor bounds(const at::Tensor& x) {
        // Ignore non-finite samples, including NaN tile padding. Plain aminmax
        // propagates NaN. An axis with no usable sample has two NaN endpoints.
        const auto bad = at::isfinite(x).logical_not();
        constexpr float inf = std::numeric_limits<float>::infinity();
        auto pair = at::stack({x.masked_fill(bad, inf).amin(), x.masked_fill(bad, -inf).amax()});
        return pair.masked_fill_(at::isinf(pair), std::numeric_limits<float>::quiet_NaN());
    }

    void heatmap(const CudaSlot& slot, const at::Tensor& x) {
        if (slot.tile_axis < 0) {
            payload.copy_(x.reshape({-1}));
        } else {
            auto chw = x.movedim(slot.tile_axis, 0);
            const auto n = chw.size(0), h = chw.size(1), w = chw.size(2);
            auto grid = payload.view({slot.rows, h, slot.cols, w});
            const auto full = n / slot.cols, rest = n % slot.cols;
            if (full)
                grid.narrow(0, 0, full).copy_(chw.narrow(0, 0, full * slot.cols)
                    .reshape({full, slot.cols, h, w}).transpose(1, 2));
            if (rest) {
                grid[full].fill_(std::numeric_limits<float>::quiet_NaN());
                grid[full].narrow(1, 0, rest).copy_(chw.narrow(0, full * slot.cols, rest).transpose(0, 1));
            }
        }
        stats.copy_(bounds(x));
    }

    void points(const CudaSlot& slot, const at::Tensor& x) {
        auto xyz = payload.view({x.size(0), 3});
        xyz.narrow(1, 0, x.size(1)).copy_(x);
        if (x.size(1) == 2) xyz.select(1, 2).zero_();
        stats.zero_();
        for (int64_t d = 0; d < x.size(1); ++d)
            stats.narrow(0, 2 + 2 * d, 2).copy_(bounds(x.select(1, d)));
        if (slot.labels) {
            labels = alias(slot, slot.aux, slot.labels);
            if (host_labels.data) {
                auto cpu = at::from_blob(const_cast<void*>(host_labels.data), {slot.labels}, at::kFloat);
                upload = cpu.to(source.device(), at::kFloat, /*non_blocking=*/true);
            }
            auto values = upload.defined() ? upload : label_source.reshape({-1}).to(at::kFloat);
            labels.copy_(values);
            stats.narrow(0, 0, 2).copy_(bounds(values));
        }
    }

    void histogram(const CudaSlot& slot, const at::Tensor& x) {
        // The host bins float32 observations with double precision arithmetic.
        auto range = bounds(x).to(at::kDouble);
        if (slot.minimum) range[0].fill_(*slot.minimum);
        if (slot.maximum) range[1].fill_(*slot.maximum);
        auto finite = at::isfinite(range).all();
        auto lo = at::where(finite, range[0], 0.);
        auto hi = at::where(finite, range[1], 1.);
        auto pad = hi.eq(lo).to(at::kDouble);
        lo.sub_(pad);
        hi.add_(pad);
        stats.copy_(at::stack({lo, hi}));
        auto v = x.flatten().to(at::kDouble);
        auto valid = at::isfinite(v).logical_and(v.ge(lo)).logical_and(v.le(hi));
        auto idx = ((v - lo) * slot.values / (hi - lo)).nan_to_num_(0.)
            .clamp_(0, slot.values - 1).to(at::kLong);
        payload.zero_().index_add_(0, idx, valid.to(at::kFloat));
    }

    void freeze(const at::Tensor& input, at::Tensor& copy, TensorView& tv) const {
        copy = input.clone(at::MemoryFormat::Contiguous).view(tv.shape);
        auto owner = std::make_shared<at::Tensor>(copy);
        tv.owner = owner;
        tv.native_handle = owner->data_ptr();
        tv.strides.clear();
        tv.to_cpu = CudaObservation{TorchInput{copy, tv.dtype}, [ready = fence] { return ready->query(); }};
    }

    void enqueue(const CudaSlot& slot, TensorView& tv, TensorView* aux) override {
        at::DisableRecordFunctionGuard no_rf;
        at::NoGradGuard no_grad;
        c10::StreamGuard guard(fence->writer);
        try {
            // The caller can replace the storage of an input after this call,
            // for example with resize_(). The retained tensors then follow the
            // new allocation. Tell the allocator that the writer stream reads
            // the current allocation, so that no other stream reuses the block
            // before the writer stream passes this point.
            source.record_stream(fence->writer);
            if (label_source.defined()) label_source.record_stream(fence->writer);
            payload = alias(slot, slot.payload, slot.values);
            stats = alias(slot, slot.stats, slot.ranges);
            auto x = source.to(at::kFloat);
            switch (slot.kind) {
                case CudaSlot::Kind::Heatmap: heatmap(slot, x); break;
                case CudaSlot::Kind::Points: points(slot, x); break;
                case CudaSlot::Kind::Histogram: histogram(slot, x); break;
            }
            // A later optimizer step can mutate the source. A late subscriber can
            // select different axes, so keep the original observation on device.
            freeze(source, saved, tv);
            if (label_source.defined()) freeze(label_source, saved_labels, *aux);
        } catch (...) {
            fence->record(/*failed=*/true);
            throw;
        }
        fence->record();
    }

    Completion query() noexcept override { return fence->query(); }
};

inline CudaStage torch_stage(const at::Tensor& t, DType dtype) {
    TorchInput input{t, dtype};
    return {input, [input](const TensorView& tv, const TensorView* aux) {
        return std::make_unique<TorchWrite>(input, tv, aux);
    }};
}

}  // namespace caliper::detail
