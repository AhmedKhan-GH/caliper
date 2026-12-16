// Private Linux reader for protocol v2 snapshots. As for Source, all calls
// and destruction run on the reader thread.
#pragma once

#include "live/live_source.h"

namespace caliper_live {

struct CudaSpan {
    const void* data = nullptr;
    size_t bytes = 0;
};

struct CudaSlot {
    int device = -1;
    void* context = nullptr;
    uint64_t key = 0;
    Snapshot snapshot;
    size_t segment_bytes = 0;
    CudaSpan payload, aux, stats;
};

enum class ReadStatus { Pending, Complete, Failed };

struct CudaRead {
    virtual ~CudaRead() = default;
    virtual ReadStatus poll() = 0;
    virtual bool wait() = 0;
};

// The session file must name the producer of the control: the same token,
// PID, start time and boot. The test compares stored values only. Only a
// series still uses Source::take on this source.
std::unique_ptr<Source> open_cuda_source(const std::string& session, const std::string& file,
                                         std::string* error, OpenFail* why = nullptr);

// A completed frame can still occupy the second claim until its final draw retires.
inline constexpr char kCudaClaimsBusy[] = "Both CUDA slot claims are in use.";

// Enqueue all reads in submit on the supplied non-default stream. Keep its
// context current and its resources alive through completion. The spans stay
// valid until destruction, which drains unfinished work. Each read keeps its
// claim and the reader lock until destruction, also after the source goes. A
// failed drain pins the claim, both mappings and the lock for the rest of the
// process. A null read with an empty error means no newer snapshot was
// available to claim. Retry on the next poll. Other failures set the error.
using CudaSubmit = std::function<bool(const CudaSlot&, void* stream)>;
std::unique_ptr<CudaRead> read_cuda(Source& source, uint64_t key, uint64_t after_seq,
                                    void* stream, const CudaSubmit& submit, std::string* error = nullptr);

}  // namespace caliper_live
