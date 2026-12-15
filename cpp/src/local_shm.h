#pragma once
// local_shm.h: pure C++17 Metal-free local shared-memory streaming client over
// include/caliper/live.h (protocol v2). Links no GPU or Cocoa/Foundation frameworks.
#include "caliper/caliper.hpp"
#include "tensor_ops.h"

#include <cstdint>
#include <memory>
#include <string>

namespace caliper::detail {

#ifdef __linux__
struct CudaReservation;
class LocalShmClient;

// One reserved slot of a CUDA view. The owner either starts the write or gives
// the slot back. A ticket that was never written gives its slot back.
class CudaTicket {
public:
    CudaTicket() = default;
    CudaTicket(CudaTicket&&) noexcept;
    CudaTicket& operator=(CudaTicket&&) noexcept;
    ~CudaTicket();

    explicit operator bool() const { return reservation_ != nullptr; }
    // Launch the write on the caller stream and replace the inputs with
    // immutable observations. Call it with no lock held. The completion worker
    // owns the reservation after the call, also when the call throws.
    void write(std::unique_ptr<CudaWrite> work, TensorView& cached, TensorView* aux);

private:
    friend class LocalShmClient;
    LocalShmClient* client_ = nullptr;
    std::shared_ptr<CudaReservation> reservation_;
};
#endif

class LocalShmClient {
public:
    LocalShmClient();
    ~LocalShmClient();

    LocalShmClient(const LocalShmClient&) = delete;
    LocalShmClient& operator=(const LocalShmClient&) = delete;

    void open(const LocalOptions& opts);
    void close();
    bool is_open() const;

    std::string session() const;
    std::string session_file() const;
    bool attached() const;

#ifdef __linux__
    // Whether CUDA work on this device can write the slots of the open session.
    // A reader needs the session file, and the device must read pageable memory
    // through the host page tables.
    bool cuda_ready(int ordinal) const;
    // Reserve a slot of the exact segment of the view before any device work.
    // The reservation keeps the segment, the slot, the publish metadata, the
    // generation of this client and the view epoch of the session. The result
    // is empty when no slot is free. The segment then counts one drop, and the
    // client keeps no entry for the call.
    CudaTicket reserve(const std::string& name, const CudaPlan& plan, int ordinal, uint64_t stamp_ns,
                       uint64_t epoch);
    // Set the current epoch of a view. A reservation with another epoch is
    // never published.
    void set_view_epoch(const std::string& name, uint64_t epoch);
#endif
    bool publish_snapshot(const std::string& name, const PreparedSnapshot& snap, uint64_t stamp_ns);
    bool append_series(const std::string& name, const float* values, size_t count, uint64_t stamp_ns,
                       bool publish = true);
    void remove_view(const std::string& name);
    bool publish_audio_snapshot(const std::string& name, const PreparedSnapshot& snap, uint64_t stamp_ns,
                                uint32_t sample_rate);

private:
#ifdef __linux__
    friend class CudaTicket;
#endif
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace caliper::detail
