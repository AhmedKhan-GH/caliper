#pragma once
// local_shm.h: pure C++17 Metal-free local shared-memory streaming client over
// include/caliper/live.h (protocol v2). Links no GPU or Cocoa/Foundation frameworks.
#include "caliper/caliper.hpp"
#include "tensor_ops.h"

#include <cstdint>
#include <memory>
#include <string>

namespace caliper::detail {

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
    // Submit on the caller stream and replace the inputs with immutable views.
    void submit(const std::string& name, const CudaPlan& plan, std::unique_ptr<CudaWrite> work,
                TensorView& cached, TensorView* aux, uint64_t stamp_ns);
#endif
    bool publish_snapshot(const std::string& name, const PreparedSnapshot& snap, uint64_t stamp_ns);
    bool append_series(const std::string& name, const float* values, size_t count, uint64_t stamp_ns,
                       bool publish = true);
    void remove_view(const std::string& name);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace caliper::detail
