// Private CUDA storage for the Vulkan producer. This header adds no public ABI.
#pragma once

#include "producer/caliper_producer.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace caliper_producer_cuda {

class CudaPoolSegment;

struct CudaAllocationInfo {
    void* host_base = nullptr;
    uint64_t cuda_base = 0;
    uint64_t allocation_bytes = 0;
    uint64_t generation = 0;
    int device_ordinal = -1;
    std::array<uint8_t, 16> uuid{};
    std::shared_ptr<CudaPoolSegment> segment{};
};

// cuda_data and byte_offset have DLPack's meaning. Strides are in elements.
// An empty strides vector declares contiguous storage. Zero generation resolves a first use.
struct CudaTensorView {
    uint64_t cuda_data = 0;
    uint64_t byte_offset = 0;
    uint64_t byte_size = 0;
    uint64_t generation = 0;
    int device_ordinal = -1;
    uint32_t dtype = CALIPER_PRODUCER_F32;
    std::vector<int64_t> shape;
    std::vector<int64_t> strides;
};

struct CudaViewRange {
    uint64_t byte_offset = 0;       // from the allocation base
    uint64_t logical_bytes = 0;
    uint64_t binding_bytes = 0;     // includes the final complete packed word
    uint64_t elements = 0;
};

// This check reads only descriptors. The caller must establish the allocation's ownership first.
bool validate_cuda_view(const CudaAllocationInfo& allocation, const CudaTensorView& view,
                        uint64_t binding_alignment, CudaViewRange* range, std::string* error);

class CudaStorage;

class CudaAllocation {
public:
    const CudaAllocationInfo& info() const { return info_; }

private:
    friend class CudaStorage;
    CudaAllocation(CudaAllocationInfo info, std::shared_ptr<CudaStorage> storage);
    ~CudaAllocation() = default;
    CudaAllocationInfo info_;
    std::shared_ptr<CudaStorage> storage_;
    CudaAllocation* retired_next_ = nullptr;
    bool registered_ = false;
};

struct CudaImport {
    std::shared_ptr<CudaAllocation> owner;
    std::shared_ptr<void> capsule;
    CudaTensorView view;
    CudaViewRange range;
};

// Calls run on the creating thread. Final allocation releases can run on any thread.
// A release only queues the allocation. collect() drains CUDA before it releases that storage.
// The adapter must retain this storage and call collect() after all output capsules release.
// close() refuses live allocations. Recovery and program removal must preserve this storage.
class CudaStorage : public std::enable_shared_from_this<CudaStorage> {
public:
    static std::shared_ptr<CudaStorage> create(int device_ordinal, std::string* error);
    ~CudaStorage();
    CudaStorage(const CudaStorage&) = delete;
    CudaStorage& operator=(const CudaStorage&) = delete;

    int device_ordinal() const;
    const std::array<uint8_t, 16>& uuid() const;
    bool unified_memory() const noexcept;
    bool luid_valid() const noexcept;
    const std::array<uint8_t, 8>& luid() const noexcept;
    uint32_t node_mask() const noexcept;
    std::shared_ptr<CudaAllocation> allocate(uint64_t logical_bytes, uint64_t host_alignment,
                                            std::string* error);
    // The caller verifies the segment's device, UUID and CUDA range before registration.
    std::shared_ptr<CudaAllocation> register_segment(uint64_t cuda_base, uint64_t bytes,
                                                    std::shared_ptr<CudaPoolSegment> segment,
                                                    std::string* error);
    bool resolve(const CudaTensorView& view, std::shared_ptr<void> retained_capsule,
                 uint64_t binding_alignment, CudaImport* imported, std::string* error);
    bool synchronize(std::string* error);
    bool collect(std::string* error);
    bool close(std::string* error);
    uint64_t pending_bytes() const;
    size_t live_allocations() const;

    // These explicit CUDA copies support initialization and device visibility checks.
    // Tensor import never calls them.
    bool copy_from_host(const std::shared_ptr<CudaAllocation>& allocation, uint64_t offset,
                        const void* source, uint64_t bytes, std::string* error);
    bool copy_to_host(const std::shared_ptr<CudaAllocation>& allocation, uint64_t offset,
                      void* destination, uint64_t bytes, std::string* error);

private:
    struct Impl;
    explicit CudaStorage(std::unique_ptr<Impl> impl);
    void retire(CudaAllocation* allocation) noexcept;
    bool check_thread(std::string* error) const;
    bool range_available(uint64_t cuda_base, uint64_t bytes, std::string* error) const;
    bool check_copy(const std::shared_ptr<CudaAllocation>& allocation, uint64_t offset,
                    uint64_t bytes, std::string* error) const;
    std::unique_ptr<Impl> impl_;
};

}  // namespace caliper_producer_cuda
