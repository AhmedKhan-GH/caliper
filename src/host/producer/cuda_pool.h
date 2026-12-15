// Private Vulkan allocation owner for scoped PyTorch CUDA memory pools.
#pragma once

#include "gfx/vulkan_device.h"

#include <cstdint>
#include <memory>
#include <string>

namespace caliper_producer_linux {

class CudaPoolSegment {
public:
    static std::shared_ptr<CudaPoolSegment> create(std::shared_ptr<caliper_gfx::VulkanDevice> device,
                                                  int ordinal, uint64_t bytes, std::string* error) noexcept;
    ~CudaPoolSegment();
    CudaPoolSegment(const CudaPoolSegment&) = delete;
    CudaPoolSegment& operator=(const CudaPoolSegment&) = delete;

    uint64_t cuda_base() const noexcept;
    uint64_t size() const noexcept;
    VkBuffer buffer() const noexcept;
    VkDevice device() const noexcept;

    // Calls use the creating thread and exclude CUDA writes through release().
    // The caller drains CUDA before acquire() and confirms Vulkan completion before release().
    // A failed handoff stops this segment. Its CUDA address must stay unused until teardown.
    bool acquire(std::string* error) noexcept;
    bool release(std::string* error) noexcept;

private:
    struct Impl;
    explicit CudaPoolSegment(std::unique_ptr<Impl> impl) noexcept;
    std::unique_ptr<Impl> impl_;
};

}  // namespace caliper_producer_linux
