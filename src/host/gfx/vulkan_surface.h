// Optional surface requirements for the Linux desktop. The producer uses no
// window system headers, instance extensions or presentation queue.
#pragma once
#include "gfx/vulkan_device.h"

namespace caliper_gfx {

struct VulkanSurface {
    const char** extensions = nullptr;
    uint32_t count = 0;
    void* window = nullptr;
    VkResult (*create)(VkInstance, void*, VkSurfaceKHR*) = nullptr;
    VkSurfaceKHR surface = VK_NULL_HANDLE;
};

std::shared_ptr<VulkanDevice> make_vulkan_device(const std::array<uint8_t, VK_UUID_SIZE>& uuid,
                                                 std::string* error, bool validation,
                                                 VulkanSurface* display);

}  // namespace caliper_gfx
