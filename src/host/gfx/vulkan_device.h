// Linux Vulkan device and coherent buffers shared by the producer and the renderer.
#pragma once

#include "gfx/gfx.h"
#include <volk.h>

#include <array>
#include <atomic>

namespace caliper_gfx {

struct VulkanDevice;
struct VulkanSurface;

// A retained buffer created on this Vulkan device. The exporting pool owns both handles.
struct VulkanBufferView {
    VkDevice device;
    VkBuffer buffer;
    uint64_t bytes;
};

// The device outlives its buffers. The import owner outlives the Vulkan memory.
struct VulkanBuffer {
    VulkanBuffer() = default;
    VulkanBuffer(const VulkanBuffer&) = delete;
    VulkanBuffer& operator=(const VulkanBuffer&) = delete;
    VulkanBuffer(VulkanBuffer&& other) noexcept;
    VulkanBuffer& operator=(VulkanBuffer&& other) noexcept;
    ~VulkanBuffer();

    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    void* mapped = nullptr;
    VkDeviceSize size = 0;

private:
    friend struct VulkanDevice;
    VulkanDevice* device_ = nullptr;
    std::shared_ptr<void> owner_;
};

struct VulkanDevice {
    VulkanDevice() = default;
    VulkanDevice(const VulkanDevice&) = delete;
    VulkanDevice& operator=(const VulkanDevice&) = delete;
    ~VulkanDevice();

    VkInstance instance = VK_NULL_HANDLE;
    VkPhysicalDevice physical = VK_NULL_HANDLE;
    VkDevice device = VK_NULL_HANDLE;
    VkQueue queue = VK_NULL_HANDLE;
    uint32_t family = 0;
    VolkDeviceTable vk{};
    VkPhysicalDeviceProperties properties{};
    std::array<uint8_t, VK_UUID_SIZE> uuid{};
    VkDeviceSize host_alignment = 0;
    bool external_fd = false;
    std::shared_ptr<std::atomic<unsigned>> validation_messages = std::make_shared<std::atomic<unsigned>>(0);

    bool allocate(VulkanBuffer& out, VkDeviceSize bytes, VkBufferUsageFlags usage, std::string* error);
    bool import_host(VulkanBuffer& out, const ExternalBuffer& ext, std::string* error);
    bool retain_buffer(VulkanBuffer& out, const ExternalBuffer& ext, std::string* error);

private:
    friend std::shared_ptr<VulkanDevice> make_vulkan_device(const std::array<uint8_t, VK_UUID_SIZE>&,
                                                            std::string*, bool, VulkanSurface*);
    bool make_buffer(VulkanBuffer& out, VkDeviceSize bytes, VkBufferUsageFlags usage,
                     const ExternalBuffer* ext, std::string* error);
    VkPhysicalDeviceMemoryProperties memory_{};
    VkDebugUtilsMessengerEXT messenger_ = VK_NULL_HANDLE;
    PFN_vkDestroyInstance destroy_instance_ = nullptr;
    PFN_vkDestroyDebugUtilsMessengerEXT destroy_messenger_ = nullptr;
    PFN_vkGetPhysicalDeviceExternalBufferProperties external_properties_ = nullptr;
};

// No surface, swapchain, or preference for a discrete GPU. Validation is opt-in for device tests.
std::shared_ptr<VulkanDevice> make_vulkan_device(const std::array<uint8_t, VK_UUID_SIZE>& uuid,
                                                 std::string* error, bool validation = false);

}  // namespace caliper_gfx
