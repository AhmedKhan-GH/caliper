// Headless Vulkan device and coherent buffers shared by the producer and the renderer.
#pragma once

#include "gfx/gfx.h"
#include <volk.h>

#include <array>
#include <atomic>

namespace caliper_gfx {

struct VulkanDevice;

// Adapter identity used to match a Vulkan physical device to a CUDA device.
struct VulkanAdapterMatch {
    std::array<uint8_t, VK_UUID_SIZE> uuid{};
    std::array<uint8_t, VK_LUID_SIZE> luid{};
    uint32_t node_mask = 0;
    bool luid_valid = false;
};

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
    std::array<uint8_t, VK_LUID_SIZE> luid{};
    uint32_t node_mask = 0;
    bool luid_valid = false;
    bool singleton_group = true;
    VkDeviceSize host_alignment = 0;
    bool external_memory = false;
    std::shared_ptr<std::atomic<unsigned>> validation_messages = std::make_shared<std::atomic<unsigned>>(0);

    bool allocate(VulkanBuffer& out, VkDeviceSize bytes, VkBufferUsageFlags usage, std::string* error);
    bool import_host(VulkanBuffer& out, const ExternalBuffer& ext, std::string* error);
    bool retain_buffer(VulkanBuffer& out, const ExternalBuffer& ext, std::string* error);

private:
    static std::shared_ptr<VulkanDevice> create(const VulkanAdapterMatch* match,
                                                std::string* error, bool validation);
    friend std::shared_ptr<VulkanDevice> make_vulkan_device(const VulkanAdapterMatch&, std::string*, bool);
    friend std::shared_ptr<VulkanDevice> make_headless_vulkan_device(std::string*, bool);
    bool make_buffer(VulkanBuffer& out, VkDeviceSize bytes, VkBufferUsageFlags usage,
                     const ExternalBuffer* ext, VkExternalMemoryHandleTypeFlagBits host_handle_type,
                     std::string* error);
    VkPhysicalDeviceMemoryProperties memory_{};
    VkDebugUtilsMessengerEXT messenger_ = VK_NULL_HANDLE;
    PFN_vkDestroyInstance destroy_instance_ = nullptr;
    PFN_vkDestroyDebugUtilsMessengerEXT destroy_messenger_ = nullptr;
    PFN_vkGetPhysicalDeviceExternalBufferProperties external_properties_ = nullptr;
};

// No surface, swapchain, or preference for a discrete GPU. Validation is opt-in for device tests.
std::shared_ptr<VulkanDevice> make_vulkan_device(const VulkanAdapterMatch& match,
                                                 std::string* error, bool validation = false);
std::shared_ptr<VulkanDevice> make_vulkan_device(const std::array<uint8_t, VK_UUID_SIZE>& uuid,
                                                 const std::array<uint8_t, VK_LUID_SIZE>* luid,
                                                 uint32_t node_mask,
                                                 std::string* error, bool validation = false);
std::shared_ptr<VulkanDevice> make_vulkan_device(const std::array<uint8_t, VK_UUID_SIZE>& uuid,
                                                 std::string* error, bool validation = false);
// Pure-Vulkan offscreen compute device for caliper_gfx without a CUDA adapter match.
std::shared_ptr<VulkanDevice> make_headless_vulkan_device(std::string* error, bool validation = false);

}  // namespace caliper_gfx
