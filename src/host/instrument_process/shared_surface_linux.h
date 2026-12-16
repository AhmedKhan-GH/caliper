// The Linux surface transport of the instrument host process. The child draws
// into Vulkan memory that it exports as an opaque file descriptor, and it sends
// the descriptor with SCM_RIGHTS on the inherited frame socket. Monado
// (vk_image_allocator.c, ipc_message_channel_unix.c) and Chromium
// (gpu/vulkan/vulkan_image.cc) share images in the same way.
#pragma once

#include "gfx/vulkan_device.h"
#include "protocol.h"

#include <array>
#include <cmath>
#include <cstdint>
#include <memory>
#include <string>
#include <sys/types.h>

namespace caliper_surface {

// An opaque descriptor is valid only between devices with the same device and
// driver UUIDs (Vulkan specification, External Memory Handle Types
// Compatibility). The app passes both in the second child argument, where the
// Mac passes the name of its Mach service.
using DeviceIds = std::array<uint8_t, 2 * VK_UUID_SIZE>;
bool device_ids(const caliper_gfx::VulkanDevice& device, DeviceIds& out);
std::string format_ids(const DeviceIds& ids);
bool parse_ids(const char* text, DeviceIds& out);

// Both programs size a slot from the same request fields, as the Mac child does.
inline VkExtent2D slot_extent(float width, float height, float scale_x, float scale_y) {
    return {static_cast<uint32_t>(std::lround(width * scale_x)),
            static_cast<uint32_t>(std::lround(height * scale_y))};
}

// One slot image with a dedicated allocation. The child renders into it, and
// the app samples an identical image that it binds to the imported memory.
struct SlotImage {
    SlotImage() = default;
    SlotImage(const SlotImage&) = delete;
    SlotImage& operator=(const SlotImage&) = delete;
    ~SlotImage();

    std::shared_ptr<caliper_gfx::VulkanDevice> device;
    VkExtent2D extent{};
    VkImage image = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    VkImageView view = VK_NULL_HANDLE;
    VkFramebuffer framebuffer = VK_NULL_HANDLE;  // Only the child renders into a slot.
};

// The child creates an exportable slot with a framebuffer for the pass of its
// SlotWriter. export_slot() returns a new descriptor, or -1. The caller sends
// it with send_reply(), which closes it.
std::unique_ptr<SlotImage> create_slot(std::shared_ptr<caliper_gfx::VulkanDevice> device, VkExtent2D extent,
                                       VkRenderPass pass, std::string* error);
int export_slot(const SlotImage& slot);

// The app imports the descriptor into an identical image. This call owns the
// descriptor: a successful import gives it to the driver, and a failure closes it.
std::shared_ptr<SlotImage> import_slot(std::shared_ptr<caliper_gfx::VulkanDevice> device, VkExtent2D extent,
                                       int fd, std::string* error);

// The child records each frame in one pass with the format and sample count of
// the offscreen canvas pass (linux_vulkan_targets.h), thus the ImGui pipeline of
// the canvas can draw in it. finish() releases the slot to
// VK_QUEUE_FAMILY_EXTERNAL and waits for the fence with no limit, where the Mac
// child calls waitUntilCompleted.
class SlotWriter {
public:
    static std::unique_ptr<SlotWriter> create(std::shared_ptr<caliper_gfx::VulkanDevice> device,
                                              std::string* error);
    SlotWriter(const SlotWriter&) = delete;
    SlotWriter& operator=(const SlotWriter&) = delete;
    ~SlotWriter();

    VkRenderPass pass() const { return pass_; }
    // The command buffer inside the cleared pass, or VK_NULL_HANDLE.
    VkCommandBuffer begin(const SlotImage& slot, const VkClearColorValue& clear);
    bool finish(const SlotImage& slot);

private:
    explicit SlotWriter(std::shared_ptr<caliper_gfx::VulkanDevice> device) : device_(std::move(device)) {}
    std::shared_ptr<caliper_gfx::VulkanDevice> device_;
    VkRenderPass pass_ = VK_NULL_HANDLE;
    VkCommandPool pool_ = VK_NULL_HANDLE;
    VkCommandBuffer command_ = VK_NULL_HANDLE;
    VkFence fence_ = VK_NULL_HANDLE;
};

// The app acquires each new front slot from VK_QUEUE_FAMILY_EXTERNAL on the
// renderer queue, from the display thread. A fence signal from vkQueueSubmit
// includes all earlier work on the queue, thus the fence of an acquire also
// covers the last app frame that read the previous front.
class SlotReader {
public:
    static std::unique_ptr<SlotReader> create(std::shared_ptr<caliper_gfx::VulkanDevice> device,
                                              std::string* error);
    SlotReader(const SlotReader&) = delete;
    SlotReader& operator=(const SlotReader&) = delete;
    // Waits for an acquire in flight with no limit. If that wait fails, the
    // reader keeps its fence and command pool, as the renderer does at shutdown.
    ~SlotReader();

    bool acquire(const SlotImage& slot);
    // VK_SUCCESS when no acquire is in flight, VK_NOT_READY, or an error.
    VkResult status();

private:
    explicit SlotReader(std::shared_ptr<caliper_gfx::VulkanDevice> device) : device_(std::move(device)) {}
    std::shared_ptr<caliper_gfx::VulkanDevice> device_;
    VkCommandPool pool_ = VK_NULL_HANDLE;
    VkCommandBuffer command_ = VK_NULL_HANDLE;
    VkFence fence_ = VK_NULL_HANDLE;
    bool pending_ = false;
};

// Sends one reply. A descriptor goes only with the first bytes, and this call
// closes it after the send, also after a failure. Linux has no SO_NOSIGPIPE,
// thus each send uses MSG_NOSIGNAL, as in src/host/net/ws.cpp.
bool send_reply(int socket, const Reply& reply, int fd);

// The app reads the frame socket only through receive(), because recv() on
// Linux discards a descriptor. A descriptor stays here across a partial reply.
class DescriptorReader {
public:
    DescriptorReader() = default;
    DescriptorReader(const DescriptorReader&) = delete;
    DescriptorReader& operator=(const DescriptorReader&) = delete;
    ~DescriptorReader();

    // The same result as recv(). New descriptors close on exec.
    ssize_t receive(int socket, void* data, size_t size);
    // After a whole reply: moves out its descriptor, or -1. False if a second
    // descriptor or a truncated control message came with the reply. This
    // reader closes each extra descriptor.
    bool take(int& fd);

private:
    int fd_ = -1;
    bool extra_ = false;
};

} // namespace caliper_surface
