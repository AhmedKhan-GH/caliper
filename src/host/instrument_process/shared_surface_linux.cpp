#include "shared_surface_linux.h"

#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <sys/socket.h>
#include <unistd.h>
#include <utility>

namespace caliper_surface {
namespace {
using caliper_gfx::VulkanDevice;

constexpr VkFormat kFormat = VK_FORMAT_R8G8B8A8_UNORM;  // The offscreen canvas format.
constexpr VkImageUsageFlags kUsage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
constexpr auto kHandle = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT;
constexpr VkImageSubresourceRange kColor{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
// Both sides of an ownership transfer use the same layouts. The child discards
// the old contents of a slot, thus the app never releases a slot back.
constexpr VkImageLayout kDrawn = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
constexpr VkImageLayout kSampled = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;

bool fail(std::string* error, const char* why) {
    if (error) *error = why;
    return false;
}

// Physical device queries go to the instance of this device, never to the
// instance that volk loaded last.
template <class Function>
Function instance_function(const VulkanDevice& d, const char* name) {
    return reinterpret_cast<Function>(vkGetInstanceProcAddr(d.instance, name));
}

// The image must allow the opaque descriptor (vkGetPhysicalDeviceImageFormatProperties2
// with VkPhysicalDeviceExternalImageFormatInfo) and fit the image and framebuffer limits.
bool shareable(const VulkanDevice& d, VkExtent2D extent, VkExternalMemoryFeatureFlags feature) {
    const auto query = instance_function<PFN_vkGetPhysicalDeviceImageFormatProperties2>(
        d, "vkGetPhysicalDeviceImageFormatProperties2");
    if (!query || !d.external_fd || !extent.width || !extent.height) return false;
    VkPhysicalDeviceExternalImageFormatInfo external{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_IMAGE_FORMAT_INFO};
    external.handleType = kHandle;
    VkPhysicalDeviceImageFormatInfo2 info{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_FORMAT_INFO_2, &external};
    info.format = kFormat;
    info.type = VK_IMAGE_TYPE_2D;
    info.tiling = VK_IMAGE_TILING_OPTIMAL;
    info.usage = kUsage;
    VkExternalImageFormatProperties supported{VK_STRUCTURE_TYPE_EXTERNAL_IMAGE_FORMAT_PROPERTIES};
    VkImageFormatProperties2 properties{VK_STRUCTURE_TYPE_IMAGE_FORMAT_PROPERTIES_2, &supported};
    if (query(d.physical, &info, &properties) != VK_SUCCESS) return false;
    const auto& image = properties.imageFormatProperties.maxExtent;
    const auto& limits = d.properties.limits;
    return (supported.externalMemoryProperties.externalMemoryFeatures & feature) &&
           extent.width <= image.width && extent.height <= image.height &&
           extent.width <= limits.maxFramebufferWidth && extent.height <= limits.maxFramebufferHeight;
}

// The same VkImageCreateInfo on both sides, as the import of a dedicated
// allocation requires.
bool make_image(SlotImage& slot) {
    const auto& d = *slot.device;
    VkExternalMemoryImageCreateInfo external{VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_IMAGE_CREATE_INFO};
    external.handleTypes = kHandle;
    VkImageCreateInfo info{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, &external};
    info.imageType = VK_IMAGE_TYPE_2D;
    info.format = kFormat;
    info.extent = {slot.extent.width, slot.extent.height, 1};
    info.mipLevels = info.arrayLayers = 1;
    info.samples = VK_SAMPLE_COUNT_1_BIT;
    info.tiling = VK_IMAGE_TILING_OPTIMAL;
    info.usage = kUsage;
    info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    info.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    return d.vk.vkCreateImage(d.device, &info, nullptr, &slot.image) == VK_SUCCESS;
}

// The size and the lowest device-local memory type of the image. The UUID check
// makes these values equal on both sides.
bool memory_for(const SlotImage& slot, VkMemoryAllocateInfo& alloc) {
    const auto& d = *slot.device;
    const auto properties = instance_function<PFN_vkGetPhysicalDeviceMemoryProperties>(
        d, "vkGetPhysicalDeviceMemoryProperties");
    if (!properties) return false;
    VkImageMemoryRequirementsInfo2 info{VK_STRUCTURE_TYPE_IMAGE_MEMORY_REQUIREMENTS_INFO_2};
    info.image = slot.image;
    VkMemoryRequirements2 required{VK_STRUCTURE_TYPE_MEMORY_REQUIREMENTS_2};
    d.vk.vkGetImageMemoryRequirements2(d.device, &info, &required);
    VkPhysicalDeviceMemoryProperties memory{};
    properties(d.physical, &memory);
    for (uint32_t i = 0; i < memory.memoryTypeCount; ++i) {
        if (!(required.memoryRequirements.memoryTypeBits & (1u << i)) ||
            !(memory.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT))
            continue;
        alloc.allocationSize = required.memoryRequirements.size;
        alloc.memoryTypeIndex = i;
        return true;
    }
    return false;
}

bool finish_slot(SlotImage& slot, VkRenderPass pass) {
    const auto& d = *slot.device;
    if (d.vk.vkBindImageMemory(d.device, slot.image, slot.memory, 0) != VK_SUCCESS) return false;
    VkImageViewCreateInfo view{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
    view.image = slot.image;
    view.viewType = VK_IMAGE_VIEW_TYPE_2D;
    view.format = kFormat;
    view.subresourceRange = kColor;
    if (d.vk.vkCreateImageView(d.device, &view, nullptr, &slot.view) != VK_SUCCESS) return false;
    if (!pass) return true;
    VkFramebufferCreateInfo target{VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO};
    target.renderPass = pass;
    target.attachmentCount = 1;
    target.pAttachments = &slot.view;
    target.width = slot.extent.width;
    target.height = slot.extent.height;
    target.layers = 1;
    return d.vk.vkCreateFramebuffer(d.device, &target, nullptr, &slot.framebuffer) == VK_SUCCESS;
}

bool make_commands(const VulkanDevice& d, VkCommandPool& pool, VkCommandBuffer& command, VkFence& fence) {
    VkCommandPoolCreateInfo pool_info{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    pool_info.queueFamilyIndex = d.family;
    pool_info.flags = VK_COMMAND_POOL_CREATE_TRANSIENT_BIT;
    if (d.vk.vkCreateCommandPool(d.device, &pool_info, nullptr, &pool) != VK_SUCCESS) return false;
    VkCommandBufferAllocateInfo alloc{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    alloc.commandPool = pool;
    alloc.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    alloc.commandBufferCount = 1;
    if (d.vk.vkAllocateCommandBuffers(d.device, &alloc, &command) != VK_SUCCESS) return false;
    VkFenceCreateInfo fence_info{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    return d.vk.vkCreateFence(d.device, &fence_info, nullptr, &fence) == VK_SUCCESS;
}

bool begin_commands(const VulkanDevice& d, VkCommandPool pool, VkCommandBuffer command) {
    VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    return d.vk.vkResetCommandPool(d.device, pool, 0) == VK_SUCCESS &&
           d.vk.vkBeginCommandBuffer(command, &begin) == VK_SUCCESS;
}

bool end_commands(const VulkanDevice& d, VkCommandBuffer command, VkFence fence) {
    return d.vk.vkEndCommandBuffer(command) == VK_SUCCESS &&
           d.vk.vkResetFences(d.device, 1, &fence) == VK_SUCCESS;
}

VkResult submit(const VulkanDevice& d, VkCommandBuffer command, VkFence fence) {
    VkSubmitInfo work{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    work.commandBufferCount = 1;
    work.pCommandBuffers = &command;
    return d.vk.vkQueueSubmit(d.queue, 1, &work, fence);
}

void destroy_commands(const VulkanDevice& d, VkCommandPool pool, VkFence fence) {
    if (fence) d.vk.vkDestroyFence(d.device, fence, nullptr);
    if (pool) d.vk.vkDestroyCommandPool(d.device, pool, nullptr);
}

struct Descriptor {
    int fd;
    ~Descriptor() {
        if (fd >= 0) close(fd);
    }
};
} // namespace

bool device_ids(const VulkanDevice& device, DeviceIds& out) {
    const auto query = instance_function<PFN_vkGetPhysicalDeviceProperties2>(device, "vkGetPhysicalDeviceProperties2");
    if (!query || !device.physical) return false;
    VkPhysicalDeviceIDProperties id{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES};
    VkPhysicalDeviceProperties2 properties{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &id};
    query(device.physical, &properties);
    std::copy_n(id.deviceUUID, VK_UUID_SIZE, out.begin());
    std::copy_n(id.driverUUID, VK_UUID_SIZE, out.begin() + VK_UUID_SIZE);
    return true;
}

std::string format_ids(const DeviceIds& ids) {
    static constexpr char kDigits[] = "0123456789abcdef";
    std::string text;
    for (const uint8_t byte : ids) {
        text += kDigits[byte >> 4];
        text += kDigits[byte & 15];
    }
    return text;
}

bool parse_ids(const char* text, DeviceIds& out) {
    if (!text || std::strlen(text) != 2 * out.size()) return false;
    auto digit = [](char c) {
        return c >= '0' && c <= '9' ? c - '0' : c >= 'a' && c <= 'f' ? c - 'a' + 10 : -1;
    };
    for (size_t i = 0; i < out.size(); ++i) {
        const int high = digit(text[2 * i]), low = digit(text[2 * i + 1]);
        if (high < 0 || low < 0) return false;
        out[i] = static_cast<uint8_t>(high << 4 | low);
    }
    return true;
}

SlotImage::~SlotImage() {
    if (!device) return;
    const auto& d = *device;
    if (framebuffer) d.vk.vkDestroyFramebuffer(d.device, framebuffer, nullptr);
    if (view) d.vk.vkDestroyImageView(d.device, view, nullptr);
    if (image) d.vk.vkDestroyImage(d.device, image, nullptr);
    if (memory) d.vk.vkFreeMemory(d.device, memory, nullptr);
}

std::unique_ptr<SlotImage> create_slot(std::shared_ptr<VulkanDevice> device, VkExtent2D extent,
                                       VkRenderPass pass, std::string* error) {
    if (!device || !shareable(*device, extent, VK_EXTERNAL_MEMORY_FEATURE_EXPORTABLE_BIT)) {
        fail(error, "This Vulkan device cannot export an image of this size.");
        return {};
    }
    auto slot = std::make_unique<SlotImage>();
    slot->device = std::move(device);
    slot->extent = extent;
    VkMemoryAllocateInfo alloc{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    if (!make_image(*slot) || !memory_for(*slot, alloc)) {
        fail(error, "Vulkan could not create the instrument image.");
        return {};
    }
    VkMemoryDedicatedAllocateInfo dedicated{VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO};
    dedicated.image = slot->image;
    VkExportMemoryAllocateInfo exported{VK_STRUCTURE_TYPE_EXPORT_MEMORY_ALLOCATE_INFO, &dedicated};
    exported.handleTypes = kHandle;
    alloc.pNext = &exported;
    const auto& d = *slot->device;
    if (d.vk.vkAllocateMemory(d.device, &alloc, nullptr, &slot->memory) != VK_SUCCESS ||
        !finish_slot(*slot, pass)) {
        fail(error, "Vulkan could not allocate the instrument image.");
        return {};
    }
    return slot;
}

int export_slot(const SlotImage& slot) {
    const auto& d = *slot.device;
    VkMemoryGetFdInfoKHR info{VK_STRUCTURE_TYPE_MEMORY_GET_FD_INFO_KHR};
    info.memory = slot.memory;
    info.handleType = kHandle;
    int fd = -1;
    if (!d.vk.vkGetMemoryFdKHR || d.vk.vkGetMemoryFdKHR(d.device, &info, &fd) != VK_SUCCESS) return -1;
    // Linux has no POSIX_SPAWN_CLOEXEC_DEFAULT. Keep the memory out of later children.
    if (fcntl(fd, F_SETFD, FD_CLOEXEC) == -1) {
        close(fd);
        return -1;
    }
    return fd;
}

std::shared_ptr<SlotImage> import_slot(std::shared_ptr<VulkanDevice> device, VkExtent2D extent, int fd,
                                       std::string* error) {
    Descriptor owned{fd};
    if (fd < 0 || !device || !shareable(*device, extent, VK_EXTERNAL_MEMORY_FEATURE_IMPORTABLE_BIT)) {
        fail(error, "This Vulkan device cannot import an image of this size.");
        return {};
    }
    auto slot = std::make_shared<SlotImage>();
    slot->device = std::move(device);
    slot->extent = extent;
    VkMemoryAllocateInfo alloc{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    if (!make_image(*slot) || !memory_for(*slot, alloc)) {
        fail(error, "Vulkan could not create the instrument image.");
        return {};
    }
    VkMemoryDedicatedAllocateInfo dedicated{VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO};
    dedicated.image = slot->image;
    VkImportMemoryFdInfoKHR imported{VK_STRUCTURE_TYPE_IMPORT_MEMORY_FD_INFO_KHR, &dedicated};
    imported.handleType = kHandle;
    imported.fd = owned.fd;
    alloc.pNext = &imported;
    const auto& d = *slot->device;
    if (d.vk.vkAllocateMemory(d.device, &alloc, nullptr, &slot->memory) != VK_SUCCESS) {
        fail(error, "Vulkan could not import the instrument memory.");
        return {};
    }
    owned.fd = -1;  // The driver owns the descriptor of a successful import.
    if (!finish_slot(*slot, VK_NULL_HANDLE)) {
        fail(error, "Vulkan could not bind the instrument memory.");
        return {};
    }
    return slot;
}

std::unique_ptr<SlotWriter> SlotWriter::create(std::shared_ptr<VulkanDevice> device, std::string* error) {
    if (!device) {
        fail(error, "The instrument process has no Vulkan device.");
        return {};
    }
    std::unique_ptr<SlotWriter> writer(new SlotWriter(std::move(device)));
    const auto& d = *writer->device_;
    VkAttachmentDescription attachment{};
    attachment.format = kFormat;
    attachment.samples = VK_SAMPLE_COUNT_1_BIT;
    attachment.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
    attachment.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    attachment.stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
    attachment.stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
    // The child clears each slot and does not need its old contents.
    attachment.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    attachment.finalLayout = kDrawn;
    VkAttachmentReference reference{0, kDrawn};
    VkSubpassDescription subpass{};
    subpass.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
    subpass.colorAttachmentCount = 1;
    subpass.pColorAttachments = &reference;
    VkSubpassDependency dependency{};
    dependency.srcSubpass = VK_SUBPASS_EXTERNAL;
    dependency.dstSubpass = 0;
    dependency.srcStageMask = dependency.dstStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
    dependency.dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
    VkRenderPassCreateInfo info{VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO};
    info.attachmentCount = info.subpassCount = info.dependencyCount = 1;
    info.pAttachments = &attachment;
    info.pSubpasses = &subpass;
    info.pDependencies = &dependency;
    if (d.vk.vkCreateRenderPass(d.device, &info, nullptr, &writer->pass_) != VK_SUCCESS ||
        !make_commands(d, writer->pool_, writer->command_, writer->fence_)) {
        fail(error, "Vulkan could not create the instrument frame commands.");
        return {};
    }
    return writer;
}

SlotWriter::~SlotWriter() {
    // finish() waited for each submission.
    const auto& d = *device_;
    destroy_commands(d, pool_, fence_);
    if (pass_) d.vk.vkDestroyRenderPass(d.device, pass_, nullptr);
}

VkCommandBuffer SlotWriter::begin(const SlotImage& slot, const VkClearColorValue& clear) {
    const auto& d = *device_;
    if (!slot.framebuffer || !begin_commands(d, pool_, command_)) return VK_NULL_HANDLE;
    VkClearValue value{};
    value.color = clear;
    VkRenderPassBeginInfo pass{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO};
    pass.renderPass = pass_;
    pass.framebuffer = slot.framebuffer;
    pass.renderArea.extent = slot.extent;
    pass.clearValueCount = 1;
    pass.pClearValues = &value;
    d.vk.vkCmdBeginRenderPass(command_, &pass, VK_SUBPASS_CONTENTS_INLINE);
    return command_;
}

bool SlotWriter::finish(const SlotImage& slot) {
    const auto& d = *device_;
    d.vk.vkCmdEndRenderPass(command_);
    // The release half of the ownership transfer (Vulkan specification, Queue
    // Family Ownership Transfer). The app acquire has the same layouts.
    VkImageMemoryBarrier release{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
    release.srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
    release.oldLayout = kDrawn;
    release.newLayout = kSampled;
    release.srcQueueFamilyIndex = d.family;
    release.dstQueueFamilyIndex = VK_QUEUE_FAMILY_EXTERNAL;
    release.image = slot.image;
    release.subresourceRange = kColor;
    d.vk.vkCmdPipelineBarrier(command_, VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                              VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, 0, 0, nullptr, 0, nullptr, 1, &release);
    return end_commands(d, command_, fence_) && submit(d, command_, fence_) == VK_SUCCESS &&
           d.vk.vkWaitForFences(d.device, 1, &fence_, VK_TRUE, UINT64_MAX) == VK_SUCCESS;
}

struct SlotReader::Submission {
    explicit Submission(std::shared_ptr<VulkanDevice> device) : device(std::move(device)) {}
    ~Submission() { destroy_commands(*device, pool, fence); }

    std::shared_ptr<VulkanDevice> device;
    std::shared_ptr<SlotImage> image;
    VkCommandPool pool = VK_NULL_HANDLE;
    VkCommandBuffer command = VK_NULL_HANDLE;
    VkFence fence = VK_NULL_HANDLE;
    VkResult submit_result = VK_SUCCESS;
};

SlotReader::SlotReader(std::shared_ptr<VulkanDevice> device)
    : submission_(std::make_unique<Submission>(std::move(device))) {}

std::unique_ptr<SlotReader> SlotReader::create(std::shared_ptr<VulkanDevice> device, std::string* error) {
    if (!device || !device->external_fd) {
        fail(error, "The Vulkan device cannot import instrument images.");
        return {};
    }
    std::unique_ptr<SlotReader> reader(new SlotReader(std::move(device)));
    auto& s = *reader->submission_;
    if (!make_commands(*s.device, s.pool, s.command, s.fence)) {
        fail(error, "Vulkan could not create the instrument acquire commands.");
        return {};
    }
    return reader;
}

SlotReader::~SlotReader() {
    const auto& s = *submission_;
    if (!s.image) return;
    const auto& d = *s.device;
    // Match VulkanSlotFrame retirement. A failed submit can leave the fence unsignaled.
    if (s.submit_result == VK_SUCCESS &&
        d.vk.vkWaitForFences(d.device, 1, &s.fence, VK_TRUE, UINT64_MAX) == VK_SUCCESS) return;
    const auto result = d.vk.vkDeviceWaitIdle(d.device);
    if (result != VK_SUCCESS && result != VK_ERROR_DEVICE_LOST) {
        std::fprintf(stderr, "[vulkan] Cannot confirm instrument acquire retirement (%d)\n", int(result));
        submission_.release();
    }
}

bool SlotReader::acquire(const std::shared_ptr<SlotImage>& slot) {
    auto& s = *submission_;
    const auto& d = *s.device;
    if (s.image || !begin_commands(d, s.pool, s.command)) return false;
    // The acquire half of the ownership transfer, with the layouts of the child release.
    VkImageMemoryBarrier acquire{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
    acquire.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
    acquire.oldLayout = kDrawn;
    acquire.newLayout = kSampled;
    acquire.srcQueueFamilyIndex = VK_QUEUE_FAMILY_EXTERNAL;
    acquire.dstQueueFamilyIndex = d.family;
    acquire.image = slot->image;
    acquire.subresourceRange = kColor;
    d.vk.vkCmdPipelineBarrier(s.command, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                              0, 0, nullptr, 0, nullptr, 1, &acquire);
    if (!end_commands(d, s.command, s.fence)) return false;
    s.image = slot;
    s.submit_result = submit(d, s.command, s.fence);
    return s.submit_result == VK_SUCCESS;
}

VkResult SlotReader::status() {
    auto& s = *submission_;
    if (!s.image) return VK_SUCCESS;
    if (s.submit_result != VK_SUCCESS) return s.submit_result;
    const auto& d = *s.device;
    const VkResult result = d.vk.vkGetFenceStatus(d.device, s.fence);
    if (result == VK_SUCCESS) s.image.reset();
    return result;
}

bool send_reply(int socket, const Reply& reply, int fd) {
    Descriptor owned{fd};
    const auto* data = reinterpret_cast<const char*>(&reply);
    size_t remaining = sizeof(reply);
    bool attach = fd >= 0;
    while (remaining) {
        iovec io{const_cast<char*>(data), remaining};
        msghdr message{};
        message.msg_iov = &io;
        message.msg_iovlen = 1;
        alignas(cmsghdr) char control[CMSG_SPACE(sizeof(int))]{};
        if (attach) {
            message.msg_control = control;
            message.msg_controllen = sizeof(control);
            auto* header = CMSG_FIRSTHDR(&message);
            header->cmsg_level = SOL_SOCKET;
            header->cmsg_type = SCM_RIGHTS;
            header->cmsg_len = CMSG_LEN(sizeof(int));
            std::memcpy(CMSG_DATA(header), &fd, sizeof(fd));
        }
        const auto n = sendmsg(socket, &message, MSG_NOSIGNAL);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) return false;
        // A retry sends the remainder without the descriptor.
        attach = false;
        remaining -= n;
        data += n;
    }
    return true;
}

DescriptorReader::~DescriptorReader() {
    if (fd_ >= 0) close(fd_);
}

ssize_t DescriptorReader::receive(int socket, void* data, size_t size) {
    iovec io{data, size};
    msghdr message{};
    message.msg_iov = &io;
    message.msg_iovlen = 1;
    alignas(cmsghdr) char control[CMSG_SPACE(sizeof(int))]{};
    message.msg_control = control;
    message.msg_controllen = sizeof(control);
    const auto n = recvmsg(socket, &message, MSG_CMSG_CLOEXEC);
    if (n <= 0) return n;
    // The kernel closes the descriptors that do not fit and reports MSG_CTRUNC.
    if (message.msg_flags & MSG_CTRUNC) extra_ = true;
    for (auto* header = CMSG_FIRSTHDR(&message); header; header = CMSG_NXTHDR(&message, header)) {
        if (header->cmsg_level != SOL_SOCKET || header->cmsg_type != SCM_RIGHTS) continue;
        const size_t count = (header->cmsg_len - CMSG_LEN(0)) / sizeof(int);
        for (size_t i = 0; i < count; ++i) {
            int fd;
            std::memcpy(&fd, CMSG_DATA(header) + i * sizeof(int), sizeof(fd));
            if (fd_ < 0 && !extra_) {
                fd_ = fd;
            } else {
                close(fd);
                extra_ = true;
            }
        }
    }
    return n;
}

bool DescriptorReader::take(int& fd) {
    fd = std::exchange(fd_, -1);
    return !std::exchange(extra_, false);
}

} // namespace caliper_surface
