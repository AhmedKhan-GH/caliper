// Private render targets for the Linux window and offscreen canvas.
#pragma once

#include "gfx/vulkan_device.h"

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace caliper_host::linux_vk {

// Match the desktop renderers' three frames in flight. The ImGui vertex
// buffers rotate by submission, independently of the acquired image index.
constexpr uint32_t kMaxFramesInFlight = 3;
constexpr uint32_t kMinImageCount = 2;  // ImGui_ImplVulkan_InitInfo::MinImageCount
constexpr VkImageSubresourceRange kColor{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};

inline void check(VkResult result, const char* operation) {
    if (result == VK_SUCCESS) return;
    const char* reason = result == VK_ERROR_DEVICE_LOST ? "device lost" :
                         result == VK_ERROR_SURFACE_LOST_KHR ? "surface lost" : "VkResult";
    throw std::runtime_error(std::string(operation) + " (" + reason + " " +
                             std::to_string(int(result)) + ")");
}

struct Target {
    VkImage image = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;  // Only the private color target owns its image.
    VkImageView view = VK_NULL_HANDLE;
    VkFramebuffer framebuffer = VK_NULL_HANDLE;
    // Presentation consumes this semaphore. Reacquisition of this same image
    // orders the next signal after that wait, unlike the submission fence.
    VkSemaphore present = VK_NULL_HANDLE;
};

class Targets {
public:
    explicit Targets(caliper_gfx::VulkanDevice& device) : d(device), vk(d.vk) {}
    Targets(const Targets&) = delete;
    Targets& operator=(const Targets&) = delete;

    ~Targets() {
        clear();
        if (pass) vk.vkDestroyRenderPass(d.device, pass, nullptr);
        if (surface) vkDestroySurfaceKHR(d.instance, surface, nullptr);
    }

    VkSurfaceKHR surface = VK_NULL_HANDLE;
    VkRenderPass pass = VK_NULL_HANDLE;
    VkSwapchainKHR swapchain = VK_NULL_HANDLE;
    VkExtent2D extent{};
    VkExtent2D requested{};
    VkFormat format = VK_FORMAT_R8G8B8A8_UNORM;
    std::vector<Target> images;
    Target color;
    bool direct_copy = true;

    void init() {
        if (surface) format = surface_format();
        VkFormatProperties properties{};
        vkGetPhysicalDeviceFormatProperties(d.physical, format, &properties);
        constexpr auto required = VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT |
                                  VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BLEND_BIT |
                                  VK_FORMAT_FEATURE_TRANSFER_SRC_BIT;
        if ((properties.optimalTilingFeatures & required) != required)
            throw std::runtime_error("The Vulkan color format lacks blending or transfer support.");
        VkAttachmentDescription attachment{};
        attachment.format = format;
        attachment.samples = VK_SAMPLE_COUNT_1_BIT;
        attachment.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        attachment.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        attachment.stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
        attachment.stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
        attachment.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        attachment.finalLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        VkAttachmentReference ref{0, attachment.finalLayout};
        VkSubpassDescription subpass{};
        subpass.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
        subpass.colorAttachmentCount = 1;
        subpass.pColorAttachments = &ref;
        VkSubpassDependency acquire{};
        acquire.srcSubpass = VK_SUBPASS_EXTERNAL;
        acquire.dstSubpass = 0;
        acquire.srcStageMask = acquire.dstStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
        acquire.dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
        VkRenderPassCreateInfo info{VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO};
        info.attachmentCount = info.subpassCount = info.dependencyCount = 1;
        info.pAttachments = &attachment;
        info.pSubpasses = &subpass;
        info.pDependencies = &acquire;
        check(vk.vkCreateRenderPass(d.device, &info, nullptr, &pass), "vkCreateRenderPass");
    }

    // The caller drains prior use before resize. A zero extent or out-of-date
    // surface defers creation until the host starts another frame.
    bool resize(VkExtent2D size) {
        clear();
        requested = extent = size;
        if (!surface) {
            make_color();
            return true;
        }
        if (format != surface_format())
            throw std::runtime_error("The window surface format changed.");
        VkSurfaceCapabilitiesKHR caps{};
        check(vkGetPhysicalDeviceSurfaceCapabilitiesKHR(d.physical, surface, &caps),
              "vkGetPhysicalDeviceSurfaceCapabilitiesKHR");
        if (caps.currentExtent.width != UINT32_MAX) {
            extent = caps.currentExtent;
        } else {
            extent.width = std::clamp(size.width, caps.minImageExtent.width, caps.maxImageExtent.width);
            extent.height = std::clamp(size.height, caps.minImageExtent.height, caps.maxImageExtent.height);
        }
        if (!extent.width || !extent.height) return false;
        check_extent();
        if (!(caps.supportedUsageFlags & VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT) ||
            !(caps.supportedUsageFlags & (VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT)) ||
            !(caps.supportedCompositeAlpha & VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR) ||
            !(caps.supportedTransforms & VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR) || !caps.maxImageArrayLayers)
            throw std::runtime_error("The Vulkan surface cannot present a readable opaque color target.");

        uint32_t count = std::max(caps.minImageCount, kMaxFramesInFlight);
        if (caps.maxImageCount) count = std::min(count, caps.maxImageCount);
        if (count < caps.minImageCount || count < kMinImageCount)
            throw std::runtime_error("The surface cannot supply the ImGui swapchain images.");
        direct_copy = (caps.supportedUsageFlags & VK_IMAGE_USAGE_TRANSFER_SRC_BIT) != 0;
        if (!direct_copy) make_color();
        VkSwapchainCreateInfoKHR info{VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR};
        info.surface = surface;
        info.minImageCount = count;
        info.imageFormat = format;
        info.imageColorSpace = VK_COLOR_SPACE_SRGB_NONLINEAR_KHR;
        info.imageExtent = extent;
        info.imageArrayLayers = 1;
        info.imageUsage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                          (direct_copy ? VK_IMAGE_USAGE_TRANSFER_SRC_BIT : VK_IMAGE_USAGE_TRANSFER_DST_BIT);
        info.imageSharingMode = VK_SHARING_MODE_EXCLUSIVE;
        info.preTransform = VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR;
        info.compositeAlpha = VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR;
        info.presentMode = VK_PRESENT_MODE_FIFO_KHR;
        info.clipped = VK_FALSE;  // Capture includes occluded pixels.
        VkSwapchainKHR chain = VK_NULL_HANDLE;
        const auto result = vk.vkCreateSwapchainKHR(d.device, &info, nullptr, &chain);
        if (result == VK_ERROR_OUT_OF_DATE_KHR) return false;
        check(result, "vkCreateSwapchainKHR");
        swapchain = chain;
        uint32_t n = 0;
        check(vk.vkGetSwapchainImagesKHR(d.device, swapchain, &n, nullptr), "vkGetSwapchainImagesKHR");
        std::vector<VkImage> handles(n);
        check(vk.vkGetSwapchainImagesKHR(d.device, swapchain, &n, handles.data()), "vkGetSwapchainImagesKHR");
        if (n < count) throw std::runtime_error("The swapchain returned too few images.");
        images.resize(n);
        for (uint32_t i = 0; i < n; ++i) {
            images[i].image = handles[i];
            make_framebuffer(images[i]);
            VkSemaphoreCreateInfo semaphore{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
            check(vk.vkCreateSemaphore(d.device, &semaphore, nullptr, &images[i].present), "vkCreateSemaphore");
        }
        return true;
    }

private:
    void make_color() {
        check_extent();
        VkImageCreateInfo desc{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
        desc.imageType = VK_IMAGE_TYPE_2D;
        desc.format = format;
        desc.extent = {extent.width, extent.height, 1};
        desc.mipLevels = desc.arrayLayers = 1;
        desc.samples = VK_SAMPLE_COUNT_1_BIT;
        desc.tiling = VK_IMAGE_TILING_OPTIMAL;
        desc.usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
        check(vk.vkCreateImage(d.device, &desc, nullptr, &color.image), "vkCreateImage");
        VkMemoryRequirements req{};
        vk.vkGetImageMemoryRequirements(d.device, color.image, &req);
        VkPhysicalDeviceMemoryProperties memory{};
        vkGetPhysicalDeviceMemoryProperties(d.physical, &memory);
        VkMemoryDedicatedAllocateInfo dedicated{VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO};
        dedicated.image = color.image;
        VkMemoryAllocateInfo alloc{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        alloc.pNext = &dedicated;
        alloc.allocationSize = req.size;
        while (alloc.memoryTypeIndex < memory.memoryTypeCount &&
               (!(req.memoryTypeBits & (1u << alloc.memoryTypeIndex)) ||
                !(memory.memoryTypes[alloc.memoryTypeIndex].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)))
            ++alloc.memoryTypeIndex;
        if (alloc.memoryTypeIndex == memory.memoryTypeCount)
            throw std::runtime_error("No Vulkan device memory for the color target.");
        check(vk.vkAllocateMemory(d.device, &alloc, nullptr, &color.memory), "vkAllocateMemory");
        check(vk.vkBindImageMemory(d.device, color.image, color.memory, 0), "vkBindImageMemory");
        make_framebuffer(color);
    }

public:
    // Copy the same composited pixels to the host and, on a write-only
    // surface, to the acquired image. The pass never needs a second draw.
    void finish(VkCommandBuffer cmd, const Target& target, const Target* window, VkBuffer readback) const {
        VkImageMemoryBarrier barrier{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
        barrier.srcQueueFamilyIndex = barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        barrier.image = target.image;
        barrier.subresourceRange = kColor;
        barrier.oldLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        barrier.srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
        VkPipelineStageFlags stage = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
        if (readback) {
            barrier.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
            barrier.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
            vk.vkCmdPipelineBarrier(cmd, stage, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                    0, 0, nullptr, 0, nullptr, 1, &barrier);
            VkBufferImageCopy region{};
            region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
            region.imageExtent = {extent.width, extent.height, 1};
            vk.vkCmdCopyImageToBuffer(cmd, target.image, barrier.newLayout, readback, 1, &region);
            VkMemoryBarrier host{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
            host.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
            host.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
            vk.vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT,
                                    0, 1, &host, 0, nullptr, 0, nullptr);
            if (!window) return;
            stage = VK_PIPELINE_STAGE_TRANSFER_BIT;
            if (window != &target) {
                barrier.image = window->image;
                barrier.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
                barrier.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
                barrier.srcAccessMask = 0;
                barrier.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
                vk.vkCmdPipelineBarrier(cmd, stage, stage, 0, 0, nullptr, 0, nullptr, 1, &barrier);
                VkImageCopy copy{};
                copy.srcSubresource = copy.dstSubresource = region.imageSubresource;
                copy.extent = region.imageExtent;
                vk.vkCmdCopyImage(cmd, target.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                  window->image, barrier.newLayout, 1, &copy);
            }
            barrier.oldLayout = barrier.newLayout;
            barrier.srcAccessMask = barrier.dstAccessMask;
        }
        barrier.newLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;
        barrier.dstAccessMask = 0;
        vk.vkCmdPipelineBarrier(cmd, stage, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
                                0, 0, nullptr, 0, nullptr, 1, &barrier);
    }

private:
    caliper_gfx::VulkanDevice& d;
    const VolkDeviceTable& vk;

    VkFormat surface_format() const {
        uint32_t n = 0;
        check(vkGetPhysicalDeviceSurfacePresentModesKHR(d.physical, surface, &n, nullptr),
              "vkGetPhysicalDeviceSurfacePresentModesKHR");
        std::vector<VkPresentModeKHR> modes(n);
        check(vkGetPhysicalDeviceSurfacePresentModesKHR(d.physical, surface, &n, modes.data()),
              "vkGetPhysicalDeviceSurfacePresentModesKHR");
        if (std::find(modes.begin(), modes.end(), VK_PRESENT_MODE_FIFO_KHR) == modes.end())
            throw std::runtime_error("The window surface lacks FIFO presentation.");
        check(vkGetPhysicalDeviceSurfaceFormatsKHR(d.physical, surface, &n, nullptr),
              "vkGetPhysicalDeviceSurfaceFormatsKHR");
        std::vector<VkSurfaceFormatKHR> formats(n);
        check(vkGetPhysicalDeviceSurfaceFormatsKHR(d.physical, surface, &n, formats.data()),
              "vkGetPhysicalDeviceSurfaceFormatsKHR");
        for (auto preferred : {VK_FORMAT_B8G8R8A8_UNORM, VK_FORMAT_R8G8B8A8_UNORM})
            for (const auto& f : formats)
                if (f.colorSpace == VK_COLOR_SPACE_SRGB_NONLINEAR_KHR &&
                    (f.format == preferred || (n == 1 && f.format == VK_FORMAT_UNDEFINED)))
                    return preferred;
        throw std::runtime_error("The window surface lacks an RGBA8 or BGRA8 UNORM format.");
    }

    void check_extent() const {
        const auto& limits = d.properties.limits;
        if (!extent.width || !extent.height || extent.width > limits.maxFramebufferWidth ||
            extent.height > limits.maxFramebufferHeight || extent.width > limits.maxViewportDimensions[0] ||
            extent.height > limits.maxViewportDimensions[1] || extent.width > limits.maxImageDimension2D ||
            extent.height > limits.maxImageDimension2D || extent.width > std::numeric_limits<int>::max() / 4 ||
            extent.height > std::numeric_limits<int>::max())
            throw std::runtime_error("The framebuffer size exceeds the Vulkan device or readback limits.");
    }

    void make_framebuffer(Target& target) {
        VkImageViewCreateInfo view{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
        view.image = target.image;
        view.viewType = VK_IMAGE_VIEW_TYPE_2D;
        view.format = format;
        view.subresourceRange = kColor;
        check(vk.vkCreateImageView(d.device, &view, nullptr, &target.view), "vkCreateImageView");
        VkFramebufferCreateInfo info{VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO};
        info.renderPass = pass;
        info.attachmentCount = 1;
        info.pAttachments = &target.view;
        info.width = extent.width;
        info.height = extent.height;
        info.layers = 1;
        check(vk.vkCreateFramebuffer(d.device, &info, nullptr, &target.framebuffer), "vkCreateFramebuffer");
    }

    void destroy(Target& target) {
        if (target.present) vk.vkDestroySemaphore(d.device, target.present, nullptr);
        if (target.framebuffer) vk.vkDestroyFramebuffer(d.device, target.framebuffer, nullptr);
        if (target.view) vk.vkDestroyImageView(d.device, target.view, nullptr);
    }

    void clear() {
        destroy(color);
        if (color.image) vk.vkDestroyImage(d.device, color.image, nullptr);
        if (color.memory) vk.vkFreeMemory(d.device, color.memory, nullptr);
        color = {};
        for (auto& target : images) destroy(target);
        images.clear();
        if (swapchain) vk.vkDestroySwapchainKHR(d.device, swapchain, nullptr);
        swapchain = VK_NULL_HANDLE;
    }
};

}  // namespace caliper_host::linux_vk
