// Linux-only surface selection. The renderer must destroy the surface before
// the last reference to its device. A null window selects an offscreen queue.
#pragma once

#include "gfx/vulkan_device.h"
struct GLFWwindow;

namespace caliper_host {
std::shared_ptr<caliper_gfx::VulkanDevice> make_vulkan_display(
    GLFWwindow* window, const std::array<uint8_t, VK_UUID_SIZE>& uuid,
    VkSurfaceKHR* surface, std::string* error);
}
