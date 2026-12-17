#include "renderer/vulkan_display.h"
#include "gfx/vulkan_surface.h"

#define GLFW_INCLUDE_NONE
#include <GLFW/glfw3.h>

namespace caliper_host {

std::shared_ptr<caliper_gfx::VulkanDevice> make_vulkan_display(
    GLFWwindow* window, const std::array<uint8_t, VK_UUID_SIZE>& uuid,
    VkSurfaceKHR* surface, std::string* error) {
    caliper_gfx::VulkanSurface display;
    if (window) {
        display.window = window;
        display.extensions = glfwGetRequiredInstanceExtensions(&display.count);
        if (!display.extensions || !display.count) {
            const char* reason = nullptr;
            glfwGetError(&reason);
            if (error) *error = reason ? reason : "GLFW has no Vulkan surface extensions.";
            return {};
        }
        display.create = [](VkInstance instance, void* handle, VkSurfaceKHR* target) {
            return glfwCreateWindowSurface(instance, static_cast<GLFWwindow*>(handle), nullptr, target);
        };
    }
    auto device = caliper_gfx::make_vulkan_device(uuid, error, false, &display);
    if (device && surface) *surface = display.surface;
    return device;
}

}  // namespace caliper_host
