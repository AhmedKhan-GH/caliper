// The headless compute backend of the graphics layer.
#pragma once

#include "gfx/gfx.h"

#include <memory>
#include <string>

namespace caliper_gfx {

struct VulkanDevice;

// Uses the device and ordered queue shared with the Linux producer or renderer.
std::unique_ptr<Backend> make_vulkan_backend(std::shared_ptr<VulkanDevice> device, std::string* error);

// Includes loss at vkQueueSubmit, where the refused submission has no serial.
bool vulkan_device_lost(Backend& backend);

}  // namespace caliper_gfx
