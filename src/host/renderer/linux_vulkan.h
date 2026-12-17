// The live viewer borrows the window's CUDA context and Vulkan queue.
#pragma once

#include "gfx/vulkan_graphics.h"
#include "renderer/vulkan_slot.h"
#include "renderer/host_renderer.h"

namespace caliper_host {

class LinuxVulkanRenderer : public HostRenderer, public caliper_gfx::VulkanTextureSink {
public:
    virtual VulkanSlotRenderer* slots(std::string& error) = 0;
};

}  // namespace caliper_host
