// Linux offscreen textures from live session slots. All calls, including final
// release, run on the reader thread with its CUDA context current.
#pragma once

#include "gfx/vulkan_device.h"
#include "live/live_cuda.h"

namespace caliper_producer_linux { class CudaStorage; }

namespace caliper_host {

class VulkanSlotFrame;

// One renderer per device. Submissions share the device queue with the graphics
// layer on this thread. Keep each completed frame through its last sampling fence.
class VulkanSlotRenderer {
public:
    static std::unique_ptr<VulkanSlotRenderer> create(
        std::shared_ptr<caliper_gfx::VulkanDevice> device,
        const caliper_producer_linux::CudaStorage& cuda, std::string& error);

    // One outstanding request per view. The previous frame remains usable until
    // its replacement completes. No newer publication returns null with no error.
    // If read() reports that both CUDA slot claims are in use for a newer
    // publication, release the older frame after its last sampling fence and retry.
    std::unique_ptr<VulkanSlotFrame> read(const std::shared_ptr<caliper_live::Source>& source,
        uint64_t key,
        void* stream, const VulkanSlotFrame* previous, bool readback, std::string& error);

private:
    friend class VulkanSlotFrame;
    struct Programs;
    explicit VulkanSlotRenderer(std::shared_ptr<Programs> programs);
    std::shared_ptr<Programs> programs_;
};

class VulkanSlotFrame {
public:
    ~VulkanSlotFrame();
    caliper_live::ReadStatus poll(std::string& error);
    bool wait(std::string& error);

    // Valid only after successful completion. The slot and its host payload
    // remain available for hover. Pixels are top-first RGBA8 when requested.
    const caliper_live::CudaSlot& slot() const;
    VkImageView texture() const;
    const void* payload() const;
    const uint8_t* pixels() const;
    // Explicit readback of the displayed image. Ordinary redraw and hover
    // need no transfer. The first successful request populates pixels().
    bool read_pixels(std::string& error);

private:
    friend class VulkanSlotRenderer;
    struct State;
    explicit VulkanSlotFrame(std::unique_ptr<State> state);
    std::unique_ptr<State> state_;
};

}  // namespace caliper_host
