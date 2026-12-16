// Linux local views read published slots on the display thread. Network views
// use owned bytes and the ordinary host tensor path.
#pragma once

#include "renderer/cuda_driver.h"
#include "renderer/linux_vulkan.h"

struct CaliperCore;

namespace caliper_live {

struct VulkanSource {
    caliper_host::VulkanSlotRenderer* renderer = nullptr;
    std::shared_ptr<void> stream;

    bool init(caliper_host::HostRenderer& host, std::string& error) {
        auto* vk = dynamic_cast<caliper_host::LinuxVulkanRenderer*>(&host);
        if (!vk) {
            error = "Local CUDA sessions require the Linux Vulkan renderer.";
            return false;
        }
        renderer = vk->slots(error);
        if (!renderer) return false;
        const auto& driver = caliper_host::cudadrv::host_api();
        void* handle = nullptr;
        // CU_STREAM_NON_BLOCKING keeps viewer events independent of the default stream.
        if (!driver.cuStreamCreate || !driver.cuStreamDestroy || driver.cuStreamCreate(&handle, 1)) {
            error = "CUDA could not create the live viewer stream.";
            return false;
        }
        stream = std::shared_ptr<void>(handle, driver.cuStreamDestroy);
        return true;
    }
};

struct VulkanView {
    std::shared_ptr<caliper_host::VulkanSlotFrame> current, next;
    std::unique_ptr<CudaRead> read;
    Snapshot snapshot;

    // The slot owner outlives both the upload and the pointer used for hover.
    ReadStatus take(const VulkanSource& vk, const std::shared_ptr<Source>& source,
                    uint64_t key, uint64_t seq, uint32_t kind, std::string& error) {
        if (kind == CALIPER_LIVE_KIND_HEATMAP || kind == CALIPER_LIVE_KIND_IMAGE) {
            if (!next) {
                next = vk.renderer->read(source, key, vk.stream.get(), current.get(), false, error);
                if (!next) {
                    // A pending UI fence can hold the old image after replacement.
                    if (error == "Both CUDA slot claims are in use.") error.clear();
                    return error.empty() ? ReadStatus::Pending : ReadStatus::Failed;
                }
            }
            const auto state = next->poll(error);
            if (state == ReadStatus::Complete) snapshot = next->slot().snapshot;
            if (state == ReadStatus::Failed) next.reset();
            return state;
        }
        // Histograms and point buffers use the typed view's host-visible input.
        // A5 keeps both the data range and any auxiliary range valid through apply.
        if (!read) {
            read = read_cuda(*source, key, seq, vk.stream.get(), [this](const CudaSlot& slot, void*) {
                snapshot = slot.snapshot;
                snapshot.map = nullptr;
                return true;
            }, &error);
            if (!read) return error.empty() ? ReadStatus::Pending : ReadStatus::Failed;
        }
        const auto state = read->poll();
        if (state == ReadStatus::Failed) {
            error = "CUDA could not complete the live slot read.";
            read.reset();
        }
        return state;
    }
};

bool show_vulkan_slot(CaliperCore* core, const std::string& name,
                      const std::shared_ptr<caliper_host::VulkanSlotFrame>& frame,
                      float low, float high, std::string& error);

}  // namespace caliper_live
