// Reader half of vulkan_slot.py. Only the test reads the finished image back.
#include "renderer/vulkan_slot.h"
#include "gfx/colormap_ref.h"
#include "producer/cuda_storage.h"

#include <cuda_runtime_api.h>

#include <algorithm>
#include <cstring>
#include <iostream>
#include <map>
#include <stdexcept>

namespace {

using caliper_host::VulkanSlotFrame;

void require(bool condition, const std::string& message) {
    if (!condition) throw std::runtime_error(message);
}

// tests/test_live.cpp::ramp_f32 and its two published mappings.
void check_ramp(const VulkanSlotFrame& frame) {
    const auto& s = frame.slot().snapshot;
    constexpr int width = 64, height = 48;
    const bool reverse = s.seq == 2;
    const uint32_t automatic = CALIPER_LIVE_SNAP_AUTO_VMIN | CALIPER_LIVE_SNAP_AUTO_VMAX;
    require(s.kind == CALIPER_LIVE_KIND_HEATMAP && s.shape[1] == width && s.shape[0] == height &&
            (s.seq == 1 || reverse), "unexpected Metal ramp fixture");
    if (reverse) {
        require(s.colormap == CALIPER_CMAP_MAGMA && (s.flags & automatic) == automatic &&
                s.stats_count >= 2 && s.stats[0] == 0.f && s.stats[1] == 10.f, "wrong AUTO ramp mapping");
    } else {
        require(s.colormap == CALIPER_CMAP_VIRIDIS && !(s.flags & automatic) &&
                s.vmin == 0.f && s.vmax == 1.f, "wrong fixed ramp mapping");
    }
    const auto* values = static_cast<const float*>(frame.payload());
    for (int i = 0; i < height * width; ++i) {
        const float r = float(i % width) / float(width - 1);
        require(values[i] == (reverse ? (1.f - r) * 10.f : r), "wrong ramp value");
    }
}

void check_frame(const VulkanSlotFrame& frame) {
    const auto& slot = frame.slot();
    const auto& s = slot.snapshot;
    const int width = int(s.shape[1]), height = int(s.shape[0]);
    const auto* address = static_cast<const uint8_t*>(s.host_base) + s.byte_offset;
    require(frame.texture() && frame.pixels(), "missing offscreen image or readback");
    require(frame.payload() == address && address == slot.payload.data && !s.copied_bytes,
            "the Vulkan import does not alias the published payload");
    require(slot.payload.bytes == size_t(width) * height * 4, "unexpected binding size");

    if (s.kind == CALIPER_LIVE_KIND_IMAGE) {
        require(!std::memcmp(frame.pixels(), address, slot.payload.bytes), "RGBA bytes differ");
        return;
    }
    // Use the same independent CPU oracle as the Metal live and RAW canvas tests.
    // Derive AUTO ends separately from the producer's values, not from its stats.
    const auto* values = static_cast<const float*>(frame.payload());
    const auto bounds = std::minmax_element(values, values + size_t(width) * height);
    const float lo = s.flags & CALIPER_LIVE_SNAP_AUTO_VMIN ? *bounds.first : s.vmin;
    const float hi = s.flags & CALIPER_LIVE_SNAP_AUTO_VMAX ? *bounds.second : s.vmax;
    const auto* lut = caliper_host::colormap_lut(s.colormap);
    require(lut && hi > lo, "invalid colormap or unexpected heatmap range");
    std::vector<uint8_t> reference(slot.payload.bytes);
    caliper_host::map_f32_to_rgba8(values, width, height, lut, lo, hi, reference.data());
    require(!std::memcmp(frame.pixels(), reference.data(), reference.size()), "heatmap bytes differ");
}

// Use the per-device table as in test_producer_vulkan.cpp. Report loss
// *after* the actual queue accepts the work. The renderer must still drain it.
void check_submit_loss(caliper_gfx::VulkanDevice& device, std::unique_ptr<VulkanSlotFrame> frame) {
    static const auto submit = device.vk.vkQueueSubmit;
    static const auto wait = device.vk.vkDeviceWaitIdle;
    static bool accepted = false, drained = false;
    device.vk.vkQueueSubmit = [](VkQueue queue, uint32_t count, const VkSubmitInfo* infos, VkFence fence) {
        const auto result = submit(queue, count, infos, fence);
        accepted = result == VK_SUCCESS;
        return accepted ? VK_ERROR_DEVICE_LOST : result;
    };
    device.vk.vkDeviceWaitIdle = [](VkDevice d) {
        const auto result = wait(d);
        drained = result == VK_SUCCESS;
        return result;
    };
    std::string error;
    const bool refused = !frame->wait(error) && !error.empty() && !frame->texture();
    frame.reset();
    device.vk.vkQueueSubmit = submit;
    device.vk.vkDeviceWaitIdle = wait;
    require(accepted && refused && drained, "the renderer did not retire a failed submission");
    std::cerr << "Simulated loss after real queue submission drained the device\n";
}

void run(const char* session, const char* file, int ordinal, cudaStream_t stream) {
    std::string error;
    auto storage = caliper_producer_linux::CudaStorage::create(ordinal, &error);
    require(bool(storage), error);
    auto device = caliper_gfx::make_vulkan_device(storage->uuid(), &error, true);
    require(bool(device), error);
    auto validation = device->validation_messages;
    std::cerr << "[renderer] vulkan " << device->properties.deviceName << ", device cuda " << ordinal << '\n';
    auto renderer = caliper_host::VulkanSlotRenderer::create(device, *storage, error);
    require(bool(renderer), error);
    std::shared_ptr<caliper_live::Source> source = caliper_live::open_cuda_source(session, file, &error);
    require(bool(source), "could not open the producer session");
    source->heartbeat();
    std::cout << "ready" << std::endl;

    std::vector<caliper_live::SourceView> views;
    std::map<uint64_t, std::unique_ptr<VulkanSlotFrame>> current;
    std::string name;
    while (std::getline(std::cin, name)) {
        source->heartbeat();
        if (name.empty()) {
            std::cout << "ready" << std::endl;
            continue;
        }
        if (name == "detach") break;
        source->sync(&views);
        const auto view = std::find_if(views.begin(), views.end(),
            [&](const auto& v) { return v.name == name; });
        if (view == views.end()) {
            std::cout << "pending" << std::endl;
            continue;
        }
        auto& previous = current[view->key];
        auto frame = renderer->read(source, view->key, stream, previous.get(), true, error);
        require(error.empty(), error);
        if (!frame) {
            std::cout << "pending" << std::endl;
            continue;
        }
        const auto first = frame->poll(error);
        require(first != caliper_live::ReadStatus::Failed && frame->wait(error), error);
        require(frame->poll(error) == caliper_live::ReadStatus::Complete, "lost the completed frame");
        check_frame(*frame);
        if (name == "ramp") check_ramp(*frame);
        const auto& slot = frame->slot();
        const auto& s = slot.snapshot;
        if (previous) {
            require(s.seq > previous->slot().snapshot.seq && s.slot != previous->slot().snapshot.slot,
                    "the frame did not rotate to a new publication");
            check_frame(*previous);
            std::cout << "held" << std::endl;
            std::string release;
            require(std::getline(std::cin, release) && release == "release", "missing release reply");
        }
        previous = std::move(frame);
        source->drew(slot.key, s.seq, 0);
        std::cerr << name << " seq " << s.seq << " slot " << s.slot << " offset " << s.byte_offset
                  << " bytes " << slot.payload.bytes << " imported in place, exact RGBA8\n";
        std::cout << "frame " << s.seq << ' ' << s.slot << ' ' << s.shape[1] << ' ' << s.shape[0]
                  << ' ' << s.byte_offset << ' ' << slot.payload.bytes << std::endl;
    }
    // Frames still own the claimed ranges and textures after detach.
    source.reset();
    for (const auto& pair : current) check_frame(*pair.second);
    std::cout << "detached" << std::endl;
    require(!std::getline(std::cin, name) && std::cin.eof(), "expected EOF after detach");
    current.clear();

    // Reopen the real session and exercise a submit error without image readback.
    source = caliper_live::open_cuda_source(session, file, &error);
    require(source && source->sync(&views) && !views.empty(), "cannot reopen the live session");
    auto last = renderer->read(source, views.front().key, stream, nullptr, false, error);
    require(bool(last), "no slot for the submit error test");
    check_submit_loss(*device, std::move(last));
    source.reset();
    renderer.reset();
    device.reset();
    require(!validation->load(), "Vulkan reported validation warnings or errors");
    std::cerr << "Vulkan validation passed through teardown\n";
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 4) return 1;
    cudaStream_t stream = nullptr;
    try {
        const int ordinal = std::stoi(argv[3]);
        require(cudaSetDevice(ordinal) == cudaSuccess &&
                cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) == cudaSuccess,
                "could not create the CUDA reader stream");
        run(argv[1], argv[2], ordinal, stream);
        return cudaStreamDestroy(stream) == cudaSuccess ? 0 : 1;
    } catch (const std::exception& e) {
        std::cerr << "Vulkan live slot test failed: " << e.what() << '\n';
        if (stream) cudaStreamDestroy(stream);
        return 1;
    }
}
