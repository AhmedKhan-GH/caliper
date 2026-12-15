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
    auto source = caliper_live::open_cuda_source(session, file, &error);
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
        source->sync(&views);
        const auto view = std::find_if(views.begin(), views.end(),
            [&](const auto& v) { return v.name == name; });
        if (view == views.end()) {
            std::cout << "pending" << std::endl;
            continue;
        }
        auto& previous = current[view->key];
        auto frame = renderer->read(*source, view->key, stream, previous.get(), true, error);
        require(error.empty(), error);
        if (!frame) {
            std::cout << "pending" << std::endl;
            continue;
        }
        const auto first = frame->poll(error);
        require(first != caliper_live::ReadStatus::Failed && frame->wait(error), error);
        require(frame->poll(error) == caliper_live::ReadStatus::Complete, "lost the completed frame");
        check_frame(*frame);
        const auto& slot = frame->slot();
        const auto& s = slot.snapshot;
        if (previous) {
            require(s.seq > previous->slot().snapshot.seq && s.slot != previous->slot().snapshot.slot,
                    "the frame did not rotate to a new publication");
            check_frame(*previous);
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
    renderer.reset();
    device.reset();
    for (const auto& pair : current) check_frame(*pair.second);
    current.clear();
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
