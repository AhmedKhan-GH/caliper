#include "gfx/vulkan_graphics.h"
#include "producer/cuda_storage.h"

#include <caliper/wgsl.h>

#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

namespace gfx = caliper_gfx;

constexpr uint32_t kWidth = 4;
constexpr uint32_t kHeight = 2;
constexpr char kVertexEntry[] = "panel_vs";
constexpr char kFragmentEntry[] = "panel_fs";
constexpr char kSource[] = R"wgsl(
@vertex
fn panel_vs(@builtin(vertex_index) index: u32) -> @builtin(position) vec4<f32> {
    let corners = array<vec2<f32>, 6>(
        vec2<f32>(-1.0, 1.0), vec2<f32>(-1.0, 0.0), vec2<f32>(0.0, 1.0),
        vec2<f32>(0.0, 1.0), vec2<f32>(-1.0, 0.0), vec2<f32>(0.0, 0.0));
    return vec4<f32>(corners[index], 0.0, 1.0);
}

struct FragmentOutput {
    @location(0) color: vec4<f32>,
    @location(1) pick: vec2<u32>,
}

@fragment
fn panel_fs() -> FragmentOutput {
    return FragmentOutput(vec4<f32>(1.0, 0.0, 0.0, 1.0), vec2<u32>(1u, 2u));
}
)wgsl";

class HeadlessSink final : public gfx::VulkanTextureSink {
public:
    uint64_t sample(VkImageView, VkImageLayout, std::shared_ptr<void>) override { return 0; }
};

void require(bool condition, const std::string& message) {
    if (!condition) throw std::runtime_error(message);
}

void check_wgsl(caliper_wgsl_status status, caliper_wgsl_error& error) {
    if (status == CALIPER_WGSL_OK) return;
    const std::string message = error.report ? error.report
                              : error.message ? error.message : "WGSL compilation failed";
    caliper_wgsl_error_free(&error);
    throw std::runtime_error(message);
}

std::vector<uint32_t> translate(const caliper_wgsl_module* module, const char* entry, caliper_wgsl_stage stage) {
    caliper_wgsl_error error{};
    caliper_wgsl_buffer code{};
    const std::unique_ptr<caliper_wgsl_buffer, decltype(&caliper_wgsl_buffer_free)>
        buffer(&code, caliper_wgsl_buffer_free);
    check_wgsl(caliper_wgsl_translate_spirv(module, entry, stage, &code, &error), error);
    require(code.data && code.size && code.size % sizeof(uint32_t) == 0 &&
                code.size <= std::numeric_limits<uint32_t>::max(),
            "Invalid SPIR-V for " + std::string(entry));
    std::vector<uint32_t> words(code.size / sizeof(uint32_t));
    std::memcpy(words.data(), code.data, code.size);
    return words;
}

gfx::Program make_program(gfx::Backend& backend) {
    caliper_wgsl_options options{};
    caliper_wgsl_options_init(&options);
    options.bounds_checks = CALIPER_WGSL_BOUNDS_CHECKED;
    caliper_wgsl_error error{};
    caliper_wgsl_module* raw = nullptr;
    check_wgsl(caliper_wgsl_module_create(kSource, sizeof(kSource) - 1, &options, &raw, &error), error);
    const std::unique_ptr<caliper_wgsl_module, decltype(&caliper_wgsl_module_destroy)>
        module(raw, caliper_wgsl_module_destroy);
    const auto vertex = translate(module.get(), kVertexEntry, CALIPER_WGSL_STAGE_VERTEX);
    const auto fragment = translate(module.get(), kFragmentEntry, CALIPER_WGSL_STAGE_FRAGMENT);
    const gfx::EntryDesc entries[] = {
        {kVertexEntry, gfx::kStageVertex, {1, 1, 1}, vertex.data(), uint32_t(vertex.size() * sizeof(uint32_t))},
        {kFragmentEntry, gfx::kStageFragment, {1, 1, 1}, fragment.data(), uint32_t(fragment.size() * sizeof(uint32_t))},
    };
    gfx::ProgramDesc desc;
    desc.label = "Vulkan graphics test";
    desc.entries = entries;
    desc.entry_count = 2;
    desc.wgsl = kSource;
    return backend.create_program(desc);
}

void check_pixels(const std::vector<uint8_t>& color, const std::vector<uint8_t>& pick) {
    constexpr uint8_t red[] = {255, 0, 0, 255};
    constexpr uint8_t blue[] = {0, 0, 255, 255};
    constexpr uint32_t hit[] = {1, 2};
    constexpr uint32_t miss[] = {0, 0};
    require(color.size() == kWidth * kHeight * sizeof(red), "Incorrect RGBA8 readback size");
    require(pick.size() == kWidth * kHeight * sizeof(hit), "Incorrect RG32Uint readback size");
    for (uint32_t y = 0; y < kHeight; ++y) {
        for (uint32_t x = 0; x < kWidth; ++x) {
            const bool covered = x < kWidth / 2 && y < kHeight / 2;
            const uint32_t pixel = y * kWidth + x;
            const std::string coordinates = " at (" + std::to_string(x) + ", " + std::to_string(y) + ")";
            require(std::memcmp(color.data() + pixel * sizeof(red), covered ? red : blue, sizeof(red)) == 0,
                    "Unexpected color" + coordinates);
            require(std::memcmp(pick.data() + pixel * sizeof(hit), covered ? hit : miss, sizeof(hit)) == 0,
                    "Unexpected pick ID or item" + coordinates);
        }
    }
}

void check_render(gfx::Backend& backend) {
    constexpr auto usage = gfx::kRenderTarget | gfx::kCopySrcTex;
    gfx::RenderTarget target;
    target.color = backend.create_texture({kWidth, kHeight, gfx::Format::RGBA8Unorm, usage});
    require(bool(target.color), backend.last_error());
    target.id = backend.create_texture({kWidth, kHeight, gfx::Format::RG32Uint, usage});
    require(bool(target.id), backend.last_error());
    target.clear_rgba = 0xffff0000u;  // Opaque blue in the render target's packed RGBA order.

    gfx::RenderPipelineDesc desc;
    desc.program = make_program(backend);
    require(bool(desc.program), backend.last_error());
    desc.vertex_entry = kVertexEntry;
    desc.fragment_entry = kFragmentEntry;
    desc.blend = gfx::Blend::Opaque;
    desc.id_target = true;
    gfx::DrawRecord draw;
    draw.pipeline = backend.create_render_pipeline(desc);
    require(bool(draw.pipeline), backend.last_error());
    draw.count = 6;

    gfx::DrawList list(target);
    list.draw(draw);
    gfx::Frame frame;
    frame.render(std::move(list));
    const gfx::Serial render = backend.submit(std::move(frame));
    require(render != 0, backend.last_error());

    const auto color = backend.read_texture(target.color, 0, 0, kWidth, kHeight);
    require(bool(color), backend.last_error());
    const auto pick = backend.read_texture(target.id, 0, 0, kWidth, kHeight);
    require(bool(pick), backend.last_error());
    const auto pick_serial = backend.last_use(pick);
    const bool completed = backend.wait(pick_serial);
    for (gfx::Serial serial : {render, backend.last_use(color), pick_serial}) {
        std::string failure;
        if (backend.submit_failure(serial, &failure)) throw std::runtime_error(failure);
    }
    require(completed, "Vulkan readback fence wait failed");

    std::vector<uint8_t> rgba, ids;
    require(backend.take_readback(color, &rgba), "Color readback was unavailable");
    require(backend.take_readback(pick, &ids), "Pick readback was unavailable");
    check_pixels(rgba, ids);

    backend.release(draw.pipeline);
    backend.release(desc.program);
    backend.release(target.id);
    backend.release(target.color);
}

void run() {
    std::string error;
    auto storage = caliper_producer_linux::CudaStorage::create(0, &error);
    require(bool(storage), "CUDA storage unavailable " + error);
    auto device = gfx::make_vulkan_device(storage->uuid(), &error, true);
    require(bool(device), "Vulkan device unavailable " + error);
    const auto validation = device->validation_messages;
    HeadlessSink sink;
    auto backend = gfx::make_vulkan_graphics(device, sink, &error);
    require(bool(backend), "Vulkan graphics unavailable " + error);
    check_render(*backend);
    backend.reset();
    device.reset();
    require(validation->load() == 0, "Vulkan validation reported a warning or error");
    if (!storage->close(&error)) throw std::runtime_error(error);
}

}  // namespace

int main() {
    try {
        run();
        std::cout << "Vulkan graphics test passed\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "Vulkan graphics test failed " << error.what() << '\n';
        return 1;
    }
}
