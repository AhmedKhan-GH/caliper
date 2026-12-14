// The CUDA/Vulkan producer on registered CUDA host pages and the matched Vulkan device.
// These device cases require the compiler, composer, CUDA and Vulkan validation.
#include <doctest/doctest.h>

#include "gfx/vulkan_device.h"
#include "producer/caliper_producer.h"
#include "producer/caliper_producer_derive.h"
#include "producer/cuda_pool.h"
#include "producer/cuda_storage.h"
#include "producer/producer_cuda.h"
#include "renderer/cuda_driver.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <ostream>
#include <string>
#include <vector>

namespace {

namespace cuda_producer = caliper_producer_cuda;

bool require_gpu_env() {
    const char* value = std::getenv("CALIPER_REQUIRE_GPU");
    return value && std::strcmp(value, "1") == 0;
}

#ifdef CALIPER_TEST_VULKAN_CUDA
constexpr bool kRequireCudaBuild = true;
#else
constexpr bool kRequireCudaBuild = false;
#endif

bool require_cuda_gpu() { return require_gpu_env() || kRequireCudaBuild; }

struct Error {
    caliper_producer_error value{};
    ~Error() { caliper_producer_error_free(&value); }
    std::string text() const {
        return std::string(value.code ? value.code : "") + " " + (value.message ? value.message : "");
    }
    std::string code() const { return value.code ? value.code : ""; }
};

struct OrdinaryCudaAllocation {
    const caliper_host::cudadrv::HostApi* driver = &caliper_host::cudadrv::host_api();
    caliper_host::cudadrv::CUcontext context = nullptr;
    caliper_host::cudadrv::CUdeviceptr address = 0;
    int ordinal = 0;

    caliper_host::cudadrv::CUresult push(caliper_host::cudadrv::CUcontext ctx) const {
        return driver && driver->ok ? driver->cuCtxPushCurrent(ctx) : -1;
    }
    caliper_host::cudadrv::CUresult pop(caliper_host::cudadrv::CUcontext* out) const {
        return driver && driver->ok ? driver->cuCtxPopCurrent(out) : -1;
    }

    explicit OrdinaryCudaAllocation(int device) : ordinal(device) {
        if (!driver || !driver->ok) return;
        if (driver->cuDevicePrimaryCtxRetain(&context, ordinal) != caliper_host::cudadrv::CUDA_SUCCESS ||
            driver->cuCtxPushCurrent(context) != caliper_host::cudadrv::CUDA_SUCCESS) {
            return;
        }
        const caliper_host::cudadrv::CUresult result = driver->cuMemAlloc(&address, 16);
        caliper_host::cudadrv::CUcontext previous = nullptr;
        CHECK(driver->cuCtxPopCurrent(&previous) == caliper_host::cudadrv::CUDA_SUCCESS);
        CHECK(result == caliper_host::cudadrv::CUDA_SUCCESS);
    }
    ~OrdinaryCudaAllocation() {
        if (driver && driver->ok && address &&
            driver->cuCtxPushCurrent(context) == caliper_host::cudadrv::CUDA_SUCCESS) {
            CHECK(driver->cuMemFree(address) == caliper_host::cudadrv::CUDA_SUCCESS);
            caliper_host::cudadrv::CUcontext previous = nullptr;
            CHECK(driver->cuCtxPopCurrent(&previous) == caliper_host::cudadrv::CUDA_SUCCESS);
        }
        if (driver && driver->ok && context) {
            CHECK(driver->cuDevicePrimaryCtxRelease(ordinal) == caliper_host::cudadrv::CUDA_SUCCESS);
        }
    }
};

struct Fixture {
    std::shared_ptr<cuda_producer::CudaStorage> storage;
    std::shared_ptr<caliper_gfx::VulkanDevice> device;
    std::shared_ptr<std::atomic<unsigned>> validation;
    caliper_producer* runtime = nullptr;

    Fixture() = default;
    bool open() {
        static bool unavailable_cached = false;
        if (unavailable_cached && !require_cuda_gpu()) return false;
        std::string error;
        storage = cuda_producer::CudaStorage::create(0, &error);
        if (!storage) {
            if (require_cuda_gpu()) REQUIRE_MESSAGE(storage, error);
            unavailable_cached = true;
            return false;
        }
        device = caliper_gfx::make_vulkan_device(
            storage->uuid(), storage->luid_valid() ? &storage->luid() : nullptr, storage->node_mask(), &error, true);
        if (!device) {
            std::string close_error;
            storage->close(&close_error);
            storage.reset();
            if (require_cuda_gpu()) REQUIRE_MESSAGE(device, error);
            unavailable_cached = true;
            return false;
        }
        validation = device->validation_messages;
        Error e;
        REQUIRE_MESSAGE(cuda_producer::create(storage, device, &runtime, &e.value) == CALIPER_PRODUCER_OK, e.text());
        return true;
    }
    ~Fixture() {
        caliper_producer_destroy(runtime);
        device.reset();
        std::string error;
        if (storage) {
            CHECK_MESSAGE(storage->collect(&error), error);
            CHECK_MESSAGE(storage->close(&error), error);
        }
        if (validation) CHECK(validation->load() == 0);
    }
    void destroy_runtime() {
        caliper_producer_destroy(runtime);
        runtime = nullptr;
    }
    template <typename T>
    std::shared_ptr<cuda_producer::CudaAllocation> allocate(const std::vector<T>& values, uint64_t offset = 0) {
        std::string error;
        auto allocation = storage->allocate(offset + values.size() * sizeof(T), device->host_alignment, &error);
        REQUIRE_MESSAGE(allocation, error);
        REQUIRE_MESSAGE(storage->copy_from_host(allocation, offset, values.data(), values.size() * sizeof(T), &error), error);
        REQUIRE_MESSAGE(storage->synchronize(&error), error);
        return allocation;
    }
    uint32_t import(const std::shared_ptr<cuda_producer::CudaAllocation>& allocation,
                    std::vector<int64_t> shape, uint64_t offset = 0, const char* name = "weight") {
        cuda_producer::CudaTensorView view;
        view.cuda_data = allocation->info().cuda_base;
        view.byte_offset = offset;
        view.device_ordinal = storage->device_ordinal();
        view.dtype = CALIPER_PRODUCER_F32;
        view.shape = std::move(shape);
        view.byte_size = sizeof(float);
        for (const auto axis : view.shape) view.byte_size *= uint64_t(axis);
        view.generation = allocation->info().generation;
        uint32_t handle = 0;
        Error e;
        REQUIRE_MESSAGE(cuda_producer::import_tensor(runtime, name, view, allocation, &handle, &e.value) ==
                            CALIPER_PRODUCER_OK, e.text());
        REQUIRE(handle != 0);
        return handle;
    }
    void run(uint32_t program, int64_t step = 1) {
        std::string error;
        REQUIRE_MESSAGE(storage->synchronize(&error), error);
        const caliper_producer_frame frame{step, 0.0, 1};
        caliper_producer_pass pass{};
        Error e;
        REQUIRE_MESSAGE(caliper_producer_run(runtime, &program, 1, &frame, &pass, &e.value) == CALIPER_PRODUCER_OK,
                        e.text());
        CHECK(pass.ran == 1);
        CHECK(pass.failed == 0);
        CHECK(pass.stopped == 0);
    }
    template <typename T>
    std::vector<T> read(const cuda_producer::Output& output) {
        REQUIRE(output.owner);
        REQUIRE(output.metadata.byte_size % sizeof(T) == 0);
        CHECK(output.cuda_address == output.owner->info().cuda_base + output.metadata.byte_offset);
        std::vector<T> values(output.metadata.byte_size / sizeof(T));
        std::string error;
        if (!values.empty())
            REQUIRE_MESSAGE(storage->copy_to_host(output.owner, output.metadata.byte_offset, values.data(),
                                                 output.metadata.byte_size, &error), error);
        return values;
    }
    template <typename T>
    std::vector<T> resource(uint32_t program, const char* name, caliper_producer_output* metadata = nullptr) {
        cuda_producer::Resource resource;
        Error e;
        REQUIRE_MESSAGE(cuda_producer::read_resource(runtime, program, name, &resource, &e.value) ==
                            CALIPER_PRODUCER_OK, e.text());
        CHECK(resource.metadata.buffer == nullptr);
        REQUIRE(resource.bytes.size() == resource.metadata.byte_size);
        REQUIRE(resource.bytes.size() % sizeof(T) == 0);
        if (metadata) *metadata = resource.metadata;
        std::vector<T> values(resource.bytes.size() / sizeof(T));
        if (!values.empty()) std::memcpy(values.data(), resource.bytes.data(), resource.bytes.size());
        return values;
    }
};

const char* kTensor = R"(
@group(0) @binding(0) var<storage, read> w: array<f32>;
@group(0) @binding(1) var<storage, read_write> out: array<f32>;
@compute @workgroup_size(4)
fn run(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x < 4u) { out[id.x] = w[id.x] * 2.0 + 1.0; }
}
)";

uint32_t compile_tensor(Fixture& fixture, uint32_t input, const char* id = "cuda_tensor", const char* source = kTensor) {
    const caliper_producer_input binding{"w", input};
    const int64_t shape[] = {4};
    caliper_producer_program_desc desc{};
    desc.id = id;
    desc.wgsl = source;
    desc.wgsl_size = std::strlen(source);
    desc.inputs = &binding;
    desc.input_count = 1;
    desc.output_kind = CALIPER_PRODUCER_TENSOR;
    desc.tensor_ndim = 1;
    desc.tensor_shape = shape;
    desc.memory_limit_bytes = 64u << 20;
    uint32_t program = 0;
    Error error;
    REQUIRE_MESSAGE(caliper_producer_compile(fixture.runtime, &desc, &program, &error.value) == CALIPER_PRODUCER_OK,
                    error.text());
    return program;
}

cuda_producer::Output output(Fixture& fixture, uint32_t program) {
    cuda_producer::Output out;
    Error e;
    REQUIRE_MESSAGE(cuda_producer::read_output(fixture.runtime, program, "out", &out, &e.value) == CALIPER_PRODUCER_OK,
                    e.text());
    CHECK(out.metadata.buffer == nullptr);
    CHECK(out.metadata.count == 4);
    CHECK(out.metadata.byte_size == 16);
    CHECK(out.metadata.words == 1);
    return out;
}

struct Piece {
    std::string source;
    std::vector<caliper_producer_input> inputs;
    std::vector<const char*> types;
    std::vector<uint8_t> unbound;
    std::vector<caliper_producer_resource_desc> resources;
    std::vector<caliper_producer_derive_pass> passes;
    std::vector<std::vector<const char*>> writes;
    std::vector<caliper_producer_param> params;
    std::vector<const char*> param_types;

    caliper_producer_resource_desc& buffer(const char* id, const char* type, uint32_t count) {
        caliper_producer_resource_desc desc{};
        desc.id = id;
        desc.element = type;
        desc.kind = CALIPER_PRODUCER_RESOURCE_BUFFER;
        desc.count = count;
        desc.publish = 1;
        resources.push_back(desc);
        return resources.back();
    }
    void pass(const char* entry, std::vector<const char*> written) {
        caliper_producer_derive_pass pass{};
        pass.entry = entry;
        pass.workgroups[0] = pass.workgroups[1] = pass.workgroups[2] = 1;
        passes.push_back(pass);
        writes.push_back(std::move(written));
    }
    uint32_t compile(Fixture& fixture) {
        for (size_t i = 0; i < passes.size(); ++i) {
            passes[i].writes = writes[i].data();
            passes[i].write_count = writes[i].size();
        }
        caliper_producer_derive_desc desc{};
        desc.id = "cuda_piece";
        desc.wgsl = source.c_str();
        desc.wgsl_size = source.size();
        desc.inputs = inputs.data();
        desc.input_types = types.data();
        desc.input_count = inputs.size();
        desc.input_unbound = unbound.empty() ? nullptr : unbound.data();
        desc.resources = resources.data();
        desc.resource_count = resources.size();
        desc.passes = passes.data();
        desc.pass_count = passes.size();
        desc.params = params.data();
        desc.param_types = param_types.data();
        desc.param_count = params.size();
        desc.memory_limit_bytes = 64u << 20;
        uint32_t program = 0;
        Error error;
        REQUIRE_MESSAGE(caliper_producer_compile_derive(fixture.runtime, &desc, &program, &error.value) ==
                            CALIPER_PRODUCER_OK, error.text());
        return program;
    }
};

// Each injected wait first completes the real queue work. The test then reports the
// driver error through the function table, without a fault on the actual device.
struct FailureInjection {
    static FailureInjection* active;
    caliper_gfx::VulkanDevice& device;
    PFN_vkQueueSubmit submit;
    PFN_vkWaitForFences wait;
    PFN_vkGetFenceStatus status;
    bool fail_submit = false;
    bool fail_wait = false;
    bool fail_poll = false;
    unsigned injected = 0;
    unsigned submits_after_failure = 0;

    explicit FailureInjection(caliper_gfx::VulkanDevice& value)
        : device(value), submit(value.vk.vkQueueSubmit), wait(value.vk.vkWaitForFences), status(value.vk.vkGetFenceStatus) {
        REQUIRE(active == nullptr);
        active = this;
        device.vk.vkQueueSubmit = queue_submit;
        device.vk.vkWaitForFences = wait_for_fences;
        device.vk.vkGetFenceStatus = fence_status;
    }
    ~FailureInjection() {
        device.vk.vkQueueSubmit = submit;
        device.vk.vkWaitForFences = wait;
        device.vk.vkGetFenceStatus = status;
        active = nullptr;
    }
    static VKAPI_ATTR VkResult VKAPI_CALL queue_submit(VkQueue queue, uint32_t count, const VkSubmitInfo* infos,
                                                       VkFence fence) {
        auto& injection = *active;
        if (injection.injected) ++injection.submits_after_failure;
        if (injection.fail_submit) {
            injection.fail_submit = false;
            ++injection.injected;
            return VK_ERROR_DEVICE_LOST;
        }
        return injection.submit(queue, count, infos, fence);
    }
    static VKAPI_ATTR VkResult VKAPI_CALL wait_for_fences(VkDevice device, uint32_t count, const VkFence* fences,
                                                          VkBool32 all, uint64_t timeout) {
        auto& injection = *active;
        const auto result = injection.wait(device, count, fences, all, timeout);
        if (result == VK_SUCCESS && injection.fail_wait) {
            injection.fail_wait = false;
            ++injection.injected;
            return VK_ERROR_DEVICE_LOST;
        }
        return result;
    }
    static VKAPI_ATTR VkResult VKAPI_CALL fence_status(VkDevice device, VkFence fence) {
        if (active->fail_wait) return VK_NOT_READY;
        if (active->fail_poll) {
            const auto result = active->wait(device, 1, &fence, VK_TRUE, UINT64_MAX);
            if (result != VK_SUCCESS) return result;
            active->fail_poll = false;
            ++active->injected;
            return VK_ERROR_DEVICE_LOST;
        }
        return active->status(device, fence);
    }
};
FailureInjection* FailureInjection::active = nullptr;

}  // namespace

TEST_CASE("a Vulkan pool segment returns to CUDA between weight updates") {
    Fixture fixture;
    if (!fixture.open()) return;
    auto& storage = *fixture.storage;
    OrdinaryCudaAllocation context(storage.device_ordinal());
    REQUIRE(context.address != 0);
    REQUIRE(context.push(context.context) == 0);
    std::string error;
    const uint64_t bytes = 2u << 20;
    auto segment = cuda_producer::CudaPoolSegment::create(fixture.device, context.ordinal, bytes, &error);
    void* previous = nullptr;
    REQUIRE(context.pop(&previous) == 0);
    REQUIRE_MESSAGE(segment, error);
    const auto address = segment->cuda_base();
    auto owner = storage.register_segment(address, bytes, segment, &error);
    REQUIRE_MESSAGE(owner, error);
    CHECK_FALSE(storage.register_segment(address + 256, bytes - 256, segment, &error));
    const auto tensor = fixture.import(owner, {4}, 256);
    const auto program = compile_tensor(fixture, tensor);
    for (int i = 1; i <= 2; ++i) {
        const float v = float(i);
        const std::array<float, 4> weight{v, v, v, v};
        REQUIRE_MESSAGE(storage.copy_from_host(owner, 256, weight.data(), sizeof(weight), &error), error);
        fixture.run(program, i);
        CHECK(fixture.read<float>(output(fixture, program)) == std::vector<float>(4, 2 * v + 1));
    }
    FailureInjection injection(*fixture.device);
    injection.fail_poll = true;
    const caliper_producer_frame frame{3, 0.0, 1};
    caliper_producer_pass pass{};
    Error failure;
    CHECK(caliper_producer_run(fixture.runtime, &program, 1, &frame, &pass, &failure.value) ==
          CALIPER_PRODUCER_DEVICE_LOST);
    CHECK(failure.code() == "program.device_lost");
    CHECK(injection.injected == 1);
    CHECK(injection.submits_after_failure == 0);
}

TEST_CASE("the CUDA/Vulkan producer retains each CUDA tensor output across another pass and removal") {
    Fixture fixture;
    if (!fixture.open()) return;
    auto input = fixture.allocate<float>({1, 2, 3, 4});
    const uint32_t tensor = fixture.import(input, {4});
    const uint32_t program = compile_tensor(fixture, tensor);
    fixture.run(program);
    auto first = output(fixture, program);
    CHECK(fixture.read<float>(first) == std::vector<float>{3, 5, 7, 9});
    const auto first_generation = first.owner->info().generation;
    std::string error;
    const std::array<float, 4> replacement{5, 6, 7, 8};
    REQUIRE_MESSAGE(fixture.storage->copy_from_host(input, 0, replacement.data(), sizeof(replacement), &error), error);
    fixture.run(program, 2);
    auto second = output(fixture, program);
    CHECK(second.owner->info().generation != first_generation);
    CHECK(second.cuda_address != first.cuda_address);
    CHECK(fixture.read<float>(first) == std::vector<float>{3, 5, 7, 9});
    CHECK(fixture.read<float>(second) == std::vector<float>{11, 13, 15, 17});
    caliper_producer_remove(fixture.runtime, program);
    fixture.destroy_runtime();
    input.reset();
    CHECK(fixture.read<float>(first) == std::vector<float>{3, 5, 7, 9});
    CHECK(fixture.read<float>(second) == std::vector<float>{11, 13, 15, 17});
    first = {};
    second = {};
    REQUIRE_MESSAGE(fixture.storage->collect(&error), error);
    CHECK(fixture.storage->live_allocations() == 0);
}

TEST_CASE("the CUDA/Vulkan derive passes preserve state and order and reset clears and counters") {
    Fixture fixture;
    if (!fixture.open()) return;
    Piece piece;
    piece.source = R"(@compute @workgroup_size(4)
fn grow(@builtin(global_invocation_id) id: vec3<u32>) {
    state[id.x] = state[id.x] + params.increment;
    secret[id.x] = caliper.step;
}
@compute @workgroup_size(4)
fn twice(@builtin(global_invocation_id) id: vec3<u32>) {
    cleared[id.x] = cleared[id.x] + state[id.x] * 2u;
    if (state[id.x] > 1u) { picks[atomicAdd(&picks_count, 1u)] = secret[id.x] + id.x; }
}
)";
    piece.buffer("state", "u32", 4);
    piece.buffer("cleared", "u32", 4).clear = 1;
    piece.buffer("picks", "u32", 4).counted = 1;
    piece.buffer("secret", "u32", 4).publish = 0;
    piece.params = {{"increment", 1}};
    piece.param_types = {"u32"};
    piece.pass("grow", {"state", "secret"});
    piece.pass("twice", {"cleared", "picks"});
    const uint32_t program = piece.compile(fixture);
    for (uint32_t run = 1; run <= 3; ++run) {
        fixture.run(program, run * 10);
        CHECK(fixture.resource<uint32_t>(program, "state") == std::vector<uint32_t>(4, run));
        CHECK(fixture.resource<uint32_t>(program, "cleared") == std::vector<uint32_t>(4, 2 * run));
        auto picks = fixture.resource<uint32_t>(program, "picks");
        std::sort(picks.begin(), picks.end());
        const std::vector<uint32_t> expected = run == 1 ? std::vector<uint32_t>{} :
            std::vector<uint32_t>{run * 10, run * 10 + 1, run * 10 + 2, run * 10 + 3};
        CHECK(picks == expected);
    }
    Error error;
    const caliper_producer_param increment{"increment", 3};
    REQUIRE_MESSAGE(caliper_producer_set_params(fixture.runtime, program, &increment, 1, &error.value) ==
                        CALIPER_PRODUCER_OK, error.text());
    fixture.run(program, 40);
    CHECK(fixture.resource<uint32_t>(program, "state") == std::vector<uint32_t>(4, 6));
    CHECK(fixture.resource<uint32_t>(program, "cleared") == std::vector<uint32_t>(4, 12));
    cuda_producer::Resource rejected;
    CHECK(cuda_producer::read_resource(fixture.runtime, program, "secret", &rejected, &error.value) ==
          CALIPER_PRODUCER_REFUSED);
    CHECK(error.code() == "program.unknown_resource");
}

TEST_CASE("the CUDA/Vulkan producer returns geometry counts and exact packed pixels through CUDA owners") {
    Fixture fixture;
    if (!fixture.open()) return;
    const char* geometry = R"(@group(0) @binding(0) var<storage, read_write> positions: array<f32>;
@group(0) @binding(1) var<storage, read_write> count: atomic<u32>;
@compute @workgroup_size(4)
fn run(@builtin(global_invocation_id) id: vec3<u32>) {
    let slot = atomicAdd(&count, 1u);
    positions[slot * 3u] = f32(id.x);
    positions[slot * 3u + 1u] = 2.0;
    positions[slot * 3u + 2u] = 3.0;
}
)";
    const char* arrays[] = {"positions"};
    caliper_producer_program_desc desc{};
    desc.id = "cuda_geometry";
    desc.wgsl = geometry;
    desc.wgsl_size = std::strlen(geometry);
    desc.output_kind = CALIPER_PRODUCER_GEOMETRY;
    desc.part = CALIPER_PRODUCER_POINTS;
    desc.max_count = 4;
    desc.arrays = arrays;
    desc.array_count = 1;
    desc.workgroups[0] = desc.workgroups[1] = desc.workgroups[2] = 1;
    desc.memory_limit_bytes = 64u << 20;
    uint32_t program = 0;
    Error error;
    REQUIRE_MESSAGE(caliper_producer_compile(fixture.runtime, &desc, &program, &error.value) == CALIPER_PRODUCER_OK,
                    error.text());
    fixture.run(program);
    cuda_producer::Output points;
    REQUIRE_MESSAGE(cuda_producer::read_output(fixture.runtime, program, "positions", &points, &error.value) ==
                        CALIPER_PRODUCER_OK, error.text());
    CHECK(points.metadata.count == 4);
    CHECK(points.metadata.words == 3);
    const auto values = fixture.read<float>(points);
    REQUIRE(values.size() == 12);
    std::vector<float> rows;
    for (size_t i = 0; i < 4; ++i) {
        rows.push_back(values[3 * i]);
        CHECK(values[3 * i + 1] == 2);
        CHECK(values[3 * i + 2] == 3);
    }
    std::sort(rows.begin(), rows.end());
    CHECK(rows == std::vector<float>{0, 1, 2, 3});
    fixture.run(program, 2);
    cuda_producer::Output again;
    REQUIRE_MESSAGE(cuda_producer::read_output(fixture.runtime, program, "positions", &again, &error.value) ==
                        CALIPER_PRODUCER_OK, error.text());
    CHECK(again.metadata.count == 4);

    const char* pixels = R"(@group(0) @binding(0) var<storage, read_write> pixels: array<u32>;
@compute @workgroup_size(4)
fn run(@builtin(global_invocation_id) id: vec3<u32>) { pixels[id.x] = 0xff000000u | (id.x * 85u); }
)";
    desc = {};
    desc.id = "cuda_pixels";
    desc.wgsl = pixels;
    desc.wgsl_size = std::strlen(pixels);
    desc.output_kind = CALIPER_PRODUCER_PIXELS;
    desc.width = 2;
    desc.height = 2;
    desc.workgroups[0] = desc.workgroups[1] = desc.workgroups[2] = 1;
    desc.memory_limit_bytes = 64u << 20;
    REQUIRE_MESSAGE(caliper_producer_compile(fixture.runtime, &desc, &program, &error.value) == CALIPER_PRODUCER_OK,
                    error.text());
    fixture.run(program);
    cuda_producer::Output image;
    REQUIRE_MESSAGE(cuda_producer::read_output(fixture.runtime, program, "pixels", &image, &error.value) ==
                        CALIPER_PRODUCER_OK, error.text());
    CHECK(image.metadata.count == 4);
    CHECK(image.metadata.words == 1);
    CHECK(fixture.read<uint32_t>(image) == std::vector<uint32_t>{0xff000000, 0xff000055, 0xff0000aa, 0xff0000ff});
}

TEST_CASE("the CUDA/Vulkan derive binder refreshes shapes and preserves optional inputs on rebind") {
    Fixture fixture;
    if (!fixture.open()) return;
    const uint64_t offset = std::max<uint64_t>(16, fixture.device->properties.limits.minStorageBufferOffsetAlignment);
    auto allocation = fixture.allocate<float>({1, 2, 3, 4}, offset);
    const uint32_t initial = fixture.import(allocation, {2, 2}, offset);
    Piece piece;
    piece.inputs = {{"weight", initial}, {"extra", 0}};
    piece.types = {"f32", "i32"};
    piece.unbound = {0, 1};
    piece.source = R"(@compute @workgroup_size(4)
fn run(@builtin(global_invocation_id) id: vec3<u32>) {
    input_shape[id.x] = shapes.weight[id.x];
    optional[id.x] = vec4<u32>(shapes.extra[id.x], bitcast<u32>(extra[id.x * 9u]), u32(weight[id.x]), 7u);
    image[id.x] = 0xff000000u | (id.x * 85u);
    if (id.x == 0u) { image_size = vec2<u32>(2u, 1u); }
}
)";
    piece.buffer("input_shape", "u32", 4);
    piece.buffer("optional", "vec4<u32>", 4);
    auto& image = piece.buffer("image", nullptr, 0);
    image.kind = CALIPER_PRODUCER_RESOURCE_TEXTURE;
    image.width = image.height = 2;
    piece.pass("run", {"input_shape", "optional", "image"});
    const uint32_t program = piece.compile(fixture);
    fixture.run(program);
    CHECK(fixture.resource<uint32_t>(program, "input_shape") == std::vector<uint32_t>{1, 1, 2, 2});
    caliper_producer_output image_metadata{};
    CHECK(fixture.resource<uint32_t>(program, "image", &image_metadata) ==
          std::vector<uint32_t>{0xff000000, 0xff000055});
    CHECK(image_metadata.width == 2);
    CHECK(image_metadata.height == 1);
    CHECK(image_metadata.count == 2);
    auto replacement = fixture.allocate<float>({5, 6, 7, 8});
    const uint32_t rebound = fixture.import(replacement, {4}, 0, "replacement");
    Error error;
    REQUIRE_MESSAGE(caliper_producer_rebind(fixture.runtime, program, initial, rebound, &error.value) ==
                        CALIPER_PRODUCER_OK, error.text());
    caliper_producer_release(fixture.runtime, initial);
    allocation.reset();
    fixture.run(program, 2);
    CHECK(fixture.resource<uint32_t>(program, "input_shape") == std::vector<uint32_t>{1, 1, 1, 4});
    const auto optional = fixture.resource<uint32_t>(program, "optional");
    REQUIRE(optional.size() == 16);
    for (uint32_t i = 0; i < 4; ++i) {
        CHECK(optional[4 * i] == 0);
        CHECK(optional[4 * i + 1] == 0);
        CHECK(optional[4 * i + 2] == i + 5);
        CHECK(optional[4 * i + 3] == 7);
    }
}

TEST_CASE("the CUDA/Vulkan producer refuses invalid views and write bindings before a dispatch") {
    Fixture fixture;
    if (!fixture.open()) return;
    auto allocation = fixture.allocate<float>({1, 2, 3, 4});
    cuda_producer::CudaTensorView view;
    view.cuda_data = allocation->info().cuda_base;
    view.byte_size = 16;
    view.device_ordinal = fixture.storage->device_ordinal();
    view.dtype = CALIPER_PRODUCER_F32;
    view.shape = {2, 2};
    view.strides = {1, 2};
    uint32_t handle = 9;
    Error error;
    CHECK(cuda_producer::import_tensor(fixture.runtime, "transpose", view, allocation, &handle, &error.value) ==
          CALIPER_PRODUCER_IMPORT_REFUSED);
    CHECK(handle == 0);
    CHECK(error.code() == "program.import_refused");
    view.shape = {4, 4};
    view.strides.clear();
    CHECK(cuda_producer::import_tensor(fixture.runtime, "shape", view, allocation, &handle, &error.value) ==
          CALIPER_PRODUCER_IMPORT_REFUSED);
    CHECK(handle == 0);
    view.shape = {2, 2};
    view.strides.clear();
    view.generation = allocation->info().generation + 1;
    CHECK(cuda_producer::import_tensor(fixture.runtime, "stale", view, allocation, &handle, &error.value) ==
          CALIPER_PRODUCER_IMPORT_REFUSED);
    CHECK(handle == 0);
    auto capsule = std::make_shared<int>(7);
    std::weak_ptr<int> capsule_lifetime = capsule;
    view.generation = allocation->info().generation;
    REQUIRE_MESSAGE(cuda_producer::import_tensor(fixture.runtime, "retained", view, capsule, &handle, &error.value) ==
                        CALIPER_PRODUCER_OK, error.text());
    capsule.reset();
    CHECK_FALSE(capsule_lifetime.expired());
    caliper_producer_release(fixture.runtime, handle);
    CHECK(capsule_lifetime.expired());
    const uint32_t tensor = fixture.import(allocation, {4});
    const caliper_producer_input input{"w", tensor};
    const int64_t shape[] = {4};
    const std::string source = std::string(kTensor).replace(std::string(kTensor).find("storage, read> w"),
                                                          std::strlen("storage, read> w"), "storage, read_write> w");
    caliper_producer_program_desc desc{};
    desc.id = "cuda_refusal";
    desc.wgsl = source.c_str();
    desc.wgsl_size = source.size();
    desc.inputs = &input;
    desc.input_count = 1;
    desc.output_kind = CALIPER_PRODUCER_TENSOR;
    desc.tensor_ndim = 1;
    desc.tensor_shape = shape;
    desc.memory_limit_bytes = 64u << 20;
    uint32_t program = 9;
    CHECK(caliper_producer_compile(fixture.runtime, &desc, &program, &error.value) == CALIPER_PRODUCER_REFUSED);
    CHECK(program == 0);
    CHECK(error.code() == "program.writes_input");
    const char* invalid = "@compute @workgroup_size(1)\nfn run() { invalid_symbol(); }\n";
    desc.wgsl = invalid;
    desc.wgsl_size = std::strlen(invalid);
    CHECK(caliper_producer_compile(fixture.runtime, &desc, &program, &error.value) == CALIPER_PRODUCER_REFUSED);
    CHECK(program == 0);
    CHECK(error.code() == "program.compile_failed");
    CHECK(error.value.line == 2);
    CHECK(error.value.column > 0);
    const uint32_t valid = compile_tensor(fixture, tensor);
    fixture.run(valid);
    CHECK(fixture.read<float>(output(fixture, valid)) == std::vector<float>{3, 5, 7, 9});
}

TEST_CASE("the CUDA/Vulkan producer refuses an ordinary CUDA allocation without an allocation owner") {
    Fixture fixture;
    if (!fixture.open()) return;
    OrdinaryCudaAllocation allocation(fixture.storage->device_ordinal());
    REQUIRE(allocation.address != 0);
    cuda_producer::CudaTensorView view;
    view.cuda_data = allocation.address;
    view.byte_size = 16;
    view.device_ordinal = fixture.storage->device_ordinal();
    view.dtype = CALIPER_PRODUCER_F32;
    view.shape = {4};
    uint32_t handle = 9;
    Error error;
    CHECK(cuda_producer::import_tensor(fixture.runtime, "ordinary", view, std::make_shared<int>(1), &handle,
                                      &error.value) == CALIPER_PRODUCER_IMPORT_REFUSED);
    CHECK(handle == 0);
    CHECK(error.code() == "program.import_refused");
}

TEST_CASE("a CUDA/Vulkan producer device loss at submit or wait stops all programs and preserves retained outputs") {
    for (const bool at_submit : {true, false}) {
        CAPTURE(at_submit);
        Fixture fixture;
        if (!fixture.open()) return;
        auto allocation = fixture.allocate<float>({1, 2, 3, 4});
        const uint32_t tensor = fixture.import(allocation, {4});
        const uint32_t program = compile_tensor(fixture, tensor);
        const uint32_t other = compile_tensor(fixture, tensor, "other");
        fixture.run(program);
        auto previous = output(fixture, program);
        {
            FailureInjection injection(*fixture.device);
            injection.fail_submit = at_submit;
            injection.fail_wait = !at_submit;
            const caliper_producer_frame frame{2, 0.0, 1};
            caliper_producer_pass pass{};
            Error error;
            CHECK(caliper_producer_run(fixture.runtime, &program, 1, &frame, &pass, &error.value) ==
                  CALIPER_PRODUCER_DEVICE_LOST);
            CHECK(injection.injected == 1);
            CHECK(error.code() == "program.device_lost");
            CHECK(pass.ran == 0);
            for (const uint32_t handle : {program, other}) {
                caliper_producer_program_status status{};
                REQUIRE(caliper_producer_read_status(fixture.runtime, handle, &status) == CALIPER_PRODUCER_OK);
                CHECK(status.state == CALIPER_PRODUCER_STOPPED);
                CHECK(status.runs == (handle == program ? 1u : 0u));
                CHECK(status.last_step == (handle == program ? 1 : -1));
                REQUIRE(status.stop_code);
                CHECK(std::string(status.stop_code) == "program.device_lost");
            }
            cuda_producer::Output rejected;
            CHECK(cuda_producer::read_output(fixture.runtime, program, "out", &rejected, &error.value) ==
                  CALIPER_PRODUCER_DEVICE_LOST);
            CHECK_FALSE(rejected.owner);
            CHECK(caliper_producer_run(fixture.runtime, &other, 1, &frame, &pass, &error.value) ==
                  CALIPER_PRODUCER_DEVICE_LOST);
        }
        fixture.destroy_runtime();
        CHECK(fixture.read<float>(previous) == std::vector<float>{3, 5, 7, 9});
        Error error;
        REQUIRE_MESSAGE(cuda_producer::create(fixture.storage, fixture.device, &fixture.runtime, &error.value) ==
                            CALIPER_PRODUCER_OK, error.text());
        const uint32_t recovered_tensor = fixture.import(allocation, {4});
        const uint32_t recovered = compile_tensor(fixture, recovered_tensor);
        fixture.run(recovered, 3);
        CHECK(fixture.read<float>(output(fixture, recovered)) == std::vector<float>{3, 5, 7, 9});
        previous = {};
    }
}
