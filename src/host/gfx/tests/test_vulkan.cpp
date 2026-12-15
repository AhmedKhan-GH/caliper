// Headless Vulkan compute on CUDA-owned pages. Run on the GB10 with validation enabled.
#include "gfx/vulkan_backend.h"
#include "gfx/vulkan_device.h"
#include "producer/cuda_storage.h"

#include <caliper/wgsl.h>

#include <algorithm>
#include <atomic>
#include <cstring>
#include <iostream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace gfx = caliper_gfx;
namespace cuda = caliper_producer_linux;

namespace {

constexpr uint32_t kElements = 73;
constexpr uint32_t kMask = 0x5197a23du;
constexpr uint8_t kGuard = 0xa5;

const char* kSource = R"wgsl(
@group(1) @binding(2) var<storage, read> source: array<u32>;
@group(2) @binding(2) var<storage, read_write> temporary: array<u32>;
@group(2) @binding(6) var<storage, read_write> result: array<u32>;

@compute @workgroup_size(64)
fn prepare(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    temporary[i] = source[i] ^ 0x5197a23du;
    if (i == 0u) {
        temporary[0] = arrayLength(&source) + source[arrayLength(&source)];
    }
}

@compute @workgroup_size(64)
fn finish(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    result[i] = temporary[i] + 9u;
}
)wgsl";

void require(bool condition, const std::string& message) {
    if (!condition) throw std::runtime_error(message);
}

void cuda_check(bool condition, const std::string& operation, const std::string& error) {
    require(condition, operation + " " + error);
}

void compiler_check(caliper_wgsl_status status, caliper_wgsl_error* error) {
    if (status == CALIPER_WGSL_OK) return;
    const std::string message = error->report ? error->report
                              : error->message ? error->message : "WGSL compiler refused the module";
    caliper_wgsl_error_free(error);
    throw std::runtime_error(message);
}

struct Kernel {
    gfx::Program program;
    gfx::Pipeline pipeline;
};

Kernel compile(gfx::Backend& backend, const char* name) {
    caliper_wgsl_options options{};
    caliper_wgsl_options_init(&options);
    options.entry_point = name;
    options.bounds_checks = CALIPER_WGSL_BOUNDS_CHECKED;
    caliper_wgsl_module* raw = nullptr;
    caliper_wgsl_error error{};
    compiler_check(caliper_wgsl_module_create(kSource, std::strlen(kSource), &options, &raw, &error), &error);
    std::unique_ptr<caliper_wgsl_module, decltype(&caliper_wgsl_module_destroy)>
        module(raw, caliper_wgsl_module_destroy);
    require(caliper_wgsl_module_entry_point_count(raw) == 1, "compiler did not select one entry");
    caliper_wgsl_entry_point entry{};
    require(caliper_wgsl_module_entry_point(raw, 0, &entry) == CALIPER_WGSL_OK,
            "entry reflection failed");
    require(entry.stage == CALIPER_WGSL_STAGE_COMPUTE && std::strcmp(entry.name, name) == 0 &&
                entry.workgroup_size[0] == 64 && entry.workgroup_size[1] == 1 &&
                entry.workgroup_size[2] == 1 && entry.workgroup_memory == 0,
            "unexpected compute entry reflection");

    std::vector<gfx::BindingDesc> bindings;
    require(caliper_wgsl_module_binding_count(raw) == 2, "unexpected active binding count");
    for (size_t i = 0; i < caliper_wgsl_module_binding_count(raw); ++i) {
        caliper_wgsl_binding reflected{};
        require(caliper_wgsl_module_binding(raw, i, &reflected) == CALIPER_WGSL_OK,
                "binding reflection failed");
        const bool input = std::strcmp(name, "prepare") == 0 && i == 0;
        require(reflected.group == (input ? 1u : 2u) &&
                    reflected.binding == ((std::strcmp(name, "finish") == 0 && i == 1) ? 6u : 2u) &&
                    reflected.kind == CALIPER_WGSL_BINDING_STORAGE_BUFFER &&
                    reflected.access == uint32_t(CALIPER_WGSL_ACCESS_READ |
                                                  (input ? 0 : CALIPER_WGSL_ACCESS_WRITE)) &&
                    reflected.stages == (1u << CALIPER_WGSL_STAGE_COMPUTE) &&
                    reflected.size <= std::numeric_limits<uint32_t>::max(),
                "compiler changed a binding number, type or access");
        gfx::BindingDesc binding;
        binding.group = uint8_t(reflected.group);
        binding.binding = uint8_t(reflected.binding);
        binding.type = input ? gfx::BindingType::Storage : gfx::BindingType::StorageReadWrite;
        binding.stages = gfx::kStageCompute;
        binding.size = uint32_t(reflected.size);
        binding.msl_index = uint8_t(reflected.metal_index);
        bindings.push_back(binding);
    }

    caliper_wgsl_buffer translated{};
    compiler_check(caliper_wgsl_translate_spirv(raw, name, CALIPER_WGSL_STAGE_COMPUTE,
                                               &translated, &error), &error);
    std::vector<uint32_t> words(translated.size / sizeof(uint32_t));
    const bool valid_size = translated.size != 0 && translated.size % sizeof(uint32_t) == 0 &&
                            translated.size <= std::numeric_limits<uint32_t>::max();
    if (valid_size) std::memcpy(words.data(), translated.data, translated.size);
    caliper_wgsl_buffer_free(&translated);
    require(valid_size, "compiler returned invalid SPIR-V size");

    gfx::EntryDesc declared{name, gfx::kStageCompute, {64, 1, 1}};
    gfx::ProgramDesc description;
    description.label = name;
    description.entries = &declared;
    description.entry_count = 1;
    description.bindings = bindings.data();
    description.binding_count = uint8_t(bindings.size());
    description.wgsl = kSource;
    description.spirv = words.data();
    description.spirv_bytes = uint32_t(words.size() * sizeof(uint32_t));
    Kernel kernel;
    kernel.program = backend.create_program(description);
    require(bool(kernel.program), "create_program failed " + backend.last_error());
    kernel.pipeline = backend.create_compute_pipeline({kernel.program, name, name});
    require(bool(kernel.pipeline), "create_compute_pipeline failed " + backend.last_error());
    return kernel;
}

struct Allocation {
    std::shared_ptr<cuda::CudaAllocation> owner;
    std::vector<uint8_t> original;
    uint64_t offset = 0;
    gfx::Buffer buffer;
};

void store_word(std::vector<uint8_t>* bytes, uint64_t offset, uint32_t value) {
    require(offset <= bytes->size() && sizeof(value) <= bytes->size() - offset, "test word exceeds allocation");
    std::memcpy(bytes->data() + size_t(offset), &value, sizeof(value));
}

gfx::ExternalBuffer external(const Allocation& allocation, bool read_only) {
    gfx::ExternalBuffer result;
    result.kind = gfx::ExternalKind::HostMemory;
    result.handle = allocation.owner->info().host_base;
    result.size = allocation.owner->info().allocation_bytes;
    result.usage = gfx::kStorage;
    result.allow_copy = false;
    result.transient = false;
    result.read_only = read_only;
    result.owner = allocation.owner;
    return result;
}

Allocation allocate(cuda::CudaStorage& storage, const gfx::VulkanDevice& device,
                    uint64_t offset, bool input, std::string* error) {
    Allocation result;
    result.offset = offset;
    result.owner = storage.allocate(offset + kElements * sizeof(uint32_t) + device.host_alignment,
                                    device.host_alignment, error);
    require(bool(result.owner), "CUDA allocation failed " + *error);
    const auto& info = result.owner->info();
    require(info.host_base && info.cuda_base && info.generation && info.uuid == storage.uuid(),
            "CUDA allocation has incomplete metadata");
    result.original.assign(size_t(info.allocation_bytes), kGuard);
    if (input)
        for (uint32_t i = 0; i < kElements; ++i)
            store_word(&result.original, offset + i * sizeof(uint32_t), i * 17u + 3u);
    cuda_check(storage.copy_from_host(result.owner, 0, result.original.data(), result.original.size(), error),
               "CUDA input write failed", *error);
    return result;
}

void import_allocation(gfx::Backend& backend, Allocation* allocation, bool read_only) {
    const gfx::ImportResult imported = backend.import_buffer(external(*allocation, read_only));
    require(bool(imported.buffer), "host import failed " + imported.reason);
    require(imported.route == gfx::Route::InPlace && imported.bytes_copied == 0,
            "host import copied the payload");
    allocation->buffer = imported.buffer;
    require(backend.mapped(imported.buffer) == allocation->owner->info().host_base,
            "imported mapping differs from the CUDA owner");
}

gfx::BindGroupDesc group(gfx::Program program, uint32_t index, uint32_t binding,
                         const Allocation& allocation) {
    gfx::BindGroupDesc description;
    description.program = program;
    description.group = index;
    description.entry_count = 1;
    description.entries[0].binding = binding;
    description.entries[0].buffer = allocation.buffer;
    description.entries[0].offset = allocation.offset;
    description.entries[0].size = kElements * sizeof(uint32_t);
    return description;
}

void retained_buffer(gfx::Backend& backend, gfx::VulkanDevice& device) {
    std::string error;
    auto owner = std::make_shared<gfx::VulkanBuffer>();
    require(device.allocate(*owner, 4096, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, &error), error);
    gfx::VulkanBufferView view{VK_NULL_HANDLE, owner->buffer, owner->size};
    gfx::ExternalBuffer ext;
    ext.kind = gfx::ExternalKind::VulkanBuffer;
    ext.handle = &view;
    ext.owner = owner;
    ext.size = view.bytes;
    ext.usage = gfx::kStorage;
    ext.allow_copy = false;
    ext.read_only = true;
    require(!backend.import_buffer(ext).buffer, "a buffer from another device was accepted");
    view.device = device.device;
    ext.size -= 4;
    require(!backend.import_buffer(ext).buffer, "inconsistent Vulkan buffer sizes were accepted");
    ext.size = view.bytes;
    auto imported = backend.import_buffer(ext);
    require(imported.buffer && imported.route == gfx::Route::InPlace && !imported.bytes_copied, imported.reason);
    std::weak_ptr<gfx::VulkanBuffer> weak = owner;
    ext.owner.reset();
    owner.reset();
    require(!weak.expired(), "the backend lost its Vulkan buffer owner");
    backend.release(imported.buffer);
    backend.poll();
    require(weak.expired(), "the backend retained an unused Vulkan buffer");
    const auto stats = backend.take_stats();
    require(stats.imports_in_place == 1 && stats.imports_copied == 0, "expected one retained Vulkan buffer");
}

void refused_imports(gfx::Backend& backend, const Allocation& input, uint64_t host_alignment) {
    auto invalid = external(input, true);
    invalid.owner.reset();
    require(!backend.import_buffer(invalid).buffer, "host import accepted an absent owner");
    invalid = external(input, true);
    invalid.handle = static_cast<uint8_t*>(invalid.handle) + 1;
    require(!backend.import_buffer(invalid).buffer, "host import accepted a misaligned pointer");
    invalid = external(input, true);
    invalid.size -= 1;
    require(!backend.import_buffer(invalid).buffer, "host import accepted an invalid byte extent");
    if (host_alignment > sizeof(uint32_t)) {
        invalid = external(input, true);
        invalid.size -= sizeof(uint32_t);
        require(!backend.import_buffer(invalid).buffer, "host import accepted a misaligned allocation size");
    }
    invalid = external(input, true);
    invalid.transient = true;
    require(!backend.import_buffer(invalid).buffer, "host import accepted transient pages without a copy");
    std::cout << "Vulkan host import refusals passed\n";
}

void refused_bindings(gfx::Backend& backend, const Kernel& prepare, const Allocation& input) {
    auto invalid = group(prepare.program, 2, 2, input);
    require(!backend.create_bind_group(invalid), "read_write binding accepted a read-only import");
    invalid = group(prepare.program, 1, 2, input);
    invalid.entries[0].offset += 1;
    require(!backend.create_bind_group(invalid), "storage binding accepted a misaligned offset");
    invalid = group(prepare.program, 1, 2, input);
    invalid.entries[0].offset = input.owner->info().allocation_bytes;
    require(!backend.create_bind_group(invalid), "storage binding accepted a range past the allocation");
    invalid.entries[0].offset = std::numeric_limits<uint64_t>::max() - 3u;
    require(!backend.create_bind_group(invalid), "storage binding accepted an overflowing range");
    std::cout << "Vulkan binding refusals passed\n";
}

gfx::Serial dispatch(gfx::Backend& backend, const Kernel& prepare, const Kernel& finish,
                     gfx::BindGroup input, gfx::BindGroup intermediate, gfx::BindGroup output) {
    const gfx::BindGroup first[] = {{}, input, intermediate};
    const gfx::BindGroup second[] = {{}, {}, output};
    gfx::Frame frame;
    // Both passes exceed their logical arrays. Checked SPIR-V must preserve the guards.
    frame.dispatch(prepare.pipeline, first, {}, 2, 1, 1);
    frame.dispatch(finish.pipeline, second, {}, 2, 1, 1);
    const auto serial = backend.submit(std::move(frame));
    require(serial != 0, "dependent dispatch failed " + backend.last_error());
    return serial;
}

void wait(gfx::Backend& backend, gfx::Serial serial) {
    if (!backend.wait(serial)) throw std::runtime_error("Vulkan fence wait failed " + backend.last_error());
    require(backend.completed(serial), "wait did not retire the serial");
    std::string failure;
    bool lost = false;
    if (backend.submit_failure(serial, &failure, &lost))
        throw std::runtime_error("completed submit failed " + failure);
    require(!gfx::vulkan_device_lost(backend), "Vulkan device was lost");
    double milliseconds = 0;
    require(backend.submit_gpu_ms(serial, &milliseconds), "completion has no timing status");
    require(milliseconds >= 0 || milliseconds == gfx::kGpuMsNone, "completion has invalid timing status");
}

void compare(cuda::CudaStorage& storage, const Allocation& allocation,
             const std::vector<uint8_t>& expected, const char* label, std::string* error) {
    std::vector<uint8_t> actual(expected.size());
    cuda_check(storage.copy_to_host(allocation.owner, 0, actual.data(), actual.size(), error),
               std::string("CUDA output read failed for ") + label, *error);
    const auto difference = std::mismatch(expected.begin(), expected.end(), actual.begin());
    require(difference.first == expected.end(), std::string(label) + " differs at byte " +
                std::to_string(size_t(difference.first - expected.begin())));
}

VKAPI_ATTR VkResult VKAPI_CALL unreported_fence(VkDevice, VkFence) {
    return VK_NOT_READY;
}

// Hold completion reports through release, regardless of how quickly this GPU finishes.
struct UnreportedProgress {
    gfx::VulkanDevice& device;
    PFN_vkGetFenceStatus original;

    explicit UnreportedProgress(gfx::VulkanDevice& value)
        : device(value), original(value.vk.vkGetFenceStatus) {
        device.vk.vkGetFenceStatus = unreported_fence;
    }
    ~UnreportedProgress() { device.vk.vkGetFenceStatus = original; }
};

void compute(cuda::CudaStorage& storage, gfx::VulkanDevice& device, gfx::Backend& backend) {
    std::string error;
    require(backend.caps().has(gfx::kCapImportHostMemory) &&
                backend.caps().has(gfx::kCapPersistentMap) && backend.caps().has(gfx::kCapBlockingWait),
            "Vulkan backend lacks a required producer capability");
    const uint64_t storage_alignment = backend.caps().limits.min_storage_buffer_offset_alignment;
    require(storage_alignment != 0, "Vulkan reported no storage offset alignment");
    const uint64_t offset = std::max<uint64_t>(device.host_alignment, storage_alignment);
    require(offset && offset % storage_alignment == 0,
            "test offset does not satisfy storage alignment");
    auto input = allocate(storage, device, offset, true, &error);
    auto temporary = allocate(storage, device, offset * 2, false, &error);
    auto output = allocate(storage, device, offset * 3, false, &error);
    refused_imports(backend, input, device.host_alignment);
    import_allocation(backend, &input, true);
    import_allocation(backend, &temporary, false);
    import_allocation(backend, &output, false);
    const Kernel prepare = compile(backend, "prepare");
    const Kernel finish = compile(backend, "finish");
    refused_bindings(backend, prepare, input);

    auto input_group = backend.create_bind_group(group(prepare.program, 1, 2, input));
    auto temporary_group = backend.create_bind_group(group(prepare.program, 2, 2, temporary));
    auto output_description = group(finish.program, 2, 2, temporary);
    output_description.entry_count = 2;
    output_description.entries[1] = group(finish.program, 2, 6, output).entries[0];
    auto output_group = backend.create_bind_group(output_description);
    require(bool(input_group) && bool(temporary_group) && bool(output_group),
            "compute bind group failed " + backend.last_error());
    cuda_check(storage.synchronize(&error), "CUDA input completion failed", error);
    const auto first = dispatch(backend, prepare, finish, input_group, temporary_group, output_group);
    require(backend.last_use(input.buffer) == first && backend.last_use(output.buffer) == first,
            "submit did not track imported buffer use");
    wait(backend, first);

    auto expected_temporary = temporary.original;
    auto expected_output = output.original;
    for (uint32_t i = 0; i < kElements; ++i) {
        const uint32_t value = i == 0 ? kElements : ((i * 17u + 3u) ^ kMask);
        store_word(&expected_temporary, temporary.offset + i * sizeof(uint32_t), value);
        store_word(&expected_output, output.offset + i * sizeof(uint32_t), value + 9u);
    }
    compare(storage, input, input.original, "read-only input", &error);
    compare(storage, temporary, expected_temporary, "intermediate and guards", &error);
    compare(storage, output, expected_output, "output and guards", &error);
    std::cout << "Vulkan dependent dispatch, logical bounds and CUDA visibility passed\n";

    auto retiring = allocate(storage, device, offset, true, &error);
    import_allocation(backend, &retiring, true);
    auto retiring_group = backend.create_bind_group(group(prepare.program, 1, 2, retiring));
    require(bool(retiring_group), "retirement bind group failed " + backend.last_error());
    cuda_check(storage.synchronize(&error), "replacement CUDA completion failed", error);
    std::weak_ptr<cuda::CudaAllocation> pending = retiring.owner;
    gfx::Serial second = 0;
    {
        UnreportedProgress unreported(device);
        second = dispatch(backend, prepare, finish, retiring_group, temporary_group, output_group);
        require(second > first, "submit serial did not advance");
        backend.release(retiring_group);
        backend.release(retiring.buffer);
        retiring.owner.reset();
        require(!backend.alive(retiring.buffer), "released import stayed visible");
        require(!backend.completed(second), "unreported submit was marked complete");
        require(!pending.expired(), "an unfinished submit lost its imported owner");
    }
    // Establish GPU completion independently, without reporting it to the backend.
    require(device.vk.vkQueueWaitIdle(device.queue) == VK_SUCCESS, "queue did not drain");
    require(backend.completed(second), "completed did not observe the signaled Vulkan fence");
    backend.poll();
    require(pending.expired(), "completed import still retains its owner");
    compare(storage, output, expected_output, "output after input release", &error);
    cuda_check(storage.collect(&error), "retired CUDA allocation cleanup failed", error);
    std::cout << "Vulkan import retirement passed\n";

    const gfx::Stats stats = backend.take_stats();
    require(stats.imports_in_place == 4 && stats.imports_copied == 0 && stats.copies == 0 &&
                stats.bytes_copied_from_host == 0 && stats.bytes_copied_on_gpu == 0 &&
                stats.submits == 2 && stats.dispatches == 4,
            "Vulkan compute statistics do not describe the in-place route");
    backend.release(input_group);
    backend.release(temporary_group);
    backend.release(output_group);
    backend.release(prepare.pipeline);
    backend.release(finish.pipeline);
    backend.release(prepare.program);
    backend.release(finish.program);
    backend.release(input.buffer);
    backend.release(temporary.buffer);
    backend.release(output.buffer);
    backend.poll();
}

void run(int ordinal) {
    require(caliper_wgsl_abi_version() == CALIPER_WGSL_ABI_VERSION &&
                std::strcmp(caliper_wgsl_naga_version(), "30.0.2") == 0,
            "WGSL compiler ABI or locked Naga version differs");
    std::string error;
    auto storage = cuda::CudaStorage::create(ordinal, &error);
    require(bool(storage), "CUDA storage unavailable " + error);
    try {
        std::shared_ptr<std::atomic<unsigned>> validation_messages;
        {
            auto wrong_uuid = storage->uuid();
            wrong_uuid[0] ^= 0xffu;
            require(!gfx::make_vulkan_device(wrong_uuid, &error, true),
                    "Vulkan device selection accepted a different CUDA UUID");
            auto device = gfx::make_vulkan_device(storage->uuid(), &error, true);
            require(bool(device), "Vulkan device unavailable " + error);
            require(device->host_alignment != 0, "Vulkan reported no host import alignment");
            validation_messages = device->validation_messages;
            require(bool(validation_messages), "Vulkan validation callback count is unavailable");
            std::cout << "Vulkan CUDA UUID selection passed on " << device->properties.deviceName << '\n';
            auto backend = gfx::make_vulkan_backend(device, &error);
            require(bool(backend), "Vulkan backend unavailable " + error);
            retained_buffer(*backend, *device);
            compute(*storage, *device, *backend);
        }
        cuda_check(storage->collect(&error), "CUDA final collection failed", error);
        require(storage->live_allocations() == 0 && storage->pending_bytes() == 0,
                "CUDA allocations remain after Vulkan teardown");
        cuda_check(storage->close(&error), "CUDA storage close failed", error);
        std::cout << "Vulkan validation warnings and errors " << validation_messages->load() << '\n';
        require(validation_messages->load() == 0, "Vulkan validation reported a warning or error");
    } catch (...) {
        std::string cleanup_error;
        if (!storage->collect(&cleanup_error) || !storage->close(&cleanup_error))
            std::cerr << "CUDA cleanup failed " << cleanup_error << '\n';
        throw;
    }
}

}  // namespace

int main(int argc, char** argv) {
    try {
        require(argc <= 2, "usage caliper_gfx_vulkan_tests [CUDA device ordinal]");
        int ordinal = 0;
        if (argc == 2) {
            size_t consumed = 0;
            ordinal = std::stoi(argv[1], &consumed);
            require(consumed == std::strlen(argv[1]) && ordinal >= 0, "invalid CUDA device ordinal");
        }
        run(ordinal);
        std::cout << "caliper_gfx_vulkan_tests passed\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "caliper_gfx_vulkan_tests failed " << error.what() << '\n';
        return 1;
    }
}
