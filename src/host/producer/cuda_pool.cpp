#include "producer/cuda_pool.h"

// These declarations mirror the stable CUDA driver ABI and add no renderer dependency.
#include "renderer/cuda_driver.h"

#include <atomic>
#include <cstdio>
#include <cstring>
#include <limits>
#include <thread>
#include <utility>
#include <vector>

#if defined(__linux__)
#include <dlfcn.h>
#include <unistd.h>
#endif

namespace caliper_producer_linux {
namespace {

namespace cu = caliper_host::cudadrv;
constexpr unsigned kOpaqueFd = 1;
constexpr auto kMemoryHandle = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT;
constexpr auto kSemaphoreHandle = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_FD_BIT;
constexpr VkBufferUsageFlags kUsage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                                      VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;

bool fail(std::string* error, const char* message) noexcept {
    if (error) try { *error = message; } catch (...) {}
    return false;
}

bool vk_ok(VkResult result, const char* operation, std::string* error) {
    if (result == VK_SUCCESS) return true;
    if (error) *error = std::string(operation) + " failed with VkResult " + std::to_string(result) + ".";
    return false;
}

struct Driver {
    cu::CUresult (*init)(unsigned) = nullptr;
    cu::CUresult (*device_get)(cu::CUdevice*, int) = nullptr;
    cu::CUresult (*device_uuid)(cu::CUuuid*, cu::CUdevice) = nullptr;
    cu::CUresult (*primary_retain)(cu::CUcontext*, cu::CUdevice) = nullptr;
    cu::CUresult (*primary_release)(cu::CUdevice) = nullptr;
    cu::CUresult (*context_current)(cu::CUcontext*) = nullptr;
    cu::CUresult (*context_push)(cu::CUcontext) = nullptr;
    cu::CUresult (*context_pop)(cu::CUcontext*) = nullptr;
    cu::CUresult (*synchronize)() = nullptr;
    cu::CUresult (*import_memory)(cu::CUexternalMemory*, const cu::ExternalMemoryHandleDesc*) = nullptr;
    cu::CUresult (*map_memory)(cu::CUdeviceptr*, cu::CUexternalMemory, const cu::ExternalMemoryBufferDesc*) = nullptr;
    cu::CUresult (*destroy_memory)(cu::CUexternalMemory) = nullptr;
    cu::CUresult (*free_memory)(cu::CUdeviceptr) = nullptr;
    cu::CUresult (*import_semaphore)(cu::CUexternalSemaphore*, const cu::ExternalSemaphoreHandleDesc*) = nullptr;
    cu::CUresult (*signal)(const cu::CUexternalSemaphore*, const cu::ExternalSemaphoreSignalParams*, unsigned, cu::CUstream) = nullptr;
    cu::CUresult (*wait)(const cu::CUexternalSemaphore*, const cu::ExternalSemaphoreWaitParams*, unsigned, cu::CUstream) = nullptr;
    cu::CUresult (*destroy_semaphore)(cu::CUexternalSemaphore) = nullptr;
    cu::CUresult (*error_name)(cu::CUresult, const char**) = nullptr;
};

const Driver* load_driver() {
#if defined(__linux__)
    void* library = dlopen("libcuda.so.1", RTLD_NOW | RTLD_LOCAL);
    if (!library) return nullptr;
    static Driver driver;
    struct Entry { void** destination; const char* name; };
    const Entry entries[]{
        {reinterpret_cast<void**>(&driver.init), "cuInit"},
        {reinterpret_cast<void**>(&driver.device_get), "cuDeviceGet"},
        {reinterpret_cast<void**>(&driver.primary_retain), "cuDevicePrimaryCtxRetain"},
        {reinterpret_cast<void**>(&driver.primary_release), "cuDevicePrimaryCtxRelease_v2"},
        {reinterpret_cast<void**>(&driver.context_current), "cuCtxGetCurrent"},
        {reinterpret_cast<void**>(&driver.context_push), "cuCtxPushCurrent_v2"},
        {reinterpret_cast<void**>(&driver.context_pop), "cuCtxPopCurrent_v2"},
        {reinterpret_cast<void**>(&driver.synchronize), "cuCtxSynchronize"},
        {reinterpret_cast<void**>(&driver.import_memory), "cuImportExternalMemory"},
        {reinterpret_cast<void**>(&driver.map_memory), "cuExternalMemoryGetMappedBuffer"},
        {reinterpret_cast<void**>(&driver.destroy_memory), "cuDestroyExternalMemory"},
        {reinterpret_cast<void**>(&driver.free_memory), "cuMemFree_v2"},
        {reinterpret_cast<void**>(&driver.import_semaphore), "cuImportExternalSemaphore"},
        {reinterpret_cast<void**>(&driver.signal), "cuSignalExternalSemaphoresAsync"},
        {reinterpret_cast<void**>(&driver.wait), "cuWaitExternalSemaphoresAsync"},
        {reinterpret_cast<void**>(&driver.destroy_semaphore), "cuDestroyExternalSemaphore"},
        {reinterpret_cast<void**>(&driver.error_name), "cuGetErrorName"},
    };
    for (const auto& entry : entries) {
        *entry.destination = dlsym(library, entry.name);
        if (!*entry.destination) { dlclose(library); return nullptr; }
    }
    auto** uuid = reinterpret_cast<void**>(&driver.device_uuid);
    *uuid = dlsym(library, "cuDeviceGetUuid_v2");
    if (!*uuid) *uuid = dlsym(library, "cuDeviceGetUuid");
    if (!*uuid || driver.init(0) != cu::CUDA_SUCCESS) { dlclose(library); return nullptr; }
    // Allocation owners can outlive the runtime. The driver stays loaded for their cleanup.
    return &driver;
#else
    return nullptr;
#endif
}

const Driver* cuda_driver() {
    static const Driver* driver = load_driver();
    return driver;
}

bool cuda_ok(const Driver& driver, cu::CUresult result, const char* operation, std::string* error) {
    if (result == cu::CUDA_SUCCESS) return true;
    const char* name = nullptr;
    driver.error_name(result, &name);
    if (error) *error = std::string(operation) + " failed with " + (name ? name : std::to_string(result)) + ".";
    return false;
}

class CurrentContext {
public:
    CurrentContext(const Driver& driver, cu::CUcontext context, std::string* error) : driver_(driver) {
        active_ = cuda_ok(driver_, driver_.context_push(context), "cuCtxPushCurrent", error);
    }
    ~CurrentContext() {
        if (active_) { cu::CUcontext old = nullptr; driver_.context_pop(&old); }
    }
    explicit operator bool() const { return active_; }
private:
    const Driver& driver_;
    bool active_ = false;
};

struct Fd {
    int value = -1;
    ~Fd() {
#if defined(__linux__)
        if (value >= 0) close(value);
#endif
    }
};

template <class T> T instance_function(const caliper_gfx::VulkanDevice& device, const char* name) {
    return reinterpret_cast<T>(vkGetInstanceProcAddr(device.instance, name));
}

}  // namespace

struct CudaPoolSegment::Impl {
    std::shared_ptr<caliper_gfx::VulkanDevice> device;
    const Driver* driver = nullptr;
    cu::CUdevice cuda_device = 0;
    cu::CUcontext context = nullptr;
    std::thread::id thread = std::this_thread::get_id();
    uint64_t bytes = 0;
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    cu::CUexternalMemory external_memory = nullptr;
    cu::CUdeviceptr pointer = 0;
    VkSemaphore to_cuda = VK_NULL_HANDLE, to_vulkan = VK_NULL_HANDLE;
    cu::CUexternalSemaphore cuda_ready = nullptr, cuda_done = nullptr;
    VkCommandPool command_pool = VK_NULL_HANDLE;
    VkCommandBuffer command = VK_NULL_HANDLE;
    VkFence fence = VK_NULL_HANDLE;
    enum class Access { Initial, Cuda, Vulkan } access = Access::Initial;
    bool stopped = false;
    Impl* retained_next = nullptr;

    static void retain(std::unique_ptr<Impl> impl) noexcept {
        static std::atomic<Impl*> retained{nullptr};
        auto* owner = impl.release();
        owner->retained_next = retained.load(std::memory_order_relaxed);
        while (!retained.compare_exchange_weak(owner->retained_next, owner,
                                               std::memory_order_release, std::memory_order_relaxed)) {}
        std::fprintf(stderr, "[vulkan] CUDA pool resources remain retained after unconfirmed completion\n");
    }

    bool healthy(std::string* error) const {
        if (thread != std::this_thread::get_id()) return fail(error, "The CUDA pool segment needs its owner thread.");
        if (stopped) return fail(error, "The CUDA pool segment stopped after a failed handoff.");
        return true;
    }

    bool initialize(int ordinal, std::string* error) {
        if (!device || !device->device || !device->queue || !device->external_fd || ordinal < 0 || !bytes || bytes % 4)
            return fail(error, "The CUDA pool needs a valid device, FD interop and an aligned nonempty allocation.");
        if (!device->vk.vkGetMemoryFdKHR || !device->vk.vkGetSemaphoreFdKHR)
            return fail(error, "The Vulkan device lacks the FD export functions.");
        driver = cuda_driver();
        if (!driver) return fail(error, "The CUDA driver lacks the external memory functions.");
        cu::CUuuid cuda_uuid{};
        if (!cuda_ok(*driver, driver->device_get(&cuda_device, ordinal), "cuDeviceGet", error) ||
            !cuda_ok(*driver, driver->device_uuid(&cuda_uuid, cuda_device), "cuDeviceGetUuid", error)) return false;
        if (std::memcmp(cuda_uuid.bytes, device->uuid.data(), device->uuid.size()))
            return fail(error, "The CUDA pool and Vulkan device UUIDs differ.");
        auto groups_query = instance_function<PFN_vkEnumeratePhysicalDeviceGroups>(*device, "vkEnumeratePhysicalDeviceGroups");
        auto properties_query = instance_function<PFN_vkGetPhysicalDeviceProperties2>(*device, "vkGetPhysicalDeviceProperties2");
        auto memory_query = instance_function<PFN_vkGetPhysicalDeviceMemoryProperties>(*device, "vkGetPhysicalDeviceMemoryProperties");
        auto buffer_query = instance_function<PFN_vkGetPhysicalDeviceExternalBufferProperties>(*device, "vkGetPhysicalDeviceExternalBufferProperties");
        auto semaphore_query = instance_function<PFN_vkGetPhysicalDeviceExternalSemaphoreProperties>(*device, "vkGetPhysicalDeviceExternalSemaphoreProperties");
        if (!groups_query || !properties_query || !memory_query || !buffer_query || !semaphore_query)
            return fail(error, "The Vulkan instance lacks the external resource queries.");
        VkPhysicalDeviceIDProperties id{};
        id.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES;
        VkPhysicalDeviceProperties2 properties{};
        properties.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
        properties.pNext = &id;
        properties_query(device->physical, &properties);
        if (std::memcmp(cuda_uuid.bytes, id.deviceUUID, VK_UUID_SIZE))
            return fail(error, "The CUDA pool does not match the Vulkan physical device.");
        uint32_t count = 0;
        if (!vk_ok(groups_query(device->instance, &count, nullptr), "vkEnumeratePhysicalDeviceGroups", error)) return false;
        std::vector<VkPhysicalDeviceGroupProperties> groups(count);
        for (auto& group : groups) group.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_GROUP_PROPERTIES;
        if (!vk_ok(groups_query(device->instance, &count, groups.data()), "vkEnumeratePhysicalDeviceGroups", error)) return false;
        bool singleton = false;
        for (uint32_t g = 0; g < count; ++g)
            for (uint32_t p = 0; p < groups[g].physicalDeviceCount; ++p)
                if (groups[g].physicalDevices[p] == device->physical) singleton = groups[g].physicalDeviceCount == 1;
        if (!singleton) return fail(error, "CUDA interop needs a single-device Vulkan group.");
        VkPhysicalDeviceExternalBufferInfo buffer_info{};
        buffer_info.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_BUFFER_INFO;
        buffer_info.usage = kUsage;
        buffer_info.handleType = kMemoryHandle;
        VkExternalBufferProperties buffer_properties{};
        buffer_properties.sType = VK_STRUCTURE_TYPE_EXTERNAL_BUFFER_PROPERTIES;
        buffer_query(device->physical, &buffer_info, &buffer_properties);
        const auto& external = buffer_properties.externalMemoryProperties;
        if (!(external.externalMemoryFeatures & VK_EXTERNAL_MEMORY_FEATURE_EXPORTABLE_BIT) ||
            !(external.compatibleHandleTypes & kMemoryHandle) ||
            (external.externalMemoryFeatures & VK_EXTERNAL_MEMORY_FEATURE_DEDICATED_ONLY_BIT))
            return fail(error, "Vulkan cannot export non-dedicated storage for the CUDA pool.");
        VkPhysicalDeviceExternalSemaphoreInfo semaphore_info{};
        semaphore_info.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_SEMAPHORE_INFO;
        semaphore_info.handleType = kSemaphoreHandle;
        VkExternalSemaphoreProperties semaphore_properties{};
        semaphore_properties.sType = VK_STRUCTURE_TYPE_EXTERNAL_SEMAPHORE_PROPERTIES;
        semaphore_query(device->physical, &semaphore_info, &semaphore_properties);
        if (!(semaphore_properties.externalSemaphoreFeatures & VK_EXTERNAL_SEMAPHORE_FEATURE_EXPORTABLE_BIT) ||
            !(semaphore_properties.compatibleHandleTypes & kSemaphoreHandle))
            return fail(error, "Vulkan cannot export CUDA pool semaphores.");
        if (!cuda_ok(*driver, driver->primary_retain(&context, cuda_device), "cuDevicePrimaryCtxRetain", error)) return false;
        cu::CUcontext current = nullptr;
        if (!cuda_ok(*driver, driver->context_current(&current), "cuCtxGetCurrent", error)) return false;
        if (current != context) return fail(error, "The CUDA pool needs the device's current primary context.");
        CurrentContext active(*driver, context, error);
        if (!active) return false;

        const auto& vk = device->vk;
        VkExternalMemoryBufferCreateInfo external_buffer{};
        external_buffer.sType = VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO;
        external_buffer.handleTypes = kMemoryHandle;
        VkBufferCreateInfo create_buffer{};
        create_buffer.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        create_buffer.pNext = &external_buffer;
        create_buffer.size = bytes;
        create_buffer.usage = kUsage;
        create_buffer.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        if (!vk_ok(vk.vkCreateBuffer(device->device, &create_buffer, nullptr, &buffer), "vkCreateBuffer", error)) return false;
        VkMemoryDedicatedRequirements dedicated{};
        dedicated.sType = VK_STRUCTURE_TYPE_MEMORY_DEDICATED_REQUIREMENTS;
        VkMemoryRequirements2 requirements{};
        requirements.sType = VK_STRUCTURE_TYPE_MEMORY_REQUIREMENTS_2;
        requirements.pNext = &dedicated;
        VkBufferMemoryRequirementsInfo2 query{};
        query.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_REQUIREMENTS_INFO_2;
        query.buffer = buffer;
        vk.vkGetBufferMemoryRequirements2(device->device, &query, &requirements);
        if (dedicated.requiresDedicatedAllocation || requirements.memoryRequirements.size < bytes)
            return fail(error, "The CUDA pool buffer needs a dedicated allocation or has invalid requirements.");
        VkPhysicalDeviceMemoryProperties memory_properties{};
        memory_query(device->physical, &memory_properties);
        uint32_t type = 0;
        for (; type < memory_properties.memoryTypeCount; ++type) {
            const auto flags = memory_properties.memoryTypes[type].propertyFlags;
            if ((requirements.memoryRequirements.memoryTypeBits & (1u << type)) &&
                (flags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) && !(flags & VK_MEMORY_PROPERTY_PROTECTED_BIT)) break;
        }
        if (type == memory_properties.memoryTypeCount) return fail(error, "The CUDA pool has no compatible device memory type.");
        VkExportMemoryAllocateInfo export_memory{};
        export_memory.sType = VK_STRUCTURE_TYPE_EXPORT_MEMORY_ALLOCATE_INFO;
        export_memory.handleTypes = kMemoryHandle;
        VkMemoryAllocateInfo allocation{};
        allocation.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        allocation.pNext = &export_memory;
        allocation.allocationSize = requirements.memoryRequirements.size;
        allocation.memoryTypeIndex = type;
        if (!vk_ok(vk.vkAllocateMemory(device->device, &allocation, nullptr, &memory), "vkAllocateMemory", error) ||
            !vk_ok(vk.vkBindBufferMemory(device->device, buffer, memory, 0), "vkBindBufferMemory", error)) return false;
        VkMemoryGetFdInfoKHR get{};
        get.sType = VK_STRUCTURE_TYPE_MEMORY_GET_FD_INFO_KHR;
        get.memory = memory;
        get.handleType = kMemoryHandle;
        Fd fd;
        if (!vk_ok(vk.vkGetMemoryFdKHR(device->device, &get, &fd.value), "vkGetMemoryFdKHR", error)) return false;
        cu::ExternalMemoryHandleDesc import{};
        import.type = kOpaqueFd;
        import.handle.fd = fd.value;
        import.size = allocation.allocationSize;
        if (!cuda_ok(*driver, driver->import_memory(&external_memory, &import), "cuImportExternalMemory", error)) return false;
        fd.value = -1;
        cu::ExternalMemoryBufferDesc mapping{};
        mapping.size = bytes;
        if (!cuda_ok(*driver, driver->map_memory(&pointer, external_memory, &mapping), "cuExternalMemoryGetMappedBuffer", error) ||
            !make_semaphore(&to_cuda, &cuda_ready, error) || !make_semaphore(&to_vulkan, &cuda_done, error)) return false;
        VkCommandPoolCreateInfo pool{};
        pool.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
        pool.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        pool.queueFamilyIndex = device->family;
        if (!vk_ok(vk.vkCreateCommandPool(device->device, &pool, nullptr, &command_pool), "vkCreateCommandPool", error)) return false;
        VkCommandBufferAllocateInfo commands{};
        commands.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        commands.commandPool = command_pool;
        commands.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        commands.commandBufferCount = 1;
        VkFenceCreateInfo fence_info{};
        fence_info.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
        if (!vk_ok(vk.vkAllocateCommandBuffers(device->device, &commands, &command), "vkAllocateCommandBuffers", error) ||
            !vk_ok(vk.vkCreateFence(device->device, &fence_info, nullptr, &fence), "vkCreateFence", error)) return false;
        return handoff(false, error);
    }

    bool make_semaphore(VkSemaphore* vulkan, cu::CUexternalSemaphore* cuda, std::string* error) {
        VkExportSemaphoreCreateInfo export_info{};
        export_info.sType = VK_STRUCTURE_TYPE_EXPORT_SEMAPHORE_CREATE_INFO;
        export_info.handleTypes = kSemaphoreHandle;
        VkSemaphoreCreateInfo create{};
        create.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
        create.pNext = &export_info;
        if (!vk_ok(device->vk.vkCreateSemaphore(device->device, &create, nullptr, vulkan), "vkCreateSemaphore", error)) return false;
        VkSemaphoreGetFdInfoKHR get{};
        get.sType = VK_STRUCTURE_TYPE_SEMAPHORE_GET_FD_INFO_KHR;
        get.semaphore = *vulkan;
        get.handleType = kSemaphoreHandle;
        Fd fd;
        if (!vk_ok(device->vk.vkGetSemaphoreFdKHR(device->device, &get, &fd.value), "vkGetSemaphoreFdKHR", error)) return false;
        cu::ExternalSemaphoreHandleDesc import{};
        import.type = kOpaqueFd;
        import.handle.fd = fd.value;
        if (!cuda_ok(*driver, driver->import_semaphore(cuda, &import), "cuImportExternalSemaphore", error)) return false;
        fd.value = -1;
        return true;
    }

    bool handoff(bool acquire, std::string* error) {
        const auto target = acquire ? Access::Vulkan : Access::Cuda;
        if (!healthy(error)) return false;
        if (access == target) return true;
        // Every failure stops command reuse, including a wait whose submission remains uncertain.
        stopped = true;
        CurrentContext active(*driver, context, error);
        if (!active) return false;
        const auto& vk = device->vk;
        if (acquire) {
            cu::ExternalSemaphoreSignalParams signal{};
            if (!cuda_ok(*driver, driver->signal(&cuda_done, &signal, 1, nullptr), "cuSignalExternalSemaphoresAsync", error)) return false;
        }
        if (!vk_ok(vk.vkResetFences(device->device, 1, &fence), "vkResetFences", error) ||
            !vk_ok(vk.vkResetCommandBuffer(command, 0), "vkResetCommandBuffer", error)) return false;
        VkCommandBufferBeginInfo begin{};
        begin.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        if (!vk_ok(vk.vkBeginCommandBuffer(command, &begin), "vkBeginCommandBuffer", error)) return false;
        VkBufferMemoryBarrier barrier{};
        barrier.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
        barrier.buffer = buffer;
        barrier.size = bytes;
        barrier.srcQueueFamilyIndex = acquire ? VK_QUEUE_FAMILY_EXTERNAL : device->family;
        barrier.dstQueueFamilyIndex = acquire ? device->family : VK_QUEUE_FAMILY_EXTERNAL;
        barrier.srcAccessMask = acquire || access == Access::Initial ? 0 : VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
        barrier.dstAccessMask = acquire ? VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT : 0;
        vk.vkCmdPipelineBarrier(command, acquire ? VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT : VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                                acquire ? VK_PIPELINE_STAGE_ALL_COMMANDS_BIT : VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
                                0, 0, nullptr, 1, &barrier, 0, nullptr);
        if (!vk_ok(vk.vkEndCommandBuffer(command), "vkEndCommandBuffer", error)) return false;
        const VkPipelineStageFlags wait_stage = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
        VkSubmitInfo submit{};
        submit.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        submit.commandBufferCount = 1;
        submit.pCommandBuffers = &command;
        submit.waitSemaphoreCount = acquire ? 1 : 0;
        submit.pWaitSemaphores = &to_vulkan;
        submit.pWaitDstStageMask = &wait_stage;
        submit.signalSemaphoreCount = acquire ? 0 : 1;
        submit.pSignalSemaphores = &to_cuda;
        if (!vk_ok(vk.vkQueueSubmit(device->queue, 1, &submit, fence), "vkQueueSubmit", error) ||
            !vk_ok(vk.vkWaitForFences(device->device, 1, &fence, VK_TRUE, std::numeric_limits<uint64_t>::max()),
                   "vkWaitForFences", error)) return false;
        if (!acquire) {
            cu::ExternalSemaphoreWaitParams wait{};
            if (!cuda_ok(*driver, driver->wait(&cuda_ready, &wait, 1, nullptr), "cuWaitExternalSemaphoresAsync", error) ||
                !cuda_ok(*driver, driver->synchronize(), "cuCtxSynchronize", error)) return false;
        }
        access = target;
        stopped = false;
        return true;
    }

    bool dispose() {
        if (thread != std::this_thread::get_id()) return false;
        if (context) {
            CurrentContext active(*driver, context, nullptr);
            if (!active || driver->synchronize() != cu::CUDA_SUCCESS) return false;
            const VkResult idle = device->vk.vkDeviceWaitIdle(device->device);
            if (idle != VK_SUCCESS && idle != VK_ERROR_DEVICE_LOST) return false;
            // No ownership transfer is attempted here. Both APIs confirmed their work ended.
            if (pointer && driver->free_memory(pointer) != cu::CUDA_SUCCESS) return false;
            pointer = 0;
            if (external_memory && driver->destroy_memory(external_memory) != cu::CUDA_SUCCESS) return false;
            external_memory = nullptr;
            if (cuda_ready && driver->destroy_semaphore(cuda_ready) != cu::CUDA_SUCCESS) return false;
            cuda_ready = nullptr;
            if (cuda_done && driver->destroy_semaphore(cuda_done) != cu::CUDA_SUCCESS) return false;
            cuda_done = nullptr;
        }
        if (device && device->device) {
            const auto& vk = device->vk;
            if (fence) vk.vkDestroyFence(device->device, fence, nullptr);
            if (command_pool) vk.vkDestroyCommandPool(device->device, command_pool, nullptr);
            if (to_cuda) vk.vkDestroySemaphore(device->device, to_cuda, nullptr);
            if (to_vulkan) vk.vkDestroySemaphore(device->device, to_vulkan, nullptr);
            if (buffer) vk.vkDestroyBuffer(device->device, buffer, nullptr);
            if (memory) vk.vkFreeMemory(device->device, memory, nullptr);
        }
        fence = VK_NULL_HANDLE;
        command_pool = VK_NULL_HANDLE;
        to_cuda = to_vulkan = VK_NULL_HANDLE;
        buffer = VK_NULL_HANDLE;
        memory = VK_NULL_HANDLE;
        if (context && driver->primary_release(cuda_device) != cu::CUDA_SUCCESS) return false;
        context = nullptr;
        return true;
    }
};

CudaPoolSegment::CudaPoolSegment(std::unique_ptr<Impl> impl) noexcept : impl_(std::move(impl)) {}

CudaPoolSegment::~CudaPoolSegment() {
    try { if (impl_ && impl_->dispose()) return; } catch (...) {}
    if (impl_) Impl::retain(std::move(impl_));
}

std::shared_ptr<CudaPoolSegment> CudaPoolSegment::create(std::shared_ptr<caliper_gfx::VulkanDevice> device,
                                                       int ordinal, uint64_t bytes, std::string* error) noexcept {
    try {
        auto impl = std::make_unique<Impl>();
        impl->device = std::move(device);
        impl->bytes = bytes;
        auto segment = std::shared_ptr<CudaPoolSegment>(new CudaPoolSegment(std::move(impl)));
        if (segment->impl_->initialize(ordinal, error)) return segment;
    } catch (...) { fail(error, "The CUDA pool allocation failed."); }
    return {};
}

uint64_t CudaPoolSegment::cuda_base() const noexcept { return impl_->pointer; }
uint64_t CudaPoolSegment::size() const noexcept { return impl_->bytes; }
VkBuffer CudaPoolSegment::buffer() const noexcept { return impl_->buffer; }
VkDevice CudaPoolSegment::device() const noexcept { return impl_->device->device; }

bool CudaPoolSegment::acquire(std::string* error) noexcept {
    try { return impl_->handoff(true, error); }
    catch (...) { impl_->stopped = true; return fail(error, "The CUDA pool acquire failed."); }
}

bool CudaPoolSegment::release(std::string* error) noexcept {
    try { return impl_->handoff(false, error); }
    catch (...) { impl_->stopped = true; return fail(error, "The CUDA pool release failed."); }
}

}  // namespace caliper_producer_linux
