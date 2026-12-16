#ifdef _WIN32
#ifndef VK_USE_PLATFORM_WIN32_KHR
#define VK_USE_PLATFORM_WIN32_KHR
#endif
#endif

#include "gfx/vulkan_device.h"

#include <cstdio>
#include <cstring>
#include <mutex>
#include <utility>
#include <vector>

namespace caliper_gfx {
namespace {

constexpr auto kHost = VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT;
#ifdef _WIN32
constexpr auto kForeignHost = VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_MAPPED_FOREIGN_MEMORY_BIT_EXT;
#endif
constexpr auto kCoherent = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;

bool is_single_bit(uint32_t mask) noexcept {
    return mask != 0 && (mask & (mask - 1)) == 0;
}

bool fail(std::string* error, const char* why, VkResult result = VK_SUCCESS) {
    if (error) {
        *error = why;
        if (result != VK_SUCCESS) *error += " (VkResult " + std::to_string(result) + ")";
    }
    return false;
}

VKAPI_ATTR VkBool32 VKAPI_CALL report(VkDebugUtilsMessageSeverityFlagBitsEXT, VkDebugUtilsMessageTypeFlagsEXT,
                                      const VkDebugUtilsMessengerCallbackDataEXT* data, void* context) {
    static_cast<std::atomic<unsigned>*>(context)->fetch_add(1, std::memory_order_relaxed);
    std::fprintf(stderr, "%s\n", data->pMessage);
    return VK_FALSE;
}

}  // namespace

VulkanDevice::~VulkanDevice() {
    if (device && vk.vkDestroyDevice) vk.vkDestroyDevice(device, nullptr);
    if (messenger_ && destroy_messenger_) destroy_messenger_(instance, messenger_, nullptr);
    if (instance && destroy_instance_) destroy_instance_(instance, nullptr);
}

std::shared_ptr<VulkanDevice> VulkanDevice::create(const VulkanAdapterMatch* match,
                                                   std::string* error, bool validation) {
    // This version of volk loads instance functions into global variables. Serialize
    // that step and retain the entry points that a device needs after creation.
    static std::mutex loader;
    std::lock_guard<std::mutex> lock(loader);
    static const VkResult loaded = volkInitialize();
    auto reject = [error](const char* why, VkResult result = VK_SUCCESS) -> std::shared_ptr<VulkanDevice> {
        fail(error, why, result);
        return {};
    };
    if (match && match->luid_valid && !is_single_bit(match->node_mask))
        return reject("The CUDA adapter WDDM node mask must have a single bit set.");
    if (loaded != VK_SUCCESS || volkGetInstanceVersion() < VK_API_VERSION_1_1)
        return reject("The producer needs a Vulkan 1.1 loader.", loaded);

    auto d = std::make_shared<VulkanDevice>();
    VkApplicationInfo app{};
    app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    app.pApplicationName = "Caliper";
    app.apiVersion = VK_API_VERSION_1_1;
    VkInstanceCreateInfo instance{};
    instance.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    instance.pApplicationInfo = &app;
    const char* layer = "VK_LAYER_KHRONOS_validation";
    const char* debug = VK_EXT_DEBUG_UTILS_EXTENSION_NAME;
    VkDebugUtilsMessengerCreateInfoEXT callback{};
    if (validation) {
        callback.sType = VK_STRUCTURE_TYPE_DEBUG_UTILS_MESSENGER_CREATE_INFO_EXT;
        callback.messageSeverity = VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT |
                                   VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT;
        callback.messageType = VK_DEBUG_UTILS_MESSAGE_TYPE_GENERAL_BIT_EXT |
                               VK_DEBUG_UTILS_MESSAGE_TYPE_VALIDATION_BIT_EXT |
                               VK_DEBUG_UTILS_MESSAGE_TYPE_PERFORMANCE_BIT_EXT;
        callback.pfnUserCallback = report;
        callback.pUserData = d->validation_messages.get();
        instance.pNext = &callback;
        instance.enabledLayerCount = instance.enabledExtensionCount = 1;
        instance.ppEnabledLayerNames = &layer;
        instance.ppEnabledExtensionNames = &debug;
    }
    VkResult r = vkCreateInstance(&instance, nullptr, &d->instance);
    if (r != VK_SUCCESS) return reject("Vulkan could not create the instance.", r);
    volkLoadInstanceOnly(d->instance);
    d->destroy_instance_ = vkDestroyInstance;
    d->external_properties_ = vkGetPhysicalDeviceExternalBufferProperties;
    if (!vkGetPhysicalDeviceProperties2 || !d->external_properties_)
        return reject("Vulkan 1.1 physical device property queries are unavailable.");
    if (validation) {
        d->destroy_messenger_ = vkDestroyDebugUtilsMessengerEXT;
        if (!vkCreateDebugUtilsMessengerEXT || !d->destroy_messenger_)
            return reject("The Vulkan validation callback is unavailable.");
        r = vkCreateDebugUtilsMessengerEXT(d->instance, &callback, nullptr, &d->messenger_);
        if (r != VK_SUCCESS) return reject("Vulkan could not start validation.", r);
    }

    uint32_t group_count = 0;
    if (!vkEnumeratePhysicalDeviceGroups)
        return reject("Vulkan 1.1 vkEnumeratePhysicalDeviceGroups is unavailable.");
    r = vkEnumeratePhysicalDeviceGroups(d->instance, &group_count, nullptr);
    if (r != VK_SUCCESS) return reject("Vulkan could not count physical device groups.", r);
    std::vector<VkPhysicalDeviceGroupProperties> groups(group_count);
    for (auto& group : groups) group.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_GROUP_PROPERTIES;
    if (group_count > 0) {
        r = vkEnumeratePhysicalDeviceGroups(d->instance, &group_count, groups.data());
        if (r != VK_SUCCESS) return reject("Vulkan could not enumerate physical device groups.", r);
    }
    const auto is_singleton_group = [&](VkPhysicalDevice phys) -> bool {
        bool found = false;
        for (const auto& group : groups) {
            for (uint32_t p = 0; p < group.physicalDeviceCount; ++p) {
                if (group.physicalDevices[p] == phys) {
                    if (group.physicalDeviceCount != 1) return false;
                    found = true;
                }
            }
        }
        return found;
    };

    uint32_t n = 0;
    r = vkEnumeratePhysicalDevices(d->instance, &n, nullptr);
    if (r != VK_SUCCESS || !n) return reject("Vulkan found no physical device.", r);
    std::vector<VkPhysicalDevice> devices(n);
    r = vkEnumeratePhysicalDevices(d->instance, &n, devices.data());
    if (r != VK_SUCCESS) return reject("Vulkan could not enumerate physical devices.", r);

    const char* match_failure = nullptr;
    for (uint32_t i = 0; i < n; ++i) {
        VkPhysicalDeviceIDProperties id{};
        id.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES;
        VkPhysicalDeviceProperties2 props{};
        props.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
        props.pNext = &id;
        vkGetPhysicalDeviceProperties2(devices[i], &props);

        if (match) {
            if (std::memcmp(id.deviceUUID, match->uuid.data(), match->uuid.size()) != 0) continue;
            if (!is_singleton_group(devices[i])) {
                match_failure = "CUDA interop needs a single-device Vulkan physical device group.";
                continue;
            }
            if (id.deviceLUIDValid == VK_TRUE || match->luid_valid) {
                if (id.deviceLUIDValid != VK_TRUE || !match->luid_valid ||
                    std::memcmp(id.deviceLUID, match->luid.data(), match->luid.size()) != 0 ||
                    id.deviceNodeMask != match->node_mask || !is_single_bit(id.deviceNodeMask)) {
                    match_failure = "The Vulkan WDDM LUID or single-bit node mask does not match the CUDA adapter.";
                    continue;
                }
            }
            d->physical = devices[i];
            d->uuid = match->uuid;
            d->properties = props.properties;
            d->singleton_group = true;
            d->luid_valid = (id.deviceLUIDValid == VK_TRUE);
            if (d->luid_valid) {
                std::memcpy(d->luid.data(), id.deviceLUID, d->luid.size());
                d->node_mask = id.deviceNodeMask;
            }
            break;
        }

        // Pure-Vulkan headless selection: pick the first Vulkan 1.1+ compute-capable device.
        if (props.properties.apiVersion < VK_API_VERSION_1_1) continue;
        uint32_t qcount = 0;
        vkGetPhysicalDeviceQueueFamilyProperties(devices[i], &qcount, nullptr);
        std::vector<VkQueueFamilyProperties> families(qcount);
        if (qcount > 0) vkGetPhysicalDeviceQueueFamilyProperties(devices[i], &qcount, families.data());
        uint32_t compute_family = qcount;
        for (uint32_t q = 0; q < qcount; ++q) {
            if (families[q].queueFlags & VK_QUEUE_COMPUTE_BIT) {
                compute_family = q;
                break;
            }
        }
        if (compute_family == qcount) continue;
        d->physical = devices[i];
        std::memcpy(d->uuid.data(), id.deviceUUID, d->uuid.size());
        d->properties = props.properties;
        d->singleton_group = is_singleton_group(devices[i]);
        d->luid_valid = (id.deviceLUIDValid == VK_TRUE);
        if (d->luid_valid) {
            std::memcpy(d->luid.data(), id.deviceLUID, d->luid.size());
            d->node_mask = id.deviceNodeMask;
        }
        d->family = compute_family;
        break;
    }
    if (!d->physical) {
        if (match) return reject(match_failure ? match_failure : "No Vulkan device matches the CUDA device UUID.");
        return reject("Vulkan found no compute-capable Vulkan 1.1 physical device.");
    }
    if (d->properties.apiVersion < VK_API_VERSION_1_1)
        return reject("The matched CUDA device needs Vulkan 1.1.");

    r = vkEnumerateDeviceExtensionProperties(d->physical, nullptr, &n, nullptr);
    if (r != VK_SUCCESS) return reject("Vulkan could not count device extensions.", r);
    std::vector<VkExtensionProperties> extensions(n);
    r = vkEnumerateDeviceExtensionProperties(d->physical, nullptr, &n, extensions.data());
    if (r != VK_SUCCESS) return reject("Vulkan could not enumerate device extensions.", r);
    const auto supports = [&](const char* name) {
        if (!name) return false;
        for (uint32_t i = 0; i < n; ++i)
            if (!std::strcmp(extensions[i].extensionName, name)) return true;
        return false;
    };

    const char* const host_ext = VK_EXT_EXTERNAL_MEMORY_HOST_EXTENSION_NAME;
    const bool has_host_ext = supports(host_ext);
    if (match && !has_host_ext)
        return reject("The matched device lacks VK_EXT_external_memory_host.");

    std::vector<const char*> enabled;
    if (has_host_ext) {
        VkPhysicalDeviceExternalMemoryHostPropertiesEXT alignment{};
        alignment.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_MEMORY_HOST_PROPERTIES_EXT;
        VkPhysicalDeviceProperties2 props{};
        props.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
        props.pNext = &alignment;
        vkGetPhysicalDeviceProperties2(d->physical, &props);
        d->host_alignment = alignment.minImportedHostPointerAlignment;
        if (match && !d->host_alignment)
            return reject("Vulkan reported no host allocation alignment.");
        if (d->host_alignment) enabled.push_back(host_ext);
    }

#if defined(_WIN32)
    const char* const ext_mem_name = VK_KHR_EXTERNAL_MEMORY_WIN32_EXTENSION_NAME;
    const char* const ext_sem_name = VK_KHR_EXTERNAL_SEMAPHORE_WIN32_EXTENSION_NAME;
#elif defined(__linux__)
    const char* const ext_mem_name = VK_KHR_EXTERNAL_MEMORY_FD_EXTENSION_NAME;
    const char* const ext_sem_name = VK_KHR_EXTERNAL_SEMAPHORE_FD_EXTENSION_NAME;
#else
    const char* const ext_mem_name = nullptr;
    const char* const ext_sem_name = nullptr;
#endif
    d->external_memory = supports(ext_mem_name) && supports(ext_sem_name);
    if (d->external_memory) {
        enabled.push_back(ext_mem_name);
        enabled.push_back(ext_sem_name);
    }

    vkGetPhysicalDeviceMemoryProperties(d->physical, &d->memory_);
    if (match) {
        vkGetPhysicalDeviceQueueFamilyProperties(d->physical, &n, nullptr);
        std::vector<VkQueueFamilyProperties> families(n);
        vkGetPhysicalDeviceQueueFamilyProperties(d->physical, &n, families.data());
        while (d->family < n && !(families[d->family].queueFlags & VK_QUEUE_COMPUTE_BIT)) ++d->family;
        if (d->family == n) return reject("The matched Vulkan device has no compute queue.");
    }
    const float priority = 1;
    VkDeviceQueueCreateInfo queue{};
    queue.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
    queue.queueFamilyIndex = d->family;
    queue.queueCount = 1;
    queue.pQueuePriorities = &priority;
    VkDeviceCreateInfo create{};
    create.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    create.queueCreateInfoCount = 1;
    create.pQueueCreateInfos = &queue;
    create.enabledExtensionCount = static_cast<uint32_t>(enabled.size());
    create.ppEnabledExtensionNames = enabled.empty() ? nullptr : enabled.data();
    r = vkCreateDevice(d->physical, &create, nullptr, &d->device);
    if (r != VK_SUCCESS) return reject("Vulkan could not create the compute device.", r);
    volkLoadDeviceTable(&d->vk, d->device);
    if (!d->vk.vkGetBufferMemoryRequirements2)
        return reject("Vulkan 1.1 vkGetBufferMemoryRequirements2 is unavailable.");
    if (d->host_alignment && !d->vk.vkGetMemoryHostPointerPropertiesEXT) {
        if (match) return reject("Vulkan could not load the external memory query.");
        d->host_alignment = 0;
    }
    if (d->external_memory) {
#if defined(_WIN32)
        if (!d->vk.vkGetMemoryWin32HandleKHR || !d->vk.vkGetSemaphoreWin32HandleKHR)
            d->external_memory = false;
#elif defined(__linux__)
        if (!d->vk.vkGetMemoryFdKHR || !d->vk.vkGetSemaphoreFdKHR)
            d->external_memory = false;
#else
        d->external_memory = false;
#endif
    }
    d->vk.vkGetDeviceQueue(d->device, d->family, 0, &d->queue);
    return d;
}

std::shared_ptr<VulkanDevice> make_vulkan_device(const VulkanAdapterMatch& match,
                                                 std::string* error, bool validation) {
    return VulkanDevice::create(&match, error, validation);
}

std::shared_ptr<VulkanDevice> make_vulkan_device(const std::array<uint8_t, VK_UUID_SIZE>& uuid,
                                                 const std::array<uint8_t, VK_LUID_SIZE>* luid,
                                                 uint32_t node_mask,
                                                 std::string* error, bool validation) {
    VulkanAdapterMatch match{};
    match.uuid = uuid;
    if (luid) {
        match.luid = *luid;
        match.node_mask = node_mask;
        match.luid_valid = true;
    }
    return make_vulkan_device(match, error, validation);
}

std::shared_ptr<VulkanDevice> make_vulkan_device(const std::array<uint8_t, VK_UUID_SIZE>& uuid,
                                                 std::string* error, bool validation) {
    return make_vulkan_device(uuid, nullptr, 0, error, validation);
}

std::shared_ptr<VulkanDevice> make_headless_vulkan_device(std::string* error, bool validation) {
    return VulkanDevice::create(nullptr, error, validation);
}

VulkanBuffer::VulkanBuffer(VulkanBuffer&& other) noexcept {
    *this = std::move(other);
}

VulkanBuffer& VulkanBuffer::operator=(VulkanBuffer&& other) noexcept {
    std::swap(device_, other.device_);
    std::swap(buffer, other.buffer);
    std::swap(memory, other.memory);
    std::swap(mapped, other.mapped);
    std::swap(size, other.size);
    owner_.swap(other.owner_);
    return *this;
}

VulkanBuffer::~VulkanBuffer() {
    if (!device_) return;
    auto& vk = device_->vk;
    if (mapped && !owner_) vk.vkUnmapMemory(device_->device, memory);
    if (buffer) vk.vkDestroyBuffer(device_->device, buffer, nullptr);
    if (memory) vk.vkFreeMemory(device_->device, memory, nullptr);
}

bool VulkanDevice::allocate(VulkanBuffer& out, VkDeviceSize bytes, VkBufferUsageFlags usage, std::string* error) {
    return make_buffer(out, bytes, usage, nullptr, kHost, error);
}

bool VulkanDevice::retain_buffer(VulkanBuffer& out, const ExternalBuffer& ext, std::string* error) {
    if (ext.kind != ExternalKind::VulkanBuffer || !ext.handle || !ext.owner || ext.transient ||
        !ext.read_only || ext.usage != kStorage)
        return fail(error, "Vulkan needs a retained read-only storage buffer.");
    const auto& view = *static_cast<const VulkanBufferView*>(ext.handle);
    if (!view.buffer || view.device != device || !view.bytes || ext.size != view.bytes)
        return fail(error, "The retained buffer has a different Vulkan device or size.");
    VulkanBuffer borrowed;
    borrowed.owner_ = ext.owner;
    borrowed.buffer = view.buffer;
    borrowed.size = view.bytes;
    out = std::move(borrowed);
    return true;
}

bool VulkanDevice::import_host(VulkanBuffer& out, const ExternalBuffer& ext, std::string* error) {
    if (!host_alignment || !vk.vkGetMemoryHostPointerPropertiesEXT || !external_properties_)
        return fail(error, "The Vulkan device lacks host memory import support.");
    if (ext.kind != ExternalKind::HostMemory || !ext.owner || !ext.handle || ext.transient)
        return fail(error, "Vulkan needs a retained host allocation.");
    if (!ext.size || reinterpret_cast<uintptr_t>(ext.handle) % host_alignment || ext.size % host_alignment)
        return fail(error, "The CPU address and allocation size must meet the Vulkan import alignment.");
    if (ext.usage != kStorage) return fail(error, "The producer imports only storage buffers.");
#ifdef _WIN32
    std::string primary_error;
    if (make_buffer(out, ext.size, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, &ext, kHost, &primary_error))
        return true;
    std::string foreign_error;
    if (make_buffer(out, ext.size, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, &ext, kForeignHost, &foreign_error))
        return true;
    if (error) {
        if (!primary_error.empty() && !foreign_error.empty()) {
            *error = "HOST_ALLOCATION_BIT_EXT failed: " + primary_error +
                     "; HOST_MAPPED_FOREIGN_MEMORY_BIT_EXT failed: " + foreign_error;
        } else {
            *error = !primary_error.empty() ? primary_error : foreign_error;
        }
    }
    return false;
#else
    return make_buffer(out, ext.size, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, &ext, kHost, error);
#endif
}

bool VulkanDevice::make_buffer(VulkanBuffer& out, VkDeviceSize bytes, VkBufferUsageFlags usage,
                               const ExternalBuffer* ext, VkExternalMemoryHandleTypeFlagBits host_handle_type,
                               std::string* error) {
    VkExternalMemoryBufferCreateInfo external{};
    external.sType = VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO;
    external.handleTypes = host_handle_type;
    uint32_t host_memory_type_bits = ~uint32_t(0);
    if (ext) {
        if (!external_properties_)
            return fail(error, "Vulkan 1.1 external buffer properties query is unavailable.");
        VkPhysicalDeviceExternalBufferInfo query{};
        query.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_BUFFER_INFO;
        query.usage = usage;
        query.handleType = host_handle_type;
        VkExternalBufferProperties result{};
        result.sType = VK_STRUCTURE_TYPE_EXTERNAL_BUFFER_PROPERTIES;
        external_properties_(physical, &query, &result);
        const auto& p = result.externalMemoryProperties;
        if (!(p.compatibleHandleTypes & host_handle_type) ||
            !(p.externalMemoryFeatures & VK_EXTERNAL_MEMORY_FEATURE_IMPORTABLE_BIT) ||
            (p.externalMemoryFeatures & VK_EXTERNAL_MEMORY_FEATURE_DEDICATED_ONLY_BIT))
            return fail(error, "The Vulkan device cannot import host storage for this usage.");
        VkMemoryHostPointerPropertiesEXT host_props{};
        host_props.sType = VK_STRUCTURE_TYPE_MEMORY_HOST_POINTER_PROPERTIES_EXT;
        const VkResult probe = vk.vkGetMemoryHostPointerPropertiesEXT(device, host_handle_type, ext->handle, &host_props);
        if (probe != VK_SUCCESS) return fail(error, "Vulkan refused this host pointer.", probe);
        host_memory_type_bits = host_props.memoryTypeBits;
        uint32_t coherent_type = 0;
        while (coherent_type < memory_.memoryTypeCount &&
               (!(host_memory_type_bits & (1u << coherent_type)) ||
                (memory_.memoryTypes[coherent_type].propertyFlags & kCoherent) != kCoherent))
            ++coherent_type;
        if (coherent_type == memory_.memoryTypeCount)
            return fail(error, "No coherent host-visible memory type fits this host pointer.");
    }
    VulkanBuffer b;
    b.device_ = this;
    b.size = bytes;
    VkBufferCreateInfo desc{};
    desc.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    desc.pNext = ext ? &external : nullptr;
    desc.size = bytes;
    desc.usage = usage;
    desc.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    VkResult r = vk.vkCreateBuffer(device, &desc, nullptr, &b.buffer);
    if (r != VK_SUCCESS) return fail(error, "Vulkan could not create the buffer.", r);
    VkMemoryDedicatedRequirements dedicated{};
    dedicated.sType = VK_STRUCTURE_TYPE_MEMORY_DEDICATED_REQUIREMENTS;
    VkMemoryRequirements2 req{};
    req.sType = VK_STRUCTURE_TYPE_MEMORY_REQUIREMENTS_2;
    req.pNext = &dedicated;
    VkBufferMemoryRequirementsInfo2 query{};
    query.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_REQUIREMENTS_INFO_2;
    query.buffer = b.buffer;
    if (!vk.vkGetBufferMemoryRequirements2)
        return fail(error, "Vulkan 1.1 vkGetBufferMemoryRequirements2 is unavailable.");
    vk.vkGetBufferMemoryRequirements2(device, &query, &req);
    VkMemoryAllocateInfo alloc{};
    alloc.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    alloc.allocationSize = req.memoryRequirements.size;
    uint32_t types = req.memoryRequirements.memoryTypeBits;
    VkImportMemoryHostPointerInfoEXT host{};
    VkMemoryDedicatedAllocateInfo single{};
    if (ext) {
        if (dedicated.requiresDedicatedAllocation || alloc.allocationSize > ext->size)
            return fail(error, "Vulkan needs a dedicated allocation or more bytes than this mapping supplies.");
        types &= host_memory_type_bits;
        host.sType = VK_STRUCTURE_TYPE_IMPORT_MEMORY_HOST_POINTER_INFO_EXT;
        host.handleType = host_handle_type;
        host.pHostPointer = ext->handle;
        alloc.pNext = &host;
        alloc.allocationSize = ext->size;
        b.owner_ = ext->owner;
    } else if (dedicated.requiresDedicatedAllocation) {
        single.sType = VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO;
        single.buffer = b.buffer;
        alloc.pNext = &single;
    }
    uint32_t type = 0;
    while (type < memory_.memoryTypeCount &&
           (!(types & (1u << type)) || (memory_.memoryTypes[type].propertyFlags & kCoherent) != kCoherent))
        ++type;
    if (type == memory_.memoryTypeCount) return fail(error, "No coherent host-visible memory type fits the buffer.");
    alloc.memoryTypeIndex = type;
    r = vk.vkAllocateMemory(device, &alloc, nullptr, &b.memory);
    if (r != VK_SUCCESS) return fail(error, "Vulkan could not allocate buffer memory.", r);
    r = vk.vkBindBufferMemory(device, b.buffer, b.memory, 0);
    if (r != VK_SUCCESS) return fail(error, "Vulkan could not bind buffer memory.", r);
    if (ext) {
        b.mapped = ext->handle;
    } else {
        r = vk.vkMapMemory(device, b.memory, 0, bytes, 0, &b.mapped);
        if (r != VK_SUCCESS) return fail(error, "Vulkan could not map the buffer.", r);
        std::memset(b.mapped, 0, bytes);
    }
    out = std::move(b);
    return true;
}

}  // namespace caliper_gfx
