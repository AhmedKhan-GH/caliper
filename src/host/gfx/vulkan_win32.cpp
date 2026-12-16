// Isolated Win32 implementation for NT handle ownership and Vulkan Win32 helpers.
// Includes <windows.h> with WIN32_LEAN_AND_MEAN + NOMINMAX before <volk.h> so
// _WINDOWS_ is defined and volk.h skips its Win32 type shims cleanly.
#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#ifndef VK_USE_PLATFORM_WIN32_KHR
#define VK_USE_PLATFORM_WIN32_KHR
#endif
#include <volk.h>
#endif

#include "gfx/vulkan_win32.h"

namespace caliper_gfx {

void close_win32_handle(void* handle) noexcept {
#ifdef _WIN32
    if (handle == nullptr || handle == INVALID_HANDLE_VALUE) return;
    CloseHandle(static_cast<HANDLE>(handle));
#else
    (void)handle;
#endif
}

Win32Handle duplicate_win32_handle(void* source_handle, std::string* error) {
#ifdef _WIN32
    if (source_handle == nullptr || source_handle == INVALID_HANDLE_VALUE) {
        if (error) *error = "Cannot duplicate a null or invalid Win32 handle.";
        return {};
    }
    HANDLE dup = nullptr;
    const BOOL ok = DuplicateHandle(GetCurrentProcess(), static_cast<HANDLE>(source_handle),
                                    GetCurrentProcess(), &dup, 0, FALSE, DUPLICATE_SAME_ACCESS);
    if (!ok) {
        const DWORD last_error = GetLastError();
        if (dup != nullptr && dup != INVALID_HANDLE_VALUE) {
            CloseHandle(dup);
        }
        if (error) {
            *error = "DuplicateHandle failed with Win32 error " +
                     std::to_string(static_cast<unsigned long>(last_error)) + ".";
        }
        return {};
    }
    if (dup == nullptr || dup == INVALID_HANDLE_VALUE) {
        if (error) {
            *error = "DuplicateHandle returned a null or invalid Win32 handle.";
        }
        return {};
    }
    return Win32Handle(dup);
#else
    (void)source_handle;
    if (error) *error = "Win32 handle duplication is only supported on Windows.";
    return {};
#endif
}

void* current_module_handle() noexcept {
#ifdef _WIN32
    return static_cast<void*>(GetModuleHandleW(nullptr));
#else
    return nullptr;
#endif
}

bool process_handle_count(uint32_t* out_count) noexcept {
#ifdef _WIN32
    if (!out_count) return false;
    DWORD count = 0;
    if (!GetProcessHandleCount(GetCurrentProcess(), &count)) return false;
    *out_count = static_cast<uint32_t>(count);
    return true;
#else
    if (out_count) *out_count = 0;
    return false;
#endif
}

uint64_t win32_allocation_granularity() noexcept {
#ifdef _WIN32
    SYSTEM_INFO info{};
    GetSystemInfo(&info);
    return static_cast<uint64_t>(info.dwAllocationGranularity);
#else
    return 0;
#endif
}

void* win32_virtual_alloc(std::size_t bytes) noexcept {
#ifdef _WIN32
    if (bytes == 0) return nullptr;
    return VirtualAlloc(nullptr, bytes, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
#else
    (void)bytes;
    return nullptr;
#endif
}

void win32_virtual_free(void* address) noexcept {
#ifdef _WIN32
    if (address == nullptr) return;
    VirtualFree(address, 0, MEM_RELEASE);
#else
    (void)address;
#endif
}

Win32Handle export_memory_win32_handle(const VolkDeviceTable& vk, VkDevice device,
                                       VkDeviceMemory memory,
                                       VkExternalMemoryHandleTypeFlagBits handle_type,
                                       std::string* error) {
#ifdef _WIN32
    if (!vk.vkGetMemoryWin32HandleKHR) {
        if (error) *error = "vkGetMemoryWin32HandleKHR is unavailable on this Vulkan device.";
        return {};
    }
    VkMemoryGetWin32HandleInfoKHR info{VK_STRUCTURE_TYPE_MEMORY_GET_WIN32_HANDLE_INFO_KHR};
    info.memory = memory;
    info.handleType = handle_type;
    HANDLE handle = nullptr;
    const VkResult r = vk.vkGetMemoryWin32HandleKHR(device, &info, &handle);
    if (r != VK_SUCCESS) {
        if (error) {
            *error = "vkGetMemoryWin32HandleKHR failed with VkResult " + std::to_string(r) + ".";
        }
        return {};
    }
    if (handle == nullptr || handle == INVALID_HANDLE_VALUE) {
        if (error) {
            *error = "vkGetMemoryWin32HandleKHR returned a null or invalid Win32 handle.";
        }
        return {};
    }
    return Win32Handle(handle);
#else
    (void)vk; (void)device; (void)memory; (void)handle_type;
    if (error) *error = "Win32 memory export is only supported on Windows.";
    return {};
#endif
}

Win32Handle export_semaphore_win32_handle(const VolkDeviceTable& vk, VkDevice device,
                                          VkSemaphore semaphore,
                                          VkExternalSemaphoreHandleTypeFlagBits handle_type,
                                          std::string* error) {
#ifdef _WIN32
    if (!vk.vkGetSemaphoreWin32HandleKHR) {
        if (error) *error = "vkGetSemaphoreWin32HandleKHR is unavailable on this Vulkan device.";
        return {};
    }
    VkSemaphoreGetWin32HandleInfoKHR info{VK_STRUCTURE_TYPE_SEMAPHORE_GET_WIN32_HANDLE_INFO_KHR};
    info.semaphore = semaphore;
    info.handleType = handle_type;
    HANDLE handle = nullptr;
    const VkResult r = vk.vkGetSemaphoreWin32HandleKHR(device, &info, &handle);
    if (r != VK_SUCCESS) {
        if (error) {
            *error = "vkGetSemaphoreWin32HandleKHR failed with VkResult " + std::to_string(r) + ".";
        }
        return {};
    }
    if (handle == nullptr || handle == INVALID_HANDLE_VALUE) {
        if (error) {
            *error = "vkGetSemaphoreWin32HandleKHR returned a null or invalid Win32 handle.";
        }
        return {};
    }
    return Win32Handle(handle);
#else
    (void)vk; (void)device; (void)semaphore; (void)handle_type;
    if (error) *error = "Win32 semaphore export is only supported on Windows.";
    return {};
#endif
}

bool create_win32_surface(VkInstance instance, void* hwnd, VkSurfaceKHR* out_surface,
                          std::string* error) {
    if (out_surface) *out_surface = VK_NULL_HANDLE;
#ifdef _WIN32
    if (instance == VK_NULL_HANDLE || hwnd == nullptr || out_surface == nullptr) {
        if (error) *error = "Invalid arguments to create_win32_surface.";
        return false;
    }
    if (!vkGetInstanceProcAddr) {
        if (error) *error = "vkGetInstanceProcAddr is unavailable.";
        return false;
    }
    auto create_fn = reinterpret_cast<PFN_vkCreateWin32SurfaceKHR>(
        vkGetInstanceProcAddr(instance, "vkCreateWin32SurfaceKHR"));
    if (!create_fn) {
        if (error) *error = "vkCreateWin32SurfaceKHR is unavailable on this Vulkan instance.";
        return false;
    }
    VkWin32SurfaceCreateInfoKHR sci{VK_STRUCTURE_TYPE_WIN32_SURFACE_CREATE_INFO_KHR};
    sci.hinstance = GetModuleHandleW(nullptr);
    sci.hwnd = static_cast<HWND>(hwnd);
    const VkResult r = create_fn(instance, &sci, nullptr, out_surface);
    if (r != VK_SUCCESS) {
        if (error) {
            *error = "vkCreateWin32SurfaceKHR failed with VkResult " + std::to_string(r) + ".";
        }
        return false;
    }
    return true;
#else
    (void)instance; (void)hwnd;
    if (error) *error = "Win32 surface creation is only supported on Windows.";
    return false;
#endif
}

bool physical_device_win32_presentation_support(VkInstance instance,
                                                VkPhysicalDevice physical,
                                                uint32_t queue_family_index) noexcept {
#ifdef _WIN32
    if (instance == VK_NULL_HANDLE || physical == VK_NULL_HANDLE || !vkGetInstanceProcAddr) {
        return false;
    }
    auto support_fn = reinterpret_cast<PFN_vkGetPhysicalDeviceWin32PresentationSupportKHR>(
        vkGetInstanceProcAddr(instance, "vkGetPhysicalDeviceWin32PresentationSupportKHR"));
    if (!support_fn) return false;
    return support_fn(physical, queue_family_index) == VK_TRUE;
#else
    (void)instance; (void)physical; (void)queue_family_index;
    return false;
#endif
}

}  // namespace caliper_gfx
