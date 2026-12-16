// Win32 NT handle RAII and Vulkan Win32 extension helpers.
// Keeps <windows.h> and VK_USE_PLATFORM_WIN32_KHR confined to vulkan_win32.cpp
// so callers can include this header before or after <volk.h> without macro
// pollution or Win32 type collisions.
#pragma once

#ifndef VK_NO_PROTOTYPES
#define VK_NO_PROTOTYPES
#endif
#include <vulkan/vulkan_core.h>

#include <cstddef>
#include <cstdint>
#include <string>

struct VolkDeviceTable;

namespace caliper_gfx {

// Closes a Win32 NT handle. No-op on nullptr, INVALID_HANDLE_VALUE, or non-Win32.
void close_win32_handle(void* handle) noexcept;

// Move-only owner for a Win32 NT HANDLE. Win32 imports into Vulkan or CUDA do
// not transfer handle ownership, so every exported or duplicated handle stays
// owned by its caller until this guard closes it.
class Win32Handle {
public:
    Win32Handle() noexcept = default;
    explicit Win32Handle(void* handle) noexcept : handle_(normalize(handle)) {}
    Win32Handle(const Win32Handle&) = delete;
    Win32Handle& operator=(const Win32Handle&) = delete;
    Win32Handle(Win32Handle&& other) noexcept : handle_(other.release()) {}
    Win32Handle& operator=(Win32Handle&& other) noexcept {
        if (this != &other) reset(other.release());
        return *this;
    }
    ~Win32Handle() {
        close_win32_handle(handle_);
        handle_ = nullptr;
    }

    void* get() const noexcept { return handle_; }
    bool valid() const noexcept { return handle_ != nullptr; }
    explicit operator bool() const noexcept { return valid(); }

    void* release() noexcept {
        void* out = handle_;
        handle_ = nullptr;
        return out;
    }

    void reset(void* handle = nullptr) noexcept {
        void* normalized = normalize(handle);
        if (handle_ != normalized) {
            close_win32_handle(handle_);
            handle_ = normalized;
        }
    }

private:
    static void* normalize(void* handle) noexcept {
        if (handle == reinterpret_cast<void*>(static_cast<std::intptr_t>(-1))) return nullptr;
        return handle;
    }

    void* handle_ = nullptr;
};

// Duplicates a Win32 NT handle within the current process with DUPLICATE_SAME_ACCESS.
Win32Handle duplicate_win32_handle(void* source_handle, std::string* error = nullptr);

// Returns the current module HINSTANCE (GetModuleHandleW(nullptr)) as void*.
void* current_module_handle() noexcept;

// Queries GetProcessHandleCount for the current process.
bool process_handle_count(uint32_t* out_count) noexcept;

// Returns SYSTEM_INFO::dwAllocationGranularity (64 KiB on Windows), or 0 on non-Win32.
uint64_t win32_allocation_granularity() noexcept;

// Allocates zero-initialized read/write virtual pages via VirtualAlloc.
void* win32_virtual_alloc(std::size_t bytes) noexcept;

// Releases an allocation returned by win32_virtual_alloc via VirtualFree. No-op on nullptr.
void win32_virtual_free(void* address) noexcept;

// Exports a Vulkan memory object as an owned Win32 NT handle via vkGetMemoryWin32HandleKHR.
Win32Handle export_memory_win32_handle(const VolkDeviceTable& vk, VkDevice device,
                                       VkDeviceMemory memory,
                                       VkExternalMemoryHandleTypeFlagBits handle_type,
                                       std::string* error = nullptr);

// Exports a Vulkan semaphore as an owned Win32 NT handle via vkGetSemaphoreWin32HandleKHR.
Win32Handle export_semaphore_win32_handle(const VolkDeviceTable& vk, VkDevice device,
                                          VkSemaphore semaphore,
                                          VkExternalSemaphoreHandleTypeFlagBits handle_type,
                                          std::string* error = nullptr);

// Creates a Win32 VkSurfaceKHR for the given HWND using the current module HINSTANCE.
bool create_win32_surface(VkInstance instance, void* hwnd, VkSurfaceKHR* out_surface,
                          std::string* error = nullptr);

// Queries vkGetPhysicalDeviceWin32PresentationSupportKHR for the given queue family.
bool physical_device_win32_presentation_support(VkInstance instance,
                                                VkPhysicalDevice physical,
                                                uint32_t queue_family_index) noexcept;

}  // namespace caliper_gfx
