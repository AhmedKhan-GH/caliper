// Runtime loader for the CUDA driver API (see cuda_driver.h for why the host
// loads nvcuda.dll / libcuda.so.1 instead of linking the CUDA toolkit).
#include "renderer/cuda_driver.h"

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#ifndef LOAD_LIBRARY_SEARCH_SYSTEM32
#define LOAD_LIBRARY_SEARCH_SYSTEM32 0x00000800
#endif
#elif defined(__linux__)
#include <dlfcn.h>
#endif

namespace caliper_host {
namespace cudadrv {
namespace {

void* lib_open() {
#ifdef _WIN32
    return reinterpret_cast<void*>(
        LoadLibraryExW(L"nvcuda.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32));
#elif defined(__linux__)
    return dlopen("libcuda.so.1", RTLD_NOW | RTLD_LOCAL);
#else
    return nullptr;
#endif
}

// Opened once and kept resident for the process lifetime so every table reuses
// the same module handle and cached pointers stay valid through late capsule teardown.
void* shared_lib() {
    static void* const lib = lib_open();
    return lib;
}

void* lib_sym(void* lib, const char* name) {
#ifdef _WIN32
    return reinterpret_cast<void*>(GetProcAddress(static_cast<HMODULE>(lib), name));
#elif defined(__linux__)
    return dlsym(lib, name);
#else
    (void)lib;
    (void)name;
    return nullptr;
#endif
}

template <typename Fn>
bool resolve(void* lib, Fn& slot, const char* primary, const char* fallback = nullptr) {
    void* sym = lib_sym(lib, primary);
    if (!sym && fallback) sym = lib_sym(lib, fallback);
    if (!sym) return false;
    slot = reinterpret_cast<Fn>(sym);
    return true;
}

// Resolves the core renderer table once. Any missing required symbol fails the
// whole load; cuDeviceGetLuid is optional so Linux drivers without WDDM succeed.
const Api* load() {
    void* lib = shared_lib();
    if (!lib) return nullptr;

    static Api a{};
    if (!resolve(lib, a.cuInit,                          "cuInit") ||
        !resolve(lib, a.cuDeviceGetCount,                "cuDeviceGetCount") ||
        !resolve(lib, a.cuDeviceGetName,                 "cuDeviceGetName") ||
        !resolve(lib, a.cuDeviceGetUuid,                 "cuDeviceGetUuid_v2", "cuDeviceGetUuid") ||
        !resolve(lib, a.cuDeviceTotalMem,                "cuDeviceTotalMem_v2", "cuDeviceTotalMem") ||
        !resolve(lib, a.cuMemGetInfo,                    "cuMemGetInfo_v2", "cuMemGetInfo") ||
        !resolve(lib, a.cuDevicePrimaryCtxRetain,        "cuDevicePrimaryCtxRetain") ||
        !resolve(lib, a.cuDevicePrimaryCtxRelease,       "cuDevicePrimaryCtxRelease_v2", "cuDevicePrimaryCtxRelease") ||
        !resolve(lib, a.cuCtxSetCurrent,                 "cuCtxSetCurrent") ||
        !resolve(lib, a.cuCtxSynchronize,                "cuCtxSynchronize") ||
        !resolve(lib, a.cuMemcpyDtoD,                    "cuMemcpyDtoD_v2", "cuMemcpyDtoD") ||
        !resolve(lib, a.cuMemGetAddressRange,            "cuMemGetAddressRange_v2", "cuMemGetAddressRange") ||
        !resolve(lib, a.cuMemAlloc,                      "cuMemAlloc_v2", "cuMemAlloc") ||
        !resolve(lib, a.cuMemcpyHtoD,                    "cuMemcpyHtoD_v2", "cuMemcpyHtoD") ||
        !resolve(lib, a.cuMemFree,                       "cuMemFree_v2", "cuMemFree") ||
        !resolve(lib, a.cuImportExternalMemory,          "cuImportExternalMemory") ||
        !resolve(lib, a.cuExternalMemoryGetMappedBuffer, "cuExternalMemoryGetMappedBuffer") ||
        !resolve(lib, a.cuDestroyExternalMemory,         "cuDestroyExternalMemory") ||
        !resolve(lib, a.cuMemcpyDtoDAsync,               "cuMemcpyDtoDAsync_v2", "cuMemcpyDtoDAsync") ||
        !resolve(lib, a.cuImportExternalSemaphore,       "cuImportExternalSemaphore") ||
        !resolve(lib, a.cuSignalExternalSemaphoresAsync, "cuSignalExternalSemaphoresAsync") ||
        !resolve(lib, a.cuDestroyExternalSemaphore,      "cuDestroyExternalSemaphore") ||
        !resolve(lib, a.cuGetErrorName,                  "cuGetErrorName")) {
        return nullptr;
    }
    resolve(lib, a.cuDeviceGetLuid, "cuDeviceGetLuid");
    if (a.cuInit(0) != CUDA_SUCCESS) return nullptr;
    a.ok = true;
    return &a;
}

// Optional VMM table (bridge v1.2). Separate from load() so a driver without
// these nine symbols still yields a full core Api; a hole here nulls ONLY the
// VMM surface. Requires api() to have succeeded (cuInit done) so callers can
// use the table immediately.
const VmmApi* load_vmm() {
    if (api() == nullptr) return nullptr;
    void* lib = shared_lib();
    if (!lib) return nullptr;

    static VmmApi v{};
    if (!resolve(lib, v.cuMemGetAllocationGranularity, "cuMemGetAllocationGranularity") ||
        !resolve(lib, v.cuMemCreate,                   "cuMemCreate") ||
        !resolve(lib, v.cuMemAddressReserve,           "cuMemAddressReserve") ||
        !resolve(lib, v.cuMemMap,                      "cuMemMap") ||
        !resolve(lib, v.cuMemSetAccess,                "cuMemSetAccess") ||
        !resolve(lib, v.cuMemExportToShareableHandle,  "cuMemExportToShareableHandle") ||
        !resolve(lib, v.cuMemUnmap,                    "cuMemUnmap") ||
        !resolve(lib, v.cuMemRelease,                  "cuMemRelease") ||
        !resolve(lib, v.cuMemAddressFree,              "cuMemAddressFree")) {
        return nullptr;
    }
    return &v;
}

// Optional direct-image table. Same shape as load_vmm().
const DirectApi* load_direct() {
    if (api() == nullptr) return nullptr;
    void* lib = shared_lib();
    if (!lib) return nullptr;

    static DirectApi d{};
    if (!resolve(lib, d.cuModuleLoadData,                        "cuModuleLoadData") ||
        !resolve(lib, d.cuModuleUnload,                          "cuModuleUnload") ||
        !resolve(lib, d.cuModuleGetFunction,                     "cuModuleGetFunction") ||
        !resolve(lib, d.cuLaunchKernel,                          "cuLaunchKernel") ||
        !resolve(lib, d.cuExternalMemoryGetMappedMipmappedArray, "cuExternalMemoryGetMappedMipmappedArray") ||
        !resolve(lib, d.cuMipmappedArrayGetLevel,                "cuMipmappedArrayGetLevel") ||
        !resolve(lib, d.cuMipmappedArrayDestroy,                 "cuMipmappedArrayDestroy") ||
        !resolve(lib, d.cuSurfObjectCreate,                      "cuSurfObjectCreate") ||
        !resolve(lib, d.cuSurfObjectDestroy,                     "cuSurfObjectDestroy") ||
        !resolve(lib, d.cuWaitExternalSemaphoresAsync,           "cuWaitExternalSemaphoresAsync")) {
        return nullptr;
    }
    return &d;
}

}  // namespace

const Api* api() {
    static const Api* a = load();   // magic-static: thread-safe, once
    return a;
}

const VmmApi* vmm_api() {
    static const VmmApi* v = load_vmm();
    return v;
}

const DirectApi* direct_api() {
    static const DirectApi* d = load_direct();
    return d;
}

HostApi load_host() {
    void* lib = shared_lib();
    if (!lib) return {};

    HostApi h{};
    if (!resolve(lib, h.cuInit,                          "cuInit") ||
        !resolve(lib, h.cuDeviceGet,                     "cuDeviceGet") ||
        !resolve(lib, h.cuDeviceGetCount,                "cuDeviceGetCount") ||
        !resolve(lib, h.cuDeviceGetAttribute,            "cuDeviceGetAttribute") ||
        !resolve(lib, h.cuDeviceGetUuid,                 "cuDeviceGetUuid_v2", "cuDeviceGetUuid") ||
        !resolve(lib, h.cuDevicePrimaryCtxRetain,        "cuDevicePrimaryCtxRetain") ||
        !resolve(lib, h.cuDevicePrimaryCtxRelease,       "cuDevicePrimaryCtxRelease_v2", "cuDevicePrimaryCtxRelease") ||
        !resolve(lib, h.cuCtxGetCurrent,                 "cuCtxGetCurrent") ||
        !resolve(lib, h.cuCtxSetCurrent,                 "cuCtxSetCurrent") ||
        !resolve(lib, h.cuCtxPushCurrent,                "cuCtxPushCurrent_v2", "cuCtxPushCurrent") ||
        !resolve(lib, h.cuCtxPopCurrent,                 "cuCtxPopCurrent_v2", "cuCtxPopCurrent") ||
        !resolve(lib, h.cuCtxSynchronize,                "cuCtxSynchronize") ||
        !resolve(lib, h.cuMemHostRegister,               "cuMemHostRegister_v2", "cuMemHostRegister") ||
        !resolve(lib, h.cuMemHostUnregister,             "cuMemHostUnregister") ||
        !resolve(lib, h.cuMemHostGetDevicePointer,       "cuMemHostGetDevicePointer_v2", "cuMemHostGetDevicePointer") ||
        !resolve(lib, h.cuMemGetAddressRange,            "cuMemGetAddressRange_v2", "cuMemGetAddressRange") ||
        !resolve(lib, h.cuMemAlloc,                      "cuMemAlloc_v2", "cuMemAlloc") ||
        !resolve(lib, h.cuMemFree,                       "cuMemFree_v2", "cuMemFree") ||
        !resolve(lib, h.cuMemcpyHtoD,                    "cuMemcpyHtoD_v2", "cuMemcpyHtoD") ||
        !resolve(lib, h.cuMemcpyDtoH,                    "cuMemcpyDtoH_v2", "cuMemcpyDtoH") ||
        !resolve(lib, h.cuMemcpyDtoD,                    "cuMemcpyDtoD_v2", "cuMemcpyDtoD") ||
        !resolve(lib, h.cuMemcpyDtoDAsync,               "cuMemcpyDtoDAsync_v2", "cuMemcpyDtoDAsync") ||
        !resolve(lib, h.cuImportExternalMemory,          "cuImportExternalMemory") ||
        !resolve(lib, h.cuExternalMemoryGetMappedBuffer, "cuExternalMemoryGetMappedBuffer") ||
        !resolve(lib, h.cuDestroyExternalMemory,         "cuDestroyExternalMemory") ||
        !resolve(lib, h.cuImportExternalSemaphore,       "cuImportExternalSemaphore") ||
        !resolve(lib, h.cuSignalExternalSemaphoresAsync, "cuSignalExternalSemaphoresAsync") ||
        !resolve(lib, h.cuWaitExternalSemaphoresAsync,   "cuWaitExternalSemaphoresAsync") ||
        !resolve(lib, h.cuDestroyExternalSemaphore,      "cuDestroyExternalSemaphore") ||
        !resolve(lib, h.cuGetErrorName,                  "cuGetErrorName")) {
        return {};
    }
    resolve(lib, h.cuDeviceGetLuid, "cuDeviceGetLuid");
    if (h.cuInit(0) != CUDA_SUCCESS) return {};
    h.ok = true;
    return h;
}

const HostApi& host_api() {
    static const HostApi h = load_host();
    return h;
}

}  // namespace cudadrv
}  // namespace caliper_host
