#pragma once
// Minimal CUDA *driver API* surface, loaded from nvcuda.dll / libcuda.so at
// runtime (the host links no ML framework and no CUDA
// toolkit — the driver library ships with the GPU driver itself, so this adds
// zero build- or run-time dependencies on machines without NVIDIA hardware).
//
// Consumers: device_query_cuda.cpp (detection) and vulkan_renderer.cpp
// (external-memory import + the one in-VRAM copy of the zero-copy path).
//
// The typedefs below mirror cuda.h's stable driver ABI (v1 structs, _v2 entry
// points where those are the current exported symbols). Only what we use.

#include <cstddef>
#include <cstdint>
#if defined(__linux__) && !defined(__EMSCRIPTEN__)
#include <dlfcn.h>
#endif

namespace caliper_host {
namespace cudadrv {

using CUresult   = int;            // CUDA_SUCCESS == 0
using CUdevice   = int;
using CUdeviceptr = unsigned long long;
using CUcontext  = void*;
using CUstream   = void*;          // NULL = the legacy default stream
using CUexternalMemory = void*;
using CUexternalSemaphore = void*;

constexpr CUresult CUDA_SUCCESS = 0;

// Context-free device query. The two pageable attributes describe ATS
// access. Only the integrated attribute describes the physical memory pool.
struct DeviceProbe {
    bool found = false;
    bool ats_access = false;
    bool shared_physical_memory = false;
    std::size_t total_bytes = 0;
    char name[256] = {};
};

// Independent of the renderer interop table. These signatures use the Linux ABI.
struct DeviceQueryApi {
    CUresult (*get)(CUdevice*, int) = nullptr;
    CUresult (*attribute)(int*, int, CUdevice) = nullptr;
    CUresult (*total)(std::size_t*, CUdevice) = nullptr;
    CUresult (*name)(char*, int, CUdevice) = nullptr;
};

inline DeviceProbe query_device(int ordinal, const DeviceQueryApi& cu) {
    DeviceProbe probe;
    CUdevice device = 0;
    if (ordinal < 0 || !cu.get || cu.get(&device, ordinal) != CUDA_SUCCESS) return probe;
    probe.found = true;

    // CUdevice_attribute values from cuda.h.
    constexpr int integrated = 18;
    constexpr int pageable_memory_access = 88;
    constexpr int uses_host_page_tables = 100;
    auto has_attribute = [&](int attribute) {
        int value = 0;
        return cu.attribute && cu.attribute(&value, attribute, device) == CUDA_SUCCESS &&
               value == 1;
    };
    probe.ats_access = has_attribute(pageable_memory_access) && has_attribute(uses_host_page_tables);
    probe.shared_physical_memory = has_attribute(integrated);

    std::size_t total = 0;
    if (cu.total && cu.total(&total, device) == CUDA_SUCCESS) probe.total_bytes = total;
    if (cu.name && cu.name(probe.name, sizeof(probe.name), device) != CUDA_SUCCESS) {
        probe.name[0] = '\0';
    }
    return probe;
}

#if defined(__linux__) && !defined(__EMSCRIPTEN__)
inline DeviceProbe query_device(int ordinal) {
    static const DeviceQueryApi cu = [] {
        void* driver = dlopen("libcuda.so.1", RTLD_LAZY | RTLD_LOCAL);
        if (!driver) return DeviceQueryApi{};
        using InitFn = CUresult (*)(unsigned int);
        const auto init = reinterpret_cast<InitFn>(dlsym(driver, "cuInit"));
        const auto get = reinterpret_cast<decltype(DeviceQueryApi::get)>(dlsym(driver, "cuDeviceGet"));
        if (!init || !get || init(0) != CUDA_SUCCESS) {
            dlclose(driver);
            return DeviceQueryApi{};
        }
        return DeviceQueryApi{
            get,
            reinterpret_cast<decltype(DeviceQueryApi::attribute)>(dlsym(driver, "cuDeviceGetAttribute")),
            reinterpret_cast<decltype(DeviceQueryApi::total)>(dlsym(driver, "cuDeviceTotalMem_v2")),
            reinterpret_cast<decltype(DeviceQueryApi::name)>(dlsym(driver, "cuDeviceGetName")),
        };
    }();
    return query_device(ordinal, cu);
}

inline const DeviceProbe& default_device_probe() {
    static const DeviceProbe probe = query_device(0);
    return probe;
}
#endif

struct CUuuid {
    char bytes[16];
};

// CUexternalMemoryHandleType (cuda.h): opaque POSIX FD == 1, opaque Win32 NT handle == 2.
constexpr unsigned kExtMemHandleTypeOpaqueFd = 1;
constexpr unsigned kExtMemHandleTypeOpaqueWin32 = 2;
// CUexternalSemaphoreHandleType (cuda.h): opaque POSIX FD == 1, opaque Win32 NT handle == 2,
// timeline opaque POSIX FD == 9, timeline opaque Win32 NT handle == 10 (V4 semaphore pipelining).
constexpr unsigned kExtSemHandleTypeOpaqueFd = 1;
constexpr unsigned kExtSemHandleTypeOpaqueWin32 = 2;
constexpr unsigned kExtSemHandleTypeTimelineOpaqueFd = 9;
constexpr unsigned kExtSemHandleTypeTimelineOpaqueWin32 = 10;
// CU_MEMHOSTREGISTER_DEVICEMAP (cuda.h): map registered host memory into the CUDA address space.
constexpr unsigned kMemHostRegisterDeviceMap = 0x02;

// CUDA_EXTERNAL_MEMORY_HANDLE_DESC (v1 layout, cuda.h).
struct ExternalMemoryHandleDesc {
    unsigned int type;                 // CUexternalMemoryHandleType
    union {
        int fd;
        struct {
            void*       handle;        // NT HANDLE from vkGetMemoryWin32HandleKHR
            const void* name;
        } win32;
        const void* nvSciBufObject;
    } handle;
    unsigned long long size;           // byte size of the allocation
    unsigned int flags;
    unsigned int reserved[16];
};

// CUDA_EXTERNAL_MEMORY_BUFFER_DESC (v1 layout, cuda.h).
struct ExternalMemoryBufferDesc {
    unsigned long long offset;
    unsigned long long size;
    unsigned int flags;
    unsigned int reserved[16];
};

// CUDA_EXTERNAL_SEMAPHORE_HANDLE_DESC (v1 layout, cuda.h).
struct ExternalSemaphoreHandleDesc {
    unsigned int type;                 // CUexternalSemaphoreHandleType
    union {
        int fd;
        struct {
            void*       handle;        // NT HANDLE from vkGetSemaphoreWin32HandleKHR
            const void* name;
        } win32;
        const void* nvSciSyncObj;
    } handle;
    unsigned int flags;
    unsigned int reserved[16];
};

// CUDA_EXTERNAL_SEMAPHORE_SIGNAL_PARAMS (v1 layout, cuda.h). For a timeline
// semaphore, params.fence.value is the value to signal.
struct ExternalSemaphoreSignalParams {
    struct {
        struct { unsigned long long value; } fence;
        union { void* fence; unsigned long long reserved; } nvSciSync;
        struct { unsigned long long key; } keyedMutex;
        unsigned int reserved[12];
    } params;
    unsigned int flags;
    unsigned int reserved[16];
};

// Loaded function table. All pointers null until load() succeeds.
struct Api {
    CUresult (*cuInit)(unsigned int flags);
    CUresult (*cuDeviceGetCount)(int* count);
    CUresult (*cuDeviceGetName)(char* name, int len, CUdevice dev);
    CUresult (*cuDeviceGetUuid)(CUuuid* uuid, CUdevice dev);
    CUresult (*cuDeviceTotalMem)(std::size_t* bytes, CUdevice dev);        // _v2
    CUresult (*cuMemGetInfo)(std::size_t* free, std::size_t* total);            // _v2
    CUresult (*cuDevicePrimaryCtxRetain)(CUcontext* ctx, CUdevice dev);
    CUresult (*cuDevicePrimaryCtxRelease)(CUdevice dev);              // _v2
    CUresult (*cuCtxSetCurrent)(CUcontext ctx);
    CUresult (*cuCtxSynchronize)();
    CUresult (*cuMemcpyDtoD)(CUdeviceptr dst, CUdeviceptr src, std::size_t bytes); // _v2
    // Owning allocation's [base, base+size) for a device pointer — lets the
    // renderer bound a tensor's byte extent against real memory before the
    // copy (finding-#1 parity with Metal's src.length check).
    CUresult (*cuMemGetAddressRange)(CUdeviceptr* base, std::size_t* size,
                                     CUdeviceptr dptr);                       // _v2
    // Plain device alloc / host->device copy / free. Used only by the renderer's
    // hardware self-test (CALIPER_VULKAN_SELFTEST) to stage a known source
    // tensor; the production interop path never allocates device memory itself.
    CUresult (*cuMemAlloc)(CUdeviceptr* dptr, std::size_t bytes);                  // _v2
    CUresult (*cuMemcpyHtoD)(CUdeviceptr dst, const void* src, std::size_t bytes); // _v2
    CUresult (*cuMemFree)(CUdeviceptr dptr);                                  // _v2
    CUresult (*cuImportExternalMemory)(CUexternalMemory* out,
                                       const ExternalMemoryHandleDesc* desc);
    CUresult (*cuExternalMemoryGetMappedBuffer)(CUdeviceptr* out,
                                                CUexternalMemory mem,
                                                const ExternalMemoryBufferDesc* desc);
    CUresult (*cuDestroyExternalMemory)(CUexternalMemory mem);
    // V4 semaphore pipelining: stream-ordered copy + GPU-side signal so the
    // handoff needs no CPU synchronize (vulkan_renderer.cpp).
    CUresult (*cuMemcpyDtoDAsync)(CUdeviceptr dst, CUdeviceptr src,
                                  std::size_t bytes, CUstream stream);             // _v2
    CUresult (*cuImportExternalSemaphore)(CUexternalSemaphore* out,
                                          const ExternalSemaphoreHandleDesc* desc);
    CUresult (*cuSignalExternalSemaphoresAsync)(
        const CUexternalSemaphore* sems, const ExternalSemaphoreSignalParams* params,
        unsigned int count, CUstream stream);
    CUresult (*cuDestroyExternalSemaphore)(CUexternalSemaphore sem);
    CUresult (*cuGetErrorName)(CUresult err, const char** str);
    // Optional on Linux; present on Windows WDDM for adapter LUID verification.
    CUresult (*cuDeviceGetLuid)(char* luid, unsigned int* deviceNodeMask, CUdevice dev) = nullptr;
    bool ok = false;
};

// Loads the driver library and resolves the table on first call; cached for
// the process lifetime. Returns nullptr when no NVIDIA driver is installed —
// callers treat that as "no CUDA device", never an error.
const Api* api();

// ---------------------------------------------------------------------------
// OPTIONAL VMM surface (bridge v1.2 tests): the cuMem* virtual-memory APIs
// (CUDA 10.2+) used to build instrument-shaped exportable allocations. A SEPARATE
// table so the core Api above keeps its all-or-nothing rule on older drivers:
// vmm_api() returns nullptr when the driver lacks ANY of these nine symbols
// (or api() itself failed), and callers skip — never an error.
// Struct layouts mirror cuda.h's stable v1 ABI, field-for-field identical to
// the instrument-side transcriptions in sdk/.../adapters/exportable_pool.hpp
// (which the host must not include).
// ---------------------------------------------------------------------------

using CUmemGenericAllocationHandle = unsigned long long;

// CUmemAllocationType / CUmemAllocationHandleType / CUmemLocationType /
// CUmemAllocationGranularity_flags / CUmemAccess_flags values (cuda.h).
constexpr unsigned kMemAllocationTypePinned      = 1;  // CU_MEM_ALLOCATION_TYPE_PINNED
constexpr unsigned kMemHandleTypePosixFd         = 1;  // CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR
constexpr unsigned kMemHandleTypeWin32           = 2;  // CU_MEM_HANDLE_TYPE_WIN32
constexpr unsigned kMemLocationTypeDevice        = 1;  // CU_MEM_LOCATION_TYPE_DEVICE
constexpr unsigned kMemAllocGranularityMinimum   = 0;  // CU_MEM_ALLOC_GRANULARITY_MINIMUM
constexpr unsigned kMemAccessFlagsProtReadWrite  = 3;  // CU_MEM_ACCESS_FLAGS_PROT_READWRITE

// CUmemLocation (cuda.h).
struct MemLocation {
    unsigned int type;                 // CUmemLocationType
    int          id;
};
// CUmemAllocationProp (cuda.h, v1 layout). win32HandleMetaData must be a valid
// LPSECURITYATTRIBUTES when requestedHandleTypes is WIN32 (hardware-verified:
// null is CUDA_ERROR_INVALID_VALUE on 596.47).
struct MemAllocationProp {
    unsigned int type;                 // CUmemAllocationType
    unsigned int requestedHandleTypes; // CUmemAllocationHandleType
    MemLocation  location;
    void*        win32HandleMetaData;
    struct {
        unsigned char  compressionType;
        unsigned char  gpuDirectRDMACapable;
        unsigned short usage;
        unsigned char  reserved[4];
    } allocFlags;
};
// CUmemAccessDesc (cuda.h).
struct MemAccessDesc {
    MemLocation  location;
    unsigned int flags;                // CUmemAccess_flags
};

// The nine VMM entry points (none have _v2 exports). All null until load.
struct VmmApi {
    CUresult (*cuMemGetAllocationGranularity)(std::size_t* granularity,
                                              const MemAllocationProp* prop,
                                              unsigned int option);
    CUresult (*cuMemCreate)(CUmemGenericAllocationHandle* handle, std::size_t size,
                            const MemAllocationProp* prop, unsigned long long flags);
    CUresult (*cuMemAddressReserve)(CUdeviceptr* ptr, std::size_t size, std::size_t alignment,
                                    CUdeviceptr addr, unsigned long long flags);
    CUresult (*cuMemMap)(CUdeviceptr ptr, std::size_t size, std::size_t offset,
                         CUmemGenericAllocationHandle handle, unsigned long long flags);
    CUresult (*cuMemSetAccess)(CUdeviceptr ptr, std::size_t size,
                               const MemAccessDesc* desc, std::size_t count);
    CUresult (*cuMemExportToShareableHandle)(void* shareableHandle,
                                             CUmemGenericAllocationHandle handle,
                                             unsigned int handleType,
                                             unsigned long long flags);
    CUresult (*cuMemUnmap)(CUdeviceptr ptr, std::size_t size);
    CUresult (*cuMemRelease)(CUmemGenericAllocationHandle handle);
    CUresult (*cuMemAddressFree)(CUdeviceptr ptr, std::size_t size);
};

// Resolves the optional table on first call; cached. nullptr when the driver
// is absent, the core api() load failed, or ANY symbol is missing.
const VmmApi* vmm_api();

// ---------------------------------------------------------------------------
// OPTIONAL direct-image surface (docs/development/vulkan-and-cuda.md): what the
// renderer needs to launch a kernel that writes a VkImage. A SEPARATE table for
// the same reason as vmm_api(): a hole here costs only the direct path, and the
// renderer stays on its buffer path. Layouts mirror cuda.h's v1 ABI.
// ---------------------------------------------------------------------------

using CUmodule         = void*;
using CUfunction       = void*;
using CUarray          = void*;
using CUmipmappedArray = void*;
using CUsurfObject     = unsigned long long;

constexpr unsigned kExtMemDedicated        = 0x1;   // CUDA_EXTERNAL_MEMORY_DEDICATED
constexpr unsigned kArrayFormatUnsignedInt8 = 0x01; // CU_AD_FORMAT_UNSIGNED_INT8
constexpr unsigned kArray3dSurfaceLdst     = 0x02;  // CUDA_ARRAY3D_SURFACE_LDST
constexpr unsigned kResourceTypeArray      = 0x00;  // CU_RESOURCE_TYPE_ARRAY

// CUDA_ARRAY3D_DESCRIPTOR (cuda.h).
struct Array3dDescriptor {
    std::size_t       Width;
    std::size_t       Height;
    std::size_t       Depth;
    unsigned int Format;               // CUarray_format
    unsigned int NumChannels;
    unsigned int Flags;
};
// CUDA_EXTERNAL_MEMORY_MIPMAPPED_ARRAY_DESC (v1 layout, cuda.h).
struct ExternalMemoryMipmappedArrayDesc {
    unsigned long long offset;
    Array3dDescriptor  arrayDesc;
    unsigned int       numLevels;
    unsigned int       reserved[16];
};
// CUDA_RESOURCE_DESC (cuda.h): only the array arm is used here.
struct ResourceDesc {
    unsigned int resType;              // CUresourcetype
    union {
        struct { CUarray hArray; } array;
        struct { int reserved[32]; } reserved;
    } res;
    unsigned int flags;
};
// CUDA_EXTERNAL_SEMAPHORE_WAIT_PARAMS (v1 layout, cuda.h). For a timeline
// semaphore, params.fence.value is the value to wait for.
struct ExternalSemaphoreWaitParams {
    struct {
        struct { unsigned long long value; } fence;
        union { void* fence; unsigned long long reserved; } nvSciSync;
        struct { unsigned long long key; unsigned int timeoutMs; } keyedMutex;
        unsigned int reserved[10];
    } params;
    unsigned int flags;
    unsigned int reserved[16];
};

struct DirectApi {
    CUresult (*cuModuleLoadData)(CUmodule* mod, const void* image);
    CUresult (*cuModuleUnload)(CUmodule mod);
    CUresult (*cuModuleGetFunction)(CUfunction* fn, CUmodule mod, const char* name);
    CUresult (*cuLaunchKernel)(CUfunction f, unsigned int gx, unsigned int gy,
                               unsigned int gz, unsigned int bx, unsigned int by,
                               unsigned int bz, unsigned int shared_bytes,
                               CUstream stream, void** params, void** extra);
    CUresult (*cuExternalMemoryGetMappedMipmappedArray)(
        CUmipmappedArray* out, CUexternalMemory mem,
        const ExternalMemoryMipmappedArrayDesc* desc);
    CUresult (*cuMipmappedArrayGetLevel)(CUarray* out, CUmipmappedArray mip,
                                         unsigned int level);
    CUresult (*cuMipmappedArrayDestroy)(CUmipmappedArray mip);
    CUresult (*cuSurfObjectCreate)(CUsurfObject* out, const ResourceDesc* desc);
    CUresult (*cuSurfObjectDestroy)(CUsurfObject surf);
    CUresult (*cuWaitExternalSemaphoresAsync)(
        const CUexternalSemaphore* sems, const ExternalSemaphoreWaitParams* params,
        unsigned int count, CUstream stream);
};

// Resolves the optional table on first call; cached. nullptr when the driver
// is absent, the core api() load failed, or ANY symbol is missing.
const DirectApi* direct_api();

// ---------------------------------------------------------------------------
// Headless host and producer surface (src/host/producer): unified CUDA driver
// table shared by cuda_storage.cpp, cuda_pool.cpp, and producer tests on both
// Linux and Windows without GLFW, ImGui, or desktop dependencies.
// ---------------------------------------------------------------------------

struct HostApi {
    bool ok = false;
    CUresult (*cuInit)(unsigned int flags) = nullptr;
    CUresult (*cuDeviceGet)(CUdevice* dev, int ordinal) = nullptr;
    CUresult (*cuDeviceGetCount)(int* count) = nullptr;
    CUresult (*cuDeviceGetAttribute)(int* value, int attrib, CUdevice dev) = nullptr;
    CUresult (*cuDeviceGetUuid)(CUuuid* uuid, CUdevice dev) = nullptr;
    // Optional on Linux; present on Windows WDDM for adapter LUID verification.
    CUresult (*cuDeviceGetLuid)(char* luid, unsigned int* deviceNodeMask, CUdevice dev) = nullptr;
    CUresult (*cuDevicePrimaryCtxRetain)(CUcontext* ctx, CUdevice dev) = nullptr;
    CUresult (*cuDevicePrimaryCtxRelease)(CUdevice dev) = nullptr;
    CUresult (*cuCtxGetCurrent)(CUcontext* ctx) = nullptr;
    CUresult (*cuCtxSetCurrent)(CUcontext ctx) = nullptr;
    CUresult (*cuCtxPushCurrent)(CUcontext ctx) = nullptr;
    CUresult (*cuCtxPopCurrent)(CUcontext* ctx) = nullptr;
    CUresult (*cuCtxSynchronize)() = nullptr;
    CUresult (*cuMemHostRegister)(void* ptr, std::size_t bytes, unsigned int flags) = nullptr;
    CUresult (*cuMemHostUnregister)(void* ptr) = nullptr;
    CUresult (*cuMemHostGetDevicePointer)(CUdeviceptr* dptr, void* ptr, unsigned int flags) = nullptr;
    CUresult (*cuMemGetAddressRange)(CUdeviceptr* base, std::size_t* size, CUdeviceptr dptr) = nullptr;
    CUresult (*cuMemAlloc)(CUdeviceptr* dptr, std::size_t bytes) = nullptr;
    CUresult (*cuMemFree)(CUdeviceptr dptr) = nullptr;
    CUresult (*cuMemcpyHtoD)(CUdeviceptr dst, const void* src, std::size_t bytes) = nullptr;
    CUresult (*cuMemcpyDtoH)(void* dst, CUdeviceptr src, std::size_t bytes) = nullptr;
    CUresult (*cuMemcpyDtoD)(CUdeviceptr dst, CUdeviceptr src, std::size_t bytes) = nullptr;
    CUresult (*cuMemcpyDtoDAsync)(CUdeviceptr dst, CUdeviceptr src,
                                  std::size_t bytes, CUstream stream) = nullptr;
    CUresult (*cuImportExternalMemory)(CUexternalMemory* out,
                                       const ExternalMemoryHandleDesc* desc) = nullptr;
    CUresult (*cuExternalMemoryGetMappedBuffer)(CUdeviceptr* out,
                                                CUexternalMemory mem,
                                                const ExternalMemoryBufferDesc* desc) = nullptr;
    CUresult (*cuDestroyExternalMemory)(CUexternalMemory mem) = nullptr;
    CUresult (*cuImportExternalSemaphore)(CUexternalSemaphore* out,
                                          const ExternalSemaphoreHandleDesc* desc) = nullptr;
    CUresult (*cuSignalExternalSemaphoresAsync)(
        const CUexternalSemaphore* sems, const ExternalSemaphoreSignalParams* params,
        unsigned int count, CUstream stream) = nullptr;
    CUresult (*cuWaitExternalSemaphoresAsync)(
        const CUexternalSemaphore* sems, const ExternalSemaphoreWaitParams* params,
        unsigned int count, CUstream stream) = nullptr;
    CUresult (*cuDestroyExternalSemaphore)(CUexternalSemaphore sem) = nullptr;
    CUresult (*cuGetErrorName)(CUresult err, const char** str) = nullptr;
};

// Resolves and initializes the host/producer CUDA driver table. Returns an empty
// HostApi (ok == false) when the driver is absent, any required symbol is missing,
// or cuInit(0) fails.
HostApi load_host();

// Cached process-lifetime HostApi reference. The underlying driver library stays
// loaded so cached function pointers stay valid through late capsule teardown.
const HostApi& host_api();

}  // namespace cudadrv
}  // namespace caliper_host
