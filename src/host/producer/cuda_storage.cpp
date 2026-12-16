#include "producer/cuda_storage.h"
#include "renderer/cuda_driver.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <map>
#include <mutex>
#include <thread>
#include <utility>

#if defined(__linux__)
#include <unistd.h>
#elif defined(_WIN32)
#include "gfx/vulkan_win32.h"
#endif

namespace caliper_producer_cuda {
namespace {

bool fail(std::string* error, std::string message) {
    if (error) *error = std::move(message);
    return false;
}

bool add(uint64_t a, uint64_t b, uint64_t* out) {
    if (b > std::numeric_limits<uint64_t>::max() - a) return false;
    *out = a + b;
    return true;
}

bool multiply(uint64_t a, uint64_t b, uint64_t* out) {
    if (a && b > std::numeric_limits<uint64_t>::max() / a) return false;
    *out = a * b;
    return true;
}

bool power_of_two(uint64_t value) { return value && !(value & (value - 1)); }

void free_host_pages(void* address) noexcept {
#if defined(_WIN32)
    caliper_gfx::win32_virtual_free(address);
#else
    std::free(address);
#endif
}

uint32_t element_bytes(uint32_t dtype) {
    switch (dtype) {
        case CALIPER_PRODUCER_U8: return 1;
        case CALIPER_PRODUCER_F16:
        case CALIPER_PRODUCER_BF16:
        case CALIPER_PRODUCER_U16: return 2;
        case CALIPER_PRODUCER_F32:
        case CALIPER_PRODUCER_I32:
        case CALIPER_PRODUCER_U32: return 4;
        case CALIPER_PRODUCER_I64: return 8;
        default: return 0;
    }
}

namespace cu = caliper_host::cudadrv;

bool cuda_ok(const cu::HostApi& driver, cu::CUresult result, const char* operation, std::string* error) {
    if (result == cu::CUDA_SUCCESS) return true;
    const char* name = nullptr;
    driver.cuGetErrorName(result, &name);
    return fail(error, std::string(operation) + " failed with " +
                       (name ? name : std::to_string(result)) + ".");
}

class CurrentContext {
public:
    CurrentContext(const cu::HostApi& driver, cu::CUcontext context, std::string* error) : driver_(driver) {
        active_ = cuda_ok(driver_, driver_.cuCtxPushCurrent(context), "cuCtxPushCurrent", error);
    }
    ~CurrentContext() {
        if (active_) {
            cu::CUcontext previous = nullptr;
            driver_.cuCtxPopCurrent(&previous);
        }
    }
    explicit operator bool() const { return active_; }

private:
    const cu::HostApi& driver_;
    bool active_ = false;
};

}  // namespace

bool validate_cuda_view(const CudaAllocationInfo& allocation, const CudaTensorView& view,
                        uint64_t binding_alignment, CudaViewRange* range, std::string* error) {
    if (range) *range = {};
    if (!range || (bool(allocation.host_base) == bool(allocation.segment)) ||
        !allocation.cuda_base || !allocation.allocation_bytes ||
        !allocation.generation || allocation.device_ordinal < 0)
        return fail(error, "The CUDA allocation descriptor is invalid.");
    if (view.device_ordinal != allocation.device_ordinal)
        return fail(error, "The tensor uses another CUDA device.");
    if (view.generation && view.generation != allocation.generation)
        return fail(error, "The tensor allocation generation changed.");
    const uint32_t bytes = element_bytes(view.dtype);
    if (!bytes) return fail(error, "The tensor element type is unsupported.");
    if (view.shape.size() > CALIPER_PRODUCER_MAX_DIMS ||
        (!view.strides.empty() && view.strides.size() != view.shape.size()))
        return fail(error, "The tensor shape or strides are invalid.");
    uint64_t elements = 1;
    for (size_t axis = view.shape.size(); axis-- > 0;) {
        if (view.shape[axis] <= 0)
            return fail(error, "The tensor shape contains an empty or negative axis.");
        if (!view.strides.empty()) {
            if (view.strides[axis] < 0 ||
                (view.shape[axis] > 1 && uint64_t(view.strides[axis]) != elements))
                return fail(error, "The tensor is not contiguous.");
        }
        if (!multiply(elements, uint64_t(view.shape[axis]), &elements))
            return fail(error, "The tensor shape exceeds the address range.");
    }
    uint64_t logical_bytes = 0;
    if (!multiply(elements, bytes, &logical_bytes) || view.byte_size != logical_bytes)
        return fail(error, "The tensor byte size does not match its shape and element type.");
    uint64_t address = 0, allocation_end = 0, host_end = 0;
    if (!add(view.cuda_data, view.byte_offset, &address) ||
        !add(allocation.cuda_base, allocation.allocation_bytes, &allocation_end) ||
        (allocation.host_base &&
         !add(uint64_t(reinterpret_cast<uintptr_t>(allocation.host_base)), allocation.allocation_bytes, &host_end)) ||
        address < allocation.cuda_base || address >= allocation_end)
        return fail(error, "The tensor address is outside the owned allocation.");
    (void)host_end;
    const uint64_t offset = address - allocation.cuda_base;
    if (!power_of_two(binding_alignment))
        return fail(error, "The storage binding alignment is invalid.");
    const uint64_t required_alignment = std::max<uint64_t>(binding_alignment, std::max<uint32_t>(4, bytes));
    if (offset % required_alignment || address % bytes)
        return fail(error, "The tensor offset does not meet storage binding alignment.");
    uint64_t binding_bytes = logical_bytes;
    if (bytes < 4) {
        if (!add(logical_bytes, 3, &binding_bytes))
            return fail(error, "The packed tensor size exceeds the address range.");
        binding_bytes &= ~uint64_t(3);
    }
    if (binding_bytes > allocation.allocation_bytes - offset)
        return fail(error, "The tensor or its final packed word exceeds the owned allocation.");
    *range = {offset, logical_bytes, binding_bytes, elements};
    return true;
}

struct CudaStorage::Impl {
    const cu::HostApi* driver = nullptr;
    cu::CUdevice device = 0;
    cu::CUcontext context = nullptr;
    int ordinal = -1;
    std::array<uint8_t, 16> uuid{};
    bool unified_memory = false;
    std::array<uint8_t, 8> luid{};
    uint32_t node_mask = 0;
    bool luid_valid = false;
    std::thread::id thread = std::this_thread::get_id();
    struct AllocationRecord {
        std::weak_ptr<CudaAllocation> owner;
        uint64_t bytes = 0;
        uint64_t generation = 0;
    };
    std::map<uint64_t, AllocationRecord> allocations;
    uint64_t next_generation = 1;
    mutable std::mutex retired_mutex;
    CudaAllocation* retired = nullptr;
    uint64_t retired_bytes = 0;
    bool closed = false;
};

CudaAllocation::CudaAllocation(CudaAllocationInfo info, std::shared_ptr<CudaStorage> storage)
    : info_(std::move(info)), storage_(std::move(storage)) {}

CudaStorage::CudaStorage(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}

CudaStorage::~CudaStorage() {
    // A live or queued allocation retains this object. Only an empty owner reaches destruction.
    if (impl_->context) impl_->driver->cuDevicePrimaryCtxRelease(impl_->device);
}

std::shared_ptr<CudaStorage> CudaStorage::create(int device_ordinal, std::string* error) {
    if (device_ordinal < 0) {
        fail(error, "The CUDA device ordinal is invalid.");
        return {};
    }
    const cu::HostApi& driver = cu::host_api();
    if (!driver.ok) {
        fail(error, "The CUDA driver does not provide the required host memory functions.");
        return {};
    }
    auto impl = std::make_unique<Impl>();
    impl->driver = &driver;
    impl->ordinal = device_ordinal;
    if (!cuda_ok(driver, driver.cuDeviceGet(&impl->device, device_ordinal), "cuDeviceGet", error)) return {};
    // Require host-mapped unified virtual addressing and host registration on all platforms.
    // CU_DEVICE_ATTRIBUTE_{CAN_MAP_HOST_MEMORY=19, UNIFIED_ADDRESSING=41, HOST_REGISTER_SUPPORTED=99}.
    const int required_attributes[] = {19, 41, 99};
    for (const int attribute : required_attributes) {
        int value = 0;
        if (!cuda_ok(driver, driver.cuDeviceGetAttribute(&value, attribute, impl->device),
                     "cuDeviceGetAttribute", error)) return {};
        if (value != 1) {
            fail(error, "The CUDA device does not support the registered host memory contract.");
            return {};
        }
    }
    // Probe unified-memory flags separately; discrete WDDM GPUs return 0 for {18, 88, 100}.
    // CU_DEVICE_ATTRIBUTE_{INTEGRATED=18, PAGEABLE_MEMORY_ACCESS=88,
    //                      PAGEABLE_MEMORY_ACCESS_USES_HOST_PAGE_TABLES=100}.
    bool unified = true;
    const int unified_attributes[] = {18, 88, 100};
    for (const int attribute : unified_attributes) {
        int value = 0;
        if (driver.cuDeviceGetAttribute(&value, attribute, impl->device) != cu::CUDA_SUCCESS || value != 1) {
            unified = false;
        }
    }
    impl->unified_memory = unified;
    cu::CUuuid uuid{};
    if (!cuda_ok(driver, driver.cuDeviceGetUuid(&uuid, impl->device), "cuDeviceGetUuid", error)) return {};
    std::memcpy(impl->uuid.data(), uuid.bytes, impl->uuid.size());
    if (driver.cuDeviceGetLuid != nullptr) {
        char raw_luid[8] = {};
        unsigned int raw_node_mask = 0;
        const cu::CUresult luid_result = driver.cuDeviceGetLuid(raw_luid, &raw_node_mask, impl->device);
        if (luid_result == cu::CUDA_SUCCESS) {
            if (raw_node_mask == 0 || (raw_node_mask & (raw_node_mask - 1)) != 0) {
                fail(error, "The CUDA device reported a multi-node or empty WDDM node mask.");
                return {};
            }
            std::memcpy(impl->luid.data(), raw_luid, impl->luid.size());
            impl->node_mask = static_cast<uint32_t>(raw_node_mask);
            impl->luid_valid = true;
        } else {
#if defined(_WIN32)
            cuda_ok(driver, luid_result, "cuDeviceGetLuid", error);
            return {};
#endif
        }
    } else {
#if defined(_WIN32)
        fail(error, "The CUDA driver does not provide cuDeviceGetLuid on Windows.");
        return {};
#endif
    }
    if (!cuda_ok(driver, driver.cuDevicePrimaryCtxRetain(&impl->context, impl->device),
                 "cuDevicePrimaryCtxRetain", error)) return {};
    return std::shared_ptr<CudaStorage>(new CudaStorage(std::move(impl)));
}

int CudaStorage::device_ordinal() const { return impl_->ordinal; }
const std::array<uint8_t, 16>& CudaStorage::uuid() const { return impl_->uuid; }
bool CudaStorage::unified_memory() const noexcept { return impl_->unified_memory; }
bool CudaStorage::luid_valid() const noexcept { return impl_->luid_valid; }
const std::array<uint8_t, 8>& CudaStorage::luid() const noexcept { return impl_->luid; }
uint32_t CudaStorage::node_mask() const noexcept { return impl_->node_mask; }

bool CudaStorage::check_thread(std::string* error) const {
    if (std::this_thread::get_id() != impl_->thread)
        return fail(error, "The CUDA storage call must use its owner thread.");
    if (impl_->closed) return fail(error, "The CUDA storage owner is closed.");
    return true;
}

bool CudaStorage::range_available(uint64_t cuda_base, uint64_t bytes, std::string* error) const {
    uint64_t end = 0;
    if (!cuda_base || !bytes || bytes > std::numeric_limits<size_t>::max() ||
        !add(cuda_base, bytes, &end))
        return fail(error, "The CUDA allocation range is invalid.");
    auto next = impl_->allocations.lower_bound(cuda_base);
    if (next != impl_->allocations.end() && next->first < end)
        return fail(error, "The CUDA allocation overlaps an existing allocation owner.");
    if (next != impl_->allocations.begin()) {
        auto previous = next;
        --previous;
        uint64_t previous_end = 0;
        if (!add(previous->first, previous->second.bytes, &previous_end) || previous_end > cuda_base)
            return fail(error, "The CUDA allocation overlaps an existing allocation owner.");
    }
    return true;
}

std::shared_ptr<CudaAllocation> CudaStorage::allocate(uint64_t logical_bytes, uint64_t host_alignment,
                                                   std::string* error) {
    if (!check_thread(error) || !collect(error)) return {};
#if defined(__linux__) || defined(_WIN32)
#if defined(__linux__)
    const long page_size = sysconf(_SC_PAGESIZE);
    const uint64_t granularity = page_size > 0 ? uint64_t(page_size) : 0;
#else
    const uint64_t granularity = caliper_gfx::win32_allocation_granularity();
#endif
    if (!logical_bytes || !power_of_two(host_alignment) || !power_of_two(granularity)) {
        fail(error, "The CUDA host allocation size or alignment is invalid.");
        return {};
    }
    const uint64_t alignment = std::max(host_alignment, granularity);
    uint64_t allocation_bytes = 0;
    if (!add(logical_bytes, alignment - 1, &allocation_bytes) ||
        (allocation_bytes &= ~(alignment - 1)) > std::numeric_limits<size_t>::max() ||
        alignment > std::numeric_limits<size_t>::max() || !impl_->next_generation) {
        fail(error, "The CUDA host allocation exceeds the address range.");
        return {};
    }
    void* host = nullptr;
#if defined(__linux__)
    if (posix_memalign(&host, size_t(alignment), size_t(allocation_bytes)) != 0) {
        fail(error, "The CUDA host allocation failed.");
        return {};
    }
    std::unique_ptr<void, decltype(&free_host_pages)> host_guard(host, &free_host_pages);
    std::memset(host, 0, size_t(allocation_bytes));
#else
    host = caliper_gfx::win32_virtual_alloc(size_t(allocation_bytes));
    if (!host) {
        fail(error, "The CUDA host allocation failed.");
        return {};
    }
    std::unique_ptr<void, decltype(&free_host_pages)> host_guard(host, &free_host_pages);
    if (reinterpret_cast<uintptr_t>(host) % alignment != 0) {
        fail(error, "The Windows virtual allocation did not meet the required host alignment.");
        return {};
    }
#endif
    CudaAllocationInfo info{host, 0, allocation_bytes, impl_->next_generation++, impl_->ordinal, impl_->uuid};
    auto* raw = new CudaAllocation(info, shared_from_this());
    host_guard.release();
    auto allocation = std::shared_ptr<CudaAllocation>(raw,
        [](CudaAllocation* value) { value->storage_->retire(value); });
    CurrentContext current(*impl_->driver, impl_->context, error);
    if (!current) return {};
    // CU_MEMHOSTREGISTER_DEVICEMAP supplies the CUDA alias of these owned pages.
    if (!cuda_ok(*impl_->driver,
                 impl_->driver->cuMemHostRegister(host, size_t(allocation_bytes), cu::kMemHostRegisterDeviceMap),
                 "cuMemHostRegister", error)) {
        return {};
    }
    allocation->registered_ = true;
    cu::CUdeviceptr pointer = 0;
    if (!cuda_ok(*impl_->driver, impl_->driver->cuMemHostGetDevicePointer(&pointer, host, 0),
                 "cuMemHostGetDevicePointer", error)) return {};
    uint64_t end = 0;
    if (!pointer || !add(uint64_t(pointer), allocation_bytes, &end)) {
        fail(error, "The CUDA alias exceeds the address range.");
        return {};
    }
    allocation->info_.cuda_base = uint64_t(pointer);
    if (!range_available(uint64_t(pointer), allocation_bytes, error)) return {};
    impl_->allocations.emplace(uint64_t(pointer),
                               Impl::AllocationRecord{allocation, allocation_bytes, allocation->info_.generation});
    return allocation;
#else
    (void)logical_bytes;
    (void)host_alignment;
    fail(error, "Registered CUDA host storage requires Linux or Windows.");
    return {};
#endif
}

std::shared_ptr<CudaAllocation> CudaStorage::register_segment(uint64_t cuda_base, uint64_t bytes,
                                                          std::shared_ptr<CudaPoolSegment> segment,
                                                          std::string* error) {
    if (!check_thread(error) || !collect(error)) return {};
    if (!segment) {
        fail(error, "The CUDA pool segment owner is null.");
        return {};
    }
    if (!range_available(cuda_base, bytes, error)) return {};
    if (!impl_->next_generation) {
        fail(error, "The CUDA allocation generation exceeds its range.");
        return {};
    }
    CudaAllocationInfo info{nullptr, cuda_base, bytes, impl_->next_generation++, impl_->ordinal,
                            impl_->uuid, std::move(segment)};
    auto allocation = std::shared_ptr<CudaAllocation>(new CudaAllocation(std::move(info), shared_from_this()),
        [](CudaAllocation* value) { value->storage_->retire(value); });
    impl_->allocations.emplace(cuda_base, Impl::AllocationRecord{allocation, bytes, allocation->info_.generation});
    return allocation;
}

bool CudaStorage::resolve(const CudaTensorView& view, std::shared_ptr<void> retained_capsule,
                         uint64_t binding_alignment, CudaImport* imported, std::string* error) {
    if (imported) *imported = {};
    if (!check_thread(error)) return false;
    if (!imported || !retained_capsule)
        return fail(error, "A CUDA import must retain its DLPack capsule.");
    uint64_t address = 0;
    if (!add(view.cuda_data, view.byte_offset, &address))
        return fail(error, "The tensor address exceeds the address range.");
    auto found = impl_->allocations.upper_bound(address);
    if (found == impl_->allocations.begin())
        return fail(error, "The CUDA allocation has no registered producer owner.");
    --found;
    auto owner = found->second.owner.lock();
    if (!owner) return fail(error, "The CUDA allocation has no live producer owner.");
    CudaViewRange range;
    if (!validate_cuda_view(owner->info(), view, binding_alignment, &range, error)) return false;
    *imported = {std::move(owner), std::move(retained_capsule), view, range};
    imported->view.generation = imported->owner->info().generation;
    return true;
}

bool CudaStorage::synchronize(std::string* error) {
    if (!check_thread(error)) return false;
    CurrentContext current(*impl_->driver, impl_->context, error);
    return current && cuda_ok(*impl_->driver, impl_->driver->cuCtxSynchronize(), "cuCtxSynchronize", error);
}

void CudaStorage::retire(CudaAllocation* allocation) noexcept {
    std::lock_guard<std::mutex> lock(impl_->retired_mutex);
    allocation->retired_next_ = impl_->retired;
    impl_->retired = allocation;
    impl_->retired_bytes += allocation->info_.allocation_bytes;
}

bool CudaStorage::collect(std::string* error) {
    if (!check_thread(error)) return false;
    const auto keep_alive = shared_from_this();
    CudaAllocation* retired = nullptr;
    {
        std::lock_guard<std::mutex> lock(impl_->retired_mutex);
        retired = impl_->retired;
        impl_->retired = nullptr;
    }
    if (!retired) return true;
    CurrentContext current(*impl_->driver, impl_->context, error);
    bool drained = current && cuda_ok(*impl_->driver, impl_->driver->cuCtxSynchronize(), "cuCtxSynchronize", error);
    while (drained && retired) {
        if (retired->registered_ && !cuda_ok(*impl_->driver, impl_->driver->cuMemHostUnregister(retired->info_.host_base),
                     "cuMemHostUnregister", error)) {
            drained = false;
            break;
        }
        auto* next = retired->retired_next_;
        auto found = impl_->allocations.find(retired->info_.cuda_base);
        if (found != impl_->allocations.end() && found->second.generation == retired->info_.generation &&
            found->second.owner.expired())
            impl_->allocations.erase(found);
        if (!retired->info_.segment) free_host_pages(retired->info_.host_base);
        {
            std::lock_guard<std::mutex> lock(impl_->retired_mutex);
            impl_->retired_bytes -= retired->info_.allocation_bytes;
        }
        delete retired;
        retired = next;
    }
    if (retired) {
        std::lock_guard<std::mutex> lock(impl_->retired_mutex);
        auto* last = retired;
        while (last->retired_next_) last = last->retired_next_;
        last->retired_next_ = impl_->retired;
        impl_->retired = retired;
    }
    return drained;
}

bool CudaStorage::close(std::string* error) {
    if (impl_->closed) return true;
    if (!check_thread(error) || !collect(error)) return false;
    // A final deleter can run between the weak reference expiry and its queue insertion.
    // Registry entries leave only after collection frees their pages.
    if (!impl_->allocations.empty()) return fail(error, "CUDA storage still has allocation owners or pending releases.");
    if (!cuda_ok(*impl_->driver, impl_->driver->cuDevicePrimaryCtxRelease(impl_->device),
                 "cuDevicePrimaryCtxRelease", error)) return false;
    impl_->context = nullptr;
    impl_->closed = true;
    return true;
}

uint64_t CudaStorage::pending_bytes() const {
    std::lock_guard<std::mutex> lock(impl_->retired_mutex);
    return impl_->retired_bytes;
}

size_t CudaStorage::live_allocations() const {
    size_t count = 0;
    for (const auto& allocation : impl_->allocations)
        if (!allocation.second.owner.expired()) ++count;
    return count;
}

bool CudaStorage::check_copy(const std::shared_ptr<CudaAllocation>& allocation, uint64_t offset,
                            uint64_t bytes, std::string* error) const {
    if (!check_thread(error)) return false;
    if (!allocation || allocation->storage_.get() != this ||
        offset > allocation->info_.allocation_bytes || bytes > allocation->info_.allocation_bytes - offset)
        return fail(error, "The CUDA copy range is outside this owner's allocation.");
    return true;
}

bool CudaStorage::copy_from_host(const std::shared_ptr<CudaAllocation>& allocation, uint64_t offset,
                                const void* source, uint64_t bytes, std::string* error) {
    if (!check_copy(allocation, offset, bytes, error)) return false;
    if (!source && bytes) return fail(error, "The CUDA copy source is null.");
    if (!bytes) return true;
    CurrentContext current(*impl_->driver, impl_->context, error);
    return current && cuda_ok(*impl_->driver,
        impl_->driver->cuMemcpyHtoD(cu::CUdeviceptr(allocation->info_.cuda_base + offset), source, size_t(bytes)),
        "cuMemcpyHtoD", error);
}

bool CudaStorage::copy_to_host(const std::shared_ptr<CudaAllocation>& allocation, uint64_t offset,
                              void* destination, uint64_t bytes, std::string* error) {
    if (!check_copy(allocation, offset, bytes, error)) return false;
    if (!destination && bytes) return fail(error, "The CUDA copy destination is null.");
    if (!bytes) return true;
    CurrentContext current(*impl_->driver, impl_->context, error);
    return current && cuda_ok(*impl_->driver,
        impl_->driver->cuMemcpyDtoH(destination, cu::CUdeviceptr(allocation->info_.cuda_base + offset), size_t(bytes)),
        "cuMemcpyDtoH", error);
}

}  // namespace caliper_producer_cuda
