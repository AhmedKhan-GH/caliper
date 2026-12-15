#include "producer/cuda_storage.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <map>
#include <mutex>
#include <thread>
#include <utility>

#if defined(__linux__)
#include <dlfcn.h>
#include <unistd.h>
#endif

namespace caliper_producer_linux {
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

// The CUDA driver ABI uses these types on Linux. No CUDA SDK is needed to build.
using CudaResult = int;
using CudaDevice = int;
using CudaContext = void*;
using CudaPointer = unsigned long long;
struct CudaUuid { char bytes[16]; };

struct Driver {
    CudaResult (*init)(unsigned int) = nullptr;
    CudaResult (*device_get)(CudaDevice*, int) = nullptr;
    CudaResult (*device_attribute)(int*, int, CudaDevice) = nullptr;
    CudaResult (*device_uuid)(CudaUuid*, CudaDevice) = nullptr;
    CudaResult (*primary_retain)(CudaContext*, CudaDevice) = nullptr;
    CudaResult (*primary_release)(CudaDevice) = nullptr;
    CudaResult (*context_push)(CudaContext) = nullptr;
    CudaResult (*context_pop)(CudaContext*) = nullptr;
    CudaResult (*synchronize)() = nullptr;
    CudaResult (*host_register)(void*, size_t, unsigned int) = nullptr;
    CudaResult (*host_unregister)(void*) = nullptr;
    CudaResult (*host_pointer)(CudaPointer*, void*, unsigned int) = nullptr;
    CudaResult (*copy_htod)(CudaPointer, const void*, size_t) = nullptr;
    CudaResult (*copy_dtoh)(void*, CudaPointer, size_t) = nullptr;
    CudaResult (*error_name)(CudaResult, const char**) = nullptr;
};

const Driver* load_driver() {
#if defined(__linux__)
    void* library = dlopen("libcuda.so.1", RTLD_NOW | RTLD_LOCAL);
    if (!library) return nullptr;
    static Driver driver;
    struct Entry { void** destination; const char* name; };
    const Entry entries[] = {
        {reinterpret_cast<void**>(&driver.init), "cuInit"},
        {reinterpret_cast<void**>(&driver.device_get), "cuDeviceGet"},
        {reinterpret_cast<void**>(&driver.device_attribute), "cuDeviceGetAttribute"},
        {reinterpret_cast<void**>(&driver.primary_retain), "cuDevicePrimaryCtxRetain"},
        {reinterpret_cast<void**>(&driver.primary_release), "cuDevicePrimaryCtxRelease_v2"},
        {reinterpret_cast<void**>(&driver.context_push), "cuCtxPushCurrent_v2"},
        {reinterpret_cast<void**>(&driver.context_pop), "cuCtxPopCurrent_v2"},
        {reinterpret_cast<void**>(&driver.synchronize), "cuCtxSynchronize"},
        {reinterpret_cast<void**>(&driver.host_register), "cuMemHostRegister_v2"},
        {reinterpret_cast<void**>(&driver.host_unregister), "cuMemHostUnregister"},
        {reinterpret_cast<void**>(&driver.host_pointer), "cuMemHostGetDevicePointer_v2"},
        {reinterpret_cast<void**>(&driver.copy_htod), "cuMemcpyHtoD_v2"},
        {reinterpret_cast<void**>(&driver.copy_dtoh), "cuMemcpyDtoH_v2"},
        {reinterpret_cast<void**>(&driver.error_name), "cuGetErrorName"},
    };
    for (const auto& entry : entries) {
        *entry.destination = dlsym(library, entry.name);
        if (!*entry.destination) {
            dlclose(library);
            return nullptr;
        }
    }
    auto* uuid_slot = reinterpret_cast<void**>(&driver.device_uuid);
    *uuid_slot = dlsym(library, "cuDeviceGetUuid_v2");
    if (!*uuid_slot) *uuid_slot = dlsym(library, "cuDeviceGetUuid");
    if (!*uuid_slot || driver.init(0) != 0) {
        dlclose(library);
        return nullptr;
    }
    // Function pointers stay valid through late output capsule releases.
    return &driver;
#else
    return nullptr;
#endif
}

const Driver* cuda_driver() {
    static const Driver* driver = load_driver();
    return driver;
}

bool cuda_ok(const Driver& driver, CudaResult result, const char* operation, std::string* error) {
    if (!result) return true;
    const char* name = nullptr;
    driver.error_name(result, &name);
    return fail(error, std::string(operation) + " failed with " +
                       (name ? name : std::to_string(result)) + ".");
}

class CurrentContext {
public:
    CurrentContext(const Driver& driver, CudaContext context, std::string* error) : driver_(driver) {
        active_ = cuda_ok(driver_, driver_.context_push(context), "cuCtxPushCurrent", error);
    }
    ~CurrentContext() {
        if (active_) {
            CudaContext previous = nullptr;
            driver_.context_pop(&previous);
        }
    }
    explicit operator bool() const { return active_; }

private:
    const Driver& driver_;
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
    const Driver* driver = nullptr;
    CudaDevice device = 0;
    CudaContext context = nullptr;
    int ordinal = -1;
    std::array<uint8_t, 16> uuid{};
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
    if (impl_->context) impl_->driver->primary_release(impl_->device);
}

std::shared_ptr<CudaStorage> CudaStorage::create(int device_ordinal, std::string* error) {
    if (device_ordinal < 0) {
        fail(error, "The CUDA device ordinal is invalid.");
        return {};
    }
    const auto* driver = cuda_driver();
    if (!driver) {
        fail(error, "The CUDA driver does not provide the required host memory functions.");
        return {};
    }
    auto impl = std::make_unique<Impl>();
    impl->driver = driver;
    impl->ordinal = device_ordinal;
    if (!cuda_ok(*driver, driver->device_get(&impl->device, device_ordinal), "cuDeviceGet", error)) return {};
    // The first three attributes are the Linux shared physical pool contract.
    const int attributes[] = {18, 88, 100, 19, 41, 99};
    for (const int attribute : attributes) {
        int value = 0;
        if (!cuda_ok(*driver, driver->device_attribute(&value, attribute, impl->device),
                     "cuDeviceGetAttribute", error)) return {};
        if (value != 1) {
            fail(error, "The CUDA device does not support the registered host memory contract.");
            return {};
        }
    }
    CudaUuid uuid{};
    if (!cuda_ok(*driver, driver->device_uuid(&uuid, impl->device), "cuDeviceGetUuid", error)) return {};
    std::memcpy(impl->uuid.data(), uuid.bytes, impl->uuid.size());
    if (!cuda_ok(*driver, driver->primary_retain(&impl->context, impl->device),
                 "cuDevicePrimaryCtxRetain", error)) return {};
    return std::shared_ptr<CudaStorage>(new CudaStorage(std::move(impl)));
}

int CudaStorage::device_ordinal() const { return impl_->ordinal; }
const std::array<uint8_t, 16>& CudaStorage::uuid() const { return impl_->uuid; }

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
#if defined(__linux__)
    const long page_size = sysconf(_SC_PAGESIZE);
    if (!logical_bytes || !power_of_two(host_alignment) || page_size <= 0 ||
        !power_of_two(uint64_t(page_size))) {
        fail(error, "The CUDA host allocation size or alignment is invalid.");
        return {};
    }
    const uint64_t alignment = std::max(host_alignment, uint64_t(page_size));
    uint64_t allocation_bytes = 0;
    if (!add(logical_bytes, alignment - 1, &allocation_bytes) ||
        (allocation_bytes &= ~(alignment - 1)) > std::numeric_limits<size_t>::max() ||
        alignment > std::numeric_limits<size_t>::max() || !impl_->next_generation) {
        fail(error, "The CUDA host allocation exceeds the address range.");
        return {};
    }
    void* host = nullptr;
    if (posix_memalign(&host, size_t(alignment), size_t(allocation_bytes)) != 0) {
        fail(error, "The CUDA host allocation failed.");
        return {};
    }
    std::unique_ptr<void, decltype(&std::free)> host_guard(host, &std::free);
    std::memset(host, 0, size_t(allocation_bytes));
    CudaAllocationInfo info{host, 0, allocation_bytes, impl_->next_generation++, impl_->ordinal, impl_->uuid};
    auto* raw = new CudaAllocation(info, shared_from_this());
    host_guard.release();
    auto allocation = std::shared_ptr<CudaAllocation>(raw,
        [](CudaAllocation* value) { value->storage_->retire(value); });
    CurrentContext current(*impl_->driver, impl_->context, error);
    if (!current) return {};
    // CU_MEMHOSTREGISTER_DEVICEMAP supplies the CUDA alias of these owned pages.
    if (!cuda_ok(*impl_->driver, impl_->driver->host_register(host, size_t(allocation_bytes), 2),
                 "cuMemHostRegister", error)) {
        return {};
    }
    allocation->registered_ = true;
    CudaPointer pointer = 0;
    if (!cuda_ok(*impl_->driver, impl_->driver->host_pointer(&pointer, host, 0),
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
    fail(error, "Registered producer storage requires Linux.");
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
    return current && cuda_ok(*impl_->driver, impl_->driver->synchronize(), "cuCtxSynchronize", error);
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
    bool drained = current && cuda_ok(*impl_->driver, impl_->driver->synchronize(), "cuCtxSynchronize", error);
    while (drained && retired) {
        if (retired->registered_ && !cuda_ok(*impl_->driver, impl_->driver->host_unregister(retired->info_.host_base),
                     "cuMemHostUnregister", error)) {
            drained = false;
            break;
        }
        auto* next = retired->retired_next_;
        auto found = impl_->allocations.find(retired->info_.cuda_base);
        if (found != impl_->allocations.end() && found->second.generation == retired->info_.generation &&
            found->second.owner.expired())
            impl_->allocations.erase(found);
        if (!retired->info_.segment) std::free(retired->info_.host_base);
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
    if (!cuda_ok(*impl_->driver, impl_->driver->primary_release(impl_->device),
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
        impl_->driver->copy_htod(CudaPointer(allocation->info_.cuda_base + offset), source, size_t(bytes)),
        "cuMemcpyHtoD", error);
}

bool CudaStorage::copy_to_host(const std::shared_ptr<CudaAllocation>& allocation, uint64_t offset,
                              void* destination, uint64_t bytes, std::string* error) {
    if (!check_copy(allocation, offset, bytes, error)) return false;
    if (!destination && bytes) return fail(error, "The CUDA copy destination is null.");
    if (!bytes) return true;
    CurrentContext current(*impl_->driver, impl_->context, error);
    return current && cuda_ok(*impl_->driver,
        impl_->driver->copy_dtoh(destination, CudaPointer(allocation->info_.cuda_base + offset), size_t(bytes)),
        "cuMemcpyDtoH", error);
}

}  // namespace caliper_producer_linux
