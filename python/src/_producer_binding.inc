// caliper._producer: the producer runtime of GPU programs in the script's process
// (design/gpu-programs.md, design/producer-runtime.md), a nanobind module over the C
// interface src/host/producer/caliper_producer.h.
//
// The facade python/caliper/_programs.py loads it on the first program only. It imports a
// tensor of the script from its DLPack capsule in place and read-only, compiles a program,
// runs a pass of the due programs and waits for it, and gives each output as a DLPack capsule
// over the runtime's own buffer, thus no byte of a tensor or an output is copied here.
//
// Errors: a refusal raises ProducerError, a RuntimeError whose args are (code, message, line,
// column, status), with a stable code of sandbox.h such as "program.writes_input".
#include <nanobind/nanobind.h>
#include <nanobind/stl/array.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/vector.h>

#include "../../src/caliper_codes.gen.h"
#include "dlpack.h"
#include "producer/caliper_producer.h"
#include "producer/caliper_producer_derive.h"

#if defined(CALIPER_PRODUCER_VULKAN)
#include "producer/producer_cuda.h"
#include "producer/cuda_pool.h"
#include "gfx/vulkan_device.h"
#endif

#include <algorithm>
#include <array>
#include <atomic>
#include <cstring>
#include <cstdlib>
#include <map>
#include <limits>
#include <memory>
#include <mutex>
#include <thread>
#include <stdexcept>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace nb = nanobind;

// DLPack >= 1.0 managed tensor, as in _native.mm (the vendored dlpack.h predates it).
struct ProducerDLPackVersion { uint32_t major, minor; };
struct ProducerDLManagedTensorVersioned {
    ProducerDLPackVersion version;
    void* manager_ctx;
    void (*deleter)(ProducerDLManagedTensorVersioned* self);
    uint64_t flags;
    DLTensor dl_tensor;
};

namespace {

PyObject* g_error_type = nullptr;   // caliper._producer.ProducerError

[[noreturn]] void raise(caliper_producer_status s, caliper_producer_error& e) {
    const std::string code = e.code ? e.code : caliper_codes::kProgramUnavailable;
    const std::string message = e.message ? e.message : "The producer runtime refused the call.";
    const uint32_t line = e.line, column = e.column;
    caliper_producer_error_free(&e);
    PyObject* args = Py_BuildValue("(ssIIi)", code.c_str(), message.c_str(), line, column, int(s));
    PyErr_SetObject(g_error_type, args);
    Py_XDECREF(args);
    throw nb::python_error();
}

[[noreturn]] void raise(caliper_producer_status s, const char* code, const std::string& message) {
    caliper_producer_error e{};
    e.code = code;
    e.message = static_cast<char*>(std::malloc(message.size() + 1));
    if (e.message) std::memcpy(e.message, message.c_str(), message.size() + 1);
    raise(s, e);
}

const DLTensor* tensor_of_capsule(nb::handle cap) {
    PyObject* o = cap.ptr();
    if (PyCapsule_IsValid(o, "dltensor"))
        return &static_cast<DLManagedTensor*>(PyCapsule_GetPointer(o, "dltensor"))->dl_tensor;
    if (PyCapsule_IsValid(o, "dltensor_versioned")) {
        auto* m = static_cast<ProducerDLManagedTensorVersioned*>(PyCapsule_GetPointer(o, "dltensor_versioned"));
        if (m->version.major > 1) return nullptr;
        return &m->dl_tensor;
    }
    return nullptr;
}

bool dtype_of(const DLDataType& t, uint32_t* out, uint32_t* item) {
    if (t.lanes != 1) return false;
    struct Row { uint8_t code, bits; uint32_t dtype; } const rows[] = {
        {kDLFloat, 32, CALIPER_PRODUCER_F32}, {kDLFloat, 16, CALIPER_PRODUCER_F16},
        {kDLBfloat, 16, CALIPER_PRODUCER_BF16}, {kDLInt, 32, CALIPER_PRODUCER_I32},
        {kDLUInt, 32, CALIPER_PRODUCER_U32}, {kDLInt, 64, CALIPER_PRODUCER_I64}, {kDLUInt, 8, CALIPER_PRODUCER_U8},
        {kDLUInt, 16, CALIPER_PRODUCER_U16}};
    for (const Row& r : rows)
        if (t.code == r.code && t.bits == r.bits) {
            *out = r.dtype;
            *item = r.bits / 8;
            return true;
        }
    return false;
}

#if !defined(CALIPER_PRODUCER_VULKAN)
// A "dltensor" capsule over an output buffer: kDLMetal (data = the MTLBuffer) or kDLCPU (data =
// its contents in shared storage). The capsule's tensor retains the buffer.
struct OutputCtx {
    DLManagedTensor managed{};
    std::vector<int64_t> shape;
    std::vector<int64_t> strides;
    void* retained = nullptr;
};

void output_deleter(DLManagedTensor* m) {
    auto* ctx = static_cast<OutputCtx*>(m->manager_ctx);
    if (ctx->retained) CFRelease(ctx->retained);
    delete ctx;
}

void output_capsule_destructor(PyObject* cap) {
    if (PyCapsule_IsValid(cap, "dltensor")) {   // only an unconsumed capsule owns its tensor
        auto* m = static_cast<DLManagedTensor*>(PyCapsule_GetPointer(cap, "dltensor"));
        if (m && m->deleter) m->deleter(m);
    }
}

nb::object output_capsule(id<MTLBuffer> buffer, uint64_t byte_offset, bool metal, DLDataType dtype,
                          const std::vector<int64_t>& shape) {
    auto* ctx = new OutputCtx();
    ctx->retained = (void*)CFBridgingRetain(buffer);
    ctx->shape = shape;
    ctx->strides.resize(shape.size());
    int64_t stride = 1;
    for (int i = int(shape.size()) - 1; i >= 0; --i) {
        ctx->strides[i] = stride;
        stride *= shape[i];
    }
    DLTensor& t = ctx->managed.dl_tensor;
    t.data = metal ? (__bridge void*)buffer : [buffer contents];
    t.device = DLDevice{metal ? kDLMetal : kDLCPU, 0};
    t.ndim = int(shape.size());
    t.dtype = dtype;
    t.shape = ctx->shape.empty() ? nullptr : ctx->shape.data();
    t.strides = ctx->strides.empty() ? nullptr : ctx->strides.data();
    t.byte_offset = byte_offset;
    ctx->managed.manager_ctx = ctx;
    ctx->managed.deleter = &output_deleter;
    PyObject* cap = PyCapsule_New(&ctx->managed, "dltensor", &output_capsule_destructor);
    if (!cap) {
        output_deleter(&ctx->managed);
        throw nb::python_error();
    }
    return nb::steal(cap);
}

#else

using caliper_producer_cuda::CudaAllocation;
using caliper_producer_cuda::CudaStorage;
using caliper_producer_cuda::CudaTensorView;

struct CudaDeviceState {
    std::shared_ptr<CudaStorage> storage;
    std::shared_ptr<caliper_gfx::VulkanDevice> device;
    bool lost = false;
};

struct CudaPoolState;
void check_cuda_pool_errors();

struct CudaThreadStates {
    std::vector<std::shared_ptr<CudaDeviceState>> devices;
    std::vector<std::shared_ptr<CudaPoolState>> pools;

    ~CudaThreadStates() {
        for (const auto& state : devices) {
            std::string error;
            state->storage->collect(&error);
            if (!state->storage->live_allocations()) state->storage->close(&error);
        }
    }
};

CudaThreadStates& cuda_states() {
    thread_local CudaThreadStates states;
    return states;
}

void collect_cuda() {
    for (const auto& state : cuda_states().devices) {
        std::string error;
        if (!state->storage->collect(&error))
            raise(CALIPER_PRODUCER_REFUSED, caliper_codes::kProgramUnavailable, error);
    }
    check_cuda_pool_errors();
}

std::shared_ptr<CudaDeviceState> cuda_state(int ordinal) {
    collect_cuda();
    auto& devices = cuda_states().devices;
    const auto previous = std::find_if(devices.begin(), devices.end(), [ordinal](const auto& state) {
        return state->storage->device_ordinal() == ordinal;
    });
    if (previous != devices.end() && !(*previous)->lost) return *previous;
    std::string error;
    // Host allocations survive device loss. Existing pools keep their original device.
    auto storage = previous == devices.end() ? CudaStorage::create(ordinal, &error) : (*previous)->storage;
    if (!storage) raise(CALIPER_PRODUCER_UNSUPPORTED, caliper_codes::kProgramUnavailable, error);
    auto device = caliper_gfx::make_vulkan_device(
        storage->uuid(), storage->luid_valid() ? &storage->luid() : nullptr, storage->node_mask(), &error);
    if (!device) raise(CALIPER_PRODUCER_UNSUPPORTED, caliper_codes::kProgramUnavailable, error);
    auto state = std::make_shared<CudaDeviceState>();
    state->storage = std::move(storage);
    state->device = std::move(device);
    if (previous == devices.end()) devices.push_back(state);
    else *previous = state;
    return state;
}

// PyTorch owns its allocator and private pool while their tensors remain live.
// These callbacks have static addresses. The registry has no finalizer because
// PyTorch can call free after Python starts module teardown.
struct CudaPoolState {
    std::shared_ptr<CudaDeviceState> cuda;
    std::thread::id thread = std::this_thread::get_id();
    std::string error;
    bool active = false;
};

struct CudaPoolAllocation {
    std::shared_ptr<CudaAllocation> owner;
    std::shared_ptr<CudaPoolState> pool;
    uint64_t requested_bytes = 0;
    int ordinal = -1;
};

struct CudaPoolRegistry {
    std::mutex mutex;
    std::map<uint64_t, CudaPoolAllocation> allocations;
    std::vector<std::weak_ptr<CudaPoolState>> pools;
    std::string error;
    std::atomic<bool> lost_error{false};
};

CudaPoolRegistry& cuda_pool_registry() {
    static auto* registry = new CudaPoolRegistry();
    return *registry;
}

void pool_failure(const std::shared_ptr<CudaPoolState>& state, const char* error) noexcept {
    auto& registry = cuda_pool_registry();
    try {
        std::lock_guard<std::mutex> lock(registry.mutex);
        std::string& target = state ? state->error : registry.error;
        if (target.empty()) target = error;
    } catch (...) {
        registry.lost_error.store(true, std::memory_order_relaxed);
    }
}

void check_cuda_pool_errors() {
    std::string error;
    auto& registry = cuda_pool_registry();
    {
        std::lock_guard<std::mutex> lock(registry.mutex);
        error = registry.error;
        if (error.empty() && registry.lost_error.load(std::memory_order_relaxed))
            error = "The CUDA pool callback could not record its error.";
        for (auto it = registry.pools.begin(); it != registry.pools.end();) {
            if (auto pool = it->lock()) {
                if (error.empty() && pool->thread == std::this_thread::get_id()) error = pool->error;
                ++it;
            } else {
                it = registry.pools.erase(it);
            }
        }
    }
    if (!error.empty()) raise(CALIPER_PRODUCER_IMPORT_REFUSED, caliper_codes::kProgramImportRefused, error);
}

void* cuda_pool_allocate(size_t bytes, int ordinal, void*) noexcept {
    std::shared_ptr<CudaPoolState> state;
    try {
        auto& scopes = cuda_states().pools;
        if (scopes.empty()) throw std::runtime_error("The CUDA pool allocation has no active owner thread.");
        state = scopes.back();
        if (state->cuda->lost) throw std::runtime_error("The CUDA pool lost its Vulkan device. Create a new pool.");
        if (!state->active || state->thread != std::this_thread::get_id() ||
            state->cuda->storage->device_ordinal() != ordinal)
            throw std::runtime_error("The CUDA pool allocation uses another thread or device.");
        if (!bytes || bytes > uint64_t(std::numeric_limits<int64_t>::max()))
            throw std::runtime_error("The CUDA pool allocation size is invalid.");
        {
            auto& registry = cuda_pool_registry();
            std::lock_guard<std::mutex> lock(registry.mutex);
            if (!state->error.empty() || !registry.error.empty()) return nullptr;
        }
        std::string error;
        auto segment = caliper_producer_cuda::CudaPoolSegment::create(state->cuda->device, ordinal, bytes, &error);
        if (!segment) throw std::runtime_error(error);
        if (segment->device() != state->cuda->device->device || !segment->cuda_base() ||
            segment->size() < bytes || segment->cuda_base() > std::numeric_limits<uint64_t>::max() - segment->size())
            throw std::runtime_error("The CUDA pool segment does not match its Vulkan device or allocation size.");
        auto owner = state->cuda->storage->register_segment(segment->cuda_base(), segment->size(), segment, &error);
        if (!owner) throw std::runtime_error(error);
        auto& registry = cuda_pool_registry();
        std::lock_guard<std::mutex> lock(registry.mutex);
        const uint64_t address = segment->cuda_base();
        if (!registry.allocations.emplace(address, CudaPoolAllocation{std::move(owner), state, bytes, ordinal}).second)
            throw std::runtime_error("The CUDA pool returned an allocation address that is still live.");
        return reinterpret_cast<void*>(uintptr_t(address));
    } catch (const std::exception& error) {
        pool_failure(state, error.what());
    } catch (...) {
        pool_failure(state, "The CUDA pool allocation failed.");
    }
    return nullptr;
}

void cuda_pool_free(void* pointer, size_t bytes, int ordinal, void*) noexcept {
    if (!pointer) return;
    std::shared_ptr<CudaPoolState> state;
    try {
        std::shared_ptr<CudaAllocation> retired;
        auto& registry = cuda_pool_registry();
        {
            std::lock_guard<std::mutex> lock(registry.mutex);
            auto allocation = registry.allocations.find(uint64_t(reinterpret_cast<uintptr_t>(pointer)));
            if (allocation == registry.allocations.end())
                throw std::runtime_error("The CUDA pool free references an unknown allocation.");
            state = allocation->second.pool;
            if (allocation->second.requested_bytes != bytes || allocation->second.ordinal != ordinal)
                throw std::runtime_error("The CUDA pool free has the wrong size or device.");
            retired = std::move(allocation->second.owner);
            registry.allocations.erase(allocation);
        }
        // The CudaStorage deleter queues this lease. Only collect on the owner
        // thread can drain CUDA and release its Vulkan and CUDA allocation.
        retired.reset();
    } catch (const std::exception& error) {
        pool_failure(state, error.what());
    } catch (...) {
        pool_failure(state, "The CUDA pool free failed.");
    }
}

class CudaPool {
public:
    explicit CudaPool(int ordinal) : state_(std::make_shared<CudaPoolState>()) {
        state_->cuda = cuda_state(ordinal);
        auto& registry = cuda_pool_registry();
        std::lock_guard<std::mutex> lock(registry.mutex);
        registry.pools.emplace_back(state_);
    }

    std::pair<uintptr_t, uintptr_t> functions() const {
        check_thread();
        return {reinterpret_cast<uintptr_t>(&cuda_pool_allocate), reinterpret_cast<uintptr_t>(&cuda_pool_free)};
    }

    void begin() {
        check_thread();
        check_cuda_pool_errors();
        if (state_->active)
            raise(CALIPER_PRODUCER_ARGUMENT, caliper_codes::kProgramImportRefused,
                  "The CUDA pool scope is already active.");
        cuda_states().pools.push_back(state_);
        state_->active = true;
    }

    void end() {
        check_thread();
        auto& scopes = cuda_states().pools;
        if (!state_->active || scopes.empty() || scopes.back() != state_)
            raise(CALIPER_PRODUCER_ARGUMENT, caliper_codes::kProgramImportRefused,
                  "The CUDA pool scopes must close in reverse order.");
        state_->active = false;
        scopes.pop_back();
        check_cuda_pool_errors();
    }

    void check() const {
        check_thread();
        check_cuda_pool_errors();
    }

private:
    void check_thread() const {
        if (state_->thread != std::this_thread::get_id())
            raise(CALIPER_PRODUCER_ARGUMENT, caliper_codes::kProgramImportRefused,
                  "The CUDA pool scope belongs to another thread.");
    }

    std::shared_ptr<CudaPoolState> state_;
};

std::shared_ptr<void> retain_capsule(nb::handle capsule) {
    PyObject* object = capsule.ptr();
    Py_INCREF(object);
    return std::shared_ptr<void>(object, [](void* pointer) {
        if (!Py_IsInitialized()) return;
        const PyGILState_STATE state = PyGILState_Ensure();
        Py_DECREF(static_cast<PyObject*>(pointer));
        PyGILState_Release(state);
    });
}

CudaTensorView cuda_view(const DLTensor& tensor) {
    if (tensor.device.device_type != kDLCUDA)
        raise(CALIPER_PRODUCER_IMPORT_REFUSED, caliper_codes::kProgramImportRefused,
              "The tensor is not on a CUDA device.");
    uint32_t dtype = 0, item = 0;
    if (!dtype_of(tensor.dtype, &dtype, &item))
        raise(CALIPER_PRODUCER_IMPORT_REFUSED, caliper_codes::kProgramImportRefused,
              "The tensor has an element type that a program cannot read.");
    if (tensor.ndim < 0 || tensor.ndim > int(CALIPER_PRODUCER_MAX_DIMS) ||
        (tensor.ndim && !tensor.shape))
        raise(CALIPER_PRODUCER_IMPORT_REFUSED, caliper_codes::kProgramImportRefused,
              "The tensor shape is invalid.");
    CudaTensorView view;
    view.cuda_data = uint64_t(reinterpret_cast<uintptr_t>(tensor.data));
    view.byte_offset = tensor.byte_offset;
    view.device_ordinal = tensor.device.device_id;
    view.dtype = dtype;
    uint64_t bytes = item;
    for (int axis = 0; axis < tensor.ndim; ++axis) {
        const int64_t extent = tensor.shape[axis];
        if (extent <= 0 || uint64_t(extent) > std::numeric_limits<uint64_t>::max() / bytes)
            raise(CALIPER_PRODUCER_IMPORT_REFUSED, caliper_codes::kProgramImportRefused,
                  "The tensor shape is empty or exceeds the address range.");
        bytes *= uint64_t(extent);
        view.shape.push_back(extent);
        if (tensor.strides) view.strides.push_back(tensor.strides[axis]);
    }
    view.byte_size = bytes;
    return view;
}

nb::object cuda_capsule_of(nb::object tensor) {
    if (tensor_of_capsule(tensor)) return tensor;
    if (nb::hasattr(tensor, "detach")) tensor = tensor.attr("detach")();
    if (!nb::hasattr(tensor, "__dlpack__"))
        raise(CALIPER_PRODUCER_ARGUMENT, caliper_codes::kProgramImportRefused,
              "The input is not a tensor or an unconsumed DLPack capsule.");
    nb::object capsule = tensor.attr("__dlpack__")();
    if (!tensor_of_capsule(capsule))
        raise(CALIPER_PRODUCER_ARGUMENT, caliper_codes::kProgramImportRefused,
              "The tensor did not export an unconsumed DLPack capsule.");
    return capsule;
}

uint64_t cuda_generation(nb::object tensor) {
    nb::object capsule = cuda_capsule_of(std::move(tensor));
    CudaTensorView view = cuda_view(*tensor_of_capsule(capsule));
    auto state = cuda_state(view.device_ordinal);
    caliper_producer_cuda::CudaImport imported;
    std::string error;
    if (!state->storage->resolve(view, retain_capsule(capsule),
                                state->device->properties.limits.minStorageBufferOffsetAlignment,
                                &imported, &error))
        raise(CALIPER_PRODUCER_IMPORT_REFUSED, caliper_codes::kProgramImportRefused, error);
    return imported.owner->info().generation;
}

// The DLPack deleter releases one lease. The device owner collects retired pages
// after a CUDA drain, outside this deleter.
struct OutputCtx {
    DLManagedTensor managed{};
    std::vector<int64_t> shape;
    std::vector<int64_t> strides;
    std::shared_ptr<CudaAllocation> owner;
};

void output_deleter(DLManagedTensor* managed) {
    delete static_cast<OutputCtx*>(managed->manager_ctx);
}

void output_capsule_destructor(PyObject* capsule) {
    if (PyCapsule_IsValid(capsule, "dltensor")) {
        auto* managed = static_cast<DLManagedTensor*>(PyCapsule_GetPointer(capsule, "dltensor"));
        if (managed && managed->deleter) managed->deleter(managed);
    }
}

nb::object output_capsule(std::shared_ptr<CudaAllocation> owner, uint64_t offset, bool cuda,
                          DLDataType dtype, const std::vector<int64_t>& shape) {
    if (!owner) raise(CALIPER_PRODUCER_REFUSED, caliper_codes::kProgramOutputMismatch,
                      "The output has no allocation owner.");
    auto context = std::make_unique<OutputCtx>();
    context->owner = std::move(owner);
    context->shape = shape;
    context->strides.resize(shape.size());
    uint64_t elements = 1;
    for (size_t axis = shape.size(); axis-- > 0;) {
        if (shape[axis] < 0 || elements > uint64_t(std::numeric_limits<int64_t>::max()) ||
            (shape[axis] && elements > uint64_t(std::numeric_limits<int64_t>::max()) / uint64_t(shape[axis])))
            raise(CALIPER_PRODUCER_REFUSED, caliper_codes::kProgramOutputMismatch,
                  "The output shape exceeds the address range.");
        context->strides[axis] = int64_t(elements);
        elements *= uint64_t(shape[axis]);
    }
    const uint64_t item = dtype.bits / 8;
    const auto& allocation = context->owner->info();
    if (!item || dtype.lanes != 1 || elements > std::numeric_limits<uint64_t>::max() / item ||
        offset > allocation.allocation_bytes || elements * item > allocation.allocation_bytes - offset)
        raise(CALIPER_PRODUCER_REFUSED, caliper_codes::kProgramOutputMismatch,
              "The output view exceeds its allocation.");
    DLTensor& tensor = context->managed.dl_tensor;
    tensor.data = cuda ? reinterpret_cast<void*>(uintptr_t(allocation.cuda_base)) : allocation.host_base;
    tensor.device = DLDevice{cuda ? kDLCUDA : kDLCPU, cuda ? allocation.device_ordinal : 0};
    tensor.ndim = int(shape.size());
    tensor.dtype = dtype;
    tensor.shape = context->shape.empty() ? nullptr : context->shape.data();
    tensor.strides = context->strides.empty() ? nullptr : context->strides.data();
    tensor.byte_offset = offset;
    context->managed.manager_ctx = context.get();
    context->managed.deleter = output_deleter;
    PyObject* capsule = PyCapsule_New(&context->managed, "dltensor", output_capsule_destructor);
    if (!capsule) throw nb::python_error();
    context.release();
    return nb::steal(capsule);
}

nb::object cuda_empty(const std::vector<int64_t>& shape, std::string dtype, int ordinal) {
    if (dtype.rfind("torch.", 0) == 0) dtype.erase(0, 6);
    struct Type { const char* name; uint8_t code, bits; } const types[] = {
        {"float32", kDLFloat, 32}, {"float16", kDLFloat, 16}, {"bfloat16", kDLBfloat, 16},
        {"int32", kDLInt, 32}, {"uint32", kDLUInt, 32}, {"int64", kDLInt, 64},
        {"uint8", kDLUInt, 8}, {"uint16", kDLUInt, 16}};
    DLDataType element{};
    for (const auto& type : types)
        if (dtype == type.name) element = DLDataType{type.code, type.bits, 1};
    if (!element.bits || shape.size() > CALIPER_PRODUCER_MAX_DIMS)
        raise(CALIPER_PRODUCER_ARGUMENT, caliper_codes::kProgramImportRefused,
              "The CUDA holder dtype or shape is unsupported.");
    uint64_t bytes = element.bits / 8;
    for (int64_t extent : shape) {
        if (extent <= 0 || uint64_t(extent) > uint64_t(std::numeric_limits<int64_t>::max()) / bytes)
            raise(CALIPER_PRODUCER_ARGUMENT, caliper_codes::kProgramImportRefused,
                  "The CUDA holder shape is empty or exceeds the address range.");
        bytes *= uint64_t(extent);
    }
    auto state = cuda_state(ordinal);
    std::string error;
    auto owner = state->storage->allocate(bytes, state->device->host_alignment, &error);
    if (!owner) raise(CALIPER_PRODUCER_IMPORT_REFUSED, caliper_codes::kProgramImportRefused, error);
    return output_capsule(std::move(owner), 0, true, element, shape);
}

#endif

uint32_t output_kind_of(const std::string& kind) {
    if (kind == "geometry") return CALIPER_PRODUCER_GEOMETRY;
    if (kind == "pixels") return CALIPER_PRODUCER_PIXELS;
    if (kind == "tensor") return CALIPER_PRODUCER_TENSOR;
    return 0;
}

}  // namespace

// The runtime of one process, on the device of the first bound tensor. Every call runs on the
// thread that holds the facade's lock; the runtime adds no thread.
class Runtime {
public:
    Runtime() {
#if !defined(CALIPER_PRODUCER_VULKAN)
        caliper_producer_error e{};
        const caliper_producer_status s = caliper_producer_create(nullptr, &rt_, &e);
        if (s != CALIPER_PRODUCER_OK) raise(s, e);
#endif
    }
    ~Runtime() { close(); }

    // Imports the tensor of a DLPack capsule (tensor.__dlpack__()) in place and read-only. The
    // runtime keeps the capsule, thus the framework cannot give the storage to another tensor
    // until release().
    uint32_t bind(const std::string& name, nb::object capsule) {
        alive();
        const DLTensor* dl = tensor_of_capsule(capsule);
        if (!dl) raise(CALIPER_PRODUCER_ARGUMENT, caliper_codes::kProgramImportRefused,
                       "The input " + name + " is not an unconsumed DLPack capsule.");
#if defined(CALIPER_PRODUCER_VULKAN)
        CudaTensorView view = cuda_view(*dl);
        ready(view.device_ordinal);
        uint32_t handle = 0;
        caliper_producer_error e{};
        const auto s = caliper_producer_cuda::import_tensor(rt_, name.c_str(), view,
                                                            retain_capsule(capsule), &handle, &e);
        if (s != CALIPER_PRODUCER_OK) {
            ++imports_refused_;
            raise(s, e);
        }
#else
        if (dl->device.device_type != kDLMetal)
            raise(CALIPER_PRODUCER_IMPORT_REFUSED, caliper_codes::kProgramImportRefused,
                  "The tensor " + name + " is not on the Metal device (DLPack device type " +
                      std::to_string(int(dl->device.device_type)) + ").");
        uint32_t dtype = 0, item = 0;
        if (!dtype_of(dl->dtype, &dtype, &item))
            raise(CALIPER_PRODUCER_IMPORT_REFUSED, caliper_codes::kProgramImportRefused,
                  "The tensor " + name + " has an element type that a program cannot read.");
        if (dl->ndim < 0 || dl->ndim > int(CALIPER_PRODUCER_MAX_DIMS))
            raise(CALIPER_PRODUCER_IMPORT_REFUSED, caliper_codes::kProgramImportRefused,
                  "The tensor " + name + " has more than 8 dimensions.");
        int64_t n = 1;
        for (int i = 0; i < dl->ndim; ++i) n *= dl->shape[i];
        if (dl->strides) {
            int64_t expect = 1;
            for (int i = dl->ndim - 1; i >= 0; --i) {
                if (dl->shape[i] != 1 && dl->strides[i] != expect)
                    raise(CALIPER_PRODUCER_IMPORT_REFUSED, caliper_codes::kProgramImportRefused,
                          "The tensor " + name + " is not contiguous, and the runtime never copies a tensor.");
                expect *= dl->shape[i];
            }
        }
        caliper_producer_tensor t{};
        t.name = name.c_str();
        t.buffer = dl->data;
        t.byte_offset = dl->byte_offset;
        t.byte_size = uint64_t(n) * item;
        t.dtype = dtype;
        t.ndim = uint32_t(dl->ndim);
        for (int i = 0; i < dl->ndim; ++i) t.shape[i] = dl->shape[i];
        uint32_t handle = 0;
        caliper_producer_error e{};
        const caliper_producer_status s = caliper_producer_import(rt_, &t, &handle, &e);
        if (s != CALIPER_PRODUCER_OK) {
            ++imports_refused_;
            raise(s, e);
        }
#endif
        capsules_[handle] = std::move(capsule);
        ++imports_in_place_;
        return handle;
    }

    // Releases an import and the capsule it holds; a program that binds it stops.
    void release(uint32_t handle) {
        if (rt_) caliper_producer_release(rt_, handle);
        capsules_.erase(handle);
#if defined(CALIPER_PRODUCER_VULKAN)
        collect_cuda();
#endif
    }

    // Checks and compiles a program; `inputs` pairs each WGSL variable with an import's handle.
    uint32_t program(const std::string& id, const std::string& wgsl,
                     const std::vector<std::pair<std::string, uint32_t>>& inputs, const std::string& kind,
                     std::optional<std::string> entry, const std::string& part, uint32_t max_count,
                     const std::vector<std::string>& arrays, uint32_t width, uint32_t height,
                     std::array<uint32_t, 3> workgroups, double time_ms, uint64_t memory_bytes,
                     const std::vector<int64_t>& tensor_shape,
                     const std::vector<std::pair<std::string, double>>& params) {
        ready();
        std::vector<caliper_producer_param> values;
        for (const auto& [name, value] : params) values.push_back({name.c_str(), value});
        std::vector<caliper_producer_input> ins;
        for (const auto& [var, h] : inputs) ins.push_back({var.c_str(), h});
        std::vector<const char*> names;
        for (const std::string& a : arrays) names.push_back(a.c_str());
        caliper_producer_program_desc d{};
        d.id = id.c_str();
        d.wgsl = wgsl.data();
        d.wgsl_size = wgsl.size();
        d.entry = entry ? entry->c_str() : nullptr;
        d.inputs = ins.data();
        d.input_count = ins.size();
        d.output_kind = output_kind_of(kind);
        d.part = part == "lines" ? CALIPER_PRODUCER_LINES : part == "points" ? CALIPER_PRODUCER_POINTS : 0;
        d.max_count = max_count;
        d.arrays = names.data();
        d.array_count = names.size();
        d.width = width;
        d.height = height;
        d.tensor_ndim = uint32_t(tensor_shape.size());
        d.tensor_shape = tensor_shape.empty() ? nullptr : tensor_shape.data();
        d.params = values.data();
        d.param_count = values.size();
        std::memcpy(d.workgroups, workgroups.data(), sizeof d.workgroups);
        d.time_limit_ms = time_ms;
        d.memory_limit_bytes = memory_bytes;
        uint32_t handle = 0;
        caliper_producer_error e{};
        const caliper_producer_status s = caliper_producer_compile(rt_, &d, &handle, &e);
        if (s != CALIPER_PRODUCER_OK) raise(s, e);
        shapes_[handle] = {d.output_kind, width, height};
        return handle;
    }

    // Checks, composes and compiles the derive half of a piece (caliper_producer_derive.h).
    // `inputs` holds (name, import handle or 0 for the place of a buffer input, dtype), and
    // `unbound` the names of optional tensor inputs that the program leaves unbound (handle 0);
    // `resources` (id, kind, element, struct name, fields, count, width, height, counted,
    // publish, clear, format, texels), with format "" and texels 0 for a buffer or the defaults;
    // `passes` (entry, workgroups, writes); `params` (name, type, value).
    uint32_t derive(const std::string& id, const std::string& wgsl, const std::string& common,
                    const std::vector<std::tuple<std::string, uint32_t, std::string>>& inputs,
                    const std::vector<std::tuple<std::string, std::string, std::string, std::string,
                                                 std::vector<std::string>, uint32_t, uint32_t, uint32_t, bool,
                                                 bool, bool, std::string, uint32_t>>& resources,
                    const std::vector<std::tuple<std::string, std::array<uint32_t, 3>, std::vector<std::string>>>&
                        passes,
                    const std::vector<std::tuple<std::string, std::string, double>>& params, double time_ms,
                    uint64_t memory_bytes, std::optional<std::string> piece_hash,
                    const std::vector<std::string>& unbound) {
        ready();
        std::vector<caliper_producer_input> ins;
        std::vector<const char*> types;
        std::vector<uint8_t> loose;
        for (const auto& [name, h, dtype] : inputs) {
            ins.push_back({name.c_str(), h});
            types.push_back(dtype.c_str());
            loose.push_back(std::find(unbound.begin(), unbound.end(), name) != unbound.end() ? 1 : 0);
        }
        std::vector<std::vector<const char*>> fields(resources.size());
        std::vector<caliper_producer_resource_desc> res;
        for (size_t i = 0; i < resources.size(); ++i) {
            const auto& [rid, kind, element, struct_name, fs, count, width, height, counted, publish, clear, format,
                         texels] = resources[i];
            for (const std::string& f : fs) fields[i].push_back(f.c_str());
            caliper_producer_resource_desc r{};
            r.id = rid.c_str();
            r.kind = kind == "texture" ? CALIPER_PRODUCER_RESOURCE_TEXTURE : CALIPER_PRODUCER_RESOURCE_BUFFER;
            r.element = element.empty() ? nullptr : element.c_str();
            r.struct_name = struct_name.empty() ? nullptr : struct_name.c_str();
            r.fields = fields[i].empty() ? nullptr : fields[i].data();
            r.field_count = fields[i].size();
            r.count = count;
            r.width = width;
            r.height = height;
            r.counted = counted;
            r.publish = publish;
            r.clear = clear;
            r.format = format.empty() ? nullptr : format.c_str();
            r.texels = texels;
            res.push_back(r);
        }
        std::vector<std::vector<const char*>> writes(passes.size());
        std::vector<caliper_producer_derive_pass> ps;
        for (size_t i = 0; i < passes.size(); ++i) {
            const auto& [entry, wg, w] = passes[i];
            for (const std::string& x : w) writes[i].push_back(x.c_str());
            caliper_producer_derive_pass p{};
            p.entry = entry.c_str();
            std::memcpy(p.workgroups, wg.data(), sizeof p.workgroups);
            p.writes = writes[i].empty() ? nullptr : writes[i].data();
            p.write_count = writes[i].size();
            ps.push_back(p);
        }
        std::vector<caliper_producer_param> values;
        std::vector<const char*> param_types;
        for (const auto& [name, type, value] : params) {
            values.push_back({name.c_str(), value});
            param_types.push_back(type.c_str());
        }
        caliper_producer_derive_desc d{};
        d.id = id.c_str();
        d.piece_hash = piece_hash ? piece_hash->c_str() : nullptr;
        d.wgsl = wgsl.data();
        d.wgsl_size = wgsl.size();
        d.common = common.empty() ? nullptr : common.data();
        d.common_size = common.size();
        d.inputs = ins.data();
        d.input_count = ins.size();
        d.input_types = types.data();
        d.resources = res.data();
        d.resource_count = res.size();
        d.passes = ps.data();
        d.pass_count = ps.size();
        d.params = values.data();
        d.param_types = param_types.data();
        d.param_count = values.size();
        d.time_limit_ms = time_ms;
        d.memory_limit_bytes = memory_bytes;
        d.input_unbound = loose.empty() ? nullptr : loose.data();
        uint32_t handle = 0;
        caliper_producer_error e{};
        const caliper_producer_status s = caliper_producer_compile_derive(rt_, &d, &handle, &e);
        if (s != CALIPER_PRODUCER_OK) raise(s, e);
        return handle;
    }

    // The valid bytes of one published resource after the last pass, copied, as (bytes, count,
    // stride, width, height, elements): the next pass writes the runtime's buffer again while a
    // sender still holds them. A texture gives its words as count and its version's size; a buffer
    // of narrow elements its words and its valid elements, else elements is None.
    nb::tuple resource(uint32_t program, const std::string& name) {
        alive();
#if defined(CALIPER_PRODUCER_VULKAN)
        caliper_producer_cuda::Resource resource;
        caliper_producer_error e{};
        const auto status = caliper_producer_cuda::read_resource(rt_, program, name.c_str(), &resource, &e);
        if (status != CALIPER_PRODUCER_OK) raise(status, e);
        const auto& o = resource.metadata;
        nb::bytes data(resource.bytes.empty() ? "" : reinterpret_cast<const char*>(resource.bytes.data()),
                       resource.bytes.size());
#else
        caliper_producer_output o{};
        caliper_producer_error e{};
        const caliper_producer_status s = caliper_producer_read_resource(rt_, program, name.c_str(), &o, &e);
        if (s != CALIPER_PRODUCER_OK) raise(s, e);
        id<MTLBuffer> buffer = (__bridge id<MTLBuffer>)o.buffer;
        const char* base = buffer ? static_cast<const char*>([buffer contents]) : nullptr;
        nb::bytes data(base && o.byte_size ? base + o.byte_offset : "", base ? size_t(o.byte_size) : 0);
#endif
        ++outputs_exported_;
        return nb::make_tuple(data, o.count, o.words * 4, o.width, o.height,
                              o.narrow ? nb::object(nb::int_(o.elements)) : nb::none());
    }

    // Binds the import `tensor` in place of `old` in the program, without a compile; raises
    // ProducerError with program.import_refused when its size differs.
    void rebind(uint32_t program, uint32_t old, uint32_t tensor) {
        alive();
        caliper_producer_error e{};
        const caliper_producer_status s = caliper_producer_rebind(rt_, program, old, tensor, &e);
        if (s != CALIPER_PRODUCER_OK) raise(s, e);
    }

    // Sets values of the uniform `params` of a program by name; the next pass reads them. A name
    // that the struct Params lacks raises ProducerError with program.params_mismatch.
    void set_params(uint32_t program, const std::vector<std::pair<std::string, double>>& params) {
        ready();
        std::vector<caliper_producer_param> values;
        for (const auto& [name, value] : params) values.push_back({name.c_str(), value});
        caliper_producer_error e{};
        const caliper_producer_status s =
            caliper_producer_set_params(rt_, program, values.data(), values.size(), &e);
        if (s != CALIPER_PRODUCER_OK) raise(s, e);
    }

    // One pass of `programs`, one submit each, waited for until the GPU ends it. A lost device
    // raises ProducerError with program.device_lost after every program stopped.
    nb::dict run(const std::vector<uint32_t>& programs, int64_t step, double time_s, uint32_t every) {
        ready();
        caliper_producer_frame frame{step, time_s, every};
        caliper_producer_pass pass{};
        caliper_producer_error e{};
        caliper_producer_status s;
        {
            nb::gil_scoped_release unlocked;   // the wait lets other Python threads run
            s = caliper_producer_run(rt_, programs.data(), programs.size(), &frame, &pass, &e);
        }
#if defined(CALIPER_PRODUCER_VULKAN)
        if (s == CALIPER_PRODUCER_DEVICE_LOST) cuda_->lost = true;
#endif
        if (s != CALIPER_PRODUCER_OK) raise(s, e);
        ++passes_;
        nb::dict out;
        out["wall_ms"] = pass.wall_ms;
        out["gpu_ms"] = pass.gpu_ms < 0 ? nb::none() : nb::cast(pass.gpu_ms);
        out["ran"] = pass.ran;
        out["stopped"] = pass.stopped;
        out["failed"] = pass.failed;
        return out;
    }

    // An output after the last pass as (capsule, count): positions float32 (count, 3), values
    // and radii float32 (count,), colors uint8 (count, 4), pixels uint8 (height, width, 4), and
    // the tensor output "out" float32 (count,), flat, the facade reshapes it.
    // The native GPU device gives a GPU capsule. The CPU device gives its coherent host view.
    std::pair<nb::object, uint32_t> output(uint32_t program, const std::string& name, const std::string& device) {
        alive();
#if defined(CALIPER_PRODUCER_VULKAN)
        const bool cuda = device == "cuda";
        if (!cuda && device != "cpu")
            raise(CALIPER_PRODUCER_ARGUMENT, caliper_codes::kProgramOutputMismatch,
                  "device is 'cuda' or 'cpu'.");
        caliper_producer_cuda::Output output;
        caliper_producer_error e{};
        const auto status = caliper_producer_cuda::read_output(rt_, program, name.c_str(), &output, &e);
        if (status != CALIPER_PRODUCER_OK) raise(status, e);
        const auto& o = output.metadata;
#else
        const bool metal = device == "mps" || device == "metal";
        if (!metal && device != "cpu")
            raise(CALIPER_PRODUCER_ARGUMENT, caliper_codes::kProgramOutputMismatch, "device is 'mps' or 'cpu'.");
        caliper_producer_output o{};
        caliper_producer_error e{};
        const caliper_producer_status s = caliper_producer_read_output(rt_, program, name.c_str(), &o, &e);
        if (s != CALIPER_PRODUCER_OK) raise(s, e);
        id<MTLBuffer> buffer = (__bridge id<MTLBuffer>)o.buffer;
#endif
        const Shape& sh = shapes_[program];
        std::vector<int64_t> shape;
        DLDataType dtype{kDLFloat, 32, 1};
        if (name == "pixels") {
            dtype = DLDataType{kDLUInt, 8, 1};
            shape = {int64_t(sh.height), int64_t(sh.width), 4};
        } else if (name == "out") {
            shape = {int64_t(o.count)};
        } else if (name == "colors") {
            dtype = DLDataType{kDLUInt, 8, 1};
            shape = {int64_t(o.count), 4};
        } else if (o.words == 3) {
            shape = {int64_t(o.count), 3};
        } else {
            shape = {int64_t(o.count)};
        }
        ++outputs_exported_;
#if defined(CALIPER_PRODUCER_VULKAN)
        return {output_capsule(std::move(output.owner), o.byte_offset, cuda, dtype, shape), o.count};
#else
        return {output_capsule(buffer, o.byte_offset, metal, dtype, shape), o.count};
#endif
    }

    // The state, times and memory of a program, as the C interface reports them.
    nb::dict status(uint32_t program) {
        caliper_producer_program_status st{};
        nb::dict out;
        if (!rt_ || caliper_producer_read_status(rt_, program, &st) != CALIPER_PRODUCER_OK) return out;
        out["state"] = st.state == CALIPER_PRODUCER_STOPPED ? "stopped"
                       : st.state == CALIPER_PRODUCER_RUNNING ? "running"
                                                              : "compiled";
        out["runs"] = st.runs;
        out["last_step"] = st.last_step < 0 ? nb::none() : nb::cast(st.last_step);
        out["last_pass_ms"] = st.last_pass_ms < 0 ? nb::none() : nb::cast(st.last_pass_ms);
        out["memory_bytes"] = st.memory_bytes;
        out["stop_code"] = st.stop_code ? nb::cast(std::string(st.stop_code)) : nb::none();
        out["failed_passes"] = st.failed_passes;
        out["last_failure"] = st.last_failure ? nb::cast(std::string(st.last_failure)) : nb::none();
        return out;
    }

    void remove(uint32_t program) {
        if (rt_) caliper_producer_remove(rt_, program);
        shapes_.erase(program);
#if defined(CALIPER_PRODUCER_VULKAN)
        collect_cuda();
#endif
    }

    // The counters of the routes: each import in place, never a copied byte, and each output
    // given as a capsule over the runtime's own buffer.
    nb::dict stats() const {
        nb::dict out;
        out["imports"] = capsules_.size();
        out["imports_in_place"] = imports_in_place_;
        out["imports_refused"] = imports_refused_;
        out["bytes_copied"] = 0;   // an import that cannot be in place is refused, never copied
        out["outputs_exported"] = outputs_exported_;
        out["output_bytes_copied"] = 0;
        out["passes"] = passes_;
        return out;
    }

    // Stops every program, releases every import and frees the runtime; later calls raise.
    // The platform runtime retains allocation owners through device retirement.
    void close() {
        if (rt_) caliper_producer_destroy(rt_);
        rt_ = nullptr;
        capsules_.clear();
        shapes_.clear();
#if defined(CALIPER_PRODUCER_VULKAN)
        closed_ = true;
        if (cuda_) {
            std::string error;
            cuda_->storage->collect(&error);
        }
        cuda_.reset();
#endif
    }

    bool closed() const {
#if defined(CALIPER_PRODUCER_VULKAN)
        return closed_;
#else
        return rt_ == nullptr;
#endif
    }

private:
    struct Shape { uint32_t kind = 0, width = 0, height = 0; };

    void alive() const {
#if defined(CALIPER_PRODUCER_VULKAN)
        if (!closed_) return;
#else
        if (rt_) return;
#endif
        raise(CALIPER_PRODUCER_ARGUMENT, caliper_codes::kProgramUnavailable, "The runtime is closed.");
    }

    void ready(int ordinal = -1) {
        alive();
#if defined(CALIPER_PRODUCER_VULKAN)
        if (rt_) {
            if (ordinal >= 0 && cuda_->storage->device_ordinal() != ordinal)
                raise(CALIPER_PRODUCER_IMPORT_REFUSED, caliper_codes::kProgramImportRefused,
                      "The tensor is on another CUDA device than the runtime.");
            collect_cuda();
            return;
        }
        cuda_ = cuda_state(ordinal >= 0 ? ordinal : 0);
        caliper_producer_error error{};
        const auto status = caliper_producer_cuda::create(cuda_->storage, cuda_->device, &rt_, &error);
        if (status != CALIPER_PRODUCER_OK) raise(status, error);
#else
        (void)ordinal;
#endif
    }

#if defined(CALIPER_PRODUCER_VULKAN)
    bool closed_ = false;
    std::shared_ptr<CudaDeviceState> cuda_;
#endif
    caliper_producer* rt_ = nullptr;
    std::map<uint32_t, nb::object> capsules_;
    std::map<uint32_t, Shape> shapes_;
    uint64_t imports_in_place_ = 0, imports_refused_ = 0, outputs_exported_ = 0, passes_ = 0;
};

NB_MODULE(_producer, m) {
    m.doc() = "The producer runtime of GPU programs (caliper_producer.h): in-place, read-only imports of the "
              "script's tensors, programs checked by the sandbox, passes and their outputs.";
    nb::set_leak_warnings(false);
    g_error_type = PyErr_NewExceptionWithDoc(
        "caliper._producer.ProducerError",
        "A refusal of the producer runtime; args are (code, message, line, column, status).", PyExc_RuntimeError,
        nullptr);
    m.attr("ProducerError") = nb::borrow(g_error_type);
    m.attr("ABI_VERSION") = caliper_producer_abi_version();
#if defined(CALIPER_PRODUCER_VULKAN)
    m.def("cuda_empty", &cuda_empty, nb::arg("shape"), nb::arg("dtype"), nb::arg("device_index") = 0,
          "Allocate a CUDA holder that the Vulkan producer can import in place.");
    m.def("cuda_generation", &cuda_generation, nb::arg("tensor"),
          "Validate a CUDA view and return its allocation generation.");
    m.def("collect_cuda", &collect_cuda, "Drain and release retired allocations on their owner thread.");
    nb::class_<CudaPool>(m, "_CudaPool")
        .def(nb::init<int>(), nb::arg("device_index"))
        .def("functions", &CudaPool::functions)
        .def("begin", &CudaPool::begin)
        .def("end", &CudaPool::end)
        .def("check", &CudaPool::check);
    const char* output_device = "cuda";
#else
    const char* output_device = "mps";
#endif
    m.def("reaping", []() { return caliper_producer_reaping(); },
          "The number of freed runtimes whose last pass still runs on the GPU.");
    m.def(
        "prepare",
        [](const std::string& wgsl, std::optional<std::string> entry) {
            caliper_producer_error e{};
            caliper_producer_status s;
            {
                nb::gil_scoped_release unlocked;   // the training thread runs meanwhile
                s = caliper_producer_prepare(nullptr, wgsl.data(), wgsl.size(), entry ? entry->c_str() : nullptr, &e);
            }
            const bool ok = s == CALIPER_PRODUCER_OK;
            caliper_producer_error_free(&e);
            return ok;
        },
        nb::arg("wgsl"), nb::arg("entry") = nb::none(),
        "Translate and compile a program for the default device ahead of Runtime.program(), on any thread; "
        "False when it refuses, which Runtime.program() then reports.");

    nb::class_<Runtime>(m, "Runtime", "The producer runtime of this process, on the device of the first bound tensor.")
        .def(nb::init<>())
        .def("bind", &Runtime::bind, nb::arg("name"), nb::arg("capsule"),
             "Import a tensor's DLPack capsule in place and read-only; returns its handle.")
        .def("release", &Runtime::release, nb::arg("handle"), "Release an import and its capsule.")
        .def("program", &Runtime::program, nb::arg("id"), nb::arg("wgsl"), nb::arg("inputs"), nb::arg("kind"),
             nb::arg("entry") = nb::none(), nb::arg("part") = "points", nb::arg("max_count") = 0,
             nb::arg("arrays") = std::vector<std::string>{}, nb::arg("width") = 0, nb::arg("height") = 0,
             nb::arg("workgroups") = std::array<uint32_t, 3>{0, 0, 0}, nb::arg("time_ms") = 4.0,
             nb::arg("memory_bytes") = uint64_t(64) << 20, nb::arg("tensor_shape") = std::vector<int64_t>{},
             nb::arg("params") = std::vector<std::pair<std::string, double>>{},
             "Check and compile a program; returns its handle or raises ProducerError.")
        .def("derive", &Runtime::derive, nb::arg("id"), nb::arg("wgsl"), nb::arg("common"), nb::arg("inputs"),
             nb::arg("resources"), nb::arg("passes"), nb::arg("params"), nb::arg("time_ms") = 4.0,
             nb::arg("memory_bytes") = uint64_t(64) << 20, nb::arg("piece_hash") = nb::none(),
             nb::arg("unbound") = std::vector<std::string>{},
             "Check, compose and compile the derive half of a piece; returns its handle or raises ProducerError. "
             "An input named in unbound is an optional tensor input without a tensor (handle 0).")
        .def("resource", &Runtime::resource, nb::arg("program"), nb::arg("name"),
             "A published resource after the last pass as (bytes, count, stride), copied.")
        .def("set_params", &Runtime::set_params, nb::arg("program"), nb::arg("params"),
             "Set values of the uniform params of a program by name; the next pass reads them.")
        .def("run", &Runtime::run, nb::arg("programs"), nb::arg("step"), nb::arg("time_s"), nb::arg("every"),
             "Run one pass of the programs and wait for it until the GPU ends it.")
        .def("rebind", &Runtime::rebind, nb::arg("program"), nb::arg("old"), nb::arg("tensor"),
             "Bind the import tensor in place of old in the program, without a compile.")
        .def("output", &Runtime::output, nb::arg("program"), nb::arg("name"), nb::arg("device") = output_device,
             "An output as (DLPack capsule, count) over the runtime's buffer.")
        .def("status", &Runtime::status, nb::arg("program"), "The state, times and memory of a program.")
        .def("remove", &Runtime::remove, nb::arg("program"), "Remove a program and free its outputs.")
        .def("stats", &Runtime::stats, "The counters of imports, outputs and passes.")
        .def("close", &Runtime::close, "Stop every program, release every import and free the runtime.")
        .def_prop_ro("closed", &Runtime::closed, "Whether close() ran.");
}
