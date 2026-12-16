#include <doctest/doctest.h>

#include "producer/cuda_storage.h"

#ifdef _WIN32
#include "gfx/vulkan_win32.h"
#include "renderer/cuda_driver.h"
#endif

#include <cstdint>
#include <limits>
#include <string>
#include <utility>

namespace {
using namespace caliper_producer_cuda;

CudaAllocationInfo allocation(uint64_t bytes = 4096) {
    CudaAllocationInfo info;
    info.host_base = reinterpret_cast<void*>(uintptr_t(0x10000));
    info.cuda_base = 0x20000;
    info.allocation_bytes = bytes;
    info.generation = 19;
    info.device_ordinal = 2;
    return info;
}

CudaTensorView tensor(uint32_t dtype = CALIPER_PRODUCER_F32) {
    CudaTensorView view;
    view.cuda_data = 0x20000;
    view.byte_offset = 256;
    view.byte_size = 24;
    view.device_ordinal = 2;
    view.dtype = dtype;
    view.shape = {2, 3};
    view.strides = {3, 1};
    return view;
}
}  // namespace

TEST_CASE("CUDA views retain the logical extent and a nonzero binding offset") {
    CudaViewRange range;
    std::string error;
    auto view = tensor();
    REQUIRE(validate_cuda_view(allocation(), view, 256, &range, &error));
    CHECK(range.byte_offset == 256);
    CHECK(range.logical_bytes == 24);
    CHECK(range.binding_bytes == 24);
    CHECK(range.elements == 6);

    // A contiguous reshape changes the shape and keeps the same allocation range.
    view.shape = {3, 2};
    view.strides = {2, 1};
    REQUIRE(validate_cuda_view(allocation(), view, 256, &range, &error));
    CHECK(range.elements == 6);
    view.strides.clear();
    CHECK(validate_cuda_view(allocation(), view, 256, &range, &error));
}

TEST_CASE("CUDA views reject transposes even when their square shape stays the same") {
    CudaViewRange range;
    std::string error;
    auto view = tensor();
    view.shape = {3, 3};
    view.strides = {1, 3};
    view.byte_size = 36;
    CHECK_FALSE(validate_cuda_view(allocation(), view, 256, &range, &error));
    CHECK(range.logical_bytes == 0);
    view.strides = {3, 1};
    CHECK(validate_cuda_view(allocation(), view, 256, &range, &error));
    view.shape = {3, 1, 3};
    view.strides = {3, 100, 1};
    CHECK(validate_cuda_view(allocation(), view, 256, &range, &error));
    view.strides[1] = -1;
    CHECK_FALSE(validate_cuda_view(allocation(), view, 256, &range, &error));
}

TEST_CASE("CUDA views reject wrong devices, stale generations and invalid element types") {
    CudaViewRange range;
    std::string error;
    auto view = tensor();
    view.generation = 19;
    CHECK(validate_cuda_view(allocation(), view, 256, &range, &error));
    view.generation = 18;
    CHECK_FALSE(validate_cuda_view(allocation(), view, 256, &range, &error));
    view.generation = 0;
    view.device_ordinal = 0;
    CHECK_FALSE(validate_cuda_view(allocation(), view, 256, &range, &error));
    view.device_ordinal = 2;
    view.dtype = 99;
    CHECK_FALSE(validate_cuda_view(allocation(), view, 256, &range, &error));
    view.dtype = CALIPER_PRODUCER_F32;
    view.byte_size = 23;
    CHECK_FALSE(validate_cuda_view(allocation(), view, 256, &range, &error));
    view.byte_size = 24;
    view.byte_offset = 4;
    CHECK_FALSE(validate_cuda_view(allocation(), view, 256, &range, &error));
    CHECK_FALSE(validate_cuda_view(allocation(), view, 3, &range, &error));
}

TEST_CASE("CUDA packed views require the final complete shader word") {
    CudaViewRange range;
    std::string error;
    auto view = tensor(CALIPER_PRODUCER_U8);
    view.byte_offset = 0;
    view.byte_size = 3;
    view.shape = {3};
    view.strides = {1};
    CHECK_FALSE(validate_cuda_view(allocation(3), view, 4, &range, &error));
    REQUIRE(validate_cuda_view(allocation(4), view, 4, &range, &error));
    CHECK(range.logical_bytes == 3);
    CHECK(range.binding_bytes == 4);
    CHECK(range.elements == 3);
    view.dtype = CALIPER_PRODUCER_U16;
    view.byte_size = 6;
    CHECK_FALSE(validate_cuda_view(allocation(6), view, 4, &range, &error));
    REQUIRE(validate_cuda_view(allocation(8), view, 4, &range, &error));
    CHECK(range.binding_bytes == 8);
    view.byte_offset = 2;
    CHECK_FALSE(validate_cuda_view(allocation(16), view, 4, &range, &error));
}

TEST_CASE("CUDA views reject shape and address overflow before import") {
    CudaViewRange range;
    std::string error;
    auto view = tensor();
    view.shape = {std::numeric_limits<int64_t>::max(), 3};
    view.strides.clear();
    CHECK_FALSE(validate_cuda_view(allocation(), view, 4, &range, &error));
    view = tensor();
    view.shape = {0, 3};
    CHECK_FALSE(validate_cuda_view(allocation(), view, 4, &range, &error));
    view = tensor();
    view.cuda_data = std::numeric_limits<uint64_t>::max() - 15;
    CHECK_FALSE(validate_cuda_view(allocation(), view, 4, &range, &error));
    view = tensor();
    view.byte_offset = 4096;
    CHECK_FALSE(validate_cuda_view(allocation(), view, 4, &range, &error));
    view.cuda_data = 0x1ffff;
    view.byte_offset = 0;
    CHECK_FALSE(validate_cuda_view(allocation(), view, 4, &range, &error));
    auto info = allocation();
    info.cuda_base = std::numeric_limits<uint64_t>::max() - 100;
    CHECK_FALSE(validate_cuda_view(info, tensor(), 4, &range, &error));
    info = allocation();
    info.host_base = reinterpret_cast<void*>(std::numeric_limits<uintptr_t>::max() - 100);
    CHECK_FALSE(validate_cuda_view(info, tensor(), 4, &range, &error));
}

#ifdef _WIN32
extern "C" __declspec(dllimport) void* __stdcall CreateEventW(
    void* security_attributes, int manual_reset, int initial_state, const wchar_t* name);

TEST_CASE("Win32Handle ownership and CUDA runtime loader behave safely on Windows") {
    using caliper_gfx::Win32Handle;

    // Empty and INVALID_HANDLE_VALUE sentinels normalize to empty without closing.
    Win32Handle empty;
    CHECK_FALSE(empty);
    CHECK_FALSE(empty.valid());
    CHECK(empty.get() == nullptr);
    CHECK(empty.release() == nullptr);

    void* const invalid_sentinel = reinterpret_cast<void*>(static_cast<std::intptr_t>(-1));
    Win32Handle sentinel(invalid_sentinel);
    CHECK_FALSE(sentinel);
    CHECK_FALSE(sentinel.valid());
    CHECK(sentinel.get() == nullptr);
    caliper_gfx::close_win32_handle(nullptr);
    caliper_gfx::close_win32_handle(invalid_sentinel);

    std::string error;
    Win32Handle dup_null = caliper_gfx::duplicate_win32_handle(nullptr, &error);
    CHECK_FALSE(dup_null.valid());
    CHECK_FALSE(error.empty());
    error.clear();
    Win32Handle dup_invalid = caliper_gfx::duplicate_win32_handle(invalid_sentinel, &error);
    CHECK_FALSE(dup_invalid.valid());
    CHECK_FALSE(error.empty());
    CHECK(caliper_gfx::current_module_handle() != nullptr);

    // Duplicate a real kernel event handle to verify move semantics, reset,
    // and zero net handle leak without adding test-only hooks to vulkan_win32.
    Win32Handle event(CreateEventW(nullptr, 1, 0, nullptr));
    REQUIRE(event.valid());
    {
        error.clear();
        Win32Handle h1 = caliper_gfx::duplicate_win32_handle(event.get(), &error);
        REQUIRE_MESSAGE(h1, error);
        CHECK(h1.valid());
        CHECK(h1.get() != nullptr);
        CHECK(h1.get() != event.get());
        CHECK(h1.get() != invalid_sentinel);

        void* const raw = h1.get();
        Win32Handle h2(std::move(h1));
        CHECK_FALSE(h1);
        CHECK(h2.get() == raw);

        Win32Handle h3;
        h3 = std::move(h2);
        CHECK_FALSE(h2);
        CHECK(h3.get() == raw);

        void* const released = h3.release();
        CHECK_FALSE(h3);
        CHECK(released == raw);
        h3.reset(released);
        CHECK(h3.get() == raw);
        h3.reset();
        CHECK_FALSE(h3);
    }

    uint32_t before = 0;
    REQUIRE(caliper_gfx::process_handle_count(&before));
    CHECK(before > 0);
    for (int i = 0; i < 128; ++i) {
        error.clear();
        Win32Handle dup = caliper_gfx::duplicate_win32_handle(event.get(), &error);
        REQUIRE_MESSAGE(dup, error);
        CHECK(dup.get() != nullptr);
        CHECK(dup.get() != event.get());
    }
    uint32_t after = 0;
    REQUIRE(caliper_gfx::process_handle_count(&after));
    CHECK(after == before);

    // Probing nvcuda.dll from System32 must never crash when absent on GPU-less hosts.
    const caliper_host::cudadrv::Api* core = caliper_host::cudadrv::api();
    const caliper_host::cudadrv::HostApi& host = caliper_host::cudadrv::host_api();
    if (core != nullptr) {
        CHECK(core->ok);
        CHECK(core->cuInit != nullptr);
        CHECK(core->cuDeviceGetUuid != nullptr);
    }
    if (host.ok) {
        CHECK(host.cuInit != nullptr);
        CHECK(host.cuDeviceGet != nullptr);
        CHECK(host.cuDeviceGetUuid != nullptr);
        CHECK(host.cuImportExternalMemory != nullptr);
    } else {
        CHECK(host.cuInit == nullptr);
        error.clear();
        CHECK_FALSE(static_cast<bool>(CudaStorage::create(0, &error)));
        CHECK_FALSE(error.empty());
    }
}

TEST_CASE("Win32 virtual memory helpers return aligned zeroed pages") {
    const uint64_t granularity = caliper_gfx::win32_allocation_granularity();
    REQUIRE(granularity >= 4096);
    CHECK((granularity & (granularity - 1)) == 0);

    CHECK(caliper_gfx::win32_virtual_alloc(0) == nullptr);
    caliper_gfx::win32_virtual_free(nullptr);

    void* pages = caliper_gfx::win32_virtual_alloc(static_cast<std::size_t>(granularity));
    REQUIRE(pages != nullptr);
    CHECK(reinterpret_cast<uintptr_t>(pages) % granularity == 0);
    auto* bytes = static_cast<uint8_t*>(pages);
    bool all_zero = true;
    for (uint64_t i = 0; i < granularity; ++i) {
        if (bytes[i] != 0) {
            all_zero = false;
            break;
        }
    }
    CHECK(all_zero);
    bytes[0] = 0x5au;
    bytes[granularity - 1] = 0xa5u;
    CHECK(bytes[0] == 0x5au);
    CHECK(bytes[granularity - 1] == 0xa5u);
    caliper_gfx::win32_virtual_free(pages);
}
#endif
