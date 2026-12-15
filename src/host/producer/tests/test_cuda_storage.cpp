#include <doctest/doctest.h>

#include "producer/cuda_storage.h"

#include <limits>

namespace {
using namespace caliper_producer_linux;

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
