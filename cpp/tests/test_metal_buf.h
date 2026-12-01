#pragma once
// test_metal_buf.h: tiny Metal shared-buffer helper for caliper_cpp_producer_tests only.
#include <cstddef>
#include <memory>

namespace caliper_test {

struct MetalBuf {
    void* mtl_buffer = nullptr;   // id<MTLBuffer>
    void* contents = nullptr;
    size_t length = 0;
    std::shared_ptr<const void> owner;
};

bool metal_available();
MetalBuf make_metal_buffer(const void* data, size_t nbytes);

}  // namespace caliper_test
