// test_metal_buf.mm: Metal shared-buffer helper for caliper_cpp_producer_tests.
#include "test_metal_buf.h"

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <cstring>

namespace caliper_test {

bool metal_available() {
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        return dev != nil;
    }
}

MetalBuf make_metal_buffer(const void* data, size_t nbytes) {
    MetalBuf out;
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) return out;
        id<MTLBuffer> buf = [dev newBufferWithLength:nbytes options:MTLResourceStorageModeShared];
        if (!buf) return out;
        if (data && nbytes > 0) {
            std::memcpy([buf contents], data, nbytes);
        }
        void* retained = (__bridge_retained void*)buf;
        out.mtl_buffer = retained;
        out.contents = [buf contents];
        out.length = nbytes;
        out.owner = std::shared_ptr<const void>(retained, [](const void* p) {
            if (p) {
                @autoreleasepool {
                    id<MTLBuffer> b = (__bridge_transfer id<MTLBuffer>)const_cast<void*>(p);
                    (void)b;
                }
            }
        });
    }
    return out;
}

}  // namespace caliper_test
