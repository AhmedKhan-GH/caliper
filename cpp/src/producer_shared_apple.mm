// producer_shared_apple.mm: thin Objective-C++ helper compiled into
// libcaliper_producer.dylib so libcaliper_cpp.dylib can read shared MTLBuffer
// contents without linking Metal.framework or Foundation.framework.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <cstdint>

extern "C" {

void* caliper_producer_buffer_contents(void* mtl_buffer) {
    if (!mtl_buffer) return nullptr;
    id<MTLBuffer> buf = (__bridge id<MTLBuffer>)mtl_buffer;
    return [buf contents];
}

uint64_t caliper_producer_buffer_length(void* mtl_buffer) {
    if (!mtl_buffer) return 0;
    id<MTLBuffer> buf = (__bridge id<MTLBuffer>)mtl_buffer;
    return static_cast<uint64_t>([buf length]);
}

}  // extern "C"
