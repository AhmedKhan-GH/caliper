#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "live/live_metal.h"

namespace caliper_live {
namespace {

std::shared_ptr<void> retain_object(id object) {
    if (!object) return {};
    return {(__bridge_retained void*)object, [](void* p) { (void)(__bridge_transfer id)p; }};
}

}  // namespace

std::shared_ptr<void> retain_metal_device(void* device) {
    return retain_object(device ? (__bridge id<MTLDevice>)device : MTLCreateSystemDefaultDevice());
}

std::shared_ptr<void> wrap_metal_mapping(void* device, const std::shared_ptr<void>& mapping,
                                        size_t length) {
    id<MTLDevice> dev = (__bridge id<MTLDevice>)device;
    // The block owns a copy, including after the C++ segment or source releases
    // its buffer reference. The last mapping owner unmaps the pages.
    auto keep = mapping;
    id<MTLBuffer> buffer = [dev newBufferWithBytesNoCopy:mapping.get()
                                                length:length
                                               options:MTLResourceStorageModeShared
                                           deallocator:^(void*, NSUInteger) { (void)keep.get(); }];
    return retain_object(buffer);
}

}  // namespace caliper_live
