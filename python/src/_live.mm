// Metal device identity for the portable live-session Python binding.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <cstdint>
#include <string>

namespace live_metal {

void* device_of_buffer(uintptr_t ptr) {
    id<MTLBuffer> buffer = (__bridge id<MTLBuffer>)(void*)ptr;
    return (__bridge void*)buffer.device;
}

std::string device_name(void* ptr) {
    id<MTLDevice> device = (__bridge id<MTLDevice>)ptr;
    return device ? std::string(device.name.UTF8String) : std::string();
}

uint64_t registry_id(void* ptr) {
    id<MTLDevice> device = (__bridge id<MTLDevice>)ptr;
    return device.registryID;
}

}  // namespace live_metal
