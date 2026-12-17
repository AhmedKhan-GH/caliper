// Buffer ownership for network snapshots and the series ring. The receiver
// publishes the bytes only after a write and keeps each claimed buffer alive.
#pragma once

#include <cstddef>
#include <cstdint>
#ifdef __APPLE__
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#else
#include <memory>
#include <new>
#endif

namespace caliper_live {

#ifdef __APPLE__
using NetDevice = id<MTLDevice>;
inline NetDevice net_device(void* device) { return (__bridge id<MTLDevice>)device; }

class NetBuffer {
public:
    bool allocate(NetDevice device, size_t bytes) {
        auto next = [device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        if (!next) return false;
        buffer_ = next;
        return true;
    }
    explicit operator bool() const { return buffer_ != nil; }
    void* data() const { return [buffer_ contents]; }
    void* metal() const { return (__bridge void*)buffer_; }

private:
    id<MTLBuffer> buffer_ = nil;
};
#else
using NetDevice = void*;
inline NetDevice net_device(void* device) { return device; }

class NetBuffer {
public:
    bool allocate(NetDevice, size_t bytes) {
        auto* next = new (std::nothrow) uint8_t[bytes];
        if (!next) return false;
        buffer_.reset(next);
        return true;
    }
    explicit operator bool() const { return bool(buffer_); }
    void* data() const { return buffer_.get(); }
    void* metal() const { return nullptr; }

private:
    std::unique_ptr<uint8_t[]> buffer_;
};
#endif

}  // namespace caliper_live
