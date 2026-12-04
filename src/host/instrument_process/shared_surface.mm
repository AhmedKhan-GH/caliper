#include "shared_surface.h"
#include <servers/bootstrap.h>

namespace caliper_surface {

IOSurfaceRef create_surface(size_t width, size_t height) {
    NSDictionary* properties = @{
        (__bridge NSString*)kIOSurfaceWidth: @(width),
        (__bridge NSString*)kIOSurfaceHeight: @(height),
        (__bridge NSString*)kIOSurfaceBytesPerElement: @4,
        (__bridge NSString*)kIOSurfacePixelFormat: @(static_cast<uint32_t>('BGRA'))
    };
    return IOSurfaceCreate((__bridge CFDictionaryRef)properties);
}

id<MTLTexture> make_texture(id<MTLDevice> device, IOSurfaceRef surface) {
    auto* desc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
        width:IOSurfaceGetWidth(surface) height:IOSurfaceGetHeight(surface) mipmapped:NO];
    desc.storageMode = MTLStorageModeShared;
    desc.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
    return [device newTextureWithDescriptor:desc iosurface:surface plane:0];
}

struct PortMessage {
    mach_msg_header_t header{};
    mach_msg_body_t body{};
    mach_msg_port_descriptor_t right{};
};

bool Receiver::open() {
    name_ = "ai.caliperapp.surface." + std::string(NSUUID.UUID.UUIDString.UTF8String);
    return bootstrap_check_in(bootstrap_port, name_.c_str(), &port_) == KERN_SUCCESS;
}

Receiver::~Receiver() {
    if (port_) mach_port_mod_refs(mach_task_self(), port_, MACH_PORT_RIGHT_RECEIVE, -1);
}

bool send_surface(mach_port_t destination, IOSurfaceRef surface) {
    PortMessage msg;
    msg.header.msgh_bits = MACH_MSGH_BITS(MACH_MSG_TYPE_COPY_SEND, 0) | MACH_MSGH_BITS_COMPLEX;
    msg.header.msgh_size = sizeof(msg);
    msg.header.msgh_remote_port = destination;
    msg.body.msgh_descriptor_count = 1;
    msg.right.name = IOSurfaceCreateMachPort(surface);
    msg.right.disposition = MACH_MSG_TYPE_COPY_SEND;
    msg.right.type = MACH_MSG_PORT_DESCRIPTOR;
    if (!msg.right.name) return false;
    const auto status = mach_msg(&msg.header, MACH_SEND_MSG, sizeof(msg), 0,
                                 MACH_PORT_NULL, MACH_MSG_TIMEOUT_NONE, MACH_PORT_NULL);
    mach_port_deallocate(mach_task_self(), msg.right.name);
    return status == KERN_SUCCESS;
}

IOSurfaceRef Receiver::take(uint32_t expected_id) {
    struct { PortMessage msg; mach_msg_max_trailer_t trailer; } received{};
    auto& msg = received.msg;
    if (mach_msg(&msg.header, MACH_RCV_MSG | MACH_RCV_TIMEOUT, 0, sizeof(received),
                 port_, 0, MACH_PORT_NULL) != KERN_SUCCESS) return nullptr;
    IOSurfaceRef surface = nullptr;
    if ((msg.header.msgh_bits & MACH_MSGH_BITS_COMPLEX) && msg.header.msgh_size == sizeof(msg)
        && msg.body.msgh_descriptor_count == 1 && msg.right.type == MACH_MSG_PORT_DESCRIPTOR)
        surface = IOSurfaceLookupFromMachPort(msg.right.name);
    mach_msg_destroy(&msg.header);
    if (surface && IOSurfaceGetID(surface) != expected_id) {
        CFRelease(surface);
        return nullptr;
    }
    return surface;
}
} // namespace caliper_surface
