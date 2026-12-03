#pragma once

#import <IOSurface/IOSurface.h>
#import <Metal/Metal.h>
#include <mach/mach.h>
#include <string>

namespace caliper_surface {

id<MTLTexture> make_texture(id<MTLDevice> device, IOSurfaceRef surface);
IOSurfaceRef create_surface(size_t width, size_t height) CF_RETURNS_RETAINED;

// Only the send right for the new surface crosses Mach. Input, frame requests,
// and replies all use the inherited socket pair.
class Receiver {
public:
    ~Receiver();
    bool open();
    const std::string& name() const { return name_; }
    IOSurfaceRef take(uint32_t expected_id) CF_RETURNS_RETAINED;
private:
    mach_port_t port_ = MACH_PORT_NULL;
    std::string name_;
};

bool send_surface(mach_port_t destination, IOSurfaceRef surface);

} // namespace caliper_surface
