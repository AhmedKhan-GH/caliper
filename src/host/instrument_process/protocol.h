#pragma once

#include <caliper/abi.h>
#include <cstdint>

namespace caliper_surface {

// Each local datagram is one message. Both executables come from the same build.
enum class Kind : uint32_t { pointer, button, wheel, key, text, focus, frame };
struct Request {
    Kind kind{};
    uint32_t code{};   // button, ImGui key, Unicode scalar, focus flag or frame slot
    float x{}, y{};   // position, wheel delta, key state/value or logical surface size
    float scale_x{}, scale_y{};
    CaliperFrameInfo frame{};
};

struct Ready {
    uint32_t slot{};
    uint32_t surface_id{};  // identifies the right sent on allocation
    bool new_surface{};
};

} // namespace caliper_surface
