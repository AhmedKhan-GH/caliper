#pragma once

#include <caliper/abi.h>
#include "host_services.h"
#include <cstdint>

namespace caliper_surface {

inline bool serves(const char* id) {
    return caliper_host::services_get(id) != nullptr;
}

// Fixed records over the inherited local stream. Both programs ship together.
enum class Kind : uint32_t { accept_service, pointer, button, wheel, key, text, focus, reset_input, frame };
struct Request {
    Kind kind{};
    uint32_t code{};
    float x{}, y{};
    float scale_x{}, scale_y{};
    CaliperFrameInfo frame{};
};

enum class ReplyKind : uint32_t { service, started, ready, fault };
struct Reply {
    ReplyKind kind{};
    uint32_t slot{};
    uint32_t surface_id{};  // nonzero when a new Mach right precedes this reply
    uint32_t captures_escape{};
    char text[256]{};  // estimate for a diagnostic or service name; long names are refused
};

} // namespace caliper_surface
