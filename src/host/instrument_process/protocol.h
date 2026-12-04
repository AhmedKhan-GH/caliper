#pragma once

#include <caliper/abi.h>
#include <caliper/services/device_v1.h>
#include <caliper/services/jobs_v1.h>
#include <caliper/services/log_v1.h>
#include <caliper/services/ui_v1.h>
#include <caliper/services/ui_v1_1.h>
#include <cstdint>
#include <string_view>

namespace caliper_surface {

inline bool serves(std::string_view id) {
    return id == CALIPER_UI_V1 || id == CALIPER_UI_V1_1 || id == CALIPER_LOG_V1 ||
           id == CALIPER_JOBS_V1 || id == CALIPER_DEVICE_V1;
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
