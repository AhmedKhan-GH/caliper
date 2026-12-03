#pragma once

namespace caliper_live_views {

inline constexpr float kCameraClickTolerance = 2.0f;   // points from the press

// Whether a press whose pointer went at most sqrt(max_distance_sqr) points from the press was a click.
inline bool camera_press_is_click(float max_distance_sqr) {
    return max_distance_sqr <= kCameraClickTolerance * kCameraClickTolerance;
}

}  // namespace caliper_live_views
