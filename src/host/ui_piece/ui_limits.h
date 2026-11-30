#pragma once

#include <cstddef>
#include <cstdint>

namespace caliper_ui {
namespace limits {

inline constexpr std::size_t kSourceBytesMax = 65536;
inline constexpr std::size_t kMemoryBytesMax = 8388608;
inline constexpr std::uint64_t kStepsMax = 100000;
inline constexpr double kFrameMsDefault = 4.0;
inline constexpr double kFrameMsMax = 16.0;
inline constexpr double kTypeCheckMsMax = 500.0;
inline constexpr std::size_t kWidgetsMax = 512;
inline constexpr std::size_t kPlotPointsMax = 65536;
inline constexpr std::size_t kCommandsPerFrameMax = 8;

}  // namespace limits
}  // namespace caliper_ui
