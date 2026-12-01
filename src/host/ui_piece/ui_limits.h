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
inline constexpr std::size_t kInputTextBytesMax = 4096;
inline constexpr std::size_t kTableColumnsMax = 256;
inline constexpr std::size_t kChoiceItemsMax = 1024;
inline constexpr std::size_t kCanvasPrimitivesMax = 65536;
inline constexpr std::size_t kCanvasTransformDepthMax = 64;
inline constexpr std::size_t kCanvasPathPointsMax = 16384;
inline constexpr std::size_t kTensorValuesMax = 65536;
inline constexpr std::size_t kTableRowsMax = 1024;
inline constexpr std::size_t kResourceElementsMax = 4096;
inline constexpr std::size_t kHeatmapCellsMax = 65536;
inline constexpr std::size_t kImagePixelsMax = 16384;
inline constexpr std::size_t kCmdArrayValuesMax = 16384;
inline constexpr std::size_t kSceneViewsMax = 8;
inline constexpr std::size_t kScenePointsMax = 65536;

}  // namespace limits
}  // namespace caliper_ui
