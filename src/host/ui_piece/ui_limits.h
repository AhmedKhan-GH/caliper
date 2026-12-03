#pragma once

#include <cstddef>
#include <cstdint>

namespace caliper_ui {
namespace limits {

inline constexpr std::size_t kSourceBytesMax = 262144;
inline constexpr std::size_t kMemoryBytesMax = 67108864;
inline constexpr std::uint64_t kStepsMax = 16000000;
inline constexpr double kFrameMsDefault = 4.0;
inline constexpr double kFrameMsMax = 16.0;
inline constexpr double kQualityFrameMs = 16.0;
inline constexpr double kRunawayFrameMs = 100.0;
inline constexpr double kTypeCheckMsMax = 500.0;
inline constexpr std::size_t kWidgetsMax = 262144;
inline constexpr std::size_t kPlotPointsMax = 1048576;
inline constexpr std::size_t kCommandsPerFrameMax = 256;
inline constexpr std::size_t kInputTextBytesMax = 4096;
inline constexpr std::size_t kTableColumnsMax = 256;
inline constexpr std::size_t kChoiceItemsMax = 1024;
inline constexpr std::size_t kCanvasPrimitivesMax = 200000;
inline constexpr std::size_t kCanvasTransformDepthMax = 16384;
inline constexpr std::size_t kCanvasPathPointsMax = 524288;
inline constexpr std::size_t kCanvasSubpathsMax = 3072;
inline constexpr std::size_t kTensorValuesMax = 1048576;
inline constexpr std::size_t kTableRowsMax = 262144;
inline constexpr std::size_t kResourceElementsMax = 131072;
inline constexpr std::size_t kPickMaskBytesMax = 8388608;
inline constexpr std::size_t kHeatmapCellsMax = 1048576;
inline constexpr std::size_t kImagePixelsMax = 1048576;
inline constexpr std::size_t kCmdArrayValuesMax = 262144;
inline constexpr std::size_t kCmdBufferBytesMax = 16777216;
inline constexpr std::size_t kSceneViewsMax = 32;
inline constexpr std::size_t kScenePointsMax = 1048576;
inline constexpr std::size_t kAnimChannelsMax = 262144;
inline constexpr std::size_t kAreaDepthMax = 32;
inline constexpr std::size_t kSourceTextureSideMax = 8192;
inline constexpr std::size_t kSourceTextureTexelsMax = 16777216;
inline constexpr std::size_t kSourceScenePointsMax = 4194304;
inline constexpr std::size_t kGestureLassoVerticesMax = 32768;

// Static UI lint thresholds (docs/agents/instrument-design.md).
inline constexpr double kLintTextSizeMinPx = 9.0;
inline constexpr double kLintTextSizeMaxPx = 72.0;
inline constexpr std::size_t kLintUnconditionalPlotsMax = 2;
inline constexpr std::size_t kLintRunMutationCmdsMax = 2;
inline constexpr std::size_t kLintFadersWithoutViewMax = 2;
inline constexpr std::size_t kLintBakedNumericLiteralsMax = 128;

// Rendered UI layout lint thresholds (docs/agents/instrument-design.md).
inline constexpr double kLintTextClipTolerancePx = 2.0;
inline constexpr double kLintTextOverlapRatioMin = 0.25;
// Warmup matches the exemplar soak. The sample window is a bounded check,
// not a proof that every possible long-term allocation pattern is bounded.
inline constexpr int kLintHeapSampleFrames = 20;
inline constexpr int kLintHeapSamples = 4;
inline constexpr std::size_t kLintHeapDriftBytes = 2048;

}  // namespace limits
}  // namespace caliper_ui
