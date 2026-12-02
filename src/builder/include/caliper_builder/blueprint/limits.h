#pragma once
// UI lint thresholds for blueprints (docs/agents/instrument-design.md).
#include <cstddef>

namespace caliper_builder::blueprint::limits {

inline constexpr std::size_t kLintPanelsMax = 4;
inline constexpr std::size_t kLintStockPanelsMax = 2;

}  // namespace caliper_builder::blueprint::limits
