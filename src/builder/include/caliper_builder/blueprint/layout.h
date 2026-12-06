#pragma once
// The layout that a blueprint draws (design/blueprint-format.md). Apart from the blueprint
// commands (session/blueprint_edit.h, which includes this header), so that a page that only
// draws a blueprint needs none of the commands. layout.cpp defines it.
#include <caliper_builder/blueprint/blueprint.h>

#include <optional>

namespace caliper_builder {

// The layout a blueprint draws: its own, or the default of the format (one panel
// alone, or a vertical split of every panel in order); empty with no panels.
std::optional<blueprint::LayoutNode> effective_layout(const blueprint::Blueprint& blueprint);

}  // namespace caliper_builder
