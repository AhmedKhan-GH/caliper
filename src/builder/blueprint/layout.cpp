// The layout that a blueprint draws (layout.h).
#include <caliper_builder/blueprint/layout.h>

#include <utility>

namespace caliper_builder {

using blueprint::LayoutNode;

std::optional<LayoutNode> effective_layout(const blueprint::Blueprint& s) {
    if (s.layout) return s.layout;
    // The panels as version 0 places them: one alone, or a vertical split.
    std::optional<LayoutNode> panels;
    if (s.panels.size() == 1) {
        panels = LayoutNode::of_panel(s.panels[0].id);
    } else if (!s.panels.empty()) {
        LayoutNode split;
        split.kind = LayoutNode::Kind::split;
        split.split = blueprint::SplitDirection::vertical;
        for (const auto& p : s.panels) split.children.push_back(LayoutNode::of_panel(p.id));
        panels = std::move(split);
    }
    if (s.controls.empty()) return panels;
    // Version 1: one row of the controls in declaration order, under the panels.
    std::optional<LayoutNode> row;
    if (s.controls.size() == 1) {
        row = LayoutNode::of_panel(s.controls[0].id);
    } else {
        LayoutNode split;
        split.kind = LayoutNode::Kind::split;
        split.split = blueprint::SplitDirection::horizontal;
        for (const auto& c : s.controls) split.children.push_back(LayoutNode::of_panel(c.id));
        row = std::move(split);
    }
    if (!panels) return row;
    LayoutNode root;
    root.kind = LayoutNode::Kind::split;
    root.split = blueprint::SplitDirection::vertical;
    root.children.push_back(std::move(*panels));
    root.children.push_back(std::move(*row));
    return root;
}

}  // namespace caliper_builder
