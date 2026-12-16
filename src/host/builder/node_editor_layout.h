#pragma once
// node_editor_layout.h: deterministic four-phase port-aware Sugiyama layered
// layout for NodeGraphModel, honoring saved Blueprint::x["node_editor"]["pos"]
// overrides when present (design/node-editor.md).
#include "builder/node_editor_model.h"

#include <nlohmann/json.hpp>

#include <cstddef>
#include <map>
#include <string>
#include <string_view>
#include <vector>

namespace caliper_host {

struct NodeLayoutMetrics {
    float node_width = 176.0f;
    float column_gap = 46.0f;
    float row_gap = 18.0f;
    float header_height = 46.0f;
    float pin_row_height = 22.0f;
    float note_row_height = 18.0f;
    float footer_pad = 16.0f;
    float margin_x = 16.0f;
    float margin_y = 18.0f;
    float band_gap = 36.0f;  // vertical separation before a large disconnected state band

    static NodeLayoutMetrics for_text_scale(float text_scale);
};

struct NodePlacement {
    std::string key;
    float x = 0.0f;
    float y = 0.0f;
    float width = 0.0f;
    float height = 0.0f;
    int column = 0;
    bool from_saved = false;
};

struct NodeGraphLayout {
    std::vector<NodePlacement> placements;  // aligned 1:1 with NodeGraphModel::nodes
    std::map<std::string, size_t> index;
    float min_x = 0.0f;
    float min_y = 0.0f;
    float max_x = 0.0f;
    float max_y = 0.0f;
    int columns = 0;
    size_t dummy_nodes = 0;     // virtual routing vertices inserted on multi-rank edges
    size_t edge_crossings = 0;  // port-aware bilayer crossing count of the final ordering

    const NodePlacement* find(std::string_view key) const;
};

// Computes non-overlapping deterministic left-to-right Sugiyama layered
// coordinates for `graph`. Saved coordinates in
// `blueprint_x["node_editor"]["pos"][key]` override auto-layout for those
// nodes while unpositioned nodes receive clean placements.
NodeGraphLayout compute_node_graph_layout(const NodeGraphModel& graph, const nlohmann::json& blueprint_x,
                                          const NodeLayoutMetrics& metrics = {});

}  // namespace caliper_host
