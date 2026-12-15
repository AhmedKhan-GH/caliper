#pragma once
// node_editor_model.h: pure read-only projection of a Blueprint v4 document
// into typed graph nodes, pins, and directed edges (design/node-editor.md).
//
// Reads caliper_builder::blueprint::Blueprint directly with zero mutation,
// zero Session commands, and deterministic integer IDs for imnodes.
#include <caliper_builder/blueprint/blueprint.h>

#include <nlohmann/json.hpp>

#include <cstdint>
#include <functional>
#include <map>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace caliper_host {

enum class NodeCategory {
    catalog,
    source,
    state,
    control,
    program,
    piece,
    panel,
    entity,
};

const char* node_category_label(NodeCategory category);
const char* node_category_badge(NodeCategory category);

enum class PinDirection {
    input,
    output,
};

enum class PinKind {
    data,
    program,
    state_write,
    reference,
};

enum class EdgeKind {
    catalog_origin,
    source_chain,
    program_input,
    live_bridge,
    program_panel,
    panel_bind,
    state_write,
    reference,
};

const char* edge_kind_label(EdgeKind kind);

struct NodePin {
    std::string port;        // stable pin port within node (e.g. "out", ".loss", "step[0].index", "program")
    std::string label;       // concise display text
    std::string detail;      // tooltip detail (type, slot, value, field)
    PinDirection direction = PinDirection::input;
    PinKind kind = PinKind::data;
    int imnodes_id = 0;      // deterministic positive unique ID
};

struct GraphNode {
    std::string key;                 // stable key: "catalog:<cid>", "source:<id>", "state:<id>", "control:<id>",
                                     //             "program:<id>", "panel:<id>", "entity:<panel>/<path>"
    std::string blueprint_id;        // underlying blueprint id or catalog id
    std::string parent_panel_id;     // non-empty for entity nodes
    NodeCategory category = NodeCategory::source;
    std::string title;
    std::string subtitle;            // compact badge text (primitive, piece@ver, kind, catalog prefix)
    std::vector<std::string> notes;  // static info lines (history, transforms, SQL, limits, target)
    std::string tooltip;             // multi-line hover summary
    std::vector<NodePin> inputs;
    std::vector<NodePin> outputs;
    int imnodes_id = 0;
    int static_attr_id = 0;          // deterministic static attribute ID for body notes
    size_t declaration_order = 0;

    const NodePin* find_pin(std::string_view port, PinDirection dir) const;
};

struct GraphEdge {
    std::string key;            // stable deterministic key
    EdgeKind kind = EdgeKind::panel_bind;
    std::string from_node;      // GraphNode::key
    std::string from_port;      // NodePin::port (output)
    std::string to_node;        // GraphNode::key
    std::string to_port;        // NodePin::port (input)
    std::string field_summary;  // blueprint field updated on connect/disconnect (e.g. "Panel::bind.y")
    int from_pin_id = 0;
    int to_pin_id = 0;
    int imnodes_id = 0;
};

struct NodePinRef {
    size_t node_index = 0;
    size_t pin_index = 0;
    PinDirection direction = PinDirection::input;
};

struct NodeGraphModel {
    std::vector<GraphNode> nodes;
    std::vector<GraphEdge> edges;
    std::map<std::string, size_t> node_index;
    std::map<int, size_t> node_by_id;
    std::map<int, size_t> edge_by_id;
    std::map<int, NodePinRef> pin_by_id;

    const GraphNode* find_node(std::string_view key) const;
    const GraphNode* find_node_by_id(int imnodes_id) const;
    const GraphEdge* find_edge_by_id(int imnodes_id) const;
    bool find_pin_by_id(int imnodes_id, const GraphNode** out_node, const NodePin** out_pin) const;
    bool has_edge(std::string_view from_node, std::string_view from_port, std::string_view to_node,
                  std::string_view to_port) const;
    size_t count_category(NodeCategory category) const;
    size_t count_edges(EdgeKind kind) const;
};

// Optional reflected piece metadata supplied to build_node_graph().
struct PieceMetadata {
    std::vector<std::string> inputs;
    std::vector<std::string> params;
    std::vector<std::pair<std::string, std::string>> published_resources;  // (resource_id, kind)
    bool has_draw = false;
    bool has_ui = false;
};

using PieceMetaLookup = std::function<std::optional<PieceMetadata>(const caliper_builder::blueprint::PieceRef&)>;

// Looks up piece metadata from inline Blueprint::pieces, built-in PieceLibrary,
// and an optional cached `piece.list` result JSON (as held by BuilderPane).
PieceMetaLookup make_default_piece_lookup(const caliper_builder::blueprint::Blueprint& blueprint,
                                          const nlohmann::json* piece_list_result = nullptr);

// Projects any Blueprint v4 into a deterministic NodeGraphModel.
NodeGraphModel build_node_graph(const caliper_builder::blueprint::Blueprint& blueprint,
                                const PieceMetaLookup& piece_lookup = {});

}  // namespace caliper_host
