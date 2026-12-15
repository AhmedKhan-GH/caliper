#pragma once
// node_editor_edit.h: pure Blueprint v4 edit planner for the M19 Node Editor
// (design/node-editor.md).
//
// Translates interactive graph gestures — pin-to-pin wire creation, wire
// disconnection, node creation, node deletion, drag position persistence in
// Blueprint::x["node_editor"], and Auto Layout — into CommandInvocation plans
// that BuilderPane validates and executes through caliper_builder::Session.
#include "builder/node_editor_model.h"

#include <caliper_builder/blueprint/blueprint.h>
#include <caliper_builder/blueprint/validate.h>
#include <caliper_builder/commands/command.h>
#include <caliper_builder/error.h>

#include <nlohmann/json.hpp>

#include <cstdint>
#include <map>
#include <string>
#include <utility>
#include <vector>

namespace caliper_host {

struct NodeEditPlan {
    std::vector<caliper_builder::CommandInvocation> commands;
    caliper_builder::Error refusal;
    std::string focus_panel;
    std::string focus_source;
    std::string select_node;

    bool ok() const { return !refusal && !commands.empty(); }
};

struct NodeAddRequest {
    enum class Kind {
        source_catalog,     // arg = catalog_id (e.g. "table:metrics")
        source_from,        // arg = parent blueprint source id
        source_sql,         // arg = optional SQL SELECT (defaults to "SELECT 1 AS x, 1 AS y")
        state,              // arg = "number" | "integer" | "boolean" | "text" | "range"
        control_slider,     // arg = "" (value) or state_id ("state:<id>")
        control_button,     // arg = target (defaults to "run:pause")
        control_transport,  // arg = "cursor"
        panel,              // arg = primitive name ("text", "ui", "scene", "series", ...)
        piece,              // arg = "<from>/<name>@<version>"
        entity,             // arg = draw kind ("points" | "lines" | "surface")
    };

    Kind kind = Kind::panel;
    std::string arg;
    std::string target_panel;  // optional explicit panel id for piece or entity
};

struct NodePieceOption {
    std::string key;           // "<from>/<name>@<version>"
    std::string label;         // "<name>@<version> (<from>)"
    std::string from;          // "library" | "workspace" | "inline"
    std::string name;
    std::uint32_t version = 1;
    bool has_draw = false;
    bool has_ui = false;
    std::vector<std::string> inputs;
};

struct NodeEditContext {
    const caliper_builder::blueprint::Blueprint& blueprint;
    const NodeGraphModel& model;
    caliper_builder::blueprint::SourceResolver resolver;
    const nlohmann::json* piece_list_result = nullptr;
    std::vector<std::string> available_catalog_ids;
    std::string focused_panel;
};

// Collects all library, workspace, and inline pieces eligible for "+ Add -> Piece"
// (excluding internal Component Kit panel_* / control_* stock pieces).
std::vector<NodePieceOption> collect_addable_pieces(const caliper_builder::blueprint::Blueprint& blueprint,
                                                    const nlohmann::json* piece_list_result = nullptr);

// Pure helpers for Blueprint::x["node_editor"] persistence and Auto Layout.
bool blueprint_has_node_editor_layout(const caliper_builder::blueprint::Blueprint& blueprint);

caliper_builder::blueprint::Blueprint blueprint_with_node_positions(
    const caliper_builder::blueprint::Blueprint& blueprint,
    const std::map<std::string, std::pair<double, double>>& moved_positions);

caliper_builder::blueprint::Blueprint blueprint_without_node_editor_layout(
    const caliper_builder::blueprint::Blueprint& blueprint);

NodeEditPlan plan_commit_node_positions(const caliper_builder::blueprint::Blueprint& blueprint,
                                        const std::map<std::string, std::pair<double, double>>& moved_positions);

NodeEditPlan plan_auto_layout(const caliper_builder::blueprint::Blueprint& blueprint);

class NodeEditPlanner {
public:
    explicit NodeEditPlanner(NodeEditContext ctx);

    // Plans connecting an output pin (from_node, from_port) to an input pin
    // (to_node, to_port) across all 8 Blueprint v4 edge mechanisms (including the
    // compound catalog -> panel source.add + panel.patch gesture).
    NodeEditPlan plan_connect(const std::string& from_node, const std::string& from_port, const std::string& to_node,
                              const std::string& to_port) const;

    // Plans disconnecting one existing graph edge.
    NodeEditPlan plan_disconnect(const GraphEdge& edge) const;

    // Plans disconnecting one or more existing graph edges in one atomic plan.
    NodeEditPlan plan_disconnect_many(const std::vector<GraphEdge>& edges) const;

    // Plans deleting a single blueprint node (panel, control, source, state,
    // program, or scene entity). Virtual nodes (catalog, state:cursor) are refused.
    NodeEditPlan plan_delete_node(const std::string& node_key) const;

    // Plans deleting one or more selected nodes in dependency-safe order
    // (entities -> programs -> panels -> controls -> sources -> states).
    NodeEditPlan plan_delete_nodes(const std::vector<std::string>& node_keys) const;

    // Plans creating a new node with collision-free IDs and valid minimal bindings.
    NodeEditPlan plan_add_node(const NodeAddRequest& req) const;

private:
    NodeEditContext ctx_;
};

}  // namespace caliper_host
