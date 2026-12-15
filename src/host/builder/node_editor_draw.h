#pragma once
// node_editor_draw.h: Sternbild-styled interactive imnodes view, editing mode
// strip, Add Node / context menus, and drag-persistence state for BuilderPane
// (design/node-editor.md).
#include "builder/builder_pane_layout.h"
#include "builder/node_editor_edit.h"
#include "builder/node_editor_layout.h"
#include "builder/node_editor_live.h"
#include "builder/node_editor_model.h"

#include <caliper_builder/blueprint/blueprint.h>

#include <nlohmann/json.hpp>

#include <cstdint>
#include <functional>
#include <map>
#include <string>
#include <utility>
#include <vector>

struct ImNodesContext;
struct ImNodesEditorContext;

namespace caliper_host {

struct BlueprintLook;

// Owned by BuilderPane::Draw: lazily creates imnodes contexts on first graph
// draw and destroys them cleanly in ~NodeEditorState().
struct NodeEditorState {
    ImNodesContext* ctx = nullptr;
    ImNodesEditorContext* editor = nullptr;

    std::string cached_text;
    std::uint64_t cached_document_id = ~std::uint64_t(0);
    std::string cached_open_id;
    std::uint64_t cached_pieces_revision = ~std::uint64_t(0);
    float cached_text_scale = 0.0f;
    NodeGraphModel model;
    NodeGraphLayout layout;

    bool layout_applied = false;
    bool needs_fit = true;
    bool pending_selection_clear = false;
    bool user_modified_view = false;
    bool has_fitted_pan = false;
    float fitted_pan_x = 0.0f;
    float fitted_pan_y = 0.0f;
    int last_selected_node_id = 0;
    std::string selected_node_key;
    std::vector<std::string> selected_node_keys;
    std::vector<std::string> selected_link_keys;
    std::string synced_pane_focus;

    // Drag tracking: records grid-space coordinates applied to imnodes so pure
    // click selection emits zero commands while mouse release after a >0.5 px
    // drag commits updated coordinates to Blueprint::x["node_editor"] once.
    std::map<std::string, std::pair<float, float>> baseline_grid_pos;
    bool dragging_nodes = false;

    // Popup & post-add selection state.
    bool open_add_popup_next = false;
    float add_popup_x = 0.0f;
    float add_popup_y = 0.0f;
    std::string context_node_key;
    int context_link_id = 0;
    std::string pending_select_node;
    std::size_t live_active_wire_count = 0;

    NodeEditorState() = default;
    ~NodeEditorState();
    NodeEditorState(const NodeEditorState&) = delete;
    NodeEditorState& operator=(const NodeEditorState&) = delete;

    void reset_view();
    void ensure_projected(const caliper_builder::blueprint::Blueprint& blueprint, const std::string& canonical_text,
                          const nlohmann::json* piece_list_result, std::uint64_t pieces_revision, float text_scale,
                          std::uint64_t document_id = 0, const std::string& open_id = {});
};

struct NodeEditorBarResult {
    BlueprintRect body;
    bool set_graph_mode = false;
    bool next_graph_mode = false;
    bool reset_view = false;
    bool open_add_menu = false;
    bool auto_layout = false;
};

// Draws the compact Canvas / Graph mode bar at the top of `canvas_rect` when
// CALIPER_NODE_EDITOR is enabled, returning the remaining canvas body rectangle.
NodeEditorBarResult draw_node_editor_mode_bar(const BlueprintRect& canvas_rect, const BlueprintLook& look,
                                              bool graph_mode, size_t node_count, size_t edge_count,
                                              std::map<std::string, BlueprintRect>& items,
                                              bool has_saved_layout = false,
                                              const NodeEditorLiveSnapshot* live = nullptr);

struct NodeEditorCallbacks {
    std::function<void(const std::string& panel_id)> focus_panel;
    std::function<void(const std::string& source_key)> focus_source;
    std::function<void()> clear_focus;
    std::function<bool(const std::string& from_node, const std::string& from_port, const std::string& to_node,
                       const std::string& to_port)>
        connect_pins;
    std::function<bool(const GraphEdge& edge)> disconnect_edge;
    std::function<bool(const std::vector<std::string>& node_keys)> delete_nodes;
    std::function<bool(const std::map<std::string, std::pair<double, double>>& positions)> commit_positions;
    std::function<bool(const NodeAddRequest& req)> add_node;
    std::function<bool(const std::string& state_id, const nlohmann::json& value)> set_live_state;
    std::function<bool(const std::string& control_id, const nlohmann::json& value)> set_live_control;
    std::function<bool(const std::string& control_id)> trigger_live_control;
    std::vector<std::string> catalog_ids;
};

// Draws the interactive imnodes graph inside `body_rect`, syncing selection to
// BuilderPane focus, routing wire/node/drag edits through `callbacks`, rendering
// live telemetry and inline controls from `live`, and recording `graph:node:<key>`,
// `graph:pin:<key>:<port>`, `graph:edge:...`, and `graph:live:...` screen
// rectangles in `items`.
void draw_node_editor_graph(NodeEditorState& state, const caliper_builder::blueprint::Blueprint* blueprint,
                            const std::string& canonical_text, const nlohmann::json* piece_list_result,
                            std::uint64_t pieces_revision, const BlueprintRect& body_rect, const BlueprintLook& look,
                            const std::string& current_focus_panel, const std::string& current_focus_source,
                            const NodeEditorCallbacks& callbacks, std::map<std::string, BlueprintRect>& items,
                            std::uint64_t document_id = 0, const std::string& open_id = {},
                            const NodeEditorLiveSnapshot* live = nullptr);

}  // namespace caliper_host
