#pragma once
// node_editor_draw.h: Sternbild-styled read-only imnodes view and mode strip
// for BuilderPane (design/node-editor.md).
#include "builder/builder_pane_layout.h"
#include "builder/node_editor_layout.h"
#include "builder/node_editor_model.h"

#include <caliper_builder/blueprint/blueprint.h>

#include <nlohmann/json.hpp>

#include <cstdint>
#include <functional>
#include <map>
#include <string>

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
    std::string synced_pane_focus;

    NodeEditorState() = default;
    ~NodeEditorState();
    NodeEditorState(const NodeEditorState&) = delete;
    NodeEditorState& operator=(const NodeEditorState&) = delete;

    void reset_view();
    void ensure_projected(const caliper_builder::blueprint::Blueprint& blueprint, const std::string& canonical_text,
                          const nlohmann::json* piece_list_result, std::uint64_t pieces_revision, float text_scale);
};

struct NodeEditorBarResult {
    BlueprintRect body;
    bool set_graph_mode = false;
    bool next_graph_mode = false;
    bool reset_view = false;
};

// Draws the compact Canvas / Graph mode bar at the top of `canvas_rect` when
// CALIPER_NODE_EDITOR is enabled, returning the remaining canvas body rectangle.
NodeEditorBarResult draw_node_editor_mode_bar(const BlueprintRect& canvas_rect, const BlueprintLook& look,
                                              bool graph_mode, size_t node_count, size_t edge_count,
                                              std::map<std::string, BlueprintRect>& items);

struct NodeEditorCallbacks {
    std::function<void(const std::string& panel_id)> focus_panel;
    std::function<void(const std::string& source_key)> focus_source;
    std::function<void()> clear_focus;
};

// Draws the read-only imnodes graph inside `body_rect`, syncing selection to
// BuilderPane focus and recording `graph:node:<key>` and `graph:pin:<key>:<port>`
// screen rectangles in `items`.
void draw_node_editor_graph(NodeEditorState& state, const caliper_builder::blueprint::Blueprint* blueprint,
                            const std::string& canonical_text, const nlohmann::json* piece_list_result,
                            std::uint64_t pieces_revision, const BlueprintRect& body_rect, const BlueprintLook& look,
                            const std::string& current_focus_panel, const std::string& current_focus_source,
                            const NodeEditorCallbacks& callbacks, std::map<std::string, BlueprintRect>& items);

}  // namespace caliper_host
