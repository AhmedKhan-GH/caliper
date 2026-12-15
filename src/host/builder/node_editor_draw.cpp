// node_editor_draw.cpp: Sternbild-styled interactive imnodes rendering,
// editing mode bar, Add Node / context menus, wire editing, and drag
// persistence (node_editor_draw.h).
#include "builder/node_editor_draw.h"

#include "blueprint_runtime/blueprint_runtime.h"
#include "ui/sternbild_theme.h"

#include <imgui.h>
#include <imgui_internal.h>
#include <imnodes.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <set>
#include <vector>

namespace caliper_host {

namespace {

ImVec2 v2(float x, float y) { return ImVec2(x, y); }
BlueprintRect sr(const ImRect& r) { return {r.Min.x, r.Min.y, r.GetWidth(), r.GetHeight()}; }

float safe_text_scale(float text_scale) {
    return std::clamp(std::isfinite(text_scale) ? text_scale : 1.0f, 0.5f, 3.0f);
}

ImVec2 measure_text(ImFont* font, float size, const std::string& s) {
    ImFont* f = font ? font : ImGui::GetFont();
    return f->CalcTextSizeA(size, FLT_MAX, 0.0f, s.c_str(), s.c_str() + s.size());
}

std::string fit_text(ImFont* font, float size, const std::string& s, float max_w) {
    if (max_w <= 2.0f) return {};
    if (measure_text(font, size, s).x <= max_w) return s;
    const std::string dots = "\xE2\x80\xA6";
    if (measure_text(font, size, dots).x > max_w) return {};
    std::string t = s;
    while (!t.empty()) {
        t.pop_back();
        while (!t.empty() && ((unsigned char)t.back() & 0xC0) == 0x80) t.pop_back();
        if (measure_text(font, size, t + dots).x <= max_w) return t + dots;
    }
    return dots;
}

void draw_text(ImDrawList* dl, ImFont* font, float size, ImVec2 pos, ImU32 color, const std::string& s) {
    if (s.empty()) return;
    dl->AddText(font ? font : ImGui::GetFont(), size, v2(std::round(pos.x), std::round(pos.y)), color,
                s.c_str(), s.c_str() + s.size());
}

ImU32 mix_color(ImU32 base, ImU32 tint, float t) {
    const float w = std::clamp(t, 0.0f, 1.0f);
    const auto ch = [w](ImU32 a, ImU32 b, int shift) -> ImU32 {
        const float ca = static_cast<float>((a >> shift) & 0xFFu);
        const float cb = static_cast<float>((b >> shift) & 0xFFu);
        const int v = static_cast<int>(std::round(ca + (cb - ca) * w));
        return static_cast<ImU32>(std::clamp(v, 0, 255)) << shift;
    };
    return ch(base, tint, IM_COL32_R_SHIFT) | ch(base, tint, IM_COL32_G_SHIFT) | ch(base, tint, IM_COL32_B_SHIFT) |
           (0xFFu << IM_COL32_A_SHIFT);
}

ImU32 category_accent(NodeCategory cat, const BlueprintLook& look) {
    switch (cat) {
        case NodeCategory::catalog: return sternbild::col::other;
        case NodeCategory::source: return sternbild::col::vehicle;
        case NodeCategory::state: return sternbild::col::bird;
        case NodeCategory::control: return sternbild::col::bird;
        case NodeCategory::program: return sternbild::col::cat;
        case NodeCategory::piece: return sternbild::col::dog;
        case NodeCategory::panel: return look.accent;
        case NodeCategory::entity: return look.accent;
    }
    return look.accent;
}

ImU32 pin_color(PinKind kind, const BlueprintLook& look) {
    switch (kind) {
        case PinKind::data: return sternbild::col::vehicle;
        case PinKind::program: return sternbild::col::dog;
        case PinKind::state_write: return look.accent;
        case PinKind::reference: return sternbild::col::bird;
    }
    return look.secondary;
}

ImU32 edge_color(EdgeKind kind, const BlueprintLook& look) {
    switch (kind) {
        case EdgeKind::catalog_origin: return sternbild::with_alpha(sternbild::col::other, 220);
        case EdgeKind::source_chain: return sternbild::with_alpha(sternbild::col::vehicle, 230);
        case EdgeKind::program_input: return sternbild::with_alpha(sternbild::col::dog, 230);
        case EdgeKind::live_bridge: return sternbild::with_alpha(sternbild::col::cat, 235);
        case EdgeKind::program_panel: return sternbild::with_alpha(sternbild::col::dog, 240);
        case EdgeKind::panel_bind: return sternbild::with_alpha(sternbild::col::vehicle, 235);
        case EdgeKind::state_write: return sternbild::with_alpha(look.accent, 235);
        case EdgeKind::reference: return sternbild::with_alpha(sternbild::col::bird, 225);
    }
    return look.secondary;
}

ImNodesPinShape pin_shape(PinKind kind, bool connected) {
    switch (kind) {
        case PinKind::data: return connected ? ImNodesPinShape_CircleFilled : ImNodesPinShape_Circle;
        case PinKind::program: return connected ? ImNodesPinShape_QuadFilled : ImNodesPinShape_Quad;
        case PinKind::state_write:
        case PinKind::reference: return connected ? ImNodesPinShape_TriangleFilled : ImNodesPinShape_Triangle;
    }
    return ImNodesPinShape_CircleFilled;
}

// Frame-thread RAII guard that binds per-pane imnodes contexts and clears
// thread_local GImNodes on scope exit.
class ImNodesFrameScope {
public:
    ImNodesFrameScope(ImNodesContext* ctx, ImNodesEditorContext* editor) {
        ImNodes::SetImGuiContext(ImGui::GetCurrentContext());
        ImNodes::SetCurrentContext(ctx);
        ImNodes::EditorContextSet(editor);
    }
    ~ImNodesFrameScope() { ImNodes::SetCurrentContext(nullptr); }
    ImNodesFrameScope(const ImNodesFrameScope&) = delete;
    ImNodesFrameScope& operator=(const ImNodesFrameScope&) = delete;
};

void apply_sternbild_imnodes_style(const BlueprintLook& look) {
    ImNodesStyle& st = ImNodes::GetStyle();
    const float s = safe_text_scale(look.text_scale);
    st.GridSpacing = std::round(24.0f * s);
    st.NodeCornerRounding = 0.0f;  // Sternbild: square corners everywhere
    st.NodePadding = v2(std::round(10.0f * s), std::round(6.0f * s));
    st.NodeBorderThickness = 1.0f;
    st.LinkThickness = std::max(1.5f, std::round(2.0f * s));
    st.LinkLineSegmentsPerLength = 0.1f;
    st.LinkHoverDistance = std::round(8.0f * s);
    st.PinCircleRadius = std::round(4.0f * s);
    st.PinQuadSideLength = std::round(7.0f * s);
    st.PinTriangleSideLength = std::round(9.0f * s);
    st.PinLineThickness = 1.25f;
    st.PinHoverRadius = std::round(8.0f * s);
    st.PinOffset = 0.0f;
    st.MiniMapPadding = v2(std::round(6.0f * s), std::round(6.0f * s));
    st.MiniMapOffset = v2(std::round(10.0f * s), std::round(10.0f * s));
    st.Flags = ImNodesStyleFlags_NodeOutline | ImNodesStyleFlags_GridLines;

    st.Colors[ImNodesCol_GridBackground] = look.deep;
    st.Colors[ImNodesCol_GridLine] = sternbild::with_alpha(look.rule, 42);
    st.Colors[ImNodesCol_GridLinePrimary] = sternbild::with_alpha(look.rule, 84);
    st.Colors[ImNodesCol_NodeBackground] = look.plate;
    st.Colors[ImNodesCol_NodeBackgroundHovered] = look.plate_hover;
    st.Colors[ImNodesCol_NodeBackgroundSelected] = sternbild::col::selection_surface;
    st.Colors[ImNodesCol_NodeOutline] = look.rule;
    st.Colors[ImNodesCol_TitleBar] = mix_color(look.plate, look.accent, 0.22f);
    st.Colors[ImNodesCol_TitleBarHovered] = mix_color(look.plate_hover, look.accent, 0.34f);
    st.Colors[ImNodesCol_TitleBarSelected] = mix_color(sternbild::col::selection_surface, look.accent, 0.42f);
    st.Colors[ImNodesCol_Link] = sternbild::with_alpha(sternbild::col::vehicle, 220);
    st.Colors[ImNodesCol_LinkHovered] = look.text;
    st.Colors[ImNodesCol_LinkSelected] = look.accent;
    st.Colors[ImNodesCol_Pin] = sternbild::col::vehicle;
    st.Colors[ImNodesCol_PinHovered] = look.text;
    st.Colors[ImNodesCol_BoxSelector] = sternbild::with_alpha(sternbild::col::selection_mark, 32);
    st.Colors[ImNodesCol_BoxSelectorOutline] = sternbild::col::selection_mark;

    st.Colors[ImNodesCol_MiniMapBackground] = sternbild::with_alpha(look.ground, 220);
    st.Colors[ImNodesCol_MiniMapBackgroundHovered] = sternbild::with_alpha(look.ground, 240);
    st.Colors[ImNodesCol_MiniMapOutline] = look.rule;
    st.Colors[ImNodesCol_MiniMapOutlineHovered] = look.secondary;
    st.Colors[ImNodesCol_MiniMapNodeBackground] = sternbild::with_alpha(look.secondary, 150);
    st.Colors[ImNodesCol_MiniMapNodeBackgroundHovered] = look.text;
    st.Colors[ImNodesCol_MiniMapNodeBackgroundSelected] = look.accent;
    st.Colors[ImNodesCol_MiniMapNodeOutline] = look.rule;
    st.Colors[ImNodesCol_MiniMapLink] = sternbild::with_alpha(sternbild::col::vehicle, 160);
    st.Colors[ImNodesCol_MiniMapLinkSelected] = look.accent;
    st.Colors[ImNodesCol_MiniMapCanvas] = sternbild::with_alpha(sternbild::col::selection_mark, 34);
    st.Colors[ImNodesCol_MiniMapCanvasOutline] = sternbild::col::selection_mark;

    ImNodesIO& nio = ImNodes::GetIO();
    nio.EmulateThreeButtonMouse.Modifier = &ImGui::GetIO().KeyAlt;
    nio.LinkDetachWithModifierClick.Modifier = &ImGui::GetIO().KeyCtrl;
    nio.AltMouseButton = ImGuiMouseButton_Middle;
}

float mode_button_width(const BlueprintLook& look, const std::string& label) {
    const float pad_x = std::round(9.0f * safe_text_scale(look.text_scale));
    return std::round(2.0f * pad_x + measure_text(look.ui, look.ui_size, label).x);
}

bool mode_button(const BlueprintLook& look, const char* id, const ImRect& r, const std::string& label, bool active,
                 const char* tooltip = nullptr, bool enabled = true) {
    ImDrawList* dl = ImGui::GetWindowDrawList();
    ImGui::SetCursorScreenPos(r.Min);
    const bool clicked = ImGui::InvisibleButton(id, v2(std::max(1.0f, r.GetWidth()), std::max(1.0f, r.GetHeight())));
    const bool hovered = ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled);
    const bool held = ImGui::IsItemActive();

    ImU32 fill = active ? look.plate : 0;
    ImU32 outline = !enabled ? look.rule_faint : active ? look.accent : look.rule;
    ImU32 ink = !enabled ? look.faint : active ? look.text : look.secondary;
    if (enabled && held && hovered) {
        fill = look.text;
        ink = look.deep;
    } else if (enabled && hovered) {
        fill = look.plate_hover;
        ink = look.text;
    }
    if (fill) dl->AddRectFilled(r.Min, r.Max, fill);
    dl->AddRect(r.Min, r.Max, outline, 0.0f, 0, 1.0f);
    const ImVec2 ts = measure_text(look.ui, look.ui_size, label);
    draw_text(dl, look.ui, look.ui_size, v2(r.Min.x + (r.GetWidth() - ts.x) * 0.5f, r.Min.y + (r.GetHeight() - ts.y) * 0.5f),
              ink, label);
    if (hovered && tooltip && *tooltip) ImGui::SetTooltip("%s", tooltip);
    return enabled && clicked;
}

std::string pane_focus_to_node_key(const std::string& focus_panel, const std::string& focus_source) {
    if (!focus_panel.empty()) return "panel:" + focus_panel;
    if (!focus_source.empty()) {
        if (focus_source.rfind("blueprint:", 0) == 0) return "source:" + focus_source.substr(sizeof "blueprint:" - 1);
        return "catalog:" + focus_source;
    }
    return {};
}

bool is_deletable_node(const GraphNode& node) {
    if (node.category == NodeCategory::catalog) return false;
    if (node.category == NodeCategory::state &&
        node.blueprint_id == caliper_builder::blueprint::kCursorState)
        return false;
    return true;
}

void push_popup_style(const BlueprintLook& look) {
    ImGui::PushStyleVar(ImGuiStyleVar_PopupRounding, 0.0f);
    ImGui::PushStyleVar(ImGuiStyleVar_WindowBorderSize, 1.0f);
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, v2(6.0f, 6.0f));
    ImGui::PushStyleColor(ImGuiCol_PopupBg, look.plate);
    ImGui::PushStyleColor(ImGuiCol_Border, look.rule);
    ImGui::PushStyleColor(ImGuiCol_Text, look.text);
    ImGui::PushStyleColor(ImGuiCol_HeaderHovered, look.plate_hover);
    ImGui::PushStyleColor(ImGuiCol_Header, look.plate_hover);
}

void pop_popup_style() {
    ImGui::PopStyleColor(5);
    ImGui::PopStyleVar(3);
}

void draw_add_node_popup(const caliper_builder::blueprint::Blueprint& bp, const nlohmann::json* piece_list_result,
                         const NodeEditorCallbacks& callbacks, const BlueprintLook& look) {
    push_popup_style(look);
    if (ImGui::BeginPopup("##graph.add_popup")) {
        auto emit = [&](NodeAddRequest req) {
            if (callbacks.add_node) callbacks.add_node(req);
            ImGui::CloseCurrentPopup();
        };

        // 1. Source
        if (ImGui::BeginMenu("Source")) {
            std::vector<std::string> catalogs;
            std::set<std::string> seen_cat;
            for (const auto& cid : callbacks.catalog_ids)
                if (!cid.empty() && seen_cat.insert(cid).second) catalogs.push_back(cid);
            for (const auto& src : bp.sources)
                if (src.catalog && seen_cat.insert(*src.catalog).second) catalogs.push_back(*src.catalog);

            if (!catalogs.empty()) {
                ImGui::PushStyleColor(ImGuiCol_Text, look.secondary);
                ImGui::TextUnformatted("From Catalog");
                ImGui::PopStyleColor();
                const size_t limit = std::min<size_t>(catalogs.size(), 24);
                for (size_t i = 0; i < limit; ++i) {
                    if (ImGui::MenuItem(catalogs[i].c_str())) {
                        emit({NodeAddRequest::Kind::source_catalog, catalogs[i], {}});
                    }
                }
                ImGui::Separator();
            }
            if (!bp.sources.empty()) {
                ImGui::PushStyleColor(ImGuiCol_Text, look.secondary);
                ImGui::TextUnformatted("Derived From Source");
                ImGui::PopStyleColor();
                for (const auto& src : bp.sources) {
                    if (ImGui::MenuItem(src.id.c_str())) {
                        emit({NodeAddRequest::Kind::source_from, src.id, {}});
                    }
                }
                ImGui::Separator();
            }
            if (ImGui::MenuItem("SQL Query")) {
                emit({NodeAddRequest::Kind::source_sql, "", {}});
            }
            ImGui::EndMenu();
        }

        // 2. State
        if (ImGui::BeginMenu("State")) {
            if (ImGui::MenuItem("Number")) emit({NodeAddRequest::Kind::state, "number", {}});
            if (ImGui::MenuItem("Integer")) emit({NodeAddRequest::Kind::state, "integer", {}});
            if (ImGui::MenuItem("Boolean")) emit({NodeAddRequest::Kind::state, "boolean", {}});
            if (ImGui::MenuItem("Text")) emit({NodeAddRequest::Kind::state, "text", {}});
            if (ImGui::MenuItem("Range")) emit({NodeAddRequest::Kind::state, "range", {}});
            ImGui::EndMenu();
        }

        // 3. Control
        if (ImGui::BeginMenu("Control")) {
            if (ImGui::MenuItem("Slider (value)")) emit({NodeAddRequest::Kind::control_slider, "", {}});
            for (const auto& st : bp.states) {
                if (st.type == caliper_builder::blueprint::StateType::number ||
                    st.type == caliper_builder::blueprint::StateType::integer) {
                    const std::string lbl = "Slider -> " + st.id;
                    if (ImGui::MenuItem(lbl.c_str())) emit({NodeAddRequest::Kind::control_slider, st.id, {}});
                }
            }
            ImGui::Separator();
            if (ImGui::MenuItem("Button (run:pause)")) emit({NodeAddRequest::Kind::control_button, "run:pause", {}});
            if (ImGui::MenuItem("Transport (cursor)")) emit({NodeAddRequest::Kind::control_transport, "cursor", {}});
            ImGui::EndMenu();
        }

        // 4. Panel
        if (ImGui::BeginMenu("Panel")) {
            const struct {
                const char* label;
                const char* prim;
            } prims[] = {
                {"Text", "text"},       {"UI", "ui"},       {"Scene", "scene"},
                {"Series", "series"},   {"Heatmap", "heatmap"}, {"Points", "points"},
                {"Histogram", "histogram"}, {"Table", "table"}, {"Image", "image"},
            };
            for (const auto& item : prims) {
                if (ImGui::MenuItem(item.label)) emit({NodeAddRequest::Kind::panel, item.prim, {}});
            }
            ImGui::EndMenu();
        }

        // 5. Piece
        if (ImGui::BeginMenu("Piece")) {
            const std::vector<NodePieceOption> opts = collect_addable_pieces(bp, piece_list_result);
            if (opts.empty()) {
                ImGui::MenuItem("(No pieces available)", nullptr, false, false);
            } else {
                const size_t limit = std::min<size_t>(opts.size(), 32);
                for (size_t i = 0; i < limit; ++i) {
                    if (ImGui::MenuItem(opts[i].label.c_str())) {
                        emit({NodeAddRequest::Kind::piece, opts[i].key, {}});
                    }
                }
            }
            ImGui::EndMenu();
        }

        // 6. Scene Entity (enabled when a scene panel exists)
        bool has_scene_panel = false;
        for (const auto& p : bp.panels) {
            if (p.primitive == caliper_builder::blueprint::Primitive::scene) {
                has_scene_panel = true;
                break;
            }
        }
        if (ImGui::BeginMenu("Scene Entity", has_scene_panel)) {
            if (ImGui::MenuItem("Points")) emit({NodeAddRequest::Kind::entity, "points", {}});
            if (ImGui::MenuItem("Lines")) emit({NodeAddRequest::Kind::entity, "lines", {}});
            if (ImGui::MenuItem("Surface")) emit({NodeAddRequest::Kind::entity, "surface", {}});
            ImGui::EndMenu();
        }

        ImGui::EndPopup();
    }
    pop_popup_style();
}

}  // namespace

NodeEditorState::~NodeEditorState() {
    if (!ctx && !editor) return;
    ImNodesContext* prev = ImNodes::GetCurrentContext();
    if (ctx) ImNodes::SetCurrentContext(ctx);
    if (editor) {
        ImNodes::EditorContextFree(editor);
        editor = nullptr;
    }
    ImNodesContext* owned = ctx;
    if (ctx) {
        ImNodes::DestroyContext(ctx);
        ctx = nullptr;
    }
    if (prev && prev != owned) ImNodes::SetCurrentContext(prev);
    else ImNodes::SetCurrentContext(nullptr);
}

void NodeEditorState::reset_view() {
    layout_applied = false;
    needs_fit = true;
    user_modified_view = false;
    dragging_nodes = false;
}

void NodeEditorState::ensure_projected(const caliper_builder::blueprint::Blueprint& blueprint,
                                       const std::string& canonical_text, const nlohmann::json* piece_list_result,
                                       std::uint64_t pieces_revision, float text_scale, std::uint64_t document_id,
                                       const std::string& open_id) {
    const float safe_scale = safe_text_scale(text_scale);
    const bool switched_doc =
        !cached_text.empty() && (document_id != cached_document_id || open_id != cached_open_id);
    const bool first_or_switched = cached_text.empty() || switched_doc;
    const bool doc_changed = canonical_text != cached_text;
    const bool pieces_changed = pieces_revision != cached_pieces_revision;
    const bool scale_changed = std::fabs(safe_scale - cached_text_scale) > 1e-3f;
    if (!first_or_switched && !doc_changed && !pieces_changed && !scale_changed) return;

    cached_text = canonical_text;
    cached_document_id = document_id;
    cached_open_id = open_id;
    cached_pieces_revision = pieces_revision;
    cached_text_scale = safe_scale;

    model = build_node_graph(blueprint, make_default_piece_lookup(blueprint, piece_list_result));
    layout = compute_node_graph_layout(model, blueprint.x, NodeLayoutMetrics::for_text_scale(safe_scale));

    if (first_or_switched || scale_changed) {
        layout_applied = false;
        needs_fit = true;
        user_modified_view = false;
        dragging_nodes = false;
        last_selected_node_id = 0;
        selected_node_key.clear();
        selected_node_keys.clear();
        selected_link_keys.clear();
        synced_pane_focus.clear();
        if (switched_doc) pending_select_node.clear();
        pending_selection_clear = true;
    } else if (doc_changed) {
        // Same document updated (edit, drag commit, Undo, Redo, Auto Layout, or Agent):
        // re-apply node positions from layout immediately while keeping camera pan.
        layout_applied = false;
        dragging_nodes = false;
        if (!selected_node_key.empty() && !model.find_node(selected_node_key)) {
            last_selected_node_id = 0;
            selected_node_key.clear();
            synced_pane_focus.clear();
            pending_selection_clear = true;
        }
        selected_node_keys.erase(
            std::remove_if(selected_node_keys.begin(), selected_node_keys.end(),
                           [&](const std::string& k) { return !model.find_node(k); }),
            selected_node_keys.end());
        selected_link_keys.clear();
    } else if (pieces_changed && !user_modified_view) {
        layout_applied = false;
        needs_fit = true;
    }
}

NodeEditorBarResult draw_node_editor_mode_bar(const BlueprintRect& canvas_rect, const BlueprintLook& look,
                                              bool graph_mode, size_t node_count, size_t edge_count,
                                              std::map<std::string, BlueprintRect>& items, bool has_saved_layout) {
    NodeEditorBarResult res;
    const float s = safe_text_scale(look.text_scale);
    const float bar_h = std::round(28.0f * s);
    if (canvas_rect.h <= bar_h + 4.0f || canvas_rect.w <= 4.0f) {
        res.body = canvas_rect;
        return res;
    }
    const ImRect bar(v2(canvas_rect.x, canvas_rect.y), v2(canvas_rect.right(), canvas_rect.y + bar_h));
    res.body = {canvas_rect.x, canvas_rect.y + bar_h, canvas_rect.w, canvas_rect.h - bar_h};

    ImDrawList* dl = ImGui::GetWindowDrawList();
    dl->AddRectFilled(bar.Min, bar.Max, look.ground);
    dl->AddRectFilled(v2(bar.Min.x, bar.Max.y - 1.0f), bar.Max, look.rule);

    const float pad_x = std::round(8.0f * s);
    const float pad_y = std::round(4.0f * s);
    const float gap = std::round(6.0f * s);
    float x = bar.Min.x + pad_x;
    const float btn_top = bar.Min.y + pad_y;
    const float btn_bot = bar.Max.y - pad_y;

    const float cw = mode_button_width(look, "Canvas");
    const ImRect cr(v2(x, btn_top), v2(x + cw, btn_bot));
    if (mode_button(look, "##node_editor.canvas", cr, "Canvas", !graph_mode, "Switch to Canvas view")) {
        res.set_graph_mode = true;
        res.next_graph_mode = false;
    }
    items["bar:canvas"] = sr(cr);
    x += cw + gap;

    const float gw = mode_button_width(look, "Graph");
    const ImRect gr(v2(x, btn_top), v2(x + gw, btn_bot));
#ifdef __APPLE__
    const char* graph_tip = "Switch to Node Graph view (\xE2\x8C\x98G)";
#else
    const char* graph_tip = "Switch to Node Graph view (Ctrl+G)";
#endif
    if (mode_button(look, "##node_editor.graph", gr, "Graph", graph_mode, graph_tip)) {
        res.set_graph_mode = true;
        res.next_graph_mode = true;
    }
    items["bar:graph"] = sr(gr);
    x += gw + gap;

    if (graph_mode) {
        const float aw = mode_button_width(look, "+ Add");
        const ImRect ar(v2(x, btn_top), v2(x + aw, btn_bot));
        if (mode_button(look, "##node_editor.add", ar, "+ Add", false, "Add a node to the blueprint")) {
            res.open_add_menu = true;
        }
        items["graph:add"] = sr(ar);
        x += aw + gap;

        const float alw = mode_button_width(look, "Auto Layout");
        const ImRect alr(v2(x, btn_top), v2(x + alw, btn_bot));
        if (mode_button(look, "##node_editor.auto_layout", alr, "Auto Layout", false,
                        has_saved_layout ? "Clear saved node positions and restore column layout"
                                         : "Graph already uses automatic column layout",
                        has_saved_layout)) {
            res.auto_layout = true;
        }
        items["graph:auto_layout"] = sr(alr);
        x += alw + gap;

        const float rw = mode_button_width(look, "Reset View");
        const float right_edge = bar.Max.x - pad_x;
        const ImRect rr_btn(v2(std::max(x, right_edge - rw), btn_top), v2(right_edge, btn_bot));
        if (rr_btn.Min.x >= x && mode_button(look, "##node_editor.reset_view", rr_btn, "Reset View", false,
                                             "Fit graph camera pan")) {
            res.reset_view = true;
        }
        items["graph:reset_view"] = sr(rr_btn);

        char summary[128];
        std::snprintf(summary, sizeof summary, "%zu %s \xC2\xB7 %zu %s", node_count,
                      node_count == 1 ? "node" : "nodes", edge_count, edge_count == 1 ? "wire" : "wires");
        const float avail = rr_btn.Min.x - x - gap * 2.0f;
        if (avail > 20.0f) {
            const std::string text = fit_text(look.mono, look.mono_size, summary, avail);
            const ImVec2 ts = measure_text(look.mono, look.mono_size, text);
            draw_text(dl, look.mono, look.mono_size,
                      v2(rr_btn.Min.x - gap * 1.5f - ts.x, bar.Min.y + (bar.GetHeight() - ts.y) * 0.5f),
                      look.secondary, text);
        }
    }

    return res;
}

void draw_node_editor_graph(NodeEditorState& state, const caliper_builder::blueprint::Blueprint* blueprint,
                            const std::string& canonical_text, const nlohmann::json* piece_list_result,
                            std::uint64_t pieces_revision, const BlueprintRect& body_rect, const BlueprintLook& look,
                            const std::string& current_focus_panel, const std::string& current_focus_source,
                            const NodeEditorCallbacks& callbacks, std::map<std::string, BlueprintRect>& items,
                            std::uint64_t document_id, const std::string& open_id) {
    if (body_rect.w <= 2.0f || body_rect.h <= 2.0f) return;

    items["graph:canvas"] = body_rect;
    if (!blueprint) {
        if (!state.cached_text.empty()) {
            state.cached_text.clear();
            state.cached_document_id = ~std::uint64_t(0);
            state.cached_open_id.clear();
            state.last_selected_node_id = 0;
            state.selected_node_key.clear();
            state.selected_node_keys.clear();
            state.selected_link_keys.clear();
            state.synced_pane_focus.clear();
            state.pending_select_node.clear();
            state.baseline_grid_pos.clear();
            state.layout_applied = false;
            state.needs_fit = true;
            state.user_modified_view = false;
            state.has_fitted_pan = false;
            state.dragging_nodes = false;
            state.pending_selection_clear = true;
            if (state.ctx && state.editor) {
                ImNodesFrameScope scope(state.ctx, state.editor);
                ImNodes::ClearNodeSelection();
                ImNodes::ClearLinkSelection();
                state.pending_selection_clear = false;
            }
        }
        ImDrawList* dl = ImGui::GetWindowDrawList();
        const ImRect r(v2(body_rect.x, body_rect.y), v2(body_rect.right(), body_rect.bottom()));
        dl->AddRectFilled(r.Min, r.Max, look.deep);
        const std::string msg = "No blueprint open";
        const ImVec2 ts = measure_text(look.ui, look.ui_size, msg);
        draw_text(dl, look.ui, look.ui_size,
                  v2(r.Min.x + (r.GetWidth() - ts.x) * 0.5f, r.Min.y + (r.GetHeight() - ts.y) * 0.5f),
                  look.faint, msg);
        return;
    }

    state.ensure_projected(*blueprint, canonical_text, piece_list_result, pieces_revision, look.text_scale,
                           document_id, open_id);

    if (!state.ctx) {
        ImNodes::SetImGuiContext(ImGui::GetCurrentContext());
        state.ctx = ImNodes::CreateContext();
        state.editor = ImNodes::EditorContextCreate();
        ImNodes::SetCurrentContext(nullptr);
    }

    ImNodesFrameScope scope(state.ctx, state.editor);
    apply_sternbild_imnodes_style(look);

    if (state.pending_selection_clear) {
        ImNodes::ClearNodeSelection();
        ImNodes::ClearLinkSelection();
        state.pending_selection_clear = false;
    }

    const float s = safe_text_scale(look.text_scale);
    const NodeLayoutMetrics lm = NodeLayoutMetrics::for_text_scale(s);
    const ImNodesStyle& nst = ImNodes::GetStyle();
    const float inner_w = std::max(120.0f * s, lm.node_width - 2.0f * nst.NodePadding.x);

    // Apply layout positions before BeginNodeEditor() when the model, Undo/Redo,
    // Auto Layout, or Reset View requests it.
    if (!state.layout_applied) {
        state.baseline_grid_pos.clear();
        for (size_t i = 0; i < state.model.nodes.size(); ++i) {
            const GraphNode& node = state.model.nodes[i];
            const NodePlacement& pl = state.layout.placements[i];
            ImNodes::SetNodeGridSpacePos(node.imnodes_id, v2(pl.x, pl.y));
            state.baseline_grid_pos[node.key] = {pl.x, pl.y};
        }
        state.layout_applied = true;
    }
    if (state.needs_fit) {
        float pan_x = 0.0f;
        float pan_y = 0.0f;
        if (!state.model.nodes.empty()) {
            const float content_w = state.layout.max_x - state.layout.min_x;
            const float content_h = state.layout.max_y - state.layout.min_y;
            const float pad_x = std::round(16.0f * s);
            const float pad_y = std::round(18.0f * s);
            pan_x = content_w + 2.0f * pad_x < body_rect.w
                        ? std::round((body_rect.w - content_w) * 0.5f - state.layout.min_x)
                        : std::round(pad_x - state.layout.min_x);
            pan_y = content_h + 2.0f * pad_y < body_rect.h
                        ? std::round((body_rect.h - content_h) * 0.5f - state.layout.min_y)
                        : std::round(pad_y - state.layout.min_y);
        }
        ImNodes::EditorContextResetPanning(v2(pan_x, pan_y));
        state.fitted_pan_x = pan_x;
        state.fitted_pan_y = pan_y;
        state.has_fitted_pan = true;
        state.user_modified_view = false;
        state.needs_fit = false;
    }

    // Track which pins have incident wires so connected pins render filled and
    // unconnected pins render hollow.
    std::map<int, bool> connected_pins;
    for (const auto& edge : state.model.edges) {
        connected_pins[edge.from_pin_id] = true;
        connected_pins[edge.to_pin_id] = true;
    }

    // Store pin attribute screen rects collected during node submission.
    struct RecordedPin {
        int pin_id;
        std::string item_key;
        PinDirection dir;
        ImRect attr_rect;
        int node_id;
    };
    std::vector<RecordedPin> recorded_pins;
    recorded_pins.reserve(state.model.nodes.size() * 6);

    ImFont* ui_font = look.ui ? look.ui : ImGui::GetFont();
    ImFont* mono_font = look.mono ? look.mono : ImGui::GetFont();

    ImGui::SetCursorScreenPos(v2(body_rect.x, body_rect.y));
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, v2(0.0f, 0.0f));
    ImGui::PushStyleVar(ImGuiStyleVar_ItemSpacing, v2(std::round(4.0f * s), std::round(3.0f * s)));
    ImGui::PushStyleColor(ImGuiCol_ChildBg, look.deep);
    if (ImGui::BeginChild("##builder.node_editor", v2(body_rect.w, body_rect.h), ImGuiChildFlags_None,
                          ImGuiWindowFlags_NoScrollbar | ImGuiWindowFlags_NoScrollWithMouse)) {
        ImNodes::BeginNodeEditor();

        for (size_t ni = 0; ni < state.model.nodes.size(); ++ni) {
            const GraphNode& node = state.model.nodes[ni];
            const ImU32 accent = category_accent(node.category, look);
            const ImU32 title_bg = mix_color(look.plate, accent, 0.24f);
            const ImU32 title_hov = mix_color(look.plate_hover, accent, 0.36f);
            const ImU32 title_sel = mix_color(sternbild::col::selection_surface, accent, 0.44f);
            const bool is_selected = ImNodes::IsNodeSelected(node.imnodes_id);

            ImNodes::PushColorStyle(ImNodesCol_TitleBar, title_bg);
            ImNodes::PushColorStyle(ImNodesCol_TitleBarHovered, title_hov);
            ImNodes::PushColorStyle(ImNodesCol_TitleBarSelected, title_sel);
            ImNodes::PushColorStyle(ImNodesCol_NodeOutline, is_selected ? look.accent : look.rule);

            ImNodes::BeginNode(node.imnodes_id);
            ImNodes::SetNodeDraggable(node.imnodes_id, true);

            // ---- Title bar
            ImNodes::BeginNodeTitleBar();
            {
                const float title_start_x = ImGui::GetCursorPosX();
                const std::string badge = node_category_badge(node.category);
                const ImU32 badge_ink = mix_color(accent, look.text, 0.55f);
                ImGui::PushFont(mono_font, look.small_size);
                ImGui::PushStyleColor(ImGuiCol_Text, badge_ink);
                ImGui::TextUnformatted(badge.c_str());
                ImGui::PopStyleColor();
                ImGui::PopFont();

                const float badge_w = measure_text(mono_font, look.small_size, badge).x;
                const float gap_x = std::round(6.0f * s);
                ImGui::SameLine(0.0f, gap_x);
                const std::string title_fit = fit_text(ui_font, look.ui_size, node.title, inner_w - badge_w - gap_x);
                ImGui::PushFont(ui_font, look.ui_size);
                ImGui::PushStyleColor(ImGuiCol_Text, look.text);
                ImGui::TextUnformatted(title_fit.c_str());
                ImGui::PopStyleColor();
                ImGui::PopFont();

                if (!node.subtitle.empty()) {
                    ImGui::SetCursorPosX(title_start_x);
                    const std::string sub_fit = fit_text(mono_font, look.small_size, node.subtitle, inner_w);
                    ImGui::PushFont(mono_font, look.small_size);
                    ImGui::PushStyleColor(ImGuiCol_Text, look.secondary);
                    ImGui::TextUnformatted(sub_fit.c_str());
                    ImGui::PopStyleColor();
                    ImGui::PopFont();
                }
                // Enforce a consistent column width across every node.
                ImGui::SetCursorPosX(title_start_x);
                ImGui::Dummy(v2(inner_w, 0.0f));
            }
            ImNodes::EndNodeTitleBar();

            // ---- Compact static notes (history, transforms, SQL, target)
            if (!node.notes.empty()) {
                ImNodes::BeginStaticAttribute(node.static_attr_id);
                ImGui::PushFont(mono_font, look.small_size);
                ImGui::PushStyleColor(ImGuiCol_Text, look.faint);
                const size_t shown = std::min<size_t>(node.notes.size(), 4);
                for (size_t k = 0; k < shown; ++k) {
                    const std::string line = fit_text(mono_font, look.small_size, node.notes[k], inner_w);
                    ImGui::TextUnformatted(line.c_str());
                }
                if (node.notes.size() > shown) {
                    char more[32];
                    std::snprintf(more, sizeof more, "+%zu more", node.notes.size() - shown);
                    ImGui::TextUnformatted(more);
                }
                ImGui::PopStyleColor();
                ImGui::PopFont();
                ImNodes::EndStaticAttribute();
            }

            // ---- Paired input (left) and output (right) pins
            const size_t rows = std::max(node.inputs.size(), node.outputs.size());
            const float pin_gap = std::round(12.0f * s);
            const float half_w = std::max(40.0f * s, (inner_w - pin_gap) * 0.5f);
            const float body_start_x = ImGui::GetCursorPosX();

            for (size_t row = 0; row < rows; ++row) {
                const bool has_in = row < node.inputs.size();
                const bool has_out = row < node.outputs.size();

                if (has_in) {
                    const NodePin& pin = node.inputs[row];
                    const bool conn = connected_pins.count(pin.imnodes_id) != 0;
                    const ImU32 col = pin_color(pin.kind, look);
                    ImNodes::PushColorStyle(ImNodesCol_Pin, col);
                    ImNodes::PushColorStyle(ImNodesCol_PinHovered, look.text);
                    ImNodes::BeginInputAttribute(pin.imnodes_id, pin_shape(pin.kind, conn));
                    const float max_w = has_out ? half_w : inner_w;
                    const std::string lbl = fit_text(mono_font, look.mono_size, pin.label, max_w);
                    ImGui::PushFont(mono_font, look.mono_size);
                    ImGui::PushStyleColor(ImGuiCol_Text, conn ? look.text : look.secondary);
                    ImGui::TextUnformatted(lbl.c_str());
                    ImGui::PopStyleColor();
                    ImGui::PopFont();
                    ImNodes::EndInputAttribute();
                    recorded_pins.push_back({pin.imnodes_id, "graph:pin:" + node.key + ":" + pin.port,
                                             PinDirection::input,
                                             ImRect(ImGui::GetItemRectMin(), ImGui::GetItemRectMax()), node.imnodes_id});
                    ImNodes::PopColorStyle();
                    ImNodes::PopColorStyle();
                }

                if (has_out) {
                    const NodePin& pin = node.outputs[row];
                    const bool conn = connected_pins.count(pin.imnodes_id) != 0;
                    const ImU32 col = pin_color(pin.kind, look);
                    const float max_w = has_in ? half_w : inner_w;
                    const std::string lbl = fit_text(mono_font, look.mono_size, pin.label, max_w);
                    const float lbl_w = measure_text(mono_font, look.mono_size, lbl).x;

                    if (has_in) {
                        ImGui::SameLine();
                    }
                    ImGui::SetCursorPosX(body_start_x + std::max(0.0f, inner_w - lbl_w));

                    ImNodes::PushColorStyle(ImNodesCol_Pin, col);
                    ImNodes::PushColorStyle(ImNodesCol_PinHovered, look.text);
                    ImNodes::BeginOutputAttribute(pin.imnodes_id, pin_shape(pin.kind, conn));
                    ImGui::PushFont(mono_font, look.mono_size);
                    ImGui::PushStyleColor(ImGuiCol_Text, conn ? look.text : look.secondary);
                    ImGui::TextUnformatted(lbl.c_str());
                    ImGui::PopStyleColor();
                    ImGui::PopFont();
                    ImNodes::EndOutputAttribute();
                    recorded_pins.push_back({pin.imnodes_id, "graph:pin:" + node.key + ":" + pin.port,
                                             PinDirection::output,
                                             ImRect(ImGui::GetItemRectMin(), ImGui::GetItemRectMax()), node.imnodes_id});
                    ImNodes::PopColorStyle();
                    ImNodes::PopColorStyle();
                }
            }

            if (node.notes.empty() && rows == 0) {
                ImGui::Dummy(v2(0.0f, 0.0f));
            }

            ImNodes::EndNode();
            ImNodes::PopColorStyle();  // NodeOutline
            ImNodes::PopColorStyle();  // TitleBarSelected
            ImNodes::PopColorStyle();  // TitleBarHovered
            ImNodes::PopColorStyle();  // TitleBar
        }

        // ---- Typed Bezier wires
        for (const auto& edge : state.model.edges) {
            const ImU32 col = edge_color(edge.kind, look);
            ImNodes::PushColorStyle(ImNodesCol_Link, col);
            ImNodes::PushColorStyle(ImNodesCol_LinkHovered, look.text);
            ImNodes::PushColorStyle(ImNodesCol_LinkSelected, look.accent);
            ImNodes::Link(edge.imnodes_id, edge.from_pin_id, edge.to_pin_id);
            ImNodes::PopColorStyle();
            ImNodes::PopColorStyle();
            ImNodes::PopColorStyle();
        }

        // ---- Minimap when the graph canvas is roomy
        if (!state.model.nodes.empty() && body_rect.w >= 480.0f && body_rect.h >= 280.0f) {
            ImNodes::MiniMap(0.16f, ImNodesMiniMapLocation_BottomRight);
        }

        ImNodes::EndNodeEditor();

        // ---- Interactive wire creation (output pin -> input pin)
        int start_pin_id = 0;
        int end_pin_id = 0;
        if (ImNodes::IsLinkCreated(&start_pin_id, &end_pin_id)) {
            const GraphNode* fn = nullptr;
            const NodePin* fp = nullptr;
            const GraphNode* tn = nullptr;
            const NodePin* tp = nullptr;
            if (state.model.find_pin_by_id(start_pin_id, &fn, &fp) &&
                state.model.find_pin_by_id(end_pin_id, &tn, &tp) && callbacks.connect_pins) {
                if (fp->direction == PinDirection::input && tp->direction == PinDirection::output) {
                    std::swap(fn, tn);
                    std::swap(fp, tp);
                }
                callbacks.connect_pins(fn->key, fp->port, tn->key, tp->port);
            }
        }

        // ---- Interactive wire destruction (modifier click / detach)
        int destroyed_link_id = 0;
        if (ImNodes::IsLinkDestroyed(&destroyed_link_id)) {
            if (const GraphEdge* edge = state.model.find_edge_by_id(destroyed_link_id);
                edge && callbacks.disconnect_edge) {
                callbacks.disconnect_edge(*edge);
            }
        }

        // ---- Node drag persistence into Blueprint::x["node_editor"]
        // Pure click selection (< 0.5 px grid delta) emits zero commands and keeps
        // Document::dirty() false. Multi-node drags persist all moved nodes in one
        // undo step when the mouse button releases.
        if (!state.baseline_grid_pos.empty()) {
            const bool mouse_down = ImGui::IsMouseDown(ImGuiMouseButton_Left);
            std::map<std::string, std::pair<double, double>> moved;
            for (const auto& node : state.model.nodes) {
                const auto bit = state.baseline_grid_pos.find(node.key);
                if (bit == state.baseline_grid_pos.end()) continue;
                const ImVec2 gpos = ImNodes::GetNodeGridSpacePos(node.imnodes_id);
                if (std::fabs(gpos.x - bit->second.first) > 0.5f || std::fabs(gpos.y - bit->second.second) > 0.5f) {
                    moved[node.key] = {static_cast<double>(gpos.x), static_cast<double>(gpos.y)};
                }
            }
            if (mouse_down) {
                if (!moved.empty()) {
                    state.dragging_nodes = true;
                    state.user_modified_view = true;
                }
            } else if (!moved.empty()) {
                state.dragging_nodes = false;
                state.user_modified_view = true;
                if (callbacks.commit_positions && callbacks.commit_positions(moved)) {
                    for (const auto& [k, xy] : moved) {
                        state.baseline_grid_pos[k] = {static_cast<float>(xy.first), static_cast<float>(xy.second)};
                    }
                } else {
                    // Commit refused or read-only port: snap nodes back cleanly.
                    state.layout_applied = false;
                }
            } else {
                state.dragging_nodes = false;
            }
        }

        // Track whether the user has manually panned the canvas since auto-fit.
        if (!state.user_modified_view && state.has_fitted_pan) {
            const ImVec2 cur_pan = ImNodes::EditorContextGetPanning();
            if (std::fabs(cur_pan.x - state.fitted_pan_x) > 0.5f ||
                std::fabs(cur_pan.y - state.fitted_pan_y) > 0.5f) {
                state.user_modified_view = true;
            }
        }

        // ---- Record exact screen rectangles for BuilderPane::item_rect()
        std::map<int, ImRect> node_rects;
        for (const auto& node : state.model.nodes) {
            const ImVec2 pos = ImNodes::GetNodeScreenSpacePos(node.imnodes_id);
            const ImVec2 dim = ImNodes::GetNodeDimensions(node.imnodes_id);
            const ImRect nr(pos, v2(pos.x + std::max(1.0f, dim.x), pos.y + std::max(1.0f, dim.y)));
            node_rects[node.imnodes_id] = nr;
            items["graph:node:" + node.key] = sr(nr);
        }
        const float pin_r = std::max(4.0f, nst.PinCircleRadius);
        std::map<int, ImVec2> pin_centers;
        for (const auto& rp : recorded_pins) {
            const auto it = node_rects.find(rp.node_id);
            ImRect pr = rp.attr_rect;
            if (it != node_rects.end()) {
                const float cy = 0.5f * (rp.attr_rect.Min.y + rp.attr_rect.Max.y);
                const float px = rp.dir == PinDirection::input ? (it->second.Min.x - nst.PinOffset)
                                                               : (it->second.Max.x + nst.PinOffset);
                pin_centers[rp.pin_id] = v2(px, cy);
                pr = ImRect(v2(px - pin_r, cy - pin_r), v2(px + pin_r, cy + pin_r));
            }
            if (pr.GetWidth() < 1.0f) pr.Max.x = pr.Min.x + 1.0f;
            if (pr.GetHeight() < 1.0f) pr.Max.y = pr.Min.y + 1.0f;
            items[rp.item_key] = sr(pr);
        }
        for (const auto& edge : state.model.edges) {
            const auto fi = pin_centers.find(edge.from_pin_id);
            const auto ti = pin_centers.find(edge.to_pin_id);
            if (fi != pin_centers.end() && ti != pin_centers.end()) {
                const ImVec2 mid = v2(0.5f * (fi->second.x + ti->second.x), 0.5f * (fi->second.y + ti->second.y));
                const float r = std::max(6.0f, nst.LinkHoverDistance);
                items["graph:edge:" + edge.from_node + ":" + edge.from_port + "->" + edge.to_node + ":" + edge.to_port] =
                    sr(ImRect(v2(mid.x - r, mid.y - r), v2(mid.x + r, mid.y + r)));
            }
        }

        // ---- Hover tooltips for nodes, pins, and links
        int hovered_node_id = 0;
        int hovered_link_id = 0;
        int hovered_pin_id = 0;
        const bool node_hovered = ImNodes::IsNodeHovered(&hovered_node_id);
        const bool link_hovered = !node_hovered && ImNodes::IsLinkHovered(&hovered_link_id);
        const bool pin_hovered = ImNodes::IsPinHovered(&hovered_pin_id);
        const bool any_popup = ImGui::IsPopupOpen("", ImGuiPopupFlags_AnyPopupId);

        if (!any_popup) {
            if (pin_hovered) {
                const GraphNode* hn = nullptr;
                const NodePin* hp = nullptr;
                if (state.model.find_pin_by_id(hovered_pin_id, &hn, &hp) && !hp->detail.empty()) {
                    ImGui::SetTooltip("%s.%s\n%s", hn->key.c_str(), hp->port.c_str(), hp->detail.c_str());
                }
            } else if (link_hovered) {
                if (const GraphEdge* edge = state.model.find_edge_by_id(hovered_link_id)) {
                    ImGui::SetTooltip("%s\n%s.%s -> %s.%s\n%s", edge_kind_label(edge->kind), edge->from_node.c_str(),
                                      edge->from_port.c_str(), edge->to_node.c_str(), edge->to_port.c_str(),
                                      edge->field_summary.c_str());
                }
            } else if (node_hovered) {
                if (const GraphNode* node = state.model.find_node_by_id(hovered_node_id)) {
                    if (!node->tooltip.empty()) ImGui::SetTooltip("%s", node->tooltip.c_str());
                }
            }
        }

        // ---- Context menus & Add Node popup triggers
        if (state.open_add_popup_next) {
            state.open_add_popup_next = false;
            ImGui::SetNextWindowPos(v2(state.add_popup_x, state.add_popup_y), ImGuiCond_Appearing);
            ImGui::OpenPopup("##graph.add_popup");
        }
        if (ImGui::IsMouseClicked(ImGuiMouseButton_Right) && ImNodes::IsEditorHovered()) {
            if (node_hovered) {
                if (const GraphNode* node = state.model.find_node_by_id(hovered_node_id)) {
                    state.context_node_key = node->key;
                    if (!ImNodes::IsNodeSelected(node->imnodes_id)) {
                        ImNodes::ClearNodeSelection();
                        ImNodes::SelectNode(node->imnodes_id);
                    }
                    ImGui::OpenPopup("##graph.node_ctx");
                }
            } else if (link_hovered) {
                if (const GraphEdge* edge = state.model.find_edge_by_id(hovered_link_id)) {
                    state.context_link_id = edge->imnodes_id;
                    if (!ImNodes::IsLinkSelected(edge->imnodes_id)) {
                        ImNodes::ClearLinkSelection();
                        ImNodes::SelectLink(edge->imnodes_id);
                    }
                    ImGui::OpenPopup("##graph.link_ctx");
                }
            } else if (!pin_hovered) {
                ImGui::OpenPopup("##graph.add_popup");
            }
        }

        // Render Add Node popup.
        draw_add_node_popup(*blueprint, piece_list_result, callbacks, look);

        // Render Node context menu.
        push_popup_style(look);
        if (ImGui::BeginPopup("##graph.node_ctx")) {
            if (const GraphNode* node = state.model.find_node(state.context_node_key)) {
                ImGui::PushStyleColor(ImGuiCol_Text, look.secondary);
                ImGui::TextUnformatted(node->key.c_str());
                ImGui::PopStyleColor();
                ImGui::Separator();
                if (is_deletable_node(*node)) {
                    if (ImGui::MenuItem("Remove")) {
                        if (callbacks.delete_nodes) callbacks.delete_nodes({node->key});
                    }
                } else {
                    ImGui::MenuItem("Read-only virtual node", nullptr, false, false);
                }
            }
            ImGui::EndPopup();
        }
        pop_popup_style();

        // Render Link context menu.
        push_popup_style(look);
        if (ImGui::BeginPopup("##graph.link_ctx")) {
            if (const GraphEdge* edge = state.model.find_edge_by_id(state.context_link_id)) {
                ImGui::PushStyleColor(ImGuiCol_Text, look.secondary);
                ImGui::TextUnformatted(edge_kind_label(edge->kind));
                ImGui::PopStyleColor();
                ImGui::Separator();
                if (ImGui::MenuItem("Disconnect")) {
                    if (callbacks.disconnect_edge) callbacks.disconnect_edge(*edge);
                }
            }
            ImGui::EndPopup();
        }
        pop_popup_style();

        // ---- Pending post-add selection
        // Keep pending_select_node across frames until the newly added node projects
        // into state.model (or the open document switches).
        if (!state.pending_select_node.empty()) {
            if (const GraphNode* added = state.model.find_node(state.pending_select_node)) {
                ImNodes::ClearNodeSelection();
                ImNodes::ClearLinkSelection();
                ImNodes::SelectNode(added->imnodes_id);
                state.last_selected_node_id = 0;  // let selection sync below focus the new node
                state.selected_node_key = added->key;
                state.pending_select_node.clear();
            }
        }

        // ---- Selection sync: graph click -> BuilderPane focus, and external focus -> graph selection
        const std::string ext_focus_key = pane_focus_to_node_key(current_focus_panel, current_focus_source);
        const int sel_count = ImNodes::NumSelectedNodes();
        int sel_id = 0;
        if (sel_count == 1) {
            ImNodes::GetSelectedNodes(&sel_id);
        }

        const bool clicked_node = !any_popup && ImGui::IsMouseClicked(ImGuiMouseButton_Left) && node_hovered;
        if (clicked_node) sel_id = hovered_node_id;

        if (sel_id != 0 && (sel_id != state.last_selected_node_id || clicked_node)) {
            state.last_selected_node_id = sel_id;
            if (const GraphNode* node = state.model.find_node_by_id(sel_id)) {
                state.selected_node_key = node->key;
                if (node->category == NodeCategory::panel && callbacks.focus_panel) {
                    callbacks.focus_panel(node->blueprint_id);
                    state.synced_pane_focus = "panel:" + node->blueprint_id;
                } else if (node->category == NodeCategory::entity && !node->parent_panel_id.empty() &&
                           callbacks.focus_panel) {
                    callbacks.focus_panel(node->parent_panel_id);
                    state.synced_pane_focus = "panel:" + node->parent_panel_id;
                } else if (node->category == NodeCategory::source && callbacks.focus_source) {
                    callbacks.focus_source("blueprint:" + node->blueprint_id);
                    state.synced_pane_focus = "source:" + node->blueprint_id;
                } else if (node->category == NodeCategory::catalog && callbacks.focus_source) {
                    callbacks.focus_source(node->blueprint_id);
                    state.synced_pane_focus = "catalog:" + node->blueprint_id;
                } else if (callbacks.clear_focus) {
                    callbacks.clear_focus();
                    state.synced_pane_focus.clear();
                }
            }
        } else if (!any_popup && sel_count == 0 && ImGui::IsMouseClicked(ImGuiMouseButton_Left) &&
                   ImNodes::IsEditorHovered() && !node_hovered && !link_hovered && !pin_hovered) {
            state.last_selected_node_id = 0;
            state.selected_node_key.clear();
            state.synced_pane_focus.clear();
            if (callbacks.clear_focus) callbacks.clear_focus();
        } else if (ext_focus_key != state.synced_pane_focus) {
            state.synced_pane_focus = ext_focus_key;
            ImNodes::ClearNodeSelection();
            if (!ext_focus_key.empty()) {
                if (const GraphNode* node = state.model.find_node(ext_focus_key)) {
                    ImNodes::SelectNode(node->imnodes_id);
                    state.last_selected_node_id = node->imnodes_id;
                    state.selected_node_key = node->key;
                }
            } else {
                state.last_selected_node_id = 0;
                state.selected_node_key.clear();
            }
        }

        // Snapshot selected nodes and links for BuilderPane::keys() (Delete / Backspace).
        state.selected_node_keys.clear();
        const int cur_sel_nodes = ImNodes::NumSelectedNodes();
        if (cur_sel_nodes > 0) {
            std::vector<int> ids(static_cast<size_t>(cur_sel_nodes), 0);
            ImNodes::GetSelectedNodes(ids.data());
            for (int id : ids) {
                if (const GraphNode* n = state.model.find_node_by_id(id)) {
                    state.selected_node_keys.push_back(n->key);
                }
            }
        }
        state.selected_link_keys.clear();
        const int cur_sel_links = ImNodes::NumSelectedLinks();
        if (cur_sel_links > 0) {
            std::vector<int> ids(static_cast<size_t>(cur_sel_links), 0);
            ImNodes::GetSelectedLinks(ids.data());
            for (int id : ids) {
                if (const GraphEdge* e = state.model.find_edge_by_id(id)) {
                    state.selected_link_keys.push_back(e->key);
                }
            }
        }
    }
    ImGui::EndChild();
    ImGui::PopStyleColor();
    ImGui::PopStyleVar(2);
}

}  // namespace caliper_host
