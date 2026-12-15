// node_editor_layout.cpp: deterministic column layout (node_editor_layout.h).
#include "builder/node_editor_layout.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <set>

namespace caliper_host {

using nlohmann::json;

NodeLayoutMetrics NodeLayoutMetrics::for_text_scale(float text_scale) {
    const float safe = std::isfinite(text_scale) ? text_scale : 1.0f;
    const float s = std::clamp(safe, 0.5f, 3.0f);
    NodeLayoutMetrics m;
    m.node_width = std::round(176.0f * s);
    m.column_gap = std::round(46.0f * s);
    m.row_gap = std::round(18.0f * s);
    m.header_height = std::round(46.0f * s);
    m.pin_row_height = std::round(22.0f * s);
    m.note_row_height = std::round(18.0f * s);
    m.footer_pad = std::round(16.0f * s);
    m.margin_x = std::round(16.0f * s);
    m.margin_y = std::round(18.0f * s);
    m.band_gap = std::round(36.0f * s);
    return m;
}

const NodePlacement* NodeGraphLayout::find(std::string_view key) const {
    const auto it = index.find(std::string(key));
    return it == index.end() ? nullptr : &placements[it->second];
}

namespace {

int category_sort_rank(NodeCategory cat) {
    switch (cat) {
        case NodeCategory::catalog: return 0;
        case NodeCategory::source: return 1;
        case NodeCategory::program: return 2;
        case NodeCategory::piece: return 3;
        case NodeCategory::entity: return 4;
        case NodeCategory::panel: return 5;
        case NodeCategory::control: return 6;
        case NodeCategory::state: return 7;
    }
    return 8;
}

float estimate_node_height(const GraphNode& node, const NodeLayoutMetrics& m) {
    const size_t pin_rows = std::max(node.inputs.size(), node.outputs.size());
    const size_t note_rows = std::min<size_t>(node.notes.size(), 4);
    size_t live_rows = 0;
    switch (node.category) {
        case NodeCategory::catalog:
        case NodeCategory::state:
        case NodeCategory::control:
        case NodeCategory::program:
        case NodeCategory::piece:
            live_rows = 1;
            break;
        case NodeCategory::source:
            live_rows = node.subtitle.find("hist ") != std::string::npos ? 2 : 1;
            break;
        case NodeCategory::panel:
        case NodeCategory::entity:
            live_rows = 0;
            break;
    }
    const float h = m.header_height + static_cast<float>(pin_rows) * m.pin_row_height +
                    static_cast<float>(note_rows + live_rows) * m.note_row_height + m.footer_pad;
    return std::max(h, m.header_height + m.pin_row_height + m.footer_pad);
}

bool read_saved_pos(const json& blueprint_x, const std::string& key, float& out_x, float& out_y) {
    if (!blueprint_x.is_object()) return false;
    const auto ne = blueprint_x.find("node_editor");
    if (ne == blueprint_x.end() || !ne->is_object()) return false;
    const auto pos = ne->find("pos");
    if (pos == ne->end() || !pos->is_object()) return false;
    const auto it = pos->find(key);
    if (it == pos->end() || !it->is_array() || it->size() != 2) return false;
    if (!(*it)[0].is_number() || !(*it)[1].is_number()) return false;
    constexpr double kMaxSavedCoord = 1.0e6;
    const double x = (*it)[0].get<double>();
    const double y = (*it)[1].get<double>();
    if (!std::isfinite(x) || !std::isfinite(y) || std::fabs(x) > kMaxSavedCoord || std::fabs(y) > kMaxSavedCoord)
        return false;
    out_x = static_cast<float>(x);
    out_y = static_cast<float>(y);
    return true;
}

bool rects_overlap(const NodePlacement& a, const NodePlacement& b, float pad_x, float pad_y) {
    return a.x < b.x + b.width + pad_x && a.x + a.width + pad_x > b.x && a.y < b.y + b.height + pad_y &&
           a.y + a.height + pad_y > b.y;
}

}  // namespace

NodeGraphLayout compute_node_graph_layout(const NodeGraphModel& graph, const json& blueprint_x,
                                          const NodeLayoutMetrics& m) {
    NodeGraphLayout out;
    const size_t n = graph.nodes.size();
    if (n == 0) return out;

    out.placements.resize(n);
    std::vector<size_t> incident_count(n, 0);
    std::vector<std::vector<size_t>> fwd_succ(n);
    std::vector<std::vector<size_t>> fwd_pred(n);

    for (size_t i = 0; i < n; ++i) {
        out.placements[i].key = graph.nodes[i].key;
        out.placements[i].width = m.node_width;
        out.placements[i].height = estimate_node_height(graph.nodes[i], m);
        out.index[graph.nodes[i].key] = i;
        float sx = 0.0f, sy = 0.0f;
        if (read_saved_pos(blueprint_x, graph.nodes[i].key, sx, sy)) {
            out.placements[i].x = sx;
            out.placements[i].y = sy;
            out.placements[i].from_saved = true;
        }
    }

    // Build forward DAG edges. Panel pick -> state write is treated as a feedback
    // edge for topological layering so panels stay on the right and states on the left.
    for (const auto& edge : graph.edges) {
        const auto fi = graph.node_index.find(edge.from_node);
        const auto ti = graph.node_index.find(edge.to_node);
        if (fi == graph.node_index.end() || ti == graph.node_index.end()) continue;
        const size_t u = fi->second;
        const size_t v = ti->second;
        if (u == v) continue;
        incident_count[u]++;
        incident_count[v]++;
        const bool is_panel_feedback =
            graph.nodes[u].category == NodeCategory::panel &&
            (edge.kind == EdgeKind::state_write || edge.kind == EdgeKind::reference);
        if (is_panel_feedback) continue;
        fwd_succ[u].push_back(v);
        fwd_pred[v].push_back(u);
    }

    // Separate large bands of disconnected state variables (e.g. Luau UI piece states
    // in spatial_robustness or digit_occlusion) so the primary dataflow stays compact.
    std::vector<size_t> detached_states;
    for (size_t i = 0; i < n; ++i) {
        if (graph.nodes[i].category == NodeCategory::state && incident_count[i] == 0) {
            detached_states.push_back(i);
        }
    }
    const bool use_detached_state_band = detached_states.size() > 6;
    std::vector<bool> in_state_band(n, false);
    if (use_detached_state_band) {
        for (size_t i : detached_states) in_state_band[i] = true;
    }

    // Compute longest-path column depth with cycle-safe Kahn relaxation.
    std::vector<int> col(n, 0);
    std::vector<size_t> indeg(n, 0);
    for (size_t i = 0; i < n; ++i) {
        if (in_state_band[i]) continue;
        indeg[i] = fwd_pred[i].size();
        // Base column floors keep categories ordered left-to-right even without inputs.
        switch (graph.nodes[i].category) {
            case NodeCategory::catalog:
            case NodeCategory::control:
                col[i] = 0;
                break;
            case NodeCategory::state:
                col[i] = fwd_pred[i].empty() ? 0 : 1;
                break;
            case NodeCategory::source:
                col[i] = 1;
                break;
            case NodeCategory::program:
            case NodeCategory::piece:
                col[i] = 1;
                break;
            case NodeCategory::entity:
                col[i] = 2;
                break;
            case NodeCategory::panel:
                col[i] = 2;
                break;
        }
    }

    std::vector<size_t> queue;
    queue.reserve(n);
    for (size_t i = 0; i < n; ++i) {
        if (!in_state_band[i] && indeg[i] == 0) queue.push_back(i);
    }
    size_t head = 0;
    while (head < queue.size()) {
        const size_t u = queue[head++];
        for (size_t v : fwd_succ[u]) {
            if (in_state_band[v]) continue;
            col[v] = std::max(col[v], col[u] + 1);
            if (indeg[v] > 0 && --indeg[v] == 0) queue.push_back(v);
        }
    }
    // Any remaining nodes in an unusual cycle keep deterministic bounded column indices.
    for (size_t i = 0; i < n; ++i) {
        if (!in_state_band[i] && indeg[i] > 0) {
            for (size_t p : fwd_pred[i]) {
                if (!in_state_band[p] && indeg[p] == 0) col[i] = std::max(col[i], col[p] + 1);
            }
        }
    }

    // Align standalone pieces that draw directly into a panel one column to the left of their panel,
    // and align all panels to the rightmost column so the instrument outputs line up cleanly.
    int max_col = 0;
    for (size_t i = 0; i < n; ++i) {
        if (!in_state_band[i]) max_col = std::max(max_col, col[i]);
    }
    for (size_t i = 0; i < n; ++i) {
        if (!in_state_band[i] && graph.nodes[i].category == NodeCategory::panel) {
            col[i] = max_col;
        }
    }
    for (size_t i = 0; i < n; ++i) {
        if (in_state_band[i]) continue;
        if (graph.nodes[i].category == NodeCategory::piece && fwd_pred[i].empty() && !fwd_succ[i].empty()) {
            int min_succ_col = max_col;
            for (size_t v : fwd_succ[i]) min_succ_col = std::min(min_succ_col, col[v]);
            col[i] = std::max(col[i], std::max(0, min_succ_col - 1));
        }
    }

    // Compact any completely empty column gaps (e.g. a blueprint with only panels).
    std::set<int> used_cols;
    for (size_t i = 0; i < n; ++i)
        if (!in_state_band[i]) used_cols.insert(col[i]);
    std::map<int, int> remap;
    int next_col = 0;
    for (int c : used_cols) remap[c] = next_col++;
    for (size_t i = 0; i < n; ++i) {
        if (!in_state_band[i]) {
            col[i] = remap[col[i]];
            out.placements[i].column = col[i];
        }
    }
    out.columns = std::max(next_col, 1);

    // Group main nodes by column and place them top-to-bottom using predecessor barycenters
    // so wires cross minimally.
    std::vector<std::vector<size_t>> cols(static_cast<size_t>(out.columns));
    for (size_t i = 0; i < n; ++i) {
        if (!in_state_band[i]) cols[static_cast<size_t>(col[i])].push_back(i);
    }

    std::vector<bool> placed(n, false);
    for (size_t i = 0; i < n; ++i) {
        if (out.placements[i].from_saved) placed[i] = true;
    }

    float main_bottom = m.margin_y;
    for (int c = 0; c < out.columns; ++c) {
        auto& list = cols[static_cast<size_t>(c)];
        std::vector<double> bary(n, 0.0);
        std::vector<bool> has_bary(n, false);
        for (size_t i : list) {
            double sum = 0.0;
            size_t count = 0;
            for (size_t p : fwd_pred[i]) {
                if (placed[p]) {
                    sum += static_cast<double>(out.placements[p].y) +
                           0.5 * static_cast<double>(out.placements[p].height);
                    ++count;
                }
            }
            if (count > 0) {
                const double mean = sum / static_cast<double>(count);
                if (std::isfinite(mean)) {
                    bary[i] = mean;
                    has_bary[i] = true;
                }
            }
        }
        std::stable_sort(list.begin(), list.end(), [&](size_t a, size_t b) -> bool {
            const bool da = incident_count[a] == 0;
            const bool db = incident_count[b] == 0;
            if (da != db) return !da;  // connected nodes first, detached ones cleanly below
            if (has_bary[a] != has_bary[b]) return has_bary[a];
            if (has_bary[a]) {
                const std::int64_t qa = static_cast<std::int64_t>(std::llround(bary[a]));
                const std::int64_t qb = static_cast<std::int64_t>(std::llround(bary[b]));
                if (qa != qb) return qa < qb;
            }
            const int ra = category_sort_rank(graph.nodes[a].category);
            const int rb = category_sort_rank(graph.nodes[b].category);
            if (ra != rb) return ra < rb;
            return graph.nodes[a].declaration_order < graph.nodes[b].declaration_order;
        });

        const float x = m.margin_x + static_cast<float>(c) * (m.node_width + m.column_gap);
        float y = m.margin_y;
        for (size_t i : list) {
            NodePlacement& pl = out.placements[i];
            if (pl.from_saved) {
                main_bottom = std::max(main_bottom, pl.y + pl.height);
                continue;
            }
            pl.x = x;
            pl.y = y;
            // Push past any saved node that occupies this region.
            bool moved = true;
            while (moved) {
                moved = false;
                for (size_t j = 0; j < n; ++j) {
                    if (j == i || !placed[j]) continue;
                    if (rects_overlap(pl, out.placements[j], m.row_gap * 0.5f, m.row_gap * 0.5f)) {
                        pl.y = out.placements[j].y + out.placements[j].height + m.row_gap;
                        moved = true;
                    }
                }
            }
            placed[i] = true;
            y = pl.y + pl.height + m.row_gap;
            main_bottom = std::max(main_bottom, pl.y + pl.height);
        }
    }

    // Place large disconnected state bands cleanly across columns below the main flow.
    if (use_detached_state_band) {
        const size_t band_cols = static_cast<size_t>(std::max(out.columns, 4));
        const float band_start_y = main_bottom + m.band_gap;
        float row_y = band_start_y;
        float row_max_h = 0.0f;
        size_t col_cursor = 0;
        for (size_t i : detached_states) {
            NodePlacement& pl = out.placements[i];
            pl.column = static_cast<int>(col_cursor);
            if (!pl.from_saved) {
                pl.x = m.margin_x + static_cast<float>(col_cursor) * (m.node_width + m.column_gap);
                pl.y = row_y;
                bool moved = true;
                while (moved) {
                    moved = false;
                    for (size_t j = 0; j < n; ++j) {
                        if (j == i || !placed[j]) continue;
                        if (rects_overlap(pl, out.placements[j], m.row_gap * 0.5f, m.row_gap * 0.5f)) {
                            pl.y = out.placements[j].y + out.placements[j].height + m.row_gap;
                            moved = true;
                        }
                    }
                }
                placed[i] = true;
            }
            row_max_h = std::max(row_max_h, pl.from_saved ? pl.height : (pl.y + pl.height - row_y));
            ++col_cursor;
            if (col_cursor >= band_cols) {
                col_cursor = 0;
                row_y += row_max_h + m.row_gap;
                row_max_h = 0.0f;
            }
        }
    }

    // Compute aggregate content bounds.
    out.min_x = std::numeric_limits<float>::max();
    out.min_y = std::numeric_limits<float>::max();
    out.max_x = std::numeric_limits<float>::lowest();
    out.max_y = std::numeric_limits<float>::lowest();
    for (const auto& pl : out.placements) {
        out.min_x = std::min(out.min_x, pl.x);
        out.min_y = std::min(out.min_y, pl.y);
        out.max_x = std::max(out.max_x, pl.x + pl.width);
        out.max_y = std::max(out.max_y, pl.y + pl.height);
    }
    return out;
}

}  // namespace caliper_host
