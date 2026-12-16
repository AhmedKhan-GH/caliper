// node_editor_layout.cpp: deterministic four-phase port-aware Sugiyama layered
// layout (node_editor_layout.h).
#include "builder/node_editor_layout.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <map>
#include <numeric>
#include <set>
#include <string>
#include <utility>
#include <vector>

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

float pin_vertical_offset(const NodeGraphModel& graph, size_t node_idx, int pin_id, std::string_view port,
                          PinDirection dir, float node_height, const NodeLayoutMetrics& m) {
    size_t pin_idx = 0;
    bool found = false;
    if (pin_id != 0) {
        const auto pit = graph.pin_by_id.find(pin_id);
        if (pit != graph.pin_by_id.end() && pit->second.node_index == node_idx && pit->second.direction == dir) {
            pin_idx = pit->second.pin_index;
            found = true;
        }
    }
    if (!found) {
        const auto& pins = (dir == PinDirection::input) ? graph.nodes[node_idx].inputs : graph.nodes[node_idx].outputs;
        for (size_t k = 0; k < pins.size(); ++k) {
            if (pins[k].port == port) {
                pin_idx = k;
                found = true;
                break;
            }
        }
    }
    if (!found) {
        return std::clamp(0.5f * node_height, 0.0f, node_height);
    }
    const float off = m.header_height + (static_cast<float>(pin_idx) + 0.5f) * m.pin_row_height;
    return std::clamp(off, 0.0f, node_height);
}

std::int64_t quantize_px(float v) {
    return static_cast<std::int64_t>(std::llround(static_cast<double>(v) * 16.0));
}

struct DirectedEdge {
    size_t u = 0;
    size_t v = 0;
    float u_pin_off = 0.0f;
    float v_pin_off = 0.0f;
    size_t orig_index = 0;
};

struct LayeredVertex {
    bool is_dummy = false;
    bool from_saved = false;
    size_t real_index = 0;
    size_t orig_edge_idx = 0;
    int layer = 0;
    float height = 0.0f;
    float saved_center_y = 0.0f;
    int cat_rank = 0;
    size_t decl_order = 0;
};

struct BilayerSeg {
    size_t id = 0;
    size_t u = 0;
    size_t v = 0;
    float u_pin_off = 0.0f;
    float v_pin_off = 0.0f;
    bool is_inner = false;
};

using PortKey = std::pair<size_t, std::int64_t>;

PortKey left_port_key(const BilayerSeg& s, const std::vector<size_t>& pos_in_layer) {
    return {pos_in_layer[s.u], quantize_px(s.u_pin_off)};
}

PortKey right_port_key(const BilayerSeg& s, const std::vector<size_t>& pos_in_layer) {
    return {pos_in_layer[s.v], quantize_px(s.v_pin_off)};
}

bool segs_cross(const BilayerSeg& a, const BilayerSeg& b, const std::vector<size_t>& pos_in_layer) {
    const PortKey la = left_port_key(a, pos_in_layer);
    const PortKey lb = left_port_key(b, pos_in_layer);
    const PortKey ra = right_port_key(a, pos_in_layer);
    const PortKey rb = right_port_key(b, pos_in_layer);
    return (la < lb && ra > rb) || (la > lb && ra < rb);
}

// Counts exact port-aware bilayer crossings in O(E log E) via coordinate
// compression and a Fenwick tree over right-side (pos, pin_offset) inversions.
size_t count_bilayer_crossings(const std::vector<BilayerSeg>& segs, const std::vector<size_t>& pos_in_layer) {
    if (segs.size() < 2) return 0;

    struct KeyPair {
        PortKey left;
        PortKey right;
    };
    std::vector<KeyPair> pairs;
    pairs.reserve(segs.size());
    std::vector<PortKey> uniq_right;
    uniq_right.reserve(segs.size());
    for (const auto& s : segs) {
        const PortKey lk = left_port_key(s, pos_in_layer);
        const PortKey rk = right_port_key(s, pos_in_layer);
        pairs.push_back({lk, rk});
        uniq_right.push_back(rk);
    }
    std::sort(pairs.begin(), pairs.end(), [](const KeyPair& a, const KeyPair& b) {
        if (a.left != b.left) return a.left < b.left;
        return a.right < b.right;
    });
    std::sort(uniq_right.begin(), uniq_right.end());
    uniq_right.erase(std::unique(uniq_right.begin(), uniq_right.end()), uniq_right.end());

    const size_t m = uniq_right.size();
    std::vector<size_t> bit(m + 1, 0);
    auto bit_add = [&](size_t idx) {
        for (; idx <= m; idx += idx & (~idx + 1)) bit[idx] += 1;
    };
    auto bit_sum = [&](size_t idx) {
        size_t sum = 0;
        for (; idx > 0; idx -= idx & (~idx + 1)) sum += bit[idx];
        return sum;
    };

    size_t crossings = 0;
    size_t seen = 0;
    for (const auto& p : pairs) {
        const auto it = std::lower_bound(uniq_right.begin(), uniq_right.end(), p.right);
        const size_t r = static_cast<size_t>(it - uniq_right.begin()) + 1;
        crossings += seen - bit_sum(r);
        bit_add(r);
        ++seen;
    }
    return crossings;
}

// Runs one directional Brandes-Kopf vertical alignment and block-DAG compaction
// pass (Brandes & Kopf 2001, GD 2001, LNCS 2265:31-44) with variable vertex
// heights and exact port vertical offsets.
// - flip_x == false: align to left neighbors (L - 1 -> L); true: right (L + 1 -> L).
// - flip_y == false: top-biased; true: exact bottom-biased vertical mirror.
std::vector<float> run_bk_direction(const std::vector<std::vector<size_t>>& orig_layers,
                                    const std::vector<std::vector<BilayerSeg>>& orig_bilayer_segs,
                                    const std::vector<LayeredVertex>& verts, const std::vector<bool>& type1_conflict,
                                    float row_gap, bool flip_x, bool flip_y) {
    const size_t num_v = verts.size();
    const size_t num_layers = orig_layers.size();
    std::vector<float> y_out(num_v, 0.0f);
    if (num_layers == 0 || num_v == 0) return y_out;

    // Build reflected layer table and per-vertex transformed positions.
    std::vector<std::vector<size_t>> layers(num_layers);
    std::vector<size_t> pos(num_v, 0);
    std::vector<bool> active(num_v, false);
    for (size_t l = 0; l < num_layers; ++l) {
        const size_t src_l = flip_x ? (num_layers - 1 - l) : l;
        layers[l] = orig_layers[src_l];
        if (flip_y) std::reverse(layers[l].begin(), layers[l].end());
        for (size_t i = 0; i < layers[l].size(); ++i) {
            const size_t v = layers[l][i];
            pos[v] = i;
            active[v] = true;
        }
    }

    auto transform_pin_off = [&](size_t v, float off) -> float {
        return flip_y ? (verts[v].height - off) : off;
    };

    // Build left-incident adjacency (segments from layer l - 1 into vertex v in layer l).
    struct IncSeg {
        size_t id = 0;
        size_t u = 0;  // neighbor in layer l - 1
        float u_off = 0.0f;
        float v_off = 0.0f;
    };
    std::vector<std::vector<IncSeg>> left_inc(num_v);
    for (size_t l = 0; l + 1 < num_layers; ++l) {
        const size_t src_bilayer = flip_x ? (num_layers - 2 - l) : l;
        for (const auto& s : orig_bilayer_segs[src_bilayer]) {
            const size_t u = flip_x ? s.v : s.u;
            const size_t v = flip_x ? s.u : s.v;
            const float u_off = transform_pin_off(u, flip_x ? s.v_pin_off : s.u_pin_off);
            const float v_off = transform_pin_off(v, flip_x ? s.u_pin_off : s.v_pin_off);
            left_inc[v].push_back({s.id, u, u_off, v_off});
        }
    }
    for (size_t v = 0; v < num_v; ++v) {
        if (left_inc[v].size() > 1) {
            std::sort(left_inc[v].begin(), left_inc[v].end(), [&](const IncSeg& a, const IncSeg& b) {
                if (pos[a.u] != pos[b.u]) return pos[a.u] < pos[b.u];
                const std::int64_t qa = quantize_px(a.u_off);
                const std::int64_t qb = quantize_px(b.u_off);
                if (qa != qb) return qa < qb;
                return quantize_px(a.v_off) < quantize_px(b.v_off);
            });
        }
    }

    // Algorithm 2: Vertical alignment into non-crossing port-aligned blocks.
    std::vector<size_t> root(num_v);
    std::vector<size_t> align(num_v);
    std::vector<float> block_off(num_v, 0.0f);
    std::iota(root.begin(), root.end(), size_t(0));
    std::iota(align.begin(), align.end(), size_t(0));

    for (size_t l = 1; l < num_layers; ++l) {
        std::ptrdiff_t r = -1;
        for (size_t v : layers[l]) {
            const auto& segs = left_inc[v];
            if (segs.empty()) continue;
            const size_t d = segs.size();
            const size_t m0 = (d - 1) / 2;
            const size_t m1 = d / 2;
            const size_t cands[2] = {m0, m1};
            const size_t cand_count = (m0 == m1) ? 1 : 2;
            for (size_t ci = 0; ci < cand_count; ++ci) {
                const IncSeg& seg = segs[cands[ci]];
                if (align[v] == v && !type1_conflict[seg.id] && static_cast<std::ptrdiff_t>(pos[seg.u]) > r) {
                    align[seg.u] = v;
                    root[v] = root[seg.u];
                    align[v] = root[v];
                    block_off[v] = block_off[seg.u] + (seg.u_off - seg.v_off);
                    r = static_cast<std::ptrdiff_t>(pos[seg.u]);
                    break;
                }
            }
        }
    }

    // Algorithm 3: Exact block-DAG compaction with variable vertex heights and
    // intra-block port offsets (Brandes & Kopf 2001, cycle-safe block DAG).
    std::vector<size_t> block_id(num_v, std::numeric_limits<size_t>::max());
    std::vector<size_t> block_roots;
    for (size_t l = 0; l < num_layers; ++l) {
        for (size_t v : layers[l]) {
            const size_t r = root[v];
            if (block_id[r] == std::numeric_limits<size_t>::max()) {
                block_id[r] = block_roots.size();
                block_roots.push_back(r);
            }
        }
    }

    const size_t nb = block_roots.size();
    std::vector<std::map<size_t, float>> b_out(nb);
    for (size_t l = 0; l < num_layers; ++l) {
        for (size_t i = 1; i < layers[l].size(); ++i) {
            const size_t prev = layers[l][i - 1];
            const size_t curr = layers[l][i];
            const size_t ba = block_id[root[prev]];
            const size_t bb = block_id[root[curr]];
            if (ba == bb) continue;
            // Enforce y[curr] >= y[prev] + height[prev] + gap: full row_gap between
            // real nodes; dummy vertices already provide a pin_row_height corridor.
            const float gap = (!verts[prev].is_dummy && !verts[curr].is_dummy) ? row_gap : 0.0f;
            const float delta = block_off[prev] - block_off[curr] + verts[prev].height + gap;
            auto it = b_out[ba].find(bb);
            if (it == b_out[ba].end()) b_out[ba].emplace(bb, delta);
            else it->second = std::max(it->second, delta);
        }
    }

    std::vector<size_t> indeg(nb, 0);
    for (size_t a = 0; a < nb; ++a) {
        for (const auto& [b, _] : b_out[a]) ++indeg[b];
    }

    std::vector<size_t> topo;
    topo.reserve(nb);
    for (size_t b = 0; b < nb; ++b) {
        if (indeg[b] == 0) topo.push_back(b);
    }
    for (size_t head = 0; head < topo.size(); ++head) {
        const size_t a = topo[head];
        for (const auto& [b, _] : b_out[a]) {
            if (indeg[b] > 0 && --indeg[b] == 0) topo.push_back(b);
        }
    }
    // Defensive fallback if any degenerate block remained unvisited.
    if (topo.size() < nb) {
        for (size_t b = 0; b < nb; ++b) {
            if (indeg[b] > 0) topo.push_back(b);
        }
    }

    // Pass 1: longest-path placement from top roots.
    std::vector<float> y_root(nb, 0.0f);
    std::vector<bool> has_pred(nb, false);
    for (size_t a : topo) {
        for (const auto& [b, delta] : b_out[a]) {
            const float cand = y_root[a] + delta;
            if (!has_pred[b] || cand > y_root[b]) {
                y_root[b] = cand;
                has_pred[b] = true;
            }
        }
    }

    // Pass 2: pull unanchored top-root blocks down toward their tightest lower
    // neighbors without breaking upper-anchored compactness.
    for (size_t ti = topo.size(); ti > 0; --ti) {
        const size_t a = topo[ti - 1];
        if (has_pred[a] || b_out[a].empty()) continue;
        float tight = std::numeric_limits<float>::max();
        for (const auto& [b, delta] : b_out[a]) {
            tight = std::min(tight, y_root[b] - delta);
        }
        if (std::isfinite(tight) && tight > y_root[a]) {
            y_root[a] = tight;
        }
    }

    for (size_t v = 0; v < num_v; ++v) {
        if (!active[v]) continue;
        const float yt = y_root[block_id[root[v]]] + block_off[v];
        y_out[v] = flip_y ? (-yt - verts[v].height) : yt;
    }
    return y_out;
}

}  // namespace

NodeGraphLayout compute_node_graph_layout(const NodeGraphModel& graph, const json& blueprint_x,
                                          const NodeLayoutMetrics& m) {
    NodeGraphLayout out;
    const size_t n = graph.nodes.size();
    if (n == 0) return out;

    out.placements.resize(n);
    std::vector<size_t> incident_count(n, 0);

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

    // ------------------------------------------------------------------------
    // Phase 1: Semantic feedback reversal, detached state band, and
    //          Eades-Lin-Smyth (1993) greedy cycle removal.
    // ------------------------------------------------------------------------
    std::vector<DirectedEdge> raw_edges;
    raw_edges.reserve(graph.edges.size());
    for (size_t ei = 0; ei < graph.edges.size(); ++ei) {
        const auto& edge = graph.edges[ei];
        const auto fi = graph.node_index.find(edge.from_node);
        const auto ti = graph.node_index.find(edge.to_node);
        if (fi == graph.node_index.end() || ti == graph.node_index.end()) continue;
        const size_t u = fi->second;
        const size_t v = ti->second;
        if (u == v) continue;
        incident_count[u]++;
        incident_count[v]++;

        const float u_off = pin_vertical_offset(graph, u, edge.from_pin_id, edge.from_port, PinDirection::output,
                                                out.placements[u].height, m);
        const float v_off = pin_vertical_offset(graph, v, edge.to_pin_id, edge.to_port, PinDirection::input,
                                                out.placements[v].height, m);

        if (graph.nodes[u].category == NodeCategory::panel &&
            (edge.kind == EdgeKind::state_write || edge.kind == EdgeKind::reference)) {
            if (graph.nodes[v].category == NodeCategory::panel) {
                // Panel-to-panel reference stays intra-layer because all panels align to max_col.
                continue;
            }
            // Semantic feedback edge (panel -> state / upstream node): reverse
            // to state -> panel with pin offsets swapped so interactive states
            // align beside the panels that write them.
            raw_edges.push_back({v, u, v_off, u_off, ei});
        } else {
            raw_edges.push_back({u, v, u_off, v_off, ei});
        }
    }

    // Separate large bands of completely isolated state variables (> 6) into
    // a compact multi-column bottom band so dense UI instruments stay legible.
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

    // Eades-Lin-Smyth (1993) greedy cycle removal on active non-band vertices.
    auto node_tie_less = [&](size_t a, size_t b) -> bool {
        const int ra = category_sort_rank(graph.nodes[a].category);
        const int rb = category_sort_rank(graph.nodes[b].category);
        if (ra != rb) return ra < rb;
        return graph.nodes[a].declaration_order < graph.nodes[b].declaration_order;
    };

    std::vector<bool> active_node(n, false);
    std::vector<size_t> active_list;
    active_list.reserve(n);
    for (size_t i = 0; i < n; ++i) {
        if (!in_state_band[i]) {
            active_node[i] = true;
            active_list.push_back(i);
        }
    }

    std::vector<std::vector<size_t>> els_out(n);
    std::vector<std::vector<size_t>> els_in(n);
    std::vector<size_t> out_deg(n, 0);
    std::vector<size_t> in_deg(n, 0);
    for (const auto& e : raw_edges) {
        if (!active_node[e.u] || !active_node[e.v]) continue;
        els_out[e.u].push_back(e.v);
        els_in[e.v].push_back(e.u);
        ++out_deg[e.u];
        ++in_deg[e.v];
    }

    std::vector<size_t> s1;
    std::vector<size_t> s2_rev;
    s1.reserve(active_list.size());
    s2_rev.reserve(active_list.size());
    size_t remaining = active_list.size();

    auto peel_vertex = [&](size_t u, bool to_right) {
        active_node[u] = false;
        --remaining;
        if (to_right) s2_rev.push_back(u);
        else s1.push_back(u);
        for (size_t w : els_out[u]) {
            if (active_node[w] && in_deg[w] > 0) --in_deg[w];
        }
        for (size_t p : els_in[u]) {
            if (active_node[p] && out_deg[p] > 0) --out_deg[p];
        }
    };

    while (remaining > 0) {
        // 1. Peel sinks to the right sequence s2.
        bool peeled_sink = true;
        while (peeled_sink && remaining > 0) {
            peeled_sink = false;
            size_t best = n;
            for (size_t u : active_list) {
                if (active_node[u] && out_deg[u] == 0) {
                    if (best == n || node_tie_less(u, best)) best = u;
                }
            }
            if (best != n) {
                peel_vertex(best, true);
                peeled_sink = true;
            }
        }
        if (remaining == 0) break;

        // 2. Peel sources to the left sequence s1.
        bool peeled_src = true;
        while (peeled_src && remaining > 0) {
            peeled_src = false;
            size_t best = n;
            for (size_t u : active_list) {
                if (active_node[u] && in_deg[u] == 0) {
                    if (best == n || node_tie_less(u, best)) best = u;
                }
            }
            if (best != n) {
                peel_vertex(best, false);
                peeled_src = true;
            }
        }
        if (remaining == 0) break;

        // 3. Pick active vertex maximizing (out_deg - in_deg) deterministically.
        size_t best = n;
        std::ptrdiff_t best_diff = std::numeric_limits<std::ptrdiff_t>::min();
        for (size_t u : active_list) {
            if (!active_node[u]) continue;
            const std::ptrdiff_t diff = static_cast<std::ptrdiff_t>(out_deg[u]) - static_cast<std::ptrdiff_t>(in_deg[u]);
            if (best == n || diff > best_diff || (diff == best_diff && node_tie_less(u, best))) {
                best = u;
                best_diff = diff;
            }
        }
        if (best != n) peel_vertex(best, false);
    }

    std::vector<size_t> topo_order;
    topo_order.reserve(active_list.size());
    topo_order.insert(topo_order.end(), s1.begin(), s1.end());
    for (auto it = s2_rev.rbegin(); it != s2_rev.rend(); ++it) topo_order.push_back(*it);

    std::vector<size_t> lin_pos(n, 0);
    for (size_t i = 0; i < topo_order.size(); ++i) lin_pos[topo_order[i]] = i;

    std::vector<DirectedEdge> dag_edges;
    dag_edges.reserve(raw_edges.size());
    std::vector<std::vector<size_t>> dag_succ(n);
    std::vector<std::vector<size_t>> dag_pred(n);
    for (const auto& e : raw_edges) {
        if (in_state_band[e.u] || in_state_band[e.v]) continue;
        if (lin_pos[e.u] < lin_pos[e.v]) {
            dag_edges.push_back(e);
            dag_succ[e.u].push_back(e.v);
            dag_pred[e.v].push_back(e.u);
        } else {
            // Feedback arc in a cycle: reverse edge and swap pin offsets.
            dag_edges.push_back({e.v, e.u, e.v_pin_off, e.u_pin_off, e.orig_index});
            dag_succ[e.v].push_back(e.u);
            dag_pred[e.u].push_back(e.v);
        }
    }

    // ------------------------------------------------------------------------
    // Phase 2: Tight feasible rank assignment (Gansner et al. 1993) and
    //          virtual dummy vertex subdivision on multi-rank edges.
    // ------------------------------------------------------------------------
    std::vector<int> floor_rank(n, 0);
    std::vector<int> col(n, 0);
    for (size_t i : topo_order) {
        switch (graph.nodes[i].category) {
            case NodeCategory::catalog:
            case NodeCategory::control:
                floor_rank[i] = 0;
                break;
            case NodeCategory::state:
                floor_rank[i] = dag_pred[i].empty() ? 0 : 1;
                break;
            case NodeCategory::source:
            case NodeCategory::program:
            case NodeCategory::piece:
                floor_rank[i] = 1;
                break;
            case NodeCategory::entity:
            case NodeCategory::panel:
                floor_rank[i] = 2;
                break;
        }
        col[i] = floor_rank[i];
    }

    // Initial longest-path topological rank assignment.
    for (size_t u : topo_order) {
        for (size_t v : dag_succ[u]) {
            col[v] = std::max(col[v], col[u] + 1);
        }
    }

    // Align all panel nodes to the rightmost rank max_col and position
    // predecessor-free pieces immediately left of their target panel.
    int max_col = 0;
    for (size_t i : topo_order) max_col = std::max(max_col, col[i]);
    for (size_t i : topo_order) {
        if (graph.nodes[i].category == NodeCategory::panel && dag_succ[i].empty()) {
            col[i] = max_col;
        }
    }
    for (size_t i : topo_order) {
        if (graph.nodes[i].category == NodeCategory::piece && dag_pred[i].empty() && !dag_succ[i].empty()) {
            int min_succ = max_col;
            for (size_t v : dag_succ[i]) min_succ = std::min(min_succ, col[v]);
            col[i] = std::max(col[i], std::max(floor_rank[i], min_succ - 1));
        }
    }

    // Rank tightening: pull non-panel upstream nodes toward min(rank[v] - 1)
    // to minimize total edge span sum(rank[v] - rank[u]) while respecting
    // category rank floors and strict forward inequalities rank[u] <= rank[v] - 1.
    auto total_edge_span = [&]() -> std::int64_t {
        std::int64_t span = 0;
        for (const auto& e : dag_edges) {
            if (col[e.v] > col[e.u]) span += static_cast<std::int64_t>(col[e.v] - col[e.u]);
        }
        return span;
    };

    const size_t max_tighten_iters = std::min<size_t>(topo_order.size() + 1, 32);
    std::int64_t prev_span = total_edge_span();
    for (size_t iter = 0; iter < max_tighten_iters; ++iter) {
        bool changed = false;
        // Pull right in reverse topological order when out_deg >= in_deg (or no preds).
        for (size_t ti = topo_order.size(); ti > 0; --ti) {
            const size_t u = topo_order[ti - 1];
            if (graph.nodes[u].category == NodeCategory::panel || dag_succ[u].empty()) continue;
            if (!dag_pred[u].empty() && dag_succ[u].size() < dag_pred[u].size()) continue;
            int hi = std::numeric_limits<int>::max();
            for (size_t v : dag_succ[u]) hi = std::min(hi, col[v] - 1);
            int lo = floor_rank[u];
            for (size_t p : dag_pred[u]) lo = std::max(lo, col[p] + 1);
            const int target = std::max(lo, hi);
            if (target > col[u] && target <= hi) {
                col[u] = target;
                changed = true;
            }
        }
        // Pull left in forward topological order when in_deg > out_deg.
        for (size_t u : topo_order) {
            if (graph.nodes[u].category == NodeCategory::panel || dag_pred[u].empty()) continue;
            if (dag_pred[u].size() <= dag_succ[u].size()) continue;
            int lo = floor_rank[u];
            for (size_t p : dag_pred[u]) lo = std::max(lo, col[p] + 1);
            if (lo < col[u]) {
                col[u] = lo;
                changed = true;
            }
        }
        const std::int64_t cur_span = total_edge_span();
        if (!changed || (iter > 0 && cur_span >= prev_span)) break;
        prev_span = cur_span;
    }

    // Compact any completely empty ranks (e.g. a panel-only blueprint).
    std::set<int> used_cols;
    for (size_t i : topo_order) used_cols.insert(col[i]);
    std::map<int, int> remap;
    int next_col = 0;
    for (int c : used_cols) remap[c] = next_col++;
    for (size_t i : topo_order) {
        col[i] = remap[col[i]];
        out.placements[i].column = col[i];
    }
    out.columns = std::max(next_col, 1);

    // Build connected components over non-band connected real nodes so each
    // independent dataflow subgraph is minimized and aligned cleanly without
    // small auxiliary components pushing the primary graph off-screen or
    // interleaving crossings between unrelated flows.
    const size_t num_layers = static_cast<size_t>(out.columns);
    std::vector<std::vector<size_t>> disconnected_by_col(num_layers);
    std::vector<std::vector<size_t>> undir_adj(n);
    for (const auto& e : dag_edges) {
        if (col[e.u] >= col[e.v]) continue;
        undir_adj[e.u].push_back(e.v);
        undir_adj[e.v].push_back(e.u);
    }

    struct ComponentInfo {
        std::vector<size_t> nodes;
        bool has_saved = false;
        std::int64_t min_saved_center_y = std::numeric_limits<std::int64_t>::max();
        int min_cat_rank = std::numeric_limits<int>::max();
        size_t min_decl_order = std::numeric_limits<size_t>::max();
    };
    std::vector<ComponentInfo> components;
    std::vector<size_t> node_comp(n, std::numeric_limits<size_t>::max());

    for (size_t i = 0; i < n; ++i) {
        if (in_state_band[i]) continue;
        if (incident_count[i] == 0) {
            disconnected_by_col[static_cast<size_t>(col[i])].push_back(i);
            continue;
        }
        if (node_comp[i] != std::numeric_limits<size_t>::max()) continue;
        const size_t cid = components.size();
        ComponentInfo comp;
        std::vector<size_t> queue = {i};
        node_comp[i] = cid;
        for (size_t head = 0; head < queue.size(); ++head) {
            const size_t u = queue[head];
            comp.nodes.push_back(u);
            if (out.placements[u].from_saved) {
                comp.has_saved = true;
                const double cy = static_cast<double>(out.placements[u].y) +
                                  0.5 * static_cast<double>(out.placements[u].height);
                comp.min_saved_center_y =
                    std::min(comp.min_saved_center_y, static_cast<std::int64_t>(std::llround(cy)));
            }
            const int cr = category_sort_rank(graph.nodes[u].category);
            if (cr < comp.min_cat_rank ||
                (cr == comp.min_cat_rank && graph.nodes[u].declaration_order < comp.min_decl_order)) {
                comp.min_cat_rank = cr;
                comp.min_decl_order = graph.nodes[u].declaration_order;
            }
            for (size_t w : undir_adj[u]) {
                if (!in_state_band[w] && incident_count[w] > 0 && node_comp[w] == std::numeric_limits<size_t>::max()) {
                    node_comp[w] = cid;
                    queue.push_back(w);
                }
            }
        }
        components.push_back(std::move(comp));
    }

    std::vector<size_t> comp_order(components.size());
    std::iota(comp_order.begin(), comp_order.end(), size_t(0));
    std::stable_sort(comp_order.begin(), comp_order.end(), [&](size_t a, size_t b) {
        const ComponentInfo& ca = components[a];
        const ComponentInfo& cb = components[b];
        if (ca.has_saved != cb.has_saved) return ca.has_saved;
        if (ca.has_saved && ca.min_saved_center_y != cb.min_saved_center_y) {
            return ca.min_saved_center_y < cb.min_saved_center_y;
        }
        if (ca.nodes.size() != cb.nodes.size()) return ca.nodes.size() > cb.nodes.size();
        if (ca.min_cat_rank != cb.min_cat_rank) return ca.min_cat_rank < cb.min_cat_rank;
        return ca.min_decl_order < cb.min_decl_order;
    });

    std::vector<std::vector<DirectedEdge>> comp_edges(components.size());
    for (const auto& e : dag_edges) {
        if (col[e.u] >= col[e.v]) continue;
        const size_t cid = node_comp[e.u];
        if (cid < components.size() && cid == node_comp[e.v]) {
            comp_edges[cid].push_back(e);
        }
    }

    std::vector<bool> placed(n, false);
    for (size_t i = 0; i < n; ++i) {
        if (out.placements[i].from_saved) placed[i] = true;
    }

    std::vector<float> col_next_y(num_layers, m.margin_y);
    float main_bottom = m.margin_y;
    for (size_t i = 0; i < n; ++i) {
        if (!in_state_band[i] && out.placements[i].from_saved) {
            main_bottom = std::max(main_bottom, out.placements[i].y + out.placements[i].height);
        }
    }

    const float dummy_pin_off = 0.5f * m.pin_row_height;

    for (size_t cid : comp_order) {
        const ComponentInfo& comp = components[cid];
        if (comp.nodes.empty()) continue;

        int min_c = out.columns;
        int max_c = 0;
        for (size_t u : comp.nodes) {
            min_c = std::min(min_c, col[u]);
            max_c = std::max(max_c, col[u]);
        }
        const size_t local_layers = static_cast<size_t>(max_c - min_c + 1);

        std::vector<LayeredVertex> verts;
        verts.reserve(comp.nodes.size() + comp_edges[cid].size());
        std::vector<size_t> real_to_local(n, std::numeric_limits<size_t>::max());
        std::vector<std::vector<size_t>> layers(local_layers);
        float max_comp_node_h = 0.0f;

        for (size_t u : comp.nodes) {
            const size_t lv_idx = verts.size();
            real_to_local[u] = lv_idx;
            LayeredVertex lv;
            lv.is_dummy = false;
            lv.from_saved = out.placements[u].from_saved;
            lv.real_index = u;
            lv.layer = col[u] - min_c;
            lv.height = out.placements[u].height;
            lv.saved_center_y = out.placements[u].y + 0.5f * out.placements[u].height;
            lv.cat_rank = category_sort_rank(graph.nodes[u].category);
            lv.decl_order = graph.nodes[u].declaration_order;
            max_comp_node_h = std::max(max_comp_node_h, lv.height);
            verts.push_back(lv);
            layers[static_cast<size_t>(lv.layer)].push_back(lv_idx);
        }

        // Subdivide multi-rank edges in this component into dummy routing chains.
        std::vector<std::vector<BilayerSeg>> bilayer_segs(local_layers > 0 ? local_layers - 1 : 0);
        size_t next_seg_id = 0;
        for (const auto& e : comp_edges[cid]) {
            const int ru = col[e.u] - min_c;
            const int rv = col[e.v] - min_c;
            const size_t lu = real_to_local[e.u];
            const size_t lv = real_to_local[e.v];
            if (ru >= rv) continue;
            if (rv - ru == 1) {
                bilayer_segs[static_cast<size_t>(ru)].push_back(
                    {next_seg_id++, lu, lv, e.u_pin_off, e.v_pin_off, false});
                continue;
            }
            size_t prev_v = lu;
            float prev_off = e.u_pin_off;
            for (int r = ru + 1; r < rv; ++r) {
                const size_t d_idx = verts.size();
                LayeredVertex dv;
                dv.is_dummy = true;
                dv.from_saved = false;
                dv.orig_edge_idx = e.orig_index;
                dv.layer = r;
                dv.height = m.pin_row_height;
                verts.push_back(dv);
                layers[static_cast<size_t>(r)].push_back(d_idx);
                const bool is_inner = (r > ru + 1);
                bilayer_segs[static_cast<size_t>(r - 1)].push_back(
                    {next_seg_id++, prev_v, d_idx, prev_off, dummy_pin_off, is_inner});
                prev_v = d_idx;
                prev_off = dummy_pin_off;
                ++out.dummy_nodes;
            }
            bilayer_segs[static_cast<size_t>(rv - 1)].push_back(
                {next_seg_id++, prev_v, lv, prev_off, e.v_pin_off, false});
        }

        // --------------------------------------------------------------------
        // Phase 3: Port-aware bilayer crossing minimization with Gansner
        //          weighted median sweeps, adjacent-pair transpose, and
        //          exact 1-layer sifting.
        // --------------------------------------------------------------------
        const size_t num_v = verts.size();
        std::vector<std::vector<BilayerSeg>> left_segs(num_v);
        std::vector<std::vector<BilayerSeg>> right_segs(num_v);
        for (size_t l = 0; l + 1 < local_layers; ++l) {
            for (const auto& s : bilayer_segs[l]) {
                right_segs[s.u].push_back(s);
                left_segs[s.v].push_back(s);
            }
        }

        auto initial_less = [&](size_t a, size_t b) -> bool {
            const LayeredVertex& va = verts[a];
            const LayeredVertex& vb = verts[b];
            if (va.from_saved != vb.from_saved) return va.from_saved;
            if (va.from_saved) {
                const std::int64_t qa = static_cast<std::int64_t>(std::llround(static_cast<double>(va.saved_center_y)));
                const std::int64_t qb = static_cast<std::int64_t>(std::llround(static_cast<double>(vb.saved_center_y)));
                if (qa != qb) return qa < qb;
                if (va.cat_rank != vb.cat_rank) return va.cat_rank < vb.cat_rank;
                return va.decl_order < vb.decl_order;
            }
            if (va.is_dummy != vb.is_dummy) return !va.is_dummy;
            if (!va.is_dummy) {
                if (va.cat_rank != vb.cat_rank) return va.cat_rank < vb.cat_rank;
                return va.decl_order < vb.decl_order;
            }
            return va.orig_edge_idx < vb.orig_edge_idx;
        };

        std::vector<size_t> pos_in_layer(num_v, 0);
        auto sync_layer_positions = [&](size_t l) {
            for (size_t i = 0; i < layers[l].size(); ++i) pos_in_layer[layers[l][i]] = i;
        };
        for (size_t l = 0; l < local_layers; ++l) {
            std::stable_sort(layers[l].begin(), layers[l].end(), initial_less);
            sync_layer_positions(l);
        }

        auto total_crossings = [&]() -> size_t {
            size_t total = 0;
            for (size_t l = 0; l + 1 < local_layers; ++l) {
                total += count_bilayer_crossings(bilayer_segs[l], pos_in_layer);
            }
            return total;
        };

        auto pair_crossings = [&](size_t a, size_t b) -> std::pair<size_t, size_t> {
            size_t before = 0;
            size_t after = 0;
            for (const auto& sa : left_segs[a]) {
                const PortKey ka = {pos_in_layer[sa.u], quantize_px(sa.u_pin_off)};
                for (const auto& sb : left_segs[b]) {
                    const PortKey kb = {pos_in_layer[sb.u], quantize_px(sb.u_pin_off)};
                    if (ka > kb) ++before;
                    else if (ka < kb) ++after;
                }
            }
            for (const auto& sa : right_segs[a]) {
                const PortKey ka = {pos_in_layer[sa.v], quantize_px(sa.v_pin_off)};
                for (const auto& sb : right_segs[b]) {
                    const PortKey kb = {pos_in_layer[sb.v], quantize_px(sb.v_pin_off)};
                    if (ka > kb) ++before;
                    else if (ka < kb) ++after;
                }
            }
            return {before, after};
        };

        auto transpose_layer = [&](size_t l) {
            auto& layer = layers[l];
            if (layer.size() < 2) return;
            for (size_t pass = 0; pass < layer.size(); ++pass) {
                bool improved = false;
                for (size_t i = 0; i + 1 < layer.size(); ++i) {
                    const size_t a = layer[i];
                    const size_t b = layer[i + 1];
                    if (verts[a].from_saved || verts[b].from_saved) continue;
                    const auto [before, after] = pair_crossings(a, b);
                    if (after < before) {
                        std::swap(layer[i], layer[i + 1]);
                        pos_in_layer[b] = i;
                        pos_in_layer[a] = i + 1;
                        improved = true;
                    }
                }
                if (!improved) break;
            }
        };

        auto sift_layer = [&](size_t l) {
            auto& layer = layers[l];
            if (layer.size() < 3) return;
            std::vector<size_t> order;
            order.reserve(layer.size());
            for (size_t v : layer) {
                if (!verts[v].from_saved) order.push_back(v);
            }
            std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) {
                const size_t da = left_segs[a].size() + right_segs[a].size();
                const size_t db = left_segs[b].size() + right_segs[b].size();
                if (da != db) return da > db;
                return pos_in_layer[a] < pos_in_layer[b];
            });

            for (size_t v : order) {
                const size_t start_pos = pos_in_layer[v];
                size_t seg_lo = start_pos;
                while (seg_lo > 0 && !verts[layer[seg_lo - 1]].from_saved) --seg_lo;
                size_t seg_hi = start_pos;
                while (seg_hi + 1 < layer.size() && !verts[layer[seg_hi + 1]].from_saved) ++seg_hi;
                if (seg_lo == seg_hi) continue;

                size_t cur = start_pos;
                std::ptrdiff_t delta = 0;
                std::ptrdiff_t best_delta = 0;
                size_t best_pos = start_pos;

                auto swap_adj = [&](size_t left_idx) {
                    const size_t a = layer[left_idx];
                    const size_t b = layer[left_idx + 1];
                    const auto [before, after] = pair_crossings(a, b);
                    std::swap(layer[left_idx], layer[left_idx + 1]);
                    pos_in_layer[b] = left_idx;
                    pos_in_layer[a] = left_idx + 1;
                    delta += static_cast<std::ptrdiff_t>(after) - static_cast<std::ptrdiff_t>(before);
                };

                while (cur > seg_lo) {
                    swap_adj(cur - 1);
                    --cur;
                    if (delta < best_delta) {
                        best_delta = delta;
                        best_pos = cur;
                    }
                }
                while (cur < seg_hi) {
                    swap_adj(cur);
                    ++cur;
                    if (delta < best_delta) {
                        best_delta = delta;
                        best_pos = cur;
                    }
                }
                while (cur > best_pos) {
                    swap_adj(cur - 1);
                    --cur;
                }
            }
        };

        auto order_layer = [&](size_t l, bool use_left_adj) {
            auto& layer = layers[l];
            if (layer.size() < 2) return;
            struct SortItem {
                size_t v = 0;
                std::int64_t qscore = 0;
            };
            std::vector<size_t> movable_slots;
            std::vector<SortItem> movable_items;
            movable_slots.reserve(layer.size());
            movable_items.reserve(layer.size());
            std::vector<double> vals;

            for (size_t slot = 0; slot < layer.size(); ++slot) {
                const size_t v = layer[slot];
                if (verts[v].from_saved) continue;
                const auto& segs = use_left_adj ? left_segs[v] : right_segs[v];
                if (segs.empty()) continue;

                vals.clear();
                vals.reserve(segs.size());
                for (const auto& s : segs) {
                    const size_t other = use_left_adj ? s.u : s.v;
                    const float other_off = use_left_adj ? s.u_pin_off : s.v_pin_off;
                    const double other_h = std::max(static_cast<double>(verts[other].height), 1.0);
                    const double port_delta = 0.8 * (static_cast<double>(other_off) / other_h - 0.5);
                    vals.push_back(static_cast<double>(pos_in_layer[other]) + port_delta);
                }
                std::sort(vals.begin(), vals.end());
                const size_t d = vals.size();
                double score = vals[0];
                if (d == 2) {
                    score = 0.5 * (vals[0] + vals[1]);
                } else if (d % 2 == 1) {
                    score = vals[d / 2];
                } else if (d >= 4) {
                    const size_t mid = d / 2;
                    const double left_span = vals[mid - 1] - vals[0];
                    const double right_span = vals[d - 1] - vals[mid];
                    if (left_span + right_span > 1e-9) {
                        score = (vals[mid - 1] * right_span + vals[mid] * left_span) / (left_span + right_span);
                    } else {
                        score = 0.5 * (vals[mid - 1] + vals[mid]);
                    }
                }
                movable_slots.push_back(slot);
                movable_items.push_back({v, static_cast<std::int64_t>(std::llround(score * 1024.0))});
            }

            std::stable_sort(movable_items.begin(), movable_items.end(), [&](const SortItem& a, const SortItem& b) {
                if (a.qscore != b.qscore) return a.qscore < b.qscore;
                const LayeredVertex& va = verts[a.v];
                const LayeredVertex& vb = verts[b.v];
                if (va.is_dummy != vb.is_dummy) return !va.is_dummy;
                if (!va.is_dummy) {
                    if (va.cat_rank != vb.cat_rank) return va.cat_rank < vb.cat_rank;
                    return va.decl_order < vb.decl_order;
                }
                return va.orig_edge_idx < vb.orig_edge_idx;
            });

            for (size_t i = 0; i < movable_slots.size(); ++i) {
                layer[movable_slots[i]] = movable_items[i].v;
            }
            sync_layer_positions(l);
        };

        const std::vector<std::vector<size_t>> init_layers = layers;
        std::vector<std::vector<size_t>> rev_init_layers = init_layers;
        for (size_t l = 0; l < local_layers; ++l) {
            auto& layer = rev_init_layers[l];
            size_t first_unsaved = 0;
            while (first_unsaved < layer.size() && verts[layer[first_unsaved]].from_saved) ++first_unsaved;
            std::reverse(layer.begin() + static_cast<std::ptrdiff_t>(first_unsaved), layer.end());
        }

        size_t best_crossings = total_crossings();
        std::vector<std::vector<size_t>> best_layers = layers;
        if (local_layers >= 2) {
            constexpr size_t kMaxSweeps = 24;
            for (int trial = 0; trial < 4; ++trial) {
                const bool use_rev = (trial >= 2);
                const int start_dir = (trial == 1 || trial == 2) ? 1 : 0;
                layers = use_rev ? rev_init_layers : init_layers;
                for (size_t l = 0; l < local_layers; ++l) sync_layer_positions(l);
                size_t local_best = total_crossings();
                if (local_best < best_crossings) {
                    best_crossings = local_best;
                    best_layers = layers;
                }
                size_t stale_sweeps = 0;
                for (size_t sweep = 0; sweep < kMaxSweeps; ++sweep) {
                    const bool forward = ((static_cast<int>(sweep) + start_dir) % 2) == 0;
                    if (forward) {
                        for (size_t l = 1; l < local_layers; ++l) order_layer(l, true);
                        for (size_t l = 0; l < local_layers; ++l) transpose_layer(l);
                        for (size_t l = 0; l < local_layers; ++l) sift_layer(l);
                    } else {
                        for (size_t l = local_layers - 1; l > 0; --l) order_layer(l - 1, false);
                        for (size_t l = local_layers; l > 0; --l) transpose_layer(l - 1);
                        for (size_t l = local_layers; l > 0; --l) sift_layer(l - 1);
                    }
                    const size_t cur = total_crossings();
                    if (cur < local_best) {
                        local_best = cur;
                        stale_sweeps = 0;
                    } else {
                        ++stale_sweeps;
                    }
                    if (cur < best_crossings) {
                        best_crossings = cur;
                        best_layers = layers;
                    }
                    if (best_crossings == 0) break;
                    if (stale_sweeps >= 6) break;
                }
                if (best_crossings == 0) break;
            }
        }
        layers = std::move(best_layers);
        for (size_t l = 0; l < local_layers; ++l) sync_layer_positions(l);
        out.edge_crossings += best_crossings;

        // --------------------------------------------------------------------
        // Phase 4: Brandes-Kopf vertical coordinate assignment with Type-1
        //          conflicts, variable heights, exact port alignment, and
        //          bounded intra-column slack compaction.
        // --------------------------------------------------------------------
        std::vector<bool> type1_conflict(next_seg_id, false);
        if (local_layers >= 4) {
            for (size_t l = 1; l + 2 < local_layers; ++l) {
                std::vector<const BilayerSeg*> inner_segs;
                for (const auto& s : bilayer_segs[l]) {
                    if (s.is_inner) inner_segs.push_back(&s);
                }
                if (inner_segs.empty()) continue;
                for (const auto& s : bilayer_segs[l]) {
                    if (s.is_inner) continue;
                    for (const BilayerSeg* in_s : inner_segs) {
                        if (segs_cross(s, *in_s, pos_in_layer)) {
                            type1_conflict[s.id] = true;
                            break;
                        }
                    }
                }
            }
        }

        std::array<std::vector<float>, 4> dir_y;
        dir_y[0] = run_bk_direction(layers, bilayer_segs, verts, type1_conflict, m.row_gap, false, false);
        dir_y[1] = run_bk_direction(layers, bilayer_segs, verts, type1_conflict, m.row_gap, false, true);
        dir_y[2] = run_bk_direction(layers, bilayer_segs, verts, type1_conflict, m.row_gap, true, false);
        dir_y[3] = run_bk_direction(layers, bilayer_segs, verts, type1_conflict, m.row_gap, true, true);

        std::array<float, 4> min_d = {};
        std::array<float, 4> max_d = {};
        size_t best_d = 0;
        float best_span = std::numeric_limits<float>::max();
        for (size_t d = 0; d < 4; ++d) {
            float lo = std::numeric_limits<float>::max();
            float hi = std::numeric_limits<float>::lowest();
            for (size_t l = 0; l < local_layers; ++l) {
                for (size_t v : layers[l]) {
                    lo = std::min(lo, dir_y[d][v]);
                    hi = std::max(hi, dir_y[d][v] + verts[v].height);
                }
            }
            if (lo > hi) {
                lo = 0.0f;
                hi = 0.0f;
            }
            min_d[d] = lo;
            max_d[d] = hi;
            const float span = hi - lo;
            if (span < best_span) {
                best_span = span;
                best_d = d;
            }
        }

        for (size_t d = 0; d < 4; ++d) {
            const bool top_biased = (d == 0 || d == 2);
            const float shift = top_biased ? (min_d[best_d] - min_d[d]) : (max_d[best_d] - max_d[d]);
            for (size_t l = 0; l < local_layers; ++l) {
                for (size_t v : layers[l]) dir_y[d][v] += shift;
            }
        }

        std::vector<float> y_bal(num_v, 0.0f);
        for (size_t l = 0; l < local_layers; ++l) {
            for (size_t v : layers[l]) {
                std::array<float, 4> vals = {dir_y[0][v], dir_y[1][v], dir_y[2][v], dir_y[3][v]};
                std::sort(vals.begin(), vals.end());
                y_bal[v] = 0.5f * (vals[1] + vals[2]);
            }
        }

        float min_real_y = std::numeric_limits<float>::max();
        float comp_base_y = std::numeric_limits<float>::max();
        for (size_t l = 0; l < local_layers; ++l) {
            const size_t global_c = static_cast<size_t>(min_c) + l;
            for (size_t v : layers[l]) {
                if (!verts[v].is_dummy && !verts[v].from_saved) {
                    min_real_y = std::min(min_real_y, y_bal[v]);
                    comp_base_y = std::min(comp_base_y, col_next_y[global_c]);
                }
            }
        }
        if (!std::isfinite(comp_base_y) || comp_base_y > std::numeric_limits<float>::max() * 0.5f) {
            comp_base_y = m.margin_y;
        }
        const float shift_y = std::isfinite(min_real_y) && min_real_y < std::numeric_limits<float>::max() * 0.5f
                                  ? (comp_base_y - min_real_y)
                                  : 0.0f;

        // Bound vertical slack inside columns so short columns next to a tall
        // dense column stay visually compact while preserving horizontal pin
        // alignment and full multi-dummy routing corridors.
        const float safe_row_gap = std::max(0.0f, m.row_gap);
        const float max_top_air = std::max(0.0f, std::min(max_comp_node_h, 12.0f * safe_row_gap));
        const float base_max_inter_gap = std::max(safe_row_gap, std::round(1.5f * safe_row_gap));

        for (size_t l = 0; l < local_layers; ++l) {
            const size_t global_c = static_cast<size_t>(min_c) + l;
            const float x = m.margin_x + static_cast<float>(global_c) * (m.node_width + m.column_gap);
            bool placed_first_in_col = false;
            float prev_bottom = col_next_y[global_c];
            float inter_dummy_corridor = 0.0f;

            for (size_t v : layers[l]) {
                if (verts[v].is_dummy) {
                    inter_dummy_corridor += std::max(0.0f, verts[v].height) + safe_row_gap;
                    continue;
                }
                const size_t i = verts[v].real_index;
                NodePlacement& pl = out.placements[i];
                if (pl.from_saved) {
                    inter_dummy_corridor = 0.0f;
                    continue;
                }

                pl.x = x;
                const float desired_y = std::round(y_bal[v] + shift_y);
                const float min_y_here =
                    placed_first_in_col ? (prev_bottom + safe_row_gap + inter_dummy_corridor)
                                        : (col_next_y[global_c] + inter_dummy_corridor);
                const float max_y_here = std::max(
                    min_y_here,
                    placed_first_in_col ? (prev_bottom + base_max_inter_gap + inter_dummy_corridor)
                                        : (col_next_y[global_c] + max_top_air + inter_dummy_corridor));
                pl.y = std::clamp(desired_y, min_y_here, max_y_here);
                inter_dummy_corridor = 0.0f;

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
                placed_first_in_col = true;
                prev_bottom = pl.y + pl.height;
                col_next_y[global_c] = prev_bottom + m.row_gap;
                main_bottom = std::max(main_bottom, prev_bottom);
            }
        }
    }

    // Place isolated non-band nodes cleanly below the connected flow in their column.
    for (size_t c = 0; c < num_layers; ++c) {
        const float x = m.margin_x + static_cast<float>(c) * (m.node_width + m.column_gap);
        auto& disc = disconnected_by_col[c];
        std::stable_sort(disc.begin(), disc.end(), [&](size_t a, size_t b) {
            const int ra = category_sort_rank(graph.nodes[a].category);
            const int rb = category_sort_rank(graph.nodes[b].category);
            if (ra != rb) return ra < rb;
            return graph.nodes[a].declaration_order < graph.nodes[b].declaration_order;
        });
        for (size_t i : disc) {
            NodePlacement& pl = out.placements[i];
            if (pl.from_saved) {
                main_bottom = std::max(main_bottom, pl.y + pl.height);
                continue;
            }
            pl.x = x;
            pl.y = col_next_y[c];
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
            col_next_y[c] = pl.y + pl.height + m.row_gap;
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
