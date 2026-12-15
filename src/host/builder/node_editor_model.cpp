// node_editor_model.cpp: Blueprint v4 to NodeGraphModel projection (node_editor_model.h).
#include "builder/node_editor_model.h"

#include "builder/builder_pane_edits.h"

#include <caliper_builder/session/piece_library.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <set>
#include <sstream>
#include <utility>

namespace caliper_host {

namespace blueprint = caliper_builder::blueprint;
using nlohmann::json;

const char* node_category_label(NodeCategory category) {
    switch (category) {
        case NodeCategory::catalog: return "Catalog";
        case NodeCategory::source: return "Source";
        case NodeCategory::state: return "State";
        case NodeCategory::control: return "Control";
        case NodeCategory::program: return "GPU Program";
        case NodeCategory::piece: return "Piece";
        case NodeCategory::panel: return "Panel";
        case NodeCategory::entity: return "Scene Entity";
    }
    return "Node";
}

const char* node_category_badge(NodeCategory category) {
    switch (category) {
        case NodeCategory::catalog: return "CATALOG";
        case NodeCategory::source: return "SOURCE";
        case NodeCategory::state: return "STATE";
        case NodeCategory::control: return "CONTROL";
        case NodeCategory::program: return "WGSL";
        case NodeCategory::piece: return "PIECE";
        case NodeCategory::panel: return "PANEL";
        case NodeCategory::entity: return "ENTITY";
    }
    return "NODE";
}

const char* edge_kind_label(EdgeKind kind) {
    switch (kind) {
        case EdgeKind::catalog_origin: return "Catalog Origin";
        case EdgeKind::source_chain: return "Source Chain";
        case EdgeKind::program_input: return "Program Input";
        case EdgeKind::live_bridge: return "Live Bridge";
        case EdgeKind::program_panel: return "Program Panel";
        case EdgeKind::panel_bind: return "Panel Binding";
        case EdgeKind::state_write: return "State Write";
        case EdgeKind::reference: return "Reference";
    }
    return "Wire";
}

const NodePin* GraphNode::find_pin(std::string_view port, PinDirection dir) const {
    const auto& list = dir == PinDirection::input ? inputs : outputs;
    for (const auto& p : list)
        if (p.port == port) return &p;
    return nullptr;
}

const GraphNode* NodeGraphModel::find_node(std::string_view key) const {
    const auto it = node_index.find(std::string(key));
    return it == node_index.end() ? nullptr : &nodes[it->second];
}

const GraphNode* NodeGraphModel::find_node_by_id(int imnodes_id) const {
    const auto it = node_by_id.find(imnodes_id);
    return it == node_by_id.end() ? nullptr : &nodes[it->second];
}

const GraphEdge* NodeGraphModel::find_edge_by_id(int imnodes_id) const {
    const auto it = edge_by_id.find(imnodes_id);
    return it == edge_by_id.end() ? nullptr : &edges[it->second];
}

bool NodeGraphModel::find_pin_by_id(int imnodes_id, const GraphNode** out_node, const NodePin** out_pin) const {
    const auto it = pin_by_id.find(imnodes_id);
    if (it == pin_by_id.end()) return false;
    const NodePinRef& ref = it->second;
    if (ref.node_index >= nodes.size()) return false;
    const GraphNode& node = nodes[ref.node_index];
    const auto& pins = ref.direction == PinDirection::input ? node.inputs : node.outputs;
    if (ref.pin_index >= pins.size()) return false;
    if (out_node) *out_node = &node;
    if (out_pin) *out_pin = &pins[ref.pin_index];
    return true;
}

bool NodeGraphModel::has_edge(std::string_view from_node, std::string_view from_port, std::string_view to_node,
                              std::string_view to_port) const {
    for (const auto& e : edges) {
        if (e.from_node == from_node && e.from_port == from_port && e.to_node == to_node && e.to_port == to_port)
            return true;
    }
    return false;
}

size_t NodeGraphModel::count_category(NodeCategory category) const {
    size_t n = 0;
    for (const auto& node : nodes)
        if (node.category == category) ++n;
    return n;
}

size_t NodeGraphModel::count_edges(EdgeKind kind) const {
    size_t n = 0;
    for (const auto& e : edges)
        if (e.kind == kind) ++n;
    return n;
}

namespace {

constexpr int kNodeIdTag = 0x10000000;
constexpr int kPinIdTag = 0x20000000;
constexpr int kStaticIdTag = 0x30000000;
constexpr int kLinkIdTag = 0x40000000;
constexpr uint32_t kIdMask = 0x0FFFFFFFu;

uint32_t fnv1a_32(std::string_view s) {
    uint32_t h = 2166136261u;
    for (unsigned char c : s) {
        h ^= static_cast<uint32_t>(c);
        h *= 16777619u;
    }
    return h;
}

int alloc_id(int tag, std::string_view key, std::set<int>& used) {
    uint32_t h = fnv1a_32(key) & kIdMask;
    if (h == 0u) h = 1u;
    int id = tag | static_cast<int>(h);
    while (!used.insert(id).second) {
        h = (h + 1u) & kIdMask;
        if (h == 0u) h = 1u;
        id = tag | static_cast<int>(h);
    }
    return id;
}

std::string fmt_double(double v) {
    char buf[64];
    if (std::isfinite(v) && std::fabs(v - std::round(v)) < 1e-12 && std::fabs(v) < 1e15) {
        std::snprintf(buf, sizeof buf, "%.0f", v);
    } else {
        std::snprintf(buf, sizeof buf, "%.4g", v);
    }
    return buf;
}

std::string fmt_json_compact(const json& v) {
    if (v.is_null()) return "null";
    if (v.is_boolean()) return v.get<bool>() ? "true" : "false";
    if (v.is_number_integer()) return std::to_string(v.get<int64_t>());
    if (v.is_number_unsigned()) return std::to_string(v.get<uint64_t>());
    if (v.is_number_float()) return fmt_double(v.get<double>());
    if (v.is_string()) {
        std::string s = v.get<std::string>();
        if (s.size() > 18) s = s.substr(0, 15) + "...";
        return "\"" + s + "\"";
    }
    if (v.is_array()) {
        std::string out = "[";
        for (size_t i = 0; i < v.size() && i < 3; ++i) {
            if (i) out += ", ";
            out += fmt_json_compact(v[i]);
        }
        if (v.size() > 3) out += ", ...";
        out += "]";
        return out;
    }
    return "{...}";
}

std::string format_transform_step(const blueprint::Transform& t) {
    std::string s = blueprint::to_string(t.op);
    if (!t.axis.empty()) {
        s += " ax=";
        if (t.axis.size() == 1) {
            s += std::to_string(t.axis[0]);
        } else {
            s += "[";
            for (size_t i = 0; i < t.axis.size(); ++i) {
                if (i) s += ",";
                s += std::to_string(t.axis[i]);
            }
            s += "]";
        }
    }
    if (t.fn) s += " " + *t.fn;
    if (t.mode) s += " " + *t.mode;
    if (t.index) s += " @" + std::to_string(*t.index);
    else if (t.references.count("index")) s += " @ref";
    if (t.start || t.stop) {
        s += " [";
        if (t.start) s += std::to_string(*t.start);
        s += ":";
        if (t.stop) s += std::to_string(*t.stop);
        if (t.step) s += ":" + std::to_string(*t.step);
        s += "]";
    }
    if (t.steps) s += " n=" + std::to_string(*t.steps);
    else if (t.references.count("steps")) s += " n=ref";
    if (t.max_cells) s += " <=" + std::to_string(*t.max_cells);
    if (t.max_points) s += " <=" + std::to_string(*t.max_points);
    return s;
}

std::string catalog_prefix(std::string_view cid) {
    const size_t colon = cid.find(':');
    return colon == std::string_view::npos ? std::string("catalog") : std::string(cid.substr(0, colon));
}

std::string catalog_short_name(std::string_view cid) {
    const size_t colon = cid.find(':');
    return colon == std::string_view::npos ? std::string(cid) : std::string(cid.substr(colon + 1));
}

// Returns the program id when `cid` is "live:program.<id>" and `<id>` exists as a standalone
// (non-piece) program publishing pixels or a tensor live bridge.
std::optional<std::string> live_bridge_program_id(std::string_view cid, const blueprint::Blueprint& bp) {
    constexpr std::string_view kPrefix = "live:program.";
    if (cid.size() <= kPrefix.size() || cid.substr(0, kPrefix.size()) != kPrefix) return std::nullopt;
    const std::string_view pid = cid.substr(kPrefix.size());
    const blueprint::Program* prog = bp.find_program(pid);
    if (!prog || blueprint::is_piece_instance(*prog)) return std::nullopt;
    if (prog->output.kind != blueprint::OutputKind::pixels && prog->output.kind != blueprint::OutputKind::tensor)
        return std::nullopt;
    return std::string(pid);
}

// Parses "program:<id>/<resource>" from Program::bind values.
bool parse_program_resource_ref(std::string_view value, std::string& prog_id, std::string& res_id) {
    constexpr std::string_view kPrefix = "program:";
    if (value.size() <= kPrefix.size() || value.substr(0, kPrefix.size()) != kPrefix) return false;
    const std::string_view rest = value.substr(kPrefix.size());
    const size_t slash = rest.find('/');
    if (slash == std::string_view::npos || slash == 0 || slash + 1 >= rest.size()) return false;
    prog_id = std::string(rest.substr(0, slash));
    res_id = std::string(rest.substr(slash + 1));
    return true;
}

// Splits "<source_id>" or "<source_id>.<column>".
void split_source_binding(std::string_view binding, std::string& src_id, std::string& col) {
    const size_t dot = binding.find('.');
    if (dot == std::string_view::npos) {
        src_id = std::string(binding);
        col.clear();
    } else {
        src_id = std::string(binding.substr(0, dot));
        col = std::string(binding.substr(dot + 1));
    }
}

PieceMetadata metadata_from_piece(const blueprint::Piece& piece) {
    PieceMetadata meta;
    for (const auto& in : piece.inputs) meta.inputs.push_back(in.name);
    for (const auto& p : piece.params) meta.params.push_back(p.name);
    for (const auto& r : piece.resources) {
        if (r.publish) meta.published_resources.emplace_back(r.id, blueprint::resource_kind_name(r.kind));
    }
    meta.has_draw = piece.draw.has_value();
    meta.has_ui = piece.ui.has_value();
    return meta;
}

struct GraphBuilder {
    const blueprint::Blueprint& bp;
    const PieceMetaLookup& piece_lookup;
    NodeGraphModel model;
    std::set<int> used_ids;
    std::set<std::string> seen_edges;
    size_t next_order = 0;

    GraphBuilder(const blueprint::Blueprint& blueprint_in, const PieceMetaLookup& lookup_in)
        : bp(blueprint_in), piece_lookup(lookup_in) {}

    GraphNode& add_or_get_node(const std::string& key, NodeCategory cat, const std::string& bp_id,
                               const std::string& title, const std::string& subtitle) {
        const auto it = model.node_index.find(key);
        if (it != model.node_index.end()) return model.nodes[it->second];
        const size_t idx = model.nodes.size();
        GraphNode node;
        node.key = key;
        node.blueprint_id = bp_id;
        node.category = cat;
        node.title = title.empty() ? bp_id : title;
        node.subtitle = subtitle;
        node.imnodes_id = alloc_id(kNodeIdTag, key, used_ids);
        node.static_attr_id = alloc_id(kStaticIdTag, key + "#body", used_ids);
        node.declaration_order = next_order++;
        model.nodes.push_back(std::move(node));
        model.node_index[key] = idx;
        model.node_by_id[model.nodes[idx].imnodes_id] = idx;
        return model.nodes[idx];
    }

    GraphNode* find_node_mut(const std::string& key) {
        const auto it = model.node_index.find(key);
        return it == model.node_index.end() ? nullptr : &model.nodes[it->second];
    }

    int ensure_pin(GraphNode& node, const std::string& port, const std::string& label, PinDirection dir,
                   PinKind kind, const std::string& detail = {}) {
        auto& list = dir == PinDirection::input ? node.inputs : node.outputs;
        for (auto& p : list) {
            if (p.port == port) {
                if (p.detail.empty() && !detail.empty()) p.detail = detail;
                return p.imnodes_id;
            }
        }
        NodePin pin;
        pin.port = port;
        pin.label = label.empty() ? port : label;
        pin.detail = detail;
        pin.direction = dir;
        pin.kind = kind;
        const std::string dir_tag = dir == PinDirection::input ? ":in:" : ":out:";
        pin.imnodes_id = alloc_id(kPinIdTag, node.key + dir_tag + port, used_ids);
        list.push_back(std::move(pin));
        return list.back().imnodes_id;
    }

    GraphNode& ensure_catalog_node(const std::string& cid) {
        const std::string key = "catalog:" + cid;
        const std::string prefix = catalog_prefix(cid);
        const std::string short_name = catalog_short_name(cid);
        std::string title = short_name;
        std::string sub = prefix;
        if (short_name.size() > 16) {
            const size_t dot = short_name.rfind('.');
            if (dot != std::string::npos && dot > 0 && dot + 1 < short_name.size()) {
                title = short_name.substr(dot + 1);
                sub = prefix + " \xC2\xB7 " + short_name.substr(0, dot);
            }
        }
        GraphNode& node = add_or_get_node(key, NodeCategory::catalog, cid, title, sub);
        if (node.tooltip.empty()) node.tooltip = "Catalog stream: " + cid;
        ensure_pin(node, "out", "out", PinDirection::output, PinKind::data, cid);
        return node;
    }

    GraphNode& ensure_cursor_state_node() {
        const std::string key = "state:cursor";
        GraphNode& node = add_or_get_node(key, NodeCategory::state, blueprint::kCursorState, "Time Cursor",
                                          "cursor · built-in");
        if (node.tooltip.empty()) node.tooltip = "Built-in time cursor state variable";
        ensure_pin(node, "write", "write", PinDirection::input, PinKind::state_write, "transport / cursor.set");
        ensure_pin(node, "value", "value", PinDirection::output, PinKind::reference, "cursor step");
        return node;
    }

    void add_edge(EdgeKind kind, const std::string& from_node_key, const std::string& from_port,
                  const std::string& to_node_key, const std::string& to_port, const std::string& field_summary) {
        GraphNode* src = find_node_mut(from_node_key);
        GraphNode* dst = find_node_mut(to_node_key);
        if (!src || !dst) return;
        const NodePin* src_pin = src->find_pin(from_port, PinDirection::output);
        const NodePin* dst_pin = dst->find_pin(to_port, PinDirection::input);
        if (!src_pin || !dst_pin) return;

        const std::string dedup = from_node_key + "|" + from_port + "->" + to_node_key + "|" + to_port + "|" +
                                  std::to_string(static_cast<int>(kind));
        if (!seen_edges.insert(dedup).second) return;

        GraphEdge edge;
        edge.key = dedup;
        edge.kind = kind;
        edge.from_node = from_node_key;
        edge.from_port = from_port;
        edge.to_node = to_node_key;
        edge.to_port = to_port;
        edge.field_summary = field_summary;
        edge.from_pin_id = src_pin->imnodes_id;
        edge.to_pin_id = dst_pin->imnodes_id;
        edge.imnodes_id = alloc_id(kLinkIdTag, dedup, used_ids);
        const size_t idx = model.edges.size();
        model.edges.push_back(std::move(edge));
        model.edge_by_id[model.edges[idx].imnodes_id] = idx;
    }

    void wire_reference(const blueprint::Reference& ref, const std::string& target_node_key,
                        const std::string& target_port, const std::string& field_summary) {
        std::string src_key;
        std::string src_port;
        if (ref.kind == blueprint::Reference::Kind::state) {
            if (ref.target == blueprint::kCursorState) {
                ensure_cursor_state_node();
                src_key = "state:cursor";
            } else {
                src_key = "state:" + ref.target;
            }
            src_port = "value";
            if (GraphNode* sn = find_node_mut(src_key)) {
                ensure_pin(*sn, "value", "value", PinDirection::output, PinKind::reference);
            }
        } else if (ref.kind == blueprint::Reference::Kind::control) {
            src_key = "control:" + ref.target;
            src_port = "value";
            if (GraphNode* cn = find_node_mut(src_key)) {
                ensure_pin(*cn, "value", "value", PinDirection::output, PinKind::reference);
            }
        } else if (ref.kind == blueprint::Reference::Kind::selection) {
            src_key = "panel:" + ref.target;
            src_port = "pick";
            if (GraphNode* pn = find_node_mut(src_key)) {
                std::string pick_label = ref.field ? ("pick." + *ref.field) : "pick";
                ensure_pin(*pn, "pick", pick_label, PinDirection::output, PinKind::state_write,
                           "Selection pick output");
            }
        }
        if (src_key.empty()) return;
        add_edge(EdgeKind::reference, src_key, src_port, target_node_key, target_port, field_summary);
    }

    void wire_source_or_catalog_binding(const std::string& binding, const std::string& dst_node_key,
                                        const std::string& dst_port, const std::string& field_summary,
                                        bool allow_live_scene = false) {
        if (binding.empty()) return;
        if (allow_live_scene && binding.rfind("live:", 0) == 0) {
            ensure_catalog_node(binding);
            add_edge(EdgeKind::panel_bind, "catalog:" + binding, "out", dst_node_key, dst_port, field_summary);
            return;
        }
        std::string src_id, col;
        split_source_binding(binding, src_id, col);
        if (bp.find_source(src_id)) {
            const std::string src_key = "source:" + src_id;
            std::string src_port = "out";
            if (!col.empty()) {
                src_port = "." + col;
                if (GraphNode* sn = find_node_mut(src_key)) {
                    ensure_pin(*sn, src_port, src_port, PinDirection::output, PinKind::data,
                               "Column " + col + " of " + src_id);
                }
            }
            add_edge(EdgeKind::panel_bind, src_key, src_port, dst_node_key, dst_port, field_summary);
            return;
        }
        if (binding.find(':') != std::string::npos) {
            ensure_catalog_node(binding);
            add_edge(EdgeKind::panel_bind, "catalog:" + binding, "out", dst_node_key, dst_port, field_summary);
        }
    }

    void build() {
        // ---- Pass 1: Declare all primary blueprint nodes in deterministic order ------------

        // 1a. Pre-scan catalog origins from sources, programs, and scene panels so catalog nodes
        // appear in blueprint reference order.
        for (const auto& src : bp.sources) {
            if (src.catalog && !live_bridge_program_id(*src.catalog, bp).has_value()) {
                ensure_catalog_node(*src.catalog);
            }
        }
        for (const auto& prog : bp.programs) {
            if (blueprint::is_piece_instance(prog)) {
                for (const auto& [in_name, target] : prog.bind) {
                    (void)in_name;
                    if (target.rfind("live:", 0) == 0 && !live_bridge_program_id(target, bp).has_value()) {
                        ensure_catalog_node(target);
                    }
                }
            } else {
                for (const auto& in : prog.inputs) {
                    if (!in.source.empty() && !live_bridge_program_id(in.source, bp).has_value()) {
                        ensure_catalog_node(in.source);
                    }
                }
            }
        }
        for (const auto& panel : bp.panels) {
            if (panel.primitive == blueprint::Primitive::scene) {
                const auto it = panel.bind.find(blueprint::kSceneSlot);
                if (it != panel.bind.end()) {
                    for (const auto& b : it->second.bindings) {
                        if (b.rfind("live:", 0) == 0) ensure_catalog_node(b);
                    }
                }
            }
        }

        // 1b. Controls.
        for (const auto& ctrl : bp.controls) {
            const std::string key = "control:" + ctrl.id;
            const std::string sub = std::string(blueprint::control_kind_name(ctrl.kind)) + " · " + ctrl.bind;
            GraphNode& node = add_or_get_node(key, NodeCategory::control, ctrl.id,
                                              ctrl.title.value_or(ctrl.id), sub);
            node.notes.push_back("bind " + ctrl.bind);
            if (ctrl.options.min || ctrl.options.max) {
                std::string range = "range [";
                range += ctrl.options.min ? fmt_double(*ctrl.options.min) : "ref";
                range += ", ";
                range += ctrl.options.max ? fmt_double(*ctrl.options.max) : "ref";
                range += "]";
                node.notes.push_back(std::move(range));
            }
            if (ctrl.options.speed) node.notes.push_back("speed " + fmt_double(*ctrl.options.speed) + " step/s");
            node.tooltip = "Control " + ctrl.id + " (" + sub + ")";

            if (ctrl.kind == blueprint::ControlKind::slider) {
                ensure_pin(node, "ref:min", "min", PinDirection::input, PinKind::reference, "Control::options.min");
                ensure_pin(node, "ref:max", "max", PinDirection::input, PinKind::reference, "Control::options.max");
            }
            for (const auto& [ref_key, ref] : ctrl.options.references) {
                (void)ref;
                ensure_pin(node, "ref:" + ref_key, ref_key, PinDirection::input, PinKind::reference,
                           "Control::options." + ref_key);
            }
            const auto target = blueprint::parse_control_target(ctrl.bind);
            if (ctrl.kind == blueprint::ControlKind::slider) {
                ensure_pin(node, "write", "write", PinDirection::output, PinKind::state_write, ctrl.bind);
                ensure_pin(node, "value", "value", PinDirection::output, PinKind::reference, "Slider value");
            } else if (target) {
                if (target->kind == blueprint::ControlTarget::Kind::state ||
                    target->kind == blueprint::ControlTarget::Kind::cursor) {
                    ensure_pin(node, "write", "write", PinDirection::output, PinKind::state_write, ctrl.bind);
                    if (target->kind == blueprint::ControlTarget::Kind::cursor) ensure_cursor_state_node();
                } else if (target->kind == blueprint::ControlTarget::Kind::value) {
                    ensure_pin(node, "value", "value", PinDirection::output, PinKind::reference, "control value");
                } else {
                    ensure_pin(node, "write", ctrl.bind, PinDirection::output, PinKind::state_write, ctrl.bind);
                }
            }
        }

        // 1c. State variables.
        for (const auto& st : bp.states) {
            const std::string key = "state:" + st.id;
            std::string sub = blueprint::state_type_name(st.type);
            const json init = blueprint::state_initial_value(st);
            sub += " = " + fmt_json_compact(init);
            GraphNode& node = add_or_get_node(key, NodeCategory::state, st.id, st.title.value_or(st.id), sub);
            if (st.min || st.max) {
                std::string bounds = "range [";
                bounds += st.min ? fmt_double(*st.min) : "-inf";
                bounds += ", ";
                bounds += st.max ? fmt_double(*st.max) : "+inf";
                bounds += "]";
                node.notes.push_back(std::move(bounds));
            }
            if (!st.choices.empty()) {
                node.notes.push_back(std::to_string(st.choices.size()) + " choices");
            }
            node.tooltip = "State " + st.id + " (" + sub + ")";
            ensure_pin(node, "write", "write", PinDirection::input, PinKind::state_write, "State write target");
            ensure_pin(node, "value", "value", PinDirection::output, PinKind::reference, "State value output");
        }

        // 1d. Blueprint sources.
        for (const auto& src : bp.sources) {
            const std::string key = "source:" + src.id;
            std::string sub = src.catalog ? "catalog" : src.from ? "derived" : src.sql ? "sql" : "source";
            if (src.history) sub += " · hist " + std::to_string(*src.history);
            GraphNode& node = add_or_get_node(key, NodeCategory::source, src.id, src.id, sub);

            if (!src.sql) {
                ensure_pin(node, "in", "in", PinDirection::input, PinKind::data,
                           src.catalog ? *src.catalog : src.from ? ("from " + *src.from) : "Source input");
            }
            if (src.sql) {
                std::string snippet = *src.sql;
                for (char& ch : snippet)
                    if (ch == '\n' || ch == '\r' || ch == '\t') ch = ' ';
                if (snippet.size() > 30) snippet = snippet.substr(0, 27) + "...";
                node.notes.push_back("SQL: " + snippet);
            }
            for (size_t i = 0; i < src.transforms.size(); ++i) {
                const auto& t = src.transforms[i];
                node.notes.push_back(std::to_string(i + 1) + ". " + format_transform_step(t));
                for (const auto& [rkey, ref] : t.references) {
                    (void)ref;
                    const std::string port = "step[" + std::to_string(i) + "]." + rkey;
                    ensure_pin(node, port, port, PinDirection::input, PinKind::reference,
                               "Transform step " + std::to_string(i) + " " + rkey);
                }
                if (t.op == blueprint::TransformOp::slice) {
                    const bool range_mode = t.start || t.stop || t.step || t.references.count("start") ||
                                            t.references.count("stop") || t.references.count("step");
                    if (!range_mode) {
                        const std::string port = "step[" + std::to_string(i) + "].index";
                        ensure_pin(node, port, port, PinDirection::input, PinKind::reference,
                                   "Transform step " + std::to_string(i) + " index");
                    } else {
                        if (t.start || t.references.count("start")) {
                            const std::string port = "step[" + std::to_string(i) + "].start";
                            ensure_pin(node, port, port, PinDirection::input, PinKind::reference,
                                       "Transform step " + std::to_string(i) + " start");
                        }
                        if (t.stop || t.references.count("stop")) {
                            const std::string port = "step[" + std::to_string(i) + "].stop";
                            ensure_pin(node, port, port, PinDirection::input, PinKind::reference,
                                       "Transform step " + std::to_string(i) + " stop");
                        }
                    }
                } else if (t.op == blueprint::TransformOp::window) {
                    const bool range_mode =
                        t.start || t.stop || t.references.count("start") || t.references.count("stop");
                    if (!range_mode) {
                        const std::string port = "step[" + std::to_string(i) + "].steps";
                        ensure_pin(node, port, port, PinDirection::input, PinKind::reference,
                                   "Transform step " + std::to_string(i) + " steps");
                    }
                }
            }
            ensure_pin(node, "out", "out", PinDirection::output, PinKind::data, "Source output");
            node.tooltip = "Source " + src.id + " (" + sub + ")";
            if (src.catalog) node.tooltip += "\nCatalog: " + *src.catalog;
            if (src.from) node.tooltip += "\nFrom: " + *src.from;
        }

        // 1e. Programs (standalone WGSL and piece instances).
        for (const auto& prog : bp.programs) {
            const std::string key = "program:" + prog.id;
            if (blueprint::is_piece_instance(prog)) {
                const auto& pin = *prog.piece;
                const std::string sub =
                    pin.name + "@" + std::to_string(pin.version) + " · " + blueprint::piece_from_name(pin.from);
                GraphNode& node = add_or_get_node(key, NodeCategory::piece, prog.id,
                                                  prog.title.value_or(prog.id), sub);
                node.tooltip = "Piece instance " + prog.id + "\nPiece: " + sub;
                if (!pin.hash.empty()) node.tooltip += "\nHash: " + pin.hash.substr(0, std::min<size_t>(pin.hash.size(), 19));

                const std::optional<PieceMetadata> meta = piece_lookup ? piece_lookup(pin) : std::nullopt;
                if (meta) {
                    for (const auto& in_name : meta->inputs) {
                        ensure_pin(node, in_name, in_name, PinDirection::input, PinKind::program,
                                   "Piece input " + in_name);
                    }
                    for (const auto& p_name : meta->params) {
                        ensure_pin(node, "param:" + p_name, "param." + p_name, PinDirection::input,
                                   PinKind::reference, "Piece parameter " + p_name);
                    }
                    for (const auto& [res_id, res_kind] : meta->published_resources) {
                        ensure_pin(node, res_id, res_id + " (" + res_kind + ")", PinDirection::output,
                                   PinKind::program, "Published " + res_kind + " resource");
                    }
                }
                for (const auto& [in_name, target] : prog.bind) {
                    ensure_pin(node, in_name, in_name, PinDirection::input, PinKind::program, "Bound to " + target);
                }
                for (const auto& [p_name, p_val] : prog.params) {
                    std::string detail = blueprint::is_reference(p_val)
                                             ? "Reference parameter"
                                             : ("= " + fmt_double(std::get<double>(p_val)));
                    ensure_pin(node, "param:" + p_name, "param." + p_name, PinDirection::input, PinKind::reference,
                               detail);
                    if (!blueprint::is_reference(p_val)) {
                        node.notes.push_back(p_name + " = " + fmt_double(std::get<double>(p_val)));
                    }
                }
                if (prog.panel) {
                    bool is_ui_panel = false;
                    if (const auto* p = bp.find_panel(*prog.panel)) {
                        is_ui_panel = (p->primitive == blueprint::Primitive::ui);
                    } else {
                        is_ui_panel = meta && meta->has_ui;
                    }
                    const std::string out_port = is_ui_panel ? "ui" : "draw";
                    ensure_pin(node, out_port, out_port, PinDirection::output, PinKind::program,
                               "Draws into panel " + *prog.panel);
                } else if (meta) {
                    if (meta->has_ui) {
                        ensure_pin(node, "ui", "ui", PinDirection::output, PinKind::program, "UI panel output");
                    }
                    if (meta->has_draw) {
                        ensure_pin(node, "draw", "draw", PinDirection::output, PinKind::program, "Scene draw output");
                    }
                }
            } else {
                std::string sub = std::string("wgsl · ") + blueprint::output_kind_name(prog.output.kind);
                if (prog.output.kind == blueprint::OutputKind::pixels) {
                    sub += " " + std::to_string(prog.output.width) + "x" + std::to_string(prog.output.height);
                } else if (prog.output.kind == blueprint::OutputKind::tensor && !prog.output.shape.empty()) {
                    sub += " [";
                    for (size_t i = 0; i < prog.output.shape.size(); ++i) {
                        if (i) sub += ",";
                        sub += std::to_string(prog.output.shape[i]);
                    }
                    sub += "]";
                } else if (prog.output.kind == blueprint::OutputKind::geometry) {
                    sub += " " + std::string(blueprint::geometry_part_name(prog.output.part));
                }
                GraphNode& node = add_or_get_node(key, NodeCategory::program, prog.id,
                                                  prog.title.value_or(prog.id), sub);
                if (prog.entry) node.notes.push_back("fn " + *prog.entry + "()");
                if (prog.limits.every) node.notes.push_back("every " + std::to_string(*prog.limits.every) + " steps");
                node.tooltip = "GPU Program " + prog.id + " (" + sub + ")";

                for (const auto& in : prog.inputs) {
                    ensure_pin(node, in.var, in.var, PinDirection::input, PinKind::program,
                               "WGSL storage input " + in.source);
                }
                for (const auto& [p_name, p_val] : prog.params) {
                    std::string detail = blueprint::is_reference(p_val)
                                             ? "Reference parameter"
                                             : ("= " + fmt_double(std::get<double>(p_val)));
                    ensure_pin(node, "param:" + p_name, "param." + p_name, PinDirection::input, PinKind::reference,
                               detail);
                    if (!blueprint::is_reference(p_val)) {
                        node.notes.push_back(p_name + " = " + fmt_double(std::get<double>(p_val)));
                    }
                }
                if (prog.output.kind == blueprint::OutputKind::geometry) {
                    ensure_pin(node, "geometry", "geometry", PinDirection::output, PinKind::program,
                               "Geometry output to panel " + prog.output.panel);
                } else {
                    const std::string out_label =
                        prog.output.kind == blueprint::OutputKind::pixels ? "pixels" : "tensor";
                    ensure_pin(node, "out", out_label, PinDirection::output, PinKind::program,
                               "Publishes live:program." + prog.id);
                }
            }
        }

        // 1f. Panels and companion scene entities.
        std::map<std::string, std::map<std::string, std::string>> panel_slot_ports;
        for (const auto& panel : bp.panels) {
            const std::string key = "panel:" + panel.id;
            const std::string prim = blueprint::to_string(panel.primitive);
            GraphNode& node = add_or_get_node(key, NodeCategory::panel, panel.id,
                                              panel.title.value_or(panel.id), prim);
            node.tooltip = "Panel " + panel.id + " (" + prim + ")";

            // Standard primary binding slots for the primitive (even when unbound).
            for (const auto& slot : pane_slots(panel.primitive)) {
                const std::string slot_name = slot.name;
                std::string port = slot_name;
                if (port == "program" || port == "pick" || port == "entities") port = "slot:" + slot_name;
                panel_slot_ports[panel.id][slot_name] = port;
                const auto bound_it = panel.bind.find(slot_name);
                const bool is_ref = bound_it != panel.bind.end() && bound_it->second.reference.has_value();
                ensure_pin(node, port, slot_name, PinDirection::input, is_ref ? PinKind::reference : PinKind::data,
                           "Panel::bind." + slot_name);
            }
            for (const auto& [slot_name, slot_val] : panel.bind) {
                std::string port = slot_name;
                if (port == "program" || port == "pick" || port == "entities") port = "slot:" + slot_name;
                panel_slot_ports[panel.id][slot_name] = port;
                ensure_pin(node, port, slot_name, PinDirection::input,
                           slot_val.reference ? PinKind::reference : PinKind::data,
                           "Panel::bind." + slot_name);
            }
            if (panel.primitive == blueprint::Primitive::ui) {
                ensure_pin(node, "+bind", "+ bind", PinDirection::input, PinKind::data,
                           "Drop source or catalog to bind a new UI slot");
            }
            bool receives_program =
                panel.primitive == blueprint::Primitive::ui || panel.primitive == blueprint::Primitive::scene;
            for (const auto& prog : bp.programs) {
                if ((blueprint::is_piece_instance(prog) && prog.panel && *prog.panel == panel.id) ||
                    (!blueprint::is_piece_instance(prog) && prog.output.kind == blueprint::OutputKind::geometry &&
                     prog.output.panel == panel.id)) {
                    receives_program = true;
                }
            }
            if (receives_program) {
                ensure_pin(node, "program", "program", PinDirection::input, PinKind::program,
                           "Program / Piece draw target");
            }
            if (panel.primitive == blueprint::Primitive::scene || !panel.entities.empty()) {
                ensure_pin(node, "entities", "entities", PinDirection::input, PinKind::data,
                           "Scene blueprint entities");
            }
            if (panel.primitive == blueprint::Primitive::heatmap || panel.primitive == blueprint::Primitive::image) {
                ensure_pin(node, "ref:colormap", "colormap", PinDirection::input, PinKind::reference,
                           "Panel::options.colormap");
            }
            for (const auto& [opt_key, ref] : panel.options.references) {
                (void)ref;
                ensure_pin(node, "ref:" + opt_key, opt_key, PinDirection::input, PinKind::reference,
                           "Panel::options." + opt_key);
            }
            if (panel.options.bound_text) {
                for (const auto& [fname, fval] : panel.options.bound_text->fields) {
                    if (std::holds_alternative<blueprint::Reference>(fval)) {
                        ensure_pin(node, "ref:text." + fname, "text." + fname, PinDirection::input, PinKind::reference,
                                   "Bound text reference " + fname);
                    } else {
                        ensure_pin(node, "text." + fname, "text." + fname, PinDirection::input, PinKind::data,
                                   "Bound text source " + fname);
                    }
                }
            }
            for (const auto& ann : panel.annotations) {
                const std::string aid = ann.id.empty() ? "ann" : ann.id;
                if (blueprint::parse_reference(ann.value)) {
                    ensure_pin(node, "ref:ann." + aid + ".value", "ann." + aid + ".value", PinDirection::input,
                               PinKind::reference, "Annotation value reference");
                }
                if (blueprint::parse_reference(ann.range)) {
                    ensure_pin(node, "ref:ann." + aid + ".range", "ann." + aid + ".range", PinDirection::input,
                               PinKind::reference, "Annotation range reference");
                } else if (ann.range.is_array()) {
                    for (size_t i = 0; i < ann.range.size(); ++i) {
                        if (blueprint::parse_reference(ann.range[i])) {
                            const std::string p = "ref:ann." + aid + ".range[" + std::to_string(i) + "]";
                            ensure_pin(node, p, p.substr(4), PinDirection::input, PinKind::reference,
                                       "Annotation range bound reference");
                        }
                    }
                }
                if (blueprint::parse_reference(ann.at)) {
                    ensure_pin(node, "ref:ann." + aid + ".at", "ann." + aid + ".at", PinDirection::input,
                               PinKind::reference, "Annotation position reference");
                }
                if (ann.text) {
                    for (const auto& [fname, fval] : ann.text->fields) {
                        if (std::holds_alternative<blueprint::Reference>(fval)) {
                            ensure_pin(node, "ref:ann." + aid + ".text." + fname, "ann." + aid + "." + fname,
                                       PinDirection::input, PinKind::reference, "Annotation text reference");
                        } else {
                            ensure_pin(node, "ann." + aid + ".text." + fname, "ann." + aid + "." + fname,
                                       PinDirection::input, PinKind::data, "Annotation text source");
                        }
                    }
                }
            }
            if (panel.options.select) {
                ensure_pin(node, "pick", "pick." + panel.options.select->field, PinDirection::output,
                           PinKind::state_write, "Panel::options.select -> " + panel.options.select->state);
                if (panel.options.select->state == blueprint::kCursorState) ensure_cursor_state_node();
            } else if (panel.primitive == blueprint::Primitive::scene || panel.primitive == blueprint::Primitive::ui) {
                ensure_pin(node, "pick", "pick", PinDirection::output, PinKind::state_write,
                           "Selection pick output (wire to state.write or ref)");
            }

            // Companion scene entity nodes.
            for (const auto& ent : panel.entities) {
                const std::string ekey = "entity:" + panel.id + "/" + ent.path;
                const std::string esub = std::string("entity · ") + blueprint::draw_kind_name(ent.draw);
                GraphNode& enode = add_or_get_node(ekey, NodeCategory::entity, ent.path,
                                                   ent.title.value_or(ent.path), esub);
                enode.parent_panel_id = panel.id;
                enode.tooltip = "Scene entity blueprint/" + ent.path + " in panel " + panel.id;
                if (ent.source) {
                    ensure_pin(enode, "source", "source", PinDirection::input, PinKind::data,
                               "Geometry source " + *ent.source);
                } else {
                    const bool uses_xyz =
                        ent.slots.count("x") != 0 || ent.slots.count("y") != 0 || ent.slots.count("z") != 0;
                    std::vector<const char*> std_slots;
                    if (ent.draw == blueprint::DrawKind::surface) {
                        std_slots = {"height", "values", "x", "y"};
                    } else if (ent.draw == blueprint::DrawKind::lines) {
                        std_slots = uses_xyz ? std::vector<const char*>{"x", "y", "z", "values", "colors"}
                                             : std::vector<const char*>{"positions", "values", "colors"};
                    } else {
                        std_slots = uses_xyz ? std::vector<const char*>{"x", "y", "z", "values", "colors", "radii"}
                                             : std::vector<const char*>{"positions", "values", "colors", "radii"};
                    }
                    for (const char* sname : std_slots) {
                        const auto sit = ent.slots.find(sname);
                        const bool is_ref = sit != ent.slots.end() && blueprint::is_reference(sit->second);
                        ensure_pin(enode, sname, sname, PinDirection::input,
                                   is_ref ? PinKind::reference : PinKind::data,
                                   std::string("Entity slot ") + sname);
                    }
                }
                for (const auto& [slot_name, slot_val] : ent.slots) {
                    ensure_pin(enode, slot_name, slot_name, PinDirection::input,
                               blueprint::is_reference(slot_val) ? PinKind::reference : PinKind::data,
                               "Entity slot " + slot_name);
                }
                const blueprint::EntityStyle style = blueprint::entity_style(ent);
                if (style.colormap && blueprint::is_reference(*style.colormap))
                    ensure_pin(enode, "ref:colormap", "colormap", PinDirection::input, PinKind::reference);
                if (style.vmin && blueprint::is_reference(*style.vmin))
                    ensure_pin(enode, "ref:vmin", "vmin", PinDirection::input, PinKind::reference);
                if (style.vmax && blueprint::is_reference(*style.vmax))
                    ensure_pin(enode, "ref:vmax", "vmax", PinDirection::input, PinKind::reference);
                ensure_pin(enode, "ref:highlight", "highlight", PinDirection::input, PinKind::reference,
                           "Entity::options.highlight");
                ensure_pin(enode, "ref:visible", "visible", PinDirection::input, PinKind::reference,
                           "Entity::options.visible");
                ensure_pin(enode, "scene", "scene", PinDirection::output, PinKind::data,
                           "Draws in scene panel " + panel.id);
            }
        }

        // ---- Pass 2: Emit all 8 typed edge mechanisms --------------------------------------

        // 2a. Sources: Catalog Origin, Live Bridge, Source Chain, and Transform References.
        for (const auto& src : bp.sources) {
            const std::string dst_key = "source:" + src.id;
            if (src.catalog) {
                if (const auto prog_id = live_bridge_program_id(*src.catalog, bp)) {
                    add_edge(EdgeKind::live_bridge, "program:" + *prog_id, "out", dst_key, "in",
                             "Source::catalog = live:program." + *prog_id);
                } else {
                    add_edge(EdgeKind::catalog_origin, "catalog:" + *src.catalog, "out", dst_key, "in",
                             "Source::catalog");
                }
            }
            if (src.from) {
                add_edge(EdgeKind::source_chain, "source:" + *src.from, "out", dst_key, "in", "Source::from");
            }
            for (size_t i = 0; i < src.transforms.size(); ++i) {
                for (const auto& [rkey, ref] : src.transforms[i].references) {
                    const std::string port = "step[" + std::to_string(i) + "]." + rkey;
                    wire_reference(ref, dst_key, port,
                                   "Source::transforms[" + std::to_string(i) + "]." + rkey);
                }
            }
        }

        // 2b. Controls: State Writes and Option References.
        for (const auto& ctrl : bp.controls) {
            const std::string src_key = "control:" + ctrl.id;
            const auto target = blueprint::parse_control_target(ctrl.bind);
            if (target) {
                if (target->kind == blueprint::ControlTarget::Kind::state) {
                    add_edge(EdgeKind::state_write, src_key, "write", "state:" + target->name, "write",
                             "Control::bind = " + ctrl.bind);
                } else if (target->kind == blueprint::ControlTarget::Kind::cursor) {
                    add_edge(EdgeKind::state_write, src_key, "write", "state:cursor", "write",
                             "Control::bind = cursor");
                }
            }
            for (const auto& [rkey, ref] : ctrl.options.references) {
                wire_reference(ref, src_key, "ref:" + rkey, "Control::options." + rkey);
            }
        }

        // 2c. Programs & Piece Instances: Program Input, Program Panel, and Params References.
        for (const auto& prog : bp.programs) {
            const std::string prog_key = "program:" + prog.id;
            if (blueprint::is_piece_instance(prog)) {
                for (const auto& [in_name, target] : prog.bind) {
                    std::string src_prog, res_id;
                    if (parse_program_resource_ref(target, src_prog, res_id)) {
                        const std::string src_key = "program:" + src_prog;
                        if (GraphNode* sn = find_node_mut(src_key)) {
                            ensure_pin(*sn, res_id, res_id, PinDirection::output, PinKind::program,
                                       "Published resource " + res_id);
                        }
                        add_edge(EdgeKind::program_input, src_key, res_id, prog_key, in_name,
                                 "Program::bind." + in_name);
                    } else if (const auto bridge_pid = live_bridge_program_id(target, bp)) {
                        add_edge(EdgeKind::program_input, "program:" + *bridge_pid, "out", prog_key, in_name,
                                 "Program::bind." + in_name);
                    } else if (target.rfind("live:", 0) == 0) {
                        add_edge(EdgeKind::program_input, "catalog:" + target, "out", prog_key, in_name,
                                 "Program::bind." + in_name);
                    } else if (bp.find_source(target)) {
                        add_edge(EdgeKind::program_input, "source:" + target, "out", prog_key, in_name,
                                 "Program::bind." + in_name);
                    }
                }
                if (prog.panel) {
                    const auto* target_panel = bp.find_panel(*prog.panel);
                    const bool is_ui_panel = target_panel && target_panel->primitive == blueprint::Primitive::ui;
                    const std::string out_port = is_ui_panel ? "ui" : "draw";
                    add_edge(EdgeKind::program_panel, prog_key, out_port, "panel:" + *prog.panel, "program",
                             "Program::panel");
                }
            } else {
                for (const auto& in : prog.inputs) {
                    if (in.source.empty()) continue;
                    if (const auto bridge_pid = live_bridge_program_id(in.source, bp)) {
                        add_edge(EdgeKind::program_input, "program:" + *bridge_pid, "out", prog_key, in.var,
                                 "ProgramInput::source (" + in.var + ")");
                    } else {
                        add_edge(EdgeKind::program_input, "catalog:" + in.source, "out", prog_key, in.var,
                                 "ProgramInput::source (" + in.var + ")");
                    }
                }
                if (prog.output.kind == blueprint::OutputKind::geometry && !prog.output.panel.empty()) {
                    add_edge(EdgeKind::program_panel, prog_key, "geometry", "panel:" + prog.output.panel, "program",
                             "ProgramOutput::panel");
                }
            }
            for (const auto& [p_name, p_val] : prog.params) {
                if (blueprint::is_reference(p_val)) {
                    wire_reference(std::get<blueprint::Reference>(p_val), prog_key, "param:" + p_name,
                                   "Program::params." + p_name);
                }
            }
        }

        // 2d. Panels & Companion Entities: Panel/Entity Bindings, State Write (select), References.
        for (const auto& panel : bp.panels) {
            const std::string panel_key = "panel:" + panel.id;
            for (const auto& [slot_name, slot_val] : panel.bind) {
                const std::string& port = panel_slot_ports[panel.id][slot_name];
                if (slot_val.reference) {
                    wire_reference(*slot_val.reference, panel_key, port, "Panel::bind." + slot_name);
                }
                for (const auto& binding : slot_val.bindings) {
                    const bool live_scene =
                        panel.primitive == blueprint::Primitive::scene && slot_name == blueprint::kSceneSlot;
                    wire_source_or_catalog_binding(binding, panel_key, port, "Panel::bind." + slot_name, live_scene);
                }
            }
            for (const auto& [opt_key, ref] : panel.options.references) {
                wire_reference(ref, panel_key, "ref:" + opt_key, "Panel::options." + opt_key);
            }
            if (panel.options.bound_text) {
                for (const auto& [fname, fval] : panel.options.bound_text->fields) {
                    if (std::holds_alternative<blueprint::Reference>(fval)) {
                        wire_reference(std::get<blueprint::Reference>(fval), panel_key, "ref:text." + fname,
                                       "Panel::options.fields." + fname);
                    } else {
                        wire_source_or_catalog_binding(std::get<std::string>(fval), panel_key, "text." + fname,
                                                       "Panel::options.fields." + fname);
                    }
                }
            }
            for (const auto& ann : panel.annotations) {
                const std::string aid = ann.id.empty() ? "ann" : ann.id;
                if (const auto r = blueprint::parse_reference(ann.value)) {
                    wire_reference(*r, panel_key, "ref:ann." + aid + ".value",
                                   "Panel::annotation[" + aid + "].value");
                }
                if (const auto r = blueprint::parse_reference(ann.range)) {
                    wire_reference(*r, panel_key, "ref:ann." + aid + ".range",
                                   "Panel::annotation[" + aid + "].range");
                } else if (ann.range.is_array()) {
                    for (size_t i = 0; i < ann.range.size(); ++i) {
                        if (const auto r = blueprint::parse_reference(ann.range[i])) {
                            wire_reference(*r, panel_key, "ref:ann." + aid + ".range[" + std::to_string(i) + "]",
                                           "Panel::annotation[" + aid + "].range[" + std::to_string(i) + "]");
                        }
                    }
                }
                if (const auto r = blueprint::parse_reference(ann.at)) {
                    wire_reference(*r, panel_key, "ref:ann." + aid + ".at", "Panel::annotation[" + aid + "].at");
                }
                if (ann.text) {
                    for (const auto& [fname, fval] : ann.text->fields) {
                        if (std::holds_alternative<blueprint::Reference>(fval)) {
                            wire_reference(std::get<blueprint::Reference>(fval), panel_key,
                                           "ref:ann." + aid + ".text." + fname,
                                           "Panel::annotation[" + aid + "].fields." + fname);
                        } else {
                            wire_source_or_catalog_binding(std::get<std::string>(fval), panel_key,
                                                           "ann." + aid + ".text." + fname,
                                                           "Panel::annotation[" + aid + "].fields." + fname);
                        }
                    }
                }
            }
            if (panel.options.select) {
                const std::string st_key = panel.options.select->state == blueprint::kCursorState
                                               ? "state:cursor"
                                               : ("state:" + panel.options.select->state);
                add_edge(EdgeKind::state_write, panel_key, "pick", st_key, "write",
                         "Panel::options.select -> " + panel.options.select->state);
            }

            // Companion scene entities -> panel.
            for (const auto& ent : panel.entities) {
                const std::string ekey = "entity:" + panel.id + "/" + ent.path;
                if (ent.source) {
                    wire_source_or_catalog_binding(*ent.source, ekey, "source", "Entity::bind");
                }
                for (const auto& [slot_name, slot_val] : ent.slots) {
                    if (blueprint::is_reference(slot_val)) {
                        wire_reference(std::get<blueprint::Reference>(slot_val), ekey, slot_name,
                                       "Entity::bind." + slot_name);
                    } else {
                        wire_source_or_catalog_binding(std::get<std::string>(slot_val), ekey, slot_name,
                                                       "Entity::bind." + slot_name);
                    }
                }
                const blueprint::EntityStyle style = blueprint::entity_style(ent);
                if (style.colormap && blueprint::is_reference(*style.colormap))
                    wire_reference(std::get<blueprint::Reference>(*style.colormap), ekey, "ref:colormap",
                                   "Entity::options.colormap");
                if (style.vmin && blueprint::is_reference(*style.vmin))
                    wire_reference(std::get<blueprint::Reference>(*style.vmin), ekey, "ref:vmin",
                                   "Entity::options.vmin");
                if (style.vmax && blueprint::is_reference(*style.vmax))
                    wire_reference(std::get<blueprint::Reference>(*style.vmax), ekey, "ref:vmax",
                                   "Entity::options.vmax");
                if (style.highlight)
                    wire_reference(*style.highlight, ekey, "ref:highlight", "Entity::options.highlight");
                if (style.visible && blueprint::is_reference(*style.visible))
                    wire_reference(std::get<blueprint::Reference>(*style.visible), ekey, "ref:visible",
                                   "Entity::options.visible");
                add_edge(EdgeKind::panel_bind, ekey, "scene", panel_key, "entities",
                         "Panel::entity[" + ent.path + "]");
            }
        }

        // ---- Pass 3: Index every pin by its deterministic imnodes ID ------------------------
        for (size_t ni = 0; ni < model.nodes.size(); ++ni) {
            const GraphNode& node = model.nodes[ni];
            for (size_t pi = 0; pi < node.inputs.size(); ++pi) {
                model.pin_by_id[node.inputs[pi].imnodes_id] = {ni, pi, PinDirection::input};
            }
            for (size_t pi = 0; pi < node.outputs.size(); ++pi) {
                model.pin_by_id[node.outputs[pi].imnodes_id] = {ni, pi, PinDirection::output};
            }
        }
    }
};

}  // namespace

PieceMetaLookup make_default_piece_lookup(const blueprint::Blueprint& bp, const json* piece_list_result) {
    // Capture a lightweight index of piece.list metadata if provided so the lambda has no dangling pointer.
    std::map<std::string, PieceMetadata> cached_list;
    if (piece_list_result && piece_list_result->is_object() && piece_list_result->contains("pieces") &&
        (*piece_list_result)["pieces"].is_array()) {
        for (const auto& item : (*piece_list_result)["pieces"]) {
            if (!item.is_object()) continue;
            const std::string name = item.value("name", std::string());
            if (name.empty()) continue;
            const std::string from = item.value("from", std::string("library"));
            const uint32_t ver = item.value("version", 1u);
            PieceMetadata meta;
            if (item.contains("inputs") && item["inputs"].is_array()) {
                for (const auto& in : item["inputs"])
                    if (in.is_string()) meta.inputs.push_back(in.get<std::string>());
            }
            if (item.contains("params") && item["params"].is_array()) {
                for (const auto& p : item["params"])
                    if (p.is_string()) meta.params.push_back(p.get<std::string>());
            }
            const json* outputs = nullptr;
            if (item.contains("outputs")) {
                if (item["outputs"].is_array()) outputs = &item["outputs"];
            } else if (item.contains("resources") && item["resources"].is_array()) {
                outputs = &item["resources"];
            }
            if (outputs) {
                for (const auto& r : *outputs) {
                    if (r.is_string()) {
                        meta.published_resources.emplace_back(r.get<std::string>(), "buffer");
                    } else if (r.is_object() && r.contains("id") && r["id"].is_string()) {
                        meta.published_resources.emplace_back(r["id"].get<std::string>(),
                                                              r.value("kind", std::string("buffer")));
                    }
                }
            }
            meta.has_draw = item.value("draws", false);
            meta.has_ui = item.value("ui", false);
            cached_list[from + "/" + name + "@" + std::to_string(ver)] = std::move(meta);
        }
    }
    const std::vector<blueprint::Piece> inline_pieces = bp.pieces;
    return [inline_pieces, cached_list = std::move(cached_list)](
               const blueprint::PieceRef& pin) -> std::optional<PieceMetadata> {
        if (pin.from == blueprint::PieceFrom::inline_piece) {
            for (const auto& p : inline_pieces) {
                if (p.name == pin.name && p.version == pin.version) return metadata_from_piece(p);
            }
        }
        if (pin.from == blueprint::PieceFrom::library) {
            if (const blueprint::Piece* lib =
                    caliper_builder::PieceLibrary::builtin().find(pin.name, pin.version)) {
                return metadata_from_piece(*lib);
            }
        }
        const std::string list_key =
            std::string(blueprint::piece_from_name(pin.from)) + "/" + pin.name + "@" + std::to_string(pin.version);
        const auto it = cached_list.find(list_key);
        if (it != cached_list.end()) return it->second;
        return std::nullopt;
    };
}

NodeGraphModel build_node_graph(const blueprint::Blueprint& blueprint, const PieceMetaLookup& piece_lookup) {
    PieceMetaLookup effective = piece_lookup ? piece_lookup : make_default_piece_lookup(blueprint);
    GraphBuilder builder(blueprint, effective);
    builder.build();
    return std::move(builder.model);
}

}  // namespace caliper_host
