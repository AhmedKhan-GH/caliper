// node_editor_edit.cpp: Blueprint v4 edit planner for the M19 Node Editor
// (node_editor_edit.h).
#include "builder/node_editor_edit.h"

#include "../../caliper_codes.gen.h"
#include "builder/builder_pane_edits.h"

#include <caliper_builder/blueprint/format.h>
#include <caliper_builder/programs/pieces.h>
#include <caliper_builder/session/blueprint_edit.h>
#include <caliper_builder/session/piece_library.h>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <functional>
#include <map>
#include <optional>
#include <queue>
#include <set>
#include <utility>

namespace caliper_host {

namespace cb = caliper_builder;
namespace blueprint = caliper_builder::blueprint;
using cb::CommandInvocation;
using cb::CommandOrigin;
using cb::Error;
using nlohmann::json;

namespace {

constexpr double kMaxSavedCoord = 1.0e6;

CommandInvocation make_cmd(const std::string& name, json args) {
    CommandInvocation inv;
    inv.name = name;
    inv.args = std::move(args);
    inv.origin = CommandOrigin::builder;
    return inv;
}

NodeEditPlan refuse(const char* code, std::string message, std::string where = {}) {
    NodeEditPlan plan;
    plan.refusal = Error(code, std::move(message), std::move(where));
    return plan;
}

double clean_coord(double v) {
    const double clamped = std::clamp(v, -kMaxSavedCoord, kMaxSavedCoord);
    const double rounded = std::round(clamped * 10.0) / 10.0;
    return rounded == 0.0 ? 0.0 : rounded;  // avoid -0.0
}

std::string unique_id(std::string base, const std::function<bool(const std::string&)>& taken) {
    std::string id;
    for (char c : base) {
        const char l = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        id += ((l >= 'a' && l <= 'z') || (l >= '0' && l <= '9') || l == '_' || l == '-') ? l : '_';
    }
    while (!id.empty() && (id.back() == '_' || id.back() == '-')) id.pop_back();
    if (id.empty() || id[0] < 'a' || id[0] > 'z') id = "n_" + id;
    if (id.size() > 56) id.resize(56);
    if (!taken(id)) return id;
    for (int n = 2; n < 10000; ++n) {
        const std::string suffix = "_" + std::to_string(n);
        std::string cand = id.substr(0, std::min<size_t>(id.size(), 64 - suffix.size())) + suffix;
        if (!taken(cand)) return cand;
    }
    return id;
}

std::string unique_panel_or_control_id(const std::string& base, const blueprint::Blueprint& bp) {
    return unique_id(base, [&](const std::string& c) {
        return bp.find_panel(c) != nullptr || bp.find_control(c) != nullptr;
    });
}

std::string unique_state_id(const std::string& base, const blueprint::Blueprint& bp) {
    return unique_id(base, [&](const std::string& c) {
        return c == blueprint::kCursorState || bp.find_state(c) != nullptr;
    });
}

bool is_valid_entity_path_str(const std::string& path) {
    if (path.empty() || path.size() > 255) return false;
    std::size_t segments = 1;
    std::size_t len = 0;
    for (char ch : path) {
        if (ch == '/') {
            if (len == 0) return false;
            ++segments;
            len = 0;
            continue;
        }
        const bool ok = (ch >= 'a' && ch <= 'z') || (ch >= '0' && ch <= '9') || ch == '_' || ch == '-';
        if (!ok) return false;
        ++len;
    }
    return len > 0 && segments <= 8;
}

std::string unique_entity_path(const std::string& base, const blueprint::Panel& panel) {
    auto taken = [&](const std::string& cand) {
        for (const auto& e : panel.entities)
            if (e.path == cand) return true;
        return false;
    };
    if (is_valid_entity_path_str(base)) {
        if (!taken(base)) return base;
        for (int n = 2; n < 10000; ++n) {
            const std::string suffix = "_" + std::to_string(n);
            std::string cand = base.substr(0, std::min<size_t>(base.size(), 255 - suffix.size()));
            while (!cand.empty() && cand.back() == '/') cand.pop_back();
            cand += suffix;
            if (is_valid_entity_path_str(cand) && !taken(cand)) return cand;
        }
    }
    return unique_id(base, taken);
}

std::string catalog_short_name(std::string_view cid) {
    const size_t colon = cid.find(':');
    return colon == std::string_view::npos ? std::string(cid) : std::string(cid.substr(colon + 1));
}

bool slot_is_list(blueprint::Primitive p, const std::string& slot) {
    for (const auto& s : pane_slots(p))
        if (slot == s.name) return s.list;
    return false;
}

std::string unwrap_panel_slot_port(std::string_view port) {
    constexpr std::string_view kPrefix = "slot:";
    if (port.size() > kPrefix.size() && port.substr(0, kPrefix.size()) == kPrefix)
        return std::string(port.substr(kPrefix.size()));
    return std::string(port);
}

// Parses "step[<index>].<key>" from a source transform pin port.
bool parse_transform_step_port(std::string_view port, size_t& step_index, std::string& key) {
    constexpr std::string_view kPrefix = "step[";
    if (port.size() <= kPrefix.size() || port.substr(0, kPrefix.size()) != kPrefix) return false;
    const size_t rb = port.find("].", kPrefix.size());
    if (rb == std::string_view::npos || rb == kPrefix.size() || rb + 2 >= port.size()) return false;
    size_t idx = 0;
    for (size_t i = kPrefix.size(); i < rb; ++i) {
        if (port[i] < '0' || port[i] > '9') return false;
        idx = idx * 10 + static_cast<size_t>(port[i] - '0');
    }
    step_index = idx;
    key = std::string(port.substr(rb + 2));
    return true;
}

bool source_has_transform_x(const blueprint::Source& src) {
    for (const auto& tr : src.transforms) {
        if (!tr.x.is_null()) return true;
    }
    return false;
}

// Strips top-level "x" from serialized transform objects so source.patch matches command_table.json.
json transforms_for_patch(const blueprint::Source& src) {
    json src_args = cb::source_command_args(src);
    if (src_args.contains("transform") && src_args["transform"].is_array()) {
        return src_args["transform"];
    }
    return json::array();
}

json entity_for_set(const blueprint::Entity& ent) { return blueprint::to_json(ent); }

json annotation_for_set(const blueprint::Annotation& ann) { return blueprint::to_json(ann); }

// Produces an RFC 7386 merge-patch Reference object that nulls absent Reference keys
// so rewiring across reference kinds (e.g. control -> state, or state:cursor with
// field -> plain state) removes stale keys cleanly on panel.patch / program.patch / control.patch.
json reference_for_merge_patch(json ref) {
    for (const char* k : {"control", "selection", "state", "field", "entity", "default"}) {
        if (!ref.contains(k)) ref[k] = nullptr;
    }
    return ref;
}

bool piece_has_published_resource(const std::optional<PieceMetadata>& meta, std::string_view port) {
    if (!meta) return false;
    for (const auto& [rid, rkind] : meta->published_resources) {
        (void)rkind;
        if (rid == port) return true;
    }
    return false;
}

const blueprint::Entity* find_entity(const blueprint::Blueprint& bp, const std::string& panel_id,
                                     const std::string& path) {
    const blueprint::Panel* p = bp.find_panel(panel_id);
    if (!p) return nullptr;
    for (const auto& e : p->entities)
        if (e.path == path) return &e;
    return nullptr;
}

const blueprint::Annotation* find_annotation(const blueprint::Panel& panel, const std::string& ann_id) {
    for (const auto& a : panel.annotations) {
        const std::string id = a.id.empty() ? "ann" : a.id;
        if (id == ann_id || a.id == ann_id) return &a;
    }
    return nullptr;
}

// Builds a binding Reference JSON from an output pin (state.value, control.value, panel.pick).
std::optional<json> build_reference_json(const GraphNode& src_node, std::string_view src_port,
                                         std::string_view target_hint, bool whole_pick = false) {
    if (src_node.category == NodeCategory::state && src_port == "value") {
        if (src_node.blueprint_id == blueprint::kCursorState) {
            std::string field = "step";
            if (target_hint == "min") field = "first";
            else if (target_hint == "max") field = "latest";
            return json{{"state", blueprint::kCursorState}, {"field", field}};
        }
        return json{{"state", src_node.blueprint_id}};
    }
    if (src_node.category == NodeCategory::control && src_port == "value") {
        return json{{"control", src_node.blueprint_id}};
    }
    if (src_node.category == NodeCategory::panel && src_port == "pick") {
        if (whole_pick) return json{{"selection", src_node.blueprint_id}};
        return json{{"selection", src_node.blueprint_id}, {"field", "index"}};
    }
    return std::nullopt;
}

std::string default_pick_field_for_state(const blueprint::Blueprint& bp, const std::string& state_id) {
    if (state_id == blueprint::kCursorState) return "step";
    if (const auto* st = bp.find_state(state_id)) {
        switch (st->type) {
            case blueprint::StateType::integer: return "index";
            case blueprint::StateType::number: return "value";
            case blueprint::StateType::text: return "entity";
            case blueprint::StateType::boolean:
            case blueprint::StateType::range:
            case blueprint::StateType::list: return "index";
        }
    }
    return "index";
}

// Finds an existing unmodified blueprint source wrapping `catalog_id`, or plans a new source.add.
std::string resolve_or_add_catalog_source(const blueprint::Blueprint& bp, const std::string& catalog_id,
                                          std::vector<CommandInvocation>& cmds) {
    for (const auto& src : bp.sources) {
        if (src.catalog && *src.catalog == catalog_id && src.transforms.empty() && !src.from) {
            return src.id;
        }
    }
    const std::string id = pane_source_id(catalog_short_name(catalog_id), bp);
    cmds.push_back(make_cmd("source.add", {{"id", id}, {"catalog", catalog_id}}));
    return id;
}

// Picks the binding string when connecting `source_id` (optionally with `.col` port)
// to `panel.<slot>`, using `pane_auto_bind` column lookup for tabular sources when needed.
std::string panel_binding_for_source(const blueprint::Blueprint& bp, const blueprint::Panel& panel,
                                     const std::string& slot, const std::string& src_id,
                                     const std::string& src_port, const std::string& catalog_id_hint,
                                     const blueprint::SourceResolver& resolver) {
    if (src_port.size() > 1 && src_port[0] == '.') {
        return src_id + src_port;
    }
    if (panel.primitive == blueprint::Primitive::table || panel.primitive == blueprint::Primitive::ui ||
        panel.primitive == blueprint::Primitive::scene) {
        return src_id;
    }
    if (!resolver) return src_id;
    PaneShape shape;
    if (!catalog_id_hint.empty()) {
        if (const auto r = resolver(catalog_id_hint)) shape = pane_shape_from(*r);
    } else if (bp.find_source(src_id)) {
        const auto shapes = pane_source_shapes(bp, resolver);
        if (const auto it = shapes.find(src_id); it != shapes.end()) shape = it->second;
    }
    if (!shape.known || !shape.tabular) return src_id;
    if (const auto auto_bind = pane_auto_bind(panel.primitive, src_id, shape)) {
        const auto it = auto_bind->find(slot);
        if (it != auto_bind->end() && !it->second.bindings.empty()) {
            return it->second.bindings.front();
        }
    }
    return src_id;
}

bool parse_piece_option_key(std::string_view key, std::string& from, std::string& name, std::uint32_t& version) {
    const size_t slash = key.find('/');
    const size_t at = key.rfind('@');
    if (slash == std::string_view::npos || at == std::string_view::npos || at <= slash + 1 || at + 1 >= key.size())
        return false;
    from = std::string(key.substr(0, slash));
    name = std::string(key.substr(slash + 1, at - slash - 1));
    std::uint32_t v = 0;
    for (size_t i = at + 1; i < key.size(); ++i) {
        if (key[i] < '0' || key[i] > '9') return false;
        v = v * 10u + static_cast<std::uint32_t>(key[i] - '0');
    }
    if (v == 0) return false;
    version = v;
    return true;
}

const blueprint::Piece* find_piece_def(const blueprint::Blueprint& bp, const std::string& from,
                                       const std::string& name, std::uint32_t version) {
    if (from == "inline") {
        for (const auto& p : bp.pieces)
            if (p.name == name && p.version == version) return &p;
    } else if (from == "library") {
        return cb::PieceLibrary::builtin().find(name, version);
    }
    return nullptr;
}

std::vector<std::string> collect_known_live_catalogs(const NodeEditContext& ctx) {
    std::vector<std::string> out;
    std::set<std::string> seen;
    auto push = [&](const std::string& cid) {
        if (cid.rfind("live:", 0) == 0 && seen.insert(cid).second) out.push_back(cid);
    };
    for (const auto& cid : ctx.available_catalog_ids) push(cid);
    for (const auto& src : ctx.blueprint.sources)
        if (src.catalog) push(*src.catalog);
    for (const auto& prog : ctx.blueprint.programs) {
        for (const auto& in : prog.inputs) push(in.source);
        for (const auto& [k, v] : prog.bind) {
            (void)k;
            push(v);
        }
    }
    return out;
}

int delete_priority(NodeCategory cat) {
    switch (cat) {
        case NodeCategory::entity: return 0;
        case NodeCategory::program: return 1;
        case NodeCategory::piece: return 1;
        case NodeCategory::panel: return 2;
        case NodeCategory::control: return 3;
        case NodeCategory::source: return 4;
        case NodeCategory::state: return 5;
        case NodeCategory::catalog: return 6;
    }
    return 6;
}

}  // namespace

// ---- Piece discovery for "+ Add -> Piece" -----------------------------------------------

std::vector<NodePieceOption> collect_addable_pieces(const blueprint::Blueprint& bp, const json* piece_list_result) {
    std::vector<NodePieceOption> out;
    std::set<std::string> seen;

    auto add_from_def = [&](const blueprint::Piece& p, const std::string& from) {
        if (from == "library" && (p.name.rfind("panel_", 0) == 0 || p.name.rfind("control_", 0) == 0)) return;
        const std::string key = from + "/" + p.name + "@" + std::to_string(p.version);
        if (!seen.insert(key).second) return;
        NodePieceOption opt;
        opt.key = key;
        opt.label = p.name + "@" + std::to_string(p.version) + " (" + from + ")";
        opt.from = from;
        opt.name = p.name;
        opt.version = p.version;
        opt.has_draw = p.draw.has_value();
        opt.has_ui = p.ui.has_value();
        for (const auto& in : p.inputs) opt.inputs.push_back(in.name);
        out.push_back(std::move(opt));
    };

    if (piece_list_result && piece_list_result->is_object() && piece_list_result->contains("pieces") &&
        (*piece_list_result)["pieces"].is_array()) {
        for (const auto& item : (*piece_list_result)["pieces"]) {
            if (!item.is_object()) continue;
            const std::string name = item.value("name", std::string());
            if (name.empty()) continue;
            std::string from = item.value("from", std::string("library"));
            if (from.empty()) from = "library";
            if (from == "library" && (name.rfind("panel_", 0) == 0 || name.rfind("control_", 0) == 0)) continue;
            const std::uint32_t ver = item.value("version", 1u);
            const std::string key = from + "/" + name + "@" + std::to_string(ver);
            if (!seen.insert(key).second) continue;
            NodePieceOption opt;
            opt.key = key;
            opt.label = name + "@" + std::to_string(ver) + " (" + from + ")";
            opt.from = from;
            opt.name = name;
            opt.version = ver;
            opt.has_draw = item.value("draws", false);
            opt.has_ui = item.value("ui", false);
            if (const blueprint::Piece* def = find_piece_def(bp, from, name, ver)) {
                opt.has_draw = opt.has_draw || def->draw.has_value();
                opt.has_ui = opt.has_ui || def->ui.has_value();
            }
            if (item.contains("inputs") && item["inputs"].is_array()) {
                for (const auto& in : item["inputs"])
                    if (in.is_string()) opt.inputs.push_back(in.get<std::string>());
            }
            out.push_back(std::move(opt));
        }
    }

    for (const auto& p : cb::PieceLibrary::builtin().pieces()) add_from_def(p, "library");
    for (const auto& p : bp.pieces) add_from_def(p, "inline");
    return out;
}

// ---- Blueprint::x["node_editor"] persistence helpers ------------------------------------

bool blueprint_has_node_editor_layout(const blueprint::Blueprint& bp) {
    return bp.x.is_object() && bp.x.contains("node_editor");
}

blueprint::Blueprint blueprint_with_node_positions(const blueprint::Blueprint& bp,
                                                   const std::map<std::string, std::pair<double, double>>& moved) {
    blueprint::Blueprint next = bp;
    if (moved.empty()) return next;

    json root_x = next.x.is_object() ? next.x : json::object();
    json ne = (root_x.contains("node_editor") && root_x["node_editor"].is_object()) ? root_x["node_editor"]
                                                                                    : json::object();
    json pos = (ne.contains("pos") && ne["pos"].is_object()) ? ne["pos"] : json::object();

    bool wrote_any = false;
    for (const auto& [key, xy] : moved) {
        if (key.empty() || !std::isfinite(xy.first) || !std::isfinite(xy.second)) continue;
        pos[key] = json::array({clean_coord(xy.first), clean_coord(xy.second)});
        wrote_any = true;
    }
    if (!wrote_any) return bp;

    ne["version"] = 1;
    ne["pos"] = std::move(pos);
    root_x["node_editor"] = std::move(ne);
    next.x = std::move(root_x);
    return next;
}

blueprint::Blueprint blueprint_without_node_editor_layout(const blueprint::Blueprint& bp) {
    blueprint::Blueprint next = bp;
    if (!next.x.is_object() || !next.x.contains("node_editor")) return next;
    next.x.erase("node_editor");
    if (next.x.empty()) next.x = json();  // null when absent, matching decoder canonical form
    return next;
}

NodeEditPlan plan_commit_node_positions(const blueprint::Blueprint& bp,
                                        const std::map<std::string, std::pair<double, double>>& moved) {
    if (moved.empty()) return refuse(caliper_codes::kBuilderNothing, "No node positions changed.");
    const blueprint::Blueprint next = blueprint_with_node_positions(bp, moved);
    if (next == bp) return refuse(caliper_codes::kBuilderNothing, "No node positions changed.");
    NodeEditPlan plan;
    plan.commands.push_back(make_cmd("blueprint.set_text", {{"text", blueprint::to_toml(next)}}));
    return plan;
}

NodeEditPlan plan_auto_layout(const blueprint::Blueprint& bp) {
    if (!blueprint_has_node_editor_layout(bp)) {
        return refuse(caliper_codes::kBuilderNothing, "Graph already uses automatic layout.");
    }
    const blueprint::Blueprint next = blueprint_without_node_editor_layout(bp);
    NodeEditPlan plan;
    plan.commands.push_back(make_cmd("blueprint.set_text", {{"text", blueprint::to_toml(next)}}));
    return plan;
}

// ---- NodeEditPlanner --------------------------------------------------------------------

NodeEditPlanner::NodeEditPlanner(NodeEditContext ctx) : ctx_(std::move(ctx)) {}

NodeEditPlan NodeEditPlanner::plan_connect(const std::string& from_node_in, const std::string& from_port_in,
                                           const std::string& to_node_in, const std::string& to_port_in) const {
    const blueprint::Blueprint& bp = ctx_.blueprint;
    const NodeGraphModel& model = ctx_.model;

    std::string from_key = from_node_in;
    std::string from_port = from_port_in;
    std::string to_key = to_node_in;
    std::string to_port = to_port_in;

    const GraphNode* src = model.find_node(from_key);
    const GraphNode* dst = model.find_node(to_key);
    if (!src || !dst) return refuse(caliper_codes::kBuilderNoTarget, "Could not resolve graph wire endpoints.");

    // Normalize direction if caller passed (input, output) instead of (output, input).
    if ((!src->find_pin(from_port, PinDirection::output) || !dst->find_pin(to_port, PinDirection::input)) &&
        src->find_pin(from_port, PinDirection::input) && dst->find_pin(to_port, PinDirection::output)) {
        std::swap(from_key, to_key);
        std::swap(from_port, to_port);
        std::swap(src, dst);
    }

    if (!src->find_pin(from_port, PinDirection::output) || !dst->find_pin(to_port, PinDirection::input)) {
        return refuse(caliper_codes::kBuilderNoTarget, "Connect an output pin to an input pin.");
    }

    NodeEditPlan plan;

    // ------------------------------------------------------------------------
    // Target: source:<id>
    // ------------------------------------------------------------------------
    if (dst->category == NodeCategory::source) {
        const blueprint::Source* dst_src = bp.find_source(dst->blueprint_id);
        if (!dst_src) return refuse(caliper_codes::kSourceNotFound, "Source " + dst->blueprint_id + " not found.");

        // 1. Catalog Origin / 2. Source Chain / 4. Live Bridge -> source:<id>.in
        if (to_port == "in") {
            json patch = json::object();
            if (src->category == NodeCategory::catalog && from_port == "out") {
                patch["catalog"] = src->blueprint_id;
                if (dst_src->from) patch["from"] = nullptr;
                if (dst_src->sql) patch["sql"] = nullptr;
            } else if (src->category == NodeCategory::source && from_port == "out") {
                patch["from"] = src->blueprint_id;
                if (dst_src->catalog) patch["catalog"] = nullptr;
                if (dst_src->sql) patch["sql"] = nullptr;
            } else if (src->category == NodeCategory::program && from_port == "out") {
                const blueprint::Program* prog = bp.find_program(src->blueprint_id);
                if (!prog || blueprint::is_piece_instance(*prog) ||
                    (prog->output.kind != blueprint::OutputKind::pixels &&
                     prog->output.kind != blueprint::OutputKind::tensor)) {
                    return refuse(caliper_codes::kBlueprintBadBinding,
                                  "Only pixels or tensor GPU programs bridge into a blueprint source.");
                }
                patch["catalog"] = "live:program." + src->blueprint_id;
                if (dst_src->from) patch["from"] = nullptr;
                if (dst_src->sql) patch["sql"] = nullptr;
            } else {
                return refuse(caliper_codes::kBlueprintBadBinding,
                              "A source input accepts a catalog origin, another source, or a pixels/tensor program.");
            }
            plan.commands.push_back(make_cmd("source.patch", {{"id", dst_src->id}, {"patch", std::move(patch)}}));
            plan.focus_source = "blueprint:" + dst_src->id;
            return plan;
        }

        // 8. Reference -> source:<id>.step[i].<key>
        size_t step_idx = 0;
        std::string ref_key;
        if (parse_transform_step_port(to_port, step_idx, ref_key)) {
            if (step_idx >= dst_src->transforms.size()) {
                return refuse(caliper_codes::kBlueprintBadTransform, "Transform step index out of range.");
            }
            const auto ref = build_reference_json(*src, from_port, ref_key);
            if (!ref) {
                return refuse(caliper_codes::kBlueprintReferenceType,
                              "Transform step " + ref_key + " takes a state, control, or selection reference.");
            }
            if (source_has_transform_x(*dst_src)) {
                const auto parsed_ref = blueprint::parse_reference(*ref);
                if (!parsed_ref) {
                    return refuse(caliper_codes::kBlueprintBadReference,
                                  "Could not encode reference for transform step " + ref_key + ".");
                }
                blueprint::Blueprint next = bp;
                for (auto& s : next.sources) {
                    if (s.id == dst_src->id && step_idx < s.transforms.size()) {
                        auto& tr = s.transforms[step_idx];
                        tr.references[ref_key] = *parsed_ref;
                        if (ref_key == "index") {
                            tr.index.reset();
                            tr.start.reset();
                            tr.stop.reset();
                            tr.step.reset();
                            tr.references.erase("start");
                            tr.references.erase("stop");
                            tr.references.erase("step");
                        } else if (ref_key == "start" || ref_key == "stop" || ref_key == "step") {
                            if (ref_key == "start") tr.start.reset();
                            if (ref_key == "stop") tr.stop.reset();
                            if (ref_key == "step") tr.step.reset();
                            tr.index.reset();
                            tr.references.erase("index");
                            if (tr.op == blueprint::TransformOp::window) {
                                tr.steps.reset();
                                tr.references.erase("steps");
                            }
                        } else if (ref_key == "steps") {
                            tr.steps.reset();
                            tr.start.reset();
                            tr.stop.reset();
                            tr.references.erase("start");
                            tr.references.erase("stop");
                        }
                        break;
                    }
                }
                next.version = std::max(next.version, blueprint::required_version(next));
                plan.commands.push_back(make_cmd("blueprint.set_text", {{"text", blueprint::to_toml(next)}}));
                plan.focus_source = "blueprint:" + dst_src->id;
                return plan;
            }
            json arr = transforms_for_patch(*dst_src);
            if (step_idx >= arr.size() || !arr[step_idx].is_object()) {
                return refuse(caliper_codes::kBlueprintBadTransform, "Transform step could not be serialized.");
            }
            json& t = arr[step_idx];
            t[ref_key] = *ref;
            if (ref_key == "index") {
                t.erase("start");
                t.erase("stop");
                t.erase("step");
            } else if (ref_key == "start" || ref_key == "stop" || ref_key == "step") {
                t.erase("index");
                if (dst_src->transforms[step_idx].op == blueprint::TransformOp::window) t.erase("steps");
            } else if (ref_key == "steps") {
                t.erase("start");
                t.erase("stop");
            }
            plan.commands.push_back(
                make_cmd("source.patch", {{"id", dst_src->id}, {"patch", {{"transform", std::move(arr)}}}}));
            plan.focus_source = "blueprint:" + dst_src->id;
            return plan;
        }
        return refuse(caliper_codes::kBlueprintBadBinding, "Unsupported source input pin " + to_port + ".");
    }

    // ------------------------------------------------------------------------
    // Target: state:<id> or state:cursor (Mechanism 7: State Write)
    // ------------------------------------------------------------------------
    if (dst->category == NodeCategory::state && to_port == "write") {
        if (src->category == NodeCategory::control && from_port == "write") {
            const blueprint::Control* ctrl = bp.find_control(src->blueprint_id);
            if (!ctrl) return refuse(caliper_codes::kControlNotFound, "Control " + src->blueprint_id + " not found.");
            const std::string bind_target =
                dst->blueprint_id == blueprint::kCursorState ? std::string("cursor") : ("state:" + dst->blueprint_id);
            json patch = {{"bind", bind_target}};
            if (ctrl->options.value && dst->blueprint_id != blueprint::kCursorState) {
                // validate_states forbids options.value on a control bound to a state variable.
                patch["options"] = {{"value", nullptr}};
            }
            plan.commands.push_back(make_cmd("control.patch", {{"id", ctrl->id}, {"patch", std::move(patch)}}));
            return plan;
        }
        if (src->category == NodeCategory::panel && from_port == "pick") {
            const blueprint::Panel* pnl = bp.find_panel(src->blueprint_id);
            if (!pnl) return refuse(caliper_codes::kPanelNotFound, "Panel " + src->blueprint_id + " not found.");
            const std::string field = default_pick_field_for_state(bp, dst->blueprint_id);
            json select = {{"state", dst->blueprint_id}, {"field", field}, {"entity", nullptr}};
            plan.commands.push_back(
                make_cmd("panel.patch", {{"id", pnl->id}, {"patch", {{"options", {{"select", std::move(select)}}}}}}));
            plan.focus_panel = pnl->id;
            return plan;
        }
        return refuse(caliper_codes::kBlueprintBadBinding,
                      "A state write pin accepts a control write output or a scene/ui panel pick output.");
    }

    // ------------------------------------------------------------------------
    // Target: control:<id> (Mechanism 8: Reference to slider min/max)
    // ------------------------------------------------------------------------
    if (dst->category == NodeCategory::control) {
        const blueprint::Control* ctrl = bp.find_control(dst->blueprint_id);
        if (!ctrl) return refuse(caliper_codes::kControlNotFound, "Control " + dst->blueprint_id + " not found.");
        if (to_port.rfind("ref:", 0) == 0) {
            const std::string opt_key = to_port.substr(4);
            const auto ref = build_reference_json(*src, from_port, opt_key);
            if (!ref) {
                return refuse(caliper_codes::kBlueprintReferenceType,
                              "Control option " + opt_key + " takes a state, control, or selection reference.");
            }
            plan.commands.push_back(
                make_cmd("control.patch", {{"id", ctrl->id}, {"patch", {{"options", {{opt_key, *ref}}}}}}));
            return plan;
        }
        return refuse(caliper_codes::kBlueprintBadBinding, "Unsupported control input pin " + to_port + ".");
    }

    // ------------------------------------------------------------------------
    // Target: program:<id> (standalone WGSL or piece instance)
    // ------------------------------------------------------------------------
    if (dst->category == NodeCategory::program || dst->category == NodeCategory::piece) {
        const blueprint::Program* prog = bp.find_program(dst->blueprint_id);
        if (!prog) return refuse(caliper_codes::kProgramNotFound, "Program " + dst->blueprint_id + " not found.");

        // Mechanism 8: Reference -> program:<id>.param:<name>
        if (to_port.rfind("param:", 0) == 0) {
            const std::string param_name = to_port.substr(6);
            const auto ref = build_reference_json(*src, from_port, param_name);
            if (!ref) {
                return refuse(caliper_codes::kBlueprintReferenceType,
                              "Program parameter " + param_name + " takes a state, control, or selection reference.");
            }
            plan.commands.push_back(make_cmd(
                "program.patch",
                {{"id", prog->id}, {"patch", {{"params", {{param_name, reference_for_merge_patch(*ref)}}}}}}));
            return plan;
        }

        // Mechanism 3: Program Input
        if (blueprint::is_piece_instance(*prog)) {
            std::string target_val;
            if (src->category == NodeCategory::catalog && from_port == "out") {
                target_val = src->blueprint_id;
            } else if (src->category == NodeCategory::piece) {
                const blueprint::Program* src_prog = bp.find_program(src->blueprint_id);
                const auto lookup = make_default_piece_lookup(bp, ctx_.piece_list_result);
                const std::optional<PieceMetadata> meta =
                    (src_prog && blueprint::is_piece_instance(*src_prog) && lookup) ? lookup(*src_prog->piece)
                                                                                   : std::nullopt;
                const bool is_published = piece_has_published_resource(meta, from_port);
                const bool panel_only_port = (from_port == "draw" || from_port == "ui") && !is_published;
                if (!panel_only_port) {
                    target_val = "program:" + src->blueprint_id + "/" + from_port;
                }
            } else if (src->category == NodeCategory::program && from_port == "out") {
                target_val = "live:program." + src->blueprint_id;
            }
            if (target_val.empty()) {
                return refuse(caliper_codes::kPieceBadBinding,
                              "A piece input binds live:<tensor> or program:<id>/<resource>.");
            }
            plan.commands.push_back(
                make_cmd("program.patch", {{"id", prog->id}, {"patch", {{"bind", {{to_port, target_val}}}}}}));
            return plan;
        } else {
            // Standalone WGSL program: update Program::inputs array entry for `var = to_port`.
            std::string live_src;
            if (src->category == NodeCategory::catalog && from_port == "out" &&
                src->blueprint_id.rfind("live:", 0) == 0) {
                live_src = src->blueprint_id;
            } else if (src->category == NodeCategory::program && from_port == "out") {
                live_src = "live:program." + src->blueprint_id;
            } else {
                return refuse(caliper_codes::kBlueprintBadBinding,
                              "A GPU program input reads a live:<tensor> catalog stream.");
            }
            json inputs = json::array();
            bool replaced = false;
            for (const auto& in : prog->inputs) {
                if (in.var == to_port) {
                    inputs.push_back({{"var", in.var}, {"source", live_src}});
                    replaced = true;
                } else {
                    inputs.push_back({{"var", in.var}, {"source", in.source}});
                }
            }
            if (!replaced) inputs.push_back({{"var", to_port}, {"source", live_src}});
            plan.commands.push_back(
                make_cmd("program.patch", {{"id", prog->id}, {"patch", {{"inputs", std::move(inputs)}}}}));
            return plan;
        }
    }

    // ------------------------------------------------------------------------
    // Target: panel:<id>
    // ------------------------------------------------------------------------
    if (dst->category == NodeCategory::panel) {
        const blueprint::Panel* panel = bp.find_panel(dst->blueprint_id);
        if (!panel) return refuse(caliper_codes::kPanelNotFound, "Panel " + dst->blueprint_id + " not found.");

        // Mechanism 5: Program Panel -> panel:<id>.program
        if (to_port == "program") {
            if (src->category == NodeCategory::piece && (from_port == "draw" || from_port == "ui")) {
                const blueprint::Program* src_prog = bp.find_program(src->blueprint_id);
                const auto lookup = make_default_piece_lookup(bp, ctx_.piece_list_result);
                const std::optional<PieceMetadata> meta =
                    (src_prog && blueprint::is_piece_instance(*src_prog) && lookup) ? lookup(*src_prog->piece)
                                                                                   : std::nullopt;
                if (meta) {
                    const bool valid_panel_out =
                        (from_port == "draw" && meta->has_draw) || (from_port == "ui" && meta->has_ui);
                    if (!valid_panel_out) {
                        return refuse(caliper_codes::kProgramBadTarget,
                                      "Output " + from_port + " on piece " + src->blueprint_id +
                                          " is a published resource, not a panel draw/ui output.");
                    }
                }
                plan.commands.push_back(
                    make_cmd("program.patch", {{"id", src->blueprint_id}, {"patch", {{"panel", panel->id}}}}));
                plan.focus_panel = panel->id;
                return plan;
            }
            if (src->category == NodeCategory::program && from_port == "geometry") {
                plan.commands.push_back(make_cmd(
                    "program.patch", {{"id", src->blueprint_id}, {"patch", {{"output", {{"panel", panel->id}}}}}}));
                plan.focus_panel = panel->id;
                return plan;
            }
            return refuse(caliper_codes::kProgramBadTarget,
                          "The panel program pin accepts a piece draw/ui output or a geometry program output.");
        }

        // Mechanism 6 (Entity -> Scene Panel): entity:<p>/<path>.scene -> panel:<id>.entities
        if (to_port == "entities") {
            if (src->category != NodeCategory::entity || from_port != "scene") {
                return refuse(caliper_codes::kBlueprintBadBinding,
                              "The entities pin accepts a scene entity output.");
            }
            if (src->parent_panel_id == panel->id) {
                return refuse(caliper_codes::kBuilderNothing, "Entity is already attached to panel " + panel->id + ".");
            }
            const blueprint::Entity* ent = find_entity(bp, src->parent_panel_id, src->blueprint_id);
            if (!ent) return refuse(caliper_codes::kEntityNotFound, "Scene entity not found.");
            json ent_json = entity_for_set(*ent);
            ent_json["path"] = unique_entity_path(ent->path, *panel);
            plan.commands.push_back(make_cmd("entity.set", {{"panel", panel->id}, {"entity", std::move(ent_json)}}));
            plan.commands.push_back(
                make_cmd("entity.remove", {{"panel", src->parent_panel_id}, {"path", src->blueprint_id}}));
            plan.focus_panel = panel->id;
            return plan;
        }

        // Mechanism 8: Reference -> panel:<id>.ref:...
        if (to_port.rfind("ref:", 0) == 0) {
            const std::string rest = to_port.substr(4);
            // Bound text field reference: ref:text.<fname>
            if (rest.rfind("text.", 0) == 0) {
                const std::string fname = rest.substr(5);
                const auto ref = build_reference_json(*src, from_port, fname);
                if (!ref) {
                    return refuse(caliper_codes::kBlueprintReferenceType,
                                  "Text field " + fname + " takes a state, control, or selection reference.");
                }
                plan.commands.push_back(make_cmd(
                    "panel.patch",
                    {{"id", panel->id},
                     {"patch", {{"options", {{"fields", {{fname, reference_for_merge_patch(*ref)}}}}}}}}));
                plan.focus_panel = panel->id;
                return plan;
            }
            // Annotation reference: ref:ann.<aid>.<field>
            if (rest.rfind("ann.", 0) == 0) {
                const std::string after_ann = rest.substr(4);
                const size_t dot = after_ann.find('.');
                if (dot == std::string::npos || dot == 0 || dot + 1 >= after_ann.size()) {
                    return refuse(caliper_codes::kBlueprintBadValue, "Invalid annotation pin " + to_port + ".");
                }
                const std::string aid = after_ann.substr(0, dot);
                const std::string afield = after_ann.substr(dot + 1);
                const blueprint::Annotation* ann = find_annotation(*panel, aid);
                if (!ann) return refuse(caliper_codes::kAnnotationNotFound, "Annotation " + aid + " not found.");
                const bool whole_pick = (afield == "at");
                const auto ref = build_reference_json(*src, from_port, afield, whole_pick);
                if (!ref) {
                    return refuse(caliper_codes::kBlueprintReferenceType,
                                  "Annotation " + afield + " takes a binding reference.");
                }
                json aj = annotation_for_set(*ann);
                if (afield == "value" || afield == "range" || afield == "at") {
                    aj[afield] = *ref;
                } else if (afield == "range[0]" || afield == "range[1]") {
                    const size_t idx = afield == "range[0]" ? 0u : 1u;
                    if (!aj.contains("range") || !aj["range"].is_array() || aj["range"].size() != 2) {
                        aj["range"] = json::array({0.0, 1.0});
                    }
                    aj["range"][idx] = *ref;
                } else if (afield.rfind("text.", 0) == 0) {
                    const std::string fname = afield.substr(5);
                    if (!aj.contains("fields") || !aj["fields"].is_object()) aj["fields"] = json::object();
                    aj["fields"][fname] = *ref;
                } else {
                    return refuse(caliper_codes::kBlueprintBadValue, "Unsupported annotation field " + afield + ".");
                }
                plan.commands.push_back(make_cmd("annotation.set", {{"panel", panel->id}, {"annotation", std::move(aj)}}));
                plan.focus_panel = panel->id;
                return plan;
            }
            // Panel option reference: ref:colormap, ref:range, ref:x_range, ref:y_range
            const auto ref = build_reference_json(*src, from_port, rest);
            if (!ref) {
                return refuse(caliper_codes::kBlueprintReferenceType,
                              "Panel option " + rest + " takes a state, control, or selection reference.");
            }
            if (rest == "range" || rest == "x_range" || rest == "y_range") {
                plan.commands.push_back(make_cmd(
                    "panel.patch",
                    {{"id", panel->id}, {"patch", {{"options", {{rest, reference_for_merge_patch(*ref)}}}}}}));
            } else {
                // Panel options such as colormap accept a Reference in blueprint files
                // while panel.patch's schema restricts them to string|null.
                const auto parsed_ref = blueprint::parse_reference(*ref);
                if (!parsed_ref) {
                    return refuse(caliper_codes::kBlueprintBadReference,
                                  "Could not encode reference for panel option " + rest + ".");
                }
                blueprint::Blueprint next = bp;
                for (auto& p : next.panels) {
                    if (p.id == panel->id) {
                        if (rest == "colormap") p.options.colormap.reset();
                        p.options.references[rest] = *parsed_ref;
                        break;
                    }
                }
                next.version = std::max(next.version, blueprint::required_version(next));
                plan.commands.push_back(make_cmd("blueprint.set_text", {{"text", blueprint::to_toml(next)}}));
            }
            plan.focus_panel = panel->id;
            return plan;
        }

        // Bound text source field: text.<fname>
        if (to_port.rfind("text.", 0) == 0) {
            const std::string fname = to_port.substr(5);
            std::string binding;
            if (src->category == NodeCategory::source) {
                binding = from_port.size() > 1 && from_port[0] == '.' ? (src->blueprint_id + from_port) : src->blueprint_id;
            } else if (src->category == NodeCategory::catalog && from_port == "out") {
                binding = resolve_or_add_catalog_source(bp, src->blueprint_id, plan.commands);
            } else {
                return refuse(caliper_codes::kBlueprintBadBinding, "Text field accepts a source or catalog output.");
            }
            plan.commands.push_back(
                make_cmd("panel.patch", {{"id", panel->id}, {"patch", {{"options", {{"fields", {{fname, binding}}}}}}}}));
            plan.focus_panel = panel->id;
            return plan;
        }

        // Annotation bound text source field: ann.<aid>.text.<fname>
        if (to_port.rfind("ann.", 0) == 0) {
            const std::string after_ann = to_port.substr(4);
            const size_t dot = after_ann.find('.');
            if (dot == std::string::npos || dot == 0 || dot + 1 >= after_ann.size()) {
                return refuse(caliper_codes::kBlueprintBadValue, "Invalid annotation pin " + to_port + ".");
            }
            const std::string aid = after_ann.substr(0, dot);
            const std::string afield = after_ann.substr(dot + 1);
            if (afield.rfind("text.", 0) != 0 || afield.size() <= 5) {
                return refuse(caliper_codes::kBlueprintBadValue, "Unsupported annotation field " + afield + ".");
            }
            const std::string fname = afield.substr(5);
            const blueprint::Annotation* ann = find_annotation(*panel, aid);
            if (!ann) return refuse(caliper_codes::kAnnotationNotFound, "Annotation " + aid + " not found.");
            std::string binding;
            if (src->category == NodeCategory::source) {
                binding = (from_port.size() > 1 && from_port[0] == '.') ? (src->blueprint_id + from_port)
                                                                        : src->blueprint_id;
            } else if (src->category == NodeCategory::catalog && from_port == "out") {
                binding = resolve_or_add_catalog_source(bp, src->blueprint_id, plan.commands);
            } else {
                return refuse(caliper_codes::kBlueprintBadBinding,
                              "Annotation text field accepts a source or catalog output.");
            }
            json aj = annotation_for_set(*ann);
            if (!aj.contains("fields") || !aj["fields"].is_object()) aj["fields"] = json::object();
            aj["fields"][fname] = binding;
            plan.commands.push_back(make_cmd("annotation.set", {{"panel", panel->id}, {"annotation", std::move(aj)}}));
            plan.focus_panel = panel->id;
            return plan;
        }

        // Mechanism 6 (Panel::bind.<slot>) — including compound catalog -> panel and state reference -> slot!
        std::string slot_name = unwrap_panel_slot_port(to_port);
        const bool is_ui_new_slot = (to_port == "+bind" && panel->primitive == blueprint::Primitive::ui);

        auto is_reserved_ui_slot = [](const std::string& s) {
            return s == blueprint::kSceneSlot || s == "rows" || s == "program" || s == "pick" || s == "entities";
        };
        auto ui_slot_taken = [&](const std::string& s) {
            return panel->bind.count(s) != 0 || is_reserved_ui_slot(s);
        };
        auto alloc_ui_slot = [&](const std::string& base) {
            std::string candidate = is_reserved_ui_slot(base) ? ("data_" + base) : base;
            return unique_id(std::move(candidate), ui_slot_taken);
        };

        // State/control reference into a panel bind slot (e.g. text state whose choices are source ids).
        if (const auto ref = build_reference_json(*src, from_port, slot_name)) {
            if (is_ui_new_slot) {
                slot_name = alloc_ui_slot(src->blueprint_id);
            }
            plan.commands.push_back(make_cmd(
                "panel.patch",
                {{"id", panel->id}, {"patch", {{"bind", {{slot_name, reference_for_merge_patch(*ref)}}}}}}));
            plan.focus_panel = panel->id;
            return plan;
        }

        std::string binding;
        if (src->category == NodeCategory::catalog && from_port == "out") {
            if (panel->primitive == blueprint::Primitive::scene && slot_name == blueprint::kSceneSlot &&
                src->blueprint_id.rfind("live:", 0) == 0) {
                binding = src->blueprint_id;
            } else {
                const std::string src_id = resolve_or_add_catalog_source(bp, src->blueprint_id, plan.commands);
                if (is_ui_new_slot) {
                    slot_name = alloc_ui_slot(src_id);
                }
                binding = panel_binding_for_source(bp, *panel, slot_name, src_id, "out", src->blueprint_id,
                                                   ctx_.resolver);
            }
        } else if (src->category == NodeCategory::source) {
            if (is_ui_new_slot) {
                const std::string base =
                    (from_port.size() > 1 && from_port[0] == '.') ? from_port.substr(1) : src->blueprint_id;
                slot_name = alloc_ui_slot(base);
            }
            binding = panel_binding_for_source(bp, *panel, slot_name, src->blueprint_id, from_port, {}, ctx_.resolver);
        } else {
            return refuse(caliper_codes::kBlueprintBadBinding,
                          "A panel slot accepts a blueprint source, catalog origin, or source-selector state.");
        }

        json slot_val = binding;
        if (slot_is_list(panel->primitive, slot_name)) {
            std::vector<std::string> list;
            const auto it = panel->bind.find(slot_name);
            if (it != panel->bind.end()) list = it->second.bindings;
            if (std::find(list.begin(), list.end(), binding) == list.end()) list.push_back(binding);
            const bool was_list = it != panel->bind.end() && it->second.list;
            slot_val = (list.size() == 1 && !was_list) ? json(list.front()) : json(list);
        }
        plan.commands.push_back(
            make_cmd("panel.patch", {{"id", panel->id}, {"patch", {{"bind", {{slot_name, std::move(slot_val)}}}}}}));
        plan.focus_panel = panel->id;
        return plan;
    }

    // ------------------------------------------------------------------------
    // Target: entity:<panel>/<path> (Mechanism 6 & Mechanism 8)
    // ------------------------------------------------------------------------
    if (dst->category == NodeCategory::entity) {
        const blueprint::Entity* ent = find_entity(bp, dst->parent_panel_id, dst->blueprint_id);
        if (!ent) return refuse(caliper_codes::kEntityNotFound, "Scene entity " + dst->key + " not found.");
        json ej = entity_for_set(*ent);

        if (to_port.rfind("ref:", 0) == 0) {
            const std::string opt_key = to_port.substr(4);
            const auto ref = build_reference_json(*src, from_port, opt_key);
            if (!ref) {
                return refuse(caliper_codes::kBlueprintReferenceType,
                              "Entity option " + opt_key + " takes a state, control, or selection reference.");
            }
            json val = *ref;
            if (opt_key == "highlight") {
                val["along"] = ent->draw == blueprint::DrawKind::surface ? "row" : "index";
            }
            if (!ej.contains("options") || !ej["options"].is_object()) ej["options"] = json::object();
            ej["options"][opt_key] = std::move(val);
            plan.commands.push_back(
                make_cmd("entity.set", {{"panel", dst->parent_panel_id}, {"entity", std::move(ej)}}));
            plan.focus_panel = dst->parent_panel_id;
            return plan;
        }

        // Reference into an entity slot (text state whose choices are source ids).
        if (to_port != "source") {
            if (const auto ref = build_reference_json(*src, from_port, to_port)) {
                if (!ej.contains("bind") || !ej["bind"].is_object()) ej["bind"] = json::object();
                ej["bind"][to_port] = *ref;
                plan.commands.push_back(
                    make_cmd("entity.set", {{"panel", dst->parent_panel_id}, {"entity", std::move(ej)}}));
                plan.focus_panel = dst->parent_panel_id;
                return plan;
            }
        }

        std::string binding;
        if (src->category == NodeCategory::source) {
            binding = (from_port.size() > 1 && from_port[0] == '.') ? (src->blueprint_id + from_port) : src->blueprint_id;
        } else if (src->category == NodeCategory::catalog && from_port == "out") {
            binding = resolve_or_add_catalog_source(bp, src->blueprint_id, plan.commands);
        } else {
            return refuse(caliper_codes::kBlueprintBadBinding,
                          "An entity geometry pin accepts a blueprint source or catalog origin.");
        }

        if (to_port == "source") {
            ej["bind"] = binding;
        } else {
            if (!ej.contains("bind") || !ej["bind"].is_object()) ej["bind"] = json::object();
            ej["bind"][to_port] = binding;
        }
        plan.commands.push_back(make_cmd("entity.set", {{"panel", dst->parent_panel_id}, {"entity", std::move(ej)}}));
        plan.focus_panel = dst->parent_panel_id;
        return plan;
    }

    return refuse(caliper_codes::kBlueprintBadBinding, "Cannot connect " + from_key + " to " + to_key + ".");
}

NodeEditPlan NodeEditPlanner::plan_disconnect(const GraphEdge& edge) const {
    const blueprint::Blueprint& bp = ctx_.blueprint;
    const NodeGraphModel& model = ctx_.model;
    const GraphNode* src = model.find_node(edge.from_node);
    const GraphNode* dst = model.find_node(edge.to_node);
    if (!src || !dst) return refuse(caliper_codes::kBuilderNoTarget, "Could not resolve wire endpoints.");

    NodeEditPlan plan;

    // 1. Catalog Origin / 2. Source Chain / 4. Live Bridge -> source.in
    if (dst->category == NodeCategory::source && edge.to_port == "in") {
        const blueprint::Source* dst_src = bp.find_source(dst->blueprint_id);
        if (!dst_src) return refuse(caliper_codes::kSourceNotFound, "Source " + dst->blueprint_id + " not found.");
        if (edge.kind == EdgeKind::source_chain) {
            plan.commands.push_back(make_cmd("source.patch", {{"id", dst_src->id}, {"patch", {{"from", nullptr}}}}));
        } else {
            plan.commands.push_back(make_cmd("source.patch", {{"id", dst_src->id}, {"patch", {{"catalog", nullptr}}}}));
        }
        return plan;
    }

    // 8. Reference -> source transform step
    if (dst->category == NodeCategory::source) {
        size_t step_idx = 0;
        std::string ref_key;
        const blueprint::Source* dst_src = bp.find_source(dst->blueprint_id);
        if (dst_src && parse_transform_step_port(edge.to_port, step_idx, ref_key) &&
            step_idx < dst_src->transforms.size()) {
            if (source_has_transform_x(*dst_src)) {
                blueprint::Blueprint next = bp;
                for (auto& s : next.sources) {
                    if (s.id == dst_src->id && step_idx < s.transforms.size()) {
                        auto& tr = s.transforms[step_idx];
                        std::optional<std::int64_t> fallback_int;
                        if (const auto rit = tr.references.find(ref_key);
                            rit != tr.references.end() && rit->second.fallback.is_number_integer()) {
                            fallback_int = rit->second.fallback.get<std::int64_t>();
                        }
                        tr.references.erase(ref_key);
                        if (fallback_int) {
                            if (ref_key == "index") tr.index = *fallback_int;
                            else if (ref_key == "start") tr.start = *fallback_int;
                            else if (ref_key == "stop") tr.stop = *fallback_int;
                            else if (ref_key == "step") tr.step = *fallback_int;
                            else if (ref_key == "steps") tr.steps = *fallback_int;
                        } else if (ref_key == "index" && tr.op == blueprint::TransformOp::slice) {
                            tr.index = 0;
                        }
                        break;
                    }
                }
                plan.commands.push_back(make_cmd("blueprint.set_text", {{"text", blueprint::to_toml(next)}}));
                return plan;
            }
            json arr = transforms_for_patch(*dst_src);
            if (step_idx >= arr.size() || !arr[step_idx].is_object()) {
                return refuse(caliper_codes::kBlueprintBadTransform, "Transform step could not be serialized.");
            }
            const auto& t_struct = dst_src->transforms[step_idx];
            json& t = arr[step_idx];
            const auto rit = t_struct.references.find(ref_key);
            if (rit != t_struct.references.end() && rit->second.fallback.is_number_integer()) {
                t[ref_key] = rit->second.fallback;
            } else if (ref_key == "index" && t_struct.op == blueprint::TransformOp::slice) {
                // Keep a valid literal index when disconnecting a slice index reference.
                t["index"] = 0;
            } else {
                t.erase(ref_key);
            }
            plan.commands.push_back(
                make_cmd("source.patch", {{"id", dst_src->id}, {"patch", {{"transform", std::move(arr)}}}}));
            return plan;
        }
    }

    // 7. State Write -> state.write
    if (dst->category == NodeCategory::state && edge.to_port == "write") {
        if (src->category == NodeCategory::control) {
            const blueprint::Control* ctrl = bp.find_control(src->blueprint_id);
            if (!ctrl) return refuse(caliper_codes::kControlNotFound, "Control " + src->blueprint_id + " not found.");
            if (ctrl->kind == blueprint::ControlKind::slider) {
                plan.commands.push_back(
                    make_cmd("control.patch", {{"id", ctrl->id}, {"patch", {{"bind", "value"}}}}));
                return plan;
            }
            return refuse(caliper_codes::kBlueprintControlMismatch,
                          "A " + std::string(blueprint::control_kind_name(ctrl->kind)) +
                              " control requires its target; remove the control node instead.");
        }
        if (src->category == NodeCategory::panel) {
            plan.commands.push_back(
                make_cmd("panel.patch", {{"id", src->blueprint_id}, {"patch", {{"options", {{"select", nullptr}}}}}}));
            return plan;
        }
    }

    // 8. Reference -> control option (min/max)
    if (dst->category == NodeCategory::control && edge.to_port.rfind("ref:", 0) == 0) {
        const std::string opt_key = edge.to_port.substr(4);
        const blueprint::Control* ctrl = bp.find_control(dst->blueprint_id);
        json replacement = nullptr;
        if (ctrl) {
            const auto rit = ctrl->options.references.find(opt_key);
            if (rit != ctrl->options.references.end() && rit->second.fallback.is_number()) {
                replacement = rit->second.fallback;
            }
        }
        plan.commands.push_back(
            make_cmd("control.patch", {{"id", dst->blueprint_id}, {"patch", {{"options", {{opt_key, replacement}}}}}}));
        return plan;
    }

    // 3. Program Input & 8. Program param reference
    if (dst->category == NodeCategory::program || dst->category == NodeCategory::piece) {
        const blueprint::Program* prog = bp.find_program(dst->blueprint_id);
        if (!prog) return refuse(caliper_codes::kProgramNotFound, "Program " + dst->blueprint_id + " not found.");
        if (edge.to_port.rfind("param:", 0) == 0) {
            const std::string param_name = edge.to_port.substr(6);
            json replacement = nullptr;
            const auto pit = prog->params.find(param_name);
            if (pit != prog->params.end() && blueprint::is_reference(pit->second)) {
                const auto& r = std::get<blueprint::Reference>(pit->second);
                if (r.fallback.is_number()) {
                    replacement = r.fallback;
                } else if (!blueprint::is_piece_instance(*prog)) {
                    // Standalone WGSL struct Params requires every declared field to remain present.
                    if (r.kind == blueprint::Reference::Kind::state) {
                        if (const auto* st = bp.find_state(r.target)) {
                            const json init = blueprint::state_initial_value(*st);
                            if (init.is_number()) replacement = init;
                        }
                    }
                    if (replacement.is_null()) replacement = 0.0;
                }
            }
            plan.commands.push_back(
                make_cmd("program.patch", {{"id", prog->id}, {"patch", {{"params", {{param_name, replacement}}}}}}));
            return plan;
        }
        if (blueprint::is_piece_instance(*prog)) {
            plan.commands.push_back(
                make_cmd("program.patch", {{"id", prog->id}, {"patch", {{"bind", {{edge.to_port, nullptr}}}}}}));
            return plan;
        }
        // Standalone WGSL program input: remove matching `var` entry.
        json inputs = json::array();
        for (const auto& in : prog->inputs) {
            if (in.var != edge.to_port) inputs.push_back({{"var", in.var}, {"source", in.source}});
        }
        plan.commands.push_back(
            make_cmd("program.patch", {{"id", prog->id}, {"patch", {{"inputs", std::move(inputs)}}}}));
        return plan;
    }

    // 5. Program Panel -> panel.program
    if (dst->category == NodeCategory::panel && edge.to_port == "program") {
        const blueprint::Program* prog = bp.find_program(src->blueprint_id);
        if (!prog) return refuse(caliper_codes::kProgramNotFound, "Program " + src->blueprint_id + " not found.");
        if (blueprint::is_piece_instance(*prog)) {
            plan.commands.push_back(make_cmd("program.patch", {{"id", prog->id}, {"patch", {{"panel", nullptr}}}}));
        } else {
            plan.commands.push_back(
                make_cmd("program.patch", {{"id", prog->id}, {"patch", {{"output", {{"panel", nullptr}}}}}}));
        }
        return plan;
    }

    // 6. Entity -> Scene Panel: entity.remove
    if (dst->category == NodeCategory::panel && edge.to_port == "entities" && src->category == NodeCategory::entity) {
        plan.commands.push_back(
            make_cmd("entity.remove", {{"panel", src->parent_panel_id}, {"path", src->blueprint_id}}));
        return plan;
    }

    // 6 & 8. Panel bind / options / bound_text / annotations
    if (dst->category == NodeCategory::panel) {
        const blueprint::Panel* panel = bp.find_panel(dst->blueprint_id);
        if (!panel) return refuse(caliper_codes::kPanelNotFound, "Panel " + dst->blueprint_id + " not found.");

        if (edge.to_port.rfind("ref:", 0) == 0) {
            const std::string rest = edge.to_port.substr(4);
            if (rest.rfind("text.", 0) == 0) {
                const std::string fname = rest.substr(5);
                plan.commands.push_back(make_cmd(
                    "panel.patch", {{"id", panel->id}, {"patch", {{"options", {{"fields", {{fname, nullptr}}}}}}}}));
                return plan;
            }
            if (rest.rfind("ann.", 0) == 0) {
                const std::string after_ann = rest.substr(4);
                const size_t dot = after_ann.find('.');
                if (dot == std::string::npos) return refuse(caliper_codes::kBlueprintBadValue, "Invalid annotation pin.");
                const std::string aid = after_ann.substr(0, dot);
                const std::string afield = after_ann.substr(dot + 1);
                const blueprint::Annotation* ann = find_annotation(*panel, aid);
                if (!ann) return refuse(caliper_codes::kAnnotationNotFound, "Annotation not found.");
                json aj = annotation_for_set(*ann);
                if (afield == "value") {
                    if (const auto ref = blueprint::parse_reference(ann->value);
                        ref && ref->fallback.is_number()) {
                        aj["value"] = ref->fallback;
                    } else {
                        aj["value"] = 0.0;
                    }
                } else if (afield == "range") {
                    if (const auto ref = blueprint::parse_reference(ann->range);
                        ref && ref->fallback.is_array() && ref->fallback.size() == 2 &&
                        ref->fallback[0].is_number() && ref->fallback[1].is_number() &&
                        ref->fallback[0].get<double>() <= ref->fallback[1].get<double>()) {
                        aj["range"] = ref->fallback;
                    } else {
                        aj["range"] = json::array({0.0, 1.0});
                    }
                } else if (afield == "range[0]" || afield == "range[1]") {
                    const size_t idx = afield == "range[0]" ? 0u : 1u;
                    const size_t other = 1u - idx;
                    if (aj.contains("range") && aj["range"].is_array() && aj["range"].size() == 2) {
                        const auto ref = (ann->range.is_array() && ann->range.size() == 2)
                                             ? blueprint::parse_reference(ann->range[idx])
                                             : std::nullopt;
                        const bool has_fb = ref && ref->fallback.is_number();
                        const bool other_num = aj["range"][other].is_number();
                        if (has_fb) {
                            json chosen = ref->fallback;
                            if (other_num) {
                                const double fv = chosen.get<double>();
                                const double ov = aj["range"][other].get<double>();
                                if (idx == 0u && fv > ov) chosen = aj["range"][other];
                                if (idx == 1u && fv < ov) chosen = aj["range"][other];
                            }
                            aj["range"][idx] = std::move(chosen);
                        } else if (other_num) {
                            const double ov = aj["range"][other].get<double>();
                            if (idx == 0u) {
                                aj["range"][0] = (0.0 <= ov) ? 0.0 : (ov - 1.0);
                            } else {
                                aj["range"][1] = (ov <= 1.0) ? 1.0 : (ov + 1.0);
                            }
                        } else {
                            aj["range"][idx] = idx == 0u ? 0.0 : 1.0;
                        }
                    }
                } else if (afield == "at") {
                    const bool is_scene = panel->primitive == blueprint::Primitive::scene;
                    const size_t coords = is_scene ? 3u : 2u;
                    json fallback_at;
                    if (const auto ref = blueprint::parse_reference(ann->at); ref && !ref->fallback.is_null()) {
                        const json& fb = ref->fallback;
                        if (fb.is_array() && fb.size() == coords) {
                            bool all_num = true;
                            for (size_t i = 0; i < coords; ++i)
                                if (!fb[i].is_number()) all_num = false;
                            if (all_num) fallback_at = fb;
                        } else if (is_scene && fb.is_object() && !blueprint::looks_like_reference(fb) &&
                                   fb.contains("entity") && fb["entity"].is_string() && fb.contains("index") &&
                                   fb["index"].is_number_integer() && fb["index"].get<std::int64_t>() >= 0) {
                            const std::string ep = fb["entity"].get<std::string>();
                            for (const auto& e : panel->entities) {
                                if (e.path == ep) {
                                    fallback_at = fb;
                                    break;
                                }
                            }
                        }
                    }
                    if (!fallback_at.is_null()) {
                        aj["at"] = std::move(fallback_at);
                    } else {
                        aj["at"] = is_scene ? json::array({0.0, 0.0, 0.0}) : json::array({0.0, 0.0});
                    }
                } else if (afield.rfind("text.", 0) == 0) {
                    const std::string fname = afield.substr(5);
                    if (aj.contains("fields") && aj["fields"].is_object()) {
                        aj["fields"].erase(fname);
                        if (aj["fields"].empty()) aj.erase("fields");
                    }
                }
                plan.commands.push_back(
                    make_cmd("annotation.set", {{"panel", panel->id}, {"annotation", std::move(aj)}}));
                return plan;
            }
            plan.commands.push_back(
                make_cmd("panel.patch", {{"id", panel->id}, {"patch", {{"options", {{rest, nullptr}}}}}}));
            return plan;
        }

        if (edge.to_port.rfind("text.", 0) == 0) {
            const std::string fname = edge.to_port.substr(5);
            plan.commands.push_back(make_cmd(
                "panel.patch", {{"id", panel->id}, {"patch", {{"options", {{"fields", {{fname, nullptr}}}}}}}}));
            return plan;
        }

        if (edge.to_port.rfind("ann.", 0) == 0) {
            const std::string after_ann = edge.to_port.substr(4);
            const size_t dot = after_ann.find('.');
            if (dot == std::string::npos || dot == 0 || dot + 1 >= after_ann.size()) {
                return refuse(caliper_codes::kBlueprintBadValue, "Invalid annotation pin.");
            }
            const std::string aid = after_ann.substr(0, dot);
            const std::string afield = after_ann.substr(dot + 1);
            if (afield.rfind("text.", 0) != 0 || afield.size() <= 5) {
                return refuse(caliper_codes::kBlueprintBadValue, "Unsupported annotation field " + afield + ".");
            }
            const std::string fname = afield.substr(5);
            const blueprint::Annotation* ann = find_annotation(*panel, aid);
            if (!ann) return refuse(caliper_codes::kAnnotationNotFound, "Annotation not found.");
            json aj = annotation_for_set(*ann);
            if (aj.contains("fields") && aj["fields"].is_object()) {
                aj["fields"].erase(fname);
                if (aj["fields"].empty()) aj.erase("fields");
            }
            plan.commands.push_back(make_cmd("annotation.set", {{"panel", panel->id}, {"annotation", std::move(aj)}}));
            return plan;
        }

        const std::string slot_name = unwrap_panel_slot_port(edge.to_port);
        const auto bit = panel->bind.find(slot_name);
        if (bit == panel->bind.end()) return refuse(caliper_codes::kBuilderNothing, "Slot is already unbound.");

        if (slot_is_list(panel->primitive, slot_name) && !bit->second.reference) {
            std::string match_binding;
            if (src->category == NodeCategory::source) {
                match_binding = (edge.from_port.size() > 1 && edge.from_port[0] == '.')
                                    ? (src->blueprint_id + edge.from_port)
                                    : src->blueprint_id;
            } else {
                match_binding = src->blueprint_id;
            }
            std::vector<std::string> next_list;
            for (const auto& b : bit->second.bindings)
                if (b != match_binding) next_list.push_back(b);
            json val = next_list.empty() ? json(nullptr)
                                         : (next_list.size() == 1 && !bit->second.list) ? json(next_list.front())
                                                                                         : json(next_list);
            plan.commands.push_back(
                make_cmd("panel.patch", {{"id", panel->id}, {"patch", {{"bind", {{slot_name, std::move(val)}}}}}}));
            return plan;
        }

        plan.commands.push_back(
            make_cmd("panel.patch", {{"id", panel->id}, {"patch", {{"bind", {{slot_name, nullptr}}}}}}));
        return plan;
    }

    // 6 & 8. Entity inputs
    if (dst->category == NodeCategory::entity) {
        const blueprint::Entity* ent = find_entity(bp, dst->parent_panel_id, dst->blueprint_id);
        if (!ent) return refuse(caliper_codes::kEntityNotFound, "Entity not found.");
        json ej = entity_for_set(*ent);
        if (edge.to_port.rfind("ref:", 0) == 0) {
            const std::string opt_key = edge.to_port.substr(4);
            if (ej.contains("options") && ej["options"].is_object()) {
                ej["options"].erase(opt_key);
                if (ej["options"].empty()) ej.erase("options");
            }
            plan.commands.push_back(
                make_cmd("entity.set", {{"panel", dst->parent_panel_id}, {"entity", std::move(ej)}}));
            return plan;
        }
        if (edge.to_port == "source") {
            ej["bind"] = json::object();
        } else if (ej.contains("bind") && ej["bind"].is_object()) {
            ej["bind"].erase(edge.to_port);
        }
        plan.commands.push_back(make_cmd("entity.set", {{"panel", dst->parent_panel_id}, {"entity", std::move(ej)}}));
        return plan;
    }

    return refuse(caliper_codes::kBuilderNoTarget, "Unsupported wire disconnect.");
}

NodeEditPlan NodeEditPlanner::plan_disconnect_many(const std::vector<GraphEdge>& edges) const {
    if (edges.empty()) return refuse(caliper_codes::kBuilderNothing, "No wires selected.");
    if (edges.size() == 1) return plan_disconnect(edges.front());

    // Iteratively plan against an advancing working blueprint so disconnecting multiple
    // wires into the same list slot or source composes cleanly.
    blueprint::Blueprint cur = ctx_.blueprint;
    NodeEditPlan total;
    for (const auto& edge : edges) {
        const NodeGraphModel cur_model =
            build_node_graph(cur, make_default_piece_lookup(cur, ctx_.piece_list_result));
        NodeEditContext sub_ctx{cur, cur_model, ctx_.resolver, ctx_.piece_list_result, ctx_.available_catalog_ids,
                                ctx_.focused_panel};
        NodeEditPlanner sub(std::move(sub_ctx));
        NodeEditPlan step = sub.plan_disconnect(edge);
        if (step.refusal) return step;
        for (const auto& cmd : step.commands) {
            cb::BlueprintEdit applied = cb::apply_blueprint_edit(cur, cmd.name, cmd.args, ctx_.resolver);
            if (applied.error) {
                total.refusal = std::move(applied.error);
                total.commands.clear();
                return total;
            }
            cur = std::move(applied.blueprint);
            total.commands.push_back(cmd);
        }
    }
    if (total.commands.empty()) return refuse(caliper_codes::kBuilderNothing, "No wires to disconnect.");
    return total;
}

NodeEditPlan NodeEditPlanner::plan_delete_node(const std::string& node_key) const {
    return plan_delete_nodes({node_key});
}

NodeEditPlan NodeEditPlanner::plan_delete_nodes(const std::vector<std::string>& node_keys) const {
    if (node_keys.empty()) return refuse(caliper_codes::kBuilderNothing, "No nodes selected.");

    std::vector<const GraphNode*> targets;
    std::set<std::string> seen;
    bool saw_virtual = false;
    for (const auto& key : node_keys) {
        if (!seen.insert(key).second) continue;
        const GraphNode* node = ctx_.model.find_node(key);
        if (!node) continue;
        if (node->category == NodeCategory::catalog ||
            (node->category == NodeCategory::state && node->blueprint_id == blueprint::kCursorState)) {
            saw_virtual = true;
            continue;
        }
        targets.push_back(node);
    }

    if (targets.empty()) {
        if (saw_virtual) {
            return refuse(caliper_codes::kBuilderNothing,
                          "Catalog origins and the built-in time cursor are read-only and cannot be deleted.");
        }
        return refuse(caliper_codes::kBuilderNothing, "No removable nodes selected.");
    }

    // Skip deleting entities whose parent panel is already being deleted in the same batch,
    // and fold their outgoing blueprint references onto their parent panel so panel deletion
    // still precedes anything its owned entities depend on.
    std::set<std::string> deleted_panels;
    for (const GraphNode* n : targets)
        if (n->category == NodeCategory::panel) deleted_panels.insert(n->blueprint_id);

    std::vector<const GraphNode*> effective;
    effective.reserve(targets.size());
    std::map<std::string, size_t> index_of;
    for (const GraphNode* n : targets) {
        if (n->category == NodeCategory::entity && deleted_panels.count(n->parent_panel_id)) continue;
        index_of[n->key] = effective.size();
        effective.push_back(n);
    }

    auto map_to_target = [&](const std::string& node_key) -> std::optional<size_t> {
        if (const auto it = index_of.find(node_key); it != index_of.end()) return it->second;
        if (const GraphNode* n = ctx_.model.find_node(node_key);
            n && n->category == NodeCategory::entity && deleted_panels.count(n->parent_panel_id)) {
            if (const auto pit = index_of.find("panel:" + n->parent_panel_id); pit != index_of.end()) {
                return pit->second;
            }
        }
        return std::nullopt;
    };

    // Build deletion precedence DAG: edge `dep -> prov` means `dep` must be deleted before `prov`.
    const size_t N = effective.size();
    std::vector<std::set<size_t>> adj(N);
    std::vector<size_t> in_degree(N, 0);
    for (const GraphEdge& edge : ctx_.model.edges) {
        const bool from_depends_on_to =
            edge.kind == EdgeKind::program_panel || edge.kind == EdgeKind::state_write ||
            (edge.kind == EdgeKind::panel_bind && edge.to_port == "entities");
        const std::string& dep_key = from_depends_on_to ? edge.from_node : edge.to_node;
        const std::string& prov_key = from_depends_on_to ? edge.to_node : edge.from_node;
        const auto dep_idx = map_to_target(dep_key);
        const auto prov_idx = map_to_target(prov_key);
        if (dep_idx && prov_idx && *dep_idx != *prov_idx) {
            if (adj[*dep_idx].insert(*prov_idx).second) {
                ++in_degree[*prov_idx];
            }
        }
    }

    auto comes_before = [](const GraphNode* a, const GraphNode* b) {
        const int pa = delete_priority(a->category);
        const int pb = delete_priority(b->category);
        if (pa != pb) return pa < pb;
        if (a->category == NodeCategory::source || a->category == NodeCategory::program ||
            a->category == NodeCategory::piece) {
            if (a->declaration_order != b->declaration_order) return a->declaration_order > b->declaration_order;
        } else {
            if (a->declaration_order != b->declaration_order) return a->declaration_order < b->declaration_order;
        }
        return a->key < b->key;
    };

    auto pq_cmp = [&](size_t a, size_t b) { return comes_before(effective[b], effective[a]); };
    std::priority_queue<size_t, std::vector<size_t>, decltype(pq_cmp)> ready(pq_cmp);
    for (size_t i = 0; i < N; ++i) {
        if (in_degree[i] == 0) ready.push(i);
    }

    std::vector<const GraphNode*> ordered;
    ordered.reserve(N);
    std::vector<bool> emitted(N, false);
    while (!ready.empty()) {
        const size_t u = ready.top();
        ready.pop();
        emitted[u] = true;
        ordered.push_back(effective[u]);
        for (size_t v : adj[u]) {
            if (--in_degree[v] == 0) ready.push(v);
        }
    }
    if (ordered.size() < N) {
        std::vector<const GraphNode*> rest;
        for (size_t i = 0; i < N; ++i)
            if (!emitted[i]) rest.push_back(effective[i]);
        std::sort(rest.begin(), rest.end(), comes_before);
        ordered.insert(ordered.end(), rest.begin(), rest.end());
    }

    NodeEditPlan plan;
    for (const GraphNode* n : ordered) {
        switch (n->category) {
            case NodeCategory::entity:
                plan.commands.push_back(
                    make_cmd("entity.remove", {{"panel", n->parent_panel_id}, {"path", n->blueprint_id}}));
                break;
            case NodeCategory::program:
            case NodeCategory::piece:
                plan.commands.push_back(make_cmd("program.remove", {{"id", n->blueprint_id}}));
                break;
            case NodeCategory::panel:
                plan.commands.push_back(make_cmd("panel.remove", {{"id", n->blueprint_id}}));
                break;
            case NodeCategory::control:
                plan.commands.push_back(make_cmd("control.remove", {{"id", n->blueprint_id}}));
                break;
            case NodeCategory::source:
                plan.commands.push_back(make_cmd("source.remove", {{"id", n->blueprint_id}}));
                break;
            case NodeCategory::state:
                plan.commands.push_back(make_cmd("state.remove", {{"id", n->blueprint_id}}));
                break;
            case NodeCategory::catalog: break;
        }
    }
    return plan;
}

NodeEditPlan NodeEditPlanner::plan_add_node(const NodeAddRequest& req) const {
    const blueprint::Blueprint& bp = ctx_.blueprint;
    NodeEditPlan plan;

    switch (req.kind) {
        case NodeAddRequest::Kind::source_catalog: {
            if (req.arg.empty()) return refuse(caliper_codes::kBuilderNoSource, "Choose a catalog entry first.");
            const std::string id = pane_source_id(catalog_short_name(req.arg), bp);
            plan.commands.push_back(make_cmd("source.add", {{"id", id}, {"catalog", req.arg}}));
            plan.focus_source = "blueprint:" + id;
            plan.select_node = "source:" + id;
            return plan;
        }

        case NodeAddRequest::Kind::source_from: {
            if (req.arg.empty() || !bp.find_source(req.arg))
                return refuse(caliper_codes::kSourceNotFound, "Choose an existing blueprint source to derive from.");
            const std::string id = pane_source_id(req.arg + "_derived", bp);
            plan.commands.push_back(make_cmd("source.add", {{"id", id}, {"from", req.arg}}));
            plan.focus_source = "blueprint:" + id;
            plan.select_node = "source:" + id;
            return plan;
        }

        case NodeAddRequest::Kind::source_sql: {
            const std::string id = pane_source_id("query", bp);
            const std::string sql = req.arg.empty() ? std::string("SELECT 1 AS x, 1 AS y") : req.arg;
            plan.commands.push_back(make_cmd("source.add", {{"id", id}, {"sql", sql}}));
            plan.focus_source = "blueprint:" + id;
            plan.select_node = "source:" + id;
            return plan;
        }

        case NodeAddRequest::Kind::state: {
            const std::string type = req.arg.empty() ? std::string("number") : req.arg;
            const std::string base = type == "boolean" ? "flag" : type == "integer" ? "index" : type;
            const std::string id = unique_state_id(base, bp);
            json args = {{"id", id}, {"type", type}};
            if (type == "number") {
                args["default"] = 0.0;
                args["min"] = 0.0;
                args["max"] = 1.0;
            } else if (type == "integer") {
                args["default"] = 0;
                args["min"] = 0;
                args["max"] = 10;
            } else if (type == "boolean") {
                args["default"] = false;
            } else if (type == "text") {
                args["default"] = "";
            } else if (type == "range") {
                args["default"] = json::array({0.0, 1.0});
                args["min"] = 0.0;
                args["max"] = 1.0;
            }
            plan.commands.push_back(make_cmd("state.create", std::move(args)));
            plan.select_node = "state:" + id;
            return plan;
        }

        case NodeAddRequest::Kind::control_slider: {
            const std::string base = req.arg.empty() ? "slider" : (req.arg + "_slider");
            const std::string id = unique_panel_or_control_id(base, bp);
            json args = {{"id", id}, {"kind", "slider"}};
            if (req.arg.empty()) {
                args["bind"] = "value";
                args["options"] = {{"min", 0.0}, {"max", 1.0}, {"value", 0.5}};
            } else {
                args["bind"] = "state:" + req.arg;
                if (const auto* st = bp.find_state(req.arg)) {
                    if (!st->min || !st->max) {
                        double lo = 0.0;
                        double hi = 10.0;
                        const bool has_def = st->default_value.is_number();
                        const double def_val = has_def ? st->default_value.get<double>() : 0.0;
                        if (st->min && !st->max) {
                            lo = *st->min;
                            hi = (lo < 10.0 && (!has_def || def_val <= 10.0))
                                     ? 10.0
                                     : std::max(lo + 10.0, has_def ? def_val : lo + 10.0);
                        } else if (!st->min && st->max) {
                            hi = *st->max;
                            lo = (hi > 0.0 && (!has_def || def_val >= 0.0))
                                     ? 0.0
                                     : std::min(hi - 10.0, has_def ? def_val : hi - 10.0);
                        } else if (has_def) {
                            lo = std::min(0.0, def_val);
                            hi = std::max(10.0, def_val);
                            if (!(lo < hi)) hi = lo + 10.0;
                        }
                        if (!(lo < hi)) hi = lo + 1.0;
                        args["options"] = {{"min", lo}, {"max", hi}};
                    }
                }
            }
            plan.commands.push_back(make_cmd("control.create", std::move(args)));
            plan.select_node = "control:" + id;
            return plan;
        }

        case NodeAddRequest::Kind::control_button: {
            const std::string id = unique_panel_or_control_id("button", bp);
            const std::string target = req.arg.empty() ? std::string("run:pause") : req.arg;
            plan.commands.push_back(make_cmd("control.create", {{"id", id}, {"kind", "button"}, {"bind", target}}));
            plan.select_node = "control:" + id;
            return plan;
        }

        case NodeAddRequest::Kind::control_transport: {
            const std::string id = unique_panel_or_control_id("transport", bp);
            plan.commands.push_back(
                make_cmd("control.create", {{"id", id}, {"kind", "transport"}, {"bind", "cursor"}}));
            plan.select_node = "control:" + id;
            return plan;
        }

        case NodeAddRequest::Kind::panel: {
            blueprint::Primitive prim = blueprint::Primitive::text;
            if (!req.arg.empty() && !blueprint::primitive_from_string(req.arg, prim)) {
                return refuse(caliper_codes::kBlueprintUnknownPrimitive, "Unknown panel primitive " + req.arg + ".");
            }
            const std::string id = unique_panel_or_control_id(blueprint::to_string(prim), bp);
            json create = {{"id", id}, {"primitive", blueprint::to_string(prim)}};

            if (prim == blueprint::Primitive::text) {
                create["options"] = {{"text", "Text"}};
            } else if (prim == blueprint::Primitive::ui) {
                // Valid standalone UI panel with no required bindings.
            } else if (prim == blueprint::Primitive::scene) {
                std::string live_scene = "live:scene";
                for (const auto& cid : collect_known_live_catalogs(ctx_)) {
                    live_scene = cid;
                    break;
                }
                create["bind"] = {{"scene", live_scene}};
            } else {
                // Find the first compatible blueprint source (or catalog source) via pane_auto_bind + trial validation.
                const auto shapes = pane_source_shapes(bp, ctx_.resolver);
                bool bound_ok = false;
                for (const auto& src : bp.sources) {
                    const auto sit = shapes.find(src.id);
                    const PaneShape sh = sit != shapes.end() ? sit->second : PaneShape{};
                    const auto ab = pane_auto_bind(prim, src.id, sh);
                    if (!ab) continue;
                    json trial_create = create;
                    trial_create["bind"] = pane_bind_json(*ab);
                    if (cb::apply_blueprint_edit(bp, "panel.create", trial_create, ctx_.resolver).error) continue;
                    create = std::move(trial_create);
                    bound_ok = true;
                    break;
                }
                if (!bound_ok) {
                    // Try available catalog sources, adding the source and binding the panel atomically.
                    for (const auto& cid : ctx_.available_catalog_ids) {
                        PaneShape sh;
                        if (ctx_.resolver) {
                            if (const auto r = ctx_.resolver(cid)) sh = pane_shape_from(*r);
                        }
                        const std::string sid = pane_source_id(catalog_short_name(cid), bp);
                        const auto ab = pane_auto_bind(prim, sid, sh);
                        if (!ab) continue;
                        cb::BlueprintEdit step1 =
                            cb::apply_blueprint_edit(bp, "source.add", {{"id", sid}, {"catalog", cid}}, ctx_.resolver);
                        if (step1.error) continue;
                        json trial_create = create;
                        trial_create["bind"] = pane_bind_json(*ab);
                        if (cb::apply_blueprint_edit(step1.blueprint, "panel.create", trial_create, ctx_.resolver).error)
                            continue;
                        plan.commands.push_back(make_cmd("source.add", {{"id", sid}, {"catalog", cid}}));
                        create = std::move(trial_create);
                        bound_ok = true;
                        break;
                    }
                }
                if (!bound_ok) {
                    return refuse(caliper_codes::kBuilderNoSource,
                                  std::string("Add a compatible source first before creating a ") +
                                      blueprint::to_string(prim) + " panel.");
                }
            }

            // Place the new panel into [layout] using pane_place_at_root when no controls are
            // present, or panel.create's built-in layout placement (which keeps control rows intact).
            const std::optional<blueprint::LayoutNode> root = cb::effective_layout(bp);
            plan.commands.push_back(make_cmd("panel.create", std::move(create)));
            if (root && bp.controls.empty()) {
                const blueprint::LayoutNode placed = pane_place_at_root(root, id, "beside");
                blueprint::Blueprint trial = bp;
                bool trial_ok = true;
                for (const auto& c : plan.commands) {
                    cb::BlueprintEdit step = cb::apply_blueprint_edit(trial, c.name, c.args, ctx_.resolver);
                    if (step.error) {
                        trial_ok = false;
                        break;
                    }
                    trial = std::move(step.blueprint);
                }
                if (trial_ok && (!trial.layout || *trial.layout != placed)) {
                    plan.commands.push_back(
                        make_cmd("layout.set", {{"layout", cb::layout_to_flat(placed, trial)}}));
                }
            }
            plan.focus_panel = id;
            plan.select_node = "panel:" + id;
            return plan;
        }

        case NodeAddRequest::Kind::piece: {
            std::string from, name;
            std::uint32_t version = 1;
            if (!parse_piece_option_key(req.arg, from, name, version)) {
                return refuse(caliper_codes::kPieceBadName, "Choose a valid piece to instantiate.");
            }
            const blueprint::Piece* def = find_piece_def(bp, from, name, version);
            const auto lookup = make_default_piece_lookup(bp, ctx_.piece_list_result);
            blueprint::PieceRef pin;
            pin.name = name;
            pin.version = version;
            if (const auto pf = blueprint::piece_from_from_name(from)) pin.from = *pf;
            const std::optional<PieceMetadata> meta = lookup ? lookup(pin) : std::nullopt;
            const bool has_draw = (def && def->draw.has_value()) || (meta && meta->has_draw);
            const bool has_ui = (def && def->ui.has_value()) || (meta && meta->has_ui);

            const std::string prog_id = pane_program_id(name, bp);
            json create = {{"id", prog_id}, {"piece", {{"name", name}, {"version", version}, {"from", from}}}};

            // Resolve target panel (deferring panel.create until required piece inputs pass).
            std::string panel_id = req.target_panel;
            bool create_ui_panel = false;
            if (has_ui) {
                if (panel_id.empty()) {
                    std::set<std::string> taken_ui;
                    for (const auto& pr : bp.programs) {
                        if (blueprint::is_piece_instance(pr) && pr.panel) {
                            const auto m = lookup ? lookup(*pr.piece) : std::nullopt;
                            if (m && m->has_ui) taken_ui.insert(*pr.panel);
                        }
                    }
                    for (const auto& pnl : bp.panels) {
                        if (pnl.primitive == blueprint::Primitive::ui && !taken_ui.count(pnl.id)) {
                            panel_id = pnl.id;
                            break;
                        }
                    }
                }
                if (panel_id.empty()) {
                    panel_id = unique_panel_or_control_id("ui", bp);
                    create_ui_panel = true;
                }
                create["panel"] = panel_id;
            } else if (has_draw) {
                if (panel_id.empty() && !ctx_.focused_panel.empty()) {
                    if (const auto* fp = bp.find_panel(ctx_.focused_panel);
                        fp && (fp->primitive == blueprint::Primitive::scene || fp->primitive == blueprint::Primitive::ui)) {
                        panel_id = fp->id;
                    }
                }
                if (panel_id.empty()) {
                    for (const auto& pnl : bp.panels) {
                        if (pnl.primitive == blueprint::Primitive::scene) {
                            panel_id = pnl.id;
                            break;
                        }
                    }
                }
                if (panel_id.empty()) {
                    return refuse(caliper_codes::kProgramBadTarget,
                                  "Add a scene panel first; the piece " + name + " draws into a scene panel.", "panel");
                }
                create["panel"] = panel_id;
            }

            // Auto-bind and precheck required piece inputs BEFORE emitting panel.create + program.create
            // so a refused add never rolls back panel.create onto the Redo stack.
            if (def && !def->inputs.empty()) {
                json bind = json::object();
                const auto live_cids = collect_known_live_catalogs(ctx_);
                for (const auto& in : def->inputs) {
                    if (in.optional) continue;
                    if (in.kind == blueprint::InputKind::tensor) {
                        std::string chosen;
                        for (const auto& cid : live_cids) {
                            if (ctx_.resolver) {
                                if (const auto r = ctx_.resolver(cid); r && !r->dtype.empty() && r->shape) {
                                    const auto verdict = cb::programs::check_tensor_binding(
                                        in, r->dtype, static_cast<std::uint32_t>(r->shape->size()));
                                    if (!verdict.ok()) continue;
                                }
                            }
                            chosen = cid;
                            break;
                        }
                        if (!chosen.empty()) bind[in.name] = chosen;
                    } else if (in.kind == blueprint::InputKind::buffer) {
                        for (const auto& other : bp.programs) {
                            if (!blueprint::is_piece_instance(other)) continue;
                            const blueprint::Piece* odef = find_piece_def(
                                bp, blueprint::piece_from_name(other.piece->from), other.piece->name,
                                other.piece->version);
                            if (odef) {
                                for (const auto& r : odef->resources) {
                                    if (!r.publish || r.kind != blueprint::ResourceKind::buffer) continue;
                                    if (!cb::programs::check_buffer_binding(in, r.layout).ok()) continue;
                                    bind[in.name] = "program:" + other.id + "/" + r.id;
                                    break;
                                }
                            } else if (const auto om = lookup ? lookup(*other.piece) : std::nullopt) {
                                for (const auto& [rid, rkind] : om->published_resources) {
                                    if (rkind == "buffer") {
                                        bind[in.name] = "program:" + other.id + "/" + rid;
                                        break;
                                    }
                                }
                            }
                            if (bind.contains(in.name)) break;
                        }
                    }
                    if (!bind.contains(in.name)) {
                        return refuse(caliper_codes::kPieceBadBinding,
                                      "Piece " + name + " requires input " + in.name +
                                          ", which has no compatible live source or published buffer.",
                                      "bind." + in.name);
                    }
                }
                if (!bind.empty()) create["bind"] = std::move(bind);
            }

            if (create_ui_panel) {
                plan.commands.push_back(make_cmd("panel.create", {{"id", panel_id}, {"primitive", "ui"}}));
            }
            plan.commands.push_back(make_cmd("program.create", std::move(create)));
            if (!panel_id.empty()) plan.focus_panel = panel_id;
            plan.select_node = "program:" + prog_id;
            return plan;
        }

        case NodeAddRequest::Kind::entity: {
            const blueprint::Panel* scene = nullptr;
            if (!req.target_panel.empty()) {
                if (const auto* p = bp.find_panel(req.target_panel); p && p->primitive == blueprint::Primitive::scene)
                    scene = p;
            }
            if (!scene && !ctx_.focused_panel.empty()) {
                if (const auto* p = bp.find_panel(ctx_.focused_panel); p && p->primitive == blueprint::Primitive::scene)
                    scene = p;
            }
            if (!scene) {
                for (const auto& p : bp.panels) {
                    if (p.primitive == blueprint::Primitive::scene) {
                        scene = &p;
                        break;
                    }
                }
            }
            if (!scene) {
                return refuse(caliper_codes::kEntityNotScenePanel,
                              "Add a scene panel before adding a scene entity.");
            }
            if (bp.sources.empty()) {
                return refuse(caliper_codes::kBuilderNoSource,
                              "Add a blueprint source before adding a scene entity.");
            }
            const std::string draw =
                (req.arg == "lines" || req.arg == "surface") ? req.arg : std::string("points");
            const std::string path = unique_entity_path(draw, *scene);
            const std::string slot = (draw == "surface") ? "height" : "positions";
            const std::string src_id = bp.sources.front().id;
            json ent = {{"path", path}, {"draw", draw}, {"bind", {{slot, src_id}}}};
            plan.commands.push_back(make_cmd("entity.set", {{"panel", scene->id}, {"entity", std::move(ent)}}));
            plan.focus_panel = scene->id;
            plan.select_node = "entity:" + scene->id + "/" + path;
            return plan;
        }
    }

    return refuse(caliper_codes::kBuilderNothing, "Unsupported add request.");
}

}  // namespace caliper_host
