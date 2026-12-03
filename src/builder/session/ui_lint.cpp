// Blueprint-level UI lint over panels, controls, and resolved UI pieces
// (docs/agents/instrument-design.md).
#include "caliper_codes.gen.h"

#include <caliper_builder/blueprint/annotation.h>
#include <caliper_builder/blueprint/control.h>
#include <caliper_builder/blueprint/entity.h>
#include <caliper_builder/blueprint/limits.h>
#include <caliper_builder/blueprint/reference.h>
#include <caliper_builder/blueprint/state.h>
#include <caliper_builder/session/piece_commands.h>

#if defined(CALIPER_HAVE_UI_VM)
#include "ui_piece/ui_vm.h"
#endif

#include <algorithm>
#include <map>
#include <set>
#include <string>
#include <vector>

namespace caliper_builder {
namespace {

constexpr const char* kSrcPanelCount =
    "Cowan, Behavioral and Brain Sciences 24(1):87-114, 2001; "
    "docs/agents/instrument-design.md#one-question-and-one-decisive-visual";
constexpr const char* kSrcStockPanels = "docs/agents/instrument-design.md#dashboard-patterns-to-avoid";
constexpr const char* kSrcContinuousLink =
    "Shneiderman, IEEE Computer 16(8):57-69, 1983; docs/agents/instrument-design.md#continuous-control";

struct RefCollector {
    std::set<std::string> states;
    std::set<std::string> controls;
    bool references_cursor = false;

    void record(const blueprint::Reference& ref) {
        if (ref.kind == blueprint::Reference::Kind::state) {
            if (ref.target == blueprint::kCursorState) {
                references_cursor = true;
            } else {
                states.insert(ref.target);
            }
        } else if (ref.kind == blueprint::Reference::Kind::control) {
            controls.insert(ref.target);
        }
    }

    void record_json(const nlohmann::json& v) {
        if (v.is_object()) {
            if (auto ref = blueprint::parse_reference(v)) {
                record(*ref);
                return;
            }
            for (const auto& [k, child] : v.items()) {
                (void)k;
                record_json(child);
            }
        } else if (v.is_array()) {
            for (const auto& item : v) record_json(item);
        }
    }

    void record_bound_text(const blueprint::BoundText& bt) {
        for (const auto& [name, spec] : bt.fields) {
            (void)name;
            if (const auto* ref = std::get_if<blueprint::Reference>(&spec)) {
                record(*ref);
            }
        }
    }
};

bool is_non_ui_geometric_primitive(blueprint::Primitive p) {
    return p == blueprint::Primitive::series || p == blueprint::Primitive::heatmap ||
           p == blueprint::Primitive::points || p == blueprint::Primitive::histogram ||
           p == blueprint::Primitive::image || p == blueprint::Primitive::scene;
}

bool is_stock_panel_primitive(blueprint::Primitive p) {
    return p != blueprint::Primitive::ui && p != blueprint::Primitive::scene;
}

void collect_panel_refs(const blueprint::Panel& panel, RefCollector& refs) {
    for (const auto& [slot, sv] : panel.bind) {
        (void)slot;
        if (sv.reference) refs.record(*sv.reference);
    }
    for (const auto& [key, ref] : panel.options.references) {
        (void)key;
        refs.record(ref);
    }
    for (const blueprint::Entity& ent : panel.entities) {
        for (const auto& [slot, val] : ent.slots) {
            (void)slot;
            if (const auto* ref = std::get_if<blueprint::Reference>(&val)) refs.record(*ref);
        }
        refs.record_json(ent.options);
    }
    for (const blueprint::Annotation& ann : panel.annotations) {
        refs.record_json(ann.value);
        refs.record_json(ann.range);
        refs.record_json(ann.at);
        if (ann.text) refs.record_bound_text(*ann.text);
    }
}

#if defined(CALIPER_HAVE_UI_VM)
bool contains_key(const std::vector<std::string>& keys, const std::string& target) {
    return std::find(keys.begin(), keys.end(), target) != keys.end();
}
#endif

}  // namespace

std::vector<blueprint::Diagnostic> lint_blueprint_ui(const PieceLibrary& library, const std::string& workspace,
                                                     const blueprint::Blueprint& bp) {
    std::vector<blueprint::Diagnostic> out;
    if (bp.panels.empty()) return out;

#if defined(CALIPER_HAVE_UI_VM)
    struct ResolvedUiPanel {
        std::string panel_id;
        caliper_ui::UiPieceAnalysis analysis;
    };
    std::vector<ResolvedUiPanel> ui_panels;
    std::map<std::string, std::size_t> ui_panel_by_id;

    for (std::size_t i = 0; i < bp.programs.size(); ++i) {
        const blueprint::Program& prog = bp.programs[i];
        if (!prog.piece || !prog.panel || prog.panel->empty()) continue;
        const blueprint::Panel* panel = bp.find_panel(*prog.panel);
        if (!panel || panel->primitive != blueprint::Primitive::ui) continue;
        const FoundPiece found = resolve_pin(library, workspace, bp, *prog.piece);
        if (found.error || !found.piece.ui) continue;
        const auto it = found.piece.files.find("ui.luau");
        if (it == found.piece.files.end() || it->second.empty()) continue;

        caliper_ui::UiPieceAnalysis analysis = caliper_ui::analyze_ui_piece(it->second);
        for (const caliper_ui::UiLintFinding& f : analysis.lint) {
            blueprint::Diagnostic d;
            d.severity = blueprint::Severity::warning;
            d.code = f.code;
            d.message = f.message;
            d.path = "program[" + std::to_string(i) + "].piece";
            d.line = f.line;
            d.column = f.column;
            out.push_back(std::move(d));
        }

        ui_panel_by_id[*prog.panel] = ui_panels.size();
        ui_panels.push_back({*prog.panel, std::move(analysis)});
    }
#else
    (void)library;
    (void)workspace;
#endif

    // Check 1: blueprint.lint_panel_wall
    bool emitted_panel_wall = false;
    if (bp.panels.size() > blueprint::limits::kLintPanelsMax) {
        blueprint::Diagnostic d;
        d.severity = blueprint::Severity::warning;
        d.code = caliper_codes::kBlueprintLintPanelWall;
        d.path = "panel";
        d.message = "Blueprint declares " + std::to_string(bp.panels.size()) +
                    " panels, exceeding the " + std::to_string(blueprint::limits::kLintPanelsMax) +
                    "-panel limit (source: " + kSrcPanelCount + ").";
        out.push_back(std::move(d));
        emitted_panel_wall = true;
    }

    std::size_t stock_panels = 0;
    std::size_t custom_panels = 0;
    for (const blueprint::Panel& panel : bp.panels) {
        if (is_stock_panel_primitive(panel.primitive)) {
            ++stock_panels;
        } else {
            ++custom_panels;
        }
    }
    if (!emitted_panel_wall && stock_panels > blueprint::limits::kLintStockPanelsMax && custom_panels == 0) {
        blueprint::Diagnostic d;
        d.severity = blueprint::Severity::warning;
        d.code = caliper_codes::kBlueprintLintPanelWall;
        d.path = "panel";
        d.message = "Blueprint stacks " + std::to_string(stock_panels) +
                    " stock non-UI panels without a scene or UI geometric view, exceeding the " +
                    std::to_string(blueprint::limits::kLintStockPanelsMax) + "-panel stock limit (source: " +
                    kSrcStockPanels + ").";
        out.push_back(std::move(d));
    }

    // Check 2: blueprint.lint_no_continuous_link
    RefCollector view_refs;
    bool has_cursor_history_or_window = false;
    for (const blueprint::Source& src : bp.sources) {
        if (src.history && *src.history > 0) has_cursor_history_or_window = true;
        for (const blueprint::Transform& t : src.transforms) {
            if (t.op == blueprint::TransformOp::window) has_cursor_history_or_window = true;
            for (const auto& [k, ref] : t.references) {
                (void)k;
                view_refs.record(ref);
            }
        }
    }
    for (const blueprint::Program& prog : bp.programs) {
        for (const auto& [pname, val] : prog.params) {
            (void)pname;
            if (const auto* ref = std::get_if<blueprint::Reference>(&val)) view_refs.record(*ref);
        }
    }

    bool any_geometric_view = false;
#if !defined(CALIPER_HAVE_UI_VM)
    bool has_ui_panel = false;
#endif
    for (const blueprint::Panel& panel : bp.panels) {
        if (is_non_ui_geometric_primitive(panel.primitive)) {
            any_geometric_view = true;
            collect_panel_refs(panel, view_refs);
        } else if (panel.primitive == blueprint::Primitive::ui) {
            collect_panel_refs(panel, view_refs);
#if defined(CALIPER_HAVE_UI_VM)
            if (auto it = ui_panel_by_id.find(panel.id); it != ui_panel_by_id.end()) {
                if (ui_panels[it->second].analysis.has_geometric_view) any_geometric_view = true;
            }
#else
            has_ui_panel = true;
#endif
        }
    }

    bool has_continuous_link = false;

    // Path A: continuous blueprint [[control]] linked to a geometric view, source transform, program, or UI piece.
    for (const blueprint::Control& ctrl : bp.controls) {
        const bool is_continuous_kind = ctrl.kind == blueprint::ControlKind::slider ||
                                        ctrl.kind == blueprint::ControlKind::range ||
                                        ctrl.kind == blueprint::ControlKind::transport;
        if (!is_continuous_kind) continue;

        const auto target = blueprint::parse_control_target(ctrl.bind);
        if (!target) continue;

        if (ctrl.kind == blueprint::ControlKind::transport && target->kind == blueprint::ControlTarget::Kind::cursor) {
            bool cursor_used = has_cursor_history_or_window || view_refs.references_cursor;
#if defined(CALIPER_HAVE_UI_VM)
            for (const ResolvedUiPanel& up : ui_panels) {
                if (up.analysis.has_geometric_view && up.analysis.reads_cursor) cursor_used = true;
            }
#endif
            if (cursor_used && any_geometric_view) {
                has_continuous_link = true;
                break;
            }
        } else if (target->kind == blueprint::ControlTarget::Kind::state) {
            bool state_used = view_refs.states.count(target->name) > 0;
#if defined(CALIPER_HAVE_UI_VM)
            for (const ResolvedUiPanel& up : ui_panels) {
                if (up.analysis.has_geometric_view && contains_key(up.analysis.state_keys_read, target->name)) {
                    state_used = true;
                }
            }
#endif
            if (state_used && any_geometric_view) {
                has_continuous_link = true;
                break;
            }
        } else if (target->kind == blueprint::ControlTarget::Kind::value) {
            if (view_refs.controls.count(ctrl.id) > 0 && any_geometric_view) {
                has_continuous_link = true;
                break;
            }
        }
    }

    // Path B: resolved UI piece direct continuous gesture or slider feeding a blueprint/cross-panel geometric view.
#if defined(CALIPER_HAVE_UI_VM)
    if (!has_continuous_link) {
        for (const ResolvedUiPanel& up : ui_panels) {
            if (up.analysis.has_continuous_gesture || up.analysis.has_continuous_ui_gesture) {
                has_continuous_link = true;
                break;
            }
            for (const std::string& state_key : up.analysis.slider_written_states) {
                if (view_refs.states.count(state_key) > 0 && any_geometric_view) {
                    has_continuous_link = true;
                    break;
                }
                for (const ResolvedUiPanel& other : ui_panels) {
                    if (other.panel_id == up.panel_id) continue;
                    if (other.analysis.has_geometric_view &&
                        contains_key(other.analysis.state_keys_read_for_geometry, state_key)) {
                        has_continuous_link = true;
                        break;
                    }
                }
                if (has_continuous_link) break;
            }
            if (has_continuous_link) break;
        }
    }
#else
    if (has_ui_panel) {
        // Without the UI VM, ui.luau cannot be inspected for continuous gestures or geometric views.
        has_continuous_link = true;
    }
#endif

    if (!has_continuous_link) {
        blueprint::Diagnostic d;
        d.severity = blueprint::Severity::warning;
        d.code = caliper_codes::kBlueprintLintNoContinuousLink;
        d.message = "Blueprint has panels without any continuous control or gesture driving a linked geometric view "
                    "on the same frame (source: " +
                    std::string(kSrcContinuousLink) + ").";
        out.push_back(std::move(d));
    }

    return out;
}

}  // namespace caliper_builder
