#pragma once
// The edits of the open blueprint, as pure functions of a blueprint and the arguments
// of a command (design/builder-session.md, Editing the open blueprint).
//
// apply_blueprint_edit() runs one of blueprint.set_text, source.add, source.patch,
// source.remove, panel.create, panel.patch, panel.remove, layout.place and
// layout.set on a copy of a blueprint and validates the result with the given
// SourceResolver. It refuses an edit whose own rule fails (source.exists,
// source.not_found, source.in_use, panel.exists, panel.not_found,
// layout.same_panel, layout.invalid and the like) and an edit that leaves the
// blueprint with an error, with the validator's own code and the document path in
// `where`; otherwise it returns the new blueprint, the validator's warnings and the
// command's own result fields (the source, the panel or the flat layout). The
// session's handlers and the journal's replay both call it, so a replay makes
// exactly the edits the session made.
//
// The conversions between the blueprint and the command table's forms live here
// too: a source or a panel as the arguments of source.add or panel.create (the
// canonical JSON without its extension tables `x`, which tool schemas cannot
// carry), and the layout tree as the flat list of nodes of layout.set. Nothing
// here throws.
#include <caliper_builder/error.h>
#include <caliper_builder/blueprint/blueprint.h>
#include <caliper_builder/blueprint/validate.h>

#include <nlohmann/json.hpp>

#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace caliper_builder {

// The arguments of source.add and panel.create that recreate an item: its
// canonical JSON with every extension table `x` removed.
nlohmann::json source_command_args(const blueprint::Source& source);
nlohmann::json panel_command_args(const blueprint::Panel& panel);

// A panel as the results of panel.patch show it: id, primitive, title (null
// when absent), bind and options (empty objects when absent), without `x`.
nlohmann::json panel_result_json(const blueprint::Panel& panel);
// A source as the result of source.patch shows it, without `x`.
nlohmann::json source_result_json(const blueprint::Source& source);

// The layout a blueprint draws: its own, or the default of the format (one panel
// alone, or a vertical split of every panel in order); empty with no panels.
std::optional<blueprint::LayoutNode> effective_layout(const blueprint::Blueprint& blueprint);

// The flat layout of the command table: {"root": "<id>", "nodes": [{"id",
// "split", "ratio", "title", "children"}]}. Node ids are n1, n2, ... in
// pre-order, skipping any id that is a panel of the blueprint. A single panel is
// {"root": "<panel>", "nodes": []}. Extension tables of layout nodes are not
// carried.
nlohmann::json layout_to_flat(const blueprint::LayoutNode& root, const blueprint::Blueprint& blueprint);

struct FlatLayoutParse {
    Error error;  // layout.invalid or panel.not_found, `where` under args.layout
    blueprint::LayoutNode root;
};
// The tree of a flat layout. Node ids must be unique and must not be panel
// ids of the blueprint, every node is used once and is reachable from the root,
// tabs take no ratio, and every name that is not a node must be a panel of the
// blueprint. The blueprint's own rules (children counts, depth, placement) are left to
// the validator.
FlatLayoutParse layout_from_flat(const nlohmann::json& flat, const blueprint::Blueprint& blueprint);

// A diagnostic in the command table's form, {"code", "message", "where"}, with
// `where` the document path, or the line and column when there is no path.
nlohmann::json diagnostic_json(const blueprint::Diagnostic& diagnostic);
// The warnings of a report, in the command table's form.
nlohmann::json warnings_json(const std::vector<blueprint::Diagnostic>& diagnostics);
// The first error of a report as an Error, or an empty Error when there is none.
Error first_blueprint_error(const std::vector<blueprint::Diagnostic>& diagnostics);

// The commands that apply_blueprint_edit() runs.
bool is_blueprint_edit_command(std::string_view name);

struct BlueprintEdit {
    Error error;
    blueprint::Blueprint blueprint;                          // the blueprint after the edit
    std::vector<blueprint::Diagnostic> warnings;   // the validator's warnings about it
    nlohmann::json result = nlohmann::json::object();  // the command's own result fields
};

// Runs one edit. `args` are the command's arguments, already checked against
// its schema; a `dry_run` member is ignored here.
BlueprintEdit apply_blueprint_edit(const blueprint::Blueprint& blueprint, std::string_view name, const nlohmann::json& args,
                         const blueprint::SourceResolver& resolver = {});

// The edits of the blueprint's controls, which apply_blueprint_edit() hands over:
// control.create, control.patch and control.remove (design/instruments.md,
// Control Commands). They follow the rules of the panel edits: control.exists,
// control.not_found, the validator's codes, the result fields of the command
// table. Defined in control_edit.cpp, which holds the control edits.
BlueprintEdit apply_control_edit(const blueprint::Blueprint& blueprint, std::string_view name, const nlohmann::json& args,
                            const blueprint::SourceResolver& resolver);

// The empty blueprint of blueprint.new: {"title", "description", "layout_locked"}.
blueprint::Blueprint new_blueprint_from_args(const nlohmann::json& args);

// Parses and validates the text of a blueprint, with every diagnostic located in
// the text. The blueprint is empty when the text has an error.
struct BlueprintTextCheck {
    Error error;  // the first error, when there is one
    blueprint::Blueprint blueprint;
    std::vector<blueprint::Diagnostic> diagnostics;  // errors and warnings
};
BlueprintTextCheck check_blueprint_text(std::string_view text, const blueprint::SourceResolver& resolver = {});

}  // namespace caliper_builder
