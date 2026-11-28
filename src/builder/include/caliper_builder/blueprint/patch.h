#pragma once
// JSON merge patches (RFC 7386) of one panel, one source or one control of a
// blueprint, which the command layer's panel.patch, source.patch and control.patch
// call.
//
// The patch applies to the item's canonical JSON form (format.h): a key set to
// null is removed, an object merges key by key, and any other value replaces
// what was there. The patched item is decoded with the checks of a whole
// document, and then the whole blueprint is validated again.
//
// A patch is refused, with `applied` false and the blueprint unchanged, when the
// item does not exist (blueprint.not_found), when the patch is not a JSON object,
// nests more than limits::kDepth levels or holds more than limits::kValues
// values, or would change or remove the item's id (blueprint.bad_patch), or when the
// patched item does not decode. Otherwise `applied` is true, `blueprint` holds the
// patched blueprint and `diagnostics` its full validation; whether errors elsewhere
// in the blueprint refuse the change is the command layer's choice. Nothing here
// throws.
#include <string_view>
#include <vector>

#include <nlohmann/json.hpp>

#include <caliper_builder/blueprint/blueprint.h>
#include <caliper_builder/blueprint/validate.h>

namespace caliper_builder::blueprint {

struct PatchResult {
    bool applied = false;
    Blueprint blueprint;
    std::vector<Diagnostic> diagnostics;
    bool ok() const { return applied && !has_errors(diagnostics); }
};

PatchResult patch_panel(const Blueprint& blueprint, std::string_view panel_id, const nlohmann::json& patch,
                        const SourceResolver& resolver = {});
PatchResult patch_source(const Blueprint& blueprint, std::string_view source_id, const nlohmann::json& patch,
                         const SourceResolver& resolver = {});
// A patch of one control (blueprint version 1), which control.patch calls: the
// same rules as a panel's, with the control's canonical JSON form.
PatchResult patch_control(const Blueprint& blueprint, std::string_view control_id, const nlohmann::json& patch,
                          const SourceResolver& resolver = {});

// RFC 7386 applied to any JSON value. The caller bounds the patch's depth.
nlohmann::json merge_patch(const nlohmann::json& target, const nlohmann::json& patch);

}  // namespace caliper_builder::blueprint
