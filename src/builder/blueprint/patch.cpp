// JSON merge patches (RFC 7386) of one panel or one source of a blueprint.
#include <caliper_builder/blueprint/patch.h>

#include <algorithm>

#include <caliper_builder/blueprint/format.h>

#include "internal.h"
#include "../../caliper_codes.gen.h"

namespace caliper_builder::blueprint {

namespace {

using detail::json;

enum class Item { panel, source, control };

PatchResult patch_item(const Blueprint& blueprint, Item item, std::string_view id, const json& patch,
                       const SourceResolver& resolver) {
    PatchResult r;
    r.blueprint = blueprint;
    try {
        const bool panel = item == Item::panel;
        const char* noun = panel ? "panel" : item == Item::control ? "control" : "source";
        std::size_t index = 0;
        bool found = false;
        const std::size_t count = panel                   ? blueprint.panels.size()
                                  : item == Item::control ? blueprint.controls.size()
                                                          : blueprint.sources.size();
        for (std::size_t i = 0; i < count && !found; ++i) {
            const std::string& item_id = panel                   ? blueprint.panels[i].id
                                         : item == Item::control ? blueprint.controls[i].id
                                                                 : blueprint.sources[i].id;
            if (item_id == id) {
                index = i;
                found = true;
            }
        }
        if (!found) {
            r.diagnostics.push_back({Severity::error, caliper_codes::kBlueprintNotFound,
                                     std::string("The blueprint has no ") + noun + " " + detail::quote(id) + ".", ""});
            return r;
        }
        const std::string path = detail::index_path(noun, index);
        if (!patch.is_object()) {
            r.diagnostics.push_back(
                {Severity::error, caliper_codes::kBlueprintBadPatch, "A patch of one " + std::string(noun) + " must be a JSON object.",
                 path});
            return r;
        }
        {
            std::vector<Diagnostic> found_errors;
            detail::Sink sink(found_errors);
            std::size_t values = 0;
            if (!detail::check_values(patch, path, 2, values, sink, /*allow_null=*/true)) {
                for (Diagnostic& d : found_errors) {
                    d.code = d.code == caliper_codes::kBlueprintTooDeep || d.code == caliper_codes::kBlueprintTooMany ? std::string(caliper_codes::kBlueprintBadPatch)
                                                                                    : d.code;
                    r.diagnostics.push_back(std::move(d));
                }
                return r;
            }
        }
        const json target = panel                   ? to_json(blueprint.panels[index])
                            : item == Item::control ? to_json(blueprint.controls[index])
                                                    : to_json(blueprint.sources[index]);
        const json merged = merge_patch(target, patch);
        auto new_id = merged.find("id");
        if (new_id == merged.end() || !new_id->is_string() || new_id->get<std::string>() != id) {
            r.diagnostics.push_back({Severity::error, caliper_codes::kBlueprintBadPatch,
                                     std::string("A patch cannot change or remove the id of a ") + noun +
                                         "; bindings and the layout name it.",
                                     path + ".id"});
            return r;
        }
        Blueprint next = blueprint;
        if (panel) {
            Decoded<Panel> decoded = panel_from_json(merged, path);
            if (!decoded.ok()) {
                r.diagnostics = std::move(decoded.diagnostics);
                return r;
            }
            next.panels[index] = std::move(decoded.value);
        } else if (item == Item::control) {
            Decoded<Control> decoded = control_from_json(merged, path);
            if (!decoded.ok()) {
                r.diagnostics = std::move(decoded.diagnostics);
                return r;
            }
            next.controls[index] = std::move(decoded.value);
        } else {
            Decoded<Source> decoded = source_from_json(merged, path);
            if (!decoded.ok()) {
                r.diagnostics = std::move(decoded.diagnostics);
                return r;
            }
            next.sources[index] = std::move(decoded.value);
        }
        next.version = std::max(next.version, required_version(next));
        ValidationReport report = validate(next, resolver);
        r.applied = true;
        r.blueprint = std::move(next);
        r.diagnostics = std::move(report.diagnostics);
    } catch (...) {
        r.applied = false;
        r.blueprint = blueprint;
        r.diagnostics.push_back({Severity::error, caliper_codes::kBlueprintInternal, "The blueprint library failed unexpectedly.", ""});
    }
    return r;
}

}  // namespace

json merge_patch(const json& target, const json& patch) {
    json result = target;
    result.merge_patch(patch);
    return result;
}

PatchResult patch_panel(const Blueprint& blueprint, std::string_view panel_id, const json& patch,
                        const SourceResolver& resolver) {
    return patch_item(blueprint, Item::panel, panel_id, patch, resolver);
}

PatchResult patch_source(const Blueprint& blueprint, std::string_view source_id, const json& patch,
                         const SourceResolver& resolver) {
    return patch_item(blueprint, Item::source, source_id, patch, resolver);
}

PatchResult patch_control(const Blueprint& blueprint, std::string_view control_id, const json& patch,
                          const SourceResolver& resolver) {
    return patch_item(blueprint, Item::control, control_id, patch, resolver);
}

}  // namespace caliper_builder::blueprint
