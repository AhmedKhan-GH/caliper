// The entity commands, entity.set and entity.remove
// (design/instrument-interface.md, Commands). Each one works on a copy of the
// blueprint, refuses an edit whose own rule fails (panel.not_found,
// entity.not_scene_panel, entity.not_found or the codec's diagnostic of a
// malformed entity), and hands the result to the validator, whose first error
// refuses the edit and whose warnings are kept.
#include "caliper_codes.gen.h"

#include <caliper_builder/session/interactive_commands.h>

#include <caliper_builder/blueprint/format.h>

#include <utility>

namespace caliper_builder {

namespace {

using nlohmann::json;

std::string text_arg(const json& args, const char* key) {
    const auto it = args.find(key);
    return it != args.end() && it->is_string() ? it->get<std::string>() : std::string();
}

BlueprintEdit refuse_with(Error err) {
    BlueprintEdit out;
    out.error = std::move(err);
    return out;
}

// Validates the edited blueprint: the first error refuses the edit, and the
// warnings stay with the result.
BlueprintEdit finish_edit(blueprint::Blueprint next, const blueprint::SourceResolver& resolver, json result) {
    BlueprintEdit out;
    blueprint::ValidationReport report = blueprint::validate(next, resolver);
    if (Error err = first_blueprint_error(report.diagnostics)) {
        out.error = std::move(err);
        return out;
    }
    for (auto& d : report.diagnostics)
        if (!d.is_error()) out.warnings.push_back(std::move(d));
    out.blueprint = std::move(next);
    out.result = std::move(result);
    return out;
}

// The scene panel that the command names, or the command's refusal when the
// blueprint has no such panel or the panel is of another primitive.
Error find_scene_panel(const blueprint::Blueprint& s, const std::string& id) {
    const blueprint::Panel* p = s.find_panel(id);
    if (!p) return Error(caliper_codes::kPanelNotFound, "The blueprint has no panel " + id + ".", "args.panel");
    if (p->primitive != blueprint::Primitive::scene)
        return Error(caliper_codes::kEntityNotScenePanel,
                     "The panel " + id + " is a " + blueprint::to_string(p->primitive) + " panel; name a scene panel.",
                     "args.panel");
    return {};
}

std::size_t panel_index(const blueprint::Blueprint& s, const std::string& id) {
    for (std::size_t i = 0; i < s.panels.size(); ++i)
        if (s.panels[i].id == id) return i;
    return s.panels.size();
}

// entity.set: replaces the entity of the same path in place, or appends it.
BlueprintEdit entity_set(const blueprint::Blueprint& s, const json& args, const blueprint::SourceResolver& resolver) {
    const std::string id = text_arg(args, "panel");
    if (Error e = find_scene_panel(s, id)) return refuse_with(std::move(e));
    const auto it = args.find("entity");
    if (it == args.end() || !it->is_object())
        return refuse_with(
            Error(caliper_codes::kBlueprintBadValue, "entity.set needs an entity table.", "args.entity"));
    auto decoded = blueprint::entity_from_json(*it, "args.entity");
    if (!decoded.ok()) return refuse_with(first_blueprint_error(decoded.diagnostics));

    blueprint::Blueprint next = s;
    next.version = std::max(next.version, blueprint::kFormatVersion);
    blueprint::Panel& panel = next.panels[panel_index(next, id)];
    bool replaced = false;
    for (blueprint::Entity& e : panel.entities)
        if (e.path == decoded.value.path) {
            e = std::move(decoded.value);
            replaced = true;
            break;
        }
    if (!replaced) panel.entities.push_back(std::move(decoded.value));
    return finish_edit(std::move(next), resolver, json{{"panel", id}});
}

// entity.remove: takes out the entity of the path, or refuses with entity.not_found.
BlueprintEdit entity_remove(const blueprint::Blueprint& s, const json& args, const blueprint::SourceResolver& resolver) {
    const std::string id = text_arg(args, "panel");
    const std::string path = text_arg(args, "path");
    if (Error e = find_scene_panel(s, id)) return refuse_with(std::move(e));
    blueprint::Blueprint next = s;
    blueprint::Panel& panel = next.panels[panel_index(next, id)];
    for (std::size_t i = 0; i < panel.entities.size(); ++i)
        if (panel.entities[i].path == path) {
            panel.entities.erase(panel.entities.begin() + static_cast<std::ptrdiff_t>(i));
            return finish_edit(std::move(next), resolver, json{{"panel", id}});
        }
    return refuse_with(
        Error(caliper_codes::kEntityNotFound, "The panel " + id + " has no entity " + path + ".", "args.path"));
}

}  // namespace

// Runs entity.set or entity.remove on a copy of the blueprint; any other name
// answers command.not_implemented.
BlueprintEdit apply_entity_edit(const blueprint::Blueprint& blueprint, std::string_view name, const nlohmann::json& args,
                          const blueprint::SourceResolver& resolver) {
    if (name == "entity.set") return entity_set(blueprint, args, resolver);
    if (name == "entity.remove") return entity_remove(blueprint, args, resolver);
    return refuse_with(not_implemented(name));
}

}  // namespace caliper_builder
