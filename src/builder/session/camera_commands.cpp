// camera.save, the one camera command that edits the blueprint
// (design/instrument-interface.md, Starting Camera and Saved Views). The
// session adds the argument `orbit` from the app before the edit runs; without
// it, as in a replay of the journal with no app, the edit is refused with
// camera.no_orbit. The validator refuses a 17th view.
#include "caliper_codes.gen.h"

#include <caliper_builder/session/interactive_commands.h>

#include <utility>

namespace caliper_builder {

namespace {

using nlohmann::json;

BlueprintEdit refuse_with(Error err) {
    BlueprintEdit out;
    out.error = std::move(err);
    return out;
}

// A number member of an object, or `fallback` when it is missing or not a number.
double number_member(const json& object, const char* key, double fallback) {
    const auto it = object.find(key);
    return it != object.end() && it->is_number() ? it->get<double>() : fallback;
}

// camera.save: writes the view into the panel's saved views, replacing a view
// of the same name in place or appending it.
BlueprintEdit camera_save(const blueprint::Blueprint& s, const json& args, const blueprint::SourceResolver& resolver) {
    const auto pit = args.find("panel");
    const std::string id = pit != args.end() && pit->is_string() ? pit->get<std::string>() : std::string();
    const auto nit = args.find("name");
    const std::string view_name = nit != args.end() && nit->is_string() ? nit->get<std::string>() : std::string();
    const blueprint::Panel* found = s.find_panel(id);
    if (!found)
        return refuse_with(Error(caliper_codes::kPanelNotFound, "The blueprint has no panel " + id + ".", "args.panel"));
    if (found->primitive != blueprint::Primitive::scene)
        return refuse_with(Error(caliper_codes::kCameraNotScenePanel,
                                 "The panel " + id + " is a " + blueprint::to_string(found->primitive) +
                                     " panel; name a scene panel.",
                                 "args.panel"));
    const auto oit = args.find("orbit");
    if (oit == args.end() || !oit->is_object())
        return refuse_with(
            Error(caliper_codes::kCameraNoOrbit, "camera.save needs the app's current orbit.", "args.orbit"));

    blueprint::SavedView view;
    view.name = view_name;
    const auto tit = oit->find("target");
    if (tit != oit->end() && tit->is_array() && tit->size() == 3)
        for (std::size_t i = 0; i < 3; ++i)
            view.target[i] = (*tit)[i].is_number() ? (*tit)[i].get<double>() : 0.0;
    view.distance = number_member(*oit, "distance", view.distance);
    view.azimuth = number_member(*oit, "azimuth", view.azimuth);
    view.elevation = number_member(*oit, "elevation", view.elevation);

    blueprint::Blueprint next = s;
    // Saved views are a key of version 1, as the other instrument edits raise it.
    next.version = std::max(next.version, blueprint::kFormatVersion);
    blueprint::Panel* panel = nullptr;
    for (blueprint::Panel& p : next.panels)
        if (p.id == id) panel = &p;
    bool replaced = false;
    for (blueprint::SavedView& v : panel->options.views)
        if (v.name == view_name) {
            v = view;
            replaced = true;
            break;
        }
    if (!replaced) panel->options.views.push_back(std::move(view));

    BlueprintEdit out;
    blueprint::ValidationReport report = blueprint::validate(next, resolver);
    if (Error err = first_blueprint_error(report.diagnostics)) {
        out.error = std::move(err);
        return out;
    }
    for (auto& d : report.diagnostics)
        if (!d.is_error()) out.warnings.push_back(std::move(d));
    out.blueprint = std::move(next);
    out.result = json{{"panel", id}};
    return out;
}

}  // namespace

// Runs camera.save on a copy of the blueprint; any other name answers
// command.not_implemented.
BlueprintEdit apply_camera_edit(const blueprint::Blueprint& blueprint, std::string_view name, const nlohmann::json& args,
                          const blueprint::SourceResolver& resolver) {
    if (name == "camera.save") return camera_save(blueprint, args, resolver);
    return refuse_with(not_implemented(name));
}

}  // namespace caliper_builder
