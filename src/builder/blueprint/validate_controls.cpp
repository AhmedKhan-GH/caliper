// The validator's checks of which control options each kind takes
// (design/instrument-interface.md, Controls).
//
// validate.cpp checks each control's bind and the numbers of a slider, and
// validate_history.cpp checks transport options (`speed` and `keys`); this
// file rejects slider options on transport controls and reference bounds on
// buttons.
#include "validate_additions.h"

#include "../../caliper_codes.gen.h"

namespace caliper_builder::blueprint::detail {

namespace {

void mismatch(const AdditionsCheck& c, const char* option, const char* takes, const Control& ctl,
              const std::string& path) {
    c.sink.error(caliper_codes::kBlueprintControlMismatch,
                 quote(option) + " is an option of " + takes + "; a " + control_kind_name(ctl.kind) +
                     " does not take it.",
                 path + "." + option);
}

void check_control(const AdditionsCheck& c, std::size_t i) {
    const Control& ctl = c.blueprint.controls[i];
    if (!control_kind_built(ctl.kind)) return;
    const ControlOptions& o = ctl.options;
    const std::string op = index_path("control", i) + ".options";
    if (ctl.kind == ControlKind::button) {
        if (o.references.count("min")) mismatch(c, "min", "a slider", ctl, op);
        if (o.references.count("max")) mismatch(c, "max", "a slider", ctl, op);
        return;
    }
    if (ctl.kind == ControlKind::transport) {
        if (o.min || o.references.count("min")) mismatch(c, "min", "a slider", ctl, op);
        if (o.max || o.references.count("max")) mismatch(c, "max", "a slider", ctl, op);
        if (o.step) mismatch(c, "step", "a slider", ctl, op);
        if (o.log) mismatch(c, "log", "a slider", ctl, op);
        if (o.value) mismatch(c, "value", "a slider", ctl, op);
    }
}

}  // namespace

void validate_controls(const AdditionsCheck& c) {
    for (std::size_t i = 0; i < c.blueprint.controls.size() && i < limits::kControls; ++i) check_control(c, i);
}

}  // namespace caliper_builder::blueprint::detail
