// Tests of the control commands of blueprint version 1 (design/instruments.md,
// Control Commands and Control Layout): the layout steps of control.create,
// the commands' own refusals, and, once the blueprint library reads and validates
// version 1, the edits through the session with their diff, review, dry run
// and undo.
#include "helpers.h"

#include <caliper_builder/session/session.h>
#include <caliper_builder/session/blueprint_edit.h>
#include <caliper_builder/blueprint/control.h>

#include <doctest/doctest.h>

using namespace caliper_builder;
using namespace session_test;
using nlohmann::json;
using blueprint::LayoutNode;

namespace caliper_builder::control_layout {
// Defined in control_edit.cpp; no header declares them.
std::optional<blueprint::LayoutNode> layout_with_controls(const blueprint::Blueprint& s);
blueprint::LayoutNode add_to_control_row(std::optional<blueprint::LayoutNode> layout, const blueprint::Blueprint& s, const std::string& id);
}  // namespace caliper_builder::control_layout

namespace {

namespace cl = caliper_builder::control_layout;

blueprint::Panel panel(const std::string& id) {
    blueprint::Panel p;
    p.id = id;
    return p;
}

blueprint::Control control(const std::string& id, const std::string& bind = "param:lr") {
    blueprint::Control c;
    c.id = id;
    c.kind = bind.rfind("param:", 0) == 0 || bind == "value" ? blueprint::ControlKind::slider : blueprint::ControlKind::button;
    c.bind = bind;
    return c;
}

LayoutNode split(blueprint::SplitDirection d, std::vector<LayoutNode> children) {
    LayoutNode n;
    n.kind = LayoutNode::Kind::split;
    n.split = d;
    n.children = std::move(children);
    return n;
}

LayoutNode leaf(const std::string& id) { return LayoutNode::of_panel(id); }

constexpr auto V = blueprint::SplitDirection::vertical;
constexpr auto H = blueprint::SplitDirection::horizontal;

}  // namespace

TEST_CASE("control layout: the default places the panels, then one row of the controls") {
    blueprint::Blueprint s;
    CHECK_FALSE(cl::layout_with_controls(s));
    s.controls = {control("lr")};
    CHECK(*cl::layout_with_controls(s) == leaf("lr"));
    s.controls.push_back(control("pause", "run:pause"));
    CHECK(*cl::layout_with_controls(s) == split(H, {leaf("lr"), leaf("pause")}));
    s.panels = {panel("world")};
    CHECK(*cl::layout_with_controls(s) == split(V, {leaf("world"), split(H, {leaf("lr"), leaf("pause")})}));
    s.panels.push_back(panel("loss"));
    s.controls.pop_back();
    CHECK(*cl::layout_with_controls(s) == split(V, {split(V, {leaf("world"), leaf("loss")}), leaf("lr")}));
    // A blueprint's own layout is kept as it is.
    s.layout = leaf("world");
    CHECK(*cl::layout_with_controls(s) == leaf("world"));
}

TEST_CASE("control layout: a new control joins the row of controls under the whole layout") {
    blueprint::Blueprint s;
    // No layout: the control alone.
    s.controls = {control("lr")};
    CHECK(cl::add_to_control_row(std::nullopt, s, "lr") == leaf("lr"));

    // Panels and no row yet: a vertical split of the layout and the control.
    s.panels = {panel("world"), panel("loss")};
    const LayoutNode panels = split(H, {leaf("world"), leaf("loss")});
    LayoutNode l = cl::add_to_control_row(panels, s, "lr");
    CHECK(l == split(V, {panels, leaf("lr")}));

    // The row of one control becomes a horizontal split, then grows.
    s.controls.push_back(control("pause", "run:pause"));
    l = cl::add_to_control_row(l, s, "pause");
    CHECK(l == split(V, {panels, split(H, {leaf("lr"), leaf("pause")})}));
    s.controls.push_back(control("save", "action:save"));
    LayoutNode two = l;
    two.children[1].ratio = 0.3;
    l = cl::add_to_control_row(two, s, "save");
    CHECK(l == split(V, {panels, split(H, {leaf("lr"), leaf("pause"), leaf("save")})}));
    CHECK_FALSE(l.children[1].ratio);

    // A root that is a row of controls takes the new one.
    s.panels.clear();
    CHECK(cl::add_to_control_row(leaf("lr"), s, "pause") == split(H, {leaf("lr"), leaf("pause")}));

    // A control placed elsewhere is no row: the new control goes under the whole layout.
    s.panels = {panel("world")};
    const LayoutNode beside = split(H, {leaf("world"), leaf("lr")});
    CHECK(cl::add_to_control_row(beside, s, "pause") == split(V, {beside, leaf("pause")}));
    // A vertical root whose last child is a panel gets a new row.
    const LayoutNode stacked = split(V, {leaf("lr"), leaf("world")});
    CHECK(cl::add_to_control_row(stacked, s, "pause") == split(V, {stacked, leaf("pause")}));
}

TEST_CASE("control commands: their own refusals come before the validator") {
    blueprint::Blueprint s;
    s.instrument.id = "m1";
    s.panels = {panel("world")};
    s.controls = {control("lr")};
    s.version = blueprint::kFormatVersion;

    BlueprintEdit e = apply_blueprint_edit(s, "control.patch", {{"id", "momentum"}, {"patch", {{"title", "M"}}}});
    CHECK(e.error.code == "control.not_found");
    CHECK(e.error.where == "args.id");
    e = apply_blueprint_edit(s, "control.remove", {{"id", "momentum"}});
    CHECK(e.error.code == "control.not_found");
    e = apply_blueprint_edit(s, "control.create", {{"id", "lr"}, {"kind", "slider"}, {"bind", "param:lr"}});
    CHECK(e.error.code == "control.exists");
    e = apply_blueprint_edit(s, "control.create", {{"id", "world"}, {"kind", "slider"}, {"bind", "param:lr"}});
    CHECK(e.error.code == "blueprint.duplicate_id");
    e = apply_blueprint_edit(s, "control.create", {{"id", "x"}, {"kind", "dial"}, {"bind", "param:lr"}});
    CHECK(e.error.code == "blueprint.unknown_control_kind");
    e = apply_blueprint_edit(s, "control.create",
                        {{"id", "x"}, {"kind", "slider"}, {"bind", "param:lr"}, {"place", {{"target", "nope"}, {"where", "below"}}}});
    CHECK(e.error.code == "panel.not_found");
    CHECK(e.error.where == "args.place.target");
    e = apply_blueprint_edit(s, "control.patch", {{"id", "lr"}, {"patch", {{"options", {{"knob", 1}}}}}});
    CHECK(e.error.code == "blueprint.unknown_option");
    e = apply_blueprint_edit(s, "control.patch", {{"id", "lr"}, {"patch", {{"options", {{"min", "low"}}}}}});
    CHECK(e.error.code == "blueprint.wrong_type");
    CHECK(apply_control_edit(s, "control.move", json::object(), {}).error.code == "command.unknown");
}

TEST_CASE("control commands: create, patch and remove edit the open blueprint with a diff and undo") {
    auto s = open_session(fresh_dir("control_edit") + "/workspace");
    ok(*s, "blueprint.new", {{"id", "m1"}});
    CHECK(s->open_blueprint()->blueprint.version == blueprint::kFormatVersion);

    // A dry run checks and shows the diff, and changes nothing.
    json r = ok(*s, "control.create", {{"id", "lr"}, {"kind", "slider"}, {"bind", "param:lr"}, {"dry_run", true}});
    CHECK(r["applied"] == false);
    CHECK(r["diff"].get<std::string>().find("param:lr") != std::string::npos);
    CHECK(s->open_blueprint()->blueprint.controls.empty());

    // The first control keeps the blueprint at format version 3.
    r = ok(*s, "control.create",
           {{"id", "lr"}, {"kind", "slider"}, {"bind", "param:lr"}, {"title", "Learning rate"}, {"options", {{"log", true}}}});
    CHECK(r["id"] == "lr");
    CHECK(r["applied"] == true);
    blueprint::Blueprint now = s->open_blueprint()->blueprint;
    CHECK(now.version == blueprint::kFormatVersion);
    REQUIRE(now.controls.size() == 1);
    CHECK(now.controls[0].title == std::optional<std::string>("Learning rate"));
    CHECK(now.controls[0].options.log == std::optional<bool>(true));
    CHECK(*effective_layout(now) == leaf("lr"));
    CHECK(err(*s, "control.create", {{"id", "lr"}, {"kind", "slider"}, {"bind", "param:lr"}}) == "control.exists");

    // A second control joins the row.
    ok(*s, "control.create", {{"id", "pause"}, {"kind", "button"}, {"bind", "run:pause"}});
    CHECK(*s->open_blueprint()->blueprint.layout == split(H, {leaf("lr"), leaf("pause")}));

    // A patch merges its keys; null clears one.
    r = ok(*s, "control.patch", {{"id", "lr"}, {"patch", {{"title", nullptr}, {"options", {{"min", 1e-4}, {"max", 0.1}, {"log", nullptr}}}}}});
    CHECK(r["control"] == json{{"id", "lr"}, {"kind", "slider"}, {"title", nullptr}, {"bind", "param:lr"},
                               {"options", {{"min", 1e-4}, {"max", 0.1}}}});
    CHECK(err(*s, "control.patch", {{"id", "lr"}, {"patch", {{"bind", "action:save"}}}}) == "blueprint.control_mismatch");

    // A remove takes the control out of the layout; undo puts it back in its place.
    ok(*s, "control.remove", {{"id", "lr"}});
    CHECK(s->open_blueprint()->blueprint.find_control("lr") == nullptr);
    CHECK(*s->open_blueprint()->blueprint.layout == leaf("pause"));
    ok(*s, "history.undo");
    CHECK(s->open_blueprint()->blueprint.find_control("lr") != nullptr);
    CHECK(*s->open_blueprint()->blueprint.layout == split(H, {leaf("lr"), leaf("pause")}));
    CHECK(err(*s, "control.remove", {{"id", "momentum"}}) == "control.not_found");
}

TEST_CASE("control commands: a control placed below a scene panel, and the version raise is one undo step") {
    auto s = open_session(fresh_dir("control_edit_place") + "/workspace");
    ok(*s, "blueprint.new", {{"id", "m1"}});
    ok(*s, "panel.create", {{"id", "world"}, {"primitive", "scene"}, {"bind", {{"scene", "live:model"}}}});
    const blueprint::Blueprint before = s->open_blueprint()->blueprint;
    ok(*s, "control.create",
       {{"id", "lr"}, {"kind", "slider"}, {"bind", "param:lr"}, {"place", {{"target", "world"}, {"where", "below"}, {"ratio", 0.15}}}});
    const blueprint::Blueprint after = s->open_blueprint()->blueprint;
    LayoutNode want = split(V, {leaf("world"), leaf("lr")});
    want.ratio = 0.85;
    CHECK(*after.layout == want);
    // A control is a target of place too.
    ok(*s, "control.create",
       {{"id", "pause"}, {"kind", "button"}, {"bind", "run:pause"}, {"place", {{"target", "lr"}, {"where", "beside"}}}});
    ok(*s, "history.undo");
    ok(*s, "history.undo");
    CHECK(s->open_blueprint()->blueprint == before);
}

TEST_CASE("control closable and layout.lock enforce non-closable controls and undo") {
    auto s = open_session(fresh_dir("control_closable") + "/workspace");
    ok(*s, "blueprint.new", {{"id", "m2"}});
    ok(*s, "control.create", {{"id", "lr"}, {"kind", "slider"}, {"closable", false}, {"bind", "param:lr"}});
    ok(*s, "control.create", {{"id", "pause"}, {"kind", "button"}, {"bind", "run:pause"}});

    CHECK(err(*s, "control.remove", {{"id", "lr"}}) == "control.not_closable");

    // Lock layout blocks removing even a closable control, and blocks creating a new one.
    const json locked = ok(*s, "layout.lock", {{"locked", true}});
    CHECK(locked["locked"] == true);
    CHECK(err(*s, "control.remove", {{"id", "pause"}}) == "layout.locked");
    CHECK(err(*s, "control.create", {{"id", "step"}, {"kind", "button"}, {"bind", "action:step"}}) == "layout.locked");

    // Undo reverts layout.lock cleanly.
    ok(*s, "history.undo");
    CHECK_FALSE(s->open_blueprint()->blueprint.instrument.layout_locked.value_or(false));
    ok(*s, "control.remove", {{"id", "pause"}});
    CHECK(err(*s, "control.remove", {{"id", "lr"}}) == "control.not_closable");

    // Patching closable back to null lets lr be removed.
    const json patched = ok(*s, "control.patch", {{"id", "lr"}, {"patch", {{"closable", nullptr}}}});
    CHECK_FALSE(patched["control"].contains("closable"));
    ok(*s, "control.remove", {{"id", "lr"}});
    CHECK(s->open_blueprint()->blueprint.find_control("lr") == nullptr);
}
