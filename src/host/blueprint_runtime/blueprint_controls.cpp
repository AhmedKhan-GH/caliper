// The controls of a blueprint (blueprint_live_host.h, design/instruments.md, Control
// Table, and design/instrument-interface.md, Controls).
//
// A control is one row: its title on the left, its widget on the right. This file
// draws these kinds:
//   slider     bound to param:<name>, it shows the script's parameter on the
//              parameter's own range and scale, narrowed by the options, and
//              sends each new value through the run control while the person
//              drags; bound to `value` or to a state, it holds the value in the
//              session's values.
//   button     bound to action:<name>, it queues the action; bound to
//              run:pause, it pauses a run that runs and resumes a paused one.
//   toggle     bound to intervene:<point>, on it ablates that point of the
//              attached model and off it clears the point's interventions
//              (design/gpu-programs.md, Toggle Control); bound to param:<name>
//              of a boolean parameter, it sets the parameter. It shows the
//              script's state, and the person's last click until the script
//              shows it or for a few seconds. Bound to `value` or to a state,
//              it holds a boolean.
//   range      two grabs on one track, [lo, hi], between bounds that may read
//              references; with `follow` the session moves it with its upper
//              bound.
//   picker     a menu of its choices.
//   text       a field that applies its text on Return or when it loses focus.
//   segmented  a row of 2 to 16 square buttons, the ones that are on in the
//              accent colour; a choice's key shows in its tooltip.
//   readout    a bound text whose fields read references.
// A widget bound to the script is disabled, with the reason as its tooltip,
// when no script is attached, when the connection takes no control or when
// the script has no such parameter, action or intervention point, or takes no
// interventions.
//
// The widget sends through RunControl directly with the origin of the person
// (design/instruments.md, Open Points): the change is the person's own, the
// run commands' card is for agents, and the runtime has no command queue. A
// `control` event goes to the ring once per edit, when the person lets go of
// the slider or presses the button, with the value sent; the drag itself is
// rate-limited by the run control and not recorded value by value.
//
// A control bound to `value` or to a state writes the session's ValueStore
// (values.h) at once, so that references read each new value at the next
// frame; the `control` event, and the `state` event of a state, go to the ring
// once, when the edit ends. Without a session the control holds its value
// itself.
#include "blueprint_runtime/blueprint_live_host.h"
#include "blueprint_runtime/blueprint_transport.h"
#include "blueprint_runtime/component_kit.h"

#include <caliper_builder/blueprint/state.h>
#include <caliper_builder/text/bound_text.h>

#include "blueprint_runtime/blueprint_annotations.h"
#include "scene/label_layout.h"   // fit_with_ellipsis

#include <algorithm>
#include <array>
#include <chrono>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>
#include <set>
#include <string>
#include <vector>

namespace caliper_host {

namespace {

namespace cb = caliper_builder;
namespace blueprint = caliper_builder::blueprint;
using nlohmann::json;

// `text` cut to `width` with an ellipsis at the current font (label_layout.h).
std::string fit_row_text(const std::string& text, float width) {
    return fit_with_ellipsis(text, width, [](std::string_view t) {
        return ImGui::CalcTextSize(t.data(), t.data() + t.size()).x;
    });
}

// The whole of a cut text as a tooltip while the pointer is over `hover` in
// this window. A text that fits needs none.
void cut_text_tooltip(const std::string& text, const std::string& shown, const ImRect& hover) {
    if (shown == text || text.empty()) return;
    if (ImGui::IsWindowHovered(ImGuiHoveredFlags_AllowWhenBlockedByActiveItem) &&
        ImGui::IsMouseHoveringRect(hover.Min, hover.Max))
        ImGui::SetTooltip("%s", text.c_str());
}

// A value the person set that the script has not shown yet: the slider keeps
// showing it until the script's value or pending value matches it, or for a
// few seconds.
struct Held {
    double value = 0.0;
    std::chrono::steady_clock::time_point at;
};
std::map<std::string, Held>& held_values() {
    static std::map<std::string, Held> m;
    return m;
}
// A toggle's state the person set that the script has not shown yet.
struct HeldToggle {
    bool on = false;
    std::chrono::steady_clock::time_point at;
};
std::map<std::string, HeldToggle>& held_toggles() {
    static std::map<std::string, HeldToggle> m;
    return m;
}
constexpr std::chrono::seconds kHoldFor{5};

std::string key_of(const blueprint::Control& c) {
    return std::to_string(ImGui::GetID(c.id.c_str())) + "/" + c.id + "/" + c.bind;
}

bool same(double a, double b) { return std::fabs(a - b) <= 1e-12 * std::max(1.0, std::max(std::fabs(a), std::fabs(b))); }

void push_control_event(BlueprintLiveHost& host, const blueprint::Control& c, json value) {
    if (!host.events) return;
    cb::Event e;
    e.kind = cb::EventKind::control;
    e.panel = c.id;
    e.origin = "ui";
    e.fields = json{{"control", c.id}, {"bind", c.bind}, {"value", std::move(value)}};
    host.events->push(std::move(e));
}

// The bind string's target; a string that is not one reads as `value`, so
// the widget does not depend on the validator.
blueprint::ControlTarget target_of(const std::string& bind) {
    if (auto t = blueprint::parse_control_target(bind)) return *t;
    blueprint::ControlTarget t;
    t.kind = blueprint::ControlTarget::Kind::value;
    return t;
}

const cb::RunParam* find_param(const cb::RunState& st, const std::string& name) {
    for (const auto& p : st.params)
        if (p.name == name) return &p;
    return nullptr;
}

const cb::RunAction* find_action(const cb::RunState& st, const std::string& name) {
    for (const auto& a : st.actions)
        if (a.name == name) return &a;
    return nullptr;
}

// Why a widget bound to the script cannot act now, or "".
std::string why_disabled(const BlueprintLiveHost& host, const cb::RunState& st) {
    if (!host.run || !st.attached) return "No script is attached.";
    if (!st.control) return st.why_not.empty() ? "The stream takes no control." : st.why_not;
    return "";
}

// ---- values the blueprint holds (design/instrument-interface.md, Control Values) ----

// The values of controls without a session, by window and control.
std::map<std::string, json>& own_json() {
    static std::map<std::string, json> m;
    return m;
}
// The value a control showed when the person's drag began, by window and control.
std::map<std::string, json>& drag_starts() {
    static std::map<std::string, json> m;
    return m;
}

bool holds_value(const blueprint::ControlTarget& t) {
    return t.kind == blueprint::ControlTarget::Kind::value || t.kind == blueprint::ControlTarget::Kind::state;
}

// The state variable a control binds, from the blueprint shown.
const blueprint::StateVar* bound_state(const BlueprintLiveHost& host, const blueprint::Control& c) {
    const auto t = blueprint::parse_control_target(c.bind);
    if (!host.blueprint || !t || t->kind != blueprint::ControlTarget::Kind::state) return nullptr;
    for (const auto& s : host.blueprint->states)
        if (s.id == t->name) return &s;
    return nullptr;
}

// The value a reference reads now, or its default.
json read_reference(const BlueprintLiveHost& host, const blueprint::Reference& r) {
    if (r.kind == blueprint::Reference::Kind::state && r.target == blueprint::kCursorState && host.history) {
        const cb::CursorState cur = host.history->cursor();
        const std::string f = r.field.value_or("step");
        if (f == "first") return cur.first;
        if (f == "latest") return cur.latest;
        if (f == "step") return cur.step;
    }
    return host.values ? host.values->value(r) : r.fallback;
}

// The low or high bound of a slider or a range: a number, a reference's
// value, or the bound of its state.
std::optional<double> bound_of(const BlueprintLiveHost& host, const blueprint::Control& c, const char* key) {
    const auto ref = c.options.references.find(key);
    if (ref != c.options.references.end()) {
        const json v = read_reference(host, ref->second);
        if (v.is_number() && std::isfinite(v.get<double>())) return v.get<double>();
        return std::nullopt;
    }
    const std::optional<double>& literal = std::string_view(key) == "min" ? c.options.min : c.options.max;
    if (literal) return literal;
    if (const blueprint::StateVar* s = bound_state(host, c)) return std::string_view(key) == "min" ? s->min : s->max;
    return std::nullopt;
}

// The value a control starts with when nothing holds one.
json start_of(const BlueprintLiveHost& host, const blueprint::Control& c) {
    if (const blueprint::StateVar* s = bound_state(host, c)) return blueprint::state_initial_value(*s);
    const blueprint::ControlOptions& o = c.options;
    if (o.value) return *o.value;
    if (!o.value_other.is_null()) return o.value_other;
    switch (c.kind) {
        case blueprint::ControlKind::slider: return bound_of(host, c, "min").value_or(0.0);
        case blueprint::ControlKind::range: {
            const double lo = bound_of(host, c, "min").value_or(0.0);
            return json::array({lo, bound_of(host, c, "max").value_or(lo)});
        }
        case blueprint::ControlKind::toggle: return false;
        case blueprint::ControlKind::text: return "";
        case blueprint::ControlKind::picker:
        case blueprint::ControlKind::segmented:
            if (o.multiple && *o.multiple) return json::array();
            return o.choices.empty() ? json() : o.choices.front().value;
        default: return nullptr;
    }
}

// The value a control bound to `value` or to a state shows now.
json current(const BlueprintLiveHost& host, const blueprint::Control& c) {
    if (host.values) {
        json v = host.values->control_value(c.id);
        if (!v.is_null()) return v;
    }
    const auto it = own_json().find(key_of(c));
    return it != own_json().end() ? it->second : start_of(host, c);
}

// Writes the value of a control bound to `value` or to a state. While a drag
// goes on (`end` false) the value goes to the session without an event; at
// the end of the edit the value goes again with its events, from the value
// the drag began with, so that the `state` event gives the right previous
// value. Returns whether the session took it.
bool write(BlueprintLiveHost& host, const blueprint::Control& c, const json& v, bool end) {
    const std::string key = key_of(c);
    if (!end && !drag_starts().count(key)) drag_starts()[key] = current(host, c);
    if (end) {
        const auto start = drag_starts().find(key);
        if (start != drag_starts().end()) {
            if (host.values) host.values->set_control(c.id, start->second, cb::CommandOrigin::ui, nullptr);
            drag_starts().erase(start);
        }
    }
    if (host.values) {
        const cb::Error e = host.values->set_control(c.id, v, cb::CommandOrigin::ui, end ? host.events : nullptr);
        return e.ok();
    }
    own_json()[key] = v;
    if (end) push_control_event(host, c, v);
    return true;
}

std::string choice_text(const blueprint::Choice& ch) {
    if (ch.label) return *ch.label;
    return ch.value.is_string() ? ch.value.get<std::string>() : ch.value.dump();
}

bool same_json(const json& a, const json& b) {
    if (a.is_number() && b.is_number()) return a.get<double>() == b.get<double>();
    return a == b;
}

struct Style {
    int colors = 0;
    int vars = 0;
    bool font = false;
    Style(const BlueprintLook& look) {
        if (look.ui) {
            ImGui::PushFont(look.ui, look.ui_size * look.text_scale);
            font = true;
        }
        const auto col = [&](ImGuiCol c, ImU32 v) {
            ImGui::PushStyleColor(c, v);
            ++colors;
        };
        col(ImGuiCol_Text, look.text);
        col(ImGuiCol_TextDisabled, look.faint);
        col(ImGuiCol_FrameBg, look.plate);
        col(ImGuiCol_FrameBgHovered, look.plate_hover);
        col(ImGuiCol_FrameBgActive, look.plate_hover);
        col(ImGuiCol_SliderGrab, look.accent);
        col(ImGuiCol_SliderGrabActive, look.line);
        col(ImGuiCol_Button, look.plate);
        col(ImGuiCol_ButtonHovered, look.plate_hover);
        col(ImGuiCol_ButtonActive, look.rule);
        col(ImGuiCol_Border, look.rule_faint);
        ImGui::PushStyleVar(ImGuiStyleVar_FrameBorderSize, 1.0f);
        ++vars;
    }
    ~Style() {
        ImGui::PopStyleVar(vars);
        ImGui::PopStyleColor(colors);
        if (font) ImGui::PopFont();
    }
};

// The rectangle of the widget: the row's right part, one frame high, in the
// middle of the row; the title takes the left part.
struct Row {
    ImRect title, widget;
};
Row row_of(const ImRect& rect, const BlueprintLook& look, const std::string& title, bool with_title) {
    const float pad = std::round(6.0f * look.text_scale);
    const float frame_h = ImGui::GetFrameHeight();
    const float y = std::round(rect.Min.y + std::max(0.0f, (rect.GetHeight() - frame_h) * 0.5f));
    Row r;
    float x = rect.Min.x + pad;
    if (with_title) {
        const float want = ImGui::CalcTextSize(title.c_str()).x + 2.0f * pad;
        const float w = std::min(want, std::max(0.0f, rect.GetWidth() * 0.35f));
        r.title = ImRect(x, y, x + w, y + frame_h);
        x += w;
    }
    r.widget = ImRect(x, y, std::max(x + 1.0f, rect.Max.x - pad), y + frame_h);
    return r;
}

void draw_title(const Row& row, const std::string& title, const BlueprintLook& look) {
    if (row.title.GetWidth() <= 0.0f) return;
    ImDrawList* dl = ImGui::GetWindowDrawList();
    const float ty = row.title.Min.y + (row.title.GetHeight() - ImGui::GetTextLineHeight()) * 0.5f;
    // A title wider than its part of the row ends in an ellipsis before the
    // widget's gap, and a hover shows it whole.
    const float gap = std::round(6.0f * look.text_scale);
    const std::string shown = fit_row_text(title, std::max(0.0f, row.title.GetWidth() - gap));
    dl->PushClipRect(row.title.Min, row.title.Max, true);
    dl->AddText(ImVec2(row.title.Min.x, ty), look.secondary, shown.c_str());
    dl->PopClipRect();
    cut_text_tooltip(title, shown, row.title);
}

void disabled_tooltip(const std::string& why) {
    if (!why.empty() && ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled)) ImGui::SetTooltip("%s", why.c_str());
}

bool draw_slider_component(const blueprint::Control& c, const blueprint::ControlTarget& t, const std::string& title,
                           const ImRect& rect, const BlueprintLook& look, BlueprintLiveHost& host) {
    const LibraryUiComponent* comp = find_library_ui_component(control_component_name(blueprint::ControlKind::slider));
    if (!comp) return false;

    const std::string key = key_of(c);
    double lo = c.options.min.value_or(0.0);
    double hi = c.options.max.value_or(1.0);
    bool log = c.options.log.value_or(false);
    double shown = 0.0;
    std::string why;
    const cb::RunParam* param = nullptr;
    cb::RunState st;
    if (t.kind == blueprint::ControlTarget::Kind::param) {
        st = host.run ? host.run->state() : cb::RunState{};
        why = why_disabled(host, st);
        param = why.empty() ? find_param(st, t.name) : nullptr;
        if (why.empty() && !param) why = "The script " + st.script + " has no parameter " + t.name + ".";
        if (param && param->type != "number" && param->type != "integer") {
            why = "The parameter " + t.name + " is not a number.";
            param = nullptr;
        }
        if (param) {
            if (!c.options.min && param->min) lo = *param->min;
            if (!c.options.max && param->max) hi = *param->max;
            if (!c.options.log) log = param->log;
            if (!c.options.min && !param->min) lo = std::min(0.0, param->value.is_number() ? param->value.get<double>() : 0.0);
            if (!c.options.max && !param->max)
                hi = std::max(lo + 1.0, param->value.is_number() ? 2.0 * std::fabs(param->value.get<double>()) : 1.0);
            const json& now = param->pending.is_number() ? param->pending : param->value;
            shown = now.is_number() ? now.get<double>() : lo;
            auto& held = held_values();
            const auto h = held.find(key);
            if (h != held.end()) {
                const bool confirmed = same(h->second.value, shown) ||
                                       (param->value.is_number() && same(h->second.value, param->value.get<double>()));
                if (confirmed || std::chrono::steady_clock::now() - h->second.at > kHoldFor) held.erase(h);
                else shown = h->second.value;
            }
        }
    } else {
        lo = bound_of(host, c, "min").value_or(0.0);
        hi = bound_of(host, c, "max").value_or(std::max(lo + 1.0, 1.0));
        const json now = current(host, c);
        shown = now.is_number() ? now.get<double>() : lo;
    }

    const blueprint::StateVar* state = bound_state(host, c);
    const bool integer = (param && param->type == "integer") || (state && state->type == blueprint::StateType::integer);
    const std::string bind_kind = t.kind == blueprint::ControlTarget::Kind::param   ? "param"
                                  : t.kind == blueprint::ControlTarget::Kind::state ? "state"
                                                                                    : "value";
    const std::string bind_name =
        (t.kind == blueprint::ControlTarget::Kind::param || t.kind == blueprint::ControlTarget::Kind::state) ? t.name : c.id;

    auto finite_or_null = [](double v) -> json { return std::isfinite(v) ? json(v) : json(nullptr); };
    json props = json::object();
    props["id"] = c.id;
    props["title"] = title;
    props["bind_kind"] = bind_kind;
    props["bind_name"] = bind_name;
    props["min"] = finite_or_null(lo);
    props["max"] = finite_or_null(hi);
    props["value"] = finite_or_null(shown);
    if (c.options.step && std::isfinite(*c.options.step)) props["step"] = *c.options.step;
    props["log"] = log;
    props["integer"] = integer;
    props["disabled"] = !why.empty();
    props["disabled_reason"] = why;

    const ImGuiID host_id = ImGui::GetID("##component_kit_host");
    caliper_ui::UiPanelHost* ui_host = acquire_component_host(host_id, *comp, "control:" + c.id);
    if (!ui_host) return false;

    caliper_ui::UiFrameInput input;
    input.panel_id = c.id;
    input.width = rect.GetWidth();
    input.height = rect.GetHeight();
    input.flush_padding = true;
    input.props = std::move(props);
    if (std::isfinite(shown)) {
        if (t.kind == blueprint::ControlTarget::Kind::param) input.params[t.name] = shown;
        else input.states[bind_name] = shown;
    }

    const caliper_ui::UiPanelDrawOutput out = ui_host->draw(rect.Min, rect.Max, input, component_ui_look(look));
    record_component_draw_output(host_id, out);
    if (!why.empty() || !out.error.ok()) return false;

    auto to_sent = [integer](double v) -> json {
        return integer ? json(static_cast<std::int64_t>(std::llround(v))) : json(v);
    };

    if (param) {
        bool changed = false;
        for (const caliper_ui::UiCommandCall& cmd : out.commands) {
            if (cmd.name != "run.set_param" || !cmd.args.is_object()) continue;
            if (!cmd.args.contains("value") || !cmd.args["value"].is_number()) continue;
            const double v = cmd.args["value"].get<double>();
            if (!std::isfinite(v)) continue;
            const bool cmd_changed = cmd.args.value("changed", true);
            const bool cmd_committed = cmd.args.value("committed", false);
            const json sent = to_sent(v);
            if (cmd_changed) {
                host.run->set_param(t.name, sent);
                held_values()[key] = Held{v, std::chrono::steady_clock::now()};
                changed = true;
            }
            if (cmd_committed) push_control_event(host, c, sent);
        }
        return changed;
    }

    std::optional<double> written_val;
    for (const caliper_ui::UiStateWrite& sw : out.state_writes) {
        if (sw.id == bind_name && sw.value.is_number()) {
            const double v = sw.value.get<double>();
            if (std::isfinite(v)) written_val = v;
        }
    }
    std::optional<double> committed_val;
    for (const caliper_ui::UiCommandCall& cmd : out.commands) {
        if (cmd.name != "control.commit" || !cmd.args.is_object()) continue;
        if (!cmd.args.contains("value") || !cmd.args["value"].is_number()) continue;
        const double v = cmd.args["value"].get<double>();
        if (std::isfinite(v)) committed_val = v;
    }
    if (committed_val) {
        write(host, c, to_sent(*committed_val), true);
        return written_val.has_value();
    }
    if (written_val) {
        write(host, c, to_sent(*written_val), false);
        return true;
    }
    return false;
}

bool draw_button(const blueprint::Control& c, const blueprint::ControlTarget& t, const Row& row, BlueprintLiveHost& host) {
    const cb::RunState st = host.run ? host.run->state() : cb::RunState{};
    std::string why = why_disabled(host, st);
    const std::string label = blueprint_button_label(c, st);
    const bool pause = st.state != "paused";
    if (t.kind == blueprint::ControlTarget::Kind::action) {
        if (why.empty() && !find_action(st, t.name)) why = "The script " + st.script + " has no action " + t.name + ".";
    } else if (t.kind == blueprint::ControlTarget::Kind::run_pause) {
        if (why.empty() && (st.state == "none" || !st.step))
            why = "The script has not made its first step; a run pauses only at a step.";
    } else {
        why = "A button binds an action or run:pause.";
    }
    ImGui::SetCursorScreenPos(row.widget.Min);
    const bool disabled = !why.empty();
    ImGui::BeginDisabled(disabled);
    const bool pressed = ImGui::Button((label + "###button").c_str(), row.widget.GetSize());
    ImGui::EndDisabled();
    disabled_tooltip(why);
    if (!disabled && t.kind == blueprint::ControlTarget::Kind::action && ImGui::IsItemHovered())
        ImGui::SetTooltip("A click runs the action %s of %s.", t.name.c_str(), st.script.c_str());
    if (!pressed || disabled) return false;
    if (t.kind == blueprint::ControlTarget::Kind::action) {
        host.run->run_action(t.name);
        push_control_event(host, c, true);
    } else {
        host.run->pause(pause ? cb::RunPauseOp::pause : cb::RunPauseOp::resume, 1);
        push_control_event(host, c, pause ? "pause" : "resume");
    }
    return true;
}

// The intervention of a toggle's point that the script holds and has not
// ended, or null.
const cb::Intervention* find_intervention(const std::vector<cb::Intervention>& ivs, const std::string& point) {
    for (const auto& i : ivs)
        if (i.point == point && i.op == "ablate" && i.state != "ended") return &i;
    return nullptr;
}

bool draw_toggle(const blueprint::Control& c, const blueprint::ControlTarget& t, const Row& row, const BlueprintLook& look,
                 BlueprintLiveHost& host) {
    const cb::RunState st = host.run ? host.run->state() : cb::RunState{};
    std::string why = why_disabled(host, st);
    bool script_on = false;
    std::string text;
    if (t.kind == blueprint::ControlTarget::Kind::intervene) {
        std::vector<cb::Intervention> ivs;
        if (why.empty() && !host.run->interventions_supported())
            why = "The script " + st.script + " takes no interventions; it announces them under caliper.watch(model, "
                  "optimizer).";
        if (why.empty()) {
            const auto points = host.run->intervention_points();
            bool known = points.empty();   // before the script lists them, it decides
            for (const auto& p : points) known = known || p.point == t.name;
            if (!known) why = "The model has no point " + t.name + ".";
            ivs = host.run->interventions();
        }
        const cb::Intervention* iv = find_intervention(ivs, t.name);
        script_on = iv != nullptr;
        text = "ablate " + t.name;
        if (iv && iv->state == "active" && iv->since_step)
            text += "  \xC2\xB7 since step " + std::to_string(*iv->since_step);   // ·
        else if (iv)
            text += "  \xC2\xB7 at the next step";
    } else if (t.kind == blueprint::ControlTarget::Kind::param) {
        const cb::RunParam* p = st.attached ? find_param(st, t.name) : nullptr;
        if (why.empty() && !p) why = "The script " + st.script + " has no parameter " + t.name + ".";
        if (why.empty() && p->type != "boolean") why = "A toggle binds a boolean parameter; " + t.name + " is not one.";
        if (p) {
            const nlohmann::json& v = p->pending.is_boolean() ? p->pending : p->value;
            script_on = v.is_boolean() && v.get<bool>();
        }
        text = t.name;
    } else {
        why = "A toggle binds intervene:<point> or param:<name> of a boolean parameter.";
    }
    // The person's click shows until the script shows it, or for a few seconds.
    const std::string key = key_of(c);
    const auto now = std::chrono::steady_clock::now();
    bool on = script_on;
    if (const auto it = held_toggles().find(key); it != held_toggles().end()) {
        if (it->second.on == script_on || now - it->second.at > kHoldFor)
            held_toggles().erase(it);
        else
            on = it->second.on;
    }
    const bool disabled = !why.empty();
    ImGui::SetCursorScreenPos(row.widget.Min);
    ImGui::BeginDisabled(disabled);
    const bool pressed = ImGui::InvisibleButton("###toggle", row.widget.GetSize());
    const bool hovered = ImGui::IsItemHovered();
    ImGui::EndDisabled();
    disabled_tooltip(why);
    // The switch: a track with a knob at its left (off) or right (on), then the text.
    ImDrawList* dl = ImGui::GetWindowDrawList();
    const float h = std::round(ImGui::GetFrameHeight() * 0.7f);
    const float w = std::round(h * 1.8f);
    const ImVec2 a(row.widget.Min.x, std::round(row.widget.GetCenter().y - h * 0.5f));
    const ImVec2 b(a.x + w, a.y + h);
    const ImU32 track = disabled ? look.plate : on ? look.accent : hovered ? look.plate_hover : look.plate;
    dl->AddRectFilled(a, b, track, h * 0.5f);
    dl->AddRect(a, b, look.rule_faint, h * 0.5f);
    const float r = h * 0.5f - 2.0f;
    dl->AddCircleFilled(ImVec2(on ? b.x - h * 0.5f : a.x + h * 0.5f, a.y + h * 0.5f), r,
                        disabled ? look.faint : look.text);
    const float tx = b.x + std::round(6.0f * look.text_scale);
    const std::string shown = fit_row_text(text, std::max(0.0f, row.widget.Max.x - tx));
    dl->PushClipRect(ImVec2(tx, row.widget.Min.y), row.widget.Max, true);
    dl->AddText(ImVec2(tx, row.widget.GetCenter().y - ImGui::GetTextLineHeight() * 0.5f),
                disabled ? look.faint : look.secondary, shown.c_str());
    dl->PopClipRect();
    cut_text_tooltip(text, shown, ImRect(ImVec2(tx, row.widget.Min.y), row.widget.Max));
    if (!pressed || disabled) return false;
    const bool want = !on;
    cb::Error e;
    if (t.kind == blueprint::ControlTarget::Kind::intervene) {
        if (want) {
            cb::Intervention i;
            i.point = t.name;
            i.op = "ablate";
            e = host.run->intervene_set(i);
        } else {
            e = host.run->intervene_clear(t.name);
        }
    } else {
        e = host.run->set_param(t.name, want);
    }
    if (e) return false;
    held_toggles()[key] = HeldToggle{want, now};
    push_control_event(host, c, want);
    return true;
}

// ---- the kinds that hold a value (design/instrument-interface.md, Control Kinds) ----

// A toggle bound to `value` or to a state: the switch of draw_toggle() over a
// boolean that the session holds.
bool draw_value_toggle(const blueprint::Control& c, const Row& row, const BlueprintLook& look, BlueprintLiveHost& host) {
    const json now = current(host, c);
    const bool on = now.is_boolean() && now.get<bool>();
    ImGui::SetCursorScreenPos(row.widget.Min);
    const bool pressed = ImGui::InvisibleButton("###toggle", row.widget.GetSize());
    const bool hovered = ImGui::IsItemHovered();
    ImDrawList* dl = ImGui::GetWindowDrawList();
    const float h = std::round(ImGui::GetFrameHeight() * 0.7f);
    const float w = std::round(h * 1.8f);
    const ImVec2 a(row.widget.Min.x, std::round(row.widget.GetCenter().y - h * 0.5f));
    const ImVec2 b(a.x + w, a.y + h);
    dl->AddRectFilled(a, b, on ? look.accent : hovered ? look.plate_hover : look.plate, h * 0.5f);
    dl->AddRect(a, b, look.rule_faint, h * 0.5f);
    dl->AddCircleFilled(ImVec2(on ? b.x - h * 0.5f : a.x + h * 0.5f, a.y + h * 0.5f), h * 0.5f - 2.0f, look.text);
    const float tx = b.x + std::round(6.0f * look.text_scale);
    dl->AddText(ImVec2(tx, row.widget.GetCenter().y - ImGui::GetTextLineHeight() * 0.5f), look.secondary,
                on ? "on" : "off");
    if (!pressed) return false;
    return write(host, c, !on, true);
}

// The x of `v` on the track [x0, x1] for the bounds [lo, hi].
float track_x(double v, double lo, double hi, float x0, float x1) {
    const double t = hi > lo ? std::clamp((v - lo) / (hi - lo), 0.0, 1.0) : 0.0;
    return x0 + static_cast<float>(t) * (x1 - x0);
}

std::string number_label(double v) {
    char buf[64];
    if (std::fabs(v - std::round(v)) < 1e-9 && std::fabs(v) < 1e15) std::snprintf(buf, sizeof buf, "%.0f", v);
    else std::snprintf(buf, sizeof buf, "%.4g", v);
    return buf;
}

// Which part of a range the drag holds: the low grab, the high grab or the
// span between them, by window and control.
std::map<std::string, int>& range_grips() {
    static std::map<std::string, int> m;
    return m;
}

// A range: a track between its bounds, the span [lo, hi] in the accent
// colour with a grab at each end, and the two numbers over it. A drag moves
// the nearer grab, or the whole span when it starts between the grabs; the
// value snaps to `step` and keeps at least `min_span`.
bool draw_range(const blueprint::Control& c, const Row& row, const BlueprintLook& look, BlueprintLiveHost& host) {
    const std::optional<double> mn = bound_of(host, c, "min"), mx = bound_of(host, c, "max");
    const std::string key = key_of(c);
    ImGui::SetCursorScreenPos(row.widget.Min);
    const bool disabled = !mn || !mx;
    ImGui::BeginDisabled(disabled);
    ImGui::InvisibleButton("###range", row.widget.GetSize());
    const bool active = ImGui::IsItemActive(), activated = ImGui::IsItemActivated();
    const bool released = ImGui::IsItemDeactivated();
    ImGui::EndDisabled();
    disabled_tooltip(disabled ? "The range has no bounds yet: its min or max reads a value that is not there." : "");
    ImDrawList* dl = ImGui::GetWindowDrawList();
    const ImRect& r = row.widget;
    dl->AddRectFilled(r.Min, r.Max, look.plate);
    dl->AddRect(r.Min, r.Max, look.rule_faint);
    if (disabled) {
        dl->AddText(ImVec2(r.Min.x + 6.0f, r.GetCenter().y - ImGui::GetTextLineHeight() * 0.5f), look.faint, "no bounds");
        return false;
    }
    const double lo_b = std::min(*mn, *mx), hi_b = std::max(*mn, *mx);
    json now = current(host, c);
    double lo = lo_b, hi = hi_b;
    if (now.is_array() && now.size() == 2 && now[0].is_number() && now[1].is_number()) {
        lo = std::clamp(now[0].get<double>(), lo_b, hi_b);
        hi = std::clamp(now[1].get<double>(), lo_b, hi_b);
    }
    const float grab = std::max(4.0f, std::round(4.0f * look.text_scale));
    // The numbers [lo, hi] stand at the right of the track, as a slider's value does.
    const std::string lo_text = number_label(lo_b), hi_text = number_label(hi_b);
    const std::string& longer = lo_text.size() > hi_text.size() ? lo_text : hi_text;
    const std::string widest = longer + " \xE2\x80\x93 " + longer;
    const float label_w = ImGui::CalcTextSize(widest.c_str()).x + 2.0f * std::round(6.0f * look.text_scale);
    const float x0 = r.Min.x + grab, x1 = std::max(x0 + 1.0f, r.Max.x - grab - std::min(label_w, r.GetWidth() * 0.45f));
    bool changed = false;
    if (active) {
        const float mx_pos = ImGui::GetIO().MousePos.x;
        const double at = lo_b + (hi_b - lo_b) * std::clamp((mx_pos - x0) / std::max(1.0f, x1 - x0), 0.0f, 1.0f);
        if (activated) {
            const float xl = track_x(lo, lo_b, hi_b, x0, x1), xh = track_x(hi, lo_b, hi_b, x0, x1);
            range_grips()[key] = mx_pos > xl + grab && mx_pos < xh - grab ? 2
                                 : std::fabs(mx_pos - xl) <= std::fabs(mx_pos - xh) ? 0
                                                                                    : 1;
            drag_starts().erase(key);
            range_grips()[key + "#at"] = 0;
        }
        const int grip = range_grips()[key];
        double nlo = lo, nhi = hi;
        if (grip == 0) nlo = std::min(at, hi);
        else if (grip == 1) nhi = std::max(at, lo);
        else {
            const double span = hi - lo;
            const double d = ImGui::GetIO().MouseDelta.x / std::max(1.0f, x1 - x0) * (hi_b - lo_b);
            nlo = std::clamp(lo + d, lo_b, hi_b - span);
            nhi = nlo + span;
        }
        if (c.options.step && *c.options.step > 0) {
            nlo = lo_b + std::round((nlo - lo_b) / *c.options.step) * *c.options.step;
            nhi = lo_b + std::round((nhi - lo_b) / *c.options.step) * *c.options.step;
        }
        if (std::fabs(nlo - lo) > 1e-12 || std::fabs(nhi - hi) > 1e-12) {
            changed = write(host, c, json::array({nlo, nhi}), false);
            now = current(host, c);
            if (now.is_array() && now.size() == 2) lo = now[0].get<double>(), hi = now[1].get<double>();
        }
    }
    if (released && drag_starts().count(key)) write(host, c, current(host, c), true);
    // The track, the span and the grabs.
    const float cy = r.GetCenter().y;
    const float th = std::max(2.0f, std::round(3.0f * look.text_scale));
    dl->AddRectFilled(ImVec2(x0, cy - th * 0.5f), ImVec2(x1, cy + th * 0.5f), look.rule_faint);
    const float xl = track_x(lo, lo_b, hi_b, x0, x1), xh = track_x(hi, lo_b, hi_b, x0, x1);
    dl->AddRectFilled(ImVec2(xl, cy - th), ImVec2(xh, cy + th), look.accent);
    for (float x : {xl, xh})
        dl->AddRectFilled(ImVec2(x - grab * 0.5f, r.Min.y + 3.0f), ImVec2(x + grab * 0.5f, r.Max.y - 3.0f),
                          active ? look.line : look.accent);
    const std::string text = number_label(lo) + " \xE2\x80\x93 " + number_label(hi);   // –
    const float right = r.Max.x - std::round(6.0f * look.text_scale);
    const std::string shown = fit_row_text(text, std::max(0.0f, right - (x1 + grab)));
    const ImVec2 ts = ImGui::CalcTextSize(shown.c_str());
    dl->PushClipRect(ImVec2(x1 + grab, r.Min.y), r.Max, true);
    dl->AddText(ImVec2(right - ts.x, cy - ts.y * 0.5f), look.text, shown.c_str());
    dl->PopClipRect();
    cut_text_tooltip(text, shown, ImRect(ImVec2(x1 + grab, r.Min.y), r.Max));
    return changed;
}

// A picker: a menu of its choices, the chosen one shown.
bool draw_picker(const blueprint::Control& c, const Row& row, BlueprintLiveHost& host) {
    const json now = current(host, c);
    std::string shown = now.is_null() ? std::string("\xE2\x80\x94") : now.is_string() ? now.get<std::string>() : now.dump();
    for (const auto& ch : c.options.choices)
        if (same_json(ch.value, now)) shown = choice_text(ch);
    ImGui::SetCursorScreenPos(row.widget.Min);
    ImGui::SetNextItemWidth(row.widget.GetWidth());
    bool changed = false;
    if (ImGui::BeginCombo("##picker", shown.c_str())) {
        for (std::size_t i = 0; i < c.options.choices.size(); ++i) {
            const blueprint::Choice& ch = c.options.choices[i];
            ImGui::PushID(static_cast<int>(i));
            const bool on = same_json(ch.value, now);
            if (ImGui::Selectable(choice_text(ch).c_str(), on) && !on) changed = write(host, c, ch.value, true);
            ImGui::PopID();
        }
        ImGui::EndCombo();
    }
    return changed;
}

struct TextEdit {
    std::string text;
    std::optional<std::string> submitted;
    std::string refusal;
    cb::RunControl* run = nullptr;
    cb::ValueStore* values = nullptr;
    std::string session;
    unsigned epoch = 0;
    bool retained = false;
};

using TextEdits = std::map<std::string, TextEdit>;

void destroy_text_edits(ImGuiContext*, ImGuiContextHook* hook) {
    IM_DELETE(static_cast<TextEdits*>(hook->UserData));
    hook->UserData = nullptr;
}

// The context hook owns its drafts. A static context owner can outlive
// function-static storage, so shutdown must not access a static registry.
TextEdits& text_edits() {
    ImGuiContext* context = ImGui::GetCurrentContext();
    for (const auto& hook : context->Hooks)
        if (hook.Type == ImGuiContextHookType_Shutdown && hook.Callback == destroy_text_edits)
            return *static_cast<TextEdits*>(hook.UserData);

    ImGuiContextHook hook;
    hook.Type = ImGuiContextHookType_Shutdown;
    hook.Callback = destroy_text_edits;
    hook.UserData = IM_NEW(TextEdits)();
    ImGui::AddContextHook(context, &hook);
    return *static_cast<TextEdits*>(hook.UserData);
}

// A text field: the person's edit applies on Return or when the field loses
// focus. Parameter edits over max_length are refused without truncation.
bool draw_text_field(const blueprint::Control& c, const Row& row, BlueprintLiveHost& host) {
    const std::string key = key_of(c);
    const auto target = blueprint::parse_control_target(c.bind);
    const bool script = target && target->kind == blueprint::ControlTarget::Kind::param;
    const cb::RunState state = script && host.run ? host.run->state() : cb::RunState{};
    const auto* param = script ? find_param(state, target->name) : nullptr;
    std::string why = script ? why_disabled(host, state) : std::string();
    if (script && why.empty() && (!param || param->type != "text")) why = "The script has no text parameter with this name.";
    const json now = param ? (param->pending.is_null() ? param->value : param->pending) : current(host, c);
    const std::size_t requested_limit = c.options.max_length
                                  ? static_cast<std::size_t>(std::max<std::int64_t>(*c.options.max_length, 0))
                                  : (script ? blueprint::limits::kParamTextBytes : blueprint::limits::kStateTextBytes);
    const std::size_t limit = script ? std::min(requested_limit, blueprint::limits::kParamTextBytes) : requested_limit;
    // Keep the full parameter draft. Fixed value and state buffers retain their limits.
    auto& edits = text_edits();
    auto it = edits.find(key);
    const std::string session = script && host.run ? host.run->control_session() : std::string();
    unsigned epoch = 0;
    if (it != edits.end() && script && (!state.attached || it->second.run != host.run ||
        it->second.values != host.values || it->second.session != session)) {
        epoch = it->second.epoch + 1;
        edits.erase(it);
        it = edits.end();
    }
    if (it == edits.end()) {
        std::string start = now.is_string() ? now.get<std::string>() : std::string();
        if (!script && start.size() > limit) {
            auto end = limit;
            while (end && (static_cast<unsigned char>(start[end]) & 0xc0) == 0x80) --end;
            start.resize(end);
        }
        if (!script) start.resize(limit + 1, '\0');
        it = edits.emplace(key, TextEdit{std::move(start), {}, {}, host.run, host.values, session, epoch}).first;
    }
    TextEdit& edit = it->second;
    if (script && !edit.retained) edit.text = now.is_string() ? now.get<std::string>() : std::string();
    if (script && host.run) {
        const auto error = host.run->param_error(target->name);
        if (!error.empty()) {
            edit.refusal = error;
            edit.submitted.reset();
        }
    }
    std::string& buf = edit.text;
    const bool invalid = script && buf.size() > limit;
    const std::string refusal = invalid ? "Text exceeds " + std::to_string(limit) + " bytes. The draft was retained."
                                        : edit.refusal;
    const float notice_width = !refusal.empty() ? std::min(row.widget.GetWidth() * 0.6f,
        ImGui::CalcTextSize(refusal.c_str()).x + ImGui::GetStyle().ItemSpacing.x) : 0.0f;
    ImGui::SetCursorScreenPos(row.widget.Min);
    ImGui::SetNextItemWidth(row.widget.GetWidth() - notice_width);
    const std::string hint = c.options.placeholder.value_or("");
    ImGui::PushID(static_cast<int>(edit.epoch));
    ImGui::BeginDisabled(!why.empty());
    auto resize = [](ImGuiInputTextCallbackData* data) {
        auto* text = static_cast<std::string*>(data->UserData);
        text->resize(static_cast<std::size_t>(data->BufTextLen));
        data->Buf = text->data();
        return 0;
    };
    const bool enter = script
        ? ImGui::InputTextWithHint("##text", hint.c_str(), buf.data(), buf.capacity() + 1,
            ImGuiInputTextFlags_EnterReturnsTrue | ImGuiInputTextFlags_CallbackResize, resize, &buf)
        : ImGui::InputTextWithHint("##text", hint.c_str(), buf.data(), buf.size(), ImGuiInputTextFlags_EnterReturnsTrue);
    if (script && buf.size() > limit && ImGui::IsItemHovered())
        ImGui::SetTooltip("Text accepts at most %zu UTF-8 bytes. The value was not sent.", limit);
    const bool done = enter || ImGui::IsItemDeactivatedAfterEdit();
    const bool editing = ImGui::IsItemActive();
    ImGui::EndDisabled();
    disabled_tooltip(why);
    bool changed = false;
    if (done && why.empty()) {
        const std::string value(buf.c_str());
        if (script) {
            if (value.size() <= limit && (value != now || !edit.refusal.empty()) && edit.submitted != value) {
                const cb::Error error = host.run->set_param(target->name, value);
                edit.refusal = error ? (error.message.empty() ? error.code : error.message) : std::string();
                if (!error) {
                    edit.submitted = value;
                    changed = true;
                    push_control_event(host, c, value);
                }
            }
        } else changed = write(host, c, value, true);
    }
    ImGui::PopID();
    if (!refusal.empty()) {
        const auto shown = fit_row_text(refusal, notice_width - ImGui::GetStyle().ItemSpacing.x);
        ImGui::GetWindowDrawList()->AddText(ImVec2(row.widget.Max.x - notice_width,
            row.widget.Min.y + ImGui::GetStyle().FramePadding.y), ImGui::GetColorU32(ImGuiCol_Text), shown.c_str());
        cut_text_tooltip(refusal, shown, ImRect(ImVec2(row.widget.Max.x - notice_width, row.widget.Min.y), row.widget.Max));
    }
    if (script) {
        edit.retained = editing || buf.size() > limit || !edit.refusal.empty() || buf != now;
        if (!edit.retained) edit.submitted.reset();
    } else if (!editing) edits.erase(key);
    return changed;
}

// A segmented group: one square button for each choice, the ones that are on
// in the accent colour. Without `multiple` a click chooses one; with it a
// click turns its choice on or off.
bool draw_segmented(const blueprint::Control& c, const Row& row, const BlueprintLook& look, BlueprintLiveHost& host) {
    const json now = current(host, c);
    const bool multiple = c.options.multiple && *c.options.multiple;
    const std::size_t n = c.options.choices.size();
    if (n == 0) return false;
    const float w = row.widget.GetWidth() / static_cast<float>(n);
    bool changed = false;
    ImDrawList* dl = ImGui::GetWindowDrawList();
    for (std::size_t i = 0; i < n; ++i) {
        const blueprint::Choice& ch = c.options.choices[i];
        bool on = false;
        if (multiple && now.is_array()) {
            for (const auto& v : now) on = on || same_json(v, ch.value);
        } else {
            on = same_json(now, ch.value);
        }
        const ImVec2 a(std::round(row.widget.Min.x + w * static_cast<float>(i)), row.widget.Min.y);
        const ImVec2 b(std::round(row.widget.Min.x + w * static_cast<float>(i + 1)), row.widget.Max.y);
        ImGui::SetCursorScreenPos(a);
        ImGui::PushID(static_cast<int>(i));
        const bool pressed = ImGui::InvisibleButton("###segment", ImVec2(std::max(1.0f, b.x - a.x), b.y - a.y));
        const bool hovered = ImGui::IsItemHovered();
        ImGui::PopID();
        // A label wider than its segment ends in an ellipsis, and a hover
        // shows it whole above the choice's shortcut.
        const std::string label = choice_text(ch);
        const std::string shown = fit_row_text(label, std::max(0.0f, b.x - a.x - 4.0f));
        if (hovered && ch.key) {
            std::string k = *ch.key;
            const bool shift = k.rfind("shift+", 0) == 0;
            if (shift) k = k.substr(6);
            for (char& ch2 : k) ch2 = static_cast<char>(std::toupper(static_cast<unsigned char>(ch2)));
            if (shown != label)
                ImGui::SetTooltip("%s\nShortcut: %s%s", label.c_str(), shift ? "Shift+" : "", k.c_str());
            else
                ImGui::SetTooltip("Shortcut: %s%s", shift ? "Shift+" : "", k.c_str());
        } else if (hovered && shown != label) {
            ImGui::SetTooltip("%s", label.c_str());
        }
        dl->AddRectFilled(a, b, on ? look.accent : hovered ? look.plate_hover : look.plate);
        dl->AddRect(a, b, look.rule_faint);
        const ImVec2 ts = ImGui::CalcTextSize(shown.c_str());
        dl->PushClipRect(a, b, true);
        dl->AddText(ImVec2(std::round((a.x + b.x - ts.x) * 0.5f), std::round((a.y + b.y - ts.y) * 0.5f)),
                    on ? look.ground : look.secondary, shown.c_str());
        dl->PopClipRect();
        if (!pressed) continue;
        if (!multiple) {
            if (!on) changed = write(host, c, ch.value, true) || changed;
            continue;
        }
        json list = json::array();
        for (const auto& other : c.options.choices) {
            bool keep = false;
            if (now.is_array())
                for (const auto& v : now) keep = keep || same_json(v, other.value);
            if (&other == &ch) keep = !on;
            if (keep) list.push_back(other.value);
        }
        changed = write(host, c, list, true) || changed;
    }
    return changed;
}

// A readout: its bound text, with each field read from its reference or, for
// a field that names a source, from the source's kept value at the cursor
// (blueprint_annotations.h). A format that does not parse shows as written, in the
// faint colour, with the reason as its tooltip.
void draw_readout(const blueprint::Control& c, const Row& row, const BlueprintLook& look, const BlueprintLiveHost& host) {
    ImDrawList* dl = ImGui::GetWindowDrawList();
    const float ty = row.widget.GetCenter().y - ImGui::GetTextLineHeight() * 0.5f;
    if (host.run && (c.bind == "param:output.status" || c.id == "trace_status")) {
        const json prog = host.run->progress_state();
        if (prog.is_object()) {
            const std::string st = prog.value("state", std::string());
            const std::string live = cb::format_progress_status(prog);
            if (!live.empty()) {
                const bool is_error = st == "error";
                const float r = std::max(3.0f, std::round(3.5f * look.text_scale));
                const float dx = row.widget.Min.x + r + 1.0f;
                const float dy = row.widget.GetCenter().y;
                dl->AddCircleFilled(ImVec2(dx, dy), r, is_error ? sternbild::col::status_error : look.accent);
                const float tx = row.widget.Min.x + r * 2.0f + std::round(7.0f * look.text_scale);
                const float avail = std::max(0.0f, row.widget.Max.x - tx);
                const std::string shown = fit_row_text(live, avail);
                ImGui::SetCursorScreenPos(row.widget.Min);
                ImGui::InvisibleButton("###readout", row.widget.GetSize());
                if (ImGui::IsItemHovered() && shown != live) ImGui::SetTooltip("%s", live.c_str());
                dl->PushClipRect(row.widget.Min, row.widget.Max, true);
                dl->AddText(ImVec2(tx, ty), is_error ? sternbild::col::error_text : look.text, shown.c_str());
                dl->PopClipRect();
                return;
            }
        }
    }
    if (!c.options.bound_text) {
        dl->AddText(ImVec2(row.widget.Min.x, ty), look.faint, "\xE2\x80\x94");
        return;
    }
    const blueprint::BoundText& bt = *c.options.bound_text;
    std::vector<std::string> names;
    for (const auto& [name, field] : bt.fields) names.push_back(name);
    const std::map<std::string, json> values = blueprint_bound_text_values(bt, host);
    caliper_builder::text::ParsedText parsed;
    const cb::Error e = caliper_builder::text::parse_bound_text(bt.format, names, &parsed);
    const std::string text = e ? bt.format : caliper_builder::text::format_bound_text(parsed, values);
    // A text wider than the row ends in an ellipsis, and a hover shows it whole.
    const std::string shown = fit_row_text(text, row.widget.GetWidth());
    ImGui::SetCursorScreenPos(row.widget.Min);
    ImGui::InvisibleButton("###readout", row.widget.GetSize());
    if (ImGui::IsItemHovered()) {
        if (e) ImGui::SetTooltip("%s", e.message.c_str());
        else if (shown != text) ImGui::SetTooltip("%s", text.c_str());
    }
    dl->PushClipRect(row.widget.Min, row.widget.Max, true);
    dl->AddText(ImVec2(row.widget.Min.x, ty), e ? look.faint : look.text, shown.c_str());
    dl->PopClipRect();
}

}  // namespace

std::string blueprint_button_label(const caliper_builder::blueprint::Control& control, const caliper_builder::RunState& state) {
    const blueprint::ControlTarget t = target_of(control.bind);
    if (t.kind == blueprint::ControlTarget::Kind::run_pause) return state.state != "paused" ? "Pause" : "Resume";
    std::string label = control.title.value_or(control.id);
    if (t.kind != blueprint::ControlTarget::Kind::action) return label;
    const cb::RunAction* a = state.attached ? find_action(state, t.name) : nullptr;
    if (a && (a->queued || a->running)) label += a->running ? "  \xC2\xB7 running" : "  \xC2\xB7 queued";   // ·
    return label;
}

float blueprint_control_height(const caliper_builder::blueprint::Control& control, const BlueprintLook& look) {
    (void)control;   // every kind takes one row
    return std::round(look.ui_size * look.text_scale * 2.0f);
}

bool draw_blueprint_control(const caliper_builder::blueprint::Control& control, const ImRect& rect, const BlueprintLook& look,
                       BlueprintLiveHost& host) {
    if (rect.GetWidth() <= 1.0f || rect.GetHeight() <= 1.0f) return false;
    const ImVec2 cursor = ImGui::GetCursorScreenPos();
    ImGui::PushID(control.id.c_str());
    bool changed = false;
    {
        Style style(look);
        const std::string title = control.title.value_or(control.id);
        const blueprint::ControlTarget t = target_of(control.bind);
        const bool button = control.kind == blueprint::ControlKind::button;
        if (control.kind == blueprint::ControlKind::slider) {
            changed = draw_slider_component(control, t, title, rect, look, host);
        } else {
            const Row row = row_of(rect, look, title, !button);
            if (!button) draw_title(row, title, look);
            if (button) {
                changed = draw_button(control, t, row, host);
            } else if (control.kind == blueprint::ControlKind::toggle) {
                changed = holds_value(t) ? draw_value_toggle(control, row, look, host) : draw_toggle(control, t, row, look, host);
            } else if (control.kind == blueprint::ControlKind::range) {
                changed = draw_range(control, row, look, host);
            } else if (control.kind == blueprint::ControlKind::picker) {
                changed = draw_picker(control, row, host);
            } else if (control.kind == blueprint::ControlKind::text) {
                changed = draw_text_field(control, row, host);
            } else if (control.kind == blueprint::ControlKind::segmented) {
                changed = draw_segmented(control, row, look, host);
            } else if (control.kind == blueprint::ControlKind::readout) {
                draw_readout(control, row, look, host);
            } else if (control.kind == blueprint::ControlKind::transport) {
                changed = draw_transport_control(control, row.widget, look, host);   // blueprint_transport.h
            } else {
                ImGui::GetWindowDrawList()->AddText(row.widget.Min, look.faint,
                                                    (std::string(blueprint::control_kind_name(control.kind)) +
                                                     " is not built yet")
                                                        .c_str());
            }
        }
    }
    ImGui::PopID();
    ImGui::SetCursorScreenPos(cursor);
    return changed;
}

void record_blueprint_pick(const std::string& panel, const caliper_builder::Event& pick, BlueprintLiveHost& host) {
    if (!host.values) return;
    // The pick's fields: the event's `fields` when the panel gave them, else
    // the keys of a live view's pick (entity, index, row_id, position).
    const json& f = pick.fields.contains("fields") && pick.fields["fields"].is_object() ? pick.fields["fields"] : pick.fields;
    cb::PickFields out;
    // A whole number of the pick, when it is a finite number of a magnitude
    // of at most 2^53 - 1, so that the rounding is exact and defined.
    auto integer = [&](const char* k) -> std::optional<std::int64_t> {
        const auto it = f.find(k);
        if (it == f.end() || !it->is_number()) return std::nullopt;
        const double d = it->get<double>();
        if (!std::isfinite(d) || std::fabs(d) > 9007199254740991.0) return std::nullopt;
        return static_cast<std::int64_t>(std::llround(d));
    };
    auto number = [&](const char* k) -> std::optional<double> {
        const auto it = f.find(k);
        return it != f.end() && it->is_number() ? std::optional<double>(it->get<double>()) : std::nullopt;
    };
    if (auto it = f.find("entity"); it != f.end() && it->is_string()) out.entity = it->get<std::string>();
    out.index = integer("index");
    out.row_id = integer("row_id");
    out.row = integer("row");
    out.column = integer("column");
    out.step = integer("step");
    out.value = number("value");
    if (auto x = number("x"), y = number("y"), z = number("z"); x && y && z) {
        out.position = std::array<double, 3>{*x, *y, *z};
    } else if (auto p = f.find("position"); p != f.end() && p->is_array() && p->size() == 3) {
        bool ok = true;
        for (const auto& v : *p) ok = ok && v.is_number();
        if (ok) out.position = std::array<double, 3>{(*p)[0].get<double>(), (*p)[1].get<double>(), (*p)[2].get<double>()};
    }
    if (auto a = pick.fields.find("annotation"); a != pick.fields.end() && a->is_string()) out.annotation = a->get<std::string>();
    // A program's pick (design/programmable-graphics.md, Picking): its id stands as the entity, so
    // that a select may name the program, and the item map's fields keep their names.
    if (auto pr = pick.fields.find("program"); pr != pick.fields.end() && pr->is_string()) {
        out.program = pr->get<std::string>();
        out.entity = *out.program;
        if (auto it = pick.fields.find("item"); it != pick.fields.end() && it->is_number_integer() &&
                                                 it->get<std::int64_t>() >= 0 && it->get<std::int64_t>() <= 0xffffffffll)
            out.item = static_cast<std::int64_t>(it->get<std::uint64_t>());
        if (auto st = pick.fields.find("step"); st != pick.fields.end() && st->is_number_integer())
            out.step = st->get<std::int64_t>();
        out.index.reset();
        if (auto ix = pick.fields.find("index"); ix != pick.fields.end() && ix->is_array() && ix->size() == 4) {
            std::array<std::int64_t, 4> t{-1, -1, -1, -1};
            for (std::size_t k = 0; k < 4; ++k)
                if ((*ix)[k].is_number_integer()) t[k] = (*ix)[k].get<std::int64_t>();
            out.tensor_index = t;
        }
        if (f.is_object())
            for (auto it = f.begin(); it != f.end() && out.program_fields.size() < 64; ++it)
                if (it.value().is_number() && std::isfinite(it.value().get<double>()))
                    out.program_fields.emplace_back(it.key(), it.value().get<double>());
    }
    // The pick event is in the ring already; the state write adds its own.
    host.values->record_pick(panel, out, cb::CommandOrigin::ui, host.events);
}

}  // namespace caliper_host
