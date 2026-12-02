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
//   transport  bound to cursor, it controls the time cursor.
// A widget bound to the script is disabled, with the reason as its tooltip,
// when no script is attached, when the connection takes no control or when
// the script has no such parameter or action.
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
    switch (c.kind) {
        case blueprint::ControlKind::slider: return bound_of(host, c, "min").value_or(0.0);
        case blueprint::ControlKind::button:
        case blueprint::ControlKind::transport: return nullptr;
    }
    return nullptr;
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
            } else if (control.kind == blueprint::ControlKind::transport) {
                changed = draw_transport_control(control, row.widget, look, host);   // blueprint_transport.h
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
