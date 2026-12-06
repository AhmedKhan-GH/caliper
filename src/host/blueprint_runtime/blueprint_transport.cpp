// The time transport in the blueprint runtime (blueprint_transport.h,
// design/instrument-interface.md, Transport Control, Run Pause and Cursor).
// The control moves the cursor of the session's StepHistory and copies it
// into the value store, so that references to the state `cursor` and the
// panels that read kept steps follow it. A hold never pauses the run.
#include "blueprint_runtime/blueprint_transport.h"
#include "blueprint_runtime/component_kit.h"
#include "ui/sternbild_theme.h"

#include <caliper_builder/session/event.h>
#include <caliper_builder/session/history.h>
#include <caliper_builder/session/run_control.h>
#include <caliper_builder/session/values.h>

#include "implot.h"

#include <cmath>
#include <string>

namespace caliper_host {

namespace cb = caliper_builder;
namespace blueprint = caliper_builder::blueprint;

namespace {

// Records a move of the cursor by the person: the value store follows it,
// and a `cursor` event says how it changed (Cursor Events).
void moved(BlueprintLiveHost& host, const cb::CursorState& c, const char* change) {
    if (host.values) host.values->set_cursor(c);
    if (!host.events) return;
    cb::Event e;
    e.kind = cb::EventKind::cursor;
    e.origin = "ui";
    e.fields = {{"change", change},      {"step", c.step},       {"first", c.first},
                {"latest", c.latest},    {"playing", c.playing}, {"speed", c.speed}};
    host.events->push(std::move(e));
}

// The transport's actions, shared by the buttons and the keys.
enum class Act { back, play_hold, forward, first, live };

bool act(BlueprintLiveHost& host, Act a) {
    if (!host.history) return false;
    cb::StepHistorySource& h = *host.history;
    const cb::CursorState now = h.cursor();
    const bool kept = !h.kept_steps().empty();
    switch (a) {
        case Act::back:
        case Act::forward: {
            if (!kept) return false;
            moved(host, h.step_cursor(a == Act::back ? -1 : 1), "moved");
            return true;
        }
        case Act::play_hold: {
            cb::CursorState want = now;
            if (now.live || now.playing) {   // Hold: the view stays at its step
                want.live = false;
                want.playing = false;
                if (!kept) return false;
                moved(host, h.set_cursor(want), "held");
            } else {   // Play: toward the newest step
                want.playing = true;
                moved(host, h.set_cursor(want), "playing");
            }
            return true;
        }
        case Act::first: {
            if (!kept) return false;
            cb::CursorState want = now;
            want.live = false;
            want.playing = false;
            want.step = now.first;
            moved(host, h.set_cursor(want), "moved");
            return true;
        }
        case Act::live: {
            if (now.live) return false;
            cb::CursorState want = now;
            want.live = true;
            moved(host, h.set_cursor(want), "live");
            return true;
        }
    }
    return false;
}

const blueprint::Control* transport_of(const blueprint::Blueprint& s) {
    for (const blueprint::Control& c : s.controls)
        if (c.kind == blueprint::ControlKind::transport) return &c;
    return nullptr;
}

}  // namespace

bool draw_transport_control(const blueprint::Control& control, const ImRect& rect, const BlueprintLook& look,
                            BlueprintLiveHost& host, bool show_title) {
    if (rect.GetWidth() <= 1.0f || rect.GetHeight() <= 1.0f) return false;
    const LibraryUiComponent* comp = find_library_ui_component(control_component_name(blueprint::ControlKind::transport));
    if (!comp) return false;

    const ImVec2 cursor_pos = ImGui::GetCursorScreenPos();
    ImGui::PushID(control.id.c_str());
    const ImGuiID host_id = ImGui::GetID("##component_kit_host");
    caliper_ui::UiPanelHost* ui_host = acquire_component_host(host_id, *comp, "control:" + control.id);
    if (!ui_host) {
        ImGui::PopID();
        ImGui::SetCursorScreenPos(cursor_pos);
        return false;
    }

    const bool has_history = host.history != nullptr;
    const cb::CursorState c = has_history ? host.history->cursor() : cb::CursorState{};
    const bool has_kept = has_history && !host.history->kept_steps().empty();
    const bool run_paused = host.run && host.run->state().state == "paused";

    nlohmann::json props = nlohmann::json::object();
    props["id"] = control.id;
    props["title"] = control.title.value_or(control.id);
    props["show_title"] = show_title;
    props["has_history_host"] = has_history;
    props["has_kept"] = has_kept;
    props["live"] = c.live;
    props["playing"] = c.playing;
    props["step"] = c.step;
    props["latest"] = c.latest;
    props["speed"] = std::isfinite(c.speed) ? c.speed : 10.0;
    props["run_paused"] = run_paused;

    caliper_ui::UiFrameInput input;
    input.panel_id = control.id;
    input.width = rect.GetWidth();
    input.height = rect.GetHeight();
    input.flush_padding = true;
    input.control_chrome = true;
    input.props = std::move(props);
    input.cursor.has_history = has_kept;
    input.cursor.step = c.step;
    input.cursor.first = c.first;
    input.cursor.latest = c.latest;
    input.cursor.live = c.live;
    input.cursor.playing = c.playing;
    input.cursor.speed = c.speed;

    const caliper_ui::UiPanelDrawOutput out = ui_host->draw(rect.Min, rect.Max, input, component_ui_look(look));
    record_component_draw_output(host_id, out);
    ImGui::PopID();
    ImGui::SetCursorScreenPos(cursor_pos);
    if (!out.error.ok() || !host.history) return false;

    bool changed = false;
    for (const caliper_ui::UiCommandCall& cmd : out.commands) {
        if (!cmd.args.is_object()) continue;
        if (cmd.name == "transport.act") {
            const std::string op = cmd.args.value("op", std::string());
            if (op == "back") changed = act(host, Act::back) || changed;
            else if (op == "play_hold") changed = act(host, Act::play_hold) || changed;
            else if (op == "forward") changed = act(host, Act::forward) || changed;
            else if (op == "live") changed = act(host, Act::live) || changed;
        } else if (cmd.name == "transport.speed") {
            if (cmd.args.contains("speed") && cmd.args["speed"].is_number()) {
                const double speed = cmd.args["speed"].get<double>();
                if (std::isfinite(speed) && speed > 0.0) {
                    cb::CursorState want = host.history->cursor();
                    want.speed = speed;
                    host.history->set_cursor(want);
                    if (host.values) host.values->set_cursor(host.history->cursor());
                }
            }
        }
    }
    return changed;
}

bool handle_transport_keys(const blueprint::Blueprint& blueprint, BlueprintLiveHost& host) {
    const blueprint::Control* t = transport_of(blueprint);
    if (!t || !t->options.keys.value_or(true) || !host.history) return false;
    // A text field that holds the keyboard keeps its keys.
    if (ImGui::GetIO().WantTextInput) return false;
    bool changed = false;
    if (ImGui::IsKeyPressed(ImGuiKey_Space, false)) changed = act(host, Act::play_hold) || changed;
    if (ImGui::IsKeyPressed(ImGuiKey_LeftArrow, true)) changed = act(host, Act::back) || changed;
    if (ImGui::IsKeyPressed(ImGuiKey_RightArrow, true)) changed = act(host, Act::forward) || changed;
    if (ImGui::IsKeyPressed(ImGuiKey_Home, false)) changed = act(host, Act::first) || changed;
    if (ImGui::IsKeyPressed(ImGuiKey_End, false)) changed = act(host, Act::live) || changed;
    return changed;
}

void draw_cursor_line(const blueprint::Panel& panel, const BlueprintLiveHost& host) {
    if (panel.primitive != blueprint::Primitive::series || !host.history) return;
    const cb::CursorState c = host.history->cursor();
    if (c.live) return;
    const double x = static_cast<double>(c.step);
    const ImPlotRect limits = ImPlot::GetPlotLimits();
    if (x < limits.X.Min || x > limits.X.Max) return;
    ImDrawList* dl = ImPlot::GetPlotDrawList();
    const ImVec2 top = ImPlot::PlotToPixels(x, limits.Y.Max);
    const ImVec2 bottom = ImPlot::PlotToPixels(x, limits.Y.Min);
    const ImU32 color = ImGui::GetColorU32(sternbild::col::bronze);
    ImPlot::PushPlotClipRect();
    dl->AddLine(ImVec2(std::round(top.x) + 0.5f, top.y), ImVec2(std::round(bottom.x) + 0.5f, bottom.y), color, 1.5f);
    const std::string label = std::to_string(c.step);
    dl->AddText(ImVec2(std::round(top.x) + 4.0f, top.y + 2.0f), color, label.c_str());
    ImPlot::PopPlotClipRect();
}

void tick_transport(BlueprintLiveHost& host, double seconds) {
    if (!host.history) return;
    host.history->tick(seconds);
    if (host.values) host.values->set_cursor(host.history->cursor());
}

}  // namespace caliper_host
