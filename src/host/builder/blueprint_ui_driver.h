#pragma once
// ============================================================================
// blueprint_ui_driver.h: a testing aid that plays a short script of mouse and key
// input into the app's blueprint page, and reads back named frames as PNG files,
// as live/live_ui_driver.h does for the live page. The input goes through
// ImGui's own event queue, exactly as the platform backend would feed a
// person's clicks and keys, so the page and the widget agent's inline surface
// run their real paths. The app plays a script given in CALIPER_TEST_BLUEPRINT_UI
// only when its window is hidden (--hidden), and writes the frames into the
// folder CALIPER_TEST_BLUEPRINT_UI_SHOTS; a normal run never enables it.
//
// The script is a list of steps separated by ';':
//   wait <frames>        nothing for that many frames
//   focus <panel>        a click in the middle of a shown panel, which focuses it
//   leave                the pointer leaves the window (no hover is left behind)
//   key <chord>          a press and release of a chord: cmd, shift and one
//                        key (a letter, a digit, enter, escape, backspace,
//                        tab, f2, f3, f4, f5, f6, up, down, comma, equals,
//                        minus), such as "cmd+k" (Ctrl+K off macOS) or
//                        "cmd+shift+equals" for Command plus
//   type <text>          the text as the keyboard's characters; "\n" is a
//                        line break
//   until <state> [<seconds>]
//                        wait until the inline surface's state is <state>
//                        (prompt, running, preview, applied, ...), for at
//                        most that many seconds of wall time when given (a
//                        real model's turn), else kPatience frames; a state
//                        that does not change by itself (failed, declined,
//                        handoff, conflict, unavailable) stops the script at
//                        once when it is not the one waited for, and the stop
//                        says "a state that does not change by itself", which
//                        a wait that ran out does not. The log line adds what
//                        the surface shows (BlueprintPage::widget_facts())
//   shot <name>          read the next frame back into <name>.png
//   shot-event <name>    use the read-back result to finish the capture
//   chat open|close      the side chat's toggle (chat_pane.h)
//   chat focus           puts the keyboard into the chat's input
//   chat until <state>   wait until the chat's state is <state> (ready,
//                        running, exited, ...) or "ollama" (Use Ollama offer)
//   chat use-ollama      accepts the side chat's Use Ollama offer
//   chat item <kind> [<command> [<status>]]
//                        wait until the conversation has such an item: a
//                        tool call of a command in a status ("tool
//                        catalog.describe in_progress"), an approval row
//                        ("approval panel.create waiting"), a stop word
//                        ("stop - DONE")
//   chat draft           wait until the chat's input holds a handoff's draft
//   chat note <text>|none
//                        wait until the chat's header shows that GPU note
//   chat local on|off    marks the chosen agent as running on a local model,
//                        or clears it, as the picker's Local model row does
//   chat picker          opens the agent picker
//   chat mode <mode>     wait until the chat's header shows Caliper's mode
//                        for its agent: ask, accept_edits, read_only, allow_all
//   chat allow-all on|off
//                        Allow all on, or off (to Ask), as its menu
//                        item and the banner's End do
//   chat undo <command>  the Undo of the newest APPLIED row of that command,
//                        as its button does, once it is the newest step
//   chat permissions allow|deny|manual
//                        answers each open agent permission card with its
//                        allow or deny option as it arrives (manual stops)
//   chat get [<path>]    reads the conversation through the command chat.get
//                        from the origin ui, page after page, as a second
//                        window does, and stops the script unless every item
//                        and the header equal the pane's own; with a path,
//                        writes what it read there as JSON
//   cards <n>            wait until the approval cards' strip shows at least n
//                        waiting cards at its full height (approval_cards.h);
//                        cards 0 fails at once if any card waits
//   click <item> [fx fy] a click on a named rectangle such as "page:home",
//                        "page:detach" on the live page, a control on the blueprint page
//                        (BlueprintPage::item_rect: "page:browser", "page:run-again") or of the
//                        builder pane (BuilderPane::item_rect:
//                        "source:table:metrics", "run:12" (a run of
//                        metrics in Sources), "runs:all" (its Show all),
//                        "primitive:series",
//                        "prop:title", "bar:save", ...),
//                        at the fractions fx, fy of it (0.5 0.5 by default); a
//                        negative fraction counts pixels from its right or
//                        bottom edge
//   item <name> present|absent
//                        present waits until the named rectangle is drawn;
//                        absent asserts immediately that it is not drawn
//   menu <item> [fx fy]  a right click there, such as "panel:loss", which
//                        opens the panel's menu ("menu:remove" is its Remove
//                        panel); the page's "remove:<panel>" is the × on a
//                        panel's strip, which a click works without hovering
//   drag <item> [fx fy] to <item> [fx fy] [then <item> [fx fy]] [right] [stale]
//        [steps <n>] [hold]
//                        a press on the first, a move in steps to the second,
//                        with `then` a move in as many steps on to the third,
//                        and a release there, or none with `hold`; with
//                        `right`, of the right button (a scene panel's pan)
//                        and released there always; with `stale`, as a window
//                        that got no cursor moves before the press: the
//                        pointer was last seen at the second item, and the
//                        press on the first comes through the platform's
//                        callback (set_platform_button); with `steps`, in n
//                        moves, one each frame, instead of 14 (a fraction
//                        above 1 is points from the item's left or top edge,
//                        so that a drag of n points moves one point a frame)
//   release [item fx fy] lets go of a held drag, optionally at a new point
//   pen ready            waits for a live Digit Canvas replay
//   pen live|finished|scrub|off
//                        labels a display interval for Metal readback
//   selection <path>     writes the page's selection as JSON to <path>
//                        (BlueprintPage::selection_json()), once there is one
//   wait-file <path>     wait until <path> exists (a file a test writes)
//   select <panel> <fx0> <fx1> [<fy0> <fy1>]
//                        a shift-drag across a shown panel from the fractions
//                        (fx0, fy0) to (fx1, fy1) of its rectangle (fy 0.5
//                        when not given): a range on a series panel, a
//                        rectangle of points on a points panel
//   drop <path> ...      files dropped on the window, through the app's drop
//                        callback's own function (a hidden window receives no
//                        real drop)
//   pane source <key>    wait until the builder lists that source and no
//                        import runs
//   pane focus <panel>   wait until the builder's focused panel is <panel>
//   page <name>          wait until the app shows that page (landing, blueprint,
//                        live, instrument)
//   tab <id>             wait for the selected project tab with this workspace ID
//   tab ready <id>       wait until there is a project tab of that workspace ID
//                        whose instrument loaded (READY or ACTIVE), so the tab
//                        opens (ProjectTabs::available)
//   tab marks <id> <marks>|none
//                        wait until there is a project tab of that workspace ID
//                        and it shows those marks ("Original", "unsaved", or
//                        both joined by " · ", ProjectTabs::marks), or none
//   tabs <id>,...|none   wait until the project tabs are exactly those
//                        workspace IDs, in their order, or none
//   hold <a> until <b>   wait until the page shows the item <b>, and fail on
//                        any frame before it that shows neither <a> nor <b>
//                        (a page that goes from one complete frame to the
//                        next, never through a blank one)
//   browser note <text>|none
//                        wait until the blueprint page's note about Open in
//                        browser (BlueprintPage::browser_note()) is that text, or
//                        none
//   browser back         the page comes back from the browser to the app: the
//                        app ends the browser session (set_browser_back())
//   dialog <title>       wait for the visible modal to take keyboard focus
//   command-line <text>|none
//                        wait until the landing's command line holds that
//                        text, or nothing
//   landing status <workspace id> <status text>   wait for the marks on a saved row
//   landing actions none|available   wait for the Inspector to hide or show the file actions
//   landing selected <instrument id>
//                        wait until the landing's selected row is the instrument
//                        with that manifest id
//   landing section <projects|demos|instruments|sessions>
//                        wait until the rail shows that section
//   landing recent <name>[:<STATUS>],...|none
//                        wait until Projects lists exactly those recent
//                        projects, by folder name with OPEN or NOT FOUND, in
//                        their order, or none
//   landing choose <folder>
//                        answers the folder request that waits (Open Project,
//                        New Project's Browse) with the folder, as the
//                        chooser's Open does (no chooser's own list is driven)
//   widget <label>       presses the inline surface's action of that label
//                        ("Setup", "Ask in chat", ...) once the surface offers it,
//                        through the surface's own act(), as its button does
//   settings open|close  the widget agent's settings (agent_settings.h)
//   settings preset <id> | model <name>
//                        chooses a preset, or sets the model, as a click on its
//                        button or Enter in its field does
//   settings list | probe
//                        lists the server's models, or probes the model, as
//                        List and Probe do
//   settings perm <chat|mcp> <mode>
//                        sets the mode of the side chat's agent or of mcp
//                        clients (ask, accept_edits, read_only, allow_all), as
//                        a click on its button in Permissions does
//   settings rules <n>   wait until Permissions lists n saved rules
//   settings revoke <agent> <command>
//                        Revoke of that saved rule, as its button does
//   settings until open | ollama | note <text>|none | state <text>|none | done [<seconds>]
//                        wait until the settings are open, detect a local
//                        Ollama server on first run, show that GPU note,
//                        or that plain state, or until no list or probe runs
//                        (for at most that many seconds of wall time when
//                        given); `done` logs the capabilities the settings show
//   settings use-ollama  accepts the first-run local Ollama offer in settings
//   setup until offered|done [<seconds>]
//                        wait until First-Launch Setup is offered, or until no
//                        setup probe/install runs (failing on feature_note)
//   setup skip cli|python
//                        skips and persists that First-Launch Setup step
//   setup install cli|python|feature <id>
//                        starts that setup or optional Python feature install
//   setup remove feature <id>
//                        starts removing that optional Python feature
//   setup dismiss        dismisses First-Launch Setup for this session
//   demo until done [<seconds>]
//                        wait until no demo or setup action runs (failing on demo_note)
//   demo request <id>    opens the inline license prompt for that external demo
//   demo accept|cancel   confirms or cancels the inline demo license prompt
//   demo install|update|remove <id>
//                        starts that external demo action
//   files <folder> <prefix> <count>
//                        wait until the folder holds that many files whose
//                        names begin with <prefix> (the API's agent files)
//   touch <path>         creates an empty file (a stub agent's gate)
//   append <path> <line> appends a line to a file (a test's approval decision)
//   patience event       waits for the target event without a step deadline
//   patience <seconds>   the steps after it wait for their target up to that
//                        many seconds instead of kPatience frames, such as a
//                        real agent's turn on a local model; 0 goes back to
//                        kPatience
//   save until           wait until "Save changes to <name>?" is open
//                        (save_prompt.h)
//   save save|dont-save|cancel
//                        wait until it is open, then answer it as a click on
//                        that button does
//   worker busy|idle     wait until the session's worker runs a command, or
//                        runs none (a long data.query from a test, say)
//   close                a request to close the window, as its close button
//                        and ⌘Q make, which asks first when the open blueprint
//                        has unsaved changes
//   quit                 close the app
// A step whose target is not there yet waits for it, up to kPatience frames
// (or the seconds of the last `patience`), then the script stops with an
// error.
//
// Header-only; frame thread. Call feed() once per frame BEFORE ImGui::NewFrame.
// ============================================================================
#include "builder/app_session.h"
#include "builder/chat_pane.h"
#include "builder/save_prompt.h"
#include "pages/landing_screen.h"
#include "builder/blueprint_page.h"
#include "export_service.h"

#include <imgui.h>
#include <imgui_internal.h>

#if CALIPER_WITH_BUILDER
#include "blueprint_runtime/blueprint_runtime.h"
#include "builder/agent_settings.h"
#include "builder/builder_pane.h"

#include <caliper_builder/session/session.h>
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <functional>
#include <map>
#include <optional>

#include <cfloat>
#include <cstdio>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace caliper_host {

class BlueprintUiDriver {
public:
    static constexpr int kPatience = 1800;   // frames a step waits (30 s at 60 Hz)
    static constexpr uint64_t kShotTicket = ~uint64_t(0) - 1;   // beside AppSession::kCaptureTicket

    BlueprintUiDriver(const std::string& script, std::string shots) : shots_(std::move(shots)) {
        std::stringstream all(script);
        std::string part;
        while (std::getline(all, part, ';')) {
            std::stringstream words(part);
            Step s;
            words >> s.verb;
            std::getline(words, s.arg);
            while (!s.arg.empty() && s.arg.front() == ' ') s.arg.erase(s.arg.begin());
            while (!s.arg.empty() && s.arg.back() == ' ') s.arg.pop_back();
            if (!s.verb.empty()) steps_.push_back(s);
        }
    }

    bool done() const { return at_ >= steps_.size() || !error_.empty(); }
    // Keep the driver alive until ImGui consumes the last release.
    bool released() const { return held_keys_.empty() && !click_.input_end; }
    bool quit() const { return quit_; }
    bool records_pen() const {
        return std::any_of(steps_.begin(), steps_.end(), [](const auto& step) { return step.verb == "pen"; });
    }
    const std::string& pen_phase() const { return pen_phase_; }
    const std::string& error() const { return error_; }
    std::vector<std::string> take_log() {
        std::vector<std::string> out;
        out.swap(log_);
        return out;
    }

    // A frame to read back, once: the caller arms a capture under
    // kShotTicket for the frame it draws next.
    bool take_shot_request() {
        const bool r = shot_requested_;
        shot_requested_ = false;
        return r;
    }

    // The read-back of the frame armed for the current `shot` step.
    void write_shot(uint32_t w, uint32_t h, const std::vector<uint8_t>& rgba) {
        if (at_ >= steps_.size() || (steps_[at_].verb != "shot" && steps_[at_].verb != "shot-event")) return;
        std::string why;
        const std::string file = (std::filesystem::path(shots_) / (steps_[at_].arg + ".png")).string();
        if (!export_write_png_atomic(file, rgba.data(), w, h, &why)) error_ = "cannot write " + file + ": " + why;
        else next("shot " + steps_[at_].arg + " (" + std::to_string(w) + "x" + std::to_string(h) + ", " + facts_ + ")");
    }
    void shot_failed(const std::string& why) { error_ = "shot failed: " + why; }

    enum class MnistLaunch { initial, again };
    bool take_mnist_launch_click(MnistLaunch action) {
        if (!mnist_click_ || mnist_click_->action != action || !mnist_click_->release_event ||
            !ImGui::GetIO().MouseReleased[ImGuiMouseButton_Left]) return false;
        const auto& trail = ImGui::GetCurrentContext()->InputEventsTrail;
        for (int i = trail.Size - 1; i >= 0; --i) {
            const auto& event = trail[i];
            if (event.Type != ImGuiInputEventType_MouseButton || event.MouseButton.Button != ImGuiMouseButton_Left)
                continue;
            if (event.EventId != *mnist_click_->release_event || event.MouseButton.Down) return false;
            mnist_click_.reset();
            return true;
        }
        return false;
    }
    void mnist_launch_refused() {
        if (!done()) error_ = "MNIST launch refused";
    }

    // The page the app shows ("landing", "blueprint", "live"), and the function
    // a dropped file reaches; the app sets both before each feed().
    void set_page(std::string page) { page_ = std::move(page); }
    // Called after feed, before the page draws. The next feed reads that draw.
    void clear_page_items() {
        page_items_.clear();
        draw_page_ = page_;
    }
    void remember_page_item(const std::string& name, ImRect rect = {ImGui::GetItemRectMin(), ImGui::GetItemRectMax()}) {
        if (rect.GetWidth() <= 0.0f || rect.GetHeight() <= 0.0f) return;
        draw_page_ = page_;
        auto& item = page_items_[name];
        item = {rect};
        // An instrument supplies only a rectangle. A popup can draw once just to measure its contents.
        if (page_ != "live" || ImGui::GetCurrentWindowRead()->Hidden) return;
        const auto& g = *ImGui::GetCurrentContext();
        item.id = ImGui::GetItemID();
        item.hovered = g.HoveredId == item.id && ImGui::IsItemHovered(ImGuiHoveredFlags_NoNavOverride);
        // ButtonBehavior clears the active ID, then sets this flag only if the release fired.
        // Read it here, before another item can take the active ID or the page can change.
        item.fired = g.HoveredId == item.id && ImGui::IsMouseReleased(0, item.id) &&
                     ImGui::IsItemDeactivated() && g.ActiveIdHasBeenPressedBefore;
        if (click_.live_id == item.id && input_consumed(g, click_.input_end, 0, true))
            click_.registration = live_capture(item.id, item.hovered);
    }
    // The landing's command line, for the `command-line` step; the app sets it.
    void set_command_line(std::string text) { command_line_ = std::move(text); }
    // The landing's selected row (its manifest id, "" for none), for the
    // `landing` steps; the app sets it.
    void set_landing(const LandingScreen& landing, std::string selected) {
        landing_ = &landing;
        landing_selected_ = std::move(selected);
    }
    void set_drop(std::function<void(std::vector<std::string>)> drop) { drop_ = std::move(drop); }
    // The landing's folder dialog's OK (LandingScreen::choose_folder), for
    // `landing choose`; the app sets it.
    void set_choose_folder(std::function<bool(const std::string&)> choose) { choose_folder_ = std::move(choose); }
    // A press or a release as the platform delivers it, through the app's GLFW callbacks, with
    // (x, y) as the pointer's place, for the `stale` drags; the app sets it.
    void set_platform_button(std::function<void(int, bool, float, float)> f) { platform_button_ = std::move(f); }
    // The waiting cards the approval strip shows (ApprovalTray::shown_waiting()), for `cards`.
    void set_cards(std::function<int()> cards) { cards_ = std::move(cards); }
    // "Save changes to <name>?" for the `save` steps, and the window's close
    // request for `close`; the app sets both.
    void set_save_prompt(SavePrompt* prompt) { save_prompt_ = prompt; }
    void set_close(std::function<void()> close) { close_ = std::move(close); }
    // The page's return from the browser to the app, for `browser back`; the app sets it.
    void set_browser_back(std::function<void()> back) { browser_back_ = std::move(back); }
#if CALIPER_WITH_BUILDER
    // The widget agent's settings, for the `settings` steps; the app sets them.
    void set_agent_settings(AgentSettings* settings) { settings_ = settings; }
#endif

    void feed(BlueprintPage& page, AppSession& app, ChatPane* chat = nullptr) {
        if (done() && released()) return;
        auto& g = *ImGui::GetCurrentContext();
        ImGuiIO& io = g.IO;
        // Even a failed capture owns its release. Do not revisit the worker
        // or advance the script until ImGui consumes both edges.
        if (click_.input_end) {
            if (input_pending(click_.input_end)) return;
            const bool down = mouse_down_ || right_down_;
            if (error_.empty()) check_click(page, down);
            if (!down) {
                click_.input_end = 0;
                if (error_.empty()) {
                    const auto& step = steps_[at_];
                    if (step.verb == "menu") next("opened the menu of " + click_.name);
                    else if (step.verb == "focus") next("clicked panel " + step.arg);
                    else next("clicked " + click_.name);
                }
                return;
            }
            // ImGui drops mouse input while a native dialog suspends events.
            // Keep the press until input resumes or focus loss clears it.
            if (io.MouseDown[click_.button] && !io.AppAcceptingEvents) {
                if (error_.empty()) error_ = "click " + click_.name + ": ImGui rejected the release";
                return;
            }
        }
        const ImU32 before_release = g.InputEventsNextEventId;
        for (ImGuiKey k : held_keys_) io.AddKeyEvent(k, false);
        held_keys_.clear();
        if (mouse_down_) {
            const auto& ctx = *ImGui::GetCurrentContext();
            const auto event = ctx.InputEventsNextEventId;
            io.AddMouseButtonEvent(0, false);
            // ImGui can queue the release for a later frame. Claim it only where the native action consumes it.
            if (mnist_click_ && !mnist_click_->release_event) {
                if (ctx.InputEventsNextEventId != event) mnist_click_->release_event = event;
                else mnist_click_.reset();
            }
            mouse_down_ = false;
        }
        if (right_down_) {
            io.AddMouseButtonEvent(1, false);
            right_down_ = false;
        }
        if (click_.input_end) return record_edge(before_release, false);
        if (done()) return;
        if (chat && !chat_permission_policy_.empty()) {
            const std::string answered = chat->answer_permission(chat_permission_policy_);
            if (!answered.empty()) log_.push_back("chat permission " + chat_permission_policy_ + " " + answered);
        }
        // After a step of input, frames for the page to act on it and draw
        // its new rectangles, so the next step aims at where things are now.
        if (settle_ > 0) {
            --settle_;
            return;
        }
        const Step& s = steps_[at_];
        ++frames_;
        if (s.verb == "widget") {
            if (!page.widget_action(s.arg)) return patience("the surface offers no " + s.arg);
            next("pressed " + s.arg);
            return;
        }
        if (s.verb == "settings") {
#if CALIPER_WITH_BUILDER
            if (!settings_) return void(error_ = "settings: the app has no widget agent settings");
            std::stringstream words(s.arg);
            std::string what, which, rest;
            words >> what >> which;
            std::getline(words, rest);
            while (!rest.empty() && rest.front() == ' ') rest.erase(rest.begin());
            const std::string want = rest == "none" ? std::string() : rest;
            auto shown = [](const std::string& t) { return t.empty() ? std::string("none") : t; };
            if (what == "open" || what == "close") {
                settings_->set_open(what == "open");
                next("settings " + what);
            } else if (what == "preset" && !which.empty()) {
                settings_->choose_preset(which);
                next("settings preset " + which);
            } else if (what == "model" && !which.empty()) {
                settings_->set_model(which);
                next("settings model " + which);
            } else if (what == "list" || what == "probe") {
                if (settings_->busy()) return patience("a list or a probe runs");
                if (what == "list") settings_->list_models();
                else settings_->probe(true);
                next("settings " + what);
            } else if (what == "until" && which == "done") {
                if (!started_) started_ = std::chrono::steady_clock::now();
                // A few frames without a list or a probe running, so the
                // settings have taken the last answer (AgentSettings::frame()).
                idle_frames_ = settings_->busy() ? 0 : idle_frames_ + 1;
                if (idle_frames_ < 3) return patience_for(rest, "a list or a probe runs");
                next("the settings are done: " + settings_facts());
            } else if (what == "until" && which == "open") {
                if (!settings_->is_open()) return patience("the settings are closed");
                next("the settings are open");
            } else if (what == "until" && which == "ollama") {
                if (!settings_->has_ollama_offer()) return patience("no local Ollama offer yet");
                next("the settings detected local Ollama");
            } else if (what == "use-ollama") {
                if (!settings_->has_ollama_offer()) return patience("no local Ollama offer yet");
                settings_->accept_ollama_offer();
                next("settings use-ollama");
            } else if (what == "until" && which == "note") {
                if (settings_->gpu_note() != want) return patience("the settings' note is " + shown(settings_->gpu_note()));
                next("the settings' note is " + shown(want));
            } else if (what == "until" && which == "state") {
                if (settings_->state() != want) return patience("the settings' state is " + shown(settings_->state()));
                next("the settings' state is " + shown(want));
            } else if (what == "perm" && (which == "chat" || which == "mcp") && !rest.empty()) {
                if (!settings_->has_permissions()) return patience("the settings have no Permissions yet");
                settings_->set_permission_mode(which, rest);
                if (settings_->permission_mode(which) != rest)
                    return void(error_ = "settings perm: the mode of " + which + " is " + settings_->permission_mode(which));
                next("settings perm " + which + " " + rest);
            } else if (what == "rules" && !which.empty()) {
                const size_t n = settings_->saved_rules().size();
                if (std::to_string(n) != which) return patience("the settings list " + std::to_string(n) + " saved rules");
                next("the settings list " + which + " saved rules");
            } else if (what == "revoke" && !which.empty() && !rest.empty()) {
                const auto rules = settings_->saved_rules();
                if (std::find(rules.begin(), rules.end(), std::make_pair(which, rest)) == rules.end())
                    return patience("no saved rule " + which + " " + rest);
                settings_->revoke_rule(which, rest);
                next("settings revoke " + which + " " + rest);
            } else {
                error_ = "settings takes open, close, preset, model, list, probe, perm, rules, revoke or until "
                         "open|note|state|done";
            }
#else
            error_ = "settings: the builder is not in this build";
#endif
            return;
        }
        if (s.verb == "setup") {
#if CALIPER_WITH_BUILDER
            if (!settings_) return void(error_ = "setup: the app has no widget agent settings");
            std::stringstream words(s.arg);
            std::string what, which, rest;
            words >> what >> which;
            std::getline(words, rest);
            while (!rest.empty() && rest.front() == ' ') rest.erase(rest.begin());
            if (what == "until" && which == "offered") {
                if (!started_) started_ = std::chrono::steady_clock::now();
                if (!settings_->has_first_launch_offer())
                    return patience_for(rest, "first-launch setup is not offered");
                next("first-launch setup offered");
            } else if (what == "until" && which == "done") {
                if (!started_) started_ = std::chrono::steady_clock::now();
                idle_frames_ = settings_->features_busy() ? 0 : idle_frames_ + 1;
                if (idle_frames_ < 3) return patience_for(rest, "setup is still running");
                if (!settings_->feature_note().empty())
                    return void(error_ = "setup failed: " + settings_->feature_note());
                next("setup done");
            } else if (what == "skip" && which == "cli") {
                settings_->skip_cli_setup();
                next("setup skip cli");
            } else if (what == "skip" && which == "python") {
                settings_->skip_python_setup();
                next("setup skip python");
            } else if (what == "install" && which == "cli") {
                if (!settings_->install_cli())
                    error_ = "setup install cli refused: " + settings_->feature_note();
                else
                    next("setup install cli");
            } else if (what == "install" && which == "python") {
                if (!settings_->install_runtime())
                    error_ = "setup install python refused: " + settings_->feature_note();
                else
                    next("setup install python");
            } else if (what == "install" && which == "feature" && !rest.empty()) {
                if (!settings_->install_feature(rest))
                    error_ = "setup install feature " + rest + " refused: " + settings_->feature_note();
                else
                    next("setup install feature " + rest);
            } else if (what == "remove" && which == "feature" && !rest.empty()) {
                if (!settings_->remove_feature(rest))
                    error_ = "setup remove feature " + rest + " refused: " + settings_->feature_note();
                else
                    next("setup remove feature " + rest);
            } else if (what == "dismiss") {
                settings_->dismiss_first_launch();
                next("setup dismiss");
            } else {
                error_ = "setup takes until offered|done, skip cli|python, install cli|python|feature <id>, "
                         "remove feature <id>, or dismiss";
            }
#else
            error_ = "setup: the builder is not in this build";
#endif
            return;
        }
        if (s.verb == "demo") {
#if CALIPER_WITH_BUILDER
            if (!settings_) return void(error_ = "demo: the app has no widget agent settings");
            std::stringstream words(s.arg);
            std::string what, which, rest;
            words >> what >> which;
            std::getline(words, rest);
            while (!rest.empty() && rest.front() == ' ') rest.erase(rest.begin());
            if (what == "until" && which == "done") {
                if (!started_) started_ = std::chrono::steady_clock::now();
                idle_frames_ = (settings_->demos_busy() || settings_->features_busy()) ? 0 : idle_frames_ + 1;
                if (idle_frames_ < 3) return patience_for(rest, "demo action is still running");
                if (!settings_->demo_note().empty())
                    return void(error_ = "demo failed: " + settings_->demo_note());
                next("demo done");
            } else if (what == "request" && !which.empty()) {
                if (!settings_->request_install_demo(which))
                    error_ = "demo request " + which + " refused: " + settings_->demo_note();
                else
                    next("demo request " + which);
            } else if (what == "accept") {
                if (!settings_->confirm_install_demo())
                    error_ = "demo accept refused: " + settings_->demo_note();
                else
                    next("demo accept");
            } else if (what == "cancel") {
                settings_->cancel_demo_license();
                next("demo cancel");
            } else if (what == "install" && !which.empty()) {
                if (!settings_->install_demo(which))
                    error_ = "demo install " + which + " refused: " + settings_->demo_note();
                else
                    next("demo install " + which);
            } else if (what == "update" && !which.empty()) {
                if (!settings_->update_demo(which))
                    error_ = "demo update " + which + " refused: " + settings_->demo_note();
                else
                    next("demo update " + which);
            } else if (what == "remove" && !which.empty()) {
                if (!settings_->remove_demo(which))
                    error_ = "demo remove " + which + " refused: " + settings_->demo_note();
                else
                    next("demo remove " + which);
            } else {
                error_ = "demo takes until done, request <id>, accept, cancel, or install|update|remove <id>";
            }
#else
            error_ = "demo: the builder is not in this build";
#endif
            return;
        }
        if (s.verb == "click" || s.verb == "menu" || s.verb == "focus") {
            std::stringstream words(s.arg);
            std::string name;
            float fx = 0.5f, fy = 0.5f;
            words >> name >> fx >> fy;
            if (s.verb == "focus") name = "panel:" + s.arg;
            // Only Live Detach must cancel the request during the locked scan.
            const bool busy = s.verb == "click" && page_ == "live" && name == "page:detach" && at_ &&
                              steps_[at_ - 1].verb == "worker" && steps_[at_ - 1].arg == "busy";
            if (app.worker_busy() != busy) {
                if (!waiting_for_worker_) log_.push_back(busy ? "waiting for a busy worker" : "waiting for an idle worker");
                waiting_for_worker_ = true;
                return;
            }
            if (page_ != draw_page_ && !click_hovered_) return;
            float x = 0, y = 0;
            ImRect rect;
            const bool found = item_point(page, name, fx, fy, &x, &y, &rect);
            if (found && !rect.Contains({x, y})) return void(error_ = "click " + name + ": point outside target");
            if (!click_hovered_) {
                if (!found) return patience("no builder item " + name);
                click_.name = name;
                click_.page = page_;
                click_.point = {x, y};
                click_.button = s.verb == "menu" ? 1 : 0;
                if (page_ == "live" && s.verb == "click") {
                    const auto& item = page_items_.at(name);
                    if (!item.id) return;  // Hidden popup measurement.
                    click_.live_id = item.id;
                }
                // Landing rows have their own move below.
                if (page_ != "landing" || click_.button) {
                    io.AddMousePosEvent(x, y);
                    click_.move_end = g.InputEventsNextEventId;
                    click_hovered_ = true;
                    return;
                }
            } else {
                if (input_pending(click_.move_end)) return;
                if (!found || page_ != click_.page || x != click_.point.x || y != click_.point.y ||
                    io.MousePos.x != x || io.MousePos.y != y || !g.HoveredWindow || g.HoveredIdIsDisabled)
                    return void(error_ = "click " + name + ": disabled or wrong target");
#if CALIPER_WITH_BUILDER
                if (page_ == "blueprint" && name.rfind("tab:", 0) == 0 &&
                    (!save_prompt_ || save_prompt_->instruments.tabs.hovered_item() != name))
                    return void(error_ = "click " + name + ": disabled or wrong tab");
#endif
                click_.window = g.HoveredWindow->ID;
                click_.hover_id = g.HoveredId;
            }
            const ImU32 before_press = g.InputEventsNextEventId;
            if (click_.button) {
                io.AddMousePosEvent(x, y);
                io.AddMouseButtonEvent(1, true);
                right_down_ = true;
                return record_edge(before_press, true);
            }
            if (click_.live_id)
                return click_live_button(name, {x, y});
            const bool reentry = page_ == "instrument" && !ImGui::IsMousePosValid(&io.MousePos);
            io.AddMousePosEvent(x, y);
            // Landing rows and instrument controls reentering from outside need
            // the pointer move before the press, as the platform delivers it.
            if ((page_ == "landing" || reentry) && !click_hovered_) {
                click_hovered_ = true;
                click_.move_end = g.InputEventsNextEventId;
                return;
            }
            const auto& ctx = *ImGui::GetCurrentContext();
            const auto event = ctx.InputEventsNextEventId;
            io.AddMouseButtonEvent(0, true);
            mnist_click_.reset();
            if (ctx.InputEventsNextEventId != event) {
                if (page_ == "landing" && name == "demo-launch:mnist") mnist_click_ = MnistClick{MnistLaunch::initial};
                if (page_ == "blueprint" && name == "page:run-again") mnist_click_ = MnistClick{MnistLaunch::again};
            }
            mouse_down_ = true;
            return record_edge(before_press, true);
        }
        if (s.verb == "item") {
            std::stringstream words(s.arg);
            std::string name, state;
            words >> name >> state;
            if (name.empty() || (state != "present" && state != "absent"))
                return void(error_ = "item takes <name> present|absent");
            float x = 0, y = 0;
            const bool shown = item_point(page, name, 0.5f, 0.5f, &x, &y);
            if (state == "absent") {
                if (shown) return void(error_ = "item " + name + " absent: the item is present");
                return next("item " + name + " is absent");
            }
            if (!shown) return patience("item " + name + " is absent");
            next("item " + name + " is present");
            return;
        }
        if (s.verb == "drag") {
            // drag <a> [fx fy] to <b> [fx fy] [then <c> [fx fy]] [right] [stale] [steps <n>] [hold]
            std::stringstream words(s.arg);
            std::vector<std::string> w;
            bool right = false, stale = false, held = false;
            int steps = 14;
            for (std::string t; words >> t;) {
                if (t == "right") right = true;
                else if (t == "stale") stale = true;
                else if (t == "hold") held = true;
                else if (t == "steps") {
                    if (!(words >> steps) || steps < 1) return void(error_ = "drag steps needs a count of 1 or more");
                } else w.push_back(t);
            }
            if (stale && !platform_button_) return void(error_ = "drag stale: the app gave no platform press");
            const int button = right ? 1 : 0;
            // The points: an item and its fractions, before "to", between "to" and "then", after "then".
            size_t to = 0;
            while (to < w.size() && w[to] != "to") ++to;
            size_t then = to;
            while (then < w.size() && w[then] != "then") ++then;
            if (to == 0 || to + 1 >= then || (then < w.size() && then + 1 >= w.size()))
                return void(error_ = "drag needs <item> to <item> [then <item>]");
            auto fraction = [&](size_t item, size_t end, int k) {
                return end - item >= 3 ? (float)std::atof(w[item + 1 + size_t(k)].c_str()) : 0.5f;
            };
            const size_t b = to + 1, c = then + 1;
            const bool legs2 = then < w.size();
            const bool hold = held && !right;
            const int legs = legs2 ? 2 : 1;
            if (drag_frame_ == 0) {
                if (!item_point(page, w[0], fraction(0, to, 0), fraction(0, to, 1), &drag_a_[0], &drag_a_[1]) ||
                    !item_point(page, w[b], fraction(b, then, 0), fraction(b, then, 1), &drag_b_[0], &drag_b_[1]) ||
                    (legs2 && !item_point(page, w[c], fraction(c, w.size(), 0), fraction(c, w.size(), 1), &drag_c_[0],
                                          &drag_c_[1])))
                    return patience("no builder item " + w[0] + " or " + w[b] + (legs2 ? " or " + w[c] : ""));
                if (stale) {   // the pointer last seen at the far end; the press at the first item
                    io.AddMousePosEvent(drag_b_[0], drag_b_[1]);
                    drag_frame_ = -1;
                    return;
                }
                io.AddMousePosEvent(drag_a_[0], drag_a_[1]);
                io.AddMouseButtonEvent(button, true);
                drag_frame_ = 1;
            } else if (drag_frame_ == -1) {
                platform_button_(button, true, drag_a_[0], drag_a_[1]);
                drag_frame_ = 1;
            } else if (drag_frame_ <= steps * legs) {
                const bool second = drag_frame_ > steps;   // the leg from the second point to the third
                const float* from = second ? drag_b_ : drag_a_;
                const float* to_pt = second ? drag_c_ : drag_b_;
                const float t = (float)(drag_frame_ - (second ? steps : 0)) / (float)steps;
                io.AddMousePosEvent(std::round(from[0] + (to_pt[0] - from[0]) * t),
                                    std::round(from[1] + (to_pt[1] - from[1]) * t));
                ++drag_frame_;
            } else if (drag_frame_ == steps * legs + 1) {
                ++drag_frame_;   // one more frame at the target, so the drop's zone is read there
            } else {
                if (!hold) io.AddMouseButtonEvent(button, false);
                next(std::string(hold ? "dragged and held " : right ? "dragged with the right button " : "dragged ") +
                     w[0] + " to " + w[b] + (legs2 ? " then " + w[c] : ""));
            }
            return;
        }
        if (s.verb == "select") {
            std::stringstream words(s.arg);
            std::string panel;
            float fx0 = 0.3f, fx1 = 0.6f, fy0 = 0.5f, fy1 = 0.5f;
            words >> panel >> fx0 >> fx1;
            if (!(words >> fy0 >> fy1)) fy0 = fy1 = 0.5f;
            constexpr int kSteps = 12;
            if (drag_frame_ == 0) {
                float r[4];
                if (!page.panel_rect(panel, r)) return patience("panel " + panel + " is not shown");
                drag_a_[0] = std::round(r[0] + r[2] * fx0);
                drag_a_[1] = std::round(r[1] + r[3] * fy0);
                drag_b_[0] = std::round(r[0] + r[2] * fx1);
                drag_b_[1] = std::round(r[1] + r[3] * fy1);
                io.AddKeyEvent(ImGuiMod_Shift, true);
                io.AddMousePosEvent(drag_a_[0], drag_a_[1]);
                drag_frame_ = 1;
            } else if (drag_frame_ == 1) {
                io.AddMouseButtonEvent(0, true);
                drag_frame_ = 2;
            } else if (drag_frame_ < kSteps + 2) {
                const float t = (float)(drag_frame_ - 1) / (float)kSteps;
                io.AddMousePosEvent(std::round(drag_a_[0] + (drag_b_[0] - drag_a_[0]) * t),
                                    std::round(drag_a_[1] + (drag_b_[1] - drag_a_[1]) * t));
                ++drag_frame_;
            } else if (drag_frame_ == kSteps + 2) {
                io.AddMouseButtonEvent(0, false);
                ++drag_frame_;
            } else {
                io.AddKeyEvent(ImGuiMod_Shift, false);
                next("selected on " + panel);
            }
            return;
        }
        if (s.verb == "selection") {
            const std::string sel = page.selection_json();
            if (sel.empty()) return patience("no selection");
            std::ofstream(s.arg) << sel << "\n";
            next("wrote the selection to " + std::filesystem::path(s.arg).filename().string());
            return;
        }
        if (s.verb == "files") {
            std::stringstream words(s.arg);
            std::string folder, prefix;
            int want = -1;
            words >> folder >> prefix >> want;
            if (folder.empty() || prefix.empty() || want < 0) return void(error_ = "files takes <folder> <prefix> <count>");
            int n = 0;
            std::error_code ec;
            for (std::filesystem::directory_iterator it(folder, ec), end; !ec && it != end; it.increment(ec))
                if (it->path().filename().string().rfind(prefix, 0) == 0) ++n;
            const std::string what = std::to_string(n) + (n == 1 ? " file " : " files ") + prefix + "*";
            if (n != want) return patience(what);
            next(what);
            return;
        }
        if (s.verb == "wait-file") {
            std::error_code ec;
            if (!std::filesystem::exists(s.arg, ec)) return patience("no file " + s.arg);
            next("found " + std::filesystem::path(s.arg).filename().string());
            return;
        }
        if (s.verb == "pen") {
            if (s.arg == "ready") {
#if CALIPER_WITH_BUILDER
                const auto* runtime = page.stroke_runtime();
                if (runtime && runtime->stroke_frame("draw_pad")) {
                    const auto pad = runtime->ui_panel_output("draw_pad");
                    if (pad && std::any_of(pad->widgets.begin(), pad->widgets.end(), [](const auto& widget) {
                            return widget.kind == "canvas" && widget.label == "digit_pad";
                        })) return next("pen ready");
                }
                return patience("no live pad canvas");
#else
                return void(error_ = "pen needs the builder");
#endif
            }
            if (s.arg == "off") pen_phase_.clear();
            else if (s.arg == "live" || s.arg == "finished" || s.arg == "scrub") {
                // The renderer arms the copy before the next input batch.
                // Keep one frame of the pad before the script can press it.
                if (pen_phase_ != s.arg) {
                    pen_phase_ = s.arg;
                    return;
                }
            } else return void(error_ = "pen takes ready, live, finished, scrub or off");
            return next("pen " + s.arg);
        }
        if (s.verb == "release") {
            if (!s.arg.empty()) {
                std::stringstream words(s.arg);
                std::string name;
                float fx, fy, x, y;
                if (!(words >> name >> fx >> fy)) return void(error_ = "release takes an item and two fractions");
                if (!item_point(page, name, fx, fy, &x, &y)) return patience("no builder item " + name);
                io.AddMousePosEvent(x, y);
            }
            io.AddMouseButtonEvent(0, false);
            next("released");
            return;
        }
        if (s.verb == "drop") {
            if (!drop_) return void(error_ = "drop: the app gave no drop function");
            std::stringstream words(s.arg);
            std::vector<std::string> paths;
            for (std::string p; words >> p;) paths.push_back(p);
            drop_(paths);
            next("dropped " + std::to_string(paths.size()) + " files");
            return;
        }
        if (s.verb == "tab" && s.arg.rfind("ready ", 0) == 0) {
            const std::string id = s.arg.substr(6);
#if CALIPER_WITH_BUILDER
            const bool ready = save_prompt_ && save_prompt_->instruments.tabs.available(id);
#else
            const bool ready = false;
#endif
            if (page_ != "blueprint" || !ready) return patience("the tab " + id + " does not open yet");
            next("the tab " + id + " opens");
            return;
        }
        if (s.verb == "tab" && s.arg.rfind("marks ", 0) == 0) {
            std::stringstream words(s.arg.substr(6));
            std::string id, want;
            words >> id;
            std::getline(words >> std::ws, want);
            if (want == "none") want.clear();
#if CALIPER_WITH_BUILDER
            const bool has = save_prompt_ && save_prompt_->instruments.tabs.has(id);
            const std::string now = has ? save_prompt_->instruments.tabs.marks(id) : std::string();
#else
            const bool has = false;
            const std::string now;
#endif
            if (!has) return patience("there is no tab " + id);
            if (page_ != "blueprint" || now != want)
                return patience("the tab " + id + " shows " + (now.empty() ? std::string("no marks") : now));
            next("the tab " + id + " shows " + (want.empty() ? std::string("no marks") : want));
            return;
        }
        if (s.verb == "hold") {
            std::stringstream words(s.arg);
            std::string held, until, target;
            words >> held >> until >> target;
            if (until != "until" || target.empty()) return void(error_ = "hold takes <item> until <item>");
            float x = 0, y = 0;
            if (item_point(page, target, 0.5f, 0.5f, &x, &y)) {
                next("held " + held + " until " + target);
                return;
            }
            if (!item_point(page, held, 0.5f, 0.5f, &x, &y))
                return void(error_ = "hold: a frame showed neither " + held + " nor " + target);
            return patience("the page holds " + held);
        }
        if (s.verb == "tabs") {
#if CALIPER_WITH_BUILDER
            const std::string now = save_prompt_ ? save_prompt_->instruments.tabs.ids() : std::string();
#else
            const std::string now;
#endif
            const std::string want = s.arg == "none" ? std::string() : s.arg;
            if (page_ != "blueprint" || now != want)
                return patience("the project tabs are " + (now.empty() ? std::string("none") : now));
            next("the project tabs are " + s.arg);
            return;
        }
        if (s.verb == "tab") {
            float rect[4];
            if (page_ != "blueprint" || !page.item_rect("selected-tab:" + s.arg, rect))
                return patience("the selected project tab is not " + s.arg);
            next("selected project tab " + s.arg);
            return;
        }
        if (s.verb == "page") {
            if (page_ != s.arg) return patience("the app shows " + page_ + ", not " + s.arg);
            next("page " + s.arg);
            return;
        }
        if (s.verb == "browser") {
            std::stringstream words(s.arg);
            std::string what, rest;
            words >> what;
            std::getline(words, rest);
            while (!rest.empty() && rest.front() == ' ') rest.erase(rest.begin());
            if (what == "back") {
                if (!browser_back_) return void(error_ = "browser back: the app gave no return from the browser");
                browser_back_();
                next("the page came back from the browser");
                return;
            }
            if (what != "note") return void(error_ = "browser takes note <text>|none, or back");
            const std::string want = rest == "none" ? std::string() : rest;
            const std::string now = page.browser_note();
            if (now != want) return patience("the browser note is " + (now.empty() ? std::string("none") : "\"" + now + "\""));
            next("the browser note is " + (want.empty() ? std::string("none") : "\"" + want + "\""));
            return;
        }
        if (s.verb == "dialog") {
            const ImGuiWindow* modal = ImGui::GetTopMostPopupModal();
            if (!modal || modal->Hidden || s.arg != modal->Name || ImGui::GetCurrentContext()->NavWindow != modal)
                return patience("waiting for " + s.arg);
            next("dialog " + s.arg);
            return;
        }
        if (s.verb == "command-line") {
            const std::string want = s.arg == "none" ? std::string() : s.arg;
            if (command_line_ != want)
                return patience("the command line holds " + (command_line_.empty() ? std::string("nothing") : "\"" + command_line_ + "\""));
            next("the command line holds " + (want.empty() ? std::string("nothing") : "\"" + want + "\""));
            return;
        }
        if (s.verb == "landing") {
            std::stringstream words(s.arg);
            std::string what, want;
            words >> what >> want;
            auto shown = [](const std::string& t) { return t.empty() ? std::string("none") : t; };
            if (what == "selected") {
                if (landing_selected_ != want) return patience("the landing's selection is " + shown(landing_selected_));
                next("the landing's selection is " + want);
            } else if (what == "status") {
                std::string expected;
                std::getline(words >> std::ws, expected);
                const auto status = landing_ ? landing_->row_status_text(want) : "";
                if (page_ != "landing" || status != expected)
                    return patience(want + " shows " + shown(status));
                next(want + " shows " + status);
            } else if (what == "actions") {
                float rect[4];
                const bool visible = landing_ && landing_->item_rect("instrument-actions", rect);
                if (page_ != "landing" || visible != (want == "available")) return patience("waiting for landing actions " + want);
                next("landing actions " + want);
            } else if (what == "section") {
                static const char* const names[] = {"projects", "demos", "instruments", "sessions"};
                const std::string now = landing_ ? names[(int)landing_->section()] : "";
                if (page_ != "landing" || now != want) return patience("the landing shows " + shown(now));
                next("the landing shows " + want);
            } else if (what == "recent") {
                std::string rest = want;
                std::string more;
                std::getline(words, more);
                rest += more;
                const std::string listed = landing_ ? landing_->recent_rows() : "";
                if (page_ != "landing" || shown(listed) != rest) return patience("Projects lists recent " + shown(listed));
                next("Projects lists recent " + rest);
            } else if (what == "choose") {
                std::string folder = want;
                std::string more;
                std::getline(words, more);
                folder += more;
                if (!choose_folder_) return void(error_ = "landing choose: the app gave no folder request");
                if (page_ != "landing" || !choose_folder_(folder)) return patience("no folder request waits");
                next("chose " + folder);
            } else {
                error_ = "landing takes selected, actions, status, section, recent or choose";
            }
            return;
        }
        if (s.verb == "pane") {
#if CALIPER_WITH_BUILDER
            std::stringstream words(s.arg);
            std::string what, arg;
            words >> what >> arg;
            BuilderPane* b = page.builder();
            if (!b) return patience("no builder pane");
            if (what == "source") {
                if (b->importing() || !b->find_source(arg)) return patience("the builder does not list " + arg);
                next("the builder lists " + arg);
            } else if (what == "focus") {
                if (b->focused_panel() != arg)
                    return patience("the builder's focus is " + b->focused_panel() + " (" + b->error().code + " " +
                                    b->error().message + ")");
                next("the builder's focus is " + arg);
            } else {
                error_ = "unknown pane step " + what;
            }
#else
            error_ = "pane: the builder is not in this build";
#endif
            return;
        }
        if (s.verb == "wait") {
            if (frames_ >= std::atoi(s.arg.c_str())) next("waited " + s.arg + " frames");
        } else if (s.verb == "leave") {
            io.AddMousePosEvent(-FLT_MAX, -FLT_MAX);
            next("left the window");
        } else if (s.verb == "key") {
            press(s.arg);
            if (error_.empty()) next("pressed " + s.arg);
        } else if (s.verb == "type") {
            std::string text;
            for (size_t i = 0; i < s.arg.size(); ++i) {
                if (s.arg[i] == '\\' && i + 1 < s.arg.size() && s.arg[i + 1] == 'n') {
                    text += '\n';
                    ++i;
                } else {
                    text += s.arg[i];
                }
            }
            io.AddInputCharactersUTF8(text.c_str());
            next("typed " + s.arg);
        } else if (s.verb == "until") {
            std::stringstream words(s.arg);
            std::string want, seconds;
            words >> want >> seconds;
            if (!started_) started_ = std::chrono::steady_clock::now();
            const std::string now = page.widget_state();
            const std::string facts = page.widget_facts();
            if (now != want) {
                const std::string why = "the surface is " + now + ", not " + want + (facts.empty() ? "" : " (" + facts + ")");
                // A state that does not change by itself ends the wait.
                if (now == "failed" || now == "declined" || now == "handoff" || now == "conflict" ||
                    now == "unavailable")
                    return void(error_ = "until " + s.arg + ": the surface is " + now + ", not " + want +
                                         ", a state that does not change by itself" +
                                         (facts.empty() ? "" : " (" + facts + ")"));
                return patience_for(seconds, why);
            }
            next("the surface is " + want + (facts.empty() ? "" : " (" + facts + ")"));
        } else if (s.verb == "shot" || s.verb == "shot-event") {
            if (!armed_) {
                facts_ = "surface " + page.widget_state() + ", focus " +
                         (page.focused_panel().empty() ? std::string("none") : page.focused_panel()) + ", undo " +
                         // The undo count reads the command registry, which a command on the
                         // session's worker holds: while it runs the fact says "busy", so the
                         // shot never waits on the worker and shows the frame a person sees.
                         (app.worker_busy() ? std::string("busy") : std::to_string(undo_steps(app))) +
                         (chat ? ", chat " + chat->state() : std::string());
#if CALIPER_WITH_BUILDER
                if (settings_) facts_ += std::string(", settings ") + (settings_->is_open() ? "open" : "closed");
#endif
                shot_requested_ = true;
                armed_ = true;
            } else if (s.verb == "shot" && patience_s_ >= 0.0 && frames_ > kPatience) {
                error_ = "shot " + s.arg + ": no frame was read back";
            }
        } else if (s.verb == "chat") {
            if (!chat) return void(error_ = "chat: the app has no side chat");
            std::stringstream words(s.arg);
            std::string what, a, b, c;
            words >> what >> a >> b >> c;
            if (what == "open" || what == "close") {
                chat->set_open(what == "open");
                next("chat " + what);
            } else if (what == "focus") {
                if (chat->state() == "none") return patience("the chat is not made yet");
                chat->focus_input();
                next("chat focus");
            } else if (what == "until") {
                if (a == "ollama") {
                    if (!chat->has_ollama_offer()) return patience("the chat has no Ollama offer yet");
                    next("the chat offers Ollama");
                } else {
                    if (chat->state() != a) return patience("the chat is " + chat->state() + ", not " + a);
                    next("the chat is " + a);
                }
            } else if (what == "use-ollama") {
                if (!chat->has_ollama_offer()) return patience("the chat has no Ollama offer yet");
                if (!chat->use_ollama()) return void(error_ = "chat use-ollama: failed");
                next("chat use-ollama");
            } else if (what == "draft") {
                if (chat->draft_chips() == 0) return patience("the chat has no draft");
                next("chat draft of " + std::to_string(chat->draft_chips()) + " blocks");
            } else if (what == "local" && (a == "on" || a == "off")) {
                if (chat->state() == "none") return patience("the chat is not made yet");
                if (!chat->set_local_model(a == "on")) return void(error_ = "chat local: the chat has no agent");
                next("chat local " + a);
            } else if (what == "picker") {
                if (chat->state() == "none") return patience("the chat is not made yet");
                chat->open_picker();
                next("chat picker");
            } else if (what == "note") {
                std::string want = s.arg.substr(std::min(s.arg.size(), std::string("note ").size()));
                if (want == "none") want.clear();
                const std::string shown = chat->note().empty() ? std::string("none") : chat->note();
                if (chat->note() != want) return patience("the chat's note is " + shown);
                next("the chat's note is " + shown);
            } else if (what == "mode" && !a.empty()) {
                const std::string word = a == "ask"            ? "Ask"
                                         : a == "accept_edits" ? "Accept edits"
                                         : a == "read_only"    ? "Read only"
                                         : a == "allow_all"    ? "Allow all"
                                                               : a;
                if (chat->permission_mode() != word) return patience("the chat's mode is " + chat->permission_mode());
                next("the chat's mode is " + word);
            } else if (what == "allow-all" && (a == "on" || a == "off")) {
                if (chat->state() == "none") return patience("the chat is not made yet");
                chat->set_allow_all(a == "on");
                next("chat allow-all " + a);
            } else if (what == "undo" && !a.empty()) {
                if (!chat->undo_applied(a)) return patience("no APPLIED " + a + " to undo");
                next("chat undo " + a);
            } else if (what == "permissions" && (a == "allow" || a == "deny" || a == "manual")) {
                chat_permission_policy_ = a == "manual" ? std::string() : a;
                next("chat permissions " + a);
            } else if (what == "item") {
                const std::string cmd = b == "-" ? std::string() : b;
                if (!chat->has_item(a, cmd, c)) return patience("no chat item " + s.arg);
                next("chat " + s.arg);
            } else if (what == "get") {
#if CALIPER_WITH_BUILDER
                if (chat->state() == "none") return patience("the chat is not made yet");
                // The registry is the worker's while a long command runs on it.
                if (app.worker_busy() || !app.session()) return patience("the session is busy or not open");
                chat_get(*app.session(), *chat, a);
#else
                error_ = "chat get: the builder is not in this build";
#endif
            } else {
                error_ = "unknown chat step " + what;
            }
        } else if (s.verb == "touch" || s.verb == "append") {
            std::stringstream words(s.arg);
            std::string file, line;
            words >> file;
            std::getline(words, line);
            while (!line.empty() && line.front() == ' ') line.erase(line.begin());
            std::ofstream out(file, std::ios::app);
            if (s.verb == "append") out << line << "\n";
            if (!out) return void(error_ = s.verb + ": cannot write " + file);
            next(s.verb + " " + std::filesystem::path(file).filename().string());
        } else if (s.verb == "cards") {
            if (!cards_) return void(error_ = "cards: the app gave no approval cards");
            const int want = std::atoi(s.arg.c_str());
            if (want < 0 || (want == 0 && s.arg != "0")) return void(error_ = "cards takes a number of cards from 0");
            const int shown = cards_();
            // cards 0 asserts that none waits now, as a run that the app starts by itself raises no card.
            if (want == 0) {
                if (shown > 0) return void(error_ = "cards 0: the approval strip shows " + std::to_string(shown) + " waiting cards");
                return next("the approval strip shows no waiting card");
            }
            if (shown < want) return patience("the approval strip shows " + std::to_string(shown) + " waiting cards");
            next("the approval strip shows " + std::to_string(shown) + (shown == 1 ? " waiting card" : " waiting cards"));
        } else if (s.verb == "patience") {
            if (s.arg == "event") {
                patience_s_ = -1;
                return next("patience event");
            }
            char* end = nullptr;
            const double seconds = std::strtod(s.arg.c_str(), &end);
            if (s.arg.empty() || !end || *end != '\0' || !(seconds >= 0.0) || seconds > 86400.0)
                return void(error_ = "patience takes a number of seconds from 0 to 86400");
            patience_s_ = seconds;
            next(seconds > 0.0 ? "patience " + s.arg + " s" : "patience " + std::to_string(kPatience) + " frames");
        } else if (s.verb == "save") {
            if (!save_prompt_) return void(error_ = "save: the app gave no save prompt");
            if (!save_prompt_->is_open()) return patience("no Save changes question is open");
            if (s.arg == "until") {
                next("Save changes to " + save_prompt_->name() + "? is open");
            } else if (save_prompt_->answer(s.arg)) {
                next("answered " + s.arg);
            } else {
                error_ = "save takes until, save, dont-save or cancel";
            }
        } else if (s.verb == "worker") {
            if (s.arg != "busy" && s.arg != "idle") return void(error_ = "worker takes busy or idle");
            if (app.worker_busy() != (s.arg == "busy")) return patience("the worker is not " + s.arg);
            next("the worker is " + s.arg);
        } else if (s.verb == "close") {
            if (!close_) return void(error_ = "close: the app gave no close request");
            close_();
            next("asked to close the window");
        } else if (s.verb == "quit") {
            quit_ = true;
            next("quit");
        } else {
            error_ = "unknown step " + s.verb;
        }
    }

private:
    struct Step {
        std::string verb, arg;
    };

#if CALIPER_WITH_BUILDER
    // The `chat get` step: chat.get from the origin ui until no page is left,
    // each item kept by its serial (a reset page starts again), then compared
    // with the pane's items and header in this same frame, where nothing can
    // change them between the pages.
    void chat_get(caliper_builder::Session& session, ChatPane& pane, const std::string& path) {
        const SideChat* sc = chat_pane_chat(pane);
        if (!sc) return void(error_ = "chat get: the chat is not made");
        std::map<std::uint64_t, nlohmann::json> read;
        nlohmann::json header;
        std::uint64_t since = 0, stamp = 0;
        for (size_t page = 0;; ++page) {
            if (page > sc->items().size()) return void(error_ = "chat get: the pages do not end");
            caliper_builder::CommandInvocation inv;
            inv.name = "chat.get";
            inv.args = {{"since", since}};
            inv.origin = caliper_builder::CommandOrigin::ui;
            const caliper_builder::CommandResult r = session.invoke(std::move(inv));
            if (!r.ok) return void(error_ = "chat get: " + r.error.code + ": " + r.error.message);
            if (r.result.value("reset", false)) {
                if (page > 0) return void(error_ = "chat get: a later page was a reset");
                read.clear();
            }
            for (const nlohmann::json& it : r.result["items"]) read[it["serial"].get<std::uint64_t>()] = it;
            header = r.result["header"];
            stamp = r.result["stamp"].get<std::uint64_t>();
            if (!r.result.value("more", false)) break;
            since = r.result["items"].back()["stamp"].get<std::uint64_t>();
        }
        const std::vector<ChatItem>& items = sc->items();
        if (read.size() != items.size())
            return void(error_ = "chat get: read " + std::to_string(read.size()) + " items, the pane has " +
                                 std::to_string(items.size()));
        for (const ChatItem& it : items) {
            const auto got = read.find(it.serial);
            if (got == read.end() || got->second != chat_item_to_json(it))
                return void(error_ = "chat get: item " + std::to_string(it.serial) + " differs from the pane's");
        }
        if (header != chat_header_to_json(sc->header())) return void(error_ = "chat get: the header differs from the pane's");
        if (stamp != sc->stamp()) return void(error_ = "chat get: the stamp differs from the pane's");
        if (!path.empty()) {
            nlohmann::json out = {{"header", header}, {"stamp", stamp}, {"items", nlohmann::json::array()}};
            for (auto& kv : read) out["items"].push_back(std::move(kv.second));
            std::ofstream(path, std::ios::binary | std::ios::trunc) << out.dump(2) << "\n";
        }
        next("chat get: " + std::to_string(items.size()) + " items and the header equal the pane's, stamp " +
             std::to_string(stamp) + ", state " + header.value("state", std::string()));
    }
#endif

    void next(const std::string& what) {
        const std::string& verb = steps_[at_].verb;
        if (verb == "key" || verb == "type" || verb == "drag" || verb == "release" ||
            verb == "drop" || verb == "select")
            settle_ = kSettle;
        log_.push_back(what);
        ++at_;
        frames_ = 0;
        idle_frames_ = 0;
        started_.reset();
        armed_ = false;
        waiting_for_worker_ = false;
        click_hovered_ = false;
        click_ = {};
        drag_frame_ = 0;
        step_start_ = std::chrono::steady_clock::now();
    }

    // The step's error once it has waited its patience, with how long it
    // waited in frames and in seconds, so that a log says which limit stopped it.
    void patience(const std::string& why) {
        if (patience_s_ < 0) return;
        const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - step_start_).count();
        const bool over = patience_s_ > 0.0 ? seconds > patience_s_ : frames_ > kPatience;
        if (!over) return;
        char spent[64];
        std::snprintf(spent, sizeof spent, " (after %d frames, %.1f s)", frames_, seconds);
        error_ = steps_[at_].verb + " " + steps_[at_].arg + ": " + why + spent;
    }

    // As patience(), for at most `seconds` of wall time since the step began
    // when it is a number, else kPatience frames.
    void patience_for(const std::string& seconds, const std::string& why) {
        const double limit = seconds.empty() ? 0.0 : std::atof(seconds.c_str());
        if (limit <= 0.0) return patience(why);
        const double spent = std::chrono::duration<double>(std::chrono::steady_clock::now() - *started_).count();
        if (spent > limit) error_ = steps_[at_].verb + " " + steps_[at_].arg + ": " + why;
    }

#if CALIPER_WITH_BUILDER
    // The capabilities and the state the settings show, for the log.
    std::string settings_facts() const {
        const AgentCapabilities c = settings_->capabilities();
        auto yes_no = [](const std::optional<bool>& v) { return !v ? std::string("unknown") : *v ? "yes" : "no"; };
        const AgentProbeAnswer& a = settings_->probe_answer();
        std::string out = "tools " + yes_no(c.tools) + " (" + c.tools_source + "), vision " + yes_no(c.vision) + " (" +
                          c.vision_source + "), context " + (c.context ? std::to_string(*c.context) : "unknown") +
                          " (" + c.context_source + "), " + std::to_string(settings_->model_choices().size()) +
                          " models, state " + (settings_->state().empty() ? std::string("none") : settings_->state());
        if (!a.failure.empty()) out += ", failure " + a.failure;
        for (const auto& p : a.problems) out += ", " + p;
        return out;
    }
#endif

    // A chord of "cmd", "shift" and one key, joined by '+'.
    void press(const std::string& chord) {
        ImGuiIO& io = ImGui::GetIO();
        std::vector<ImGuiKey> keys;
        std::stringstream parts(chord);
        for (std::string p; std::getline(parts, p, '+');) {
            if (p == "cmd") {
                // ImGui swaps Cmd and Ctrl at the event level on macOS
                // (ConfigMacOSXBehaviors): Super there becomes its Ctrl, the
                // chord the page reads as ⌘.
                keys.push_back(io.ConfigMacOSXBehaviors ? ImGuiMod_Super : ImGuiMod_Ctrl);
            } else if (p == "shift") {
                keys.push_back(ImGuiMod_Shift);
            } else if (p == "escape") {
                keys.push_back(ImGuiKey_Escape);
            } else if (p == "enter") {
                keys.push_back(ImGuiKey_Enter);
            } else if (p == "backspace") {
                keys.push_back(ImGuiKey_Backspace);
            } else if (p == "tab") {
                keys.push_back(ImGuiKey_Tab);
            } else if (p == "f2") {
                keys.push_back(ImGuiKey_F2);
            } else if (p == "f3") {
                keys.push_back(ImGuiKey_F3);
            } else if (p == "f4") {
                keys.push_back(ImGuiKey_F4);
            } else if (p == "f5") {
                keys.push_back(ImGuiKey_F5);
            } else if (p == "f6") {
                keys.push_back(ImGuiKey_F6);
            } else if (p == "up") {
                keys.push_back(ImGuiKey_UpArrow);
            } else if (p == "down") {
                keys.push_back(ImGuiKey_DownArrow);
            } else if (p == "comma") {
                keys.push_back(ImGuiKey_Comma);
            } else if (p == "equals") {
                keys.push_back(ImGuiKey_Equal);
            } else if (p == "minus") {
                keys.push_back(ImGuiKey_Minus);
            } else if (p.size() == 1 && p[0] >= 'a' && p[0] <= 'z') {
                keys.push_back((ImGuiKey)(ImGuiKey_A + (p[0] - 'a')));
            } else if (p.size() == 1 && p[0] >= '0' && p[0] <= '9') {
                keys.push_back((ImGuiKey)(ImGuiKey_0 + (p[0] - '0')));
            } else {
                error_ = "unknown key " + chord;
                return;
            }
        }
        for (ImGuiKey k : keys) io.AddKeyEvent(k, true);
        // Released in reverse order, the key before its modifiers.
        held_keys_.assign(keys.rbegin(), keys.rend());
    }

    struct PageItem {
        ImRect rect;
        ImGuiID id = 0;
        bool hovered = false, fired = false;
    };
    struct LiveCapture {
        ImGuiID target = 0, active = 0, owner = 0;
        ImGuiInputSource source = ImGuiInputSource_None;
        int button = -1;
        bool hovered = false, valid = false;
        ImVec2 pointer, press;
    };
    struct Click {
        std::string name, page;
        ImVec2 point;
        int button = 0;
        ImGuiID live_id = 0, window = 0, hover_id = 0, release_id = 0;
        ImU32 move_end = 0, input_end = 0;
        LiveCapture registration;
    };

    LiveCapture live_capture(ImGuiID target, bool hovered) const {
        const auto& g = *ImGui::GetCurrentContext();
        return {target,
                g.ActiveId,
                ImGui::GetKeyOwner(ImGuiKey_MouseLeft),
                g.ActiveIdSource,
                g.ActiveIdMouseButton,
                hovered,
                true,
                g.IO.MousePos,
                g.IO.MouseClickedPos[0]};
    }

    static bool captured(const LiveCapture& capture) {
        return capture.active == capture.target && capture.owner == capture.target &&
               capture.source == ImGuiInputSource_Mouse && capture.button == 0;
    }

    static std::string capture_values(const char* stage, const LiveCapture& capture) {
        return std::string(stage) + " target=" + std::to_string(capture.target) +
               " active=" + std::to_string(capture.active) + " owner=" + std::to_string(capture.owner) +
               " source=" + std::to_string(capture.source) + " button=" + std::to_string(capture.button) +
               " hovered=" + std::to_string(capture.hovered) + " pointer=" + std::to_string(capture.pointer.x) +
               "," + std::to_string(capture.pointer.y) + " press=" + std::to_string(capture.press.x) +
               "," + std::to_string(capture.press.y);
    }

    void log_capture_failure(const LiveCapture& check, bool same) {
        const char* outcome = !click_.registration.valid ? "no registration" :
                              captured(click_.registration) ? "lost capture" : "no capture";
        log_.push_back("click " + click_.name + " capture diagnostic: " + outcome + "; " +
                       capture_values("registration", click_.registration) + "; " +
                       capture_values("check", check) + " same=" + std::to_string(same));
    }

    static bool input_consumed(const ImGuiContext& g, ImU32 end, int button, bool down) {
        return std::any_of(g.InputEventsTrail.begin(), g.InputEventsTrail.end(), [&](const auto& e) {
            return e.EventId + 1 == end && e.Type == ImGuiInputEventType_MouseButton &&
                   e.MouseButton.Button == button && e.MouseButton.Down == down;
        });
    }

    static bool input_pending(ImU32 end) {
        for (const auto& event : ImGui::GetCurrentContext()->InputEventsQueue)
            if (event.EventId < end) return true;
        return false;
    }

    void click_live_button(const std::string& name, ImVec2 point) {
        auto& g = *ImGui::GetCurrentContext();
        const auto& item = page_items_.at(name);
        if (item.id != click_.live_id || !item.hovered)
            return void(error_ = "click " + name + ": the move did not hover the button");
        // A queued move can replace the position from the hover draw.
        g.IO.AddMousePosEvent(point.x, point.y);
        const ImU32 before = g.InputEventsNextEventId;
        g.IO.AddMouseButtonEvent(0, true);
        mouse_down_ = true;
        record_edge(before, true);
    }

    void record_edge(ImU32 before, bool down) {
        const auto& g = *ImGui::GetCurrentContext();
        if (g.InputEventsNextEventId != before && !g.InputEventsQueue.empty() &&
            g.InputEventsQueue.back().Type == ImGuiInputEventType_MouseButton) {
            click_.input_end = g.InputEventsNextEventId;
            return;
        }
        if (error_.empty()) error_ = "click " + click_.name + ": ImGui rejected the " + (down ? "press" : "release");
        // AddMouseButtonEvent filters duplicates. Drain an existing release
        // without crediting it to the script or sending a second one.
        if (!down) {
            for (const auto& e : g.InputEventsQueue) {
                if (e.Type == ImGuiInputEventType_MouseButton && e.MouseButton.Button == click_.button &&
                    !e.MouseButton.Down) {
                    click_.input_end = e.EventId + 1;
                    return;
                }
            }
        }
        mouse_down_ = right_down_ = false;
        click_.input_end = 0;
    }

    void check_click(BlueprintPage& page, bool down) {
        const auto& g = *ImGui::GetCurrentContext();
        const auto& io = g.IO;
        const int button = click_.button;
        const std::string prefix = "click " + click_.name + ": ";
        const bool consumed = input_consumed(g, click_.input_end, button, down);
        if (!consumed || (down ? !io.MouseClicked[button] || !io.MouseDown[button] : !io.MouseReleased[button]))
            return void(error_ = prefix + (button ? "no right " : "no left ") + (down ? "press" : "release"));
        const ImVec2 pos = down ? io.MouseClickedPos[button] : io.MousePos;
        if (pos.x != click_.point.x || pos.y != click_.point.y)
            return void(error_ = prefix + "wrong pointer position");
        if (const ImGuiID id = click_.live_id) {
            const auto it = page_items_.find(click_.name);
            const bool same = it != page_items_.end() && it->second.id == id;
            if (down && (!same || g.ActiveId != id || g.ActiveIdSource != ImGuiInputSource_Mouse ||
                         g.ActiveIdMouseButton != 0 || ImGui::GetKeyOwner(ImGuiKey_MouseLeft) != id)) {
                log_capture_failure(live_capture(id, same && it->second.hovered), same);
                error_ = prefix + "the button did not capture the press";
            }
            if (!down && (!same || !it->second.fired))
                error_ = prefix + "the release did not activate the button";
        } else if (down) {
            // Some controls publish a rectangle only. Bind those to the
            // window and point, and compare the hover ID when one exists.
            ImRect rect;
            const auto owner = ImGui::GetKeyOwner(button ? ImGuiKey_MouseRight : ImGuiKey_MouseLeft);
            if (draw_page_ != click_.page || !item_rect(page, draw_page_, click_.name, rect) || !rect.Contains(pos) ||
                !g.HoveredWindow || g.HoveredWindow->ID != click_.window || g.HoveredIdIsDisabled ||
                (click_.hover_id && owner != ImGuiKeyOwner_NoOwner && owner != click_.hover_id) ||
                (click_.hover_id && g.HoveredId != click_.hover_id && g.ActiveId != click_.hover_id))
                return void(error_ = prefix + "disabled or wrong target");
            // ButtonBehavior records the mouse button on capture. Tabs can
            // already have fired on press. Text inputs do not use that capture.
            if (steps_[at_].verb == "click" && click_.hover_id && owner == click_.hover_id &&
                !g.ActiveIdHasBeenPressedBefore) {
                if (g.ActiveId == click_.hover_id && g.ActiveIdMouseButton == button)
                    click_.release_id = g.ActiveId;
                else if (g.ActiveId != click_.hover_id && g.DeactivatedItemData.ID == click_.hover_id)
                    error_ = prefix + "the button did not capture the press";
            }
        } else if (const ImGuiID id = click_.release_id) {
            // Default buttons set the pressed flag after deactivation.
            // MenuItem uses Selectable, which marks the released item edited.
            const auto& item = g.DeactivatedItemData;
            if (g.ActiveIdPreviousFrame != id || item.ID != id ||
                !(g.ActiveIdHasBeenPressedBefore || item.HasBeenEditedBefore))
                error_ = prefix + "the release did not activate the button";
        }
    }

    // A point of a named item: fractions of it, or pixels from its far edge for a negative value.
    bool item_point(BlueprintPage& page, const std::string& name, float fx, float fy, float* x, float* y,
                    ImRect* bounds = nullptr) {
        ImRect item;
        if (!item_rect(page, page_, name, item)) return false;
        if (bounds) *bounds = item;
        const float left = item.Min.x, top = item.Min.y, width = item.GetWidth(), height = item.GetHeight();
        *x = std::round(fx < 0.0f ? (left + width) + fx : fx > 1.0f ? left + fx : left + width * fx);
        *y = std::round(fy < 0.0f ? (top + height) + fy : fy > 1.0f ? top + fy : top + height * fy);
        return true;
    }

    bool item_rect(BlueprintPage& page, const std::string& source, const std::string& name, ImRect& result) {
        if (source == "live" || source == "instrument") {
            const auto it = page_items_.find(name);
            if (it == page_items_.end()) return false;
            result = it->second.rect;
            return true;
        }
        float rect[4];
        auto& [left, top, width, height] = rect;
        if (source == "landing") {
            if (!landing_ || !landing_->item_rect(name, rect)) return false;
        } else if (source != "blueprint") {
            return false;
        } else if (!page.item_rect(name, rect)) {
#if CALIPER_WITH_BUILDER
            BuilderPane* b = page.builder();
            BlueprintRect item;
            if (!b || !b->item_rect(name, &item)) return false;
            left = item.x;
            top = item.y;
            width = item.w;
            height = item.h;
#else
            return false;
#endif
        }
        result = ImRect(left, top, left + width, top + height);
        return true;
    }

    static size_t undo_steps(AppSession& app) {
#if CALIPER_WITH_BUILDER
        if (caliper_builder::Session* s = app.session()) return s->registry().history_state().undo.size();
#else
        (void)app;
#endif
        return 0;
    }

    std::vector<Step> steps_;
    std::string shots_, pen_phase_;
    size_t at_ = 0;
    int frames_ = 0;
    // When the current step began, and the seconds a step may wait (0: kPatience frames).
    std::chrono::steady_clock::time_point step_start_ = std::chrono::steady_clock::now();
    double patience_s_ = 0.0;
    bool armed_ = false, shot_requested_ = false, quit_ = false, mouse_down_ = false, right_down_ = false;
    struct MnistClick {
        MnistLaunch action;
        std::optional<unsigned int> release_event = {};
    };
    std::optional<MnistClick> mnist_click_;
    std::vector<ImGuiKey> held_keys_;
    std::vector<std::string> log_;
    std::string error_, facts_;
#if CALIPER_WITH_BUILDER
    AgentSettings* settings_ = nullptr;
#endif
    std::map<std::string, PageItem> page_items_;
    Click click_;
    std::string page_, draw_page_, command_line_, landing_selected_, chat_permission_policy_;
    bool click_hovered_ = false, waiting_for_worker_ = false;
    const LandingScreen* landing_ = nullptr;
    std::function<void(std::vector<std::string>)> drop_;
    std::function<bool(const std::string&)> choose_folder_;
    std::function<void(int, bool, float, float)> platform_button_;
    std::function<int()> cards_;
    SavePrompt* save_prompt_ = nullptr;
    std::function<void()> close_;
    std::function<void()> browser_back_;
    float drag_a_[2] = {0, 0}, drag_b_[2] = {0, 0}, drag_c_[2] = {0, 0};
    int drag_frame_ = 0;   // the frame of a drag in progress, 0 before its press
    std::optional<std::chrono::steady_clock::time_point> started_;   // a step's first frame, for a wait in seconds
    int idle_frames_ = 0;   // frames in a row without a list or a probe running
    static constexpr int kSettle = 3;   // frames after a step of input
    int settle_ = 0;
};

}  // namespace caliper_host
