#pragma once
// ============================================================================
// save_prompt.h: "Save changes to <name>?", the question the app asks before
// one of the person's own actions replaces or closes an open blueprint that has
// unsaved changes: F3 New dashboard (and "new <title>" on the command line),
// opening another dashboard from the landing screen, and closing the window.
// Save sends instrument.save of the open blueprint from the `ui` origin, over its own
// file when it was opened from one (as ⌘S Save does), and goes on once it has
// succeeded; Don't Save goes on; Cancel leaves everything as it
// was. ⌘Z still restores a blueprint replaced by blueprint.new, blueprint.open or
// instrument.open, as before.
//
// Only the person's own actions ask: the app calls ask() from the landing
// screen's ways in and from the window's close request, never from the
// command layer. An agent's replacement of an open blueprint reaches the session
// as a command of its own origin and is reviewed on an approval card
// (approval_cards.h); it never meets this prompt, and this prompt never
// answers an approval.
//
// A hidden app never shows the question to anyone, so it says on stderr when
// it opens ("[save] Save changes to <name>? waiting for Save, Don't Save or
// Cancel"), as the approval cards say a card waits, and how it was answered.
// The input driver answers it with its `save` step (answer()), as a click on
// its button does; a hidden app's SIGTERM and the driver's `quit` close the
// window directly and never ask.
//
// Drawn in the house style: a modal over the page, the question in the UI
// face, ⏎ Save as the primary plate, esc Cancel as a key button, Don't Save
// as a word button. Enter saves and Esc cancels.
//
// Header-only; frame thread. ask() and answer() may be called inside or
// outside the ImGui frame; frame() runs between two frames, so `go` (a
// blueprint.new, an instrument.open, the window's close) never runs inside one.
// ============================================================================
#include "builder/app_session.h"
#include "stderr_line.h"
#include "pages/instrument_actions.h"
#include "ui/sternbild_fonts.h"
#include "ui/sternbild_theme.h"

#include <imgui.h>

#if CALIPER_WITH_BUILDER
#include <caliper_builder/commands/command.h>
#include <caliper_builder/session/session.h>
#endif

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <functional>
#include <future>
#include <iostream>
#include <optional>
#include <string>
#include <utility>

namespace caliper_host {

class SavePrompt {
public:
#if CALIPER_WITH_BUILDER
    InstrumentActions instruments;
#endif
    using Log = std::function<void(const std::string& event, const std::string& object, const std::string& detail)>;
    void set_log(Log log) { log_ = std::move(log); }

    // Whether the session's open blueprint has changes that are not saved: `no`
    // (nothing open, or saved; also without the builder and before the
    // session opens), `yes`, with its instrument id and its name (its title, else
    // its id), or `unknown` while the session's worker runs a command and
    // the open blueprint cannot be read. A new blueprint that was never saved has
    // unsaved changes. `unknown` is never "nothing to save".
    enum class Unsaved { no, yes, unknown };
    static Unsaved state(AppSession& app, std::string* id = nullptr, std::string* name = nullptr,
                         std::uint64_t* document_id = nullptr) {
        if (document_id) *document_id = 0;
#if CALIPER_WITH_BUILDER
        caliper_builder::Session* s = app.session();
        if (!s) return app.opening() ? Unsaved::unknown : Unsaved::no;
        if (app.worker_busy()) return Unsaved::unknown;
        const std::optional<caliper_builder::OpenBlueprint> open = s->open_blueprint();
        if (!open) return Unsaved::no;
        if (id) *id = open->id.value_or("");
        if (name) *name = open->blueprint.instrument.title.value_or(open->id.value_or("Untitled"));
        if (document_id) *document_id = open->document_id;
        return open->dirty ? Unsaved::yes : Unsaved::no;
#else
        (void)app, (void)id, (void)name;
        return Unsaved::no;
#endif
    }

    // One of the person's actions that would replace or close the open blueprint:
    // `go` runs at the next frame() when the open blueprint has no unsaved
    // changes, or after Save or Don't Save; Cancel drops it. While the
    // session's worker runs a command the check waits for it, and after a
    // few frames the question says so, with Cancel. When the open blueprint
    // turns out to have unsaved changes and its instrument id is `keep_id`,
    // `keep` runs instead of the question (opening the open blueprint's own
    // dashboard shows it, changes and all). False, and `go` dropped, while
    // another question is open.
    bool ask(std::string what, std::function<void()> go, std::string keep_id = {},
             std::function<void()> keep = nullptr, bool resume_workspace = false) {
        if (state_ != State::idle) return false;
        what_ = std::move(what);
        go_ = std::move(go);
        keep_id_ = std::move(keep_id);
        keep_ = std::move(keep);
        resume_workspace_ = resume_workspace;
        error_.clear();
        waited_ = 0;
        state_ = State::checking;
        return true;
    }

    // The window's close request: true when the close must be held, because
    // a question is open already, or the open blueprint has unsaved changes or
    // cannot be read while the worker runs a command, in which case the
    // question is asked (once the worker is done) and `quit` runs after Save
    // or Don't Save, or at once if nothing turned out to be unsaved.
    bool hold_close(AppSession& app, std::function<void()> quit) {
#if CALIPER_WITH_BUILDER
        if (instruments.active()) return true;
#endif
        if (state_ != State::idle) return true;
        if (state(app) == Unsaved::no) return false;
        ask("quit", std::move(quit));
        return true;
    }

#if CALIPER_WITH_BUILDER
    // ⌘S of the builder (InstrumentActions::offer_save). While the question or
    // its Save dialog is open it does nothing and returns true, so the
    // question keeps its own Save and ends (a macOS app's Save does nothing
    // while a sheet shows).
    bool offer_save(AppSession& app, const std::string& id, std::function<void()> save) {
        if (state_ != State::idle) return true;
        return instruments.offer_save(app, id, std::move(save));
    }
#endif

    bool is_open() const { return state_ == State::asking || state_ == State::saving; }
    // Waiting for the session's worker before it can ask, shown with Cancel.
    bool waiting_for_worker() const { return state_ == State::checking && waited_ > kShowWaitFrames; }
    bool waiting() const { return state_ != State::idle; }
    const std::string& name() const { return name_; }
    // The continuation can use this identity for work it queues.
    std::uint64_t document_id() const { return document_id_; }

    // The answer, as a click on its button: "save", "dont-save" or "cancel".
    // False when no question is open, a save runs, or the answer is unknown.
    bool answer(const std::string& a) {
        if (state_ == State::checking && a == "cancel") {   // while it waits for the worker
            pending_ = Answer::cancel;
            return true;
        }
        if (state_ != State::asking) return false;
        if (a == "save") pending_ = Answer::save;
        else if (a == "dont-save") pending_ = Answer::dont_save;
        else if (a == "cancel") pending_ = Answer::cancel;
        else return false;
        return true;
    }

    // Between two frames: decides a waiting check, acts on the answer, reads
    // the save's result, and runs `go`.
    void frame(AppSession& app) {
        // A save can complete before the worker releases the session.
        if (state_ == State::copied) {
            if (app.worker_busy()) return;
            if (same_document(app)) finish();
            else cancel();
            return;
        }
        if (state_ == State::checking && pending_ == Answer::cancel) {
            pending_ = Answer::none;
            cancel();
            return;
        }
        if (state_ == State::checking) {
            std::string id;
            const Unsaved u = state(app, &id, &name_, &document_id_);
            if (u == Unsaved::unknown) {   // the open blueprint cannot be read yet: wait, never "nothing to save"
                if (++waited_ == kShowWaitFrames + 1)
                    say("wait", "Waiting for the running command before " + what_ + ", then asks about unsaved changes");
                return;
            }
            const bool same = !keep_id_.empty() && id == keep_id_;
            const bool resume = app.restored_document() && (same || resume_workspace_);
            if (keep_ && ((same && u == Unsaved::yes) || resume)) {
                state_ = State::idle;
                std::function<void()> keep = std::move(keep_);
                go_ = nullptr;
                keep_ = nullptr;
                keep();
                return;
            }
            if (u == Unsaved::no) {
                finish();
                return;
            }
#if CALIPER_WITH_BUILDER
            const auto original = instruments.original(app, id);
            if (!original) return;
            original_id_ = *original ? id : "";
            untitled_ = id.empty();
#endif
            state_ = State::asking;
            say("save changes", "Save changes to " + name_ + "? waiting for Save, Don't Save or Cancel (" + what_ + ")");
        }
        if (state_ == State::asking && pending_ != Answer::none) {
            const Answer a = pending_;
            if (a != Answer::cancel && app.worker_busy()) return;
            pending_ = Answer::none;
            if (a == Answer::cancel || !same_document(app)) {
                cancel();
            } else if (a == Answer::dont_save) {
                say("don't save", "Don't Save: " + name_ + " is left unsaved");
                finish();
#if CALIPER_WITH_BUILDER
            } else if (!original_id_.empty()) {
                instruments.save_original(app, original_id_,
                                          [this](bool saved) { state_ = saved ? State::copied : State::asking; });
                state_ = State::copying;
            } else if (untitled_) {
                // Never saved: the Save dialog asks for its name first (VS Code,
                // Xcode, JetBrains). Its Cancel cancels what waited, as Cancel
                // here does.
                instruments.save_untitled(app, [this](bool saved) {
                    if (saved) {
                        state_ = State::copied;
                        return;
                    }
                    cancel();
                });
                state_ = State::copying;
#endif
            } else if (!submit_save(app)) {
                error_ = "the session is not open";
                say("save failed", "Save failed: " + error_);
            }
        }
#if CALIPER_WITH_BUILDER
        if (state_ == State::saving && !app.worker_busy() && request_ &&
            request_->wait_for(std::chrono::seconds(0)) == std::future_status::ready) {
            const caliper_builder::CommandResult r = request_->get();
            request_.reset();
            if (r.ok) {
                if (same_document(app)) {
                    say("saved", "Save: " + name_ + " saved");
                    finish();
                } else cancel();
            } else {
                // The question stays, with the reason, so nothing is lost.
                error_ = r.error.message.empty() ? r.error.code : r.error.message;
                state_ = State::asking;
                say("save failed", "Save failed: " + error_);
            }
        }
#endif
    }

    // Inside the ImGui frame, after the page: the modal question while open.
    void draw() {
        static const char* const kId = "##save_changes";
        if (!is_open() && !waiting_for_worker()) return;
        if (!ImGui::IsPopupOpen(kId)) ImGui::OpenPopup(kId);
        const ImGuiViewport* vp = ImGui::GetMainViewport();
        ImGui::SetNextWindowPos(ImVec2(vp->WorkPos.x + vp->WorkSize.x * 0.5f, vp->WorkPos.y + vp->WorkSize.y * 0.4f),
                                ImGuiCond_Always, ImVec2(0.5f, 0.5f));
        ImGui::PushStyleColor(ImGuiCol_ModalWindowDimBg, sternbild::to_vec4(sternbild::with_alpha(sternbild::col::deep, 150)));
        ImGui::PushStyleColor(ImGuiCol_PopupBg, sternbild::to_vec4(sternbild::col::plate));
        ImGui::PushStyleColor(ImGuiCol_Border, sternbild::to_vec4(sternbild::col::rule));
        ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(sternbild::metric::gap, sternbild::metric::gap));
        ImGui::PushStyleVar(ImGuiStyleVar_WindowBorderSize, 1.0f);
        const ImGuiWindowFlags flags = ImGuiWindowFlags_NoTitleBar | ImGuiWindowFlags_NoResize |
                                       ImGuiWindowFlags_NoMove | ImGuiWindowFlags_NoSavedSettings |
                                       ImGuiWindowFlags_AlwaysAutoResize;
        if (ImGui::BeginPopupModal(kId, nullptr, flags)) {
            if (sternbild::fonts().ui) ImGui::PushFont(sternbild::fonts().ui, sternbild::font_size::ui);
            if (waiting_for_worker()) {
                // Before the question: the open blueprint cannot be read while the
                // worker runs a command. Cancel drops the action.
                const char* waiting = "Waiting for the running command";
                ImGui::TextUnformatted(waiting);
                ImGui::Dummy(ImVec2(std::max(360.0f, ImGui::CalcTextSize(waiting).x), sternbild::metric::pad));
                if (sternbild::key_button("esc", "Cancel") || ImGui::IsKeyPressed(ImGuiKey_Escape, false))
                    answer("cancel");
                if (sternbild::fonts().ui) ImGui::PopFont();
                ImGui::EndPopup();
                ImGui::PopStyleVar(2);
                ImGui::PopStyleColor(3);
                return;
            }
            const std::string question = "Save changes to " + name_ + "?";
            ImGui::TextUnformatted(question.c_str());
            ImGui::Dummy(ImVec2(std::max(360.0f, ImGui::CalcTextSize(question.c_str()).x), sternbild::metric::pad));
            const bool asking = state_ == State::asking;
            ImGui::BeginDisabled(!asking);
            if (sternbild::primary_button(original_id_.empty() ? "Save" : "Save as Copy", ImVec2(0.0f, 24.0f), "\xe2\x8f\x8e")) answer("save");   // ⏎
            ImGui::SameLine(0.0f, sternbild::metric::gap);
            if (sternbild::key_button("esc", "Cancel")) answer("cancel");
            ImGui::SameLine(0.0f, sternbild::metric::gap);
            if (sternbild::word_button("Don't Save")) answer("dont-save");
            ImGui::EndDisabled();
            if (asking && (ImGui::IsKeyPressed(ImGuiKey_Enter, false) || ImGui::IsKeyPressed(ImGuiKey_KeypadEnter, false)))
                answer("save");
            if (asking && ImGui::IsKeyPressed(ImGuiKey_Escape, false)) answer("cancel");
            if (pending_ != Answer::none) ImGui::CloseCurrentPopup();
            if (!error_.empty()) {
                ImGui::Dummy(ImVec2(0.0f, sternbild::metric::pad * 0.5f));
                ImGui::PushStyleColor(ImGuiCol_Text, sternbild::col::faint);
                ImGui::TextUnformatted(error_.c_str());
                ImGui::PopStyleColor();
            }
            if (sternbild::fonts().ui) ImGui::PopFont();
            ImGui::EndPopup();
        }
        ImGui::PopStyleVar(2);
        ImGui::PopStyleColor(3);
    }

private:
    enum class State { idle, checking, asking, saving, copying, copied };
    enum class Answer { none, save, dont_save, cancel };

    bool same_document(AppSession& app) const {
        std::uint64_t id = 0;
        return state(app, nullptr, nullptr, &id) != Unsaved::unknown && id == document_id_;
    }

    void cancel() {
        say("cancel", "Cancel: " + what_ + " is not done");
        state_ = State::idle;
        go_ = nullptr;
        keep_ = nullptr;
    }

    void finish() {
        state_ = State::idle;
        std::function<void()> go = std::move(go_);
        go_ = nullptr;
        keep_ = nullptr;
        if (go) go();
    }

    bool submit_save(AppSession& app) {
#if CALIPER_WITH_BUILDER
        caliper_builder::Session* s = app.session();
        if (!s) return false;
        caliper_builder::CommandInvocation inv;
        inv.name = "instrument.save";
        // A named draft and a bundled instrument each use their own dialog.
        inv.args = {{"document_id", document_id_}, {"overwrite", true}};
        inv.origin = caliper_builder::CommandOrigin::ui;
        request_ = s->queue().submit(std::move(inv));
        state_ = State::saving;
        return true;
#else
        (void)app;
        return false;
#endif
    }

    void say(const char* event, const std::string& line) {
        caliper_host::StderrLine() << "[save] " << line;
        if (log_) log_(event, name_, what_);
    }

    static constexpr int kShowWaitFrames = 10;   // a short wait shows nothing
    State state_ = State::idle;
    Answer pending_ = Answer::none;
    std::uint64_t document_id_ = 0;
    std::string what_, name_, error_, keep_id_, original_id_;
    bool untitled_ = false;   // the open blueprint was never saved: Save asks for its name
    std::function<void()> go_, keep_;
    bool resume_workspace_ = false;
    int waited_ = 0;                             // frames the check has waited for the worker
    Log log_;
#if CALIPER_WITH_BUILDER
    std::optional<std::future<caliper_builder::CommandResult>> request_;
#endif
};

}  // namespace caliper_host
