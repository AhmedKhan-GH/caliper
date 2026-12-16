#include "pages/instrument_actions.h"

#if CALIPER_WITH_BUILDER
#include "builder/save_prompt.h"
#include "builder/session/instrument_files.h"
#include "instrument_loader.h"
#include "ui/sternbild_theme.h"

#include <caliper_builder/blueprint/format.h>
#include <caliper_builder/commands/schema.h>
#include <caliper_builder/loaders/loader.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <imgui.h>

namespace caliper_host {
namespace {

using Action = LandingScreen::FileAction;

const char* label(Action action) {
    switch (action) {
        case Action::open_copy: return "Open as Copy";
        case Action::duplicate: return "Duplicate";
        case Action::rename:    return "Rename";
        case Action::remove:    return "Remove";
        case Action::save_copy: return "Save as Copy";
        case Action::save:      return "Save Instrument";
    }
    return "";
}

}  // namespace

bool InstrumentActions::refresh(AppSession& app) {
    if (!app.session()) return false;
    const auto version = app.journaled();
    if (scan_) {
        if (scan_->wait_for(std::chrono::seconds(0)) != std::future_status::ready) return false;
        auto list = scan_->get();
        scan_.reset();
        if (version == scan_version_) {
            rows_.clear();
            occupied_.clear();
            scan_error_ = list.ok ? "" : list.error.message;
            if (list.ok) {
                for (const auto& item : list.result.at("instruments")) {
                    const auto id = item.at("id").get<std::string>();
                    rows_.emplace(id, LandingScreen::SavedRow{id, item.at("title").get<std::string>(),
                        item.at("origin") == "bundled", item.at("read_only").get<bool>(), item.at("dirty").get<bool>()});
                }
                occupied_ = list.result.at("occupied_ids").get<std::set<std::string>>();
                listed_ = true;
            }
            journal_ = version;
        }
    }
    if (journal_ == version) return true;
    caliper_builder::CommandInvocation inv;
    inv.name = "instrument.list";
    inv.args = {{"include_occupied", true}};
    inv.origin = caliper_builder::CommandOrigin::ui;
    scan_version_ = version;
    scan_ = app.session()->queue().submit(std::move(inv));
    return false;
}

void InstrumentActions::bind(LandingScreen::Context& ctx, AppSession& app, SavePrompt& prompt) {
    if (!app.session() && ctx.loader) {
        for (int i = 0; i < ctx.loader->count(); ++i) {
            if (ctx.loader->in_workspace(i)) {
                app.ensure_open();
                break;
            }
        }
    }
    ctx.saved_loading = !refresh(app);
    if (!ctx.saved_loading) {
        ctx.saved_error = scan_error_;
        if (scan_error_.empty()) ctx.saved = &rows_;
    }
    ctx.file_action = [this, &prompt](Action action, const std::string& id) { act(action, id, prompt); };
}

void InstrumentActions::act(Action action, const std::string& id, SavePrompt& prompt) {
    if (action == Action::open_copy) {
        prompt.ask("open a copy of " + id, [this, id, &prompt] {
            copy_document_ = prompt.document_id();
            open_copy_ = id;
        });
    } else {
        begin(action, id);
    }
}

const LandingScreen::SavedRows* InstrumentActions::saved_rows(AppSession& app) {
    // The tab strip reads the last list, and starts one only while none was
    // ever read: a list per change of the workspace would keep the session's
    // worker busy and delay the tab that the person opens. The other readers
    // (the start screen, the dialogs) keep the list fresh; the open
    // instrument's unsaved mark comes from the page.
    if (!listed_) refresh(app);
    if (!listed_ || !scan_error_.empty()) return nullptr;
    return &rows_;
}

std::optional<bool> InstrumentActions::original(AppSession& app, const std::string& id) {
    if (id.empty()) return false;
    if (!refresh(app)) return std::nullopt;
    const auto it = rows_.find(id);
    // A failed scan cannot authorize an overwrite. The copy dialog displays its reason.
    return !scan_error_.empty() || (it != rows_.end() && it->second.read_only);
}

bool InstrumentActions::offer_save(AppSession& app, const std::string& id, std::function<void()> save) {
    if (active()) return true;
    // Never saved: the first save asks for the name.
    if (id.empty()) {
        save_untitled(app);
        return true;
    }
    const auto state = original(app, id);
    if (!state) {
        source_ = id;
        save_documents_ = app.documents_opened();
        writable_save_ = std::move(save);
        return true;
    }
    if (*state) save_original(app, id);
    return *state;
}

void InstrumentActions::save_original(AppSession& app, const std::string& id, std::function<void(bool)> done) {
    begin(Action::save_copy, id);
    save_documents_ = app.documents_opened();
    done_ = std::move(done);
}

void InstrumentActions::save_untitled(AppSession& app, std::function<void(bool)> done) {
    action_ = Action::save;
    source_.clear();
    published_ = custom_id_ = false;
    error_.clear();
    done_ = std::move(done);
    save_documents_ = app.documents_opened();
    std::string title = "Untitled";
    if (app.session())
        if (const auto open = app.session()->open_blueprint()) title = open->blueprint.instrument.title.value_or(title);
    std::snprintf(title_.data(), title_.size(), "%s", title.c_str());
    // The ID that a save derives from the name today (Run 42 gives run-42),
    // so the first save's IDs stay as they were; one in use takes -2, -3 and
    // so on, as that save does, so keeping "Untitled" still saves.
    const std::string target = available_save_id(title);
    std::snprintf(target_.data(), target_.size(), "%s", target.c_str());
}

std::string InstrumentActions::available_save_id(const std::string& title) const {
    const std::string base = caliper_builder::session_detail::title_save_id(title);
    std::string target = base;
    for (unsigned n = 2; name_in_use(target, true); ++n) {
        const std::string suffix = "-" + std::to_string(n);
        std::string stem = base;
        if (stem.size() + suffix.size() > caliper_builder::blueprint::limits::kIdChars)
            stem.resize(caliper_builder::blueprint::limits::kIdChars - suffix.size());
        target = stem + suffix;
    }
    return target;
}

bool InstrumentActions::name_in_use(const std::string& id, bool new_manifest) const {
    if (occupied_.count(id)) return true;
    if (!new_manifest || !loader_) return false;
    const auto manifest = caliper_builder::session_detail::manifest_id_for(id);
    for (int i = 0; i < loader_->count(); ++i)
        if (loader_->in_workspace(i) && loader_->at(i).manifest.id == manifest) return true;
    return false;
}

void InstrumentActions::begin(Action action, const std::string& id) {
    action_ = action;
    source_ = id;
    published_ = custom_id_ = false;
    error_.clear();
    done_ = {};
    std::string target = id;
    if (action != Action::rename && action != Action::remove) {
        const auto source = rows_.find(id);
        const auto& base = source == rows_.end() ? id : source->second.title;
        for (unsigned n = 1;; ++n) {
            const auto suffix = n == 1 ? std::string(" Copy") : " Copy " + std::to_string(n);
            auto remaining = caliper_builder::blueprint::limits::kTitleChars - suffix.size();
            std::size_t bytes = 0;
            for (; bytes < base.size(); ++bytes) {
                if ((static_cast<unsigned char>(base[bytes]) & 0xc0) == 0x80) continue;
                if (!remaining) break;
                --remaining;
            }
            const auto title = base.substr(0, bytes) + suffix;
            target = caliper_builder::make_id(title);
            if (name_in_use(target, true)) continue;
            std::snprintf(title_.data(), title_.size(), "%s", title.c_str());
            break;
        }
    }
    std::snprintf(target_.data(), target_.size(), "%s", target.c_str());
}

std::string InstrumentActions::validation() const {
    if (published_ || *action_ == Action::remove) return {};
    if (*action_ == Action::duplicate || *action_ == Action::open_copy || *action_ == Action::save) {
        if (std::string_view(title_.data()).find_first_not_of(" \t") == std::string_view::npos) return "Enter a name.";
        if (caliper_builder::command_code_points(title_.data()) > caliper_builder::blueprint::limits::kTitleChars)
            return "The name exceeds the title limit.";
    }
    if (!caliper_builder::valid_id(target_.data()))
        return "Start the ID with a lowercase letter. Use lowercase letters, digits, underscores, or hyphens.";
    if (name_in_use(target_.data(), *action_ != Action::rename)) return "The destination ID is already in use.";
    return {};
}

bool InstrumentActions::apply(AppSession& app) {
    const std::string target(target_.data());
    auto run = [&](const char* name, nlohmann::json args) {
        caliper_builder::CommandInvocation inv;
        inv.name = name;
        inv.args = std::move(args);
        inv.origin = caliper_builder::CommandOrigin::ui;
        if (published_) inv.expected_document = copy_document_;
        else if (*action_ == Action::save) inv.instrument_save_title = title_.data();
        request_ = app.session()->queue().submit(std::move(inv));
        return true;
    };
    if (published_) return run("instrument.open", {{"id", target}});
    switch (*action_) {
        case Action::rename: return run("instrument.rename", {{"id", source_}, {"to", target}});
        case Action::remove: return run("instrument.remove", {{"id", source_}});
        case Action::duplicate:
        case Action::open_copy:
            return run("instrument.copy", {{"from", source_}, {"id", target}, {"title", title_.data()}});
        case Action::save_copy: {
            const auto open = app.session()->open_blueprint();
            if (!open || open->id != source_ || app.documents_opened() != save_documents_) {
                error_ = "The open instrument changed.";
                return false;
            }
            copy_document_ = open->document_id;
            return run("instrument.save", {{"id", target}, {"document_id", open->document_id}});
        }
        case Action::save: {
            // The open instrument, still never saved: its name, then the save
            // under the ID. The open document becomes the saved instrument.
            const auto open = app.session()->open_blueprint();
            if (!open || open->id || app.documents_opened() != save_documents_) {
                error_ = "The open instrument changed.";
                return false;
            }
            return run("instrument.save", {{"id", target}, {"document_id", open->document_id}});
        }
    }
    return false;
}

void InstrumentActions::draw(AppSession& app) {
    if (!open_copy_.empty() && refresh(app)) {
        begin(Action::open_copy, open_copy_);
        open_copy_.clear();
    }
    if (writable_save_) {
        const auto state = original(app, source_);
        if (!state || app.worker_busy()) return;
        auto save = std::move(writable_save_);
        if (app.documents_opened() == save_documents_) {
            if (*state) save_original(app, source_);
            else save();
        }
    }
    if (!action_) return;
    const char* title = label(*action_);
    // Teal for focus, as on the start screen; bronze only on the dialog's one
    // primary action.
    const sternbild::AccentScope accent(sternbild::kCaliperAccent);
    ImGui::PushStyleColor(ImGuiCol_NavCursor, sternbild::col::caliper_teal);
    ImGui::PushStyleColor(ImGuiCol_TextSelectedBg, sternbild::with_alpha(sternbild::col::caliper_teal, 64));
    if (!ImGui::IsPopupOpen(title)) ImGui::OpenPopup(title);
    if (!ImGui::BeginPopupModal(title, nullptr, ImGuiWindowFlags_AlwaysAutoResize)) {
        ImGui::PopStyleColor(2);
        return;
    }
    bool applied = false;
    if (request_ && request_->wait_for(std::chrono::seconds(0)) == std::future_status::ready) {
        auto result = request_->get();
        request_.reset();
        if (!result.ok) error_ = result.error.message;
        else if (!published_ && (*action_ == Action::open_copy || (*action_ == Action::save_copy && !done_))) {
            published_ = true;
            apply(app);
        } else applied = true;
    }
    if (!source_.empty()) ImGui::TextUnformatted(source_.c_str());
    if (published_) {
        ImGui::Text("Saved as %s", target_.data());
    } else if (*action_ != Action::remove) {
        ImGui::BeginDisabled(request_.has_value());
        // The labels stand in one column at the left of their fields, as the
        // macOS save sheet sets "Save As:" before its field.
        const bool named = *action_ == Action::open_copy || *action_ == Action::duplicate || *action_ == Action::save;
        const char* id_label = *action_ == Action::save ? "ID" : "New ID";
        const float label_w = std::max(named ? ImGui::CalcTextSize("Name").x : 0.0f, ImGui::CalcTextSize(id_label).x);
        const float field_x = ImGui::GetCursorPosX() + label_w + ImGui::GetStyle().ItemSpacing.x;
        const bool appearing = ImGui::IsWindowAppearing();
        auto label_cell = [&](const char* text) {
            ImGui::AlignTextToFramePadding();
            ImGui::TextUnformatted(text);
            ImGui::SameLine(field_x);
        };
        if (named) {
            label_cell("Name");
            if (appearing) ImGui::SetKeyboardFocusHere();
            if (ImGui::InputText("##name", title_.data(), title_.size(), ImGuiInputTextFlags_AutoSelectAll)) {
                error_.clear();
                if (!custom_id_) {
                    const auto id = *action_ == Action::save ? available_save_id(title_.data())
                                                             : caliper_builder::make_id(title_.data());
                    std::snprintf(target_.data(), target_.size(), "%s", id.c_str());
                }
            }
        }
        label_cell(id_label);
        if (appearing && !named) ImGui::SetKeyboardFocusHere();
        if (ImGui::InputText("##id", target_.data(), target_.size(), ImGuiInputTextFlags_AutoSelectAll)) {
            error_.clear();
            custom_id_ = true;
        }
        ImGui::EndDisabled();
    }
    const bool scanned = !request_ && refresh(app);
    if (scanned && *action_ == Action::save && !custom_id_) {
        const auto id = available_save_id(title_.data());
        std::snprintf(target_.data(), target_.size(), "%s", id.c_str());
    }
    const auto why = !scanned ? std::string{} : !scan_error_.empty() ? scan_error_ : validation();
    if (!error_.empty()) ImGui::TextWrapped("%s", error_.c_str());
    else if (!why.empty()) ImGui::TextWrapped("%s", why.c_str());
    const bool ready = scanned && why.empty() && !app.worker_busy();
    ImGui::BeginDisabled(!ready);
    // The default button, filled as the macOS save sheet fills it; Return presses it.
    const char* submit_label = published_ ? "Open" : *action_ == Action::save ? "Save" : title;
    const bool submit = sternbild::solid_button(submit_label) ||
                        ImGui::IsKeyPressed(ImGuiKey_Enter, false) || ImGui::IsKeyPressed(ImGuiKey_KeypadEnter, false);
    ImGui::EndDisabled();
    if (ready) sternbild::item_help("Enter");
    ImGui::SameLine();
    // Another document replaced the one that the Save dialog names (an
    // approved agent's blueprint.new, an outside open): the dialog closes as
    // Cancel does, so the person's name never goes to the other document.
    const bool saves_open = *action_ == Action::save || *action_ == Action::save_copy;
    const bool replaced = saves_open && !published_ && app.documents_opened() != save_documents_;
    ImGui::BeginDisabled(request_.has_value());
    const bool cancel_button = sternbild::key_button("Esc", "Cancel");
    const bool cancel = !request_ && (cancel_button || ImGui::IsKeyPressed(ImGuiKey_Escape, false) || replaced);
    ImGui::EndDisabled();
    if (!cancel && !applied && ready && submit) apply(app);
    if (cancel || applied) {
        ImGui::CloseCurrentPopup();
        action_.reset();
        auto done = std::move(done_);
        if (done) done(applied);
    }
    ImGui::EndPopup();
    ImGui::PopStyleColor(2);
}

}  // namespace caliper_host
#endif
