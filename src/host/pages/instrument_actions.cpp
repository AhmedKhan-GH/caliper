#include "pages/instrument_actions.h"

#if CALIPER_WITH_BUILDER
#include "builder/save_prompt.h"
#include "builder/session/instrument_files.h"
#include "instrument_loader.h"
#include "ui/sternbild_theme.h"

#include <algorithm>
#include <imgui.h>

namespace caliper_host {
namespace {

using Action = LandingScreen::FileAction;

caliper_builder::CommandResult command(AppSession& app, const char* name, nlohmann::json args) {
    caliper_builder::CommandInvocation inv;
    inv.name = name;
    inv.args = std::move(args);
    inv.origin = caliper_builder::CommandOrigin::ui;
    return app.session()->invoke(std::move(inv));
}

const char* label(Action action) {
    switch (action) {
        case Action::open_copy: return "Open as Copy";
        case Action::duplicate: return "Duplicate";
        case Action::rename:    return "Rename";
        case Action::remove:    return "Remove";
        case Action::save_copy: return "Save as Copy";
    }
    return "";
}

}  // namespace

void InstrumentActions::refresh(AppSession& app) {
    if (!app.session() || app.worker_busy() || journal_ == app.journaled()) return;
    const auto list = command(app, "instrument.list", nlohmann::json::object());
    rows_.clear();
    if (list.ok) {
        for (const auto& item : list.result.at("instruments")) {
            const auto id = item.at("id").get<std::string>();
            rows_.emplace(id, LandingScreen::SavedRow{id, item.at("origin") == "bundled",
                                                     item.at("read_only").get<bool>(), item.at("dirty").get<bool>()});
        }
    }
    journal_ = app.journaled();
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
    refresh(app);
    ctx.saved = &rows_;
    ctx.file_action = [this, &app, &prompt](Action action, const std::string& id) {
        if (action == Action::open_copy) {
            prompt.ask("open a copy of " + id, [this, &app, id] {
                refresh(app);
                begin(Action::open_copy, id);
            });
        } else {
            begin(action, id);
        }
    };
}

bool InstrumentActions::original(AppSession& app, const std::string& id) {
    if (id.empty()) return false;
    refresh(app);
    const auto it = rows_.find(id);
    return it != rows_.end() && it->second.read_only;
}

bool InstrumentActions::offer_save(AppSession& app, const std::string& id, std::function<void(bool)> done) {
    if (!original(app, id)) return false;
    begin(Action::save_copy, id);
    done_ = std::move(done);
    return true;
}

bool InstrumentActions::name_in_use(const std::string& id) const {
    if (rows_.count(id)) return true;
    if (!loader_) return false;
    // A rename frees the workspace ID but preserves the local manifest ID.
    const auto manifest = caliper_builder::session_detail::manifest_id_for(id);
    for (int i = 0; i < loader_->count(); ++i)
        if (loader_->in_workspace(i) && loader_->at(i).manifest.id == manifest) return true;
    return false;
}

void InstrumentActions::begin(Action action, const std::string& id) {
    action_ = action;
    source_ = id;
    published_ = false;
    error_.clear();
    done_ = {};
    std::string name = id;
    if (action != Action::rename && action != Action::remove) {
        unsigned n = 1;
        do {
            const std::string suffix = n == 1 ? "-copy" : "-copy-" + std::to_string(n);
            name = id.substr(0, target_.size() - 1 - suffix.size()) + suffix;
            ++n;
        } while (name_in_use(name));
    }
    target_.fill(0);
    std::copy(name.begin(), name.end(), target_.begin());
}

bool InstrumentActions::apply(AppSession& app) {
    const std::string target(target_.data());
    auto run = [&](const char* name, nlohmann::json args) {
        const auto result = command(app, name, std::move(args));
        if (!result.ok) error_ = result.error.message;
        return result.ok;
    };
    if (published_) return run("instrument.open", {{"id", target}});
    switch (*action_) {
        case Action::rename: return run("instrument.rename", {{"id", source_}, {"to", target}});
        case Action::remove: return run("instrument.remove", {{"id", source_}});
        case Action::duplicate:
        case Action::open_copy:
            if (!run("instrument.copy", {{"from", source_}, {"id", target}})) return false;
            break;
        case Action::save_copy: {
            const auto open = app.session()->open_blueprint();
            if (!open || open->id != source_) {
                error_ = "The open instrument changed.";
                return false;
            }
            if (!run("instrument.save", {{"id", target}})) return false;
            break;
        }
    }
    // A save before another navigation already has its destination.
    if (*action_ == Action::duplicate || done_) return true;
    published_ = true;
    return run("instrument.open", {{"id", target}});
}

void InstrumentActions::draw(AppSession& app) {
    if (!action_) return;
    const char* title = label(*action_);
    if (!ImGui::IsPopupOpen(title)) ImGui::OpenPopup(title);
    if (!ImGui::BeginPopupModal(title, nullptr, ImGuiWindowFlags_AlwaysAutoResize)) return;
    ImGui::TextUnformatted(source_.c_str());
    bool enter = false;
    if (published_) {
        ImGui::Text("Saved as %s", target_.data());
    } else if (*action_ != Action::remove) {
        if (ImGui::IsWindowAppearing()) ImGui::SetKeyboardFocusHere();
        enter = ImGui::InputText("New ID", target_.data(), target_.size(),
                                 ImGuiInputTextFlags_AutoSelectAll | ImGuiInputTextFlags_EnterReturnsTrue);
    }
    if (!error_.empty()) ImGui::TextWrapped("%s", error_.c_str());
    const bool ready = app.session() && !app.worker_busy();
    ImGui::BeginDisabled(!ready);
    const bool submit = sternbild::primary_button(published_ ? "Open" : title) || enter ||
                        ImGui::IsKeyPressed(ImGuiKey_Enter, false) || ImGui::IsKeyPressed(ImGuiKey_KeypadEnter, false);
    ImGui::EndDisabled();
    ImGui::SameLine();
    const bool cancel = sternbild::key_button("esc", "Cancel") || ImGui::IsKeyPressed(ImGuiKey_Escape, false);
    const bool applied = !cancel && ready && submit && apply(app);
    if (cancel || applied) {
        ImGui::CloseCurrentPopup();
        action_.reset();
        auto done = std::move(done_);
        if (done) done(applied);
    }
    ImGui::EndPopup();
}

}  // namespace caliper_host
#endif
