#pragma once

#include "pages/landing_screen.h"

#if CALIPER_WITH_BUILDER
#include "pages/project_tabs.h"
#include <caliper_builder/blueprint/blueprint.h>
#include <caliper_builder/commands/command.h>

#include <array>
#include <cstdint>
#include <future>
#include <optional>
#include <set>

namespace caliper_host {

class AppSession;
class SavePrompt;

class InstrumentActions {
public:
    void reset() { *this = {}; }
    void set_catalog(const InstrumentLoader& loader, const BuiltInDemo* demo) {
        loader_ = &loader;
        tabs.refresh(loader, demo);
        journal_.reset();
        scan_.reset();
    }
    ProjectTabs tabs;
    void bind(LandingScreen::Context& ctx, AppSession& app, SavePrompt& prompt);
    // A file action on a saved instrument, from Instruments' Inspector or a
    // project tab's menu: Open as Copy asks "Save changes to <name>?" first,
    // the others open their dialog (draw()).
    void act(LandingScreen::FileAction action, const std::string& id, SavePrompt& prompt);
    // The workspace's saved instruments with their marks, as last read (one
    // list is started when none was read yet); null before the first list or
    // when it did not read.
    const LandingScreen::SavedRows* saved_rows(AppSession& app);
    std::optional<bool> original(AppSession& app, const std::string& id);
    bool offer_save(AppSession& app, const std::string& id, std::function<void()> save);
    void save_original(const std::string& id, std::function<void(bool)> done = {});
    // The first save of the open instrument that was never saved (VS Code,
    // Xcode and JetBrains ask for an untitled document's name at its first
    // save): the Save dialog, with Name prefilled with the title and the ID
    // derived from it, as Duplicate has them. Save sets the title and saves
    // under the ID; `done` gets whether it saved (false for Cancel).
    void save_untitled(AppSession& app, std::function<void(bool)> done = {});
    bool active() const { return action_.has_value() || writable_save_ || !open_copy_.empty(); }
    void draw(AppSession& app);

private:
    using Action = LandingScreen::FileAction;
    bool refresh(AppSession& app);
    bool name_in_use(const std::string& id, bool new_manifest) const;
    std::string validation() const;
    void begin(Action action, const std::string& id);
    bool apply(AppSession& app);
    std::optional<std::uint64_t> journal_;
    bool listed_ = false;   // a list was read in this workspace (set_catalog keeps it; reset() clears it)
    std::uint64_t scan_version_ = 0;
    std::optional<std::future<caliper_builder::CommandResult>> scan_;
    std::string scan_error_;
    LandingScreen::SavedRows rows_;
    std::set<std::string> occupied_;
    const InstrumentLoader* loader_ = nullptr;
    std::optional<Action> action_;
    std::string source_, error_, open_copy_;
    bool published_ = false;
    bool custom_id_ = false;
    std::array<char, caliper_builder::blueprint::limits::kIdChars + 1> target_{};
    // A Unicode scalar uses at most four UTF-8 bytes.
    std::array<char, 4 * caliper_builder::blueprint::limits::kTitleChars + 1> title_{};
    std::function<void(bool)> done_;
    std::function<void()> writable_save_;
};

}  // namespace caliper_host
#endif
