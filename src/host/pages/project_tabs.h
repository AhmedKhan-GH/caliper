#pragma once
// ============================================================================
// The open project's instrument tabs, at the top of its workspace page: one tab
// per saved instrument of the workspace, in Projects' order (a demo's parts in
// the demo's order), and a "+" at the strip's end for New Instrument, as the
// tab strips of VS Code, JetBrains and Chrome end. A tab's right-click menu
// holds the instrument's file actions, Open as Copy, Duplicate, Rename and
// Remove, as JetBrains' editor tab menu holds Rename File and Xcode's
// navigator menu holds Rename, Duplicate and Delete; a bundled original has no
// Rename or Remove. A tab whose instrument has unsaved changes shows ImGui's
// unsaved dot, as Xcode and VS Code mark a changed tab, and an original says
// so in its tooltip.
// ============================================================================

#include "pages/landing_screen.h"

#include <imgui_internal.h>

#include <map>
#include <optional>
#include <string>
#include <vector>

namespace caliper_host {

class InstrumentLoader;
struct BuiltInDemo;

class ProjectTabs {
public:
    // What a person asked for on the strip this frame.
    struct Request {
        std::string open;                                  // a tab to open
        std::optional<LandingScreen::FileAction> action;   // a file action from a tab's menu ...
        std::string action_id;                             // ... on this instrument
        bool new_instrument = false;                       // the "+" at the strip's end
    };

    void refresh(const InstrumentLoader& loader, const BuiltInDemo* demo);
    // The strip, when the project has an instrument: `rows` are the saved
    // instruments' marks (original, read-only), null while they load;
    // `current_dirty` says that the open instrument has unsaved changes, the
    // only one that can; `new_instrument` shows the "+".
    Request draw(const std::string& current, bool busy, std::map<std::string, ImRect>& items,
                 const LandingScreen::SavedRows* rows, bool current_dirty, bool new_instrument);
    // Whether the project has no saved instrument, so its page says so.
    bool empty() const { return tabs_.empty(); }
    // The first tab that opens, "" for none: the one a project opens on when
    // its session had none open.
    std::string first_available() const;
    // A tab's marks as its strip shows them, "Original", "unsaved" or both
    // joined by " · ", "" for none (the hidden input driver's `tab marks`).
    std::string marks(const std::string& id) const;
    // The visible, enabled tab under the pointer in the last draw.
    const std::string& hovered_item() const { return hovered_item_; }
    // Whether the strip has a tab of that workspace id, and the tabs' ids in
    // their order, joined by commas (the driver's `tabs`).
    bool has(const std::string& id) const;
    // The tab of `id` opens: its instrument loaded (READY or ACTIVE). A tab
    // that does not load is disabled, with its reason in the tooltip.
    bool available(const std::string& id) const;
    std::string ids() const;

    // The tab's Original tooltip: what an original is and what it takes to
    // change it.
    static constexpr const char* kOriginalNote = "Original. Make a copy to rename or remove it.";

private:
    struct Tab {
        std::string id, name, refusal;
        bool available;
        bool demo;
    };
    std::vector<Tab> tabs_;
    std::map<std::string, std::string> marks_;   // the last strip's marks, by tab id
    std::string last_current_, hovered_item_;
    bool order_changed_ = false;
    bool sync_selection_ = true;
};

}  // namespace caliper_host
