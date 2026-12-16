#if CALIPER_WITH_BUILDER
#include "pages/project_tabs.h"
#include "demo_workspace.h"
#include "instrument_loader.h"
#include "ui/sternbild_theme.h"
#include "alive/alive_host.h"

#include <algorithm>

namespace caliper_host {

void ProjectTabs::refresh(const InstrumentLoader& loader, const BuiltInDemo* demo) {
    std::vector<Tab> next;
    sync_selection_ = true;
    for (int i = 0; i < loader.count(); ++i) {
        const auto& entry = loader.at(i);
        const auto id = loader.saved_id(entry);
        if (id.empty()) continue;
        const bool available = entry.status == InstrumentStatus::Ready || entry.status == InstrumentStatus::Active;
        next.push_back({id, entry.manifest.name, entry.status_text, available, demo || entry.manifest.tag == "Demo"});
    }
    if (demo) {
        const auto& ids = demo->part_ids;
        auto position = [&](const Tab& tab) { return std::find(ids.begin(), ids.end(), tab.id); };
        std::stable_sort(next.begin(), next.end(), [&](const Tab& a, const Tab& b) { return position(a) < position(b); });
    }
    if (!std::equal(next.begin(), next.end(), tabs_.begin(), tabs_.end(),
                    [](const Tab& a, const Tab& b) { return a.id == b.id; }))
        order_changed_ = true;
    tabs_ = std::move(next);
}

ProjectTabs::Request ProjectTabs::draw(const std::string& current, bool busy, std::map<std::string, ImRect>& items,
                                       const LandingScreen::SavedRows* rows, bool current_dirty, bool new_instrument) {
    marks_.clear();
    // A project with one instrument shows its tab too, as JetBrains, VS Code
    // and Xcode show a single editor tab, so the "+" is always at hand.
    if (tabs_.empty()) return {};
    Request request;
    std::string target, visible;
    // ImGui selects a tab on a right click, to mark its menu's target. The
    // menu does not open the instrument (VS Code's tab menu acts on its tab
    // and leaves the editor that shows), so the strip goes back to the
    // current tab after it.
    bool menu_click = false;
    if (current != last_current_) sync_selection_ = true;
    last_current_ = current;
    sternbild::control_bar_begin();
    if (ImGui::IsWindowAppearing()) sync_selection_ = true;
    // The overline marks the visible tab. The strip scrolls when tabs overflow,
    // and ⌘1–⌘9 reach the first nine.
    const bool bar = ImGui::BeginTabBar("Project instruments", ImGuiTabBarFlags_FittingPolicyScroll |
                                                               ImGuiTabBarFlags_DrawSelectedOverline);
    if (bar) {
        // Keep the current tab and its title legible while a load disables the strip.
        constexpr float kDisabledTabAlpha = 0.75f;
        ImGui::PushStyleVar(ImGuiStyleVar_DisabledAlpha, kDisabledTabAlpha);
        if (order_changed_) {
            // ImGui retains the old layout when a title change moves an existing tab.
            auto* bar = ImGui::GetCurrentContext()->CurrentTabBar;
            while (!bar->Tabs.empty()) ImGui::TabBarRemoveTab(bar, bar->Tabs.back().ID);
            order_changed_ = false;
        }
        for (size_t i = 0; i < tabs_.size(); ++i) {
            const auto& tab = tabs_[i];
            const bool selected = tab.id == current;
            const bool enabled = tab.available && !busy;
            const auto label = tab.name + "###project-tab-" + tab.id;
            const LandingScreen::SavedRow* row = nullptr;
            if (rows) {
                const auto it = rows->find(tab.id);
                if (it != rows->end()) row = &it->second;
            }
            const bool dirty = selected && current_dirty;
            const bool read_only = row && row->read_only;
            std::string marks;
            if (row && row->original) marks = "Original";
            if (dirty) marks += marks.empty() ? "unsaved" : " \xc2\xb7 unsaved";
            marks_[tab.id] = marks;
            const auto tab_alive = caliper_alive::host_tab_activity(tab.id, selected);
            const bool show_unread = !selected && tab_alive.has_unread_data;
            const bool show_loss = tab_alive.has_snapshot_loss;
            const bool has_alive_mark = show_unread || show_loss;
            const std::string tab_label = has_alive_mark
                ? tab.name + (show_unread && show_loss ? "     " : "   ") +
                      "###project-tab-" + tab.id
                : label;
            if (selected) ImGui::PushStyleColor(ImGuiCol_TabHovered, sternbild::col::selection_surface);
            ImGui::BeginDisabled(!enabled);
            ImGuiTabItemFlags flags = selected && sync_selection_ ? ImGuiTabItemFlags_SetSelected : ImGuiTabItemFlags_None;
            if (dirty) flags |= ImGuiTabItemFlags_UnsavedDocument;
            if (ImGui::BeginTabItem(tab_label.c_str(), nullptr, flags)) {
                visible = tab.id;
                ImGui::EndTabItem();
            }
            const bool clicked = ImGui::IsItemClicked();
            if (ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenBlockedByPopup) &&
                (ImGui::IsMouseClicked(ImGuiMouseButton_Right) || ImGui::IsMouseReleased(ImGuiMouseButton_Right)))
                menu_click = true;
            ImGui::EndDisabled();
            if (selected) ImGui::PopStyleColor();
            const ImRect rect(ImGui::GetItemRectMin(), ImGui::GetItemRectMax());
            if (has_alive_mark && rect.GetWidth() > 0 && ImGui::IsItemVisible()) {
                const float label_end_x =
                    rect.Min.x + ImGui::GetStyle().FramePadding.x + ImGui::CalcTextSize(tab.name.c_str()).x;
                caliper_alive::draw_host_tab_marks(rect, label_end_x, tab.id, selected);
            }
            if (rect.GetWidth() > 0 && ImGui::IsItemVisible()) {
                items["tab:" + tab.id] = rect;
                if (selected) items["selected-tab:" + tab.id] = rect;
            }
            const char* note = !tab.available ? tab.refusal.c_str() : row && row->original ? kOriginalNote : nullptr;
            if (enabled && i <= ImGuiKey_9 - ImGuiKey_1 && ImGui::IsItemVisible()) {
#ifdef __APPLE__
                char shortcut[] = "Cmd+1";
#else
                char shortcut[] = "Ctrl+1";
#endif
                shortcut[sizeof(shortcut) - 2] = static_cast<char>('1' + i);
                sternbild::item_help(shortcut, note);
            } else {
                sternbild::item_help(nullptr, note);
            }
            // The tab's menu: the instrument's file actions, as the start
            // screen's Inspector offered them, with their own dialogs and
            // confirmations (instrument_actions.h); a tab not yet in the last
            // list has them too, and the dialog refuses what its files do not allow.
            if (tab.available) caliper_alive::draw_host_tab_loss_tooltip(tab.id, selected);
            ImGui::PushID(tab.id.c_str());
            if (enabled && ImGui::BeginPopupContextItem("##tab_menu")) {
                auto item = [&](const char* text, const char* name, LandingScreen::FileAction action) {
                    if (ImGui::MenuItem(text)) {
                        request.action = action;
                        request.action_id = tab.id;
                    }
                    items[std::string("tab-menu:") + name] = ImRect(ImGui::GetItemRectMin(), ImGui::GetItemRectMax());
                };
                // Each item opens a dialog or asks first, so each ends with an
                // ellipsis, and Remove stands apart (macOS menus: Finder, Xcode).
                item("Open as Copy\xe2\x80\xa6", "open-copy", LandingScreen::FileAction::open_copy);
                item("Duplicate\xe2\x80\xa6", "duplicate", LandingScreen::FileAction::duplicate);
                if (!read_only) {
                    item("Rename\xe2\x80\xa6", "rename", LandingScreen::FileAction::rename);
                    ImGui::Separator();
                    item("Remove\xe2\x80\xa6", "remove", LandingScreen::FileAction::remove);
                }
                sternbild::menu_end();
                ImGui::EndPopup();
            }
            ImGui::PopID();
            const bool picked_from_list = !sync_selection_ && visible == tab.id && !current.empty();
            if (enabled && !selected && (clicked || picked_from_list)) target = tab.id;
        }
        // New Instrument at the strip's end (VS Code, JetBrains, Chrome).
        if (new_instrument) {
            ImGui::BeginDisabled(busy);
            if (ImGui::TabItemButton("+", ImGuiTabItemFlags_Trailing | ImGuiTabItemFlags_NoTooltip))
                request.new_instrument = true;
            ImGui::EndDisabled();
            sternbild::item_help(busy ? nullptr : "F3", "New Instrument");
            items["tab:new"] = ImRect(ImGui::GetItemRectMin(), ImGui::GetItemRectMax());
        }
        ImGui::PopStyleVar();
        ImGui::EndTabBar();
    }
    // Restore the displayed tab while the command or the save question is pending.
    sync_selection_ = menu_click || !target.empty() || busy || (!current.empty() && visible != current);
    sternbild::control_bar_end();
    request.open = target;
    return request;
}

std::string ProjectTabs::first_available() const {
    for (const auto& tab : tabs_)
        if (tab.available) return tab.id;
    return {};
}

bool ProjectTabs::has(const std::string& id) const {
    return std::any_of(tabs_.begin(), tabs_.end(), [&](const Tab& tab) { return tab.id == id; });
}

bool ProjectTabs::available(const std::string& id) const {
    return std::any_of(tabs_.begin(), tabs_.end(), [&](const Tab& tab) { return tab.id == id && tab.available; });
}

std::string ProjectTabs::ids() const {
    std::string out;
    for (const auto& tab : tabs_) out += (out.empty() ? "" : ",") + tab.id;
    return out;
}

std::string ProjectTabs::marks(const std::string& id) const {
    const auto it = marks_.find(id);
    return it == marks_.end() ? std::string() : it->second;
}

std::string ProjectTabs::shortcut(const std::string& current) const {
    if (tabs_.size() < 2 || ImGui::GetInputTextState(ImGui::GetActiveID()) || ImGui::GetIO().WantTextInput ||
        ImGui::IsPopupOpen(nullptr, ImGuiPopupFlags_AnyPopupId | ImGuiPopupFlags_AnyPopupLevel)) return {};
    for (size_t i = 0; i < tabs_.size() && i <= ImGuiKey_9 - ImGuiKey_1; ++i) {
        if (tabs_[i].available && tabs_[i].id != current &&
            ImGui::IsKeyChordPressed(ImGuiMod_Ctrl | (ImGuiKey_1 + static_cast<int>(i))))
            return tabs_[i].id;
    }
    return {};
}

}  // namespace caliper_host
#endif
