#if CALIPER_WITH_BUILDER
#include "pages/project_tabs.h"
#include "demo_workspace.h"
#include "instrument_loader.h"
#include "ui_piece/ui_imgui.h"
#include "ui/sternbild_theme.h"

#include <algorithm>

namespace caliper_host {

void draw_project_loading(const ImRect& area, const caliper::SourceGate& gate) {
    ImGui::SetCursorScreenPos(area.Min);
    // This last child covers the panel children and takes their mouse input while they load.
    ImGui::BeginChild("##project-loading", area.GetSize(), ImGuiChildFlags_None,
                      ImGuiWindowFlags_NoScrollbar | ImGuiWindowFlags_NoScrollWithMouse);
    caliper_ui::draw_ui_loading_state(area.Min, area.Max, gate, caliper_ui::sternbild_ui_look());
    ImGui::EndChild();
}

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

std::string ProjectTabs::draw(const std::string& current, bool busy, std::map<std::string, ImRect>& items) {
    if (tabs_.empty() || (tabs_.size() == 1 && !tabs_.front().demo)) return {};
    std::string target, visible;
    if (current != last_current_) sync_selection_ = true;
    last_current_ = current;
    sternbild::control_bar_begin();
    if (ImGui::IsWindowAppearing()) sync_selection_ = true;
    if (ImGui::BeginTabBar("Project instruments", ImGuiTabBarFlags_FittingPolicyScroll | ImGuiTabBarFlags_TabListPopupButton)) {
        if (order_changed_) {
            // ImGui retains the old layout when a title change moves an existing tab.
            auto* bar = ImGui::GetCurrentContext()->CurrentTabBar;
            while (!bar->Tabs.empty()) ImGui::TabBarRemoveTab(bar, bar->Tabs.back().ID);
            order_changed_ = false;
        }
        for (const auto& tab : tabs_) {
            const bool selected = tab.id == current;
            const bool enabled = tab.available && !busy;
            const auto label = tab.name + "###project-tab-" + tab.id;
            ImGui::PushStyleColor(ImGuiCol_Text, sternbild::row_text(selected));
            ImGui::BeginDisabled(!enabled);
            const auto flags = selected && sync_selection_ ? ImGuiTabItemFlags_SetSelected : ImGuiTabItemFlags_None;
            if (ImGui::BeginTabItem(label.c_str(), nullptr, flags)) {
                visible = tab.id;
                ImGui::EndTabItem();
            }
            const bool clicked = ImGui::IsItemClicked();
            ImGui::EndDisabled();
            ImGui::PopStyleColor();
            const ImRect rect(ImGui::GetItemRectMin(), ImGui::GetItemRectMax());
            if (rect.GetWidth() > 0 && ImGui::IsItemVisible()) {
                items["tab:" + tab.id] = rect;
                if (selected) items["selected-tab:" + tab.id] = rect;
            }
            if (!tab.available && ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled))
                ImGui::SetTooltip("%s", tab.refusal.c_str());
            const bool picked_from_list = !sync_selection_ && visible == tab.id && !current.empty();
            if (enabled && !selected && (clicked || picked_from_list)) target = tab.id;
        }
        ImGui::EndTabBar();
    }
    // Restore the displayed tab while the command or the save question is pending.
    sync_selection_ = !target.empty() || busy || (!current.empty() && visible != current);
    sternbild::control_bar_end();
    return target;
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
