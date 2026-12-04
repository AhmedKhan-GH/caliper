#if CALIPER_WITH_BUILDER
#include "pages/project_tabs.h"
#include "instrument_loader.h"
#include "ui_piece/ui_imgui.h"
#include "ui/sternbild_theme.h"

namespace caliper_host {

void draw_project_loading(const ImRect& area, const caliper::SourceGate& gate) {
    ImGui::SetCursorScreenPos(area.Min);
    // This last child covers the panel children and takes their mouse input while they load.
    ImGui::BeginChild("##project-loading", area.GetSize(), ImGuiChildFlags_None,
                      ImGuiWindowFlags_NoScrollbar | ImGuiWindowFlags_NoScrollWithMouse);
    caliper_ui::draw_ui_loading_state(area.Min, area.Max, gate, caliper_ui::sternbild_ui_look());
    ImGui::EndChild();
}

void ProjectTabs::refresh(const InstrumentLoader& loader) {
    tabs_.clear();
    sync_selection_ = true;
    for (int i = 0; i < loader.count(); ++i) {
        const auto& entry = loader.at(i);
        const auto id = loader.saved_id(entry);
        if (id.empty()) continue;
        const bool available = entry.status == InstrumentStatus::Ready || entry.status == InstrumentStatus::Active;
        tabs_.push_back({id, entry.manifest.name, entry.status_text, available, entry.manifest.tag == "Demo"});
    }
}

std::string ProjectTabs::draw(const std::string& current, bool busy, std::map<std::string, ImRect>& items) {
    if (tabs_.empty() || (tabs_.size() == 1 && !tabs_.front().demo)) return {};
    std::string target, visible;
    if (current != last_current_) sync_selection_ = true;
    last_current_ = current;
    sternbild::control_bar_begin();
    if (ImGui::IsWindowAppearing()) sync_selection_ = true;
    const bool keys = !busy && !ImGui::GetIO().WantTextInput &&
        !ImGui::IsPopupOpen(nullptr, ImGuiPopupFlags_AnyPopupId | ImGuiPopupFlags_AnyPopupLevel);
    if (ImGui::BeginTabBar("Project instruments", ImGuiTabBarFlags_FittingPolicyScroll | ImGuiTabBarFlags_TabListPopupButton)) {
        for (size_t i = 0; i < tabs_.size(); ++i) {
            const auto& tab = tabs_[i];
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
            // The numbered shortcuts use the nine nonzero digit keys.
            const bool shortcut = keys && i <= ImGuiKey_9 - ImGuiKey_1 &&
                ImGui::IsKeyChordPressed(ImGuiMod_Ctrl | (ImGuiKey_1 + static_cast<int>(i)));
            const bool picked_from_list = !sync_selection_ && visible == tab.id && !current.empty();
            if (enabled && !selected && (clicked || shortcut || picked_from_list)) target = tab.id;
        }
        ImGui::EndTabBar();
    }
    // Restore the displayed tab while the command or the save question is pending.
    sync_selection_ = !target.empty() || busy || (!current.empty() && visible != current);
    sternbild::control_bar_end();
    return target;
}

}  // namespace caliper_host
#endif
