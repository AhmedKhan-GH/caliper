#include "builder/builder_pane.h"

#include <caliper_builder/blueprint/format.h>
#include <imgui.h>

#include <cstdio>

namespace caliper_host {

using nlohmann::json;
namespace bp = caliper_builder::blueprint;

bool BuilderPane::run_piece_command(const char* name, json args, json* result) {
    if (blocked()) return false;
    caliper_builder::CommandInvocation command;
    command.name = name;
    command.args = std::move(args);
    auto reply = send(std::move(command), {}, {});
    if (!reply.ok) return refuse(reply.error);
    error_ = {};
    if (result) *result = std::move(reply.result);
    update();
    return true;
}

bool BuilderPane::show_piece_source(const json& pin, json& piece) {
    json result;
    if (!run_piece_command("piece.show", pin, &result)) return false;
    piece = std::move(result.at("piece"));
    return true;
}

bool BuilderPane::fork_piece(json pin, const std::string& name) {
    pin["as"] = name;
    return run_piece_command("piece.copy", std::move(pin));
}

bool BuilderPane::new_piece_version(const json& pin, json piece) {
    piece["name"] = pin.at("name");
    piece.erase("hash");
    piece.erase("version");
    return run_piece_command("piece.update", {{"piece", std::move(piece)}, {"base_version", pin.at("version")}});
}

bool BuilderPane::remove_piece(const json& pin) {
    return run_piece_command("piece.remove", pin);
}

void BuilderPane::draw_piece_actions() {
    static constexpr const char* titles[] = {"Show Source", "Fork", "New Version", "Remove"};
    bool chosen = false;
    if (ImGui::BeginPopup("Piece Actions")) {
        const bool workspace = piece_menu_pin_.at("from") == "workspace";
        for (auto action : {PieceAction::source, PieceAction::fork, PieceAction::version, PieceAction::remove}) {
            const bool enabled = workspace || action == PieceAction::source || action == PieceAction::fork;
            if (ImGui::MenuItem(titles[static_cast<int>(action)], nullptr, false, enabled)) {
                piece_action_ = action;
                chosen = true;
            }
        }
        ImGui::EndPopup();
    }
    const auto title = titles[static_cast<int>(piece_action_)];
    if (chosen) {
        if (piece_action_ == PieceAction::source || piece_action_ == PieceAction::version) {
            if (!show_piece_source(piece_menu_pin_, piece_dialog_source_)) return;
            const auto parsed = bp::piece_from_json_value(piece_dialog_source_);
            piece_dialog_manifest_ = bp::piece_to_toml(parsed.piece);
        } else if (piece_action_ == PieceAction::fork) {
            const std::string name = piece_menu_pin_.at("name");
            const std::string suffix = "_copy";
            const std::string proposed = name.substr(0, bp::piece_limits::kNameMax - suffix.size()) + suffix;
            std::snprintf(piece_fork_name_, sizeof piece_fork_name_, "%s", proposed.c_str());
        }
        error_ = {};
        ImGui::OpenPopup(title);
    }
    if (!ImGui::BeginPopupModal(title, nullptr, ImGuiWindowFlags_AlwaysAutoResize)) return;
    const auto& pin = piece_menu_pin_;
    ImGui::Text("%s @ %u (%s)", pin.at("name").get_ref<const std::string&>().c_str(),
                pin.at("version").get<unsigned>(), pin.at("from").get_ref<const std::string&>().c_str());
    bool done = false;
    if (piece_action_ == PieceAction::fork) {
        ImGui::InputText("Workspace name", piece_fork_name_, sizeof piece_fork_name_);
        if (ImGui::Button("Create Fork")) done = fork_piece(pin, piece_fork_name_);
    } else if (piece_action_ == PieceAction::remove) {
        ImGui::TextUnformatted("Remove this version from the workspace?");
        if (ImGui::Button("Remove Version")) done = remove_piece(pin);
    } else {
        const bool edit = piece_action_ == PieceAction::version;
        if (ImGui::BeginTabBar("Source files")) {
            auto file_tab = [&](const char* filename, std::string& source, bool replace) {
                if (!ImGui::BeginTabItem(filename)) return;
                const auto avail = ImGui::GetIO().DisplaySize;
                ImGui::BeginChild("Source", ImVec2(avail.x * 0.55f, avail.y * 0.45f),
                                  ImGuiChildFlags_Borders, ImGuiWindowFlags_HorizontalScrollbar);
                ImGui::TextUnformatted(source.data(), source.data() + source.size());
                ImGui::EndChild();
                if (ImGui::Button("Copy Source")) ImGui::SetClipboardText(source.c_str());
                if (replace) {
                    ImGui::SameLine();
                    if (ImGui::Button("Use Clipboard")) {
                        if (const char* text = ImGui::GetClipboardText()) source = text;
                    }
                }
                ImGui::EndTabItem();
            };
            file_tab("piece.toml", piece_dialog_manifest_, false);
            if (auto files = piece_dialog_source_.find("files"); files != piece_dialog_source_.end()) {
                for (auto& [part, source] : files->items()) {
                    const auto file = part == "ui" ? "ui.luau" : part + ".wgsl";
                    file_tab(file.c_str(), source.get_ref<std::string&>(), edit);
                }
            }
            ImGui::EndTabBar();
        }
        if (edit && ImGui::Button("Create Version")) done = new_piece_version(pin, piece_dialog_source_);
    }
    if (error_) ImGui::TextWrapped("%s", error_.message.c_str());
    if (ImGui::Button(piece_action_ == PieceAction::source ? "Close" : "Cancel") || done)
        ImGui::CloseCurrentPopup();
    ImGui::EndPopup();
}

}  // namespace caliper_host
