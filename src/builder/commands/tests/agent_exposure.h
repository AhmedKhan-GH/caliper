#pragma once

#include <caliper_builder/commands/command_table.h>
#include <doctest/doctest.h>

#include <algorithm>
#include <array>
#include <set>
#include <string>
#include <string_view>

namespace caliper_builder::exposure_test {

inline constexpr std::array<std::string_view, 8> kAgentExcludedCommands{
    "approval.decide", "chat.answer", "chat.cancel", "chat.get", "chat.send", "history.redo", "history.undo", "page.snapshot",
};

inline bool excluded_from_agents(std::string_view name) {
    return std::find(kAgentExcludedCommands.begin(), kAgentExcludedCommands.end(), name) != kAgentExcludedCommands.end();
}

inline std::set<std::string> agent_commands() {
    std::set<std::string> commands;
    for (const CommandDescriptor& d : command_table())
        if (!excluded_from_agents(d.name)) commands.insert(d.name);
    CHECK(commands.size() == command_table().size() - kAgentExcludedCommands.size());
    return commands;
}

inline std::set<std::string> agent_tools() {
    std::set<std::string> tools{"tool_schema"};
    for (const std::string& name : agent_commands()) tools.insert(command_tool_name(name));
    return tools;
}

inline std::set<std::string> listed_names(const nlohmann::json& listing) {
    REQUIRE(listing.is_array());
    std::set<std::string> names;
    for (const auto& item : listing) CHECK(names.insert(item.at("name").get<std::string>()).second);
    return names;
}

}  // namespace caliper_builder::exposure_test
