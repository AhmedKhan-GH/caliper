#pragma once

#include "builder/chat_conversation.h"
#include "builder/side_chat.h"

#include <caliper_builder/commands/approval.h>

#include <string>
#include <vector>

namespace caliper_alive {

enum class AgentActivityKind {
    none,
    idle,
    starting,
    waiting_approval,
    running_command,
    running_tool,
    thinking,
    writing_reply,
    working,
    cancelling,
    stalled,
    needs_login,
    exited,
    failed,
};

struct AgentPresenceSnapshot {
    AgentActivityKind kind = AgentActivityKind::none;
    std::string agent_title;
    std::string active_target;
    std::string text;
    bool active = false;
    bool attention_needed = false;
};

AgentPresenceSnapshot summarize_agent_presence(
    const caliper_host::ChatHeader& header,
    const std::vector<caliper_host::ChatItem>& items,
    const std::vector<caliper_builder::PendingApproval>& pending_approvals = {});

inline AgentPresenceSnapshot summarize_agent_presence(
    const caliper_host::SideChat& chat,
    const std::vector<caliper_builder::PendingApproval>& pending_approvals = {}) {
    return summarize_agent_presence(chat.header(), chat.items(), pending_approvals);
}

}  // namespace caliper_alive
