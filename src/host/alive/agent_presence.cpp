#include "alive/agent_presence.h"

#include <string_view>

namespace caliper_alive {

namespace {

using caliper_builder::CommandOrigin;
using caliper_builder::PendingApproval;
using caliper_host::ChatHeader;
using caliper_host::ChatItem;
using caliper_host::ChatState;

constexpr const char* kMiddleDot = " \xC2\xB7 ";

ChatState parse_header_state(const ChatHeader& header) {
    const std::string_view state = header.state;
    if (state == "no_agent" || state.empty()) return ChatState::no_agent;
    if (state == "none") return header.agent.empty() ? ChatState::no_agent : ChatState::idle;
    if (state == "idle") return ChatState::idle;
    if (state == "starting") return ChatState::starting;
    if (state == "ready") return ChatState::ready;
    if (state == "running") return ChatState::running;
    if (state == "cancelling") return ChatState::cancelling;
    if (state == "needs_login") return ChatState::needs_login;
    if (state == "exited") return ChatState::exited;
    if (state == "failed") return ChatState::failed;
    return ChatState::no_agent;
}

bool state_allows_open_turn_items(ChatState state) {
    switch (state) {
        case ChatState::no_agent:
        case ChatState::needs_login:
        case ChatState::exited:
        case ChatState::failed:
            return false;
        case ChatState::idle:
        case ChatState::starting:
        case ChatState::ready:
        case ChatState::running:
        case ChatState::cancelling:
            return true;
    }
    return false;
}

bool tool_is_active(const ChatItem& item) {
    if (item.kind != ChatItem::Kind::tool) return false;
    const std::string_view status = item.tool.status;
    return status == "in_progress" || status == "pending" || status.empty();
}

std::string approval_target_of(const ChatItem& item) {
    if (!item.command.empty()) return item.command;
    if (!item.tool.title.empty()) return item.tool.title;
    return item.kind == ChatItem::Kind::approval ? "command" : "tool";
}

AgentPresenceSnapshot make_waiting_approval(std::string agent_title, std::string target) {
    AgentPresenceSnapshot snap;
    snap.kind = AgentActivityKind::waiting_approval;
    snap.agent_title = std::move(agent_title);
    snap.active_target = std::move(target);
    snap.text = "Waiting for approval" + std::string(kMiddleDot) + snap.active_target;
    snap.active = true;
    snap.attention_needed = true;
    return snap;
}

}  // namespace

AgentPresenceSnapshot summarize_agent_presence(
    const ChatHeader& header,
    const std::vector<ChatItem>& items,
    const std::vector<PendingApproval>& pending_approvals) {
    const ChatState state = parse_header_state(header);

    // Priority 1: Pending command approval from the agent origin or an unanswered
    // permission/approval item in the active turn.
    for (auto it = pending_approvals.rbegin(); it != pending_approvals.rend(); ++it) {
        if (it->invocation.origin != CommandOrigin::agent) continue;
        std::string target = !it->invocation.name.empty()
                                 ? it->invocation.name
                                 : (!it->summary.empty() ? it->summary : std::string("command"));
        return make_waiting_approval(header.agent, std::move(target));
    }

    if (state_allows_open_turn_items(state)) {
        for (auto it = items.rbegin(); it != items.rend(); ++it) {
            if (it->kind == ChatItem::Kind::person || it->kind == ChatItem::Kind::stop) break;
            if ((it->kind == ChatItem::Kind::permission || it->kind == ChatItem::Kind::approval) &&
                it->answer.empty()) {
                return make_waiting_approval(header.agent, approval_target_of(*it));
            }
        }
    }

    AgentPresenceSnapshot snap;
    snap.agent_title = header.agent;

    // Priority 2: Terminal, fault, startup, shutdown, and idle states.
    switch (state) {
        case ChatState::no_agent:
            snap.kind = AgentActivityKind::none;
            snap.text.clear();
            return snap;
        case ChatState::needs_login:
            snap.kind = AgentActivityKind::needs_login;
            snap.text = "Agent needs login";
            snap.attention_needed = true;
            return snap;
        case ChatState::failed:
            snap.kind = AgentActivityKind::failed;
            snap.text = "Agent failed";
            snap.attention_needed = true;
            return snap;
        case ChatState::exited:
            snap.kind = AgentActivityKind::exited;
            snap.text = "Agent exited";
            return snap;
        case ChatState::starting:
            snap.kind = AgentActivityKind::starting;
            snap.text = "Starting agent";
            snap.active = true;
            return snap;
        case ChatState::cancelling:
            snap.kind = AgentActivityKind::cancelling;
            snap.text = "Stopping agent";
            snap.active = true;
            return snap;
        case ChatState::idle:
        case ChatState::ready:
            snap.kind = AgentActivityKind::idle;
            snap.text = "Agent idle";
            return snap;
        case ChatState::running:
            break;
    }

    // Priority 3: Active running turn.
    snap.active = true;
    if (header.stalled) {
        snap.kind = AgentActivityKind::stalled;
        snap.text = "Agent stalled";
        snap.attention_needed = true;
        return snap;
    }

    // Scan current turn (newest to oldest, stopping at person or stop) for an active tool.
    const ChatItem* newest_in_turn = nullptr;
    for (auto it = items.rbegin(); it != items.rend(); ++it) {
        if (it->kind == ChatItem::Kind::person || it->kind == ChatItem::Kind::stop) break;
        if (!newest_in_turn) newest_in_turn = &*it;
        if (tool_is_active(*it)) {
            if (!it->command.empty()) {
                snap.kind = AgentActivityKind::running_command;
                snap.active_target = it->command;
                snap.text = "Running " + it->command;
            } else {
                snap.kind = AgentActivityKind::running_tool;
                snap.active_target = !it->tool.title.empty() ? it->tool.title : std::string("tool");
                snap.text = "Running " + snap.active_target;
            }
            return snap;
        }
    }

    if (newest_in_turn) {
        if (newest_in_turn->kind == ChatItem::Kind::thought) {
            snap.kind = AgentActivityKind::thinking;
            snap.text = "Thinking";
            return snap;
        }
        if (newest_in_turn->kind == ChatItem::Kind::agent) {
            snap.kind = AgentActivityKind::writing_reply;
            snap.text = "Writing reply";
            return snap;
        }
    }

    snap.kind = AgentActivityKind::working;
    snap.text = "Working";
    return snap;
}

}  // namespace caliper_alive
