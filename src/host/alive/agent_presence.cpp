#include "alive/agent_presence.h"

#include <cctype>
#include <string_view>

namespace caliper_alive {

namespace {

using caliper_builder::CommandOrigin;
using caliper_builder::PendingApproval;
using caliper_host::ChatHeader;
using caliper_host::ChatItem;
using caliper_host::ChatState;

std::string normalize_lower(std::string_view raw) {
    std::size_t start = 0;
    std::size_t end = raw.size();
    while (start < end && std::isspace(static_cast<unsigned char>(raw[start]))) ++start;
    while (end > start && std::isspace(static_cast<unsigned char>(raw[end - 1]))) --end;

    std::string out;
    out.reserve(end - start);
    for (std::size_t i = start; i < end; ++i) {
        out.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(raw[i]))));
    }
    return out;
}

bool starts_with_sv(std::string_view s, std::string_view prefix) {
    return s.size() >= prefix.size() && s.substr(0, prefix.size()) == prefix;
}

std::string pick_phrase(bool for_approval, const char* active_phrase, const char* approval_phrase) {
    return for_approval ? std::string(approval_phrase) : std::string(active_phrase);
}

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
    if (!item.tool.kind.empty()) return item.tool.kind;
    return item.kind == ChatItem::Kind::approval ? "command" : "tool";
}

AgentPresenceSnapshot make_waiting_approval(std::string agent_title,
                                            std::string target,
                                            std::string_view acp_kind) {
    AgentPresenceSnapshot snap;
    snap.kind = AgentActivityKind::waiting_approval;
    snap.agent_title = std::move(agent_title);
    snap.active_target = std::move(target);
    snap.text = describe_agent_action_plain(snap.active_target, acp_kind, /*for_approval=*/true);
    snap.active = true;
    snap.attention_needed = true;
    return snap;
}

}  // namespace

std::string describe_agent_action_plain(std::string_view command_or_tool,
                                        std::string_view acp_kind,
                                        bool for_approval) {
    const std::string cmd = normalize_lower(command_or_tool);
    const std::string kind = normalize_lower(acp_kind);

    // 1. Caliper command families (exact or dotted-prefix matches).
    if (cmd == "blueprint.set_text" ||
        cmd == "panel.create" || cmd == "panel.patch" || cmd == "panel.remove" ||
        cmd == "source.add" || cmd == "source.patch" || cmd == "source.remove" ||
        cmd == "layout.place" || cmd == "layout.set" || cmd == "layout.lock" ||
        cmd == "control.create" || cmd == "control.patch" || cmd == "control.remove" ||
        cmd == "state.create" || cmd == "state.patch" || cmd == "state.remove" ||
        cmd == "entity.set" || cmd == "entity.remove" ||
        cmd == "annotation.set" || cmd == "annotation.remove" ||
        cmd == "preview.commit" || cmd == "camera.save") {
        return pick_phrase(for_approval,
                           "Editing the instrument",
                           "Waiting for approval to edit the instrument");
    }

    if (cmd == "run.start" || cmd == "run.fork") {
        return pick_phrase(for_approval,
                           "Starting a run",
                           "Waiting for approval to start a run");
    }

    if (cmd == "run.pause") {
        return pick_phrase(for_approval,
                           "Pausing the run",
                           "Waiting for approval to pause the run");
    }

    if (cmd == "run.stop" || cmd == "app.stop_instrument") {
        return pick_phrase(for_approval,
                           "Stopping the run",
                           "Waiting for approval to stop the run");
    }

    if (cmd == "run.set_param" || cmd == "run.action") {
        return pick_phrase(for_approval,
                           "Adjusting run controls",
                           "Waiting for approval to adjust run controls");
    }

    if (cmd == "program.create" || cmd == "program.patch" || cmd == "program.remove" ||
        starts_with_sv(cmd, "piece.")) {
        return pick_phrase(for_approval,
                           "Editing instrument pieces",
                           "Waiting for approval to edit instrument pieces");
    }

    if (cmd == "instrument.save" || cmd == "instrument.copy" ||
        cmd == "instrument.rename" || cmd == "instrument.remove") {
        return pick_phrase(for_approval,
                           "Saving the instrument",
                           "Waiting for approval to save the instrument");
    }

    if (cmd == "blueprint.new" || cmd == "blueprint.open" ||
        cmd == "instrument.open" || cmd == "app.launch") {
        return pick_phrase(for_approval,
                           "Opening an instrument",
                           "Waiting for approval to open an instrument");
    }

    if (cmd == "run.eval" || cmd == "patch.sweep" ||
        starts_with_sv(cmd, "trace.") || starts_with_sv(cmd, "intervene.")) {
        return pick_phrase(for_approval,
                           "Running model checks",
                           "Waiting for approval to run model checks");
    }

    if (cmd == "data.import" ||
        cmd == "loader.create" || cmd == "loader.update" ||
        cmd == "loader.run" || cmd == "loader.delete") {
        return pick_phrase(for_approval,
                           "Loading workspace data",
                           "Waiting for approval to load workspace data");
    }

    if (starts_with_sv(cmd, "catalog.") || starts_with_sv(cmd, "feature.") ||
        cmd == "panel.render" || cmd == "panel.data" ||
        cmd == "blueprint.get" || cmd == "blueprint.validate" || cmd == "blueprint.check" ||
        cmd == "run.state" || cmd == "run.list" || cmd == "run.logs" ||
        cmd == "state.get" || cmd == "selection.get" || cmd == "cursor.get" || cmd == "camera.get" ||
        cmd == "app.info" || cmd == "app.instruments" ||
        cmd == "data.query" || cmd == "loader.list" || cmd == "loader.describe" ||
        cmd == "preview.begin" || cmd == "preview.diff" || cmd == "preview.discard" ||
        cmd == "instrument.list" || cmd == "review.status" || cmd == "capture.frame" ||
        cmd == "events.wait" || cmd == "program.status" || cmd == "program.read" ||
        cmd == "history.list" || cmd == "chat.get") {
        return pick_phrase(for_approval,
                           "Inspecting the instrument",
                           "Waiting for approval to inspect the instrument");
    }

    if (cmd == "state.set" || cmd == "control.set" || cmd == "selection.set" ||
        starts_with_sv(cmd, "cursor.") || cmd == "camera.set" ||
        cmd == "history.undo" || cmd == "history.redo" ||
        cmd == "chat.send" || cmd == "chat.cancel" || cmd == "chat.answer" ||
        cmd == "approval.decide") {
        return pick_phrase(for_approval,
                           "Updating the view",
                           "Waiting for approval to update the view");
    }

    // 2. ACP tool kinds.
    if (kind == "edit" || kind == "delete" || kind == "move") {
        return pick_phrase(for_approval,
                           "Editing files",
                           "Waiting for approval to edit files");
    }
    if (kind == "read" || kind == "search" || kind == "fetch") {
        return pick_phrase(for_approval,
                           "Reading files",
                           "Waiting for approval to read files");
    }
    if (kind == "execute") {
        return pick_phrase(for_approval,
                           "Running a command",
                           "Waiting for approval to run a command");
    }
    if (kind == "think") {
        return pick_phrase(for_approval, "Thinking", "Waiting for approval");
    }

    // 3. Generic tool-name fallbacks (never echo raw dotted IDs or shell strings).
    if (cmd == "edit" || cmd == "write" || cmd == "delete" || cmd == "move" ||
        cmd == "patch" || cmd == "apply_patch" || cmd == "str_replace" ||
        cmd == "write_file" || cmd == "edit_file" || cmd == "notebookedit" ||
        cmd == "file.write" || cmd == "file.edit" || cmd == "fs.write" || cmd == "fs.delete") {
        return pick_phrase(for_approval,
                           "Editing files",
                           "Waiting for approval to edit files");
    }
    if (cmd == "read" || cmd == "read_file" || cmd == "search" || cmd == "grep" ||
        cmd == "glob" || cmd == "find" || cmd == "fetch" || cmd == "webfetch" ||
        cmd == "websearch" || cmd == "file.read" || cmd == "fs.read" || cmd == "list_dir") {
        return pick_phrase(for_approval,
                           "Reading files",
                           "Waiting for approval to read files");
    }
    if (cmd == "execute" || cmd == "exec" || cmd == "shell" || cmd == "shell.exec" ||
        cmd == "bash" || cmd == "sh" || cmd == "zsh" || cmd == "terminal" ||
        cmd == "run_command" ||
        starts_with_sv(cmd, "shell.") || starts_with_sv(cmd, "terminal.")) {
        return pick_phrase(for_approval,
                           "Running a command",
                           "Waiting for approval to run a command");
    }
    if (cmd == "think") {
        return pick_phrase(for_approval, "Thinking", "Waiting for approval");
    }

    return pick_phrase(for_approval, "Working", "Waiting for approval");
}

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
        return make_waiting_approval(header.agent, std::move(target), {});
    }

    if (state_allows_open_turn_items(state)) {
        for (auto it = items.rbegin(); it != items.rend(); ++it) {
            if (it->kind == ChatItem::Kind::person || it->kind == ChatItem::Kind::stop) break;
            if ((it->kind == ChatItem::Kind::permission || it->kind == ChatItem::Kind::approval) &&
                it->answer.empty()) {
                return make_waiting_approval(header.agent, approval_target_of(*it), it->tool.kind);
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
                snap.text = describe_agent_action_plain(it->command, it->tool.kind, /*for_approval=*/false);
            } else {
                snap.kind = AgentActivityKind::running_tool;
                snap.active_target = !it->tool.title.empty() ? it->tool.title : it->tool.kind;
                snap.text = describe_agent_action_plain(snap.active_target, it->tool.kind, /*for_approval=*/false);
            }
            if (snap.text == "Thinking") {
                snap.kind = AgentActivityKind::thinking;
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
