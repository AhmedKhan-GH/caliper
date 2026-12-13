#pragma once
// ============================================================================
// chat_conversation.h: the side chat's conversation as data (side_chat.h).
// ChatItem is one item of the conversation as SideChat keeps it, ChatHeader
// is what the pane's header shows, and ChatSnapshot holds both as plain
// values that a second window can keep. The JSON forms here are those of the
// command chat.get (src/builder/commands/command_table.cpp), and chat_page()
// cuts one page of chat.get from a conversation.
//
// Change stamps. Each change of the conversation takes the next number of one
// counter, and the item that changed keeps that number (ChatItem::stamp). A
// reader keeps the stamp of its last read and asks for the items with a newer
// one. When the conversation drops its oldest items, the drop takes a stamp
// too (the trim stamp), and every item that stays takes a newer one. A reader
// whose stamp is older than the trim gets the whole conversation again,
// marked reset, because it cannot know which items went. A change of the
// header takes a stamp of its own, which no item keeps.
//
// Not in the data: the state of one window's view (a thought or a diff shown
// in full, the scroll, the menus, the input's text and its draft), and what
// only the agent's client needs (the permission request's id, the tool call's
// raw input and output, the journal seq of an APPLIED row, the turn's history
// id).
//
// Plain values and functions, with no thread of their own. This file uses the
// value types of acp_client.h and WidgetDiffLine, and calls no AcpClient and
// no ImGui code, so that the browser module can compile it. Nothing throws:
// the readers return false with the reason for a value of the wrong form.
// ============================================================================
#include "builder/diff_card.h"

#include <caliper_builder/acp/acp_client.h>

#include <nlohmann/json.hpp>

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace caliper_host {

struct ChatItem {
    enum class Kind { person, agent, thought, tool, plan, permission, approval, stop, notice, applied };
    Kind kind = Kind::agent;
    int turn = 0;
    std::string history_turn;  // person row: the token-scoped turn of this prompt
    std::uint64_t serial = 0;   // unique in the conversation and growing, also after its oldest items go
    std::uint64_t stamp = 0;    // the conversation's stamp of this item's last change
    std::string text;      // person, agent, thought: the text; stop, notice: the tag
    std::string detail;    // stop: the error code; notice: the error code or the exit status
    std::vector<std::string> chips;                 // person: the context sent with it
    std::vector<std::string> lines;                 // notice: the agent's stderr tail, its login methods
    caliper_builder::acp::ToolCallInfo tool;        // tool, permission: the call, updates merged
    std::string command;                            // tool, permission: the Caliper command, or ""
    std::vector<caliper_builder::acp::PlanEntry> plan;
    std::uint64_t permission = 0;
    std::vector<caliper_builder::acp::PermissionOption> options;   // the options offered
    std::string answer;    // permission: the option's name, or "withdrawn"; approval: its outcome (approved,
                           // denied, timed out, failed) or "decided"; "" while it waits; applied: "undone" or ""
    std::string diff;      // permission, tool: the unified diff of its diff content
    std::string diff_path; // the diff's file
    // permission: the compact diff of a blueprint file's edit (chat_compact_diff()),
    // empty for any other file, whose card shows the unified diff.
    std::vector<WidgetDiffLine> compact;
    std::string approval;  // approval: its id
    std::uint64_t seq = 0; // applied: the journal seq of the command that ran without a card
};

// "person", "agent", "thought", "tool", "plan", "permission", "approval",
// "stop", "notice", "applied"; false for another name.
const char* chat_item_kind_name(ChatItem::Kind kind);
bool chat_item_kind_from_name(const std::string& name, ChatItem::Kind* out);

// The chat's state, and its name in the header ("no_agent", "idle", ...).
enum class ChatState { no_agent, idle, starting, ready, running, cancelling, needs_login, exited, failed };
const char* chat_state_name(ChatState state);
// The state of a header's name. "none", the name before the chat is made, is
// idle: a window may send then, as chat.send makes the chat and starts its
// agent. False for another name.
bool chat_state_from_name(const std::string& name, ChatState* out);

// What the pane's header shows of the chat.
struct ChatHeader {
    std::string state = "none";   // chat_state_name() of the chat's state; "none" before the chat is made
    std::string agent;             // the chosen agent's name, or ""
    std::string version;           // its version, or ""
    std::string agent_mode;        // the agent's own mode id, or ""
    std::string tag;               // the state's tag (RUNNING, STALLED, ...), or ""
    bool stalled = false;          // a turn runs and the agent has been silent past its limit
    std::string note;              // the GPU note ("Shared GPU"), or ""
    std::string caliper_mode;      // Caliper's mode for the agent ("Ask", "Accept edits", ...), or ""
};

inline bool operator==(const ChatHeader& a, const ChatHeader& b) {
    return a.state == b.state && a.agent == b.agent && a.version == b.version && a.agent_mode == b.agent_mode &&
           a.tag == b.tag && a.stalled == b.stalled && a.note == b.note && a.caliper_mode == b.caliper_mode;
}
inline bool operator!=(const ChatHeader& a, const ChatHeader& b) { return !(a == b); }

// The conversation as a second window keeps it.
struct ChatSnapshot {
    ChatHeader header;
    std::uint64_t stamp = 0;       // the stamp of the newest change
    std::vector<ChatItem> items;   // in the conversation's order, which is the order of their serials
    std::uint64_t trim_stamp = 0;  // the stamp of the last drop of the oldest items, 0 for none
};

// The JSON forms of chat.get. An item leaves out each field that is empty or
// does not apply to its kind; `status` is the tool call's status for a tool
// item and `answer` for the other kinds.
nlohmann::json chat_item_to_json(const ChatItem& item);
bool chat_item_from_json(const nlohmann::json& j, ChatItem* out, std::string* why = nullptr);
nlohmann::json chat_header_to_json(const ChatHeader& header);
bool chat_header_from_json(const nlohmann::json& j, ChatHeader* out, std::string* why = nullptr);
// {"header", "stamp", "trim_stamp", "items"}.
nlohmann::json chat_snapshot_to_json(const ChatSnapshot& snapshot);
bool chat_snapshot_from_json(const nlohmann::json& j, ChatSnapshot* out, std::string* why = nullptr);

// One page of chat.get: {"header", "stamp", "trim_stamp", "items", "more",
// "reset"}, with `trimmed` as its trim_stamp. The
// items are those of `items` with a stamp after `since`, in stamp order, as
// many as fit in `max_bytes` of JSON and at least one; `more` says that others
// wait, and the next page starts after the stamp of the last item. A `since`
// older than `trimmed` (the trim stamp), or newer than `stamp` (a stamp of
// another conversation), gives every item, from the oldest change, with
// `reset` true.
nlohmann::json chat_page(const ChatHeader& header, const std::vector<ChatItem>& items, std::uint64_t stamp,
                         std::uint64_t trimmed, std::uint64_t since, std::size_t max_bytes);

}  // namespace caliper_host
