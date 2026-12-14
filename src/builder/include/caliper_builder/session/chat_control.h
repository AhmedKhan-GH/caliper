#pragma once
// The side chat's control (docs/agents/side-chat.md): what the commands
// chat.get, chat.send, chat.cancel and chat.answer call to read and act on
// the app's conversation with the person's own agent.
//
// The app implements ChatControl over its chat pane, which owns the
// conversation, and gives it to Session::set_chat_control(). A session
// without one (caliper-mcp without the app, the stand-in host of the tests)
// answers the four commands with command.not_available.
//
// Who may call. The conversation is the person's: only the origin ui sends
// these commands, which the registry enforces by name, and the table's flag
// `agents` false keeps them out of every agent's tools. An agent never writes
// to its own conversation or answers its own permission request.
//
// Threads: every function runs on the frame thread, where the chat lives; the
// four commands are frame_thread commands. Nothing here throws.
//
// This header is the interface of the control: the commands are in
// src/builder/session/chat_commands.cpp, and the app has its implementation.
#include <caliper_builder/error.h>

#include <nlohmann/json.hpp>

#include <cstddef>
#include <cstdint>
#include <string>

namespace caliper_builder {

struct CommandContext;   // commands/registry.h
struct CommandOutput;    // commands/registry.h

class ChatControl {
public:
    virtual ~ChatControl() = default;

    // chat.get: one page of the conversation, {"header", "stamp",
    // "trim_stamp", "items", "more", "reset"}, with the items changed after
    // the stamp `since`, as many as fit in `max_bytes` of JSON and at least
    // one.
    virtual nlohmann::json read(std::uint64_t since, std::size_t max_bytes) = 0;
    // chat.send: the person's message, as the chat's input sends it; `state`
    // gets the chat's state after it. The chat is made when the app has not
    // made it yet. Refusals: chat.no_agent, acp.turn_active,
    // command.invalid_args for a message that is empty once trimmed.
    virtual Error send(const std::string& text, std::string* state) = 0;
    // chat.cancel: the Cancel button. The chat's state after it; a chat with
    // no turn does not change.
    virtual std::string cancel() = 0;
    // chat.answer: a click on an option of the permission request that is
    // the conversation's item `item`; `answer` gets the option's name.
    // Refusals: acp.unknown_permission for an item that is no open request
    // (the message says its outcome), acp.unknown_option.
    virtual Error answer(std::uint64_t item, const std::string& option, std::string* answer) = 0;
};

// The handler of chat.get, chat.send, chat.cancel and chat.answer, by the
// invocation's name. `control` is the session's chat control, or null, which
// answers command.not_available. `page_bytes` bounds a page of chat.get.
CommandOutput chat_command(const CommandContext& context, ChatControl* control, std::size_t page_bytes);

}  // namespace caliper_builder
