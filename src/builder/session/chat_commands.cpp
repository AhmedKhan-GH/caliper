// The side chat's commands (chat_control.h, docs/agents/side-chat.md).
//
// chat.get reads one page of the conversation; chat.send, chat.cancel and
// chat.answer act as the chat's input, its Cancel button and a click on an
// option of a permission request do. The checks of the conversation (the turn
// rule, the open request) are the chat's own; this file reads the arguments,
// hands them to the app's ChatControl and shapes the results.
#include "caliper_codes.gen.h"

#include <caliper_builder/session/chat_control.h>

#include <caliper_builder/commands/registry.h>   // CommandContext, CommandOutput

#include <cstdint>
#include <string>
#include <utility>

namespace caliper_builder {

namespace {

using nlohmann::json;

std::uint64_t count_arg(const json& args, const char* key) {
    const auto it = args.find(key);
    return it != args.end() && it->is_number_integer() && it->get<std::int64_t>() > 0 ? it->get<std::uint64_t>() : 0;
}

std::string str_arg(const json& args, const char* key) {
    const auto it = args.find(key);
    return it != args.end() && it->is_string() ? it->get<std::string>() : std::string();
}

// The refusal, with the argument it concerns when it concerns one.
CommandOutput refuse(Error e, const char* where) {
    if (where) e.where = where;
    return CommandOutput::fail(std::move(e));
}

}  // namespace

CommandOutput chat_command(const CommandContext& context, ChatControl* control, std::size_t page_bytes) {
    const std::string& name = context.invocation.name;
    const json& args = context.invocation.args;
    if (!control)
        return CommandOutput::fail(Error(caliper_codes::kCommandNotAvailable,
                                         "This session has no side chat; Caliper App gives it one.", "name"));
    if (name == "chat.get") return CommandOutput::ok(control->read(count_arg(args, "since"), page_bytes));
    if (name == "chat.send") {
        std::string state;
        if (Error e = control->send(str_arg(args, "text"), &state)) {
            const char* where = e.code == caliper_codes::kCommandInvalidArgs ? "args.text" : nullptr;
            return refuse(std::move(e), where);
        }
        return CommandOutput::ok(json{{"state", state}});
    }
    if (name == "chat.cancel") return CommandOutput::ok(json{{"state", control->cancel()}});
    if (name == "chat.answer") {
        const std::uint64_t item = count_arg(args, "item");
        std::string answer;
        if (Error e = control->answer(item, str_arg(args, "option"), &answer)) {
            const char* where = e.code == caliper_codes::kAcpUnknownOption ? "args.option" : "args.item";
            return refuse(std::move(e), where);
        }
        return CommandOutput::ok(json{{"item", item}, {"answer", answer}});
    }
    return CommandOutput::fail(Error(caliper_codes::kCommandNotBound, name + " is not a command of the side chat.", "name"));
}

}  // namespace caliper_builder
