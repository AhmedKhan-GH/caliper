#pragma once
// The command model (design/command-layer.md, The command model): a
// CommandDescriptor describes one command, a CommandInvocation asks for one to
// run, and a CommandResult answers it. Each has its JSON form.
//
// A command name is `group.verb`: the group matches [a-z][a-z0-9]* and has no
// underscore, the verb matches [a-z][a-z0-9_]*, and the whole name has at most
// 64 characters, so the tool name `group_verb` maps back to it. An invocation
// id is up to 128 characters of A-Z a-z 0-9 . _ : - (empty means "assign one");
// a group, a merge key or a preview is 1 to 128 characters of
// A-Z a-z 0-9 . _ : / -.
// command_invocation_from_json() is strict: an unknown field, a missing name or
// origin, or a malformed field is "command.invalid_invocation"; arguments
// nested too deeply or too large are "command.invalid_args", found before they
// are copied, because copying, comparing and dumping a JSON value recurse.
//
// A result is {"id", "ok": true, "result"} or {"id", "ok": false, "error":
// {"code", "message", "where"}}, and a "command.needs_approval" error also
// carries "approval". The writers repair invalid UTF-8 in the envelope's own
// strings; `args` and `result` pass through as they are, so a caller dumps
// with nlohmann::json::error_handler_t::replace. No function here throws.
#include <caliper_builder/error.h>

#include <nlohmann/json.hpp>

#include <cstdint>
#include <map>
#include <atomic>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace caliper_builder {

// Who sent an invocation: the app's UI, the WYSIWYG builder, the agent pane,
// an outside agent through caliper-mcp, a program through Caliper API, or the
// browser's blueprint page, which the registry lets run reads only.
enum class CommandOrigin { ui, builder, agent, mcp, api, viewer };

const char* command_origin_name(CommandOrigin origin);
std::optional<CommandOrigin> command_origin_from_name(std::string_view name);

// What a command does, by which an agent's mode decides it (permissions.h):
// `read` reads, or proposes without changing the workspace (a stacked
// preview's begin, diff and discard); `edit` edits the open blueprint in memory,
// which undo reverses exactly; `change` does anything else that changes
// something: it writes or deletes saved data, runs a loader, replaces the open
// blueprint or the page the app shows, or moves the history; `run` acts on the
// running script that the app is attached to (a parameter, an action, a
// pause), which changes no workspace state and has no undo
// (design/instruments.md, Run Effect Class). Accept edits applies only `edit`
// without a card. Every command of the table states one (a test checks it);
// `unset`, which a descriptor made elsewhere may leave, counts as `change`, so
// a command nobody classified asks.
enum class CommandEffect { unset, read, edit, change, run };

// "read", "edit", "change" or "run" ("change" for unset).
const char* command_effect_name(CommandEffect effect);
std::optional<CommandEffect> command_effect_from_name(std::string_view name);

inline constexpr std::size_t kMaxCommandBriefChars = 90;

struct CommandDescriptor {
    std::string name;     // group.verb
    std::string brief;    // one sentence of at most kMaxCommandBriefChars characters, for tool selection
    std::string summary;  // what the command does, for an agent that has never seen Caliper
    nlohmann::json args = nlohmann::json::object();    // JSON Schema of the arguments (an object schema)
    nlohmann::json result = nlohmann::json::object();  // JSON Schema of the result
    std::vector<nlohmann::json> examples;              // argument objects that pass `args`
    bool mutates = false;       // changes workspace state; journaled and undoable
    bool destructive = false;   // deletes or overwrites saved data, or runs a Python loader
    bool frame_thread = false;  // must run on the app's frame thread
    // Whether an agent may run it: the origins agent and mcp. history.undo
    // and history.redo are the person's tools and say false; the registry
    // refuses them to agents with command.not_allowed, and the clients that
    // build an agent's tools from the table leave them out.
    bool agents = true;
    CommandEffect effect = CommandEffect::unset;  // what it does (above)
};

Error check_command_name(std::string_view name);

// Checks the name, the brief, the summary, both schemas (within the subset;
// `args` an object schema) and that every example passes `args`
// ("command.bad_descriptor").
Error check_command_descriptor(const CommandDescriptor& descriptor);

// {"name", "brief", "summary", "args", "result", "examples", "mutates",
// "destructive", "frame_thread", "agents", "effect"}.
nlohmann::json command_descriptor_to_json(const CommandDescriptor& descriptor);

// "panel_create" for "panel.create", and back; an empty string when the input
// is not a well-formed name.
std::string command_tool_name(std::string_view command_name);
std::string command_name_from_tool(std::string_view tool_name);

struct CommandInvocation {
    std::string id;  // empty: the registry assigns "c-<n>"
    std::string name;
    nlohmann::json args = nlohmann::json::object();
    CommandOrigin origin = CommandOrigin::ui;
    std::string group;      // empty: none
    std::string merge_key;  // empty: none
    // The id of a stacked preview of the open blueprint (Session, preview.begin):
    // an edit of the open blueprint applies to the preview instead, and blueprint.get,
    // blueprint.validate and panel.render read it. Commands that do not read or
    // edit the open blueprint ignore it. Over Caliper API it is the header
    // X-Caliper-Preview. Empty: none.
    std::string preview;
    // Which agent the app started sent it, from the token of the request,
    // never from the request itself: "chat" for the side chat's agent,
    // "widget" for the widget agent's sidecar; empty for every other caller.
    // An agent's mode and rules (permissions.h) govern the origin agent with
    // the client "chat", and the origin mcp. 0 to 32 characters of a-z.
    std::string client;
    // The UI panel that issued cmd.run. Internal context, never a JSON argument.
    std::string source_panel;
    // Native instrument context for a run.eval submitted by a UI piece.
    std::string evaluation_owner;
    std::string evaluation_id;
    std::string parent_evaluation;
    std::string evaluation_run;
    std::string evaluation_attachment;
    // Out-of-band binary payloads (for example, a Luau buffer passed via cmd.run)
    // keyed by argument field name so JSON schema checks and CommandJournal stay tiny.
    std::map<std::string, std::shared_ptr<const std::vector<std::uint8_t>>> buffers;
    // Opaque turn identity from the authenticated transport. Never serialized.
    std::string agent_turn;
    // The browser session it came in (Caliper API's session token, client
    // "browser"), from the token, never from the request; empty for every
    // other caller. approval.decide from that client decides only the cards
    // of its own session. Never serialized.
    std::string session;
    std::shared_ptr<const std::atomic<bool>> turn_open;  // shared with the authenticated connection or prompt
    // A view refresh reads data without a command from the person.
    bool view_refresh = false;
    // The app's Save Instrument dialog names the draft in the same write.
    // This context comes from the local dialog and is never serialized.
    std::string instrument_save_title;
    // A local file action can open its copy only while the original document
    // is still open. Zero expects an empty workspace. Never serialized.
    std::optional<std::uint64_t> expected_document;
    // A desktop tab switch belongs to the page that asked for it. Home
    // releases the choice before a queued open can replace the document.
    // Never serialized.
    std::optional<std::weak_ptr<const std::string>> instrument_open_choice;
};

// Checks the id, the name, the group and the merge key, and that `args` is an
// object ("command.invalid_invocation").
Error check_command_invocation(const CommandInvocation& invocation);

nlohmann::json command_invocation_to_json(const CommandInvocation& invocation);

struct CommandInvocationParse {
    CommandInvocation invocation;
    Error error;
};
CommandInvocationParse command_invocation_from_json(const nlohmann::json& value);

// A result that its handler hands over as an immutable object, to be written as JSON later and off
// the frame thread by whoever needs its text (page.snapshot, whose answer holds the whole state of
// the browser's instrument page). write() may run on any thread, more than once, and touches only
// the object itself, never the session.
class DeferredResult {
public:
    virtual ~DeferredResult() = default;
    virtual nlohmann::json write() const = 0;
};

struct CommandResult {
    std::string id;
    bool ok = false;
    nlohmann::json result = nlohmann::json::object();  // when ok
    Error error;                                       // when not ok
    std::string approval;                              // with command.needs_approval
    // When ok: the result to write in place of `result` (command_result_to_json()), or null.
    std::shared_ptr<const DeferredResult> deferred;

    static CommandResult success(std::string id, nlohmann::json result);
    static CommandResult failure(std::string id, Error error);
};

// {"id", "ok", "result"} or {"id", "ok", "error"}; a deferred result is written here.
nlohmann::json command_result_to_json(const CommandResult& result);
// The result's value: its deferred result written, else `result`.
nlohmann::json command_result_value(const CommandResult& result);

struct CommandResultParse {
    CommandResult result;
    Error error;
};
CommandResultParse command_result_from_json(const nlohmann::json& value);

}  // namespace caliper_builder
