#pragma once
// ============================================================================
// side_chat.h: the side chat (design/acp-integration.md, The design of the
// side chat; design/builder-overview.md, item 8 and the placement sketch).
// The person's own agent (Claude Code through its adapter, Codex, Antigravity,
// opencode, or any ACP agent given by its command) runs as a child
// process over AcpClient, with this build's caliper-mcp handed to it in
// session/new, and the pane shows the conversation: the person's messages,
// the agent's streamed text, its thoughts collapsed to one line, its tool
// calls as compact rows (a Caliper tool's call names its command), its plan,
// its own permission requests as cards with their diff and options, and the
// stop reason of each turn in a word. A stalled agent, an agent that exited,
// one that needs a login and a protocol fault each have a clear state, with
// Cancel while a turn runs and Restart where the agent must start again.
//
// Four parts, so that each is tested without a window:
//   - the agents: detect_chat_agents() finds the four presets of
//     caliper_builder::acp::known_agents() by looking for their commands on
//     PATH, without running anything; custom_chat_agent() splits a custom
//     command line as a shell would split words, and runs it without one;
//     build_chat_launch() makes the client's options and session/new's
//     arguments: the workspace as the working folder and the session's cwd,
//     and one MCP server, caliper-mcp --origin agent --api-file <the app's
//     API file>, by absolute path. AcpClient declines the file-system and
//     terminal capabilities itself.
//   - SideChat, the state machine: no agent, idle, starting, ready, running,
//     cancelling, needs login, exited and failed, with a stalled flag while a
//     turn runs. Input events (choose an agent, the text, send, cancel,
//     restart, answer a permission, a handoff draft) and the client's events,
//     polled on the frame thread in update(), drive it. start() and
//     session/new block, so they run on a worker thread; shutting a client
//     down also runs on one, so the frame thread never waits for an agent.
//     Its items and header are data (chat_conversation.h): each change of an
//     item takes the conversation's next change stamp, which the commands
//     chat.get and the app's chat event use.
//   - layout_chat_column() and layout_chat_pane() (chat_view.h): the right
//     column beside the canvas and the pane's header, conversation, draft and
//     input row as plain rectangles, computed without ImGui from text widths
//     the caller measures.
//   - draw(): the ImGui side on the frame thread, in the house style: the
//     chat's ChatView (chat_view.h) over the chat's own data and actions, the
//     app's form of the view's source and actions.
//
// What the page does, in the way it owns an InlineWidget:
//   1. Own one SideChat once the session is open, with Options::env holding
//      the workspace (AppSession::workspace()), this build's caliper-mcp
//      (find_caliper_mcp() with the executable's folder) and the API file
//      (AppApi::file()); Caliper API must be running for the chat, so the
//      page starts it when the chat first opens. Options::settings come from
//      the app's settings, and Hooks::settings_changed saves them.
//      Hooks::pending_approvals gives the registry's pending approvals (the
//      approval cards' list, which they read when no long command holds the
//      registry), and Hooks::show_approval points at a card in their strip.
//   2. Each frame, after AppSession::frame() has drained the queue, call
//      update(): it polls the agent and is cheap when nothing came.
//   3. While the page bar's Chat toggle is on, lay out the work area that the
//      host's strips leave with layout_chat_column() (upper_open while
//      Selection or Properties has something to show), draw the blueprint runtime
//      in its canvas rectangle and call draw() with its chat rectangle,
//      inside the page's window.
//   4. Give the inline surface's Hooks::ask_in_chat a function that turns the
//      Chat toggle on and calls open_handoff(chat_handoff_draft(request,
//      build_context_bundle(session, request.target.to_builder()), &blueprint)),
//      which puts a draft in the input for the person to send; nothing is
//      sent by itself.
// The chat reads Enter only while its input has the keyboard; ⌘K and Escape
// stay the page's.
//
// Command approvals. A command the agent sends through caliper-mcp that
// needs the person's approval is held by the command layer, and the app's
// approval cards (approval_cards.h, another component) show it in their
// strip; the side chat draws no second card. While a turn runs it mirrors
// each pending approval of the origin `agent` as one row in the conversation,
// at the point where it appeared, with the command and "waiting", then
// "decided": Hooks::pending_approvals lists them (the registry's pending
// approvals), and a click on the row calls Hooks::show_approval, which points
// at the card.
//
// Caliper's mode for the agent (design/command-layer.md, Agent permissions;
// the command layer applies it, never the agent). The header shows it as a
// word after the title (Hooks::permission_mode): Ask, Accept edits, Read
// only or Allow all. A click on it opens its menu: the three modes, and under
// a rule, Allow all, which is saved like the others and stays on until the
// person ends it. Shift-Tab cycles Ask, Accept edits and Read only while the
// chat's input has the keyboard; it never reaches Allow all, and from Allow
// all it goes back to Ask. While Allow all is on, a banner under the header
// says so with End, which sets Ask.
// An edit that a mode or a rule let run without a card (the journal's
// allowed_by) is an APPLIED row with what allowed it. Undo on a prompt
// reverses its newest step, including edits approved on individual cards.
//
// Labels are nouns, as the UI principles ask: Send, Cancel, Restart, Custom
// command, Clear; states are tags: RUNNING, STALLED, EXITED, LOGIN, FAILED,
// NO AGENT, PERMISSION, APPROVAL, PLAN, THOUGHT, and the stop words DONE,
// STOPPED, DECLINED, LIMIT; the header's GPU note is the noun phrase "Shared
// GPU", framed in bronze. The pane writes no sentences of its own; the
// agent's text, its option names and its login methods are the agent's
// content.
//
// Built only with CALIPER_WITH_BUILDER.
// ============================================================================
#include "builder/chat_conversation.h"
#include "builder/chat_view.h"
#include "builder/widget_surface.h"

#include <caliper_builder/acp/acp_client.h>
#include <caliper_builder/acp/agents.h>
#include <caliper_builder/commands/approval.h>
#include <caliper_builder/commands/history.h>
#include <caliper_builder/error.h>
#include <caliper_builder/session/context_bundle.h>
#include <caliper_builder/blueprint/blueprint.h>

#include <nlohmann/json.hpp>

#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <thread>
#include <utility>
#include <vector>

struct ImRect;

namespace caliper_host {

struct BlueprintLook;

// ---- the agents ---------------------------------------------------------------------------

// One agent the person can pick: a detected preset or their custom command.
struct ChatAgent {
    std::string id;                    // claude, codex, antigravity, opencode, ollama; "custom" for the person's command
    std::string title;                 // "Claude Code", ..., "Ollama"; the custom agent's name
    std::vector<std::string> argv;     // the launch command, argv[0] absolute once found on PATH
    std::vector<caliper_builder::acp::EnvVar> env;   // extra environment variables for this agent (e.g. PYTHONPATH)
    std::vector<std::string> needs;    // the commands looked for on PATH
    std::string login_hint;            // the preset's, empty for a custom agent
    bool custom = false;
    bool local = false;                // runs on a local model (e.g. Ollama preset)
    bool found = false;                // every command of `needs` is on PATH
};

// The commands a preset needs on PATH: its launch command, and for an agent
// started through an adapter the agent's own command as well, since the
// adapter's launcher (npx) alone says nothing about the agent being there:
// claude needs npx and claude, codex npx and codex, antigravity agy, opencode
// opencode.
std::vector<std::string> chat_agent_needs(const caliper_builder::acp::AgentPreset& preset);

// The four presets, each marked found when every command it needs is on
// `path_list` (a PATH value). Nothing is run.
std::vector<ChatAgent> detect_chat_agents(const std::string& path_list);

// A custom agent from one command line (split_command_line(): words as a
// shell splits them, no expansion), run without a shell; its program is
// looked for on `path_list` when it has no slash. acp.bad_command when the
// line does not split.
caliper_builder::Error custom_chat_agent(const std::string& name, const std::string& line, const std::string& path_list,
                                         ChatAgent* out);

// Builds a ChatAgent that runs caliper-agent in its general role against a
// local Ollama server (docs/agents/widget-agent.md, Side Chat Use). Returns
// an agent with found == false when python or model is empty, source is
// invalid, or base_url is not a valid address.
ChatAgent ollama_chat_agent(const std::string& python, const std::string& source, const std::string& cache_dir,
                            const std::string& base_url, const std::string& model);

// What the side chat needs of the app to start an agent.
struct ChatEnvironment {
    std::string workspace;     // absolute: the agent's working folder and session/new's cwd
    std::string mcp_command;   // this build's caliper-mcp, absolute (find_caliper_mcp())
    std::string api_file;      // the app's API file (AppApi::file()), which caliper-mcp reads
    std::string path;          // PATH for detection and for the agent; this process's when empty
};

// The side chat's settings. They are the app's own, never a workspace's,
// because a workspace from elsewhere must not choose a program to run.
struct ChatSettings {
    std::string agent;                         // the chosen agent's id
    std::string custom_name = "Custom agent";  // the custom agent's name in the picker
    std::string custom_command;                // one line; empty: no custom agent
    bool allow_always = false;                 // offer an agent's allow_always options
    // The agents the person marked as running on a local model, by id: the
    // GPU note's condition (chat_gpu_note()), since Caliper cannot tell where
    // an agent's model runs.
    std::vector<std::string> local_model_agents;
};

// The GPU contention note of the side chat's header (design/widget-agent.md,
// GPU contention): "Shared GPU" while a live run is attached and the person
// marked the chat's agent as running on a local model, else "". The same
// noun as the widget agent's note (agent_gpu_note()).
std::string chat_gpu_note(bool live_attached, bool local_model);

// The MCP server's name in session/new, and so the prefix agents give its tools.
inline constexpr const char* kChatMcpServerName = "caliper";

// The client's options and session/new's arguments for one agent.
struct ChatLaunch {
    caliper_builder::acp::AcpClientOptions client;   // agent_argv, agent_cwd, agent_env
    std::string cwd;                                  // session/new's cwd
    std::vector<caliper_builder::acp::McpServer> mcp_servers;
};

// Builds the launch: the agent's argument vector as it is (no shell), the
// workspace as the agent's working folder and the session's cwd, PATH in
// the agent's environment when `env.path` is given, and one MCP server,
// kChatMcpServerName = mcp_command --origin agent --api-file <api_file>.
// `base` gives the client's timeouts and limits. Errors: chat.no_agent (an
// agent with no command or not found), chat.no_workspace (not an absolute
// folder), chat.no_mcp (caliper-mcp not given or not there), chat.no_api (no
// API file: the app's API is off).
caliper_builder::Error build_chat_launch(const ChatAgent& agent, const ChatEnvironment& env, ChatLaunch* out,
                                         const caliper_builder::acp::AcpClientOptions& base = {});

// This build's caliper-mcp: beside the executable in `exe_dir`, else the
// build tree's (a development build), else "".
std::string find_caliper_mcp(const std::string& exe_dir);

// The command a tool call runs when it is a call of the Caliper MCP server's
// tool, as the agents name such calls in a title or in rawInput:
// "caliper: panel_create" / "mcp__caliper__panel_create" (Claude Code),
// "mcp.caliper.panel_create" (Codex), "Run mcp_caliper_panel_create"
// (Antigravity), "caliper__panel_create", "caliper.panel_create",
// "caliper/panel_create", "caliper_panel_create",
// "panel_create (caliper MCP Server)", or rawInput {"server": "caliper",
// "tool": ...}; the tool name maps back to a command of the table
// ("panel.create"). An agent that calls Caliper API itself rather than through
// caliper-mcp (caliper-agent) names the command in the call's
// _meta.caliper.command (ToolCallInfo::caliper_command), which counts when the
// table has it. "" for any other tool.
std::string caliper_command_of(const caliper_builder::acp::ToolCallInfo& call,
                               const std::string& server = kChatMcpServerName);

// The compact diff of an edit of a blueprint file, as the inline surface and the
// approval cards show a change (diff_card.h): a new panel's or source's keys
// first (widget_item_lines(), primitive and title leading), then every other
// changed key. Empty
// when the file is not a *.blueprint.toml or a text does not parse as a blueprint.
std::vector<WidgetDiffLine> chat_compact_diff(const std::string& path, const std::string& before,
                                              const std::string& after);

// ---- the handoff from ⌘K ------------------------------------------------------------------

// A draft in the input: the request, which the person can edit, and the
// context blocks that go with it, each shown as a chip.
struct ChatDraft {
    std::string text;
    nlohmann::json blocks = nlohmann::json::array();   // ACP content blocks, each for the assistant
    std::vector<std::string> chips;                    // one noun per block
    bool empty() const { return text.empty() && blocks.empty(); }
};

// The draft of a widget request handed to the chat (design/widget-agent.md,
// Handoff to the side chat): the context bundle's blocks as the inline
// surface had them, the widget conversation so far, the open preview's diff
// marked as not applied, and the target's ids (the panel, its sources and
// their catalog ids, read from `open_blueprint` when given), each block with
// annotations.audience ["assistant"]; the request is the draft's text.
ChatDraft chat_handoff_draft(const WidgetChatRequest& request, const caliper_builder::ContextBundle& bundle,
                             const caliper_builder::blueprint::Blueprint* open_blueprint = nullptr);

// The blocks of one prompt: the draft's blocks shaped for the agent (a
// resource block becomes a text block unless the agent declared
// promptCapabilities.embeddedContext; an image is left out unless it declared
// promptCapabilities.image, and named in `dropped`), then the person's text
// last, since the context says that only the request says what to do.
nlohmann::json chat_prompt_blocks(const std::string& text, const ChatDraft* draft,
                                  const caliper_builder::acp::AgentInfo& agent,
                                  std::vector<std::string>* dropped = nullptr);

// The opening context of a session, sent once before its first message as a
// block for the assistant: change blueprints through the Caliper tools, and do not
// ask before a Caliper command, since Caliper reviews them itself.
nlohmann::json chat_opening_block();

// ---- the conversation ---------------------------------------------------------------------

// The actions, the words of a tool's status, the label of a permission
// request and the rows of the conversation are in chat_view.h; the states are
// in chat_conversation.h.

// The stop reason of a turn in a word: DONE, STOPPED, DECLINED, LIMIT, or
// FAILED for a turn that ended in an error.
std::string chat_stop_word(const std::string& stop_reason, const caliper_builder::Error& error);

class SideChat {
public:
    struct Options {
        ChatEnvironment env;
        ChatSettings settings;
        // The agents to offer: detect_chat_agents() and, when the settings
        // hold one, the custom agent. Empty: made from env.path and settings.
        std::vector<ChatAgent> agents;
        // Local Ollama preset offer (caliper-agent --preset ollama); offered
        // without auto-selecting unless settings.agent is already "ollama".
        std::optional<ChatAgent> ollama_offer;
        caliper_builder::acp::AcpClientOptions client;   // timeouts and limits; the command comes from the agent
        bool opening_prompt = true;                       // chat_opening_block() before a session's first message
    };
    struct Hooks {
        // The command layer's pending approvals (the registry's); the chat
        // mirrors those of the origin agent while a turn runs.
        std::function<std::vector<caliper_builder::PendingApproval>()> pending_approvals;
        // A click on an approval's row: the app points at its card in the
        // approval cards' strip.
        std::function<void(const std::string& approval)> show_approval;
        // The outcome of an approval that is no longer pending: approved,
        // denied, timed out or failed; "" when it is not known.
        std::function<std::string(const std::string& approval)> approval_outcome;
        // The new approval an approval was reissued as, when what its card
        // showed changed while it waited and the command waits again on a
        // new card; "" otherwise. The row then follows the new approval.
        std::function<std::string(const std::string& approval)> reissued_as;
        // The settings changed (an agent chosen, a custom command): the app saves them.
        std::function<void(const ChatSettings&)> settings_changed;
        // Called when the person accepts the local Ollama offer in the side chat.
        std::function<void()> use_ollama;
        // Just before an agent starts, on the frame thread: the app may fill
        // in what it has only now, such as the API file of a Caliper API it
        // starts for the chat. An error fails the start with it.
        std::function<caliper_builder::Error(ChatEnvironment*)> before_start;
        // The chat's agent has ended and no other starts at once: it exited,
        // could not start, or the person chose another agent. Not called when
        // a restart replaces it, nor when the chat is destroyed.
        std::function<void()> agent_ended;
        // A live run is attached (the app's live session): the GPU note's
        // condition with the agent's local-model mark. None: no live run.
        std::function<bool()> live_attached;
        // Caliper's mode for this chat's agent, as the header's word ("Ask",
        // "Accept edits", "Read only", "Allow all"); "" or none hides it.
        std::function<std::string()> permission_mode;
        // Sets it: "ask", "accept_edits", "read_only", or "allow_all" from
        // its own menu item only.
        std::function<void(const std::string& mode)> set_permission_mode;
        // While the saved file still holds Allow all after a failed save of
        // another mode, what the banner says instead ("" or none otherwise);
        // the banner then stays, and End saves the chosen mode again.
        std::function<std::string()> permission_note;
        // The notice of a change that another writer made to the permissions
        // file (permission_notice() of app_session.h), the action of its
        // line's button, and its Dismiss.
        std::function<std::vector<std::pair<std::string, std::string>>()> permission_notice;
        std::function<void(std::size_t line, const std::string& text)> permission_notice_act;
        std::function<void()> dismiss_permission_notice;
        // The HTTP server binds the open turn to this chat's token.
        std::function<std::string(bool open)> set_turn;
        std::function<caliper_builder::HistoryStepSummary()> top_step;
        std::function<bool(std::uint64_t step_id)> undo_step;
    };

    SideChat(Options options, Hooks hooks = {});
    ~SideChat();
    SideChat(const SideChat&) = delete;
    SideChat& operator=(const SideChat&) = delete;

    // ---- input events
    // Picks an agent by id; a running agent is stopped first. False for an
    // unknown or missing one.
    bool choose_agent(const std::string& id);
    // Sets the custom agent's name and command line and picks it.
    caliper_builder::Error set_custom_agent(const std::string& name, const std::string& line);
    // Updates the offered local Ollama preset (e.g. once loopback detection completes).
    void set_ollama_offer(std::optional<ChatAgent> offer);
    // Whether the local Ollama preset is offered to pick.
    bool has_ollama_offer() const;
    // Selects the offered local Ollama preset with no settings-file editing.
    bool use_ollama();
    // Marks the chosen agent as running on a local model, or clears the mark
    // (the picker's Local model row); the settings change. False with no agent.
    bool set_local_model(bool on);
    void set_text(std::string text);
    // Enter: sends the text and the draft's blocks. The agent starts first
    // when it is not running, and the message waits for its session. Refused,
    // with nothing added, for no agent (chat.no_agent), a turn that runs or a
    // cancel in progress (acp.turn_active), a message that already waits for
    // the agent's start (acp.turn_active), and nothing to send
    // (command.invalid_args). A fault of the start that follows (chat.no_api,
    // chat.no_mcp, ...) is a FAILED row and the state failed, not an error.
    caliper_builder::Error send();
    // chat.send: the same turn rule for `message` alone, with no draft; the
    // input's text and draft stay as they are.
    caliper_builder::Error send_message(const std::string& message);
    // Running: session/cancel. Changes nothing otherwise. The state after it.
    ChatState cancel();
    void restart();          // a new process and a new session; the conversation stays
    // Answers the open permission request `permission` with one of its
    // options. acp.unknown_option for an option it does not offer;
    // acp.unknown_permission for a request that is closed (the message says
    // its outcome) or that the agent has withdrawn, and for none.
    caliper_builder::Error answer_permission(std::uint64_t permission, const std::string& option_id);
    // chat.answer: the same for the permission item of that serial; `answer`
    // gets the option's name.
    caliper_builder::Error answer_item(std::uint64_t serial, const std::string& option_id, std::string* answer = nullptr);
    // The handoff: the draft goes into the input, to be sent by the person.
    void open_handoff(ChatDraft draft);
    void clear_draft();
    // A line of the app's in the conversation, under a tag, such as the
    // Caliper API that the app started for the chat.
    void note(const std::string& tag, const std::string& line);
    // A command of this agent that ran without a card because a mode or a
    // rule allowed it: an APPLIED row.
    void applied(std::uint64_t seq, const std::string& command, const std::string& allowed_by);
    // Undo from the input driver, by an APPLIED row in the newest step.
    bool undo_applied(std::uint64_t serial);
    int undoable_turn() const;
    bool undo_turn(int turn);
    // Shift-Tab: Ask, Accept edits, Read only, Ask; Allow all goes to Ask.
    void cycle_permission_mode();
    // Allow all on or off, as its menu item and the banner's End do.
    void set_allow_all(bool on);
    // The header's mode word, "" for none.
    std::string permission_word() const;
    // Hooks::permission_note, "" for none.
    std::string permission_note() const;

    // ---- per frame: the start worker, the agent's events and the mirrored approvals
    void update();

    // ---- what is shown
    ChatState state() const { return state_; }
    // The header as data (chat_conversation.h).
    ChatHeader header() const;
    // The conversation's change stamps (chat_conversation.h): the newest
    // change, the last trim of the oldest items (0 for none), and the newest
    // change that the app's chat event reports: an item added, the status of
    // an item changed (a tool call's status, the answer of a permission or an
    // approval, an Undo), or the header changed, which update() finds and
    // stamps, but not a text or a content that grew.
    std::uint64_t stamp() const { return stamp_; }
    std::uint64_t trim_stamp() const { return trimmed_; }
    std::uint64_t event_stamp() const { return event_stamp_; }
    bool stalled() const { return stalled_; }
    const std::vector<ChatItem>& items() const { return items_; }
    const std::vector<ChatAgent>& agents() const { return agents_; }
    const ChatAgent* agent() const;          // the chosen agent, or null
    const ChatSettings& settings() const { return options_.settings; }
    const std::string& text() const { return view_.text(); }   // the input's, which the view keeps
    const ChatDraft& draft() const { return draft_; }
    const caliper_builder::acp::AgentInfo& agent_info() const { return info_; }
    const caliper_builder::Error& error() const { return error_; }
    const std::string& mode() const { return mode_; }   // the agent's current mode id, "" when unknown
    // True for a mode that skips the agent's permission prompts.
    bool mode_skips_permission() const;
    const std::vector<caliper_builder::Error>& faults() const { return faults_; }
    int turns() const { return turn_; }
    // The last turn's prompt as sent, for tests.
    const nlohmann::json& last_prompt() const { return last_prompt_; }
    // The agent's name for the picker and the header: agentInfo's title, else the agent's.
    std::string agent_title() const;
    // The chosen agent is marked as running on a local model.
    bool local_model() const;
    // The header's GPU note (chat_gpu_note()), "" for none.
    std::string gpu_note() const;
    // The tag of the state ("RUNNING", ...) or "".
    std::string tag() const;
    // The header's actions, and the input row's (Send, or Cancel while a turn runs).
    std::vector<ChatAction> header_actions() const;
    ChatAction input_action() const;

    // ---- the ImGui side (frame thread)
    // Draws the pane into `pane` of the current window: the chat's view over
    // the chat itself, with every part of the pane.
    void draw(const ImRect& pane, const BlueprintLook& look);
    // Opens the agent picker on the next draw (the captures show it).
    void open_picker() { view_.open_picker(); }
    void focus_input() { view_.focus_input(); }

    struct StartJob;

private:
    // The app's form of the view's source and actions (chat_view.h): this
    // chat's own members, read and changed at the moment the view asks.
    class ViewSource;
    class ViewActions;
    friend ChatPaneInput chat_pane_input(const SideChat& chat, const WidgetRect& pane);

    void start_agent();
    // Stops the agent on a worker; `ending`: no agent follows at once, so
    // Hooks::agent_ended is called.
    void retire_client(bool ending = true);
    void send_now();
    void on_event(const caliper_builder::acp::AcpEvent& e);
    void end_turn(const caliper_builder::acp::AcpEvent& e);
    void finish_start();
    void mirror_approvals();
    ChatItem& add(ChatItem::Kind kind);
    // Gives `item` the next change stamp; `grew`: only its text or content
    // grew, which the chat event leaves out.
    void touch(ChatItem& item, bool grew = false);
    // The turn rule of send() and send_message(), and the person's message
    // with its draft once it passes.
    caliper_builder::Error can_send() const;
    // send() for the input's text `input`, which the caller empties after a
    // send that went.
    caliper_builder::Error send_text(const std::string& input);
    void submit(const std::string& text, ChatDraft draft);
    ChatItem* find_tool(const std::string& id);
    ChatItem* last_of(ChatItem::Kind kind);
    void notice(const std::string& tag, const caliper_builder::Error& error, std::vector<std::string> lines = {});
    void refresh_agents();

    Options options_;
    Hooks hooks_;
    std::vector<ChatAgent> agents_;
    std::optional<ChatAgent> ollama_offer_;
    ChatState state_ = ChatState::no_agent;
    bool stalled_ = false;
    bool offer_restart_ = false;   // a cancel the agent never answered
    std::vector<ChatItem> items_;
    std::uint64_t stamp_ = 0, trimmed_ = 0, event_stamp_ = 0;
    ChatHeader stamped_header_;   // the header as of its last stamp
    int turn_ = 0;
    ChatDraft draft_;
    // The message that waits for the agent's session.
    bool pending_send_ = false;
    std::string pending_text_;
    ChatDraft pending_draft_;
    bool opened_ = false;          // the session's first message has gone
    nlohmann::json last_prompt_;
    caliper_builder::acp::AgentInfo info_;
    caliper_builder::Error error_;
    std::string mode_;
    std::vector<caliper_builder::Error> faults_;
    std::shared_ptr<caliper_builder::acp::AcpClient> client_;
    std::shared_ptr<StartJob> job_;
    std::vector<std::thread> workers_;   // start and shutdown threads, joined at the end

    std::uint64_t next_serial_ = 0;
    // The pane of the app's window: its input's text, menus, scroll and the
    // Markdown it laid out.
    ChatView view_;
};

// The layout input of a chat's state for a pane.
ChatPaneInput chat_pane_input(const SideChat& chat, const WidgetRect& pane);

}  // namespace caliper_host
