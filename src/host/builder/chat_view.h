#pragma once
// ============================================================================
// chat_view.h: the side chat's view (side_chat.h): the pane of one window,
// drawn from the conversation as data and changed only through actions.
//
// ChatView draws the header, the conversation, the draft's chips, the input
// row, the menus and the diagnostics in the house style. It reads the
// conversation from a ChatViewSource: the header and the items of
// chat_conversation.h, read when the view draws and again after an action in
// the same frame, so a source gives the values of that moment. It changes the
// conversation only through ChatViewActions. It keeps the state of its own
// window: a thought or a diff shown in full, the groups opened or closed, the
// menus and popups, the scroll that follows the newest item, the Markdown laid
// out, and the input's text and focus.
//
// A window states with ChatAppParts which parts of the pane it has beyond the
// conversation's own actions (chat.send, chat.cancel, chat.answer and the
// approval row's link). The view draws, reads and acts on no other part.
// SideChat is the app's window, with every part (side_chat.h).
//
// This file and chat_view.cpp call no AcpClient, start no process and no
// thread. They use the value types of acp_client.h only through
// chat_conversation.h.
//
// Here too: the names the view and the state machine share (the actions and
// the words of a tool's status; the states are in chat_conversation.h), the
// rows of the conversation with their groups, and the layout of the column and
// of the pane, which are plain rectangles computed without ImGui.
//
// Built only with CALIPER_WITH_BUILDER.
// ============================================================================
#include "builder/chat_conversation.h"
#include "builder/chat_markdown.h"
#include "builder/widget_rect.h"

#include <caliper_builder/error.h>

#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <utility>
#include <vector>

struct ImRect;

namespace caliper_host {

struct BlueprintLook;

// ---- names --------------------------------------------------------------------------------

// ChatState and its names are in chat_conversation.h.

enum class ChatAction { send, cancel, restart, custom, use_ollama, clear };
const char* chat_action_label(ChatAction action);   // the noun on the pane
const char* chat_action_key(ChatAction action);     // its key ("⏎", "esc") or ""
// The input row's action: Cancel while a turn runs or stops, else Send.
ChatAction chat_input_action(ChatState state);

// The status of a tool call in a word: pending, running, done, failed, stopped.
std::string chat_tool_status_word(const std::string& status);

// True for an agent's mode that skips its permission prompts
// (bypassPermissions, yolo, agent-full-access).
bool chat_mode_skips_permission(const std::string& mode);

// The label of an agent's permission request: the tool's title as the agent
// gave it, else its file, else "Tool call"; never a Caliper command read from
// the call's _meta or its name. What the person allows there is the agent's
// own call, which the card's file and diff show, so a command name that the
// agent chose must not stand in for it. Caliper's own commands are decided on
// the approval cards, which name the command the command layer will run.
std::string chat_permission_label(const ChatItem& item);

// ---- the rows -----------------------------------------------------------------------------

// The conversation as it is shown: the items, with consecutive calls of
// the same command folded into one group row. A run is the tool calls of one
// command (or, for an agent's own tool, one title) with nothing else between
// them but the decided approvals of that command, which fold into it; a
// waiting approval shows as a row of its own after its group, until it is
// decided. A group says its count, its approvals' outcome and its status
// ("source.add ×9 · approved · done"); one with a failure or a denial is an
// alert and opens by default. A lone call without approvals stays a plain row.
struct ChatRow {
    enum class Kind { item, group, waiting_approval };
    Kind kind = Kind::item;
    size_t item = 0;                 // item, waiting_approval: the item's index
    std::vector<size_t> members;     // group: the calls and their decided approvals, in order
    std::string key;                 // group: its first call's id, the key of `open`
    std::string command;             // group: the command, or the tool's title
    bool caliper = false;            // group: a Caliper command
    int count = 0;                   // group: the calls
    std::string approvals;           // group: "approved", "1 denied · 2 approved", ...; "" for none
    std::string status;              // group: the status in a word (chat_tool_status_word())
    std::string mark;                // group: the status for the mark (in_progress, completed, failed, ...)
    bool alert = false;              // group: a call failed or an approval was not given
    bool expanded = false;           // group: shown with its members
};
// `open` holds the groups the person opened or closed, by key; the others
// are open when they are an alert.
std::vector<ChatRow> chat_rows(const std::vector<ChatItem>& items, const std::map<std::string, bool>& open = {});
// "approved · done", the words after a group's command and count.
std::string chat_group_summary(const ChatRow& row);

// ---- the layout ---------------------------------------------------------------------------

// The sizes of the pane's rows, which grow with the text scale.
struct ChatLayoutMetrics {
    float header = 26;         // the header strip
    float row = 30;            // the input row at one line
    float line = 18;           // one more line of the input
    float chip = 22;           // the draft's chips
    float pad = 8;             // inside the pane, left and right
    float gap = 6;             // between buttons and chips
    float button = 22;         // a button's height
    float button_pad = 8;      // inside a button, left and right
    float key_gap = 6;         // between a button's key and its label
    float picker_mark = 14;    // the picker's ▾ mark and its gap
    float min_input = 120;     // the narrowest input before the picker's name goes
    float min_width = 300;     // the column's minimum width
    float min_height = 220;    // the pane's minimum height
    float min_canvas = 480;    // the canvas's minimum width beside the column
    float min_upper = 160;     // the upper part's minimum height (Selection, Properties)
    float min_left = 220;      // the builder's left column's minimum width (Sources, Primitives)
    int max_input_lines = 6;
    float item_line = 22;      // a row of the conversation: a tag, a tool call, an approval
    float item_gap = 8;        // between the conversation's rows
    float item_inset = 10;     // the rows' inset from the pane's sides: the pad and 2 px
    static ChatLayoutMetrics for_text_scale(float s);
};

// The right column beside the canvas, and the builder's left column when it
// is open (Sources and Primitives in build mode): the canvas keeps the rest
// of the window between them. With the upper part (Selection and Properties)
// open the right column gives it `upper_share` of its height and the chat
// the rest; closed, the chat takes the whole column. What gives way as the
// window shrinks: the right column's share down to its minimum, then the
// left column's share down to its own, then the upper part down to its
// minimum and then away, so the chat keeps its minimum; the canvas gives
// way last, below the minimums.
struct ChatColumnInput {
    WidgetRect window;          // the work area the host's strips leave
    float share = 0.28f;        // the right column's share of the window's width
    bool upper_open = false;    // Selection or Properties has something to show
    float upper_share = 0.45f;
    bool left_open = false;     // the builder's left column
    float left_share = 0.18f;
};
struct ChatColumnLayout {
    WidgetRect left;            // empty when closed
    WidgetRect canvas;
    WidgetRect column;
    WidgetRect upper;           // empty when closed or given way
    WidgetRect chat;
};
ChatColumnLayout layout_chat_column(const ChatColumnInput& in, const ChatLayoutMetrics& m);

// The page as the app lays it out: the window less the host's strips at its
// top (the page bar, a stream's run bar) and its bottom (the status bar, the
// jobs tray, the approval cards' strip), then, with the chat open, the
// columns of layout_chat_column() in what is left; with it closed, the
// canvas takes all of it (and the left column its share when open).
ChatColumnLayout layout_chat_page(const WidgetRect& window, float top_strips, float bottom_strips, bool chat_open,
                                  bool left_open, const ChatLayoutMetrics& m);

enum class ChatFont { label, key, mono, tag };
using ChatMeasure = std::function<float(const std::string& text, ChatFont font)>;

// The lines of the permissions file's notice: each line's text and the word
// of its button ("Revoke", "End", or "" for none).
using ChatNoticeLines = std::vector<std::pair<std::string, std::string>>;

struct ChatPaneInput {
    WidgetRect pane;
    std::string title = "Chat";       // the pane's title, drawn as a tag
    std::string agent;                // the agent's name
    std::string version;              // its version, or ""
    std::string mode;                 // the agent's mode, or ""
    std::string permission;           // Caliper's mode for the agent ("Accept edits"), or ""
    bool allow_all = false;           // the Allow all banner under the header
    // The permissions file's notice under the banner; none or empty: none.
    std::shared_ptr<const ChatNoticeLines> notice;
    std::string tag;                  // the state's tag, or ""
    std::string note;                 // the GPU note, or ""
    std::vector<ChatAction> header_actions;
    int faults = 0;                   // the diagnostics' count; 0 shows none
    bool picker_shown = true;         // the agent picker; false: none, and the input takes its room
    std::string picker;               // the picker's label: the agent's name
    int input_lines = 1;              // the lines of the input's text
    std::vector<std::string> chips;   // the draft's chips
    ChatAction input_action = ChatAction::send;
};

struct ChatPaneLayout {
    WidgetRect header;
    WidgetRect title;
    WidgetRect agent;                 // empty when collapsed
    WidgetRect version;               // empty when collapsed or none
    WidgetRect mode;                  // empty when collapsed or none
    WidgetRect permission;            // Caliper's mode, framed, after the title; empty when none
    WidgetRect banner, banner_end;    // Allow all's strip under the header and its End; empty when off
    // The permissions file's notice under the banner and its Dismiss, empty
    // when none; the rows of the lines shown, from the first, and the button
    // of each (empty for a line without one). The lines that do not fit while
    // the conversation keeps one row fold into the row notice_more, which
    // gives their number (notice_hidden); when no line has room, notice_more
    // is empty and the heading gives the number. When not even the heading
    // fits above the input, the notice is left out until the pane grows.
    WidgetRect notice, notice_dismiss;
    std::vector<WidgetRect> notice_lines, notice_buttons;
    WidgetRect notice_more;
    int notice_hidden = 0;
    WidgetRect note;                  // the GPU note after the agent's name; empty when collapsed or none
    WidgetRect tag;                   // empty when none
    WidgetRect faults;                // empty when none
    std::vector<WidgetRect> header_buttons;   // in header_actions order
    WidgetRect conversation;
    WidgetRect chips;                 // the draft's row, empty when none
    std::vector<WidgetRect> chip_rects;
    int chips_shown = 0;              // the rest fold into "+N"
    WidgetRect clear;                 // the draft's Clear
    WidgetRect input_row;
    WidgetRect picker;                // empty when the picker is not shown
    bool picker_label = true;         // false: the ▾ mark only
    WidgetRect input;
    WidgetRect send;                  // Send or Cancel
    bool keys = true;                 // the buttons show their keys
};

// Lays the pane out. Caliper's mode keeps its place after the title. What
// collapses first as it narrows: the agent's mode and
// then its version in the header, then the GPU note, then the agent's name in the header, then the picker's name
// (the ▾ mark stays), then the buttons' keys; in the header the faults chip,
// then the state's tag, give way to the buttons when they need the room; the
// draft's chips past what fits fold into "+N". The conversation takes every
// row the others leave.
ChatPaneLayout layout_chat_pane(const ChatPaneInput& in, const ChatLayoutMetrics& m, const ChatMeasure& measure);

// ---- the view -----------------------------------------------------------------------------

// The parts of the pane that only the app has: controls that no command does,
// and the data that only they show. A window without a part draws none of
// it, reads none of its data from its source and calls none of its actions.
struct ChatAppParts {
    bool restart = true;   // the header's Restart
    bool agents = true;    // the agent picker and its list, Custom command, Use Ollama, Local model, and the list
                           // and buttons of the NO AGENT view
    bool draft = true;     // the handoff draft's chips and their Clear
    bool undo = true;      // Undo of a turn
    bool modes = true;     // the menu of Caliper's mode, Shift-Tab, Allow all's note and End, and the
                           // permissions file's notice
    bool faults = true;    // the protocol faults' chip and their list
    static ChatAppParts none() { return {false, false, false, false, false, false}; }
};

// The agent choice of the app, as the picker, the NO AGENT view and the
// custom command's popup show it.
struct ChatAgentChoice {
    struct Agent {
        std::string id;
        std::string title;
        bool found = false;    // every command it needs is on PATH
        bool custom = false;   // the person's custom command
    };
    std::vector<Agent> agents;          // in the picker's order
    std::string chosen;                 // the chosen agent's id
    bool has_agent = false;             // the chosen agent is found
    bool local_model = false;           // the chosen agent is marked as running on a local model
    bool ollama_offer = false;          // Use Ollama is offered
    std::string custom_name;            // the custom agent's name and command line, for its popup
    std::string custom_command;
};

// What the view reads. Each call gives the value of its moment: the view
// reads the state again after an action of the same frame, as SideChat's
// drawing read its own members.
class ChatViewSource {
public:
    virtual ~ChatViewSource() = default;
    // ---- the conversation, as chat.get gives it
    virtual ChatHeader header() const = 0;
    virtual ChatState state() const = 0;   // the header's state as a value
    // In the conversation's order, which is the order of their serials. The
    // view reads the vector by this reference through one frame and its
    // actions, and copies none of it.
    virtual const std::vector<ChatItem>& items() const = 0;
    // The stamp of the last drop of the oldest items, 0 for none: the view
    // then forgets what it kept of the items that went.
    virtual std::uint64_t trim_stamp() const = 0;

    // ---- the app's own data, read only for a part of ChatAppParts that the view has
    virtual std::vector<ChatAction> header_actions() const { return {}; }      // restart: Restart while offered
    virtual std::string permission_note() const { return {}; }               // modes: Allow all's note, "" for none
    // modes: the notice of the changes that other writers made to the
    // permissions file, shared so that a frame copies none of its lines
    virtual std::shared_ptr<const ChatNoticeLines> permission_notice() const { return nullptr; }
    virtual int undoable_turn() const { return 0; }                          // undo: the turn Undo reverses, 0: none
    virtual std::vector<std::string> draft_chips() const { return {}; }      // draft: one noun per context block
    virtual bool draft_blocks() const { return false; }                      // draft: it has context blocks
    virtual const std::vector<caliper_builder::Error>& faults() const;       // faults: the protocol faults
    virtual ChatAgentChoice agents() const { return {}; }                    // agents
};

// What the view does. The conversation's own actions are those of the
// commands chat.send, chat.cancel and chat.answer, and the approval row's
// link; the others belong to a part of ChatAppParts, and the view calls them
// only for a part it has.
class ChatViewActions {
public:
    virtual ~ChatViewActions() = default;
    // ---- the conversation's own
    // Sends the input's text as the person's message. True when it went, and
    // the view empties its input; false keeps the text there, as for a turn
    // that runs (acp.turn_active). A form whose answer comes later returns
    // false while its state is running or cancelling, as the turn rule
    // refuses then; else it returns at once, and when the answer comes it
    // puts back or empties the text through ChatView::set_text().
    virtual bool send(const std::string& text) = 0;
    virtual void cancel() = 0;
    // Answers the open permission request of the item `serial` with the option `option` (its id).
    virtual void answer(std::uint64_t serial, const std::string& option) = 0;
    // A click on an approval's row: the window points at its card.
    virtual void show_approval(const std::string& approval) = 0;

    // ---- the app's own
    virtual void restart() {}                                     // restart
    virtual void choose_agent(const std::string& /*id*/) {}       // agents
    virtual void use_ollama() {}                                  // agents
    virtual void set_local_model(bool /*on*/) {}                  // agents
    // agents: the custom command's name and line; the popup shows an error's code.
    virtual caliper_builder::Error set_custom_agent(const std::string& name, const std::string& line);
    virtual void clear_draft() {}                                 // draft
    virtual void undo_turn(int /*turn*/) {}                       // undo
    // modes: "ask", "accept_edits", "read_only", or "allow_all" from its own menu item only
    virtual void set_permission_mode(const std::string& /*mode*/) {}
    virtual void cycle_permission_mode() {}                       // modes: Shift-Tab
    virtual void set_allow_all(bool /*on*/) {}                    // modes: its menu item and the banner's End
    // modes: the button of the notice's line `line`, which shows `text`
    virtual void permission_notice_act(std::size_t /*line*/, const std::string& /*text*/) {}
    virtual void dismiss_permission_notice() {}                   // modes: the notice's Dismiss
};

// The text widths the view lays its pane out with, in `look`'s faces.
ChatMeasure chat_view_measure(const BlueprintLook& look);

// The layout input of a source's state for a pane, with `header` as the
// source gave it in this frame and `input` the input's text.
ChatPaneInput chat_pane_input(const ChatViewSource& source, const ChatHeader& header, const ChatAppParts& parts,
                              const std::string& input, const WidgetRect& pane);

// The pane of one window.
class ChatView {
public:
    explicit ChatView(ChatAppParts parts = {}) : parts_(parts) {}

    // Draws the pane into `pane` of the current window on the frame thread.
    void draw(const ImRect& pane, const BlueprintLook& look, const ChatViewSource& source, ChatViewActions& actions);

    // The input's text, and the draft's text when the app hands one over.
    const std::string& text() const { return text_; }
    void set_text(std::string text) { text_ = std::move(text); }
    // The input takes the keyboard on the next draw.
    void focus_input() { focus_input_ = true; }
    // Opens the agent picker on the next draw (the captures show it); with the agents part only.
    void open_picker() { picker_open_ = parts_.agents; }
    // Forgets what the view keeps of the conversation's items (shown in full,
    // the Markdown, the groups opened or closed), for a conversation that
    // starts again with new serials, as a chat.get reset of a new chat says.
    // The input's text stays.
    void forget_conversation();
    const ChatAppParts& parts() const { return parts_; }

private:
    void act(ChatAction action, ChatViewActions& actions);
    void send(ChatViewActions& actions);
    // Forgets the Markdown and the shown-in-full marks of the items that went.
    void forget_gone(const std::vector<ChatItem>& items);

    ChatAppParts parts_;
    std::string text_;
    bool picker_open_ = false;
    bool focus_input_ = false;
    bool input_active_ = false;    // the input had the keyboard last frame (Shift-Tab)
    bool mode_menu_open_ = false;
    bool custom_open_ = false;
    std::string custom_line_, custom_name_;
    caliper_builder::Error custom_error_;
    bool diagnostics_open_ = false;
    std::map<std::string, bool> group_open_;   // groups the person opened or closed
    // Items shown in full, by serial: a thought's whole text, a permission
    // request's unified diff in place of its compact one.
    std::set<std::uint64_t> expanded_;
    // The agent's text as it is drawn (chat_markdown.h), by the item's
    // serial, so that the conversation losing its oldest items lays out none
    // again; an item's text that grew is parsed again from its last finished
    // block, and laid out again from the first block that changed.
    std::map<std::uint64_t, MdDocument> markdown_;
    std::uint64_t trim_seen_ = 0;   // the source's trim stamp at the last forget_gone()
    size_t drawn_items_ = 0;
    bool follow_ = true;
};

}  // namespace caliper_host
