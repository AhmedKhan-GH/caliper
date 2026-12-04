#pragma once
// ============================================================================
// The landing screen: a workstation home in the Sternbild house style, drawn
// with Dear ImGui for every renderer backend (Metal, Vulkan). It replaced an
// older intro screen and the plain launcher list.
//
// Layout (top to bottom):
//   command bar   masthead (mark + CALIPER), the command line (filters the
//                 instruments, Enter launches), the live-run area (the
//                 attached live session with F5 Live page, the way back to
//                 its page; jobs), and the line's actions as key buttons:
//                 ⌘K Command, ↑ ↓, esc Clear
//   dock space    four panes in ImGui docking, first-run layout built with
//                 DockBuilder and persisted in the app-data imgui.ini:
//                   Projects     (the person's own work: the open
//                                 workspace's dashboards, its blueprint-based
//                                 instruments, with name, id and status, one
//                                 selection and one ↑↓ list with Instruments,
//                                 Enter / double-click open; under them, or
//                                 alone as the empty state, the ways in: F2
//                                 Open folder disabled with the reason "not
//                                 yet available"; F3 New dashboard, a new
//                                 blueprint in build mode, titled by "new <title>"
//                                 on the command line; F4 Attach to process
//                                 opens the live sessions of training scripts
//                                 and the streams of caliper.serve() here:
//                                 script, pid, start time, state, views; ↑↓
//                                 select, Enter / double-click attach, or
//                                 show the attached one's page, esc back)
//                   Instruments  (installed instruments, every instrument but
//                                 the workspace's dashboards: name, id,
//                                 version, tag, status; ↑↓ select, Enter /
//                                 double-click launch)
//                   Inspector    (the selected instrument's manifest: id,
//                                 version, tag, summary, libtorch, required /
//                                 optional services, data schema, SDK, status
//                                 text, binary path; ⏎ Launch plate,
//                                 and ⌘R Restart beside it for an instrument
//                                 quarantined by a C++ exception)
//                   Activity     (host log: renderer, scans, launches, jobs,
//                                 live sessions attached, ended, detached)
//   jobs tray     above the status bar while a job runs or a failure is kept
//                 (drawn by the host through Context::after_bars)
//   status bar    backend · GPU · memory · instrument count (facts, no actions)
//
// Patterns named in the implementation: status bar (VS Code / JetBrains),
// command bar of key buttons (Bloomberg command line and function keys),
// dense tables with keyboard navigation and one accent for selection
// (Bloomberg, W&B run tables), docked panes (Launchpad, Blender areas),
// overview first / details on demand (Shneiderman), honest disabled actions.
// ============================================================================

#include "demo_workspace.h"

#include <cstddef>
#include <functional>
#include <map>
#include <string>
#include <vector>

namespace caliper_host { class InstrumentLoader; struct InstrumentEntry; }
namespace caliper_live { class SessionList; struct SessionEntry; }

// What the Inspector shows of a blueprint-based instrument, read from its blueprint by
// the app (src/host/builder/blueprint_page.h): the blueprint's format version
// (caliper_blueprint) and its numbers of panels and sources, or why the blueprint does
// not read.
struct BlueprintInstrumentFacts {
    long long format = -1;
    size_t panels = 0;
    size_t sources = 0;
    std::string error;
};

class LandingScreen {
public:
    // The live session the app is attached to. It stays attached while the
    // landing shows (only Detach on the live page, or attaching another,
    // ends it), so the landing shows it and the way back to its page.
    struct LiveSession {
        std::string session;   // its session id, as the session list names its row
        std::string script;
        bool ended = false;    // the script has exited; its last frames stay
    };

    // A built-in demo shown in Projects above dashboards / Way in, with its
    // non-blocking Python feature readiness state.
    struct DemoEntry {
        caliper_host::BuiltInDemo demo;
        bool checking = false;                      // background feature probe in flight
        std::vector<std::string> missing_features;  // missing Python features (e.g. "examples")
        std::string installing_feature;             // non-empty while installing a feature
        bool can_install = false;                   // in-app install is available for missing_features
        std::string install_note;                   // optional diagnostic from the last install
    };

    struct SavedRow {
        std::string id;
        std::string title;
        bool original = false;
        bool read_only = false;
        bool dirty = false;
    };
    using SavedRows = std::map<std::string, SavedRow>;
    enum class FileAction { open_copy, duplicate, rename, remove, save_copy };

    // Everything the screen reads each frame. The loader is read live so
    // statuses are always fresh; `launch` reproduces a row activation.
    struct Context {
        caliper_host::InstrumentLoader* loader = nullptr;
        const SavedRows* saved = nullptr;
        bool saved_loading = false;
        std::string saved_error;
        std::function<void(FileAction, const std::string&)> file_action;
        const char* renderer_name = "";          // "metal" / "vulkan"
        std::function<void(int)> launch;         // launch instrument by loader index
        // Unload and relaunch a quarantined instrument (loader index); offered
        // only when InstrumentLoader::restartable says so.
        std::function<void(int)> restart;
        std::function<void(const std::string&)> stop_instrument;
        // F4 Attach to process: the live sessions (relisted once a second
        // while the landing is drawn) and attach-by-token. Null when the build
        // has no live sessions; the F4 button then says why.
        caliper_live::SessionList* sessions = nullptr;
        std::function<void(const std::string&)> attach;
        // Called after the command bar and the status bar, before the dock
        // space: the host's jobs tray takes its strip above the status bar
        // here, and the panes fill what is left.
        std::function<void()> after_bars;
        // Attach to a network stream by its link (wire protocol v3): the ws://
        // link, or the http:// page link that caliper.serve() prints. Null
        // hides the link field under the session list. A stream listed from
        // its stream file attaches through it too, with the file's link.
        std::function<void(const std::string&)> attach_url;
        // The attached live session, or null. With it the command bar shows
        // the live diamond, its script and F5 Live page, which calls
        // show_live, as F5 does; its row of the session list reads
        // "attached", and Enter on it calls show_live too.
        const LiveSession* live = nullptr;
        std::function<void()> show_live;
        // The builder session's open blueprint, by its title ("" for none): the
        // command bar shows it with F6 Dashboard, which calls show_blueprint, as
        // F5 does for the live page, so that a dashboard left with Home, or
        // one an agent opened behind an instrument's page, has a way back.
        std::string open_blueprint;
        std::function<void()> show_blueprint;
        // A blueprint-based instrument's facts for the Inspector, from its blueprint
        // file. Null, or false, leaves the rows that need them out.
        std::function<bool(const caliper_host::InstrumentEntry&, BlueprintInstrumentFacts*)> blueprint_facts;
        // F3 New dashboard, the Projects way in: a new blueprint titled `title`
        // ("" for one without a title), opened in build mode. The command
        // line's "new <title>" and Enter does the same. Null disables it.
        std::function<void(const std::string& title)> new_blueprint;
        // A file's path as the Inspector shows it: relative to the workspace
        // for a file in it, else with the home folder written "~", as the
        // Activity pane writes paths. Null shows the path as it is.
        std::function<std::string(const std::string&)> shown_path;
        // ⌘, Agent (Ctrl+, elsewhere): the widget agent's settings
        // (builder/agent_settings.h), at the command bar's right end. Null
        // leaves the button out.
        std::function<void()> agent_settings;
        // Built-in demos discovered from shipped_examples_dir(), with live
        // Python feature readiness. Empty leaves the Demos table out.
        std::vector<DemoEntry> demos;
        // Launch a ready built-in demo by demo.id (materializes its workspace,
        // switches workspace, opens its default instrument, and starts [run]).
        std::function<void(const std::string& demo_id)> launch_demo;
        std::function<void(const std::string& demo_id)> update_demo;
        // Install a missing Python feature (e.g. "examples") in the background.
        std::function<void(const std::string& feature_id)> install_feature;
    };

    // Draws one frame of the landing page. Owns its windows and dock space;
    // the caller has already called renderer->new_frame().
    void draw(const Context& ctx);

    // Appends an Activity row (landing/final: WHEN / EVENT / OBJECT / DETAIL,
    // newest first, relative time). `event` is a short verb ("launch",
    // "scanned", "home"); `object` the thing it acted on; `detail` optional.
    void log(std::string event, std::string object = {},
             std::string detail = {});

    // The command line's text, as the line holds it (the hidden input
    // driver's `command-line` step reads it).
    const std::string& command_text() const { return command_; }

    // Index into the loader of the selected row, or -1. Survives launches so
    // Home returns to the same row.
    int selected_index() const { return selected_; }
    // Selects a row by loader index (a launch that did not come from a row,
    // so Home still returns to it); kept in view on the next draw.
    void select(int index) {
        selected_ = index;
        if (index >= 0) selected_demo_.clear();
        scroll_to_selected_ = true;
    }
    // Selected built-in demo id, or "" when an instrument or dashboard is selected.
    const std::string& selected_demo() const { return selected_demo_; }
    void select_demo(const std::string& id) {
        selected_demo_ = id;
        if (!id.empty()) selected_ = -1;
        scroll_to_selected_ = true;
    }
    // The dashboards Projects listed in the last frame, by loader index, in
    // their order (the hidden input driver's `landing projects` step).
    const std::vector<int>& project_rows() const { return project_rows_; }
    // The built-in demos Projects listed in the last frame, by demo id.
    const std::vector<std::string>& demo_rows() const { return demo_row_ids_; }
    std::string row_status_text(const std::string& id) const {
        const auto it = row_status_.find(id);
        return it == row_status_.end() ? "" : it->second;
    }
    // Named screen rectangles recorded on the last frame ("demo:<id>", "inspector:primary").
    bool item_rect(const std::string& name, float rect[4]) const;
    // The most recent Activity entry's detail text, or "" when Activity is empty.
    std::string last_activity_detail() const { return log_.empty() ? std::string() : log_.back().detail; }
    // Plain-text requirement line shown in Inspector for the currently selected
    // built-in demo when a Python feature is missing, or "" otherwise.
    const std::string& inspector_requires_text() const { return inspector_requires_text_; }

    // Formats the missing-feature guidance message for a built-in demo.
    static std::string demo_missing_feature_message(const std::string& title,
                                                    const std::vector<std::string>& missing_features);

private:
    struct LogLine {
        double time_sec = 0.0;   // wall clock at log(), seconds since the epoch
        std::string event;
        std::string object;
        std::string detail;
    };

    // One frame, top to bottom (landing_screen.cpp).
    void draw_command_bar();
    void draw_dock_space();
    void draw_projects(const Context& ctx);
    void draw_demos(const Context& ctx, float height);        // Projects' table of built-in demos
    void draw_dashboards(const Context& ctx, float height);   // Projects' table of dashboards
    void draw_sessions(const Context& ctx);   // Projects in attach mode (F4)
    // The session list's row of the attached live session.
    bool attached(const caliper_live::SessionEntry& e) const;
    void draw_instruments(const Context& ctx);
    void draw_inspector(const Context& ctx);
    void draw_row_status(const caliper_host::InstrumentEntry& entry, const SavedRow* saved, bool selected, const Context& ctx);
    void remember_item(const std::string& name);
    void draw_file_actions(const SavedRow& row, const Context& ctx);
    void draw_inspector_rows(const caliper_host::InstrumentEntry& e, const Context& ctx);
    void draw_demo_inspector(const DemoEntry& entry, const Context& ctx);
    void draw_activity();
    void draw_status_bar(const Context& ctx);
    // Filters the loader by command_ and sorts by the table's sort spec.
    void rebuild_rows(const Context& ctx);
    void rebuild_demo_rows(const Context& ctx);
    const DemoEntry* find_selected_demo(const Context& ctx) const;
    void apply_selection_step(int step);
    void activate_demo(const DemoEntry& entry, const Context& ctx);

    int selected_ = -1;
    std::string selected_demo_;      // built-in demo id when a demo row is selected
    std::function<void()> agent_settings_;   // Context::agent_settings, for the command bar
    bool has_live_ = false;          // Context::live was set this frame ...
    LiveSession live_;               // ... and is this, for the command bar
    std::function<void()> show_live_;
    bool pending_show_live_ = false; // F5 / Live page: the live page after the frame
    std::string open_blueprint_;          // Context::open_blueprint, for the command bar
    std::function<void()> show_blueprint_;
    bool pending_show_blueprint_ = false; // F6 / Dashboard: the blueprint page after the frame
    std::string command_;            // command-line text (filters instruments)
    unsigned int command_id_ = 0;    // the command line's ImGuiID, for its edit state
    bool focus_command_ = false;     // ⌘K / Ctrl+K: focus the command line
    bool layout_built_ = false;      // first-run DockBuilder layout attempted
    std::vector<LogLine> log_;

    std::vector<int> rows_;          // visible loader indices, filtered + sorted
    std::vector<int> project_rows_;  // of which the workspace's dashboards, under Projects
    std::vector<size_t> demo_rows_;  // visible indices into Context::demos, filtered
    std::vector<std::string> demo_row_ids_;  // visible built-in demo ids, in order
    int dashboards_ = 0;             // the workspace's dashboards, filtered or not
    int sort_column_ = 3;            // Instruments sort column (TAG) ...
    bool sort_descending_ = false;   // ... and direction, from the table spec
    bool command_active_ = false;    // the command line is being edited
    bool enter_requested_ = false;   // Enter on the command line or the table
    bool enter_from_command_ = false;
    bool scroll_to_selected_ = false;  // keyboard moved the selection
    int focus_instruments_ = 0;      // frames left to hand focus to the table
    const char* focus_pane_ = nullptr;  // ⌘1–⌘4: pane to focus after the frame
    int pending_launch_ = -1;        // activation, run after the frame is drawn
    int pending_restart_ = -1;       // Restart, run after the frame like a launch
    std::string pending_demo_update_;
    std::string pending_demo_launch_;      // ready built-in demo id to launch after frame
    std::string pending_install_feature_;  // missing Python feature id to install after frame
    bool pending_new_ = false;       // F3 / "new <title>": a new blueprint after the frame
    std::string pending_new_title_;
    std::string inspector_requires_text_;
    struct Rect4 { float v[4] = {0, 0, 0, 0}; };
    std::map<std::string, Rect4> item_rects_;
    std::map<std::string, std::string> row_status_;
    // F4 Attach to process: Projects lists the live sessions instead of the
    // ways in. The selection is the session token, so a relist keeps it.
    bool attach_mode_ = false;
    bool open_sessions_ = false;     // F4 / the button: enter attach mode after the frame
    std::string session_selected_;
    std::string pending_attach_;     // Enter / double-click: attach after the frame
    std::string stream_link_;        // the stream link typed or pasted under the list
    bool stream_link_active_ = false;   // the link field had the keys last frame
    std::string pending_attach_url_; // Attach link: attach after the frame
    bool scroll_to_session_ = false;
    bool projects_focused_ = false;  // Projects had focus last frame (owns Esc then)
    int focus_projects_ = 0;         // frames left to hand focus to Projects
    int last_frame_ = -1;            // ImGui frame of the previous draw()
    int select_step_ = 0;            // ↑ ↓ buttons: rows to move this frame
    float command_right_w_ = 0.0f;   // right-aligned block, measured last frame
    float updown_w_ = 0.0f;          // command-bar ↑ ↓ buttons + gap, when drawn
};

// Status-bar items every page shares (VS Code status bar): the backend,
// uppercased, then the device name. Call between sternbild::status_bar_begin()
// and status_bar_end(); page-specific items follow.
void draw_host_status_items(const char* renderer_name);
// A fact of the app's that every page's status bar shows after the machine,
// such as the address of Caliper API while it runs; "" shows nothing.
void set_host_status_note(std::function<std::string()> note);
// A setting that every page's status bar shows in the accent while it is on,
// such as an agent's Allow all mode; "" shows nothing.
void set_host_status_flag(std::function<std::string()> flag);
