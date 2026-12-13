#pragma once
// ============================================================================
// The landing screen: the start screen that Caliper App shows on launch and
// after Home, in the Sternbild house style, drawn with Dear ImGui for every
// renderer backend (Metal, Vulkan).
//
// Layout:
//   command bar   the command line (searches the projects, filters the demos
//                 and the instruments, Enter opens), the live-run area (the
//                 attached live session with F5 Live page; jobs), and the
//                 line's actions as key buttons: ⌘K Command, ↑ ↓, esc Clear,
//                 ⌘, Agent. No instrument is current here, so no instrument
//                 shows in the bars
//   rail          the Caliper icon in full colour, CALIPER and the version, and
//                 the four sections, ⌘1–⌘4 (JetBrains Welcome screen):
//                   Projects     the recent projects (recent_projects.h), newest
//                                first, with New Project, F2 Open Project and
//                                F4 Attach Session. Home also offers the shipped
//                                MNIST demo and the current or latest run.
//                   Demos        the built-in demos and the demo inspector
//                   Instruments  the installed instruments and the Inspector
//                   Sessions     the live sessions of training scripts and the
//                                streams of caliper.serve(), Attach and the
//                                stream link field
//   jobs tray     above the status bar while a job runs or a failure is kept
//                 (drawn by the host through Context::after_bars)
//   status bar    the newest event, which opens the Event Log (When, Event,
//                 Object, Detail; JetBrains status bar and Event Log), then
//                 backend · GPU · memory · instrument count at the bar's right
//
// Shared teal roles mark selection, focus and active states.
// Gold marks the primary action and run figures.
// ============================================================================

#include "demo_workspace.h"
#include "folder_picker.h"
#include "pages/recent_projects.h"
#include "../../caliper_versions.gen.h"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <optional>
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
    // The rail's sections, in rail order (⌘1–⌘4).
    enum class Section { projects, demos, instruments, sessions };

    // The live session the app is attached to. It stays attached while the
    // landing shows (only Detach on the live page, or attaching another,
    // ends it), so the landing shows it and the way back to its page.
    struct LiveSession {
        std::string session;   // its session id, as the session list names its row
        std::string script;
        bool ended = false;    // the script has exited; its last frames stay
    };

    struct RunPreview {
        struct Sample {
            double value = 0.0;
            std::optional<std::uint64_t> step;
        };
        std::string id;
        bool detached = false;
        std::string script;
        std::string state;
        std::string workspace;
        std::string instrument;
        std::optional<std::uint64_t> step;   // latest checkpoint, not the instrument cursor
        std::optional<Sample> accuracy;     // fraction from the same run
        std::optional<Sample> loss;
    };

    // A built-in demo shown in Demos, with its non-blocking Python feature
    // readiness state.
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
    // A saved instrument's file actions, and `save`: the first save of an
    // instrument that was never saved, which asks for its name.
    enum class FileAction { open_copy, duplicate, rename, remove, save_copy, save };

    // Everything the screen reads each frame. The loader is read live so
    // statuses are always fresh; `launch` reproduces a row activation.
    struct Context {
        caliper_host::InstrumentLoader* loader = nullptr;
        const SavedRows* saved = nullptr;
        bool saved_loading = false;
        std::string saved_error;
        std::function<void(FileAction, const std::string&)> file_action;
        const char* renderer_name = "";          // "metal" / "vulkan"
        // The release version under the rail's wordmark, from registry/versions.toml.
        // It is not the host compatibility version that min_host checks.
        const char* version = CALIPER_VERSION_PRODUCT;
        std::function<void(int)> launch;         // launch instrument by loader index
        // Unload and relaunch a quarantined instrument (loader index); offered
        // only when InstrumentLoader::restartable says so.
        std::function<void(int)> restart;
        std::function<void(const std::string&)> stop_instrument;
        // Sessions (F4 Attach Session): the live sessions (relisted once a
        // second while the section shows) and attach-by-token. Null when the
        // build has no live sessions; Attach Session then says why.
        caliper_live::SessionList* sessions = nullptr;
        std::function<void(const std::string&)> attach;
        // Called after the command bar and the status bar, before the rail and
        // the sections: the host's jobs tray takes its strip above the status
        // bar here, and the screen fills what is left.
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
        const RunPreview* run_preview = nullptr;
        std::function<void()> reopen_run_workspace;
        std::function<void()> connect_run;
        // A blueprint-based instrument's facts for the Inspector, from its blueprint
        // file. Null, or false, leaves the rows that need them out.
        std::function<bool(const caliper_host::InstrumentEntry&, BlueprintInstrumentFacts*)> blueprint_facts;
        // A file's path as the Inspector shows it: relative to the workspace
        // for a file in it, else with the home folder written "~", as the
        // Event Log writes paths. Null shows the path as it is.
        std::function<std::string(const std::string&)> shown_path;
        // ⌘, Agent (Ctrl+, elsewhere): the widget agent's settings
        // (builder/agent_settings.h), at the command bar's right end. Null
        // leaves the button out.
        std::function<void()> agent_settings;
        // Built-in demos discovered from shipped_examples_dir(), with live
        // Python feature readiness. Empty leaves the Demos table empty.
        std::vector<DemoEntry> demos;
        // Launch a ready built-in demo by demo.id (materializes its workspace,
        // switches workspace, opens its default instrument, and starts [run]).
        std::function<void(const std::string& demo_id)> launch_demo;
        std::function<void(const std::string& demo_id)> update_demo;
        // Install a missing Python feature (e.g. "examples") in the background.
        std::function<void(const std::string& feature_id)> install_feature;
        // Projects: the recent projects, newest first (recent_projects.h), and
        // the list's revision, so the screen checks which folders still exist
        // when the list changes and when the screen appears. Null lists none.
        const std::vector<caliper_host::RecentProject>* recent = nullptr;
        uint64_t recent_revision = 0;
        // The open project: the workspace's folder, "" while a demo's own
        // workspace is open (a demo does not enter the list).
        std::string open_project;
        // Open Project's folder, and a row's Open, double click or Enter: open
        // the folder as the workspace and show it; for the open project, show
        // its workspace again. Null disables them.
        std::function<void(const std::string& folder)> open_project_folder;
        // The platform's folder chooser for Open Project and New Project's
        // Browse (folder_picker.h): NSOpenPanel on macOS. Null draws the in-app
        // folder dialog instead, on the platforms that have no native one.
        caliper_host::FolderChooser choose_folder;
        // New Project's Create: make <location>/<name> and open it; false, with
        // the reason in `why`, keeps the form open.
        std::function<bool(const std::string& name, const std::string& location, std::string* why)> new_project;
        // Remove from Recent Projects (the folder stays on disk).
        std::function<void(const std::string& folder)> remove_recent;
        // Show in Finder in a row's menu: the folder selected in the file
        // manager (folder_picker.h, reveal_in_finder). Null leaves the item out.
        std::function<void(const std::string& folder)> show_in_finder;
    };

    // Draws one frame of the landing page. Owns its windows; the caller has
    // already called renderer->new_frame().
    void draw(const Context& ctx);

    // Appends an event to the log (When, Event, Object, Detail; newest first,
    // relative time). `event` is a short verb ("launch", "scanned", "home");
    // `object` the thing it acted on; `detail` optional.
    void log(std::string event, std::string object = {},
             std::string detail = {});
    // The same for the person's own actions: navigation ("open <title>",
    // "home <title>") and the journal lines of commands from the "ui" origin.
    // The Event Log lists them, and the status bar on Home skips them.
    void log_own(std::string event, std::string object = {}, std::string detail = {});

    // The command line's text, as the line holds it (the hidden input
    // driver's `command-line` step reads it).
    const std::string& command_text() const { return command_; }

    // The section the rail shows, and a change of it.
    Section section() const { return section_; }
    void show_section(Section s) { section_ = s; }

    // Index into the loader of the selected row of Instruments, or -1.
    // Survives launches so Home returns to the same row.
    int selected_index() const;
    // Selects an Instruments row by loader index (a launch that did not come
    // from a row, so Home still returns to it); -1 clears the selection.
    // Resolved on the next draw, and kept in view.
    void select(int index) {
        pending_select_ = index;
        if (index < 0) sel_instrument_ = -1;
        scroll_to_selected_ = true;
    }
    // Selected built-in demo id, or "".
    const std::string& selected_demo() const { return selected_demo_; }
    void select_demo(const std::string& id) {
        selected_demo_ = id;
        scroll_to_selected_ = true;
    }
    // The selected recent project's folder, or "".
    const std::string& selected_project() const { return selected_project_; }
    // Shows Projects with that recent project selected, from the next frame
    // on (the launch's newest project whose folder is gone).
    void select_project(const std::string& folder) {
        section_ = Section::projects;
        pending_project_select_ = folder;
        scroll_to_selected_ = true;
    }
    // The recent projects the last frame listed, as "name" or "name:STATUS"
    // (OPEN, NOT FOUND) joined by commas (the driver's `landing recent` step).
    const std::string& recent_rows() const { return recent_text_; }
    // The built-in demos Demos listed in the last frame, by demo id.
    const std::vector<std::string>& demo_rows() const { return demo_row_ids_; }
    std::string row_status_text(const std::string& id) const {
        const auto it = row_status_.find(id);
        return it == row_status_.end() ? "" : it->second;
    }
    // Named screen rectangles recorded on the last frame ("demo:<id>",
    // "inspector:primary", "section:demos", "recent:<name>", ...).
    bool item_rect(const std::string& name, float rect[4]) const;
    // Answers the folder request that waits, as the chooser's Open does (the
    // driver's `landing choose` step); false when no request waits.
    bool choose_folder(const std::string& folder);
    // The entry that the status bar's left shows, as "event  object", "" for
    // none, and the number of entries the Event Log lists.
    const std::string& status_event() const { return status_event_; }
    size_t log_size() const { return log_.size(); }
    // The newest log entry's detail text, or "" when the log is empty.
    std::string last_activity_detail() const { return log_.empty() ? std::string() : log_.back().detail; }
    // Plain-text requirement line shown in the demo inspector for the
    // selected built-in demo when a Python feature is missing, or "" otherwise.
    const std::string& inspector_requires_text() const { return inspector_requires_text_; }

    // Formats the missing-feature guidance message for a built-in demo.
    static std::string demo_missing_feature_message(const std::string& title,
                                                    const std::vector<std::string>& missing_features);

private:
    enum class LogKind { event, own };
    struct LogLine {
        double time_sec = 0.0;   // wall clock at log(), seconds since the epoch
        std::string event;
        std::string object;
        std::string detail;
        LogKind kind = LogKind::event;
    };
    // A recent project as Projects lists it this frame.
    struct RecentRow {
        std::string path;
        std::string name;     // the folder name
        std::string parent;   // the parent folder, the home folder written "~"
        bool exists = true;
        bool open = false;
    };
    // What the folder dialog answers.
    enum class FolderFor { none, open_project, location };

    // One frame (landing_screen.cpp).
    void draw_command_bar();
    void draw_body(const Context& ctx);
    void draw_rail(const Context& ctx, float x0, float y0, float x1, float y1);
    void draw_projects(const Context& ctx, float x0, float y0, float x1, float y1);
    void draw_recent(const Context& ctx, bool overview = false);
    void draw_no_projects(const Context& ctx);
    void draw_featured_demo(const DemoEntry& entry, const Context& ctx);
    void draw_run_preview(const Context& ctx);
    void draw_demos(const Context& ctx);
    void draw_sessions(const Context& ctx);
    // The session list's row of the attached live session.
    bool attached(const caliper_live::SessionEntry& e) const;
    void draw_instruments(const Context& ctx);
    void draw_inspector(const Context& ctx);
    // The selected instrument's actions: ⏎ Open or Launch, the file actions,
    // ⌘R Restart, Stop or the reason it cannot launch.
    void draw_launch_footer(int index, const Context& ctx);
    void draw_row_status(const caliper_host::InstrumentEntry& entry, const SavedRow* saved, bool selected, const Context& ctx);
    void remember_item(const std::string& name);
    void remember_rect(const std::string& name);
    void draw_file_actions(const SavedRow& row, const Context& ctx);
    void draw_inspector_rows(const caliper_host::InstrumentEntry& e, const Context& ctx);
    void draw_demo_inspector(const DemoEntry& entry, const Context& ctx);
    void draw_demo_action(const DemoEntry& entry, const Context& ctx, bool featured);
    void draw_new_project(const Context& ctx);
    // Asks for a folder: the platform's chooser when the context has one, else
    // the in-app dialog. One request at a time.
    void request_folder(const Context& ctx, FolderFor what, const std::string& start);
    void open_folder_dialog(FolderFor what, const std::string& start);
    void draw_folder_dialog(FolderFor what);
    // The answer to the request that waits, once it came: New Project's
    // location, or the folder that Open Project opens.
    void take_folder_answer();
    void draw_status_bar(const Context& ctx);
    // The status bar's newest event, cut to `room`, and the Event Log window
    // it opens and closes (landing_screen.cpp, Event Log).
    void draw_event_log(float room);
    // Filters the loader by command_ and sorts by the table's sort spec.
    void rebuild_rows(const Context& ctx);
    void rebuild_demo_rows(const Context& ctx);
    void rebuild_recent(const Context& ctx);
    void keep_selections(const Context& ctx);
    const DemoEntry* find_selected_demo(const Context& ctx) const;
    void step_list(int step);
    void activate(const Context& ctx);
    void activate_demo(const DemoEntry& entry, const Context& ctx);
    void open_project(const RecentRow& row);
    std::string dialog_start() const;

    Section section_ = Section::projects;
    int sel_instrument_ = -1;        // loader index of the selected instrument (Instruments)
    int pending_select_ = -2;        // select(): resolved on the next draw; -2 for none
    std::string selected_demo_;      // built-in demo id of the selected demo row
    std::string selected_project_;   // folder of the selected recent project
    std::string pending_project_select_;   // select_project(): applied once the row is listed
    std::string open_project_;       // Context::open_project of the last frame
    std::function<void()> agent_settings_;   // Context::agent_settings, for the command bar
    bool has_live_ = false;          // Context::live was set this frame ...
    LiveSession live_;               // ... and is this, for the command bar
    std::function<void()> show_live_;
    bool pending_show_live_ = false; // F5 / Live page: the live page after the frame
    bool pending_run_action_ = false;
    std::string command_;            // command-line text (searches projects, filters demos and instruments)
    unsigned int command_id_ = 0;    // the command line's ImGuiID, for its edit state
    bool focus_command_ = false;     // ⌘K / Ctrl+K: focus the command line
    std::vector<LogLine> log_;

    std::vector<int> rows_;          // visible loader indices, filtered + sorted
    std::vector<int> instrument_rows_;  // of which the installed instruments, in Instruments
    std::vector<size_t> demo_rows_;  // visible indices into Context::demos, filtered
    std::vector<std::string> demo_row_ids_;  // visible built-in demo ids, in order
    std::vector<RecentRow> recent_;  // the recent projects, with existence and openness
    std::vector<size_t> recent_shown_;   // of which those the command line matches
    std::string recent_text_;        // recent_rows()
    uint64_t recent_revision_ = ~uint64_t(0);   // Context::recent_revision when recent_ was built
    std::string recent_open_for_;    // Context::open_project when recent_'s open flags were set
    int project_instruments_ = 0;    // the open project's own instruments, which Instruments leaves out
    int sort_column_ = 3;            // Instruments sort column (TAG) ...
    bool sort_descending_ = false;   // ... and direction, from the table spec
    bool command_active_ = false;    // the command line is being edited
    bool enter_requested_ = false;   // Enter on the command line or a list
    bool enter_from_command_ = false;
    bool scroll_to_selected_ = false;  // keyboard moved the selection
    int pending_launch_ = -1;        // activation, run after the frame is drawn
    int pending_restart_ = -1;       // Restart, run after the frame like a launch
    std::string pending_demo_update_;
    std::string pending_demo_launch_;      // ready built-in demo id to launch after frame
    std::string pending_install_feature_;  // missing Python feature id to install after frame
    std::string pending_open_project_;     // a folder to open as the workspace after the frame
    std::string pending_remove_recent_;    // a folder to take off the recent list after the frame
    std::string pending_show_in_finder_;   // a folder to show in Finder after the frame
    float empty_actions_w_ = 0.0f;         // the empty list's two buttons, measured last frame
    std::string inspector_requires_text_;
    struct Rect4 { float v[4] = {0, 0, 0, 0}; };
    std::map<std::string, Rect4> item_rects_;
    std::map<std::string, std::string> row_status_;
    // Sessions: the selection is the session token, so a relist keeps it.
    bool open_sessions_ = false;     // F4 / Attach Session: show Sessions after the frame
    std::string session_selected_;
    std::string pending_attach_;     // Enter / double-click: attach after the frame
    std::string stream_link_;        // the stream link typed or pasted under the list
    bool stream_link_active_ = false;   // the link field had the keys last frame
    std::string pending_attach_url_; // Attach link: attach after the frame
    bool scroll_to_session_ = false;
    // New Project's form and the folder request.
    bool new_project_open_ = false;  // the form opens on the next frame
    std::string new_name_, new_location_, new_error_;
    FolderFor folder_for_ = FolderFor::none;   // the folder request that waits answers this
    bool native_request_ = false;    // ... through the platform's chooser, not the in-app dialog
    // The chooser's answer, which arrives between frames: shared with its
    // callback, so a late answer never reaches a request that has ended.
    struct FolderAnswer {
        bool answered = false;
        std::string folder;          // "" for Cancel
    };
    std::shared_ptr<FolderAnswer> folder_answer_;
    std::string chosen_folder_;      // choose_folder(): the in-app dialog's answer on the next frame
    bool open_dialog_ = false;       // F2 / Open Project: the folder dialog opens after the frame
    int last_frame_ = -1;            // ImGui frame of the previous draw()
    int select_step_ = 0;            // ↑ ↓ buttons: rows to move this frame
    float command_right_w_ = 0.0f;   // right-aligned block, measured last frame
    float updown_w_ = 0.0f;          // command-bar ↑ ↓ buttons + gap, when drawn
    float project_buttons_w_ = 0.0f; // Projects' three buttons, measured last frame
    float content_rect_[4] = {0, 0, 0, 0};   // the area right of the rail, for the folder dialog
    bool event_log_open_ = false;    // the Event Log window shows
    std::string status_event_;       // status_event(), set each frame
    float status_facts_w_ = 0.0f;    // the status bar's facts, measured last frame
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
