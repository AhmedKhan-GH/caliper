#pragma once
// ============================================================================
// builder_pane.h: the WYSIWYG builder pane (design/builder-pane.md;
// design/builder-overview.md, item 7 and the placement sketch). Someone
// builds a dashboard by hand: picks a source in the Sources palette, picks a
// primitive, gets a panel on the canvas, arranges the panels, edits their
// properties, and sees the blueprint text follow. Every edit is a command from the
// `builder` origin through the session's command layer, so it is journaled
// and can be undone, and one gesture is one undo step: the commands of a
// gesture share a group, and a value that is dragged or typed sends each
// change with a merge key under the group of its gesture.
//
// Build mode adds two columns and a strip beside the page's own canvas:
//   - Sources (left, upper): the catalog's sources grouped by kind, and the
//     open blueprint's own sources, each with its name and its shape or columns in
//     the terse style of the panel headers; a filter; a tabular source's
//     columns as children. Metrics are grouped by run, newest first, each run
//     opening to its metrics, the newest kPaneRunsShown runs until Show all;
//     the filter searches every run. The catalog is listed per kind, so that
//     metrics never crowd the other kinds out of a list cut at its limit.
//     The group Pieces lists every piece of piece.list (the library, the
//     workspace and the open blueprint's inline pieces), each as <name>@<version>
//     with its source and its one line; dragging one onto a scene panel, or
//     selecting it and Add with a scene panel focused, makes a program that
//     is an instance of it drawing in that panel (program.create).
//     Dragging a source or a column onto the canvas or
//     onto a panel's slot is the main gesture; select, then Add (⏎) is the
//     other way.
//   - Primitives (left, lower): the seven primitives as nouns. Adding one
//     makes a panel bound to the selected source by the pane's rules
//     (pane_auto_bind()); one the selection does not fit is faint, with the
//     validator's message in its tooltip.
//   - The canvas is the blueprint runtime's own drawing. A click focuses a panel;
//     its title strip drags it onto another panel's edge or centre
//     (layout.place, or layout.set for a place layout.place cannot name); a
//     divider drags its split's ratio (layout.set); ⌫ removes the focused
//     panel. While something is dragged, the rectangle where it would land
//     is outlined, computed with the layout of the blueprint it would make.
//   - Properties (right, upper): the focused panel's id, primitive, title,
//     bindings (one row per slot; each a choice among the blueprint's sources and
//     columns, the ones that do not fit faint with the validator's message
//     in a tooltip and refused before anything is sent) and exactly the
//     options its primitive takes; or the focused source's id, catalog id,
//     shape and transforms, with the shape after each step as the validator
//     computes it; or, with no focus, the blueprint's own title and description.
//   - The blueprint text (under the canvas, toggled): the open blueprint's canonical
//     TOML, read-only, or a draft with Edit that is applied by blueprint.set_text
//     whenever it validates, with the validator's diagnostics at their lines.
//
// Text is the source of truth, and the pane keeps no blueprint of its own: the
// canvas, the Properties and the strip read one OpenBlueprint of the session (the
// blueprint and its canonical text, read under the session's lock), read again
// after every command the pane sends and whenever the port's version moves
// (the journal, in the app). Every change from any of them is a command on
// the session. A draft is the one thing that can differ from the open text:
// it is applied the moment it validates, and while it does not, it carries
// its diagnostics and the pane refuses every other edit, so no edit is lost
// between the two; when the open blueprint changes under an applied draft, the
// draft becomes the new canonical text.
//
// Three parts, so that each is tested without a window:
//   - BuilderPane's state and gestures (this file), over a BuilderPort;
//   - the pure helpers (builder_pane_edits.h) and the regions and drop
//     targets as plain rectangles (builder_pane_layout.h);
//   - the ImGui side (builder_pane_draw.cpp): draw() on the frame thread in
//     the house style, which turns the mouse and the keys into the gestures.
//
// Built only with CALIPER_WITH_BUILDER.
// ============================================================================
#include "builder/builder_pane_edits.h"
#include "builder/builder_pane_layout.h"
#include "builder/node_editor_live.h"

#include <caliper_builder/commands/command.h>
#include <caliper_builder/error.h>
#include <caliper_builder/session/session.h>
#include <caliper_builder/blueprint/blueprint.h>

#include <nlohmann/json.hpp>

#include <chrono>
#include <cstdint>
#include <functional>
#include <future>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <vector>

struct ImRect;

namespace caliper_host {

class BlueprintRuntime;
struct BlueprintLook;
struct GraphEdge;
struct NodeAddRequest;
struct NodeEditPlan;

// ---- what the pane needs of the app -----------------------------------------------------

// The session as the pane uses it on the frame thread.
class BuilderPort {
public:
    virtual ~BuilderPort() = default;
    // False while the session must be left alone (a long command runs on the
    // app's worker): the pane then sends nothing and computes nothing new.
    virtual bool ready() const { return true; }
    // Runs one invocation on the calling thread (the frame thread).
    virtual caliper_builder::CommandResult run(caliper_builder::CommandInvocation inv) = 0;
    // The app drains the session queue and runs imports and piece usage scans on its worker.
    virtual std::future<caliper_builder::CommandResult> submit(caliper_builder::CommandInvocation inv) = 0;
    virtual std::optional<caliper_builder::OpenBlueprint> open_blueprint() const = 0;
    virtual caliper_builder::blueprint::SourceResolver resolver() const = 0;
    virtual uint64_t catalog_revision() const = 0;
    // Grows when the workspace may have changed from elsewhere; the pane reads
    // the open blueprint again when it moves. The default moves on every call.
    virtual uint64_t version() const;
    // The undo and redo stacks are not empty.
    virtual bool can_undo() const { return true; }
    virtual bool can_redo() const { return true; }
    // The names of a catalog source's dims, one per dim, where the source
    // carries them (a live view's); empty for one that carries none.
    virtual std::vector<std::string> dim_names(const std::string& catalog_id) const {
        (void)catalog_id;
        return {};
    }
    // Live instrument telemetry snapshot for the Node Editor (read-only;
    // empty when running on a headless mock port without a live Session).
    virtual NodeEditorLiveSnapshot live_snapshot(NodeEditorLiveCatalogCache* catalog_cache = nullptr) const {
        (void)catalog_cache;
        return {};
    }

private:
    mutable uint64_t calls_ = 0;
};

// A BuilderPort over a builder Session: run() is Session::invoke(), submit()
// the session's queue; `busy` says when ready() is false
// (AppSession::worker_busy()) and `version` what version() is
// (AppSession::journaled()).
class SessionBuilderPort : public BuilderPort {
public:
    SessionBuilderPort(caliper_builder::Session& session, std::function<bool()> busy = {},
                       std::function<uint64_t()> version = {});
    bool ready() const override;
    caliper_builder::CommandResult run(caliper_builder::CommandInvocation inv) override;
    std::future<caliper_builder::CommandResult> submit(caliper_builder::CommandInvocation inv) override;
    std::optional<caliper_builder::OpenBlueprint> open_blueprint() const override;
    caliper_builder::blueprint::SourceResolver resolver() const override;
    uint64_t catalog_revision() const override;
    uint64_t version() const override;
    bool can_undo() const override;
    bool can_redo() const override;
    std::vector<std::string> dim_names(const std::string& catalog_id) const override;
    NodeEditorLiveSnapshot live_snapshot(NodeEditorLiveCatalogCache* catalog_cache = nullptr) const override;
    // Where dim_names() reads the names: the app's live views
    // (AppProviders::dim_names()); none without it.
    void set_dim_names(std::function<std::vector<std::string>(const std::string&)> names) { names_ = std::move(names); }
    caliper_builder::Session& session() { return session_; }

private:
    caliper_builder::Session& session_;
    std::function<bool()> busy_;
    std::function<uint64_t()> version_;
    std::function<std::vector<std::string>(const std::string&)> names_;
    mutable NodeEditorLiveCatalogCache live_catalog_cache_;
};

// ---- what the pane shows ----------------------------------------------------------------

// One row of the Sources palette: a catalog source, a source of the open
// blueprint (the group "Blueprint"), which carries its transforms, or a piece (the
// group "Pieces"), whose key is "piece:<from>/<name>@<version>".
struct PaneSource {
    enum class Group { blueprint, table, tensor, live, feed, piece, metric };
    Group group = Group::table;
    std::string key;          // the catalog id ("table:run42_metrics"), or "blueprint:<id>"
    std::string name;         // the catalog name, or the blueprint source's id
    std::string catalog;      // the catalog id it reads; "" for a blueprint source over SQL or another source
    PaneShape shape;          // after its transforms, for a blueprint source
    std::string shape_text;   // pane_shape_text(shape)
    std::string blueprint_id;      // the blueprint source's id; for a catalog row, the blueprint source that reads it unchanged
    int transforms = 0;       // a blueprint source's transforms
    // A metric's run and tag, from its catalog origin; run -1 for other rows.
    std::int64_t run = -1;
    std::string run_name, experiment, tag;
    // A piece's pin without its hash ({name, version, from}), which its
    // program takes and the session completes with the hash; null for other
    // rows. Its inputs' names, which a program binds, and whether it draws.
    nlohmann::json piece;
    std::vector<std::string> inputs;
    bool draws = false;
};
// "Blueprint", "Tables", "Tensors", "Live", "Feeds", "Pieces", "Metrics"
const char* pane_group_label(PaneSource::Group g);
// The rows of the group Pieces from a piece.list result, in its order (the
// library, then the workspace and the inline pieces, by name and version):
// the name <name>@<version>, the shape text "<from> · <description>". An
// entry without a name is left out; nothing throws on a malformed result.
std::vector<PaneSource> pane_piece_rows(const nlohmann::json& piece_list_result);

// One line of the Sources list as it is drawn. Metrics are grouped by run:
// a run's line, newest run (highest id) first, opens to its metrics; only
// the newest kPaneRunsShown runs are listed until "Show all", and a filter
// searches every run. Every other row is a source line, as are a run's
// metrics, which are nested under it.
struct PaneListItem {
    enum class Kind { source, run, more };
    Kind kind = Kind::source;
    const PaneSource* source = nullptr;   // source: the row
    bool nested = false;                  // source: a metric under its run
    std::int64_t run = -1;                // run
    std::string name;                     // run: its name, or "Run <id>"; more: the label
    std::string experiment;               // run
    int metrics = 0;                      // run: its metrics; more: the runs in all
    bool open = false;                    // run: its metrics are shown
};
constexpr size_t kPaneRunsShown = 5;

// What is dragged.
struct DragPayload {
    enum class Kind { none, source, column, primitive, panel };
    Kind kind = Kind::none;
    std::string source;   // source and column: the row's key
    std::string column;   // column
    caliper_builder::blueprint::Primitive primitive = caliper_builder::blueprint::Primitive::series;
    std::string panel;    // panel
    bool operator==(const DragPayload& o) const {
        return kind == o.kind && source == o.source && column == o.column && primitive == o.primitive &&
               panel == o.panel;
    }
};

// What a gesture would send, and whether the open blueprint takes it: every
// command is applied in order to the open blueprint with apply_blueprint_edit() and
// the session's resolver, as the session will apply it, so a gesture that
// does not fit is refused before anything is sent, with the validator's (or
// the command's) message.
struct PanePlan {
    std::vector<caliper_builder::CommandInvocation> commands;   // origin, group and merge key are set when sent
    caliper_builder::Error refusal;                              // empty when it fits
    std::optional<caliper_builder::blueprint::Blueprint> after;           // the open blueprint it would make
    std::string placed;                                          // the panel it makes or moves
    std::string focus_panel;                                     // the focus after it
    std::string focus_source;
    bool fits() const { return !refusal && !commands.empty(); }
};

// A slot's row in Properties: one per slot, and for series.y one per
// binding and one more to add a line.
struct PaneBindingRow {
    std::string slot;
    size_t index = 0;
    bool required = false;
    bool list = false;
    bool add = false;        // the row that adds a binding to a list slot
    std::string binding;     // "" when unbound
};

// A binding a slot can take, and whether it fits.
struct PaneBindingChoice {
    std::string binding;     // "metrics.loss"; "" unbinds
    std::string source;      // the blueprint source
    std::string column;      // "" for the whole source
    bool fits = false;
    std::string message;     // why it does not fit, from the validator
};

class BuilderPane {
public:
    struct Options {
        std::function<std::chrono::steady_clock::time_point()> now;
        // The prefix of the pane's groups; "builder-<hex>" by default. Groups
        // match [A-Za-z0-9._:/-]{1,128}.
        std::string group_prefix;
        // Without a file revision, refresh pieces when the port version changes.
        std::function<uint64_t()> piece_files_revision;
        // Override CALIPER_NODE_EDITOR feature gate (unset reads environment, default off).
        std::optional<bool> node_editor;
    };
    explicit BuilderPane(std::unique_ptr<BuilderPort> port, Options options = {});
    ~BuilderPane();
    BuilderPane(const BuilderPane&) = delete;
    BuilderPane& operator=(const BuilderPane&) = delete;

    BuilderPort& port() { return *port_; }

    // ---- the page's switches
    bool build_mode() const { return build_; }
    void set_build_mode(bool on);
    bool text_open() const { return text_open_; }
    void set_text_open(bool on) { text_open_ = on; }
    bool node_editor_enabled() const;
    bool graph_mode() const;
    void set_graph_mode(bool on);
    const std::string& selected_graph_node() const;
    bool graph_connect(const std::string& from_node, const std::string& from_port, const std::string& to_node,
                       const std::string& to_port);
    bool graph_disconnect(const GraphEdge& edge);
    bool graph_disconnect(const std::string& from_node, const std::string& from_port, const std::string& to_node,
                          const std::string& to_port);
    bool graph_add_node(const NodeAddRequest& req);
    bool graph_delete_nodes(const std::vector<std::string>& node_keys);
    bool graph_delete_selection();
    bool graph_commit_positions(const std::map<std::string, std::pair<double, double>>& positions);
    bool graph_auto_layout();
    bool graph_set_live_state(const std::string& state_id, const nlohmann::json& value);
    bool graph_set_live_control(const std::string& control_id, const nlohmann::json& value);
    bool graph_trigger_live_control(const std::string& control_id);
    bool layout_locked() const;
    bool set_layout_locked(bool locked);

    // ---- per frame: the import's answer, the catalog when its revision
    // moved, the open blueprint when the port's version moved.
    void update();

    // ---- the open blueprint as the pane last read it
    const std::optional<caliper_builder::OpenBlueprint>& open_blueprint() const { return open_; }

    // ---- Sources
    const std::vector<PaneSource>& sources() const { return rows_; }
    // The list as drawn (PaneListItem), made again only when the rows, the
    // filter, an expansion or Show all changed, never every frame.
    const std::vector<PaneListItem>& list_items() const;
    std::vector<const PaneSource*> visible_sources() const;   // the source lines of list_items()
    const PaneSource* find_source(const std::string& key) const;
    const std::string& filter() const { return filter_; }
    void set_filter(std::string text) {
        if (text != filter_) items_dirty_ = true;
        filter_ = std::move(text);
    }
    // A row's columns, or a run's metrics ("run:<id>").
    bool expanded(const std::string& key) const { return expanded_.count(key) != 0; }
    void toggle_expanded(const std::string& key);
    // Every run listed, not only the newest kPaneRunsShown.
    bool show_all_runs() const { return show_all_runs_; }
    void set_show_all_runs(bool on) {
        if (on != show_all_runs_) items_dirty_ = true;
        show_all_runs_ = on;
    }
    // The selection: one row, or one column of a tabular row. Selecting a
    // row focuses it in Properties; a piece row keeps the focus, so that Add
    // puts the piece into the focused scene panel.
    const std::string& selected() const { return selected_; }
    const std::string& selected_column() const { return selected_column_; }
    void select(const std::string& key, const std::string& column = {});
    bool show_piece_source(const nlohmann::json& pin, nlohmann::json& piece);
    bool fork_piece(nlohmann::json pin, const std::string& name);
    bool new_piece_version(const nlohmann::json& pin, nlohmann::json piece);
    bool remove_piece(const nlohmann::json& pin);
    // The rows the last file drop made.
    const std::vector<std::string>& fresh() const { return fresh_; }
    // The loader that made a row of the last drop ("" for none).
    std::string fresh_loader(const std::string& catalog) const;

    // ---- ⌘K: the widget agent's inline surface, which the page owns. The
    // pane offers ⌘K on the rows of the files just dropped (the prompt for
    // that file's loader and its catalog ids), beside the focused panel's
    // title and options, and beside the focused blueprint source's catalog, from
    // or SQL and its transforms (the prompt for that one property), and draws
    // the surface under the row it is open on ("source:<key>", "prop:<path>").
    struct WidgetHooks {
        std::function<void(const std::string& loader, const std::vector<std::string>& catalog,
                           const std::string& anchor)> open_file;
        // A property of a panel (`panel` set) or of a blueprint source (`source` set).
        std::function<void(const std::string& panel, const std::string& source, const std::string& path)> open_property;
        std::function<float(const std::string& anchor, float width)> height;   // 0: not open there
        std::function<void(const std::string& anchor, const BlueprintRect& rect)> draw;
    };
    void set_widget_hooks(WidgetHooks hooks) { widget_ = std::move(hooks); }
    // ⌘K on the selected row of a file just dropped, as its ⌘K control does;
    // false when the selection is not such a row.
    bool open_file_prompt();

    // ---- the focus: one panel of the canvas, or one source
    const std::string& focused_panel() const { return focus_panel_; }
    const std::string& focused_source() const { return focus_source_; }   // a row's key
    void focus_panel(const std::string& id);
    void focus_source(const std::string& key);
    void clear_focus();

    // ---- gestures: each sends one command or a group of commands from the
    // builder origin, one undo step, and returns false with error() when it
    // was refused (before anything was sent) or failed.
    // Sources' Add: a panel of the selection's default primitive.
    bool add_selected();
    // Primitives' Add: a panel of `p` bound to the selection.
    bool add_primitive(caliper_builder::blueprint::Primitive p);
    // What Add of `p` would do; its refusal is the faint primitive's tooltip.
    const PanePlan& primitive_plan(caliper_builder::blueprint::Primitive p);
    // A drop on the canvas.
    PanePlan plan_drop(const DragPayload& payload, const DropHit& hit);
    bool drop(const DragPayload& payload, const DropHit& hit);
    // The slots a dragged source offers in a panel's centre: the panel's
    // slots, in the inspector's order.
    std::vector<PaneSlot> drop_slots(const std::string& panel) const;

    // The focused panel's properties.
    bool set_panel_id(const std::string& id);       // a rename, sent as blueprint.set_text
    bool set_title(const std::string& title);       // "" removes it
    bool set_closable(bool closable);               // false sets closable = false; true clears it (default)
    bool set_primitive(caliper_builder::blueprint::Primitive p);
    std::vector<PaneBindingRow> binding_rows() const;
    const std::vector<PaneBindingChoice>& binding_choices(const std::string& slot, size_t index);
    bool set_binding(const std::string& slot, size_t index, const std::string& binding);   // "" unbinds
    bool remove_binding(const std::string& slot, size_t index);
    bool set_option(const std::string& name, const nlohmann::json& value);   // null removes it
    // The focused source's properties. A catalog source not in the blueprint
    // yet takes an id before it is added; its first transform adds it.
    std::string source_id() const;                  // of the focused source, or the id it will get
    bool set_source_id(const std::string& id);      // before it is added: kept; after: a rename
    std::vector<PaneShape> transform_shapes();      // before and after each transform
    bool add_transform(caliper_builder::blueprint::TransformOp op);
    bool set_transform(size_t index, const nlohmann::json& transform);   // the whole transform, as in source.add
    bool remove_transform(size_t index);
    // A slice's or a reduce's axis in Properties: every axis of the step's
    // input as pane_axis_text() writes it ("axis 1 · 0–3", with the dim's
    // name where the source carries one), one choice each; empty when the
    // input's shape is not known, and Properties then shows the number.
    std::vector<std::string> transform_axes(size_t index);
    // The axes the step uses, as indices into transform_axes(): a slice's
    // one, every axis of a reduce's list; Properties highlights each.
    std::vector<int64_t> transform_axes_chosen(size_t index);
    // A slice's index range on its axis ("0–3"), "" when not known.
    std::string transform_index_range(size_t index);
    // A slice's index; one outside its axis's range is set to the nearer end
    // of it, and transform_note() says so until the next transform edit.
    bool set_slice_index(size_t index, int64_t value);
    // A slice's axis, its index kept within the new axis's range the same
    // way; a reduce's axis is added to its list or taken out of it, never
    // leaving the list empty.
    bool set_transform_axis(size_t index, int64_t axis);
    // "7 is outside 0–3", after an index was set to the end of its range;
    // "" otherwise. transform_note_step() is the step it is about.
    const std::string& transform_note() const { return transform_note_; }
    size_t transform_note_step() const { return transform_note_step_; }
    // What an empty canvas says in build mode under "No panels": how to
    // start. "" outside build mode and once the open blueprint has a panel.
    std::string canvas_hint() const;
    // The blueprint's own instrument title and description (no focus), sent as
    // blueprint.set_text.
    bool set_blueprint_title(const std::string& title);
    bool set_blueprint_description(const std::string& description);
    // Removes the focused panel, or the focused blueprint source.
    bool remove_focused();
    // Removes the panel `id` with panel.remove, one undo step: the page's ×
    // on a panel's strip, its menu's Remove panel and ⌫ on the dashboard
    // page. In build mode it is the pane's gesture, from the builder origin
    // as Remove in Properties; on the dashboard page, outside build mode, it
    // is the person's command from the ui origin.
    bool remove_panel(const std::string& id);
    // A rectangle of the canvas that a control of the page drew over a
    // panel this frame (the × on its strip): a press there neither focuses
    // nor drags the panel. Cleared as draw() begins.
    void claim_canvas(const BlueprintRect& r) { claims_.push_back(r); }
    // The ratio of the split at `path` (BlueprintLayoutSplit::path).
    bool set_ratio(const std::string& path, double ratio);

    // A value dragged or typed: the commands until end_gesture() share one
    // group and one merge key, so the gesture is one undo step.
    void begin_gesture(const std::string& what);
    void end_gesture();
    bool in_gesture() const { return !gesture_group_.empty(); }

    // ---- the blueprint text
    bool editing() const { return editing_; }
    void set_editing(bool on);
    // The draft while editing, else the open blueprint's canonical text.
    const std::string& text() const;
    // A new draft: validated, and applied by blueprint.set_text when it validates.
    bool set_draft(std::string text);
    // The draft's diagnostics, located at their lines; empty when it applies.
    const std::vector<caliper_builder::blueprint::Diagnostic>& diagnostics() const { return diagnostics_; }
    // The draft does not validate, so it is not applied.
    bool draft_pending() const { return editing_ && draft_pending_; }
    // The line, 0-based, that the read-only strip brings into view at its
    // next draw: the last line that changed when the open blueprint's text last
    // changed (pane_text_follow_line()), or -1. Another blueprint opened is not a
    // change to follow.
    int text_follow_line() const { return text_follow_; }

    // ---- history and saving
    bool undo();
    bool redo();
    void set_save_copy(std::function<bool(const std::string&, std::function<void()>)> offer) { save_copy_ = std::move(offer); }
    bool save();
    bool can_undo() const;
    bool can_redo() const;

    // ---- files dropped on the window: data.import of the paths, from the
    // ui origin (a file the person dropped), through the session's queue,
    // which the app runs on its worker with their loaders; the sources they
    // make are selected in the palette once it answers.
    bool drop_files(const std::vector<std::string>& paths,
                    caliper_builder::CommandOrigin origin = caliper_builder::CommandOrigin::ui);
    bool importing() const { return import_.has_value(); }
    // The files the last import refused, each with its path, the loader
    // store's code (loader.pickle_refused, loader.no_reader, ...) and its
    // reason; the Sources palette lists them until the next drop.
    struct Refused {
        std::string path, code, message;
    };
    const std::vector<Refused>& refused() const { return refused_; }

    // The last gesture's error: refused before anything was sent, or the
    // command's own; empty after one that succeeded.
    const caliper_builder::Error& error() const { return error_; }
    // The commands the pane has sent, newest last (at most 256), for tests.
    const std::vector<caliper_builder::CommandInvocation>& sent() const { return sent_; }

    // ---- the ImGui side (frame thread; builder_pane_draw.cpp)
    // The page bar's items: ⌘B Build, and in build mode ⌘T Text, ⌘Z Undo,
    // ⇧⌘Z Redo and ⌘S Save as key buttons, each doing what its key does
    // (Ctrl off macOS), then the last refusal's code. With `max_width` and
    // less room than page_bar_width(), only Build is drawn.
    void page_bar(float max_width = 0.0f);
    float page_bar_width() const;
    // The keys of build mode, before the page's own: ⌘B, ⌘T, ⌘Z, ⇧⌘Z, ⌘S,
    // ⌫ on the focused panel, Escape (a drag, a draft, the focus); outside
    // build mode only ⌘B, ⌘Z and ⇧⌘Z, so that a panel removed from the
    // dashboard page comes back. True when the pane took Escape.
    bool keys(bool escape);
    // The regions of `area` this frame: the layout rule's, which is
    // compute_builder_pane_layout() unless the page gives its own
    // (layout_blueprint_page(), which sizes the columns as the side chat does).
    BuilderPaneLayout layout(const ImRect& area, float text_scale) const;
    using LayoutRule = std::function<BuilderPaneLayout(const BuilderPaneLayoutInput& in, float text_scale)>;
    void set_layout_rule(LayoutRule rule) { layout_rule_ = std::move(rule); }
    // In build mode, inside a window over the work area: lays the regions
    // out, draws the runtime on the canvas, then the columns, the strip and
    // the canvas's overlays, and turns the mouse into gestures. Outside build
    // mode it draws the runtime over the whole area. `focus`, the page's
    // focused panel, is taken when the page changed it since the last call
    // and holds the pane's focused panel after it.
    void draw(const ImRect& area, BlueprintRuntime& runtime, const BlueprintLook& look, std::string* focus = nullptr);
    // The side chat in the right column's lower part while it is open in
    // build mode: `draw` is called with its rectangle inside the page's
    // window (ChatPane::draw_in()). Closed, or without `draw`, Properties
    // takes the whole column.
    void set_chat(bool open, std::function<void(const BlueprintRect&)> draw = {});
    // Named rectangles of the last draw ("source:table:run42_metrics",
    // "primitive:series", "prop:title", "panel:curves", "divider:", ...), for
    // drivers and tests; false when the name was not drawn.
    bool item_rect(const std::string& name, BlueprintRect* out) const;
    std::vector<std::string> item_names() const;
    // The drag in progress, and where it would land.
    const DragPayload& dragging() const { return drag_; }
    const DropHit& drop_hit() const { return hit_; }

    struct Draw;   // the ImGui side's state
    struct Rows;   // Properties' rows

private:
    friend struct Draw;
    void draw_body(const ImRect& area, BlueprintRuntime& runtime, const BlueprintLook& look);
    void draw_graph(const BlueprintRect& rect);
    bool run_graph_plan(NodeEditPlan plan, const std::string& merge = {});
    void draw_sources(const BlueprintRect& rect);
    void draw_piece_actions();
    bool run_piece_command(const char* name, nlohmann::json args, nlohmann::json* result = nullptr);
    enum class PieceAction { source, fork, version, remove };
    PieceAction piece_action_ = PieceAction::source;
    nlohmann::json piece_menu_pin_, piece_dialog_source_;
    std::string piece_dialog_manifest_;
    char piece_fork_name_[caliper_builder::blueprint::piece_limits::kNameMax + 1]{};
    void draw_primitives(const BlueprintRect& rect);
    void draw_properties(const BlueprintRect& rect, BlueprintRuntime& runtime);
    void draw_panel_properties(Rows& rows, const caliper_builder::blueprint::Panel& panel, BlueprintRuntime& runtime);
    void draw_source_properties(Rows& rows);
    void draw_blueprint_properties(Rows& rows);
    void draw_text_strip(const BlueprintRect& rect);
    // Under a row: the surface's space when it is open on `anchor`.
    void widget_under(const std::string& anchor, float x, float w);
    // The ⌘K control in `r`; true when clicked.
    bool widget_key(const std::string& id, const ImRect& r, bool shown);
    // A property row's ⌘K, and the prompt under the row when it is open there.
    void property_key(Rows& rows, const ImRect& r, const std::string& panel, const std::string& path,
                      const std::string& source = {});
    bool run_plan(PanePlan plan, const std::string& merge = {});
    PanePlan simulate(std::vector<caliper_builder::CommandInvocation> commands) const;
    caliper_builder::CommandResult send(caliper_builder::CommandInvocation inv, const std::string& group,
                                        const std::string& merge);
    void record_sent(const caliper_builder::CommandInvocation& inv);
    bool refuse(caliper_builder::Error e);
    bool blocked();
    void reread();
    void refresh_catalog();
    // catalog.list of one kind into catalog_; for metrics, a list that is cut
    // at the limit is listed again by the next digit of the name.
    void list_kind(const std::string& kind, const std::string& prefix, int depth);
    // Poll the workspace worker without blocking the frame.
    void update_piece_list();
    bool finish_piece_removal();
    void piece_item(const std::string& name);
    void rebuild_rows();
    void invalidate_caches();
    std::string next_group();
    std::string merge_key(const std::string& what) const;
    // The blueprint source a row binds as (existing or to add) and its shape.
    struct Resolved {
        std::string id;                                   // the blueprint source id
        std::optional<caliper_builder::CommandInvocation> add;   // source.add when it is not in the blueprint
        PaneShape shape;
        caliper_builder::Error error;
    };
    Resolved resolve_row(const std::string& key) const;
    PanePlan plan_new_panel(const std::string& key, const std::string& column,
                            std::optional<caliper_builder::blueprint::Primitive> primitive, const DropHit& hit) const;
    // A piece row added or dropped: program.create of an instance of it in
    // the scene panel under the drop (its centre or a slot), or the focused
    // one for an Add. A piece with inputs, a primitive, an edge or the whole
    // layout as the target, and a panel that is no scene panel are refused.
    PanePlan plan_piece(const PaneSource& row, std::optional<caliper_builder::blueprint::Primitive> primitive,
                        const DropHit& hit) const;
    PanePlan plan_blueprint_text(const caliper_builder::blueprint::Blueprint& blueprint) const;
    const caliper_builder::blueprint::Panel* panel() const;          // the focused panel
    const caliper_builder::blueprint::Source* blueprint_source() const;   // the focused blueprint source
    std::string panel_title_text() const;

    std::unique_ptr<BuilderPort> port_;
    Options options_;
    bool build_ = false;
    bool text_open_ = false;
    bool graph_mode_ = false;
    bool chat_open_ = false;
    std::function<void(const BlueprintRect&)> chat_draw_;
    LayoutRule layout_rule_;

    std::optional<caliper_builder::OpenBlueprint> open_;
    uint64_t seen_version_ = ~uint64_t(0);
    uint64_t seen_catalog_ = ~uint64_t(0);
    uint64_t seen_piece_files_ = ~uint64_t(0);
    nlohmann::json catalog_ = nlohmann::json::array();   // catalog.list's entries
    bool pieces_dirty_ = true, piece_removed_ = false;
    std::optional<std::future<caliper_builder::CommandResult>> piece_list_, piece_removal_;
    nlohmann::json pieces_;                              // Last successful piece.list result.
    std::uint64_t pieces_revision_ = 0;
    std::vector<PaneSource> rows_;
    std::string filter_;
    std::set<std::string> expanded_;
    bool show_all_runs_ = false;
    mutable std::vector<PaneListItem> items_;
    mutable bool items_dirty_ = true;
    std::string selected_, selected_column_;
    std::vector<std::string> fresh_;
    std::map<std::string, std::string> fresh_loaders_;   // catalog id -> the loader the drop made
    WidgetHooks widget_;
    bool save_current();
    std::function<bool(const std::string&, std::function<void()>)> save_copy_;
    std::string focus_panel_, focus_source_;
    std::string synced_focus_;   // the page's focus as draw() last left it
    std::map<std::string, std::string> pending_ids_;   // a catalog row's id before it is added

    std::string gesture_group_, gesture_what_;
    int groups_ = 0;
    std::string prefix_;

    bool editing_ = false;
    int text_follow_ = -1;   // text_follow_line()
    std::string draft_;
    bool draft_pending_ = false;
    std::vector<caliper_builder::blueprint::Diagnostic> diagnostics_;

    std::optional<std::future<caliper_builder::CommandResult>> import_;
    std::optional<std::future<caliper_builder::CommandResult>> save_;
    std::vector<Refused> refused_;

    caliper_builder::Error error_;
    std::vector<caliper_builder::CommandInvocation> sent_;
    caliper_builder::CommandOrigin origin_ = caliper_builder::CommandOrigin::builder;   // send()'s
    std::vector<BlueprintRect> claims_;   // claim_canvas()

    // Caches, dropped whenever the open blueprint, the catalog or the selection change.
    std::map<std::string, PanePlan> primitive_plans_;
    std::map<std::string, std::vector<PaneBindingChoice>> choices_;
    std::optional<std::vector<PaneShape>> shapes_;
    std::string transform_note_;
    size_t transform_note_step_ = 0;
    std::map<std::string, PaneShape> blueprint_shapes_;

    DragPayload drag_;
    DropHit hit_;
    std::unique_ptr<Draw> draw_;
};

}  // namespace caliper_host
