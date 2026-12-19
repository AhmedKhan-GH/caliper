#pragma once
// The blueprint runtime: draws the panels of a blueprint natively, in the app's own
// look, from the data the builder session resolves (design/blueprint-format.md,
// design/builder-session.md, Resolving a panel's data).
//
// A caller hands BlueprintRuntime a blueprint and a source of resolved panel data, and
// calls draw() on the frame thread inside a window that covers the area. The
// runtime lays the blueprint's layout tree out as plain rectangles
// (blueprint_layout.h), resolves each panel's data when the blueprint or the source's
// revision changes, makes it ready to draw within bounds (blueprint_prepare.h),
// and draws each panel through its built-in stock UI piece (panel_<primitive>@1
// for series, heatmap, points, histogram, table, image, text, and scene). A panel
// whose data is not there shows a short state in its place.
//
// The live views' look carries over: a series' single line and a
// histogram's bars in parchment, a heatmap and an image drawn as a texture
// stretched over index axes in the mono face with a colorbar beside a
// heatmap, points as squares of the live views' sizes, the live views'
// colormaps and their categorical palette for several lines, and the info
// string of a live view's header. A blueprint panel and a live view of the same
// data therefore read alike.
//
// Seams for the pages that call it:
//   - draw() takes any area, so a page lays its strips out and hands the
//     runtime what is left;
//   - set_preview() swaps one panel's blueprint fragment and data for a
//     preview's, which is drawn in that panel's rectangle until
//     clear_preview(), with the panel's title strip marked as a preview;
//   - set_reserve() keeps a band of a panel free under its title strip, and
//     the content is drawn below it;
//   - set_overlay() is called for every panel after its content, inside the
//     panel's own rectangle, for a prompt row or a diff card in that band.
//
// Threads: everything here runs on the frame thread, where the ImGui context
// is. resolve() of the source runs there too, when the blueprint or the data
// changed; nothing else is resolved per frame.
#include "audio/audio_engine.h"
#include "blueprint_runtime/blueprint_layout.h"
#include "blueprint_runtime/blueprint_prepare.h"
#include "ui_piece/ui_imgui.h"

#include <caliper_builder/commands/command.h>
#include <caliper_builder/session/resolve.h>
#include <caliper_builder/blueprint/blueprint.h>
#include <caliper_builder/session/program_host.h>

#include <imgui.h>
#include "ui/sternbild_fonts.h"
#include "ui/sternbild_theme.h"
#include <imgui_internal.h>   // ImRect

#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <vector>

struct CaliperCore;   // the app's core, whose live views hold the live scenes
namespace caliper_live_views {
struct DrawnLabel;   // live_views_scene.h
}  // namespace caliper_live_views
namespace caliper_gfx {
class Backend;
struct ProgramDesc;
}  // namespace caliper_gfx

namespace caliper_builder {
class Session;
class EventSink;
class RunControl;
struct Event;
class ValueStore;
class StepHistorySource;
class DrawStatusHost;
class WorkspacePieces;
}

namespace caliper_host {

namespace stroke { class Controller; }

class BlueprintScene;   // blueprint_entities.h

struct BlueprintLiveHost;   // blueprint_live_host.h

struct BoundEvaluationFields {
    std::int64_t step = 0;
    bool live = true;
    std::map<std::string, nlohmann::json> values;
};

// The type and colours the runtime draws with. house_blueprint_look() gives the
// Sternbild faces and tokens; the defaults are the same tokens with ImGui's
// current font, for a context without the house fonts.
struct BlueprintLook {
    ImFont* ui = nullptr;      // titles, tabs, labels, states
    ImFont* mono = nullptr;    // the info strings, ticks, figures
    float ui_size = sternbild::font_size::ui;
    float small_size = sternbild::font_size::ui_small;
    float mono_size = sternbild::font_size::ui_small;   // the small UI size (14): no token of its own
    float text_scale = 1.0f;   // the minimums and margins grow with it
    ImU32 ground = sternbild::col::ground;
    ImU32 deep = sternbild::col::deep;
    ImU32 plate = sternbild::col::plate;
    ImU32 plate_hover = sternbild::col::plate_hover;
    ImU32 rule = sternbild::col::rule;
    ImU32 rule_faint = sternbild::col::rule_faint;
    ImU32 text = sternbild::col::parchment;
    ImU32 secondary = sternbild::col::secondary;
    ImU32 faint = sternbild::col::faint;
    ImU32 accent = sternbild::col::bronze;
    ImU32 line = sternbild::col::parchment;      // one series line, histogram bars (the live views' look.plot)
    ImU32 flat_point = sternbild::col::flat_point;  // points without colour (the live views' kFlat)
};

// The house look: the Sternbild faces from sternbild::fonts() and its tokens.
BlueprintLook house_blueprint_look(float text_scale = 1.0f);

// The data palette: the house's class pigments in their fixed order, then
// the live views' categorical palette.
ImU32 blueprint_palette_color(size_t i);

// One colour key for a blueprint: every name a series draws gets the next colour
// of the palette the first time it appears, in the order of the blueprint's
// panels and bindings, and keeps it in every panel, so `loss` is one colour
// in a series and in a table's head.
class BlueprintColorKey {
public:
    void reset(const caliper_builder::blueprint::Blueprint& blueprint);
    ImU32 color(const std::string& name);              // assigns a new name the next colour
    bool find(const std::string& name, ImU32* out) const;
    size_t index(const std::string& name);             // assigns a new name the next 0-based index
    bool find_index(const std::string& name, size_t* out) const;

private:
    std::map<std::string, size_t> index_;
};

// RGBA8 textures the runtime draws heatmaps and images with, as ImGui user
// textures: the renderer's ImGui backend creates, updates and destroys them
// with the font atlas, so the runtime needs no renderer of its own. Frame
// thread only. A released texture is kept until the backend has destroyed
// it; collect() frees those, and the destructor unregisters the rest.
class BlueprintTextures {
public:
    BlueprintTextures() = default;
    ~BlueprintTextures();
    BlueprintTextures(const BlueprintTextures&) = delete;
    BlueprintTextures& operator=(const BlueprintTextures&) = delete;

    ImTextureData* create(int w, int h, const uint8_t* rgba);
    void release(ImTextureData* tex);
    void collect();
    size_t live() const { return live_.size(); }

private:
    std::vector<ImTextureData*> live_, dying_;
};

// Where one panel is drawn, for an overlay.
struct BlueprintPanelFrame {
    std::string id;
    ImRect rect;       // the whole panel
    ImRect header;     // its title strip
    ImRect band;       // under the strip, the band set_reserve() kept free (empty: none)
    ImRect content;    // under the band, inside the padding
    bool preview = false;
    std::string notice;   // the notice that the strip showed, as drawn; empty when none
    ImRect header_text;   // title strip before any right-hand control
    bool ui_header_deferred = false; // the native UI frame supplies its title's held state
    bool header_has_notice = false;
};

// The height of a panel's title strip: 0 for a tab, whose tab carries the
// title.
float blueprint_panel_strip_height(const BlueprintLook& look, bool show_title, float panel_height);

// The data of a blueprint's panels. resolve() is called on the frame thread when
// the blueprint or revision() changed.
class BlueprintPanelSource {
public:
    virtual ~BlueprintPanelSource() = default;
    virtual caliper_builder::PanelData resolve(const caliper_builder::blueprint::Blueprint& blueprint, std::string_view panel_id) = 0;
    // The served sources that a drawn frame reads through one frame (DataSources::Frame), or null.
    virtual caliper_builder::DataSources* frame_sources() { return nullptr; }
    // Source reads wait for a worker. A settled panel keeps its drawn data during the wait.
    virtual bool frame_held() const { return false; }
    // Grows when the data behind the panels may have changed.
    virtual uint64_t revision() const { return 0; }
    // The generation of one panel's served data (caliper_builder::
    // panel_generation()): a shown panel whose generation differs from the
    // one it was resolved at is resolved again, so a live panel follows its
    // view without the others being read. 0 for a source without served data.
    virtual uint64_t generation(const caliper_builder::blueprint::Blueprint& blueprint, std::string_view panel_id) {
        (void)blueprint;
        (void)panel_id;
        return 0;
    }
};

// A source over a builder session: the open blueprint's panels through
// Session::resolve(), any other blueprint's through resolve_panel() over the
// session's store with its limits, and the catalog's revision.
class SessionPanelSource : public BlueprintPanelSource {
public:
    explicit SessionPanelSource(caliper_builder::Session& session, caliper_builder::ResolveLimits limits = {});
    caliper_builder::PanelData resolve(const caliper_builder::blueprint::Blueprint& blueprint, std::string_view panel_id) override;
    caliper_builder::DataSources* frame_sources() override;
    uint64_t revision() const override;
    uint64_t generation(const caliper_builder::blueprint::Blueprint& blueprint, std::string_view panel_id) override;

private:
    caliper_builder::Session& session_;
    caliper_builder::ResolveLimits limits_;
};

// One panel ready to draw: its data and the texture of a heatmap or image.
// A selection on one panel (design/widget-agent.md, On a selection): a range
// of x, such as steps, on a series panel, or a rectangle of a 2-D points
// panel, whose points are the selection. Plain state: the runtime holds one,
// draws it in bronze on its panel, and a shift-drag across the panel's plot
// makes it (a shift-click without a drag clears it).
struct BlueprintSelection {
    enum class Kind { none, range, points };
    Kind kind = Kind::none;
    std::string panel;
    double x0 = 0, x1 = 0;   // range: the x interval; points: the rectangle's x interval
    double y0 = 0, y1 = 0;   // points: the rectangle's y interval
    bool empty() const { return kind == Kind::none || panel.empty(); }
};

// The rows of a selection, from a prepared panel: for a range of a series,
// x and each line's value at every drawn step inside the range (the drawn
// steps, after the decimation of long series); for points on a 2-D panel, x
// and y of every drawn point inside the rectangle (a 3-D points panel gives
// no rows). At most `max_rows`; `total` counts them all. NaN for a value a
// line lacks at that step.
struct BlueprintSelectionRows {
    std::vector<std::string> columns;
    std::vector<std::vector<double>> rows;
    size_t total = 0;
};
BlueprintSelectionRows blueprint_selection_rows(const PreparedPanel& panel, const BlueprintSelection& selection,
                                      size_t max_rows = 1000);

// Active progress or error overlay drawn in a panel's content area while
// waiting for loading, tracing, generation, or first render.
struct PanelProgress {
    bool active = false;
    bool error = false;
    std::string stage;
    std::string label;
    std::string detail;
    int done = 0;
    int total = 0;           // > 0: determinate bar; <= 0: indeterminate bar
    double elapsed_s = -1.0;
    bool translucent = false;
};

struct BlueprintPanelView {
    caliper::SourceGate source_gate;
    bool held_sources = false;
    PreparedPanel data;
    // The refusal of the last command that a piece of this panel sent, which the title strip shows
    // when the data has no notice of its own; ready when there is none (note_command_result).
    PanelState command_notice;
    std::optional<PanelProgress> progress;
    BlueprintColorKey* key = nullptr;    // the blueprint's colour key; null: colours by position
    bool show_title = true;         // false for a tab, whose label carries it
    bool live_header = false;       // the displayed cursor permits a live stamp
    bool defer_ui_header = false;   // choose title text after drawing the native UI piece
    bool preview = false;           // drawn from a preview: the strip says so
    bool added = false;             // a panel the previewed blueprint adds: a dashed bronze frame
    BlueprintSelection* selection = nullptr;   // the runtime's selection, which a shift-drag sets
    ImTextureData* texture = nullptr;
    caliper_ui::UiPlot3DView points_view;
    int fit_frames = 2;          // frames that fit the axes to the data
    uint64_t version = 0;        // grows with each new data
    // Scene provider for stock components; null uses component_scene_provider().
    caliper_ui::UiSceneProvider* scene_provider = nullptr;
    const std::map<std::string, caliper_ui::UiKeySpaceSnapshot>* key_spaces = nullptr;
    std::string points_key_space;
    uint64_t packed_points_pick_version = 0;
    // Cached zero-copy buffers for lowered panel_points@1 and panel_table@1, rebuilt when version changes.
    std::shared_ptr<const std::vector<uint8_t>> packed_points;
    uint64_t packed_points_version = 0;
    std::shared_ptr<const nlohmann::json> table_rows_json;
    uint64_t table_rows_version = 0;
    // A scene panel: draws the live scene into the content rectangle and
    // returns true, or returns false when the scene is not there, and the
    // panel then shows "Source offline". Null: always offline.
    std::function<bool(const ImRect& content)> scene;
    // A ui panel: draws the panel's UI piece into the content rectangle and
    // returns true, or returns false when no UI piece targets the panel.
    std::function<bool(const ImRect& content, const BlueprintLook& look)> ui;
    // design/instrument-interface.md: the panel's blueprint item and the
    // instrument hooks, for the cursor line and the annotations that a 2-D
    // panel draws inside its plot. Null: none drawn.
    const caliper_builder::blueprint::Panel* blueprint_panel = nullptr;
    const BlueprintLiveHost* instruments = nullptr;
};

// Draws one prepared panel into `rect` of the current window: the title
// strip, then a free band `band` pixels tall, then the primitive or the
// state. `textures` makes the panel's texture when it has none. Returns the
// panel's frame.
BlueprintPanelFrame draw_blueprint_panel(BlueprintPanelView& view, const ImRect& rect, const BlueprintLook& look, BlueprintTextures& textures,
                               float band = 0.0f,
                               const std::function<float(const BlueprintPanelFrame&)>& header_right = {});

#ifndef __EMSCRIPTEN__
void draw_blueprint_held_title(ImDrawList* list, const ImRect& strip, const std::string& title,
                               const caliper_ui::UiPanelDrawOutput& output, const BlueprintLook& look);
#endif

// The event of a pick or a selection (`type` "pick" or "select") in the
// scene panel `panel_id`, which draws the live scene `scene`, from the scene
// view's detail (live_scene.h: pick_detail(), select_polygon()): kind pick or
// select, the panel, the scene as its view, origin "ui" and the detail's keys
// as its fields; a cleared selection ("{}") has no entities. False when the
// detail is not a JSON object.
bool blueprint_scene_event(const char* type, const std::string& panel_id, const std::string& scene,
                      const std::string& detail, caliper_builder::Event* out);

// The stored state of a data panel in its scope: the run identity, the instrument and the panel id.
// Loading while the scope has no settled frame; Settled while its settled frame is the newest; Held
// while it keeps that frame and newer data for the same input is pending. A settled frame is a
// complete frame or an explicit state (an empty state, an error card, Source Unavailable, a
// refusal). A control leaf binds no data and has no state.
enum class BlueprintPanelPhase { loading, settled, held };

// The panels whose script program runs at a lower rate by its own limits.time_ms (the warning
// program.slow_pass), each with the largest median pass time of such programs, which the panel's
// Slow badge shows: the panel of a geometry output or of a piece instance, and a panel that shows the
// view program.<id> of a pixels or tensor output, bound directly or through a source.
std::map<std::string, double> slow_program_panels(const caliper_builder::blueprint::Blueprint& blueprint,
                                                  const std::vector<caliper_builder::ProgramStatus>& statuses);

class BlueprintRuntime {
public:
    explicit BlueprintRuntime(BlueprintTextures& textures, bool live_pieces = false);
    ~BlueprintRuntime();
    BlueprintRuntime(const BlueprintRuntime&) = delete;
    BlueprintRuntime& operator=(const BlueprintRuntime&) = delete;

    // The blueprint to draw. Panels whose blueprint fragment changed are resolved again
    // on the next draw; the others keep their data.
    void set_blueprint(const caliper_builder::blueprint::Blueprint& blueprint);
    void clear_blueprint();
    const std::optional<caliper_builder::blueprint::Blueprint>& blueprint() const { return blueprint_; }

    // Where the data comes from; null shows every panel as "No data source".
    void set_source(BlueprintPanelSource* source);
    // Resolve every panel again on the next draw.
    void invalidate();
    // The same instrument now displays data from another scope. Keep its local layout and values.
    void reset_data_scope();

    void set_limits(const PrepareLimits& limits) { limits_ = limits; invalidate(); }

    // The tab shown in each tabs node (blueprint_layout.h); the tab strips change it.
    BlueprintTabChoice& tabs() { return tabs_; }

    // ⌘K seams: a panel drawn from a preview's fragment and data instead of
    // its own (with `blueprint`, the preview's blueprint, for its title and sources;
    // the runtime's blueprint otherwise), the height of the band a panel keeps
    // free under its strip (called with the frame's id, rect, header and
    // preview before its content is drawn; 0 keeps none), and a callback
    // after each panel's content.
    void set_preview(const caliper_builder::blueprint::Panel& panel, const caliper_builder::PanelData& data,
                     const caliper_builder::blueprint::Blueprint* blueprint = nullptr);
    void clear_preview(const std::string& panel_id);
    bool has_preview(const std::string& panel_id) const { return previews_.count(panel_id) != 0; }
    // A preview of the whole blueprint, for a change that adds or removes panels
    // or moves them: drawn in place of the blueprint, with its layout, until
    // clear_blueprint_preview(). The panels of `added`, and any whose fragment
    // differs from the blueprint's, are resolved and drawn from the preview, the
    // added ones in a dashed bronze frame; the others keep their data.
    void set_blueprint_preview(const caliper_builder::blueprint::Blueprint& blueprint, std::set<std::string> added);
    void clear_blueprint_preview();
    bool has_blueprint_preview() const { return blueprint_preview_.has_value(); }
    // The selection: one at a time, on one panel shown.
    const BlueprintSelection& selection() const { return selection_; }
    void set_selection(BlueprintSelection selection) { selection_ = std::move(selection); }
    void clear_selection() { selection_ = {}; }
    void set_reserve(std::function<float(const BlueprintPanelFrame&)> reserve) { reserve_ = std::move(reserve); }
    void set_overlay(std::function<void(const BlueprintPanelFrame&)> overlay) { overlay_ = std::move(overlay); }
    // Right edge of title text when a page owns a control in the strip.
    void set_header_right(std::function<float(const BlueprintPanelFrame&)> right) { header_right_ = std::move(right); }

    // Brings the panels up to date with the blueprint and the source: resolves
    // and prepares the ones that changed. draw() does it for the panels it
    // shows, so a panel in a hidden tab is resolved when its tab is chosen.
    void update();

    // Lays the blueprint out in `area` and draws it, on the frame thread, inside a
    // window that covers the area.
    void draw(const ImRect& area, const BlueprintLook& look);
    // A blueprint with no panels shows "No panels" over its instrument id; with a hint
    // (the builder's, in build mode), "No panels" over the hint instead.
    void set_empty_hint(std::string hint) { empty_hint_ = std::move(hint); }
    // The page can hide leaves locally without changing the instrument or its piece hosts.
    void set_layout_override(std::optional<caliper_builder::blueprint::LayoutNode> layout) {
        layout_override_.emplace(std::move(layout));
    }
    void clear_layout_override() { layout_override_.reset(); }

    // Instruments (blueprint version 1, design/instruments.md). The runtime pushes
    // the picks and selections of its scene panels to `events` with the
    // panel's id, and hands both to the control leaves (blueprint_live_host.h).
    // Either may be null; neither is owned.
    void set_instruments(caliper_builder::EventSink* events, caliper_builder::RunControl* run);
    // The session's values and kept steps (design/instrument-interface.md),
    // which the controls, the shortcuts, the transport and the annotations
    // read. Either may be null; neither is owned.
    void set_instrument_state(caliper_builder::ValueStore* values, caliper_builder::StepHistorySource* history);
#ifdef __EMSCRIPTEN__
    // The browser owns one player. A piece sees only the clips of its panel.
    struct BrowserAudio {
        std::function<caliper_ui::UiAudioInfo(const std::string&)> read;
        // A Play that starts from live returns the step to hold in the local history.
        std::function<std::optional<std::int64_t>(const std::string&,
                                                 const std::vector<caliper_ui::UiAudioAction>&)> submit;
    };
    void set_browser_audio(BrowserAudio audio) { browser_audio_ = std::move(audio); }
#endif
    // What references and kept steps read now (resolve.h): the values, the
    // kept steps and the cursor of set_instrument_state(); the defaults and
    // the newest values without them.
    caliper_builder::ChainContext chain_context() const;
    // Where the live scenes of scene panels come from: the core of the
    // attached script, asked at each draw; null or no getter shows every
    // scene panel as "Source offline".
    void set_live_core(std::function<CaliperCore*()> core) { core_ = std::move(core); }
    // The statuses of the attached script's programs, asked once a frame. A panel whose program
    // runs at a lower rate by its own limits.time_ms (program.slow_pass) shows the Slow badge of a
    // UI piece with the program's median pass time.
    void set_script_statuses(std::function<std::vector<caliper_builder::ProgramStatus>()> statuses) {
        script_statuses_ = std::move(statuses);
    }
    // The app's test seam: a pick at (u, v), each from 0 to 1 across the
    // content of the scene panel `panel_id`, at its next draw, as if the
    // person clicked there. False when the blueprint has no such scene panel.
    bool pick_scene(const std::string& panel_id, float u, float v);
    // Where the scene of a panel's entities draws: a function that makes a backend of the
    // graphics layer and gives its table of generated programs (live_views_scene.h,
    // open_layer). Without one, the runtime asks the live core's renderer; an offscreen canvas
    // gives its own device here (blueprint_offscreen.h).
    using SceneLayer = std::function<bool(std::unique_ptr<caliper_gfx::Backend>* owned, caliper_gfx::Backend** gfx,
                                          const caliper_gfx::ProgramDesc** programs, std::string* why)>;
    void set_scene_layer(SceneLayer layer);
    // Isolates this runtime from the process-wide DrawHost singleton and sets an explicit
    // workspace path for resolving workspace pieces (used by offscreen gesture replay).
    void set_isolated(std::string workspace = {}, bool can_evaluate = false,
                      const caliper_builder::WorkspacePieces* snapshot_pieces = nullptr);
    std::vector<caliper_builder::ProgramStatus> draw_program_status() const;
    void set_model_evaluation_available(bool available);
    // Returns true when any scene panel or UI scene viewport has a GPU click pick in flight.
    bool has_pending_scene_pick() const;
    // Per-frame link-write and geometry summary from the last draw().
    struct DrawLinkEvents {
        bool shortcuts_changed = false;
        bool transport_keys_changed = false;
        std::vector<std::string> control_writers;
        std::vector<std::string> ui_writers;
        std::map<std::string, ImRect> panel_rects;
        std::map<std::string, ImRect> panel_content_rects;
        std::map<std::string, ImRect> control_rects;
    };
    const DrawLinkEvents& last_draw_links() const;
    // Per-key-space monotonic versions for linked hover and selection state.
    std::map<std::string, std::uint64_t> key_space_versions() const;
    struct KeySpaceVersions {
        std::uint64_t version = 0;
        std::uint64_t hover_version = 0;
        std::uint64_t selection_version = 0;
    };
    // Per-key-space monotonic versions split by hover vs selection channel.
    std::map<std::string, KeySpaceVersions> key_space_channel_versions() const;
    // Global monotonic version bumped on any key-space hover or selection change.
    std::uint64_t picks_version() const;
    struct PickMaskStatus {
        std::uint64_t version = 0, snapshot_version = 0;
        std::uint32_t count = 0, convergence_frames = 0;
        double readback_us = 0, region_gpu_ms = -1;
        std::uint64_t selection_version = 0;
    };
    // A live UI panel owns its masks. An empty panel ID selects the shared native and stock host.
    std::map<std::string, PickMaskStatus> pick_mask_status(std::string_view panel_id = {}) const;
    // The scene view of a UI piece's embedded scene.begin() viewport, or null.
    caliper_live_views::SceneView* ui_viewport_scene(const std::string& panel_id, const std::string& viewport_id) const;
    // The scene view of a scene panel with entities, made on first use and up to date with its
    // entities, or null when the panel has none or no backend can start.
    caliper_live_views::SceneView* entity_view(const std::string& panel_id);
    // The scene view that a scene panel shows: its entities' own view, or the live core's view
    // of the scene that it binds; null when it has none yet (camera.get and camera.set).
    caliper_live_views::SceneView* scene_view_of(const std::string& panel_id);
    // Where the scene panel `panel_id` was drawn last, in window points: x, y, width and height.
    // False before its first draw (the UI driver's drags).
    bool scene_rect(const std::string& panel_id, float rect[4]) const;
    // Whether (x, y), in window points, lies on what a right drag of the panel `panel_id` turns as
    // a camera, as the last frame drew it: a scene panel's picture or a 3-D points panel's box.
    // There a right click is a click as the camera decides it (live/camera_drag.h).
    bool camera_area(const std::string& panel_id, float x, float y) const;
    // The turn of a 3-D points panel's box after the last frame, as a quaternion (x, y, z, w);
    // false for another panel (tests).
    bool points_turn(const std::string& panel_id, double q[4]) const;
    // The labels that the scene panel drew at its last draw, with their boxes in window points; none
    // before its first draw (the dashboard comparison's text).
    std::vector<caliper_live_views::DrawnLabel> scene_labels(const std::string& panel_id) const;
    // Whether the scene panel holds a drag (a button pressed on its picture) and whether a pick of
    // it waits for its readback; false before its first draw (the app's frame log).
    bool scene_gesture(const std::string& panel_id, bool* down, bool* pick_pending) const;
    // The scene panel that holds a drag, else the one whose picture holds (x, y) in window points
    // as the last frame drew it; "" for none (the app's frame log).
    std::string scene_panel_at(float x, float y) const;
    // The entities of a scene panel as the runtime built them last, or null.
    const BlueprintScene* entity_scene(const std::string& panel_id) const;

    // The layout of the last draw.
    const BlueprintLayout& layout() const { return layout_; }
    // A panel's prepared data, or null when it has none yet (a panel in a
    // hidden tab, or a change not drawn yet).
    const PreparedPanel* prepared(const std::string& panel_id) const;
    // Borrows the panel host for inspection on the frame thread before the next draw.
    const caliper_ui::UiPanelHost* ui_panel_host(const std::string& panel_id) const;
    // Count ready panels as well as waiting panels when the project needs a source count.
    void collect_loading_sources() const;
    // The output of the last draw of a ui panel, or nullopt before its first draw.
    std::optional<caliper_ui::UiPanelDrawOutput> ui_panel_output(const std::string& panel_id) const;
    // The stored state of a data panel in the present scope; Loading before its first draw.
    BlueprintPanelPhase panel_phase(const std::string& panel_id) const;
    // The page cover of the instrument scope (the run identity and the instrument): covered from the
    // scope's start until the first frame in which no visible data panel is Loading, then open until
    // the scope changes. While it is covered the page shows one loading surface for the instrument;
    // once it is open, a panel that enters Loading shows its own surface and the others keep theirs.
    bool page_covered() const;
    // The notice that the panel's title strip showed at its last draw, as drawn; empty when none.
    std::string panel_notice(const std::string& panel_id) const;
#ifndef __EMSCRIPTEN__
    // The page admits only the controller's current request. Frame probes
    // borrow the actual installed replay for this display frame.
    stroke::Controller* stroke_controller();
    const stroke::Controller* stroke_controller() const;
    const caliper_ui::UiFrameInput* stroke_frame(const std::string& panel_id) const;
#endif
    // Post-GC live allocations for offscreen replay telemetry.
    std::size_t collect_ui_panel_garbage(const std::string& panel_id);

    struct UiPanelPickWrite {
        std::string panel_id;
        caliper_ui::UiPickWrite pick;
    };
    struct UiPanelCommand {
        std::string panel_id;
        std::string program_id;
        caliper_ui::UiCommandCall command;
        // A linked evaluation observes the terminal result of this command only.
        std::shared_ptr<std::optional<bool>> receipt{};
    };
    struct ForeignPieceApproval {
        std::string target;   // "program:<id>"
        std::string sha256;   // 64 lowercase hex chars
    };

    // Drains un-applied state.set writes emitted by UI piece scripts during the last draw()
    // (empty when ValueStore was bound and applied writes in-frame).
    std::vector<caliper_ui::UiStateWrite> take_ui_state_writes();
    // Drains un-applied picks.select writes emitted by UI piece scripts during the last draw().
    std::vector<UiPanelPickWrite> take_ui_pick_writes();
    // Drains outbound cmd.run calls emitted by UI piece scripts during the last draw().
    std::vector<UiPanelCommand> take_ui_commands();
    // A new generation invalidates old panel notices. A catalog refresh can keep live evaluations.
    std::uint64_t blueprint_generation() const;
    // The result of a command that a piece of `panel_id` sent, on the frame thread: a refusal shows
    // as the panel's notice until a later command of that panel succeeds, the blueprint closes or
    // the run changes; command.needs_approval changes nothing.
    void note_command_result(const std::string& panel_id, const std::string& command,
                             const caliper_builder::CommandResult& result, std::uint64_t generation);
    // The command and error behind each panel's command notice, including linked watch problems.
    // page.snapshot carries these refusals from the frame thread to Caliper Web.
    std::map<std::string, std::pair<std::string, caliper_builder::Error>> command_refusals() const;
    // Drains "Approve piece" clicks on foreign piece review cards during the last draw().
    std::vector<ForeignPieceApproval> take_foreign_piece_approvals();
    // Bounding rectangles of "Approve piece" buttons drawn on foreign review cards, by panel id.
    std::map<std::string, ImRect> foreign_approve_rects() const;
    // Applies any un-flushed UI piece state, pick, and cursor writes into the bound ValueStore
    // and StepHistory (idempotent when already applied during draw()).
    void flush_ui_state_writes();

    // Stops and closes the desktop AudioEngine (no-op when disabled or Emscripten).
    void shutdown_audio();
    bool audio_playing() const;
    double audio_position() const;

private:
    friend class stroke::Controller;
    const stroke::Controller* stroke_owner(const caliper_builder::CommandInvocation& poll) const;

    struct Entry {
        caliper_builder::blueprint::Panel panel;   // the fragment the data was resolved for
        BlueprintPanelView view;
        bool stale = true;
        uint64_t generation = 0;   // the served data's, when it was resolved
        // The last data that no reference stopped with a value out of range;
        // the panel and each entity keep it while a reference gives such a value.
        std::optional<caliper_builder::PanelData> last_good;
    };
    void prepare(Entry& e, const caliper_builder::PanelData& data, const caliper_builder::blueprint::Blueprint* blueprint = nullptr);
    // Drops a panel's prepared view and kept data; the panel resolves again when it draws.
    void drop_frame(Entry& e);

    // The scope of the stored panel states: the run identity and the instrument. clear_blueprint
    // raises the instrument counter, because a blueprint holds no instrument id.
    struct Scope {
        std::string run;
        std::uint64_t instrument = 0;
        bool operator==(const Scope& o) const { return run == o.run && instrument == o.instrument; }
    };
    Scope current_scope() const;
    // A new scope (transitions 1 and 5): every panel's state and kept frame go in the same frame.
    void sync_scope();
    // What one data panel's draw reported: a wait without a frame to show, a kept frame while newer
    // data is pending, or a complete frame or explicit state.
    enum class PanelAnswer { waiting, held, answered };
    // Transitions 2 to 4. With the scope change, the only writer of a panel's stored state.
    void note_panel(const std::string& panel_id, PanelAnswer answer);
    // The page opens in the first frame in which no data panel that drew is Loading.
    void open_page();
    void update_only(const BlueprintLayout* shown);
    void draw_tabs(const BlueprintLayoutTabs& t, const BlueprintLook& look,
                   const std::set<std::string>& drawn_native_pieces);
    bool draw_control(const caliper_builder::blueprint::Control& control, const ImRect& rect, const BlueprintLook& look);
    // Sets e.view.scene for a scene panel: draws through the live core and
    // pushes its picks and selections.
    void bind_scene(Entry& e);
    // Sets e.view.scene for a scene panel with entities: draws its own scene view.
    void bind_entity_scene(Entry& e);

    struct SceneStates;   // the gesture and pick state of each scene panel (live_views_scene.h)
    struct UiPanelStates; // cached UI piece hosts, outputs and queued state writes

    BlueprintTextures& textures_;
    std::optional<caliper_builder::blueprint::Blueprint> blueprint_;
    BlueprintPanelSource* source_ = nullptr;
    uint64_t revision_ = 0;
    PrepareLimits limits_;
    std::map<std::string, Entry> entries_;
    std::map<std::string, Entry> previews_;
    // The blueprint that each preview was shown with, so that a preview resolves again in a new scope.
    std::map<std::string, caliper_builder::blueprint::Blueprint> preview_blueprints_;
    std::optional<caliper_builder::blueprint::Blueprint> blueprint_preview_;
    std::set<std::string> blueprint_preview_added_;
    std::map<std::string, Entry> blueprint_preview_entries_;
    BlueprintSelection selection_;
    BlueprintTabChoice tabs_;
    BlueprintColorKey key_;
    BlueprintLayout layout_;
    std::optional<std::optional<caliper_builder::blueprint::LayoutNode>> layout_override_;
    std::string empty_hint_;
    std::function<float(const BlueprintPanelFrame&)> reserve_;
    std::function<void(const BlueprintPanelFrame&)> overlay_;
    std::function<float(const BlueprintPanelFrame&)> header_right_;
    caliper_builder::EventSink* events_ = nullptr;
    caliper_builder::RunControl* run_ = nullptr;
    caliper_builder::ValueStore* values_ = nullptr;
    caliper_builder::StepHistorySource* history_ = nullptr;
    mutable BoundEvaluationFields bound_evaluations_;
    const BlueprintLiveHost* frame_instruments_ = nullptr;
    // What the instrument hooks get, for the blueprint shown.
    BlueprintLiveHost instrument_host(const caliper_builder::blueprint::Blueprint* shown) const;
    std::function<CaliperCore*()> core_;
    std::function<std::vector<caliper_builder::ProgramStatus>()> script_statuses_;
    std::map<std::string, double> slow_panels_;   // panel id to the median pass time of its slow program
    bool shared_scene_layer(caliper_gfx::Backend** backend, const caliper_gfx::ProgramDesc** programs,
                            std::string* why);
    SceneLayer scene_layer_;
    std::unique_ptr<SceneStates> scenes_;
    std::unique_ptr<UiPanelStates> ui_states_;
    caliper_audio::AudioEngine audio_engine_;
#ifdef __EMSCRIPTEN__
    BrowserAudio browser_audio_;
#endif
    std::optional<Scope> scope_;          // the scope of phases_; unset before the first draw
    std::uint64_t instrument_ = 0;        // raised by clear_blueprint
    std::map<std::string, BlueprintPanelPhase> phases_;   // by panel id; a panel not here is Loading
    std::vector<std::string> drawn_;      // the data panels that drew in this frame
    bool page_open_ = false;              // the page cover of scope_
};

// Where the programs of the blueprint's scene panels find workspace pieces: a function that gives the
// app's workspace folder, read when the programs are reconciled. Without it a program pinned to a
// workspace piece is refused with piece.missing. Frame thread.
void set_program_workspace(std::function<std::string()> workspace);

// The workspace pieces of the workspace folder `workspace`, which the runtime's pins of workspace
// pieces resolve through. The app's definition, in blueprint_session_source.cpp, reads the folder
// (caliper_builder::WorkspaceFolderPieces); a host without the folder links its own definition.
std::unique_ptr<caliper_builder::WorkspacePieces> workspace_pieces(const std::string& workspace);

// The host of the draw halves that the session's program.status reads. The app gives it to its
// session with AppSession::set_draw_host(). It lives until the process ends. Any thread.
caliper_builder::DrawStatusHost* app_draw_status_host();

// Self-contained offscreen host for rendering a single UI panel (including
// embedded GPU scene.* viewports and [draw] programs targeting that UI panel)
// without touching the process-wide DrawHost singleton.
class OffscreenUiSession {
public:
    OffscreenUiSession(
        const caliper_builder::blueprint::Blueprint& blueprint,
        const std::string& panel_id,
        const PreparedUi& ui_data,
        caliper_builder::ValueStore* values,
        caliper_builder::StepHistorySource* history,
        const BlueprintRuntime::SceneLayer& open_scene_layer,
        std::string workspace = {});
    ~OffscreenUiSession();
    OffscreenUiSession(const OffscreenUiSession&) = delete;
    OffscreenUiSession& operator=(const OffscreenUiSession&) = delete;

    bool draw(const ImRect& content, const BlueprintLook& look);
    const caliper_ui::UiPanelDrawOutput& last_output() const;
    double frame_ms_cap() const;
    bool has_program() const;
    std::size_t collect_garbage();
    std::size_t current_memory_bytes() const;
    std::size_t peak_memory_bytes() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace caliper_host
