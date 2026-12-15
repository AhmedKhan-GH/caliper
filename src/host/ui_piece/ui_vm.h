#pragma once
#include "pick_mask.h"

#include <caliper_builder/source_gate.h>

#include "ui_piece/ui_gestures.h"
#include "ui_piece/ui_limits.h"

#include <nlohmann/json.hpp>

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

namespace caliper_ui {

struct UiDiagnostic {
    std::string code;      // empty when ok; otherwise a caliper_codes::k* constant
    std::string message;
    int line = 0;          // 1-based line number (0 when unknown)
    int column = 0;        // 1-based column number (0 when unknown)

    bool ok() const { return code.empty(); }
};

struct UiLintFinding {
    std::string code;      // caliper_codes::kPieceUiLint* constant
    std::string message;   // failure reason with source citation
    std::string source;    // published citation and/or doc anchor
    int line = 1;          // 1-based line number
    int column = 1;        // 1-based column number
};

enum class UiLinkReadKind { state, hover, selection, cursor, source, param };
using UiLinkReads = std::set<std::pair<UiLinkReadKind, std::string>>;

struct UiPieceAnalysis {
    std::vector<UiLintFinding> lint;
    // Dependencies used by uniquely named area callbacks, including captured locals.
    std::map<std::string, UiLinkReads> area_reads;

    // Summary signals for blueprint-level cross-checking.
    bool has_visual_output = false;
    bool has_geometric_view = false;       // canvas.begin, canvas.reserve, scene.begin, plot.begin, or ui.image
    bool has_custom_geometry = false;      // canvas.begin, canvas.reserve, scene.begin, or plot.drag_*
    bool has_continuous_gesture = false;   // direct continuous gesture or slider feeding local geometry
    bool has_continuous_ui_gesture = false;// host-owned canvas.drag, canvas.brush, or canvas.lasso gesture
    bool has_slider_control = false;       // ui.slider, ui.slider_int, or ui.range
    bool reads_cursor = false;             // cursor.get
    bool reads_picks = false;              // picks.selection, picks.hovered, or picks.version
    bool reads_any_hover = false;          // picks.hovered() or picks.version() with omitted/dynamic space
    bool reads_any_selection = false;      // picks.selection() or picks.version() with omitted/dynamic space
    std::size_t max_simultaneous_plots = 0;

    // State keys written by a slider/range control in this piece.
    std::vector<std::string> slider_written_states;
    // State keys read by this piece when it draws a geometric view.
    std::vector<std::string> state_keys_read_for_geometry;
    // All state keys read by this piece.
    std::vector<std::string> state_keys_read;
    // All blueprint source slots read via sources.* or source-bound view calls.
    std::vector<std::string> sources_read;
    // Key spaces referenced by keyed marks, source bindings, or picks.* calls.
    std::vector<std::string> key_spaces_used;
    // Key spaces of auto-highlighted marks (respond to both hover and selection).
    std::vector<std::string> highlight_key_spaces;
    // Explicit space/panel arguments passed to picks.hovered(...) or picks.version(...).
    std::vector<std::string> hover_spaces_read;
    // Explicit space/panel arguments passed to picks.selection(...) or picks.version(...).
    std::vector<std::string> selection_spaces_read;
};

struct UiCheckResult {
    UiDiagnostic diagnostic;
    std::string bytecode;
    std::vector<UiLintFinding> lint;
    UiPieceAnalysis analysis;

    bool ok() const { return diagnostic.ok(); }
};

// Runs static AST UI lint and interaction analysis on a ui.luau script. Thread-safe.
UiPieceAnalysis analyze_ui_piece(std::string_view source);

// Runs strict in-memory Luau static type checking against the built-in Caliper
// UI declarations (rejecting --!nocheck, --!nonstrict, require, and type
// function), then compiles to Luau bytecode on success. Thread-safe.
UiCheckResult check_and_compile_ui_piece(
    std::string_view source,
    std::size_t max_source_bytes = limits::kSourceBytesMax,
    std::string_view piece = {});

struct UiSeriesData {
    std::vector<double> x;
    std::vector<double> y;
};

struct UiTensorData {
    std::vector<std::int64_t> shape;
    std::string dtype;
    std::vector<double> values;
    bool truncated = false;
    std::uint64_t generation = 0;
    std::vector<double> steps;
};

struct UiTableData {
    std::vector<std::string> columns;
    nlohmann::json rows = nlohmann::json::array();
    std::uint64_t total_rows = 0;
    bool truncated = false;
};

struct UiResourceData {
    std::int64_t step = 0;
    std::uint32_t count = 0;
    std::uint32_t stride = 0;
    std::uint32_t width = 0;
    std::uint32_t height = 0;
    std::vector<std::string> fields;
    nlohmann::json values = nlohmann::json::array();
    bool truncated = false;
    // The number of packed values for each field. Zero marks a field absent from a row.
    std::vector<std::uint32_t> field_components = {};
};

enum class UiRawDType : std::uint8_t {
    u8,
    i8,
    u16,
    i16,
    u32,
    i32,
    u64,
    i64,
    f16,
    f32,
    f64,
    boolean,
};

// Zero-Luau-copy source view passed straight from host tensor/resource/table storage
// to C++ GPU view bindings without entering the Luau VM heap.
struct UiRawSource {
    std::string source_id;
    std::int64_t step = 0;
    std::uint64_t serial = 0;
    UiRawDType dtype = UiRawDType::f32;
    std::vector<std::int64_t> shape;
    const std::uint8_t* data = nullptr;
    std::size_t byte_len = 0;
    std::uint32_t row_stride = 0;
    std::vector<std::string> column_names;
    std::vector<std::uint32_t> field_offsets;
    std::vector<UiRawDType> field_dtypes;
    const nlohmann::json* table_rows = nullptr;
    void* external_texture = nullptr;
    std::shared_ptr<const void> owner;
};

using UiSourceResolver = std::function<bool(std::string_view slot, UiRawSource* out)>;

struct UiStateWrite {
    std::string id;
    nlohmann::json value;
};

struct UiPickKey {
    enum class Kind : std::uint8_t { None, Int, Number, String };
    Kind kind = Kind::None;
    std::int64_t int_value = 0;
    double num_value = 0.0;
    std::string str_value;

    bool empty() const { return kind == Kind::None; }
    bool is_int() const { return kind == Kind::Int; }
    bool is_number() const { return kind == Kind::Int || kind == Kind::Number; }
    bool is_string() const { return kind == Kind::String; }

    static UiPickKey from_int(std::int64_t v) {
        UiPickKey k;
        k.kind = Kind::Int;
        k.int_value = v;
        k.num_value = static_cast<double>(v);
        return k;
    }
    static UiPickKey from_double(double v);
    static UiPickKey from_string(std::string s) {
        UiPickKey k;
        k.kind = Kind::String;
        k.str_value = std::move(s);
        return k;
    }
    static UiPickKey from_json(const nlohmann::json& j);
    nlohmann::json to_json() const;
    std::optional<std::int64_t> as_int() const {
        if (kind == Kind::Int)
            return int_value;
        return std::nullopt;
    }

    bool operator==(const UiPickKey& o) const;
    bool operator!=(const UiPickKey& o) const { return !(*this == o); }
    bool operator<(const UiPickKey& o) const;
};

struct UiPickData {
    std::optional<UiPickKey> key;
    std::vector<UiPickKey> keys;
    std::optional<std::string> panel;
    std::uint64_t version = 0;
    std::optional<std::string> entity;
    std::optional<std::string> space;
    std::optional<std::int64_t> index;
    std::optional<std::int64_t> row_id;
    std::optional<std::int64_t> row;
    std::optional<std::int64_t> column;
    std::optional<double> x;
    std::optional<double> y;
    std::optional<double> z;
    std::optional<double> value;
    std::optional<std::int64_t> step;
    std::optional<std::string> annotation;
    std::optional<std::string> program;
    std::optional<std::int64_t> item;
    std::map<std::string, double> fields;
    bool gpu_origin = false;  // Metadata from an ID readback cannot replace the newer GPU mask.
};

struct UiKeySpaceSnapshot {
    std::optional<UiPickData> hovered;
    std::optional<UiPickData> selection;
    std::uint64_t version = 0;
    std::uint64_t hover_seq = 0;
    std::uint64_t selection_seq = 0;
    std::shared_ptr<const caliper_pick::MaskSnapshot> mask;
    bool hover_gpu = false, selection_gpu = false;

    bool is_key_hovered(const UiPickKey& k) const;
    bool is_key_selected(const UiPickKey& k) const;
    bool mask_selection_differs(const UiPickData& pick) const;
    bool mask_hover_differs(const UiPickData& pick) const;
};

struct UiPickWrite {
    bool clear = false;
    nlohmann::json fields = nlohmann::json::object();
    std::string space;
    bool gpu_origin = false;
};

struct UiHoverWrite {
    bool clear = false;
    std::string space;
    std::optional<UiPickData> pick;
    bool explicit_write = false;
};

struct UiCursorInfo {
    std::int64_t step = 0;
    std::int64_t first = 0;
    std::int64_t latest = 0;
    bool live = true;
    bool playing = false;
    double speed = 10.0;
    bool has_history = false;
    std::vector<std::int64_t> steps;
};

struct UiCursorWrite {
    enum class Kind { set, step_delta };
    Kind kind = Kind::set;
    std::optional<std::int64_t> step;
    std::optional<bool> live;
    std::optional<bool> playing;
    std::optional<double> speed;
    std::int64_t delta = 0;
};

struct UiAudioClipMeta {
    std::uint32_t sample_rate = 0;
    std::uint32_t channels = 0;
    std::uint64_t frames = 0;
    double duration_s = 0.0;
#ifdef __EMSCRIPTEN__
    // The source, step and generation of the clip that a sliced draw can control.
    std::string key;
#endif
};

struct UiAudioInfo {
    bool enabled = false;
    bool playing = false;
    double position_s = 0.0;
    std::string active_source;
    std::map<std::string, UiAudioClipMeta> clips;
};

struct UiAudioAction {
    enum class Kind { play, pause, seek };
    Kind kind = Kind::play;
    std::string source;
    double seconds = 0.0;
};

struct UiCommandCall {
    std::string name;
    nlohmann::json args = nlohmann::json::object();
    std::map<std::string, std::shared_ptr<const std::vector<std::uint8_t>>> buffers;
    std::string evaluation_id;
    std::string parent_evaluation;
    std::string evaluation_run;
};

struct UiFrameLimits {
    std::size_t max_source_bytes = limits::kSourceBytesMax;
    std::size_t max_memory_bytes = limits::kMemoryBytesMax;
    std::size_t max_frame_host_bytes = limits::kFrameHostBytesMax;
    double quality_frame_ms = limits::kQualityFrameMs;
    std::size_t max_commands = limits::kCommandsPerFrameMax;
    std::size_t max_cmd_array_values = limits::kCmdArrayValuesMax;
    std::size_t max_cmd_buffer_bytes = limits::kCmdBufferBytesMax;
    std::size_t max_tensor_values = limits::kTensorValuesMax;
    std::size_t max_table_rows = limits::kTableRowsMax;
    std::size_t max_resource_elements = limits::kResourceElementsMax;
    std::size_t max_pick_mask_bytes = limits::kPickMaskBytesMax;
    std::size_t max_scene_views = limits::kSceneViewsMax;
    std::size_t max_anim_channels = limits::kAnimChannelsMax;
    std::size_t max_area_depth = limits::kAreaDepthMax;
    std::size_t max_source_texture_side = limits::kSourceTextureSideMax;
    std::size_t max_source_texture_texels = limits::kSourceTextureTexelsMax;
    std::size_t max_source_scene_points = limits::kSourceScenePointsMax;
};

struct UiFrameInput {
    std::vector<caliper::BoundSource> bound_sources;
    std::uint64_t source_revision = 0;
    std::string panel_id;
    float width = 0.0f;
    float height = 0.0f;
    float dt = 1.0f / 60.0f;
    std::uint64_t frame = 0;
    std::optional<std::int64_t> step;
    bool viewer_only = false;
    bool can_evaluate = true;
    // The run state words of run.state, or none when no run is attached.
    std::optional<std::string> run_state;
    std::string run;
    // The host chrome shows the held mark in the panel's title strip; otherwise the panel draws it.
    bool held_mark_in_chrome = false;
    // The requested cursor still needs a snapshot before the piece can draw at that cursor.
    bool snapshot_pending = false;
#ifdef __EMSCRIPTEN__
    // Visible peers on the shared browser page. A standalone view uses its RAF deadline alone.
    std::size_t browser_panels = 0;
#endif
    bool flush_padding = false;
    bool control_chrome = false;
    std::function<void()> plot_overlay_hook;
    std::function<bool(float x0, float y0, float x1, float y1)> scene_delegate_hook;
    nlohmann::json props = nullptr;
    nlohmann::json states = nlohmann::json::object();
    std::map<std::string, double> params;
    std::map<std::string, UiSeriesData> series;
    std::map<std::string, UiTensorData> tensors;
    std::map<std::string, UiTableData> tables;
    std::map<std::string, UiResourceData> resources;
    std::map<std::string, UiRawSource> raw_sources;
    std::map<std::string, std::string> slot_to_source;
    UiSourceResolver source_resolver;
    std::function<void(std::string_view)> source_read;
    nlohmann::json selections = nlohmann::json::object();
    nlohmann::json hovered = nullptr;
    std::map<std::string, UiKeySpaceSnapshot> key_spaces;
    // Previous-frame implicit hovers owned by this panel, omitted from key_spaces[*].hovered
    // to prevent stale same-panel highlights while preserving exact version diffing.
    std::map<std::string, UiPickData> prior_implicit_hovers;
    std::uint64_t picks_global_version = 0;
    std::uint64_t picks_next_seq = 0;
    UiCursorInfo cursor;
    UiAudioInfo audio;
};

struct UiSliderOptions {
    bool logarithmic = false;
    std::string format;   // validated safe numeric printf format (or empty for default)
};

struct UiInputTextOptions {
    std::string hint;
    std::size_t max_length = limits::kInputTextBytesMax;
    bool enter_only = false;
};

struct UiTableOptions {
    bool borders = false;
    bool row_bg = false;
    bool resizable = false;
    bool scroll_y = false;
    bool fixed_fit = false;
    bool booktabs = false;
    float width = 0.0f;
    float height = 0.0f;
    float row_height = 0.0f;
};

struct UiTableHeaderSwatch {
    int col_0based = 0;
    std::uint32_t color = 0;
    bool right_aligned = false;
};

struct UiTableSourceRows {
    UiRawSource source;
    std::vector<bool> numeric;
    float row_height = 0.0f;
};

struct UiAreaOptions {
    double order = 0.0;
    std::optional<std::uint32_t> bg;
    bool border = false;
    float padding = 0.0f;
    bool scroll = false;
    bool interactive = true;
};

struct UiPlotOptions {
    float width = -1.0f;
    float height = 180.0f;
    std::string x_label;
    std::string y_label;
    std::optional<double> x_min;
    std::optional<double> x_max;
    std::optional<double> y_min;
    std::optional<double> y_max;
    bool x_log = false;
    bool y_log = false;
    std::optional<bool> legend;
    bool panel_style = false;
    bool no_inputs = false;
    bool auto_fit_x = true;
    bool auto_fit_y = true;
    bool log_ticks_x = false;
    bool log_ticks_y = false;
    std::optional<double> log_x_min;
    std::optional<double> log_x_max;
    std::optional<double> log_y_min;
    std::optional<double> log_y_max;
};

struct UiColumnRef {
    std::optional<int> index_1based;
    std::string name;
    bool present() const { return index_1based.has_value() || !name.empty(); }
};

struct UiPlot3DOptions {
    float width = -1.0f;
    float height = 180.0f;
    std::string x_label, y_label, z_label;
    bool fit = true;
};

struct UiPlotSpec {
    std::optional<std::uint32_t> color;
    std::optional<float> line_weight;
    std::optional<std::uint32_t> fill_color;
    std::optional<float> fill_alpha;
    std::string marker;             // "", "none", "circle", "square", "diamond", "up", "down", "left", "right", "cross", "plus", "asterisk"
    std::optional<float> marker_size;
    // Set by UiVm when the markers of this call would pass the frame host budget: each point then
    // draws as one filled square with no outline, the cheapest marker.
    bool compact_markers = false;
    double bar_size = 0.67;
    bool horizontal = false;
    std::optional<UiPickKey> key;
    std::vector<UiPickKey> keys;
    std::string key_space;
    std::string source;
    UiColumnRef x;
    UiColumnRef y;
    bool auto_highlight = true;
    bool selectable = true;
};

struct UiCanvasRect {
    float x = 0.0f;
    float y = 0.0f;
    float w = 0.0f;
    float h = 0.0f;
};

struct UiMouseButtons {
    bool left = false;
    bool right = false;
    bool middle = false;
};

struct UiModKeys {
    bool ctrl = false;
    bool shift = false;
    bool alt = false;
    bool super = false;
};

enum class UiCanvasFillRule {
    NonZero,
    EvenOdd,
};

enum class UiCanvasLineJoin {
    Miter,
    Round,
    Bevel,
};

enum class UiCanvasLineCap {
    Butt,
    Round,
    Square,
};

struct UiCanvasFillOptions {
    UiCanvasFillRule rule = UiCanvasFillRule::NonZero;
    std::string id;
    float hit_padding = 0.0f;
    std::optional<UiCoordSpace> space;
    std::optional<double> z;
    bool screen_space = false;
    std::optional<UiPickKey> key;
    std::string key_space;
    bool auto_highlight = true;
    bool selectable = true;
};

struct UiCanvasStrokeOptions {
    UiCanvasLineJoin join = UiCanvasLineJoin::Miter;
    UiCanvasLineCap cap = UiCanvasLineCap::Butt;
    float miter_limit = 4.0f;
    bool screen_space = false;
    std::string id;
    float hit_padding = 0.0f;
    std::optional<UiCoordSpace> space;
    std::optional<double> z;
    std::optional<UiPickKey> key;
    std::string key_space;
    bool auto_highlight = true;
    bool selectable = true;
};

struct UiCanvasTextOptions {
    bool mono = false;
    float size = 0.0f;
    float align_x = 0.0f;
    float align_y = 0.0f;
    std::string id;
    std::optional<UiCoordSpace> space;
    std::optional<double> z;
    std::optional<UiPickKey> key;
    std::string key_space;
    bool auto_highlight = true;
    bool selectable = true;
};

struct UiCanvasMarkOptions {
    UiPickKey key;
    std::string key_space;
    std::string id;
    float hit_padding = 0.0f;
    std::optional<UiCoordSpace> space;
    std::optional<double> z;
    bool auto_highlight = true;
    bool selectable = true;
};

struct UiCanvasLocalPointer {
    bool hovered = false;
    bool active = false;
    float x = 0.0f;
    float y = 0.0f;
    float dx = 0.0f;
    float dy = 0.0f;
    float origin_x = 0.0f;
    float origin_y = 0.0f;
    float drag_x = 0.0f;
    float drag_y = 0.0f;
    bool down = false;
    bool pressed = false;
    bool dragging = false;
    bool released = false;
    bool clicked = false;
    bool double_clicked = false;
};

struct UiCanvasInput {
    bool hovered = false;
    bool active = false;
    float x = 0.0f;
    float y = 0.0f;
    float dx = 0.0f;
    float dy = 0.0f;
    float origin_x = 0.0f;
    float origin_y = 0.0f;
    float drag_x = 0.0f;
    float drag_y = 0.0f;
    float wheel = 0.0f;
    float wheel_x = 0.0f;
    bool dragging = false;
    UiMouseButtons down;
    UiMouseButtons pressed;
    UiMouseButtons clicked;
    UiMouseButtons double_clicked;
    UiMouseButtons released;
    UiModKeys mods;
    std::string hit;
    std::optional<int> tex_x;
    std::optional<int> tex_y;
    std::optional<std::int64_t> texel_index;
    std::optional<std::string> space;
    std::optional<UiPickData> pick;
    std::optional<UiPickData> hover_pick;
};

struct UiImageOptions {
    float width = 0.0f;
    float height = 0.0f;
    std::string colormap = "greys";
    std::optional<double> min_val;
    std::optional<double> max_val;
    bool border = true;
    bool selectable = true;
    std::optional<UiCoordSpace> space;
    std::optional<double> z;
    std::optional<UiPickKey> key;
    std::string key_space;
    bool auto_highlight = true;
};

struct UiSourceImageRequest {
    UiRawSource source;
    std::string colormap = "viridis";
    std::optional<double> min_val;
    std::optional<double> max_val;
    bool col_major = false;
    bool border = true;
    bool selectable = true;
    std::optional<UiPickKey> key;
    std::string key_space;
    bool auto_highlight = true;
};

struct UiSourceMarkPick {
    std::optional<UiPickData> hover_pick;
    std::optional<UiPickData> click_pick;
};

struct UiHeatmapOptions {
    std::string colormap = "viridis";
    double scale_min = 0.0;
    double scale_max = 0.0;
    std::optional<double> min_val;
    std::optional<double> max_val;
    std::string label_format;   // validated safe numeric printf specifier (or empty for no labels)
    std::optional<double> x_min;
    std::optional<double> x_max;
    std::optional<double> y_min;
    std::optional<double> y_max;
    bool col_major = false;
    bool selectable = true;
    std::string key_space;
    bool auto_highlight = true;
};

struct UiPlotDragOptions {
    std::optional<std::uint32_t> color;
    float thickness = 1.0f;
    float size = 4.0f;
    bool no_fit = false;
    bool no_inputs = false;
    bool delayed = false;
};

struct UiPlotLimits {
    double x_min = 0.0;
    double x_max = 1.0;
    double y_min = 0.0;
    double y_max = 1.0;
};

struct UiSceneOpts {
    std::string key_space;
    std::string camera;                         // "", "pan_zoom", "orbit"
    std::optional<bool> interactive;
    std::optional<bool> y_down;
    std::optional<double> center_x;
    std::optional<double> center_y;
    std::optional<double> half_height;
    bool lock_view = false;
    std::optional<std::array<double, 3>> target;
    std::optional<double> distance;
    std::optional<double> azimuth;              // degrees
    std::optional<double> elevation;            // degrees
    std::string up;                             // "", "y", "z"
    std::optional<bool> axes;
    std::optional<bool> labels;
    std::optional<bool> scale_bar;
    std::string program;
    std::string panel;
    std::string live_scene;
    bool delegate = false;
};

struct UiPlotSourcePoints {
    UiRawSource source;
    UiColumnRef x;
    UiColumnRef y;
    UiColumnRef z;
    UiColumnRef color_col;
    UiColumnRef size_col;
    std::optional<std::uint32_t> color;
    std::optional<float> size;
};

struct UiScenePoints {
    const float* xs = nullptr;
    const float* ys = nullptr;
    const float* zs = nullptr;                  // nullptr -> z = 0
    std::size_t count = 0;
    const std::uint32_t* colors = nullptr;      // nullptr -> uniform color
    std::optional<std::uint32_t> color;         // packed IM_COL32 (r | g<<8 | b<<16 | a<<24)
    const float* radii = nullptr;               // nullptr -> screen-pixel size
    std::optional<float> size;                  // screen pixels
    std::optional<UiPickKey> key;
    std::vector<UiPickKey> keys;
    std::string key_space;
    bool auto_highlight = true;
    bool selectable = true;
};

struct UiSceneSourcePoints {
    UiRawSource source;
    UiColumnRef x;
    UiColumnRef y;
    UiColumnRef z;
    UiColumnRef color_col;
    UiColumnRef size_col;
    std::optional<std::uint32_t> color;
    std::string colormap;
    std::optional<float> vmin;
    std::optional<float> vmax;
    std::optional<float> size;
    std::optional<UiPickKey> key;
    std::string key_space;
    bool auto_highlight = true;
    bool selectable = true;
};

struct UiSceneLines {
    const float* xs = nullptr;
    const float* ys = nullptr;
    const float* zs = nullptr;                  // nullptr -> z = 0
    std::size_t count = 0;
    const std::uint32_t* colors = nullptr;      // nullptr -> uniform color
    std::optional<std::uint32_t> color;         // packed IM_COL32 (r | g<<8 | b<<16 | a<<24)
    std::optional<float> width;                 // screen pixels
    bool strip = false;
    std::optional<UiPickKey> key;
    std::vector<UiPickKey> keys;
    std::string key_space;
    bool auto_highlight = true;
    bool selectable = true;
};

struct UiSceneSourceLines {
    UiRawSource source;
    UiColumnRef x;
    UiColumnRef y;
    UiColumnRef z;
    UiColumnRef color_col;
    std::optional<std::uint32_t> color;
    std::string colormap;
    std::optional<float> vmin;
    std::optional<float> vmax;
    std::optional<float> width;
    bool strip = false;
    std::optional<UiPickKey> key;
    std::string key_space;
    bool auto_highlight = true;
    bool selectable = true;
};

struct UiSceneInput {
    UiCanvasInput canvas;
    std::optional<UiPickData> pick;
    std::optional<UiPickData> hover_pick;
};

struct UiThemeTokens {
    std::uint32_t ground = 0xff161513u;
    std::uint32_t deep = 0xff100f0eu;
    std::uint32_t plate = 0xff22201du;
    std::uint32_t plate_hover = 0xff2c2925u;
    std::uint32_t rule = 0xff383530u;
    std::uint32_t rule_faint = 0xff282622u;
    std::uint32_t text = 0xffdcd7ccu;
    std::uint32_t secondary = 0xffa6a094u;
    std::uint32_t faint = 0xff706b62u;
    std::uint32_t accent = 0xff5294c8u;
    std::uint32_t focus = 0xff598bb3u;
    std::uint32_t line = 0xffdcd7ccu;
    std::uint32_t flat_point = 0xffe6dcdcu;
    std::uint32_t warning = 0xff78c4ffu;
    std::uint32_t status_error = 0xff4d66ffu;
    std::uint32_t error_text = 0xff5a78e6u;
    std::uint32_t status_run = 0xff73d973u;
    std::uint32_t status_wait = 0xff4dccffu;
    float ui_size = 15.0f;
    float small_size = 13.0f;
    float mono_size = 13.0f;
    float text_scale = 1.0f;
    float row_height = 21.0f;
    float pad = 12.0f;
    float gap = 8.0f;
    float space_1 = 4.0f;
    float space_2 = 8.0f;
    float space_3 = 12.0f;
    float rule_width = 1.0f;
};

class UiBackend {
public:
    virtual ~UiBackend() = default;

    // Core Phase 1 methods (kept pure virtual for existing RecordingBackend subclasses).
    virtual void text(std::string_view content, bool muted, bool mono) = 0;
    virtual bool button(std::string_view label, float width, float height) = 0;
    virtual std::pair<double, bool> slider(std::string_view label, double value, double min_v, double max_v) = 0;
    virtual std::pair<bool, bool> checkbox(std::string_view label, bool value) = 0;
    virtual bool plot_begin(std::string_view title, const UiPlotOptions& opts) = 0;
    virtual void plot_line(std::string_view label, const double* xs, const double* ys, std::size_t count) = 0;
    virtual void plot_finish() = 0;

    // Native memory that this frame allocated for the piece outside the Luau heap: draw lists,
    // textures, staged scene data, widget records, open paths and transforms. The frame host memory
    // guard counts it. `exact` walks all windows of the panel; otherwise a cache that each call keeps.
    virtual std::size_t frame_host_bytes(bool /*exact*/) const { return 0; }
    // Native bytes that drawing one glyph or one plot segment adds: one quad of vertices and indices.
    virtual std::size_t quad_bytes() const { return 0; }
    // Native bytes that the draw calls of one ui.text reserve at most: one quad for each byte that
    // they draw. Without a better count, every byte of the text.
    virtual std::size_t text_bytes(std::string_view content, bool /*mono*/) {
        const std::size_t quad = quad_bytes();
        return quad != 0 && content.size() > static_cast<std::size_t>(-1) / quad ? static_cast<std::size_t>(-1)
                                                                                  : content.size() * quad;
    }
    // Native bytes of the marker that one point of a plot with this style draws, at most (0 without
    // markers). `scatter` is true for plot.scatter, whose default marker is a circle.
    virtual std::size_t marker_bytes(const UiPlotSpec& /*style*/, bool /*scatter*/) const { return 0; }

    // Phase 2 layout helpers.
    virtual void row_begin() {}
    virtual void row_end() {}
    virtual void same_line(float /*offset*/, float /*spacing*/) {}
    virtual void column_begin() {}
    virtual void column_end() {}
    virtual void group_begin() {}
    virtual void group_end() {}
    virtual void field_row_begin(std::string_view /*label*/, std::optional<std::string_view> /*value_text*/) {}
    virtual void field_row_end() {}
    virtual void separator() {}
    virtual void spacing() {}
    virtual void dummy(float /*w*/, float /*h*/) {}
    virtual void indent_begin(float /*w*/) {}
    virtual void indent_end(float /*w*/) {}
    virtual void disabled_begin(bool /*disabled*/) {}
    virtual void disabled_end() {}
    virtual void set_cursor_pos(float /*x*/, float /*y*/) {}
    virtual std::pair<float, float> cursor_pos() { return {0, 0}; }
    virtual void set_next_width(float /*w*/) {}
    virtual float text_width(std::string_view text, bool mono) const {
        const float sz = mono ? 13.0f : 15.0f;
        return static_cast<float>(text.size()) * sz * 0.6f;
    }
    virtual float frame_height() const { return 21.0f; }
    virtual float text_line_height() const { return 15.0f; }
    virtual bool item_hovered(bool /*allow_disabled*/) const { return false; }
    virtual bool item_deactivated_after_edit() const { return false; }
    virtual bool scroll_begin(std::string_view /*id*/, float /*w*/, float /*h*/) { return true; }
    virtual void scroll_end() {}
    virtual bool area_begin(
        std::string_view /*id*/,
        float /*x*/,
        float /*y*/,
        float /*w*/,
        float /*h*/,
        const UiAreaOptions& /*opts*/) {
        return true;
    }
    virtual void area_end() {}
    // Marks the active area as a link writer for offscreen replay.
    virtual void area_link_write() {}
    virtual void area_link_read(UiLinkReadKind, std::string_view = {}) {}
    virtual bool begin_table(std::string_view /*id*/, int /*cols*/, const UiTableOptions& /*opts*/) { return true; }
    virtual void table_setup_column(std::string_view /*label*/, float /*width*/) {}
    virtual void table_headers_row() {}
    virtual void table_headers_row_swatches(const std::vector<UiTableHeaderSwatch>& /*swatches*/) {
        table_headers_row();
    }
    virtual void table_source_rows(const UiTableSourceRows& /*rows*/) {}
    virtual void table_next_row() {}
    virtual bool table_next_column() { return true; }
    virtual void end_table() {}
    virtual std::pair<int, bool> tabs(
        std::string_view /*id*/,
        const std::vector<std::string>& items,
        std::optional<int> current) {
        const int idx = current.has_value()
            ? std::max(1, std::min(static_cast<int>(items.size()), *current))
            : 1;
        return {idx, false};
    }
    virtual bool begin_tab_bar(std::string_view /*id*/) { return true; }
    virtual bool begin_tab_item(std::string_view /*label*/) { return true; }
    virtual void end_tab_item() {}
    virtual void end_tab_bar() {}
    virtual bool collapsing_header(std::string_view /*label*/, bool default_open) { return default_open; }
    virtual std::pair<float, float> avail_size() { return {320.0f, 240.0f}; }

    // Phase 2 interactive controls.
    virtual bool small_button(std::string_view label) { return button(label, 0.0f, 0.0f); }
    virtual std::pair<bool, bool> toggle(std::string_view label, bool value) { return checkbox(label, value); }
    virtual std::pair<double, bool> slider_ex(
        std::string_view label,
        double value,
        double min_v,
        double max_v,
        const UiSliderOptions& /*opts*/) {
        return slider(label, value, min_v, max_v);
    }
    virtual std::pair<int, bool> slider_int(std::string_view /*label*/, int value, int min_v, int max_v) {
        if (min_v > max_v) std::swap(min_v, max_v);
        return {std::max(min_v, std::min(max_v, value)), false};
    }
    virtual std::pair<int, bool> slider_int_ex(
        std::string_view label,
        int value,
        int min_v,
        int max_v,
        const UiSliderOptions& /*opts*/) {
        return slider_int(label, value, min_v, max_v);
    }
    virtual std::tuple<double, double, bool> range(
        std::string_view /*label*/,
        double lo,
        double hi,
        double min_v,
        double max_v,
        const UiSliderOptions& /*opts*/) {
        if (min_v > max_v) std::swap(min_v, max_v);
        lo = std::max(min_v, std::min(max_v, lo));
        hi = std::max(lo, std::min(max_v, hi));
        return {lo, hi, false};
    }
    virtual std::pair<std::string, bool> input_text(
        std::string_view /*label*/,
        std::string_view value,
        const UiInputTextOptions& /*opts*/) {
        return {std::string(value), false};
    }
    virtual std::pair<int, bool> combo(
        std::string_view /*label*/,
        int current,
        const std::vector<std::string>& items) {
        if (items.empty()) return {1, false};
        return {std::max(1, std::min(static_cast<int>(items.size()), current)), false};
    }
    virtual std::pair<int, bool> segmented(
        std::string_view /*label*/,
        int current,
        const std::vector<std::string>& items) {
        if (items.empty()) return {1, false};
        return {std::max(1, std::min(static_cast<int>(items.size()), current)), false};
    }
    virtual bool selectable(std::string_view /*label*/, bool /*selected*/) { return false; }
    virtual void progress_bar(float /*fraction*/, std::optional<std::string_view> /*label*/) {}
    virtual void tooltip(std::string_view /*text*/) {}
    virtual UiCanvasInput image(
        std::string_view /*id*/,
        int /*img_w*/,
        int /*img_h*/,
        const std::uint32_t* /*rgba_pixels*/,
        float /*disp_w*/,
        float /*disp_h*/,
        bool /*border*/) {
        return UiCanvasInput{};
    }
    virtual UiCanvasInput image_ex(
        std::string_view id,
        int img_w,
        int img_h,
        const std::uint32_t* rgba_pixels,
        float disp_w,
        float disp_h,
        const UiImageOptions& opts) {
        return image(id, img_w, img_h, rgba_pixels, disp_w, disp_h, opts.border);
    }
    virtual UiCanvasInput image_source(
        std::string_view /*id*/,
        const UiSourceImageRequest& /*req*/,
        float /*disp_w*/,
        float /*disp_h*/) {
        return UiCanvasInput{};
    }

    // Phase 2 ImPlot series & queries.
    virtual void plot_line_ex(
        std::string_view label,
        const double* xs,
        const double* ys,
        std::size_t count,
        const UiPlotSpec& /*spec*/) {
        plot_line(label, xs, ys, count);
    }
    virtual void plot_scatter(
        std::string_view /*label*/,
        const double* /*xs*/,
        const double* /*ys*/,
        std::size_t /*count*/,
        const UiPlotSpec& /*spec*/) {}
    virtual void plot_scatter3d_source(std::string_view, const UiPlotSourcePoints&, const UiPlot3DOptions&) {}
    virtual void plot_scatter_source(
        std::string_view /*label*/,
        const UiPlotSourcePoints& /*pts*/) {}
    virtual void plot_bars(
        std::string_view /*label*/,
        const double* /*xs*/,
        const double* /*ys*/,
        std::size_t /*count*/,
        const UiPlotSpec& /*spec*/) {}
    virtual void plot_shaded(
        std::string_view /*label*/,
        const double* /*xs*/,
        const double* /*ys1*/,
        const double* /*ys2*/,   // nullptr means shade between ys1 and yref
        double /*yref*/,
        std::size_t /*count*/,
        const UiPlotSpec& /*spec*/) {}
    virtual void plot_inf_lines(
        std::string_view /*label*/,
        const double* /*coords*/,
        std::size_t /*count*/,
        bool /*horizontal*/,
        const UiPlotSpec& /*spec*/) {}
    virtual void plot_heatmap(
        std::string_view /*label*/,
        const double* /*values*/,
        int /*rows*/,
        int /*cols*/,
        const UiHeatmapOptions& /*opts*/) {}
    virtual UiSourceMarkPick plot_heatmap_source(
        std::string_view /*label*/,
        const UiSourceImageRequest& /*req*/,
        const UiHeatmapOptions& /*opts*/) {
        return {};
    }
    virtual bool plot_hovered() { return false; }
    virtual std::pair<double, double> plot_mouse_pos() { return {0.0, 0.0}; }
    virtual std::tuple<bool, double, double> plot_clicked(int /*mouse_button*/) { return {false, 0.0, 0.0}; }
    virtual std::tuple<bool, double, double> plot_double_clicked(int /*mouse_button*/) { return {false, 0.0, 0.0}; }
    virtual std::pair<double, bool> plot_drag_line_x(int /*id*/, double x, const UiPlotDragOptions& /*opts*/) {
        return {x, false};
    }
    virtual std::pair<double, bool> plot_drag_line_y(int /*id*/, double y, const UiPlotDragOptions& /*opts*/) {
        return {y, false};
    }
    virtual std::tuple<double, double, bool> plot_drag_point(
        int /*id*/,
        double x,
        double y,
        const UiPlotDragOptions& /*opts*/) {
        return {x, y, false};
    }
    virtual std::tuple<double, double, double, double, bool> plot_drag_rect(
        int /*id*/,
        double x1,
        double y1,
        double x2,
        double y2,
        const UiPlotDragOptions& /*opts*/) {
        return {x1, y1, x2, y2, false};
    }
    virtual std::pair<float, float> plot_to_pixels(double x, double y) {
        return {static_cast<float>(x), static_cast<float>(y)};
    }
    virtual std::pair<float, float> plot_to_local_pixels(double x, double y) {
        return plot_to_pixels(x, y);
    }
    virtual std::pair<double, double> pixels_to_plot(float px, float py) {
        return {static_cast<double>(px), static_cast<double>(py)};
    }
    virtual std::pair<double, double> local_pixels_to_plot(float lx, float ly) {
        return pixels_to_plot(lx, ly);
    }
    virtual void set_next_plot_suppress_pan(bool /*suppress*/) {}
    virtual void set_next_plot_capture_active(bool /*active*/) {}
    virtual UiPlotLimits plot_limits() { return UiPlotLimits{}; }
    virtual void plot_draw_line(
        float /*x1*/,
        float /*y1*/,
        float /*x2*/,
        float /*y2*/,
        std::uint32_t /*color*/,
        float /*thickness*/) {}
    virtual void plot_draw_rect(
        float /*x*/,
        float /*y*/,
        float /*w*/,
        float /*h*/,
        std::uint32_t /*color*/,
        float /*thickness*/) {}
    virtual void plot_draw_rect_filled(
        float /*x*/,
        float /*y*/,
        float /*w*/,
        float /*h*/,
        std::uint32_t /*color*/) {}
    virtual void plot_draw_circle(
        float /*cx*/,
        float /*cy*/,
        float /*r*/,
        std::uint32_t /*color*/,
        float /*thickness*/) {}
    virtual void plot_draw_circle_filled(
        float /*cx*/,
        float /*cy*/,
        float /*r*/,
        std::uint32_t /*color*/) {}
    virtual void plot_draw_text(
        float /*x*/,
        float /*y*/,
        std::string_view /*text*/,
        std::uint32_t /*color*/,
        bool /*mono*/) {}

    // Phase 2 clipped 2-D canvas & 2-D vector surface.
    virtual UiCanvasInput canvas_begin(std::string_view id, float w, float h) {
        (void)canvas_reserve(id, w, h);
        return canvas_input();
    }
    virtual std::string canvas_finish() { return {}; }
    virtual void canvas_unwind() {}
    virtual std::string canvas_hit() const { return {}; }
    virtual UiCanvasRect canvas_reserve(std::string_view /*id*/, float w, float h) {
        return UiCanvasRect{0.0f, 0.0f, std::max(1.0f, w), std::max(1.0f, h)};
    }
    virtual UiCanvasInput canvas_input() const { return UiCanvasInput{}; }
    virtual UiCanvasLocalPointer canvas_local_pointer() const {
        const UiCanvasInput inp = canvas_input();
        UiCanvasLocalPointer lp;
        lp.hovered = inp.hovered;
        lp.active = inp.active;
        lp.x = inp.x;
        lp.y = inp.y;
        lp.dx = inp.dx;
        lp.dy = inp.dy;
        lp.origin_x = inp.origin_x;
        lp.origin_y = inp.origin_y;
        lp.drag_x = inp.drag_x;
        lp.drag_y = inp.drag_y;
        lp.down = inp.down.left;
        lp.pressed = inp.pressed.left;
        lp.dragging = inp.dragging;
        lp.released = inp.released.left;
        lp.clicked = inp.clicked.left;
        lp.double_clicked = inp.double_clicked.left;
        return lp;
    }

    virtual bool canvas_push_transform(std::string* /*error_out*/) { return true; }
    virtual bool canvas_pop_transform(std::string* /*error_out*/) { return true; }
    virtual void canvas_reset_transform() {}
    virtual bool canvas_translate(float /*dx*/, float /*dy*/, std::string* /*error_out*/) { return true; }
    virtual bool canvas_rotate(float /*radians*/, std::string* /*error_out*/) { return true; }
    virtual bool canvas_scale(float /*sx*/, float /*sy*/, std::string* /*error_out*/) { return true; }
    virtual std::pair<float, float> canvas_to_local(float sx, float sy) const { return {sx, sy}; }
    virtual std::pair<float, float> canvas_to_screen(float lx, float ly) const { return {lx, ly}; }
    virtual std::pair<float, float> canvas_to_surface_pixels(float lx, float ly) const {
        return canvas_to_screen(lx, ly);
    }
    virtual bool escape_pressed() const { return false; }
    virtual UiGesturePointer gesture_pointer() const {
        const UiCanvasInput inp = canvas_input();
        UiGesturePointer ptr;
        ptr.valid = true;
        ptr.hovered = inp.hovered;
        ptr.surface_active = inp.active;
        ptr.local_x = inp.x;
        ptr.local_y = inp.y;
        ptr.screen_x = inp.x;
        ptr.screen_y = inp.y;
        ptr.left_down = inp.down.left;
        ptr.left_pressed = inp.pressed.left;
        ptr.left_released = inp.released.left;
        ptr.escape_pressed = escape_pressed();
        return ptr;
    }
    virtual void suppress_surface_navigation() {}
    virtual void stage_scene_region_gesture(const UiRegionGesture& /*gesture*/) {}
    virtual void set_next_scene_suppress_left_drag(bool /*suppress*/) {}

    virtual void canvas_begin_path() {}
    virtual bool canvas_move_to(float /*x*/, float /*y*/, std::string* /*error_out*/) { return true; }
    virtual bool canvas_line_to(float /*x*/, float /*y*/, std::string* /*error_out*/) { return true; }
    virtual bool canvas_quad_to(float /*cx*/, float /*cy*/, float /*x*/, float /*y*/, std::string* /*error_out*/) {
        return true;
    }
    virtual bool canvas_cubic_to(
        float /*c1x*/,
        float /*c1y*/,
        float /*c2x*/,
        float /*c2y*/,
        float /*x*/,
        float /*y*/,
        std::string* /*error_out*/) {
        return true;
    }
    virtual bool canvas_arc(
        float /*cx*/,
        float /*cy*/,
        float /*r*/,
        float /*a0*/,
        float /*a1*/,
        bool /*ccw*/,
        std::string* /*error_out*/) {
        return true;
    }
    virtual void canvas_close_path() {}
    virtual bool canvas_fill(
        std::uint32_t /*color*/,
        const UiCanvasFillOptions& /*opts*/,
        std::string* /*error_out*/) {
        return true;
    }
    virtual bool canvas_stroke(
        std::uint32_t /*color*/,
        float /*thickness*/,
        const UiCanvasStrokeOptions& /*opts*/,
        std::string* /*error_out*/) {
        return true;
    }

    virtual void canvas_line(float /*x1*/, float /*y1*/, float /*x2*/, float /*y2*/, std::uint32_t /*color*/, float /*thickness*/) {}
    virtual void canvas_rect(float /*x*/, float /*y*/, float /*w*/, float /*h*/, std::uint32_t /*color*/, float /*thickness*/) {}
    virtual void canvas_rect_filled(float /*x*/, float /*y*/, float /*w*/, float /*h*/, std::uint32_t /*color*/) {}
    virtual void canvas_circle(float /*cx*/, float /*cy*/, float /*r*/, std::uint32_t /*color*/, float /*thickness*/) {}
    virtual void canvas_circle_filled(float /*cx*/, float /*cy*/, float /*r*/, std::uint32_t /*color*/) {}
    virtual void canvas_polyline(const std::pair<float, float>* /*pts*/, std::size_t /*count*/, std::uint32_t /*color*/, bool /*closed*/, float /*thickness*/) {}
    virtual void canvas_text(float /*x*/, float /*y*/, std::string_view /*text*/, std::uint32_t /*color*/, bool /*mono*/) {}

    virtual bool canvas_polygon(
        const std::pair<float, float>* /*pts*/,
        std::size_t /*count*/,
        std::uint32_t /*color*/,
        const UiCanvasFillOptions& /*opts*/,
        std::string* /*error_out*/) {
        return true;
    }
    virtual bool canvas_polyline_ex(
        const std::pair<float, float>* pts,
        std::size_t count,
        std::uint32_t color,
        bool closed,
        float thickness,
        const UiCanvasStrokeOptions& /*opts*/,
        bool /*has_opts*/,
        std::string* /*error_out*/) {
        canvas_polyline(pts, count, color, closed, thickness);
        return true;
    }
    virtual bool canvas_line_ex(
        float x1,
        float y1,
        float x2,
        float y2,
        std::uint32_t color,
        float thickness,
        const UiCanvasStrokeOptions& /*opts*/,
        bool /*has_opts*/,
        std::string* /*error_out*/) {
        canvas_line(x1, y1, x2, y2, color, thickness);
        return true;
    }
    virtual bool canvas_bezier_cubic(
        float /*x0*/,
        float /*y0*/,
        float /*c1x*/,
        float /*c1y*/,
        float /*c2x*/,
        float /*c2y*/,
        float /*x3*/,
        float /*y3*/,
        std::uint32_t /*color*/,
        float /*thickness*/,
        const UiCanvasStrokeOptions& /*opts*/,
        std::string* /*error_out*/) {
        return true;
    }
    virtual bool canvas_bezier_quad(
        float /*x0*/,
        float /*y0*/,
        float /*cx*/,
        float /*cy*/,
        float /*x2*/,
        float /*y2*/,
        std::uint32_t /*color*/,
        float /*thickness*/,
        const UiCanvasStrokeOptions& /*opts*/,
        std::string* /*error_out*/) {
        return true;
    }
    virtual bool canvas_rect_ex(
        float x,
        float y,
        float w,
        float h,
        std::uint32_t color,
        float thickness,
        const UiCanvasStrokeOptions& /*opts*/,
        bool /*has_opts*/,
        std::string* /*error_out*/) {
        canvas_rect(x, y, w, h, color, thickness);
        return true;
    }
    virtual bool canvas_rect_filled_ex(
        float x,
        float y,
        float w,
        float h,
        std::uint32_t color,
        const UiCanvasFillOptions& /*opts*/,
        bool /*has_opts*/,
        std::string* /*error_out*/) {
        canvas_rect_filled(x, y, w, h, color);
        return true;
    }
    virtual bool canvas_rounded_rect(
        float /*x*/,
        float /*y*/,
        float /*w*/,
        float /*h*/,
        float /*r*/,
        std::uint32_t /*color*/,
        float /*thickness*/,
        const UiCanvasStrokeOptions& /*opts*/,
        std::string* /*error_out*/) {
        return true;
    }
    virtual bool canvas_rounded_rect_filled(
        float /*x*/,
        float /*y*/,
        float /*w*/,
        float /*h*/,
        float /*r*/,
        std::uint32_t /*color*/,
        const UiCanvasFillOptions& /*opts*/,
        std::string* /*error_out*/) {
        return true;
    }
    virtual bool canvas_circle_ex(
        float cx,
        float cy,
        float r,
        std::uint32_t color,
        float thickness,
        const UiCanvasStrokeOptions& /*opts*/,
        bool /*has_opts*/,
        std::string* /*error_out*/) {
        canvas_circle(cx, cy, r, color, thickness);
        return true;
    }
    virtual bool canvas_circle_filled_ex(
        float cx,
        float cy,
        float r,
        std::uint32_t color,
        const UiCanvasFillOptions& /*opts*/,
        bool /*has_opts*/,
        std::string* /*error_out*/) {
        canvas_circle_filled(cx, cy, r, color);
        return true;
    }
    virtual bool canvas_ellipse(
        float /*cx*/,
        float /*cy*/,
        float /*rx*/,
        float /*ry*/,
        std::uint32_t /*color*/,
        float /*thickness*/,
        const UiCanvasStrokeOptions& /*opts*/,
        std::string* /*error_out*/) {
        return true;
    }
    virtual bool canvas_ellipse_filled(
        float /*cx*/,
        float /*cy*/,
        float /*rx*/,
        float /*ry*/,
        std::uint32_t /*color*/,
        const UiCanvasFillOptions& /*opts*/,
        std::string* /*error_out*/) {
        return true;
    }
    virtual bool canvas_text_ex(
        float x,
        float y,
        std::string_view text,
        std::uint32_t color,
        const UiCanvasTextOptions& opts,
        bool /*has_table_opts*/,
        std::string* /*error_out*/) {
        canvas_text(x, y, text, color, opts.mono);
        return true;
    }
    virtual std::pair<float, float> canvas_text_size(
        std::string_view text,
        const UiCanvasTextOptions& opts) const {
        if (text.empty())
            return {0.0f, 0.0f};
        const float sz = opts.size > 0.0f ? opts.size : (opts.mono ? 13.0f : 15.0f);
        std::size_t lines = 1;
        std::size_t cur = 0;
        std::size_t best = 0;
        for (char ch : text) {
            if (ch == '\n') {
                best = std::max(best, cur);
                cur = 0;
                ++lines;
            } else if (ch != '\r') {
                ++cur;
            }
        }
        best = std::max(best, cur);
        return {static_cast<float>(best) * sz * 0.6f, static_cast<float>(lines) * sz};
    }
    virtual void canvas_image(
        float /*x*/,
        float /*y*/,
        float /*w*/,
        float /*h*/,
        int /*img_w*/,
        int /*img_h*/,
        const std::uint32_t* /*rgba_pixels*/,
        bool /*border*/) {}
    virtual void canvas_image_ex(
        float x,
        float y,
        float w,
        float h,
        int img_w,
        int img_h,
        const std::uint32_t* rgba_pixels,
        const UiImageOptions& opts) {
        canvas_image(x, y, w, h, img_w, img_h, rgba_pixels, opts.border);
    }
    virtual UiSourceMarkPick canvas_image_source(
        float /*x*/,
        float /*y*/,
        float /*w*/,
        float /*h*/,
        const UiSourceImageRequest& /*req*/) {
        return {};
    }
    virtual bool canvas_mark(
        float /*x*/,
        float /*y*/,
        float /*w*/,
        float /*h*/,
        const UiCanvasMarkOptions& /*opts*/,
        std::string* /*error_out*/) {
        return false;
    }

    // Key-space hover/selection observation & same-frame hit reporting.
    virtual void set_key_space_view(const std::map<std::string, UiKeySpaceSnapshot>* /*spaces*/) {}
    virtual bool begin_key_mask_frame() { return true; }
    virtual void finish_key_mask_frame(bool) {}
    virtual std::uint64_t key_mask_readback_bytes() const { return 0; }
    virtual std::shared_ptr<const caliper_pick::MaskSnapshot> key_mask_snapshot(std::string_view) { return {}; }
    virtual UiSourceMarkPick consume_last_mark_pick() { return {}; }

    // Embedded GPU scene viewports.
    virtual bool scene_begin(
        std::string_view /*id*/,
        float /*w*/,
        float /*h*/,
        const UiSceneOpts& /*opts*/) {
        return true;
    }
    virtual void scene_points(std::string_view /*id*/, const UiScenePoints& /*pts*/) {}
    virtual void scene_points_source(std::string_view /*id*/, const UiSceneSourcePoints& /*pts*/) {}
    virtual void scene_lines(std::string_view /*id*/, const UiSceneLines& /*lines*/) {}
    virtual void scene_lines_source(std::string_view /*id*/, const UiSceneSourceLines& /*lines*/) {}
    virtual UiCanvasRect scene_rect() const { return UiCanvasRect{}; }
    virtual UiSceneInput scene_input() const { return UiSceneInput{}; }
    virtual std::pair<float, float> scene_world_to_pixels(double x, double y, double /*z*/) const {
        return {static_cast<float>(x), static_cast<float>(y)};
    }
    virtual std::tuple<double, double, double> scene_pixels_to_world(float px, float py, double z) const {
        return {static_cast<double>(px), static_cast<double>(py), z};
    }
    virtual void scene_draw_line(
        float /*x1*/,
        float /*y1*/,
        float /*x2*/,
        float /*y2*/,
        std::uint32_t /*color*/,
        float /*thickness*/) {}
    virtual void scene_draw_rect(
        float /*x*/,
        float /*y*/,
        float /*w*/,
        float /*h*/,
        std::uint32_t /*color*/,
        float /*thickness*/) {}
    virtual void scene_draw_rect_filled(
        float /*x*/,
        float /*y*/,
        float /*w*/,
        float /*h*/,
        std::uint32_t /*color*/) {}
    virtual void scene_draw_circle(
        float /*cx*/,
        float /*cy*/,
        float /*r*/,
        std::uint32_t /*color*/,
        float /*thickness*/) {}
    virtual void scene_draw_circle_filled(
        float /*cx*/,
        float /*cy*/,
        float /*r*/,
        std::uint32_t /*color*/) {}
    virtual void scene_draw_text(
        float /*x*/,
        float /*y*/,
        std::string_view /*text*/,
        std::uint32_t /*color*/,
        bool /*mono*/) {}
    virtual void scene_pre_render(
        const std::vector<UiStateWrite>& /*state_writes*/,
        const std::optional<UiPickWrite>& /*pick_write*/,
        const std::vector<UiCursorWrite>& /*cursor_writes*/) {}
    virtual void scene_pre_render_ex(
        const std::vector<UiStateWrite>& state_writes,
        const std::vector<UiPickWrite>& pick_writes,
        const std::vector<UiHoverWrite>& /*hover_writes*/,
        const std::vector<UiCursorWrite>& cursor_writes) {
        std::optional<UiPickWrite> last_pick;
        if (!pick_writes.empty())
            last_pick = pick_writes.back();
        scene_pre_render(state_writes, last_pick, cursor_writes);
    }
    virtual UiSceneInput scene_finish() { return UiSceneInput{}; }
    virtual void scene_abort() {}

    // Phase 2 theme tokens and built-in colormaps.
    virtual UiThemeTokens theme_tokens() const { return UiThemeTokens{}; }
    virtual std::uint32_t theme_series_color(std::size_t index_1based) const;
    virtual bool theme_colormap(std::string_view name, double t, std::uint32_t* out_rgba) const;
};

// Returns the 1-based Sternbild categorical series color matching BlueprintColorKey.
std::uint32_t evaluate_ui_series_color(std::size_t index_1based);

// Returns the 256-entry packed RGBA8 lookup table for a built-in colormap name,
// or nullptr when `name` is unknown.
const std::uint32_t* lookup_ui_colormap_lut(std::string_view name);

// Returns the built-in colormap id (0..15) matching caliper_gfx::cmap::builtin_lut,
// or -1 when `name` is unknown.
int lookup_ui_colormap_id(std::string_view name);
// Valid names for runtime diagnostics and the generated UI call card.
const char* ui_colormap_names_text();

// Evaluates any of the 16 built-in colormaps by name at t in [0, 1] without
// requiring Dear ImGui. Returns false when `name` is not one of the 16 names.
bool evaluate_ui_colormap(std::string_view name, double t, std::uint32_t* out_rgba);

// Resolves a zero-Luau-copy raw source slot from UiFrameInput.
bool resolve_ui_raw_source(const UiFrameInput& input, std::string_view slot, UiRawSource* out);
std::size_t ui_raw_dtype_size(UiRawDType dtype);
bool ui_raw_dtype_is_float(UiRawDType dtype);
bool ui_raw_dtype_is_signed(UiRawDType dtype);
double ui_raw_read_scalar(const std::uint8_t* ptr, UiRawDType dtype);
bool parse_ui_source_image_dims(
    const UiRawSource& src,
    bool scalar_only,
    int* out_w,
    int* out_h,
    int* out_channels,
    bool* out_chw,
    std::string* out_err = nullptr,
    std::uint64_t* out_side = nullptr,
    std::uint64_t* out_texels = nullptr);

// Converts a structured UiPickData record to/from JSON fields for UiPickWrite / hover payloads.
nlohmann::json ui_pick_data_to_json(const UiPickData& pick);
UiPickData ui_pick_data_from_json(const nlohmann::json& obj);
void normalize_ui_pick_data(UiPickData& pick, std::string_view fallback_space = "default");

struct UiGuardEntry {
    std::uint64_t used = 0;
    std::uint64_t limit = 0;
    double ratio = 0.0;
};

struct UiFrameResult {
    std::optional<caliper::LoadStage> scan;
    UiDiagnostic error;
    std::vector<UiStateWrite> state_writes;
    std::set<std::string> state_reads;
    std::set<std::string> param_reads;
    std::set<std::string> key_space_reads;
    std::optional<UiPickWrite> pick_write;
    std::vector<UiPickWrite> pick_writes;
    std::optional<UiPickData> hover_pick;
    std::vector<UiHoverWrite> hover_writes;
    std::vector<UiCursorWrite> cursor_writes;
    std::vector<UiAudioAction> audio_actions;
    // Outbound commands queued by cmd.run(name, args?). Empty when input.viewer_only is true.
    std::vector<UiCommandCall> commands;
    std::size_t commands_queued = 0;
    std::size_t cmd_array_values_max_used = 0;
    std::size_t cmd_buffer_bytes_used = 0;
    std::size_t memory_bytes = 0;
    std::size_t peak_memory_bytes = 0;
    std::size_t widgets_drawn = 0;
    std::size_t plot_points_drawn = 0;
    std::size_t canvas_primitives_drawn = 0;
    std::size_t heatmap_cells_drawn = 0;
    std::size_t image_pixels_drawn = 0;
    std::size_t scene_views_drawn = 0;
    std::size_t scene_points_drawn = 0;
    std::size_t tensor_values_max_used = 0;
    std::size_t table_rows_max_used = 0;
    std::size_t resource_elements_max_used = 0;
    double frame_ms = 0.0;
    std::size_t frame_host_bytes = 0;
    bool anim_settled = true;
    bool slow_frame = false;
    std::map<std::string, UiGuardEntry> guard_usage;
    std::vector<std::string> missing_sources;
    std::vector<std::string> empty_sources;
    std::vector<std::string> nan_sources;
    bool ok() const { return error.ok(); }
};

// Returns true when `code` is a runaway guard refusal (memory or per-frame count limit).
bool is_ui_runaway_guard_code(std::string_view code);

class UiVm {
public:
    // Synchronous callers have no Stop control and retain the safepoint guard.
    UiVm();
    // A live owner keeps this latch alive until VM disposal. Stop is terminal.
    explicit UiVm(std::atomic_bool& stop);
    ~UiVm();
    UiVm(const UiVm&) = delete;
    UiVm& operator=(const UiVm&) = delete;

    bool load(std::string_view source, const UiFrameLimits& lim = {}, std::string_view piece = {});
    UiFrameResult frame(const UiFrameInput& input, UiBackend& backend);

    // Runs a full Luau GC cycle and returns current live VM heap bytes.
    std::size_t collect_garbage();
    // Runs a full Luau GC cycle and clears a latched runaway guard fault so the
    // host can retry drawing once. Returns false when the VM is unloaded or
    // faulted on a non-guard error.
    bool collect_garbage_and_recover();

    const UiDiagnostic& diagnostic() const;
    const UiFrameLimits& limits() const;
    bool ready() const;
    std::size_t loaded_source_bytes() const;
    std::size_t current_memory_bytes() const;
    std::size_t peak_memory_bytes() const;
    std::string last_canvas_hit(std::string_view canvas_id) const;
    bool has_active_gesture_capture() const;

    struct Impl;

private:
    void begin_frame(const UiFrameInput& input, UiBackend& backend);
#ifdef __EMSCRIPTEN__
    friend class UiPanelHost;
    void slice_until(double deadline_ms, double late_slice_ms);
    void begin_browser_slice();
    bool suspended() const;
    bool resume_module();
#endif
    std::unique_ptr<Impl> impl_;
};

}  // namespace caliper_ui
