#pragma once

#include "ui_piece/ui_limits.h"

#include <nlohmann/json.hpp>

#include <array>
#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <optional>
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

struct UiCheckResult {
    UiDiagnostic diagnostic;
    std::string bytecode;

    bool ok() const { return diagnostic.ok(); }
};

// Runs strict in-memory Luau static type checking against the built-in Caliper
// UI declarations (rejecting --!nocheck, --!nonstrict, require, and type
// function), then compiles to Luau bytecode on success. Thread-safe.
UiCheckResult check_and_compile_ui_piece(
    std::string_view source,
    double timeout_ms = limits::kTypeCheckMsMax);

struct UiSeriesData {
    std::vector<double> x;
    std::vector<double> y;
};

struct UiTensorData {
    std::vector<std::int64_t> shape;
    std::string dtype;
    std::vector<double> values;
    bool truncated = false;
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
};

struct UiStateWrite {
    std::string id;
    nlohmann::json value;
};

struct UiPickWrite {
    bool clear = false;
    nlohmann::json fields = nlohmann::json::object();
};

struct UiCommandCall {
    std::string name;
    nlohmann::json args = nlohmann::json::object();
};

struct UiFrameLimits {
    std::size_t max_memory_bytes = limits::kMemoryBytesMax;
    std::uint64_t max_steps = limits::kStepsMax;
    double max_frame_ms = limits::kFrameMsDefault;
    std::size_t max_widgets = limits::kWidgetsMax;
    std::size_t max_plot_points = limits::kPlotPointsMax;
    std::size_t max_commands = limits::kCommandsPerFrameMax;
    std::size_t max_canvas_primitives = limits::kCanvasPrimitivesMax;
};

struct UiFrameInput {
    std::string panel_id;
    float width = 0.0f;
    float height = 0.0f;
    float dt = 1.0f / 60.0f;
    std::uint64_t frame = 0;
    std::optional<std::int64_t> step;
    bool viewer_only = false;
    nlohmann::json states = nlohmann::json::object();
    std::map<std::string, double> params;
    std::map<std::string, UiSeriesData> series;
    std::map<std::string, UiTensorData> tensors;
    std::map<std::string, UiTableData> tables;
    std::map<std::string, UiResourceData> resources;
    nlohmann::json selections = nlohmann::json::object();
    nlohmann::json hovered = nullptr;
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
    float width = 0.0f;
    float height = 0.0f;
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
};

struct UiPlotSpec {
    std::optional<std::uint32_t> color;
    std::optional<float> line_weight;
    std::optional<std::uint32_t> fill_color;
    std::optional<float> fill_alpha;
    std::string marker;             // "", "none", "circle", "square", "diamond", "up", "down", "left", "right", "cross", "plus", "asterisk"
    std::optional<float> marker_size;
    double bar_size = 0.67;
    bool horizontal = false;
};

struct UiCanvasRect {
    float x = 0.0f;
    float y = 0.0f;
    float w = 0.0f;
    float h = 0.0f;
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

    // Phase 2 layout helpers.
    virtual void row_begin() {}
    virtual void row_end() {}
    virtual void same_line(float /*offset*/, float /*spacing*/) {}
    virtual void column_begin() {}
    virtual void column_end() {}
    virtual void group_begin() {}
    virtual void group_end() {}
    virtual void separator() {}
    virtual void spacing() {}
    virtual void dummy(float /*w*/, float /*h*/) {}
    virtual void indent_begin(float /*w*/) {}
    virtual void indent_end(float /*w*/) {}
    virtual bool scroll_begin(std::string_view /*id*/, float /*w*/, float /*h*/) { return true; }
    virtual void scroll_end() {}
    virtual bool begin_table(std::string_view /*id*/, int /*cols*/, const UiTableOptions& /*opts*/) { return true; }
    virtual void table_setup_column(std::string_view /*label*/, float /*width*/) {}
    virtual void table_headers_row() {}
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
    virtual bool plot_hovered() { return false; }
    virtual std::pair<double, double> plot_mouse_pos() { return {0.0, 0.0}; }

    // Phase 2 clipped 2-D canvas.
    virtual UiCanvasRect canvas_reserve(std::string_view /*id*/, float w, float h) {
        return UiCanvasRect{0.0f, 0.0f, std::max(1.0f, w), std::max(1.0f, h)};
    }
    virtual void canvas_line(float /*x1*/, float /*y1*/, float /*x2*/, float /*y2*/, std::uint32_t /*color*/, float /*thickness*/) {}
    virtual void canvas_rect(float /*x*/, float /*y*/, float /*w*/, float /*h*/, std::uint32_t /*color*/, float /*thickness*/) {}
    virtual void canvas_rect_filled(float /*x*/, float /*y*/, float /*w*/, float /*h*/, std::uint32_t /*color*/) {}
    virtual void canvas_circle(float /*cx*/, float /*cy*/, float /*r*/, std::uint32_t /*color*/, float /*thickness*/) {}
    virtual void canvas_circle_filled(float /*cx*/, float /*cy*/, float /*r*/, std::uint32_t /*color*/) {}
    virtual void canvas_polyline(const std::pair<float, float>* /*pts*/, std::size_t /*count*/, std::uint32_t /*color*/, bool /*closed*/, float /*thickness*/) {}
    virtual void canvas_text(float /*x*/, float /*y*/, std::string_view /*text*/, std::uint32_t /*color*/, bool /*mono*/) {}

    // Phase 2 theme tokens and built-in colormaps.
    virtual UiThemeTokens theme_tokens() const { return UiThemeTokens{}; }
    virtual bool theme_colormap(std::string_view name, double t, std::uint32_t* out_rgba) const;
};

// Evaluates any of the 16 built-in colormaps by name at t in [0, 1] without
// requiring Dear ImGui. Returns false when `name` is not one of the 16 names.
bool evaluate_ui_colormap(std::string_view name, double t, std::uint32_t* out_rgba);

struct UiFrameResult {
    UiDiagnostic error;
    std::vector<UiStateWrite> state_writes;
    std::optional<UiPickWrite> pick_write;
    // Outbound commands queued by cmd.run(name, args?). Empty when input.viewer_only is true.
    std::vector<UiCommandCall> commands;
    std::size_t commands_queued = 0;
    std::uint64_t steps_used = 0;
    std::size_t memory_bytes = 0;
    std::size_t peak_memory_bytes = 0;
    std::size_t widgets_drawn = 0;
    std::size_t plot_points_drawn = 0;
    std::size_t canvas_primitives_drawn = 0;
    bool ok() const { return error.ok(); }
};

class UiVm {
public:
    UiVm();
    ~UiVm();
    UiVm(const UiVm&) = delete;
    UiVm& operator=(const UiVm&) = delete;

    bool load(std::string_view source, const UiFrameLimits& lim = {});
    UiFrameResult frame(const UiFrameInput& input, UiBackend& backend);

    const UiDiagnostic& diagnostic() const;
    bool ready() const;
    std::size_t current_memory_bytes() const;
    std::size_t peak_memory_bytes() const;

    struct Impl;

private:
    std::unique_ptr<Impl> impl_;
};

}  // namespace caliper_ui
