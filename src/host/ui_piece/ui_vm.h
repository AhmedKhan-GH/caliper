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

struct UiStateWrite {
    std::string id;
    nlohmann::json value;
};

struct UiFrameLimits {
    std::size_t max_memory_bytes = limits::kMemoryBytesMax;
    std::uint64_t max_steps = limits::kStepsMax;
    double max_frame_ms = limits::kFrameMsDefault;
    std::size_t max_widgets = limits::kWidgetsMax;
    std::size_t max_plot_points = limits::kPlotPointsMax;
    std::size_t max_commands = limits::kCommandsPerFrameMax;
};

struct UiFrameInput {
    float width = 0.0f;
    float height = 0.0f;
    float dt = 1.0f / 60.0f;
    std::uint64_t frame = 0;
    std::optional<std::int64_t> step;
    bool viewer_only = false;
    nlohmann::json states = nlohmann::json::object();
    std::map<std::string, double> params;
    std::map<std::string, UiSeriesData> series;
};

struct UiPlotOptions {
    float width = -1.0f;
    float height = 180.0f;
    std::string x_label;
    std::string y_label;
};

class UiBackend {
public:
    virtual ~UiBackend() = default;
    virtual void text(std::string_view content, bool muted, bool mono) = 0;
    virtual bool button(std::string_view label, float width, float height) = 0;
    virtual std::pair<double, bool> slider(std::string_view label, double value, double min_v, double max_v) = 0;
    virtual std::pair<bool, bool> checkbox(std::string_view label, bool value) = 0;
    virtual bool plot_begin(std::string_view title, const UiPlotOptions& opts) = 0;
    virtual void plot_line(std::string_view label, const double* xs, const double* ys, std::size_t count) = 0;
    virtual void plot_finish() = 0;
};

struct UiFrameResult {
    UiDiagnostic error;
    std::vector<UiStateWrite> state_writes;
    std::uint64_t steps_used = 0;
    std::size_t memory_bytes = 0;
    std::size_t peak_memory_bytes = 0;
    std::size_t widgets_drawn = 0;
    std::size_t plot_points_drawn = 0;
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

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace caliper_ui
