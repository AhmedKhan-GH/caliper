#pragma once
// node_editor_live.h: read-only live instrument telemetry snapshot for the M19
// Node Editor, collected solely through public caliper_builder::Session APIs
// (design/node-editor.md).
#include <caliper_builder/blueprint/blueprint.h>
#include <caliper_builder/session/history.h>

#include <nlohmann/json.hpp>

#include <cstddef>
#include <cstdint>
#include <map>
#include <optional>
#include <string>
#include <vector>

namespace caliper_builder {
class Session;
}

namespace caliper_host {

struct LiveCatalogInfo {
    std::string id;                       // e.g. "live:probe.class_separation.logits"
    std::string kind;                     // "live", "table", "tensor", "feed", "metric", "run"
    bool present = false;                 // entry currently exists in Catalog
    bool active = false;                  // live stream active right now
    std::string dtype;                    // e.g. "f32"
    std::vector<std::int64_t> shape;      // e.g. {512, 10}
    std::optional<std::uint64_t> rows;    // tabular row count when known
    std::size_t columns = 0;              // tabular column count
    std::optional<double> rate_hz;        // publish rate in Hz when known
    std::optional<std::uint64_t> bytes;   // byte footprint when known
    std::vector<std::string> warnings;    // catalog warnings on this entry
};

struct LiveCursorInfo {
    std::int64_t step = 0;
    std::int64_t first = 0;
    std::int64_t latest = 0;
    bool live = true;
    bool playing = false;
    bool has_steps = false;               // true when StepHistory holds at least one kept step
    std::size_t kept_step_count = 0;
};

struct LiveSourceHistoryInfo {
    std::string id;                       // blueprint source id
    std::int64_t first = 0;
    std::int64_t last = 0;
    std::int64_t steps = 0;
    std::int64_t requested = 0;
    std::uint64_t bytes = 0;
    std::string note;                     // non-empty if shortened by history budget
};

struct LiveProgramInfo {
    std::string id;                       // program id OR "operator.<source>.0"
    std::string kind;                     // "geometry", "pixels", "tensor", "operator", "piece"
    std::string host;                     // "script", "viewer", "none"
    std::string state;                    // "waiting", "review", "compiled", "running", "ready", "refused", "stopped", "failed"
    std::string draw_state;               // piece draw half state when reported
    std::optional<double> frame_ms;       // draw frame_ms or script last_pass_ms
    std::optional<double> passes_per_s;   // script pass rate in Hz
    std::optional<std::uint32_t> every;   // step cadence N
    std::optional<std::int64_t> last_step;
    std::uint64_t runs = 0;
    std::vector<std::string> warnings;    // e.g. "program.over_budget: ..."
    std::string error;                    // diagnostic text when failed/refused/stopped

    bool has_warning() const { return !warnings.empty(); }
    bool has_error() const {
        return !error.empty() || state == "failed" || state == "refused" || state == "stopped" ||
               draw_state == "failed" || draw_state == "refused" || draw_state == "stopped";
    }
    bool is_running() const {
        return !has_error() && (state == "running" || state == "compiled" || state == "ready" ||
                                draw_state == "running" || draw_state == "compiled" || draw_state == "ready");
    }
    std::string effective_state() const;
};

struct NodeEditorLiveSnapshot {
    bool attached = false;                                        // true when captured from a live Session
    bool run_attached = false;                                    // true when Session::run_control() has an attached script
    std::string run_state;                                        // "running", "paused", "pausing", "stepping", "finished", "none"
    LiveCursorInfo cursor;
    std::map<std::string, LiveCatalogInfo> catalog;               // catalog_id -> live metadata
    std::map<std::string, LiveSourceHistoryInfo> source_history;  // blueprint source id -> kept step summary
    std::map<std::string, nlohmann::json> state_values;           // state id -> ValueStore runtime value
    std::map<std::string, nlohmann::json> control_values;         // control id -> ValueStore runtime control value
    std::map<std::string, LiveProgramInfo> programs;              // program id or "operator.<src>.0" -> status

    std::size_t active_stream_count() const;
    bool has_live_activity() const;
};

struct NodeEditorLiveCatalogCache {
    bool valid = false;
    std::uint64_t catalog_revision = 0;
    std::uint64_t document_id = 0;
    std::string blueprint_text;
    std::map<std::string, std::optional<LiveCatalogInfo>> described;

    void clear() {
        valid = false;
        catalog_revision = 0;
        document_id = 0;
        blueprint_text.clear();
        described.clear();
    }
};

// Collects a live telemetry snapshot solely through public caliper_builder::Session APIs.
// When `catalog_cache` is non-null, non-live catalog.describe() lookups are cached until
// catalog.revision() or the open blueprint changes.
NodeEditorLiveSnapshot capture_node_editor_live_snapshot(
    caliper_builder::Session& session, NodeEditorLiveCatalogCache* catalog_cache = nullptr);

// Safe exact integer bounds matching ValueStore ([-2^53 + 1, 2^53 - 1]).
constexpr std::int64_t kLiveSafeIntMin = -9007199254740991LL;
constexpr std::int64_t kLiveSafeIntMax = 9007199254740991LL;

struct LiveNumericStepInfo {
    bool valid = false;
    bool can_dec = false;
    bool can_inc = false;
    double step = 1.0;
    std::optional<std::int64_t> int_min;
    std::optional<std::int64_t> int_max;
};

// Pure formatting and numeric step helpers shared by node_editor_draw and unit tests.
std::string format_live_bytes(std::uint64_t bytes);
std::string format_live_catalog_badge(const LiveCatalogInfo& info);
std::string format_live_catalog_tooltip(const LiveCatalogInfo& info);
std::string format_live_cursor_badge(const LiveCursorInfo& cursor, std::size_t active_streams);
std::string format_live_state_value(const nlohmann::json& value);
std::string format_live_program_badge(const LiveProgramInfo& info);
std::string format_live_program_tooltip(const LiveProgramInfo& info);
double compute_live_number_step(std::optional<double> min_val, std::optional<double> max_val,
                                std::optional<double> explicit_step = std::nullopt);
LiveNumericStepInfo inspect_live_numeric_step(bool is_int, const nlohmann::json& cur_val,
                                              std::optional<double> min_val, std::optional<double> max_val,
                                              std::optional<double> explicit_step = std::nullopt);
std::optional<nlohmann::json> step_live_numeric_value(bool is_int, const nlohmann::json& cur_val,
                                                      std::optional<double> min_val, std::optional<double> max_val,
                                                      std::optional<double> explicit_step, int delta_sign);

}  // namespace caliper_host
