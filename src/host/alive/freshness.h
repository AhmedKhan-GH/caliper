#pragma once

#include "alive/view_header_format.h"

#include <cstddef>
#include <cstdint>
#include <deque>
#include <functional>
#include <map>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace caliper_alive {

inline constexpr std::int64_t kStampAbsent = INT64_MIN;

// VictoriaMetrics automatic per-series interval estimation and staleness gap rule
// (VictoriaMetrics/VictoriaMetrics, app/vmselect/promql/rollup.go getScrapeInterval
// and Key Concepts "Gap filling"):
//   - Estimate interval from the 0.6 quantile of up to the last 20 positive step deltas,
//     falling back to defaultInterval (declared_every) when fewer than 2 timestamps exist.
//   - Mark a periodic series behind only when the gap exceeds 2 * expected_cadence.
inline constexpr std::size_t kVictoriaMetricsIntervalWindow = 20;
inline constexpr double kVictoriaMetricsIntervalQuantile = 0.6;
inline constexpr std::int64_t kVictoriaMetricsStalenessMultiplier = 2;

enum class SourceUpdateKind {
    periodic,
    on_demand,
};

struct SourceRhythm {
    SourceUpdateKind kind = SourceUpdateKind::periodic;
    std::int64_t declared_every = 1;
    bool request_pending = false;
    std::int64_t request_step = kStampAbsent;
};

struct ViewStamp {
    std::int64_t step = kStampAbsent;
    std::int64_t wall_ns = kStampAbsent;

    bool has_step() const { return step != kStampAbsent; }
    bool has_wall() const { return wall_ns != kStampAbsent; }
};

struct FreshnessRunContext {
    bool run_running = false;
    bool run_paused = false;
    std::optional<std::int64_t> run_step;
    // The control counter before reconciliation with retained display steps.
    std::optional<std::int64_t> checkpoint_step = std::nullopt;
};

struct ViewFreshness {
    bool has_data = false;
    bool is_behind = false;
    std::int64_t step = kStampAbsent;
    std::int64_t wall_ns = kStampAbsent;
    std::int64_t age_seconds = 0;
    std::int64_t expected_cadence = 1;
    std::string step_text;
    std::string age_text;
    std::string header_text;
};

std::optional<std::int64_t> parse_utc_iso8601_ns(std::string_view utc_text);

std::int64_t estimate_step_interval(const std::vector<std::int64_t>& sorted_steps,
                                    std::int64_t default_interval = 1);

class FreshnessTracker {
public:
    void observe_stamp(std::string_view view_id,
                       ViewStamp stamp,
                       std::int64_t viewer_wall_ns,
                       std::uint64_t updates_delta = 1);
    void observe_step_history(std::string_view view_id,
                              const std::vector<std::int64_t>& steps);
    void observe_utc(std::string_view view_id,
                     std::int64_t step,
                     std::string_view updated_at_utc,
                     std::int64_t viewer_wall_ns);
    void set_source_rhythm(std::string_view view_id, const SourceRhythm& rhythm);
    void bind_panel_sources(std::string_view panel_id,
                            const std::vector<std::string>& source_ids);
    void observe_panel_sources(std::string_view panel_id,
                               const std::vector<ViewStamp>& bound_stamps,
                               std::int64_t viewer_wall_ns);

    void set_run_paused(bool paused, std::int64_t viewer_wall_ns);
    bool is_run_paused() const { return paused_; }

    ViewFreshness evaluate(std::string_view view_id,
                           std::int64_t viewer_wall_ns,
                           const FreshnessRunContext& run = {}) const;
    std::string format_age(std::string_view view_id,
                           std::int64_t viewer_wall_ns,
                           const FreshnessRunContext& run = {}) const;

    void erase(std::string_view view_id);
    void clear();

private:
    struct Record {
        bool has_data = false;
        ViewStamp stamp;
        std::int64_t positive_skew_ns = 0;
        std::int64_t paused_shift_ns = 0;
        SourceRhythm rhythm;
        std::deque<std::int64_t> recent_steps;
        std::int64_t empirical_every = 0;
    };

    ViewFreshness evaluate_record(const Record& rec,
                                  std::int64_t viewer_wall_ns,
                                  const FreshnessRunContext& run) const;

    std::map<std::string, Record, std::less<>> records_;
    std::map<std::string, std::vector<std::string>, std::less<>> panel_bindings_;
    bool paused_ = false;
    bool has_paused_at_ = false;
    std::int64_t paused_at_ns_ = kStampAbsent;
};

}  // namespace caliper_alive
