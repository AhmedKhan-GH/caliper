#include "alive/freshness.h"

#include <caliper/live_net.h>

#include <algorithm>
#include <cctype>
#include <cstring>
#include <limits>

namespace caliper_alive {

static_assert(kStampAbsent == CALIPER_NET_STAMP_ABSENT,
              "kStampAbsent must match the wire absent stamp sentinel");

namespace {

constexpr const char* kDotSep = " \xC2\xB7 ";
constexpr std::int64_t kNsPerSec = 1'000'000'000LL;
constexpr std::int64_t kSecondsPerDay = 86'400LL;
constexpr std::size_t kMaxRecentSteps = kVictoriaMetricsIntervalWindow + 1;

bool parse_uint_digits(std::string_view text, std::size_t pos, std::size_t count, int* out) {
    if (pos + count > text.size()) return false;
    int value = 0;
    for (std::size_t i = 0; i < count; ++i) {
        const unsigned char c = static_cast<unsigned char>(text[pos + i]);
        if (c < '0' || c > '9') return false;
        value = value * 10 + static_cast<int>(c - '0');
    }
    *out = value;
    return true;
}

bool is_leap_year(int year) {
    return (year % 4 == 0) && (year % 100 != 0 || year % 400 == 0);
}

int days_in_month(int year, int month) {
    static constexpr int kDays[12] = {31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31};
    if (month < 1 || month > 12) return 0;
    if (month == 2 && is_leap_year(year)) return 29;
    return kDays[month - 1];
}

// Howard Hinnant's civil-to-days algorithm (UTC, proleptic Gregorian, 1970-01-01 -> 0).
std::int64_t days_from_civil(std::int64_t y, unsigned m, unsigned d) noexcept {
    y -= static_cast<std::int64_t>(m <= 2);
    const std::int64_t era = (y >= 0 ? y : y - 399) / 400;
    const unsigned yoe = static_cast<unsigned>(y - era * 400);
    const unsigned doy = (153u * (m + (m > 2 ? static_cast<unsigned>(-3) : 9u)) + 2u) / 5u + d - 1u;
    const unsigned doe = yoe * 365u + yoe / 4u - yoe / 100u + doy;
    return era * 146097LL + static_cast<std::int64_t>(doe) - 719468LL;
}

std::int64_t safe_nonneg_diff(std::int64_t a, std::int64_t b) {
    if (a <= b) return 0;
    if (b < 0 && a > std::numeric_limits<std::int64_t>::max() + b) {
        return std::numeric_limits<std::int64_t>::max();
    }
    return a - b;
}

std::int64_t safe_add_nonneg(std::int64_t base, std::int64_t delta) {
    if (delta <= 0) return base;
    if (base > std::numeric_limits<std::int64_t>::max() - delta) {
        return std::numeric_limits<std::int64_t>::max();
    }
    return base + delta;
}

std::int64_t safe_sub_nonneg(std::int64_t base, std::int64_t delta) {
    if (delta <= 0) return base;
    if (base < std::numeric_limits<std::int64_t>::min() + delta) {
        return std::numeric_limits<std::int64_t>::min();
    }
    return base - delta;
}

bool is_older_stamp(const ViewStamp& candidate, const ViewStamp& current) {
    if (candidate.has_step() && current.has_step()) {
        if (candidate.step != current.step) {
            return candidate.step < current.step;
        }
        if (candidate.has_wall() && current.has_wall()) {
            return candidate.wall_ns < current.wall_ns;
        }
        return candidate.has_wall() && !current.has_wall();
    }
    if (candidate.has_wall() && current.has_wall()) {
        if (candidate.wall_ns != current.wall_ns) {
            return candidate.wall_ns < current.wall_ns;
        }
        return candidate.has_step() && !current.has_step();
    }
    return candidate.has_step() && !current.has_step();
}

bool is_newer_stamp(const ViewStamp& candidate, const ViewStamp& current) {
    if (candidate.has_step() && current.has_step()) {
        if (candidate.step != current.step) {
            return candidate.step > current.step;
        }
        if (candidate.has_wall() && current.has_wall()) {
            return candidate.wall_ns > current.wall_ns;
        }
        return candidate.has_wall() && !current.has_wall();
    }
    if (candidate.has_step() && !current.has_step()) {
        return true;
    }
    if (!candidate.has_step() && current.has_step()) {
        return false;
    }
    if (candidate.has_wall() && current.has_wall()) {
        return candidate.wall_ns > current.wall_ns;
    }
    return candidate.has_wall() && !current.has_wall();
}

void append_step_sample(std::deque<std::int64_t>& recent, std::int64_t step) {
    if (step == kStampAbsent) return;
    if (!recent.empty() && step < recent.back()) {
        recent.clear();
    }
    if (recent.empty() || step > recent.back()) {
        recent.push_back(step);
        while (recent.size() > kMaxRecentSteps) {
            recent.pop_front();
        }
    }
}

void record_step_observation(std::deque<std::int64_t>& recent,
                             std::int64_t prev_step,
                             std::int64_t new_step,
                             std::uint64_t updates_delta) {
    if (new_step == kStampAbsent) return;
    if (prev_step != kStampAbsent && new_step > prev_step && updates_delta > 1) {
        const std::uint64_t u_span =
            static_cast<std::uint64_t>(new_step) - static_cast<std::uint64_t>(prev_step);
        const std::uint64_t total_sub = std::min<std::uint64_t>(updates_delta, u_span);
        if (total_sub > 1) {
            const std::size_t emit_intervals =
                static_cast<std::size_t>(std::min<std::uint64_t>(total_sub, kVictoriaMetricsIntervalWindow));
            const std::uint64_t q = u_span / total_sub;
            const std::uint64_t r = u_span % total_sub;
            std::int64_t tail_points[kMaxRecentSteps];
            tail_points[emit_intervals] = new_step;
            std::uint64_t u_cur = static_cast<std::uint64_t>(new_step);
            std::uint64_t rem_acc = 0;
            for (std::size_t j = emit_intervals; j > 0; --j) {
                std::uint64_t step_back = q;
                if (r > 0) {
                    if (rem_acc >= total_sub - r) {
                        rem_acc -= (total_sub - r);
                        ++step_back;
                    } else {
                        rem_acc += r;
                    }
                }
                u_cur -= step_back;
                std::int64_t pt = 0;
                std::memcpy(&pt, &u_cur, sizeof(pt));
                tail_points[j - 1] = pt;
            }
            const bool monotonic_advance = recent.empty() || new_step >= recent.back();
            for (std::size_t j = 0; j <= emit_intervals; ++j) {
                if (monotonic_advance && !recent.empty() && tail_points[j] <= recent.back()) {
                    continue;
                }
                append_step_sample(recent, tail_points[j]);
            }
            return;
        }
    }
    append_step_sample(recent, new_step);
}

std::int64_t compute_empirical_interval_from_deque(const std::deque<std::int64_t>& recent) {
    if (recent.size() < 2) return 0;
    std::int64_t deltas[kVictoriaMetricsIntervalWindow];
    std::size_t count = 0;
    std::int64_t prev = kStampAbsent;
    for (std::int64_t s : recent) {
        if (s == kStampAbsent) continue;
        if (prev != kStampAbsent && s > prev && count < kVictoriaMetricsIntervalWindow) {
            deltas[count++] = safe_nonneg_diff(s, prev);
        }
        if (prev == kStampAbsent || s > prev) {
            prev = s;
        }
    }
    if (count == 0) return 0;
    std::sort(deltas, deltas + count);
    const std::size_t idx = std::min(
        count - 1,
        static_cast<std::size_t>(static_cast<double>(count) * kVictoriaMetricsIntervalQuantile));
    return std::max<std::int64_t>(1, deltas[idx]);
}

}  // namespace

std::optional<std::int64_t> parse_utc_iso8601_ns(std::string_view utc_text) {
    std::size_t start = 0;
    std::size_t end = utc_text.size();
    while (start < end && std::isspace(static_cast<unsigned char>(utc_text[start]))) ++start;
    while (end > start && std::isspace(static_cast<unsigned char>(utc_text[end - 1]))) --end;
    const std::string_view s = utc_text.substr(start, end - start);

    // Minimum valid form: YYYY-MM-DDTHH:MM:SSZ (20 chars).
    if (s.size() < 20) return std::nullopt;
    if (s[4] != '-' || s[7] != '-' || (s[10] != 'T' && s[10] != 't') || s[13] != ':' || s[16] != ':') {
        return std::nullopt;
    }

    int year = 0;
    int month = 0;
    int day = 0;
    int hour = 0;
    int minute = 0;
    int second = 0;
    if (!parse_uint_digits(s, 0, 4, &year) ||
        !parse_uint_digits(s, 5, 2, &month) ||
        !parse_uint_digits(s, 8, 2, &day) ||
        !parse_uint_digits(s, 11, 2, &hour) ||
        !parse_uint_digits(s, 14, 2, &minute) ||
        !parse_uint_digits(s, 17, 2, &second)) {
        return std::nullopt;
    }

    // Limit to years representable in signed 64-bit Unix nanoseconds (~1678..2261).
    if (year < 1678 || year > 2261) return std::nullopt;
    if (month < 1 || month > 12) return std::nullopt;
    if (day < 1 || day > days_in_month(year, month)) return std::nullopt;
    if (hour < 0 || hour > 23 || minute < 0 || minute > 59 || second < 0 || second > 59) {
        return std::nullopt;
    }

    std::size_t pos = 19;
    std::int64_t frac_ns = 0;
    if (pos < s.size() && s[pos] == '.') {
        ++pos;
        const std::size_t frac_start = pos;
        std::size_t digits = 0;
        while (pos < s.size() && s[pos] >= '0' && s[pos] <= '9') {
            if (digits < 9) {
                frac_ns = frac_ns * 10 + static_cast<std::int64_t>(s[pos] - '0');
            }
            ++digits;
            ++pos;
        }
        if (pos == frac_start) return std::nullopt;
        while (digits < 9) {
            frac_ns *= 10;
            ++digits;
        }
    }

    std::int64_t tz_offset_sec = 0;
    if (pos >= s.size()) return std::nullopt;
    if (s[pos] == 'Z' || s[pos] == 'z') {
        ++pos;
    } else if (s[pos] == '+' || s[pos] == '-') {
        const std::int64_t sign = (s[pos] == '+') ? 1LL : -1LL;
        ++pos;
        int off_h = 0;
        int off_m = 0;
        if (pos + 5 != s.size() || s[pos + 2] != ':') return std::nullopt;
        if (!parse_uint_digits(s, pos, 2, &off_h) || !parse_uint_digits(s, pos + 3, 2, &off_m)) {
            return std::nullopt;
        }
        if (off_h > 23 || off_m > 59) return std::nullopt;
        tz_offset_sec = sign * (static_cast<std::int64_t>(off_h) * 3600LL + static_cast<std::int64_t>(off_m) * 60LL);
        pos += 5;
    } else {
        return std::nullopt;
    }

    if (pos != s.size()) return std::nullopt;

    const std::int64_t days = days_from_civil(year, static_cast<unsigned>(month), static_cast<unsigned>(day));
    const std::int64_t unix_sec =
        days * kSecondsPerDay +
        static_cast<std::int64_t>(hour) * 3600LL +
        static_cast<std::int64_t>(minute) * 60LL +
        static_cast<std::int64_t>(second) -
        tz_offset_sec;

    constexpr std::int64_t kMaxSec = (std::numeric_limits<std::int64_t>::max() - (kNsPerSec - 1)) / kNsPerSec;
    constexpr std::int64_t kMinSec = (std::numeric_limits<std::int64_t>::min() + kNsPerSec) / kNsPerSec;
    if (unix_sec > kMaxSec || unix_sec < kMinSec) return std::nullopt;

    const std::int64_t total_ns = unix_sec * kNsPerSec + frac_ns;
    if (total_ns == kStampAbsent) return std::nullopt;
    return total_ns;
}

std::int64_t estimate_step_interval(const std::vector<std::int64_t>& sorted_steps,
                                    std::int64_t default_interval) {
    const std::int64_t fallback = std::max<std::int64_t>(1, default_interval);
    std::vector<std::int64_t> deltas;
    deltas.reserve(sorted_steps.size());
    std::int64_t prev = kStampAbsent;
    for (std::int64_t s : sorted_steps) {
        if (s == kStampAbsent) continue;
        if (prev != kStampAbsent && s > prev) {
            deltas.push_back(safe_nonneg_diff(s, prev));
        }
        if (prev == kStampAbsent || s > prev) {
            prev = s;
        }
    }
    if (deltas.empty()) {
        return fallback;
    }
    if (deltas.size() > kVictoriaMetricsIntervalWindow) {
        deltas.erase(deltas.begin(),
                     deltas.begin() + static_cast<std::ptrdiff_t>(deltas.size() - kVictoriaMetricsIntervalWindow));
    }
    std::sort(deltas.begin(), deltas.end());
    const std::size_t idx = std::min(
        deltas.size() - 1,
        static_cast<std::size_t>(static_cast<double>(deltas.size()) * kVictoriaMetricsIntervalQuantile));
    return std::max<std::int64_t>(1, deltas[idx]);
}

void FreshnessTracker::observe_stamp(std::string_view view_id,
                                     ViewStamp stamp,
                                     std::int64_t viewer_wall_ns,
                                     std::uint64_t updates_delta) {
    if (view_id.empty() || (!stamp.has_wall() && !stamp.has_step())) return;

    auto it = records_.find(view_id);
    if (it == records_.end()) {
        Record rec;
        rec.has_data = true;
        rec.stamp = stamp;
        if (stamp.has_wall() && viewer_wall_ns != kStampAbsent && stamp.wall_ns > viewer_wall_ns) {
            rec.positive_skew_ns = safe_nonneg_diff(stamp.wall_ns, viewer_wall_ns);
        }
        rec.paused_shift_ns = 0;
        append_step_sample(rec.recent_steps, stamp.step);
        rec.empirical_every = compute_empirical_interval_from_deque(rec.recent_steps);
        records_.emplace(std::string(view_id), std::move(rec));
        return;
    }

    Record& rec = it->second;
    const std::int64_t prev_step = rec.has_data ? rec.stamp.step : kStampAbsent;
    const bool is_new_stamp =
        !rec.has_data || rec.stamp.step != stamp.step || rec.stamp.wall_ns != stamp.wall_ns;
    if (is_new_stamp) {
        rec.has_data = true;
        rec.stamp = stamp;
        if (stamp.has_wall() && viewer_wall_ns != kStampAbsent && stamp.wall_ns > viewer_wall_ns) {
            rec.positive_skew_ns = safe_nonneg_diff(stamp.wall_ns, viewer_wall_ns);
        } else {
            rec.positive_skew_ns = 0;
        }
        rec.paused_shift_ns = 0;
        record_step_observation(rec.recent_steps, prev_step, stamp.step, updates_delta);
        rec.empirical_every = compute_empirical_interval_from_deque(rec.recent_steps);
    }
}

void FreshnessTracker::observe_step_history(std::string_view view_id,
                                            const std::vector<std::int64_t>& steps) {
    if (view_id.empty() || steps.empty()) return;

    std::vector<std::int64_t> increasing;
    increasing.reserve(steps.size());
    for (std::int64_t s : steps) {
        if (s == kStampAbsent) continue;
        if (!increasing.empty() && s < increasing.back()) {
            increasing.clear();
        }
        if (increasing.empty() || s > increasing.back()) {
            increasing.push_back(s);
        }
    }
    if (increasing.empty()) return;

    Record& rec = records_[std::string(view_id)];
    if (increasing.size() >= 2) {
        rec.recent_steps.clear();
        const std::size_t first_idx =
            increasing.size() > kMaxRecentSteps ? (increasing.size() - kMaxRecentSteps) : 0;
        for (std::size_t i = first_idx; i < increasing.size(); ++i) {
            rec.recent_steps.push_back(increasing[i]);
        }
        if (rec.has_data && rec.stamp.has_step() &&
            (rec.recent_steps.empty() || rec.stamp.step > rec.recent_steps.back())) {
            append_step_sample(rec.recent_steps, rec.stamp.step);
        }
    } else {
        append_step_sample(rec.recent_steps, increasing.front());
    }
    rec.empirical_every = compute_empirical_interval_from_deque(rec.recent_steps);
}

void FreshnessTracker::observe_utc(std::string_view view_id,
                                   std::int64_t step,
                                   std::string_view updated_at_utc,
                                   std::int64_t viewer_wall_ns) {
    const std::optional<std::int64_t> wall_ns = parse_utc_iso8601_ns(updated_at_utc);
    if (!wall_ns) return;
    observe_stamp(view_id, ViewStamp{step, *wall_ns}, viewer_wall_ns);
}

void FreshnessTracker::set_source_rhythm(std::string_view view_id, const SourceRhythm& rhythm) {
    if (view_id.empty()) return;
    Record& rec = records_[std::string(view_id)];
    rec.rhythm = rhythm;
    rec.rhythm.declared_every = std::max<std::int64_t>(1, rhythm.declared_every);
}

void FreshnessTracker::bind_panel_sources(std::string_view panel_id,
                                          const std::vector<std::string>& source_ids) {
    if (panel_id.empty()) return;
    const std::string key(panel_id);
    panel_bindings_[key] = source_ids;
    const auto rit = records_.find(key);
    if (rit != records_.end()) {
        records_.erase(rit);
    }
}

void FreshnessTracker::observe_panel_sources(std::string_view panel_id,
                                             const std::vector<ViewStamp>& bound_stamps,
                                             std::int64_t viewer_wall_ns) {
    if (panel_id.empty()) return;

    std::vector<std::string> synthetic_ids;
    std::size_t idx = 0;
    for (const ViewStamp& s : bound_stamps) {
        if (!s.has_wall() && !s.has_step()) continue;
        const std::string syn_id =
            "__panel_src:" + std::string(panel_id) + ":" + std::to_string(idx++);
        observe_stamp(syn_id, s, viewer_wall_ns);
        synthetic_ids.push_back(syn_id);
    }
    if (synthetic_ids.empty()) return;
    bind_panel_sources(panel_id, synthetic_ids);
}

void FreshnessTracker::set_run_paused(bool paused, std::int64_t viewer_wall_ns) {
    if (paused == paused_) {
        if (paused_ && !has_paused_at_ && viewer_wall_ns != kStampAbsent) {
            has_paused_at_ = true;
            paused_at_ns_ = viewer_wall_ns;
        }
        return;
    }

    if (paused) {
        paused_ = true;
        if (viewer_wall_ns != kStampAbsent) {
            has_paused_at_ = true;
            paused_at_ns_ = viewer_wall_ns;
        } else {
            has_paused_at_ = false;
            paused_at_ns_ = kStampAbsent;
        }
        return;
    }

    // Resuming: shift existing records' effective wall timestamps forward by the
    // paused interval so time spent paused never inflates view age after resume.
    paused_ = false;
    if (has_paused_at_ && viewer_wall_ns != kStampAbsent && viewer_wall_ns > paused_at_ns_) {
        const std::int64_t pause_duration_ns = safe_nonneg_diff(viewer_wall_ns, paused_at_ns_);
        for (auto& kv : records_) {
            Record& rec = kv.second;
            if (!rec.has_data || !rec.stamp.has_wall()) continue;
            const std::int64_t cur_eff =
                safe_add_nonneg(safe_sub_nonneg(rec.stamp.wall_ns, rec.positive_skew_ns),
                                rec.paused_shift_ns);
            const std::int64_t max_shift = safe_nonneg_diff(viewer_wall_ns, cur_eff);
            const std::int64_t applied = std::min(pause_duration_ns, max_shift);
            rec.paused_shift_ns = safe_add_nonneg(rec.paused_shift_ns, applied);
        }
    }
    has_paused_at_ = false;
    paused_at_ns_ = kStampAbsent;
}

ViewFreshness FreshnessTracker::evaluate_record(const Record& rec,
                                                std::int64_t viewer_wall_ns,
                                                const FreshnessRunContext& run) const {
    ViewFreshness out;
    if (!rec.has_data || (!rec.stamp.has_wall() && !rec.stamp.has_step())) {
        return out;
    }

    out.has_data = true;
    out.step = rec.stamp.step;
    out.wall_ns = rec.stamp.wall_ns;

    const bool is_paused = paused_ || run.run_paused;
    std::int64_t effective_viewer_ns = viewer_wall_ns;
    if (is_paused && has_paused_at_) {
        if (effective_viewer_ns == kStampAbsent || effective_viewer_ns > paused_at_ns_) {
            effective_viewer_ns = paused_at_ns_;
        }
    }

    if (rec.stamp.has_wall()) {
        const std::int64_t effective_wall_ns =
            safe_add_nonneg(safe_sub_nonneg(rec.stamp.wall_ns, rec.positive_skew_ns),
                            rec.paused_shift_ns);
        if (effective_viewer_ns != kStampAbsent && effective_viewer_ns > effective_wall_ns) {
            out.age_seconds = safe_nonneg_diff(effective_viewer_ns, effective_wall_ns) / kNsPerSec;
        } else {
            out.age_seconds = 0;
        }
    } else {
        out.age_seconds = 0;
    }

    if (out.step != kStampAbsent) {
        out.step_text = "step " + std::to_string(out.step);
    }

    const std::int64_t declared = std::max<std::int64_t>(1, rec.rhythm.declared_every);
    if (rec.rhythm.kind == SourceUpdateKind::on_demand) {
        out.expected_cadence = declared;
        if (!rec.rhythm.request_pending) {
            out.is_behind = false;
        } else if (run.run_running && !is_paused && run.run_step.has_value()) {
            const std::int64_t anchor_step =
                (rec.rhythm.request_step != kStampAbsent) ? rec.rhythm.request_step : out.step;
            if (anchor_step != kStampAbsent && *run.run_step > anchor_step) {
                const std::int64_t gap = safe_nonneg_diff(*run.run_step, anchor_step);
                const std::int64_t max_gap =
                    (out.expected_cadence >
                     std::numeric_limits<std::int64_t>::max() / kVictoriaMetricsStalenessMultiplier)
                        ? std::numeric_limits<std::int64_t>::max()
                        : (kVictoriaMetricsStalenessMultiplier * out.expected_cadence);
                out.is_behind = gap > max_gap;
            }
        }
    } else {
        const std::int64_t empirical = rec.empirical_every > 0 ? rec.empirical_every : declared;
        out.expected_cadence = std::max(declared, empirical);
        if (run.run_running && !is_paused && run.run_step.has_value() &&
            out.step != kStampAbsent && *run.run_step > out.step) {
            const std::int64_t gap = safe_nonneg_diff(*run.run_step, out.step);
            const std::int64_t max_gap =
                (out.expected_cadence >
                 std::numeric_limits<std::int64_t>::max() / kVictoriaMetricsStalenessMultiplier)
                    ? std::numeric_limits<std::int64_t>::max()
                    : (kVictoriaMetricsStalenessMultiplier * out.expected_cadence);
            out.is_behind = gap > max_gap;
        }
    }

    if (out.is_behind) {
        if (rec.stamp.has_wall()) {
            out.age_text = "updated " + std::to_string(out.age_seconds) + " s ago";
        }
        if (!out.step_text.empty() && !out.age_text.empty()) {
            out.header_text = out.step_text + kDotSep + out.age_text;
        } else if (!out.step_text.empty()) {
            out.header_text = out.step_text;
        } else {
            out.header_text = out.age_text;
        }
    } else {
        out.age_text.clear();
        out.header_text = out.step_text;
    }
    return out;
}

ViewFreshness FreshnessTracker::evaluate(std::string_view view_id,
                                         std::int64_t viewer_wall_ns,
                                         const FreshnessRunContext& run) const {
    const auto pit = panel_bindings_.find(view_id);
    if (pit != panel_bindings_.end()) {
        ViewFreshness chosen_behind;
        bool has_behind = false;
        ViewFreshness chosen_healthy;
        bool has_healthy = false;

        for (const std::string& src_id : pit->second) {
            const auto rit = records_.find(src_id);
            if (rit == records_.end()) continue;
            ViewFreshness sf = evaluate_record(rit->second, viewer_wall_ns, run);
            if (!sf.has_data) continue;
            if (sf.is_behind) {
                if (!has_behind ||
                    is_older_stamp(ViewStamp{sf.step, sf.wall_ns},
                                   ViewStamp{chosen_behind.step, chosen_behind.wall_ns})) {
                    chosen_behind = std::move(sf);
                    has_behind = true;
                }
            } else {
                if (!has_healthy ||
                    is_newer_stamp(ViewStamp{sf.step, sf.wall_ns},
                                   ViewStamp{chosen_healthy.step, chosen_healthy.wall_ns})) {
                    chosen_healthy = std::move(sf);
                    has_healthy = true;
                }
            }
        }
        if (has_behind) return chosen_behind;
        if (has_healthy) return chosen_healthy;
        return ViewFreshness{};
    }

    const auto it = records_.find(view_id);
    if (it == records_.end()) {
        return ViewFreshness{};
    }
    return evaluate_record(it->second, viewer_wall_ns, run);
}

std::string FreshnessTracker::format_age(std::string_view view_id,
                                         std::int64_t viewer_wall_ns,
                                         const FreshnessRunContext& run) const {
    return evaluate(view_id, viewer_wall_ns, run).age_text;
}

void FreshnessTracker::erase(std::string_view view_id) {
    const auto pit = panel_bindings_.find(view_id);
    if (pit != panel_bindings_.end()) {
        panel_bindings_.erase(pit);
    }
    const auto it = records_.find(view_id);
    if (it != records_.end()) {
        records_.erase(it);
    }
}

void FreshnessTracker::clear() {
    records_.clear();
    panel_bindings_.clear();
    paused_ = false;
    has_paused_at_ = false;
    paused_at_ns_ = kStampAbsent;
}

}  // namespace caliper_alive
