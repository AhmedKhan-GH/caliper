#include "alive/freshness.h"

#include <caliper/live_net.h>

#include <algorithm>
#include <cctype>
#include <limits>

namespace caliper_alive {

static_assert(kStampAbsent == CALIPER_NET_STAMP_ABSENT,
              "kStampAbsent must match the wire absent stamp sentinel");

namespace {

constexpr const char* kDotSep = " \xC2\xB7 ";
constexpr std::int64_t kNsPerSec = 1'000'000'000LL;
constexpr std::int64_t kSecondsPerDay = 86'400LL;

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

bool is_ascii_space(char c) {
    return c == ' ' || c == '\t' || c == '\r' || c == '\n';
}

bool starts_with_sv(std::string_view s, std::string_view prefix) {
    return s.size() >= prefix.size() && s.substr(0, prefix.size()) == prefix;
}

bool is_internal_source_token(std::string_view token) {
    static constexpr std::string_view kInternalPrefixes[] = {
        "live:",
        "metric:",
        "run:",
        "eval:",
        "data:",
    };
    for (std::string_view prefix : kInternalPrefixes) {
        if (starts_with_sv(token, prefix)) return true;
    }
    return false;
}

bool is_older_stamp(const ViewStamp& candidate, const ViewStamp& current) {
    if (candidate.has_wall() && current.has_wall()) {
        if (candidate.wall_ns != current.wall_ns) {
            return candidate.wall_ns < current.wall_ns;
        }
        return candidate.has_step() && (!current.has_step() || candidate.step < current.step);
    }
    if (candidate.has_step() && current.has_step()) {
        if (candidate.step != current.step) {
            return candidate.step < current.step;
        }
        return candidate.has_wall() && !current.has_wall();
    }
    return candidate.has_wall() && !current.has_wall();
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

std::string sanitize_view_header_info(std::string_view info) {
    if (info.empty()) return {};

    constexpr std::string_view kMidDotUtf8 = "\xC2\xB7";
    std::vector<std::string> clean_segments;

    std::size_t seg_start = 0;
    while (seg_start <= info.size()) {
        const std::size_t dot_pos = info.find(kMidDotUtf8, seg_start);
        const std::string_view segment =
            (dot_pos == std::string_view::npos) ? info.substr(seg_start)
                                                : info.substr(seg_start, dot_pos - seg_start);

        std::string cleaned_seg;
        std::size_t i = 0;
        while (i < segment.size()) {
            while (i < segment.size() && is_ascii_space(segment[i])) ++i;
            const std::size_t tok_start = i;
            while (i < segment.size() && !is_ascii_space(segment[i])) ++i;
            if (i <= tok_start) continue;
            const std::string_view tok = segment.substr(tok_start, i - tok_start);
            if (is_internal_source_token(tok)) continue;
            if (!cleaned_seg.empty()) cleaned_seg.push_back(' ');
            cleaned_seg.append(tok.data(), tok.size());
        }
        if (!cleaned_seg.empty()) {
            clean_segments.push_back(std::move(cleaned_seg));
        }

        if (dot_pos == std::string_view::npos) break;
        seg_start = dot_pos + kMidDotUtf8.size();
    }

    std::string out;
    for (std::size_t i = 0; i < clean_segments.size(); ++i) {
        if (i > 0) out += kDotSep;
        out += clean_segments[i];
    }
    return out;
}

void FreshnessTracker::observe_stamp(std::string_view view_id,
                                     ViewStamp stamp,
                                     std::int64_t viewer_wall_ns) {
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
        records_.emplace(std::string(view_id), rec);
        return;
    }

    Record& rec = it->second;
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
    }
}

void FreshnessTracker::observe_utc(std::string_view view_id,
                                   std::int64_t step,
                                   std::string_view updated_at_utc,
                                   std::int64_t viewer_wall_ns) {
    const std::optional<std::int64_t> wall_ns = parse_utc_iso8601_ns(updated_at_utc);
    if (!wall_ns) return;
    observe_stamp(view_id, ViewStamp{step, *wall_ns}, viewer_wall_ns);
}

void FreshnessTracker::observe_panel_sources(std::string_view panel_id,
                                             const std::vector<ViewStamp>& bound_stamps,
                                             std::int64_t viewer_wall_ns) {
    if (panel_id.empty()) return;

    bool found = false;
    ViewStamp oldest;
    for (const ViewStamp& s : bound_stamps) {
        if (!s.has_wall() && !s.has_step()) continue;
        if (!found || is_older_stamp(s, oldest)) {
            oldest = s;
            found = true;
        }
    }
    if (!found) return;
    observe_stamp(panel_id, oldest, viewer_wall_ns);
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

ViewFreshness FreshnessTracker::evaluate(std::string_view view_id,
                                         std::int64_t viewer_wall_ns,
                                         const FreshnessRunContext& run) const {
    ViewFreshness out;
    const auto it = records_.find(view_id);
    if (it == records_.end() || !it->second.has_data ||
        (!it->second.stamp.has_wall() && !it->second.stamp.has_step())) {
        return out;
    }

    const Record& rec = it->second;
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

    // Behavioral behind rule with zero time threshold: a view is behind iff the
    // run is actively running (not paused) and the view's step trails the run step.
    out.is_behind = run.run_running && !is_paused && run.run_step.has_value() &&
                    out.step != kStampAbsent && out.step < *run.run_step;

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

std::string FreshnessTracker::format_age(std::string_view view_id,
                                         std::int64_t viewer_wall_ns,
                                         const FreshnessRunContext& run) const {
    return evaluate(view_id, viewer_wall_ns, run).age_text;
}

void FreshnessTracker::erase(std::string_view view_id) {
    const auto it = records_.find(view_id);
    if (it != records_.end()) {
        records_.erase(it);
    }
}

void FreshnessTracker::clear() {
    records_.clear();
    paused_ = false;
    has_paused_at_ = false;
    paused_at_ns_ = kStampAbsent;
}

}  // namespace caliper_alive
