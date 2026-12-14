#pragma once

#include <cstdint>
#include <map>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace caliper_alive {

inline constexpr std::int64_t kStampAbsent = INT64_MIN;

struct ViewStamp {
    std::int64_t step = kStampAbsent;
    std::int64_t wall_ns = kStampAbsent;

    bool has_step() const { return step != kStampAbsent; }
    bool has_wall() const { return wall_ns != kStampAbsent; }
};

struct ViewFreshness {
    bool has_data = false;
    std::int64_t step = kStampAbsent;
    std::int64_t wall_ns = kStampAbsent;
    std::int64_t age_seconds = 0;
    std::string age_text;
    std::string header_text;
};

std::optional<std::int64_t> parse_utc_iso8601_ns(std::string_view utc_text);

class FreshnessTracker {
public:
    void observe_stamp(std::string_view view_id, ViewStamp stamp, std::int64_t viewer_wall_ns);
    void observe_utc(std::string_view view_id,
                     std::int64_t step,
                     std::string_view updated_at_utc,
                     std::int64_t viewer_wall_ns);
    void observe_panel_sources(std::string_view panel_id,
                               const std::vector<ViewStamp>& bound_stamps,
                               std::int64_t viewer_wall_ns);

    ViewFreshness evaluate(std::string_view view_id, std::int64_t viewer_wall_ns) const;
    std::string format_age(std::string_view view_id, std::int64_t viewer_wall_ns) const;

    void erase(std::string_view view_id);
    void clear();

private:
    struct Record {
        bool has_data = false;
        ViewStamp stamp;
        std::int64_t positive_skew_ns = 0;
    };

    std::map<std::string, Record, std::less<>> records_;
};

}  // namespace caliper_alive
