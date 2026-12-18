#pragma once

#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace caliper_alive {

namespace detail {

inline bool is_ascii_space_char(char c) {
    return c == ' ' || c == '\t' || c == '\r' || c == '\n';
}

inline bool starts_with_prefix(std::string_view s, std::string_view prefix) {
    return s.size() >= prefix.size() && s.substr(0, prefix.size()) == prefix;
}

inline bool is_internal_source_id_token(std::string_view token) {
    static constexpr std::string_view kInternalPrefixes[] = {
        "live:",
        "metric:",
        "run:",
        "eval:",
        "data:",
    };
    for (std::string_view prefix : kInternalPrefixes) {
        if (starts_with_prefix(token, prefix)) return true;
    }
    return false;
}

}  // namespace detail

// Strips internal catalog/source identifiers ("live:...", "metric:...", "run:...",
// "eval:...", "data:...") from view header info strings and normalizes middle-dot
// separators so internal source IDs never appear in panel or tab headers.
inline std::string sanitize_view_header_info(std::string_view info) {
    if (info.empty()) return {};

    constexpr std::string_view kMidDotUtf8 = "\xC2\xB7";
    constexpr const char* kDotSep = " \xC2\xB7 ";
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
            while (i < segment.size() && detail::is_ascii_space_char(segment[i])) ++i;
            const std::size_t tok_start = i;
            while (i < segment.size() && !detail::is_ascii_space_char(segment[i])) ++i;
            if (i <= tok_start) continue;
            const std::string_view tok = segment.substr(tok_start, i - tok_start);
            if (detail::is_internal_source_id_token(tok)) continue;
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

// Header-only panel freshness hook shared between caliper_blueprint_runtime and
// caliper_alive with zero circular link dependency. When no live run is active
// (including static gallery tests), the hook is unset and queries return nullopt.
struct PanelHeaderFreshness {
    std::string step_text;
    std::string age_text;
    bool is_behind = false;
};

using PanelHeaderFreshnessFn = std::optional<PanelHeaderFreshness> (*)(std::string_view panel_id);

namespace detail {

inline PanelHeaderFreshnessFn& panel_header_freshness_slot() {
    thread_local PanelHeaderFreshnessFn fn = nullptr;
    return fn;
}

}  // namespace detail

inline void set_panel_header_freshness_fn(PanelHeaderFreshnessFn fn) {
    detail::panel_header_freshness_slot() = fn;
}

inline std::optional<PanelHeaderFreshness> query_panel_header_freshness(std::string_view panel_id) {
    const PanelHeaderFreshnessFn fn = detail::panel_header_freshness_slot();
    return fn ? fn(panel_id) : std::nullopt;
}

}  // namespace caliper_alive
