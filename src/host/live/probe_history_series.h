#pragma once

#include <caliper/live_net.h>

#include <charconv>
#include <cstddef>
#include <optional>
#include <string_view>

namespace caliper_live {

inline constexpr std::size_t kProbeClasses = 10;

struct ProbeHistoryColumn {
    std::size_t rows = 0;
    std::size_t column = 0;
};

// MNIST publishes one stamped series for each column of its probe matrix.
inline std::optional<ProbeHistoryColumn> probe_history_column(std::string_view name) {
    constexpr std::string_view prefix = "probe.class_separation.logits_history.";
    if (name.substr(0, prefix.size()) != prefix) return std::nullopt;
    name.remove_prefix(prefix.size());
    const auto dot = name.find('.');
    if (dot == std::string_view::npos) return std::nullopt;
    const char* split = name.data() + dot;
    const char* end = name.data() + name.size();
    ProbeHistoryColumn result;
    const auto rows = std::from_chars(name.data(), split, result.rows);
    const auto column = std::from_chars(split + 1, end, result.column);
    if (rows.ec != std::errc{} || rows.ptr != split || column.ec != std::errc{} || column.ptr != end ||
        result.rows == 0 || result.rows > CALIPER_NET_LIMIT_MAX_EXTENT || result.column >= kProbeClasses)
        return std::nullopt;
    return result;
}

}  // namespace caliper_live
