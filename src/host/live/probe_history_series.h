#pragma once

#include "net/wire.h"

#include <bitset>
#include <charconv>
#include <cstddef>
#include <map>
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

inline bool views_list_step_timeline(const caliper_net::wire::Views& views) {
    const auto& timelines = views.timelines;
    if (!timelines.is_array() || timelines.items().empty()) return false;
    const auto& first = timelines.items().front();
    const auto* kind = first.find("kind");
    const auto* name = first.find("name");
    return kind && kind->is_string() && kind->as_string() == CALIPER_NET_TIMELINE_SEQUENCE &&
           name && name->is_string() && name->as_string() == "step";
}

// Preserve the Retention selection when more than one row count is complete.
inline std::optional<std::size_t> probe_history_offer_rows(const caliper_net::wire::Views& views,
                                                          bool step_listed) {
    if (!views.session || !step_listed) return std::nullopt;
    std::optional<std::size_t> rows;
    std::map<std::size_t, std::bitset<kProbeClasses>> columns;
    for (const auto& view : views.list) {
        if (view.kind != CALIPER_NET_KIND_SERIES) continue;
        const auto column = probe_history_column(view.name);
        if (column && columns[column->rows].set(column->column).all()) rows = column->rows;
    }
    return rows;
}

inline bool is_probe_history_series(std::string_view name, std::optional<std::size_t> offer_rows) {
    if (!offer_rows) return false;
    const auto column = probe_history_column(name);
    return column && column->rows == *offer_rows;
}

inline std::map<std::string, std::uint64_t> probe_history_offer_ids(
    const std::map<std::string, std::uint64_t>& series_ids, std::optional<std::size_t> rows) {
    std::map<std::string, std::uint64_t> ids;
    for (const auto& [name, id] : series_ids)
        if (is_probe_history_series(name, rows)) ids.emplace(name, id);
    return ids;
}

}  // namespace caliper_live
