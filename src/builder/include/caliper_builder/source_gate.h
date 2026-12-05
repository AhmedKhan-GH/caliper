#pragma once

#include <algorithm>
#include <cstdint>
#include <map>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace caliper {

enum class SourceState { ready, pending, unavailable };

struct BoundSource {
    std::string source;
    std::string slot;
    SourceState state = SourceState::ready;
    std::optional<std::int64_t> step;
    bool on_demand = false;
    // The source keeps no history (history 0): it has no older copy to show at a held cursor, so
    // its newest copy is in range at any cursor (rule G1).
    bool no_history = false;
};

inline bool is_on_demand_catalog(std::string_view catalog) {
    return catalog.rfind("live:eval.", 0) == 0;
}

struct SourceGate {
    std::size_t ready = 0;
    std::size_t total = 0;
    std::optional<std::int64_t> step;
    std::string missing;
    bool unavailable = false;
    bool complete() const { return ready == total; }
};

// A timed source is ready at its own cadence once it has a complete publication at or before the cursor.
inline SourceGate source_gate(const std::vector<BoundSource>& sources, std::optional<std::int64_t> cursor = {}) {
    SourceGate out;
    for (const auto& s : sources)
        if (s.step && (!cursor || *s.step <= *cursor) && (!out.step || *s.step > *out.step)) out.step = s.step;
    std::map<std::string, std::pair<bool, bool>> states;
    for (const auto& s : sources) {
        const std::string key = s.source.empty() ? s.slot : s.source;
        auto [it, inserted] = states.try_emplace(key, true, false);
        // An on-demand evaluation answers the present model, and a source that keeps no history has no
        // older copy, thus each is in range at any cursor (rules H1 and G1).
        const bool in_range = s.on_demand || s.no_history || !cursor || !s.step || *s.step <= *cursor;
        const bool ready = in_range && (s.state == SourceState::ready || s.on_demand);
        const bool unavail = !s.on_demand && s.state == SourceState::unavailable;
        it->second.first &= ready;
        it->second.second |= unavail;
    }
    out.total = states.size();
    for (const auto& [key, state] : states) {
        if (state.first) ++out.ready;
        else {
            if (out.missing.empty() || state.second) out.missing = key;
            out.unavailable |= state.second;
        }
    }
    return out;
}

inline const char* source_gate_title(const SourceGate& gate) {
    return gate.unavailable ? "Source Unavailable" : "View Loading";
}

inline std::string source_gate_detail(const SourceGate& gate) {
    if (gate.unavailable)
        return "No data for the source " + gate.missing + ".\nStart the run, or publish this source.";
    return std::to_string(gate.ready) + " of " + std::to_string(gate.total) + " sources are ready." +
           (gate.complete() ? "\nWait for the GPU upload." : "");
}

}  // namespace caliper
