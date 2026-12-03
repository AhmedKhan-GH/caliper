#pragma once

#include <algorithm>
#include <cstdint>
#include <map>
#include <optional>
#include <string>
#include <vector>

namespace caliper {

enum class SourceState { ready, pending, unavailable };

struct BoundSource {
    std::string source;
    std::string slot;
    SourceState state = SourceState::ready;
    std::optional<std::int64_t> step;
};

struct SourceGate {
    std::size_t ready = 0;
    std::size_t total = 0;
    std::optional<std::int64_t> step;
    std::string missing;
    bool unavailable = false;
    bool complete() const { return ready == total; }
};

// Static sources have no step. Stamped sources must agree before presentation.
inline SourceGate source_gate(const std::vector<BoundSource>& sources) {
    SourceGate out;
    for (const auto& s : sources)
        if (s.step && (!out.step || *s.step > *out.step)) out.step = s.step;
    std::map<std::string, std::pair<bool, bool>> states;
    for (const auto& s : sources) {
        const std::string key = s.source.empty() ? s.slot : s.source;
        auto [it, inserted] = states.try_emplace(key, true, false);
        it->second.first &= s.state == SourceState::ready && (!s.step || s.step == out.step);
        it->second.second |= s.state == SourceState::unavailable;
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
