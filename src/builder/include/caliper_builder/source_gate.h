#pragma once

#include <caliper_builder/load_stage.h>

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
    std::string evaluation_id;
    std::string parent_evaluation;
};

// The catalog prefix of an evaluation source, which answers the present model on demand: live:eval.reply,
// live:eval.reply.<key> and every other view that run.eval publishes.
inline constexpr std::string_view kOnDemandCatalogPrefix = "live:eval.";

inline bool is_on_demand_catalog(std::string_view catalog) {
    return catalog.rfind(kOnDemandCatalogPrefix, 0) == 0;
}

// True when `text` (an entry such as "panel: live:eval.reply.scan") names an evaluation source.
inline bool mentions_on_demand_catalog(std::string_view text) {
    return text.find(kOnDemandCatalogPrefix) != std::string_view::npos;
}

// What the page knows of the run that supplies the sources: no run attached, a run that goes on (starting, running or
// paused), or a run that ended (finished, exited or failed).
enum class RunPhase { none, live, ended };

// The phase of the run that an attached script gives: an attached run that has not ended is live, also before its
// first step (state none), and a run that is not attached is none.
inline RunPhase run_phase(bool attached, std::string_view state) {
    if (!attached) return RunPhase::none;
    if (state == "finished" || state == "exited" || state == "failed") return RunPhase::ended;
    return RunPhase::live;
}

struct SourceGate {
    std::size_t ready = 0;
    std::size_t total = 0;
    std::optional<std::int64_t> step;
    std::string missing;
    bool unavailable = false;
    // The source cannot come from any run: a source that the script chose and the piece does not bind, or a frame
    // cache that failed. Without it, an unavailable source is one that has no data yet.
    bool fault = false;
    std::map<std::string, SourceState> sources;
    bool complete() const { return ready == total; }
};

// A timed source is ready at its own cadence once it has a complete publication at or before the cursor.
inline SourceGate source_gate(const std::vector<BoundSource>& sources, std::optional<std::int64_t> cursor = {}) {
    SourceGate out;
    for (const auto& s : sources)
        if (s.step && (!cursor || *s.step <= *cursor) && (!out.step || *s.step > *out.step)) out.step = s.step;
    for (const auto& s : sources) {
        const std::string& key = s.source.empty() ? s.slot : s.source;
        auto& state = out.sources[key];
        // An on-demand evaluation answers the present model, and a source that keeps no history has no
        // older copy, thus each is in range at any cursor (rules H1 and G1).
        const bool in_range = s.on_demand || s.no_history || !cursor || !s.step || *s.step <= *cursor;
        if (!s.on_demand && s.state == SourceState::unavailable) state = SourceState::unavailable;
        else if (state == SourceState::ready && !s.on_demand && (!in_range || s.state != SourceState::ready))
            state = SourceState::pending;
    }
    out.total = out.sources.size();
    for (const auto& [key, state] : out.sources) {
        if (state == SourceState::ready) ++out.ready;
        else {
            if (out.missing.empty() || state == SourceState::unavailable) out.missing = key;
            out.unavailable |= state == SourceState::unavailable;
        }
    }
    return out;
}

// A source without data yet waits for the run: "Waiting for Data" while no run is attached or the run goes on.
// "Source Unavailable" stays for a fault and for a run that ended without the source.
inline const char* source_gate_title(const SourceGate& gate, RunPhase phase = RunPhase::none) {
    if (!gate.unavailable) return "View Loading";
    return gate.fault || phase == RunPhase::ended ? "Source Unavailable" : "Waiting for Data";
}

inline LoadStage source_load_stage(const SourceGate& gate) {
    if (!gate.total) return {LoadStageId::frame, "Waiting for the first frame"};
    if (gate.complete()) return {LoadStageId::upload, "Uploading to the GPU"};
    return {LoadStageId::sources, "Receiving sources", LoadUnits{static_cast<std::int64_t>(gate.ready),
                                                                  static_cast<std::int64_t>(gate.total)}};
}

inline std::string source_gate_detail(const SourceGate& gate, RunPhase phase = RunPhase::none) {
    if (gate.unavailable) {
        if (gate.fault || phase == RunPhase::ended) return "No data for the source " + gate.missing + ".";
        if (phase == RunPhase::live) return "No data for the source " + gate.missing + " yet.";
        return "Run your script with Python, and Caliper App attaches to it.";
    }
    if (gate.complete()) return std::to_string(gate.ready) + " of " + std::to_string(gate.total) + " sources are ready.";
    return source_load_stage(gate).description();
}

}  // namespace caliper
