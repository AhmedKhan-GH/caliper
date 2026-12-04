#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <optional>
#include <string>

namespace caliper {

// These keys identify stages across producers and in the machine's duration cache.
enum class LoadStageId { open, ui_compile, shaders, python, model, data, cadence, sources, upload, scan, frame, count };

// Shared interval names match the load measurement records. A producer can
// report several completed units within one interval.
inline constexpr std::array<const char*, static_cast<std::size_t>(LoadStageId::count)> load_stage_keys{
    "instrument.open", "luau.compile", "run.compile", "starting", "weights", "data",
    "run.warmup", "source.transfer", "gpu.upload", "scan", "first.frame"
};

struct LoadUnits {
    std::int64_t done;
    std::int64_t total;
};

struct LoadStage {
    LoadStageId id;
    std::string label;
    std::optional<LoadUnits> units = {};
    std::string detail = {};

    std::optional<double> fraction() const {
        if (!units || units->total <= 0 || units->done < 0) return {};
        return std::min(1.0, double(units->done) / double(units->total));
    }

    std::string description() const {
        if (!detail.empty()) return detail;
        if (!fraction()) return label;
        return label + (id == LoadStageId::ui_compile ? ", piece " : ", ") +
               std::to_string(units->done) + " of " + std::to_string(units->total);
    }
};

// A target step is usable only when the producer supplies it. Count from the
// start of this wait because a run can already have thousands of steps.
inline LoadStage waiting_for_step(std::int64_t first, std::int64_t now, std::int64_t target) {
    LoadStage stage{LoadStageId::cadence, "Waiting for step " + std::to_string(target)};
    stage.detail = stage.label + ", now at step " + std::to_string(now);
    if (first >= 0 && target > first && now >= first)
        stage.units = LoadUnits{std::min(now, target) - first, target - first};
    return stage;
}

}  // namespace caliper
