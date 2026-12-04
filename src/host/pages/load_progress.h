#pragma once

#include <caliper_builder/load_stage.h>

#include <array>
#include <chrono>
#include <numeric>
#include <string_view>

namespace caliper_host {

struct LoadSurface {
    std::string title;
    std::string detail;
    double fill = 0;
    double elapsed = 0;
    bool activity = false;
    bool stopped = false;
};

inline std::optional<LoadSurface> run_action(std::string_view state) {
    if (state == "paused") return LoadSurface{"Run Paused", "Resume the run for more steps.", 0, 0, false, true};
    if (state == "finished")
        return LoadSurface{"Run Finished", "Scrub the retained steps, start a new run, or fork this run.", 0, 0, false, true};
    if (state == "exited" || state == "failed")
        return LoadSurface{"Run Ended", "Open a retained step, or start the run again.", 0, 0, false, true};
    return {};
}

class LoadProgress {
public:
    using Clock = std::chrono::steady_clock;
    using Durations = std::array<double, static_cast<size_t>(caliper::LoadStageId::count)>;

    explicit LoadProgress(const Durations& previous = {}) : weights_(previous) {}

    LoadSurface report(const caliper::LoadStage& stage, Clock::time_point now = Clock::now()) {
        const auto id = static_cast<size_t>(stage.id);
        if (active_ != id) {
            account(now);
            active_ = id;
            start_ = now;
        }
        const auto fraction = stage.fraction();
        if (fraction) {
            fractions_[id] = std::max(fractions_[id], *fraction);
            const double total = std::accumulate(weights_.begin(), weights_.end(), 0.0);
            if (total > 0) {
                fill_ = std::inner_product(weights_.begin(), weights_.end(), fractions_.begin(), 0.0) / total;
            } else {
                // Without a prior load, use the first stage with real units as the scale.
                if (!first_counted_) first_counted_ = id;
                fill_ = fractions_[*first_counted_];
            }
        }
        return {"View Loading", stage.description(), fill_, std::chrono::duration<double>(now - start_).count(),
                !fraction || *fraction == 0};
    }

    Durations finish(Clock::time_point now = Clock::now()) {
        suspend(now);
        return durations_;
    }

    void suspend(Clock::time_point now = Clock::now()) {
        account(now);
        active_.reset();
    }

private:
    void account(Clock::time_point now) {
        if (active_) durations_[*active_] += std::chrono::duration<double>(now - start_).count();
    }

    Durations weights_{}, durations_{}, fractions_{};
    std::optional<size_t> active_, first_counted_;
    Clock::time_point start_{};
    double fill_ = 0;
};

}  // namespace caliper_host
