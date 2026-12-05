#pragma once

#include "pages/load_progress.h"
#include <filesystem>

struct ImRect;
namespace caliper_builder {
class Session;
namespace blueprint { struct Blueprint; }
}

namespace caliper_host {

// The page owns one load. A canceled selection never replaces a completed load's durations.
class ProjectLoading {
public:
    void select(const std::string& workspace, const std::string& instrument);
    void finish(bool complete);
    std::optional<LoadSurface> settle_scan();
    LoadSurface report(caliper::LoadStage stage, caliper_builder::Session* session,
                       const caliper_builder::blueprint::Blueprint* blueprint,
                       const std::optional<LoadSurface>& status = {}, bool held = false,
                       LoadProgress::Clock::time_point now = LoadProgress::Clock::now());
    std::optional<LoadSurface> run_status(caliper_builder::Session& session);
    const LoadSurface* hint() const { return held_status_ ? &*held_status_ : nullptr; }
    void hold(const LoadSurface& surface, bool held);
    static void cover(const ImRect& area, const LoadSurface& surface);
    static void strip(ImRect& area, const LoadSurface& status);

private:
    std::filesystem::path file_;
    LoadProgress::Durations previous_durations_{};
    std::optional<LoadProgress> progress_;
    bool record_selection_ = false;
    bool real_load_ = false;
    bool had_attachment_ = false;
    bool starting_ = false;
    bool scan_pending_ = false;
    bool scan_pending_held_ = false;
    std::optional<std::int64_t> wait_step_;
    std::optional<LoadProgress::Clock::time_point> held_start_;
    std::optional<size_t> held_stage_;
    std::optional<LoadSurface> held_status_;
};

}  // namespace caliper_host
