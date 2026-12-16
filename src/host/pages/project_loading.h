#pragma once

#include "pages/load_progress.h"
#include <caliper_builder/session/runner_commands.h>
#include <filesystem>
#include <string_view>

struct ImRect;
namespace caliper_builder {
class Session;
namespace blueprint { struct Blueprint; }
}

namespace caliper_host {

struct RunReadout;

struct InstrumentGuide {
    const char* title;
    const char* question;
    const char* use;
};

const InstrumentGuide* mnist_instrument_guide(std::string_view id);

// The page owns one load. A canceled selection never replaces a completed load's durations.
class ProjectLoading {
public:
    void select(const std::string& workspace, const std::string& instrument);
    void finish(bool complete);
    std::optional<LoadSurface> settle_scan();
    LoadSurface report(caliper::LoadStage stage, caliper_builder::Session* session,
                       const caliper_builder::blueprint::Blueprint* blueprint,
                       const std::optional<LoadSurface>& status = {});
    bool replacing_run(const RunReadout* run) const;
    std::optional<LoadSurface> run_status(caliper_builder::Session& session);
    // The app's note for a demo whose run was not started, such as a changed script; "" for none. While it is
    // set and no run is attached, run_status() gives it as the page notice in the panels' place.
    void set_notice(const std::string& title, const std::string& notice) { notice_title_ = title; notice_ = notice; }
    static void cover(const ImRect& area, const LoadSurface& surface, const InstrumentGuide* guide = nullptr);
    static void strip(ImRect& area, const LoadSurface* status, const RunReadout* run, const char* hint = nullptr);

private:
    std::filesystem::path file_;
    LoadProgress::Durations previous_durations_{};
    std::optional<LoadProgress> progress_;
    bool record_selection_ = false;
    bool real_load_ = false;
    bool had_attachment_ = false;
    std::string notice_title_;
    std::string notice_;
    std::vector<caliper_builder::RunEntry> run_entries_;
    bool starting_ = false;
    bool scan_pending_ = false;
    std::optional<std::int64_t> wait_step_;
};

}  // namespace caliper_host
