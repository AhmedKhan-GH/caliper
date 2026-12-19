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

class BlueprintRuntime;
struct BlueprintLook;
struct RunReadout;

struct InstrumentGuide {
    const char* title;
    const char* question;
    const char* use;
};

const InstrumentGuide* mnist_instrument_guide(std::string_view id);

// What the page's session supplies to report(): whether the page has a session and a blueprint, and while
// the attached script compiles the blueprint's programs, how many of them it compiled.
struct LoadFacts {
    bool session = false;
    std::optional<caliper::LoadUnits> shaders;
};

// The page owns one load. A canceled selection never replaces a completed load's durations.
//
// The app's blueprint page and Caliper Web's instrument page (web/wasm/src/page_runtime.cpp) draw the
// same surfaces with it: project_loading_surfaces.cpp holds what both compile, and project_loading.cpp
// the parts that read the app's session and its data folder.
class ProjectLoading {
public:
    // The app only: the durations of the instrument's last load, from the app's data folder.
    void select(const std::string& workspace, const std::string& instrument);
    // The app only: end() and record the durations of a complete load.
    void finish(bool complete);
    // Ends the load; the durations to record when the load was a real, complete one that select() named.
    std::optional<LoadProgress::Durations> end(bool complete);
    std::optional<LoadSurface> settle_scan();
    // The app only: report() with the facts of the app's session.
    LoadSurface report(caliper::LoadStage stage, caliper_builder::Session* session,
                       const caliper_builder::blueprint::Blueprint* blueprint,
                       const std::optional<LoadSurface>& status = {});
    LoadSurface report(caliper::LoadStage stage, const LoadFacts& facts, const std::optional<LoadSurface>& status = {});
    bool replacing_run(const RunReadout* run) const;
    // The app only: run_status() of the run that the session's page waits for (run_load_state()).
    std::optional<LoadSurface> run_status(caliper_builder::Session& session);
    // The app's note for a demo whose run was not started, such as a changed script; "" for none. While it is
    // set and no run is attached, run_status() gives it as the page notice in the panels' place.
    void set_notice(const std::string& title, const std::string& notice) { notice_title_ = title; notice_ = notice; }
    // The surface of a paused, ended or disconnected run, from the state of the run that the page waits
    // for and whether a script is attached.
    std::optional<LoadSurface> run_status(const std::string& state, bool attached);
    // Whether a blueprint reads a live source, the only case where the page shows the run's status.
    static bool live_sources(const caliper_builder::blueprint::Blueprint& blueprint);
    static void cover(const ImRect& area, const LoadSurface& surface, const InstrumentGuide* guide = nullptr);
    static void strip(ImRect& area, const LoadSurface* status, const RunReadout* run, const char* hint = nullptr);
    // One frame of an open instrument with the loading surfaces of the app's blueprint page, whose
    // draw_blueprint() takes the same steps with its own between them: the run's status strip over the
    // top of `area` while `status` holds one, the runtime below it, and one cover over the whole
    // instrument while it loads. Caliper Web's page and the app's parity tools draw with it. The caller
    // sets LoadingRun over its run first.
    enum class InstrumentDraw { instrument, loading_cover, terminal_cover };
    InstrumentDraw draw_instrument(BlueprintRuntime& runtime, ImRect area, const BlueprintLook& look,
                         const std::optional<LoadSurface>& status, const LoadFacts& facts,
                         bool group_panel_loading = false);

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
