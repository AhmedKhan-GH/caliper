#if CALIPER_WITH_BUILDER
// Native project loads read the app session, the run attachment and saved durations.
// The app and Caliper Web share the draw code in project_loading_surfaces.cpp.
#include "pages/project_loading.h"
#include "pages/loading_run.h"
#include "app_paths.h"
#include "builder/workspace_files.h"
#include "live/live_attach.h"
#include "live/live_views_state.h"
#include <caliper_builder/blueprint/blueprint.h>
#include <caliper_builder/commands/sha256.h>
#include <caliper_builder/session/history.h>
#include <caliper_builder/session/program_host.h>
#include <caliper_builder/session/runner_commands.h>
#include <caliper_builder/session/session.h>
#include <cmath>
#include <utility>

namespace caliper_host {
namespace cb = caliper_builder;
namespace {

struct DemoGuide {
    std::string_view id;
    InstrumentGuide guide;
};

constexpr DemoGuide mnist_guides[] = {
    {"class_separation", {"Class Separation", "How well does the model separate the digit classes?",
        "Select a point to inspect a test digit. Drag a class axis to change the view."}},
    {"decision_boundary", {"Decision Boundary", "Where does the prediction change as one digit blends into another?",
        "Select two digits. Move the blend slider to see where the predicted class changes."}},
    {"digit_occlusion", {"Digit Occlusion", "Which part of the digit does the model need to recognize it?",
        "Drag the cover across a digit or select a cell on the map. Watch how the score changes."}},
    {"spatial_robustness", {"Spatial Robustness", "Which shifts and rotations change the prediction?",
        "Select a test digit. Change its position or angle to see how the prediction responds."}},
    {"stroke_evidence", {"Stroke Evidence", "How does each layer of the model respond to a digit?",
        "Draw a digit in Digit Canvas or select a stamp. Select a layer to inspect its response."}},
};

LoadProgress::Durations last_durations(const std::filesystem::path& file) {
    LoadProgress::Durations result{};
    if (file.empty()) return result;
    std::string text;
    if (caliper_workspace::read_regular(caliper::app_data_dir(), file, cb::blueprint::limits::kTextBytes, text))
        return result;
    const auto values = nlohmann::json::parse(text, nullptr, false);
    if (!values.is_object()) return result;
    for (size_t i = 0; i < result.size(); ++i) {
        const auto value = values.find(caliper::load_stage_keys[i]);
        if (value == values.end()) continue;
        if (!value->is_number()) return {};
        result[i] = value->get<double>();
        if (!std::isfinite(result[i]) || result[i] < 0) return {};
    }
    if (!std::isfinite(std::accumulate(result.begin(), result.end(), 0.0))) return {};
    return result;
}

std::optional<caliper::LoadUnits> compiler_units(cb::Session& session, const cb::blueprint::Blueprint& blueprint) {
    const auto* live = LoadingRun::snapshot();
    if (!live || !live->attached || !session.program_host()) return {};
    return cb::program_compile_units(session.program_host()->status(), blueprint);
}

}  // namespace

const InstrumentGuide* mnist_instrument_guide(std::string_view id) {
    for (const auto& item : mnist_guides)
        if (item.id == id) return &item.guide;
    return nullptr;
}

LoadingRun::LoadingRun(cb::RunControl* run, const caliper_live::Attachment& attachment,
                       bool mnist_project, bool mnist_attachment, bool starting_demo)
    : LoadingRun(run) {
    desktop_ = true;
    mnist_project_ = mnist_project;
    if (starting_demo) {
        auto& incoming = readout_.emplace();
        incoming.state = "starting";
        incoming.awaiting_attachment = true;
        return;
    }
    if (!attachment.attached()) return;

    auto& readout = readout_.emplace();
    if (const auto* state = snapshot()) {
        readout.state = state->state;
        if (state->step && *state->step >= 0) readout.step = state->step;
    }
    const auto& status = attachment.status();
    if (status.pending) readout.state = "starting";
    else if (!status.alive && readout.state != "finished") readout.state = "exited";
    else if (readout.state.empty() || readout.state == "none") readout.state = "connected";

    const auto* core = attachment.core();
    if (!mnist_attachment || !core || !core->live_views) return;
    for (const auto& view : core->live_views->views) {
        if (!view || view->kind != CALIPER_LIVE_KIND_SERIES || view->values.empty()) continue;
        auto* sample = view->name == "accuracy" ? &readout.accuracy : view->name == "loss" ? &readout.loss : nullptr;
        if (!sample || !std::isfinite(view->values.back())) continue;
        // The applied display value and its stamp describe the same series tail.
        sample->emplace(RunSample{view->values.back(), {}});
        if (view->step >= 0) (*sample)->step = view->step;
    }
}

void ProjectLoading::select(const std::string& workspace, const std::string& instrument) {
    progress_.reset();
    wait_step_.reset();
    record_selection_ = true;
    real_load_ = false;
    scan_pending_ = false;
    file_ = instrument.empty() ? std::filesystem::path{} : std::filesystem::path("load-durations") /
            (cb::command_sha256_hex(workspace + '\0' + instrument) + ".json");
    previous_durations_ = last_durations(file_);
}

void ProjectLoading::finish(bool complete) {
    const auto durations = end(complete);
    if (!durations) return;
    nlohmann::json values = nlohmann::json::object();
    for (size_t i = 0; i < durations->size(); ++i)
        if ((*durations)[i] > 0) values[caliper::load_stage_keys[i]] = (*durations)[i];
    caliper_workspace::write_regular(caliper::app_data_dir(), file_, values.dump());
}

bool ProjectLoading::replacing_run(const RunReadout* run) const {
    if (!run || !run->awaiting_attachment) return false;
    // A detach can leave retained panels. A first launch with no prior run keeps its normal load stages.
    if (had_attachment_) return true;
    const auto* live = LoadingRun::snapshot();
    return live && live->attached;
}

std::optional<LoadSurface> ProjectLoading::run_status(cb::Session& session) {
    std::string state;
    bool attached = false;
    if (const auto* live = LoadingRun::snapshot()) {
        state = live->state;
        attached = live->attached;
    }
    if (const auto* frame = LoadingRun::readout(); frame && frame->state != "connected") state = frame->state;
    if ((state.empty() || state == "none") && session.model_runner()) {
        const auto run = session.history().run();
        // The frame never waits on the runner: while a start holds its lock, the last list stands.
        if (auto fresh = session.model_runner()->try_list()) run_entries_ = std::move(*fresh);
        state = cb::run_load_state(state, attached, run, run_entries_);
    }
    return run_status(state, attached);
}

LoadSurface ProjectLoading::report(caliper::LoadStage stage, cb::Session* session,
                                   const cb::blueprint::Blueprint* blueprint, const std::optional<LoadSurface>& status) {
    LoadFacts facts;
    facts.session = session && blueprint;
    if (facts.session && stage.id == caliper::LoadStageId::sources && !starting_)
        facts.shaders = compiler_units(*session, *blueprint);
    return report(std::move(stage), facts, status);
}

}  // namespace caliper_host
#endif
