// The parts of ProjectLoading (project_loading.h) that the app's blueprint page and Caliper Web's instrument
// page both compile: the run's status, the stage that the page cover reports, and how the strip and the cover
// draw. They read the run through LoadingRun, which each page sets over its own RunControl (the app's run
// control, or the browser's mirror of it).
#include "pages/project_loading.h"
#include "pages/loading_run.h"
#include "pages/view_loading.h"
#include "blueprint_runtime/blueprint_runtime.h"
#include "ui_piece/ui_imgui.h"
#include "ui/sternbild_theme.h"
#include <caliper_builder/blueprint/blueprint.h>
#include <imgui_internal.h>
#include <algorithm>
#include <limits>

namespace caliper_host {

std::optional<LoadProgress::Durations> ProjectLoading::end(bool complete) {
    if (!progress_) return {};
    const auto durations = progress_->finish();
    const bool record = record_selection_ && real_load_;
    record_selection_ = false;
    real_load_ = false;
    progress_.reset();
    wait_step_.reset();
    if (!record || !complete || file_.empty()) return {};
    return durations;
}

std::optional<LoadSurface> ProjectLoading::run_status(const std::string& state, bool attached) {
    had_attachment_ |= attached;
    starting_ = state == "starting";
    if (auto action = run_action(state)) return action;
    if (!attached && !notice_.empty() && (state.empty() || state == "none"))
        return LoadSurface{notice_title_, notice_, 0, 0, false, true};
    if (!attached && had_attachment_ && (state.empty() || state == "none"))
        return LoadSurface{"Run Disconnected", "Reconnect the run, or start a new run.", 0, 0, false, true};
    return {};
}

bool ProjectLoading::live_sources(const caliper_builder::blueprint::Blueprint& blueprint) {
    return std::any_of(blueprint.sources.begin(), blueprint.sources.end(), [](const auto& source) {
        return source.catalog && source.catalog->rfind("live:", 0) == 0;
    });
}

LoadSurface ProjectLoading::report(caliper::LoadStage stage, const LoadFacts& facts,
                                   const std::optional<LoadSurface>& status) {
    using Id = caliper::LoadStageId;
    if (!progress_) progress_.emplace(previous_durations_);
    if (stage.id == Id::sources && facts.session) {
        if (starting_) stage = {Id::python, "Starting Python"};
        else if (facts.shaders) stage = caliper::LoadStage{Id::shaders, "Compiling shaders", *facts.shaders};
        else if (const auto* state = LoadingRun::snapshot()) {
            if (state->state == "stepping" && state->step && *state->step >= 0 && state->steps_left &&
                *state->steps_left > 0 && *state->steps_left <= std::numeric_limits<std::int64_t>::max() - *state->step) {
                if (!wait_step_) wait_step_ = state->step;
                stage = caliper::waiting_for_step(*wait_step_, *state->step, *state->step + *state->steps_left);
            } else if (state->step && stage.units && stage.units->done == 0) {
                // The producer can change its cadence. An observed step alone does not supply a target.
                stage.detail = stage.description() + ", now at step " + std::to_string(*state->step);
                wait_step_.reset();
            }
        }
    }
    if (stage.id == Id::scan && !status)
        stage.detail = stage.description() + ". Pause the run to keep the current step.";
    const bool scan_stopped = stage.id == Id::scan && status && !status->can_evaluate;
    if (stage.id == Id::scan) scan_pending_ = true;
    if (status && (scan_stopped || stage.id == Id::sources || stage.id == Id::cadence || stage.id == Id::frame)) {
        // A person's pause or an ended run supplies no duration for the next load.
        progress_->suspend();
        return *status;
    }
    const auto surface = progress_->report(stage);
    real_load_ = true;
    return surface;
}

std::optional<LoadSurface> ProjectLoading::settle_scan() {
    if (!scan_pending_) return {};
    scan_pending_ = false;
    // Panels before the scan producer read its final state writes on the next frame.
    return progress_->report({caliper::LoadStageId::frame, "Updating linked panels"});
}

void ProjectLoading::cover(const ImRect& area, const LoadSurface& surface) {
    ImGui::SetCursorScreenPos(area.Min);
    ImGui::BeginChild("##project-loading", area.GetSize(), ImGuiChildFlags_None,
                      ImGuiWindowFlags_NoScrollbar | ImGuiWindowFlags_NoScrollWithMouse);
    caliper_ui::draw_load_surface(area.Min, area.Max, surface, caliper_ui::sternbild_ui_look());
    ImGui::EndChild();
}

void ProjectLoading::strip(ImRect& area, const LoadSurface& status) {
    const float height = ImGui::GetFrameHeight();
    ImGui::SetCursorScreenPos(area.Min);
    ImGui::AlignTextToFramePadding();
    ImGui::TextUnformatted((status.title + "  " + status.detail).c_str());
    area.Min.y = std::min(area.Max.y, area.Min.y + height);
}

void ProjectLoading::draw_instrument(BlueprintRuntime& runtime, ImRect area, const BlueprintLook& look,
                                     const std::optional<LoadSurface>& status, const LoadFacts& facts) {
    const ImRect full_area = area;
    if (status) strip(area, *status);
    // The stored page cover of the instrument scope (BlueprintRuntime::page_covered): while it is covered
    // the panels leave their loading surfaces to one surface for the whole instrument.
    const bool page_cover = runtime.page_covered();
    ViewLoading loading(true, page_cover);
    runtime.draw(area, look);
    if (loading.gate() && !loading.gate()->complete()) runtime.collect_loading_sources();
    if (runtime.page_covered()) {
        const caliper::LoadStage stage =
            loading.stage().value_or(caliper::LoadStage{caliper::LoadStageId::frame, "Waiting for the first frame"});
        const LoadSurface surface = report(stage, facts, status);
        cover(surface.stopped ? full_area : area, surface);
        return;
    }
    if (page_cover)
        if (const auto surface = settle_scan()) {
            cover(area, *surface);
            return;
        }
    (void)end(!loading.has_status());
}

}  // namespace caliper_host
