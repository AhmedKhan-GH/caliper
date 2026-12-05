#if CALIPER_WITH_BUILDER
#include "pages/project_loading.h"
#include "pages/loading_run.h"
#include "app_paths.h"
#include "builder/workspace_files.h"
#include "ui_piece/ui_imgui.h"
#include "ui/sternbild_theme.h"
#include <caliper_builder/blueprint/blueprint.h>
#include <caliper_builder/commands/sha256.h>
#include <caliper_builder/session/history.h>
#include <caliper_builder/session/program_host.h>
#include <caliper_builder/session/runner_commands.h>
#include <caliper_builder/session/session.h>
#include <imgui_internal.h>
#include <cmath>
#include <limits>

namespace caliper_host {
namespace cb = caliper_builder;
namespace {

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

std::optional<caliper::LoadStage> compiler_stage(cb::Session& session, const cb::blueprint::Blueprint& blueprint) {
    const auto* live = LoadingRun::snapshot();
    if (!live || !live->attached || !session.program_host()) return {};
    std::int64_t compiled = 0, total = 0;
    for (const auto& program : session.program_host()->status()) {
        if (!blueprint.find_program(program.id)) continue;
        if (program.state == "waiting" || program.state == "compiled" || program.state == "running") {
            ++total;
            if (program.state != "waiting") ++compiled;
        }
    }
    if (total == compiled) return {};
    return caliper::LoadStage{caliper::LoadStageId::shaders, "Compiling shaders", caliper::LoadUnits{compiled, total}};
}

}  // namespace

void ProjectLoading::select(const std::string& workspace, const std::string& instrument) {
    progress_.reset();
    wait_step_.reset();
    record_selection_ = true;
    real_load_ = false;
    scan_pending_ = false;
    scan_pending_held_ = false;
    held_start_.reset();
    held_stage_.reset();
    held_status_.reset();
    file_ = instrument.empty() ? std::filesystem::path{} : std::filesystem::path("load-durations") /
            (cb::command_sha256_hex(workspace + '\0' + instrument) + ".json");
    previous_durations_ = last_durations(file_);
}

void ProjectLoading::finish(bool complete) {
    held_start_.reset();
    held_stage_.reset();
    if (!progress_) return;
    const auto durations = progress_->finish();
    const bool record = record_selection_ && real_load_;
    record_selection_ = false;
    real_load_ = false;
    progress_.reset();
    wait_step_.reset();
    held_status_.reset();
    if (!record || !complete || file_.empty()) return;
    nlohmann::json values = nlohmann::json::object();
    for (size_t i = 0; i < durations.size(); ++i)
        if (durations[i] > 0) values[caliper::load_stage_keys[i]] = durations[i];
    caliper_workspace::write_regular(caliper::app_data_dir(), file_, values.dump());
}

std::optional<LoadSurface> ProjectLoading::run_status(cb::Session& session) {
    std::string state;
    bool attached = false;
    if (const auto* live = LoadingRun::snapshot()) {
        state = live->state;
        attached = live->attached;
        had_attachment_ |= attached;
    }
    if ((state.empty() || state == "none") && session.model_runner()) {
        const auto run = session.history().run();
        const auto entries = session.model_runner()->list();
        for (const auto& entry : entries)
            if (entry.id == run || entry.attached || (entries.size() == 1 && !attached && run.empty())) {
                state = entry.state;
                break;
            }
    }
    starting_ = state == "starting";
    if (auto action = run_action(state)) return action;
    if (!attached && had_attachment_ && (state.empty() || state == "none"))
        return LoadSurface{"Run Disconnected", "Reconnect the run, or start a new run.", 0, 0, false, true};
    return {};
}

LoadSurface ProjectLoading::report(caliper::LoadStage stage, cb::Session* session,
                                   const cb::blueprint::Blueprint* blueprint, const std::optional<LoadSurface>& status,
                                   bool held, LoadProgress::Clock::time_point now) {
    using Id = caliper::LoadStageId;
    if (!progress_) progress_.emplace(previous_durations_);
    if (!held) {
        held_start_.reset();
        held_stage_.reset();
    }
    if (stage.id == Id::sources && session && blueprint) {
        if (starting_) stage = {Id::python, "Starting Python"};
        else if (auto shaders = compiler_stage(*session, *blueprint)) stage = *shaders;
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
    if (stage.id == Id::scan) {
        scan_pending_ = true;
        scan_pending_held_ = held;
    }
    if (status && (scan_stopped || stage.id == Id::sources || stage.id == Id::cadence || stage.id == Id::frame)) {
        // A person's pause or an ended run supplies no duration for the next load.
        progress_->suspend(now);
        const bool paused_history_load = !held && status->title == "Run Paused" && stage.id == Id::sources;
        if (!held && !paused_history_load) return *status;
    }
    if (held) {
        const size_t id = static_cast<size_t>(stage.id);
        if (held_stage_ != id) {
            held_stage_ = id;
            held_start_ = now;
        }
        auto surface = progress_->report(stage, now);
        surface.elapsed = std::chrono::duration<double>(now - *held_start_).count();
        progress_->suspend(now);
        return surface;
    }
    real_load_ = true;
    return progress_->report(stage, now);
}

std::optional<LoadSurface> ProjectLoading::settle_scan() {
    if (!scan_pending_) return {};
    scan_pending_ = false;
    const bool held = scan_pending_held_;
    scan_pending_held_ = false;
    if (held) return {};
    // Panels before the scan producer read its final state writes on the next frame.
    return progress_->report({caliper::LoadStageId::frame, "Updating linked panels"});
}

void ProjectLoading::hold(const LoadSurface& surface, bool held) {
    if (held && surface.hint()) held_status_ = surface;
    else held_status_.reset();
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

}  // namespace caliper_host
#endif
