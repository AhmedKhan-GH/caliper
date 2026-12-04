#if CALIPER_WITH_BUILDER
#include "pages/project_loading.h"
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
    if (!session.program_host()) return {};
    std::int64_t compiled = 0, total = 0;
    for (const auto& program : session.program_host()->status()) {
        if (program.host != "script" || !blueprint.find_program(program.id)) continue;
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
    file_ = instrument.empty() ? std::filesystem::path{} : std::filesystem::path("load-durations") /
            (cb::command_sha256_hex(workspace + '\0' + instrument) + ".json");
}

void ProjectLoading::finish(bool complete) {
    if (!progress_) return;
    const auto durations = progress_->finish();
    progress_.reset();
    wait_step_.reset();
    if (!record_selection_) return;
    record_selection_ = false;
    if (!complete || file_.empty()) return;
    nlohmann::json values = nlohmann::json::object();
    for (size_t i = 0; i < durations.size(); ++i)
        if (durations[i] > 0) values[caliper::load_stage_keys[i]] = durations[i];
    caliper_workspace::write_regular(caliper::app_data_dir(), file_, values.dump());
}

std::optional<LoadSurface> ProjectLoading::run_status(cb::Session& session) {
    std::string state;
    bool attached = false;
    if (auto* control = session.run_control()) {
        const auto live = control->state();
        state = live.state;
        attached = live.attached;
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
    if (state == "paused") return LoadSurface{"Run Paused", "Resume the run to advance to another step.", 0, 0, false, true};
    if (state == "finished") return LoadSurface{"Run Finished", "Inspect the final step, or start another run.", 0, 0, false, true};
    if (state == "exited" || state == "failed")
        return LoadSurface{"Run Ended", "Open a retained step, or start the run again.", 0, 0, false, true};
    if (!attached && had_attachment_ && (state.empty() || state == "none"))
        return LoadSurface{"Run Disconnected", "Reconnect the run, or start a new run.", 0, 0, false, true};
    return {};
}

LoadSurface ProjectLoading::report(caliper::LoadStage stage, cb::Session* session,
                                   const cb::blueprint::Blueprint* blueprint, const std::optional<LoadSurface>& status) {
    using Id = caliper::LoadStageId;
    if (!progress_) progress_.emplace(last_durations(file_));
    if (stage.id == Id::sources && session && blueprint) {
        if (starting_) stage = {Id::python, "Starting Python"};
        else if (auto shaders = compiler_stage(*session, *blueprint)) stage = *shaders;
        else if (session->run_control()) {
            const auto state = session->run_control()->state();
            if (state.state == "stepping" && state.step && *state.step >= 0 && state.steps_left &&
                *state.steps_left > 0 && *state.steps_left <= std::numeric_limits<std::int64_t>::max() - *state.step) {
                if (!wait_step_) wait_step_ = state.step;
                stage = caliper::waiting_for_step(*wait_step_, *state.step, *state.step + *state.steps_left);
            } else if (state.step && stage.units && stage.units->done == 0) {
                // The producer can change its cadence. An observed step alone does not supply a target.
                stage.detail = stage.description() + ", now at step " + std::to_string(*state.step);
                wait_step_.reset();
            }
        }
    }
    if (status && (stage.id == Id::sources || stage.id == Id::cadence || stage.id == Id::frame)) {
        // A person's pause or an ended run supplies no duration for the next load.
        progress_->suspend();
        return *status;
    }
    return progress_->report(stage);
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
