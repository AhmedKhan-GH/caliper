// The parts of ProjectLoading (project_loading.h) that the app's blueprint page and Caliper Web's instrument
// page both compile: the run's status, the stage that the page cover reports, and how the strip and the cover
// draw. They read the run through LoadingRun, which each page sets over its own RunControl (the app's run
// control, or the browser's mirror of it).
#include "pages/project_loading.h"
#include "pages/loading_run.h"
#include "pages/view_loading.h"
#include "blueprint_runtime/blueprint_runtime.h"
#include "ui_piece/ui_imgui.h"
#include "ui/sternbild_fonts.h"
#include "ui/sternbild_theme.h"
#include <caliper_builder/blueprint/blueprint.h>
#include <imgui_internal.h>
#include <algorithm>
#include <cstdio>
#include <limits>
#include <string>
#include <vector>

namespace caliper_host {
namespace cb = caliper_builder;
namespace {

const char* run_title(std::string_view state) {
    if (state == "starting") return "Starting Run";
    if (state == "running") return "Run Live";
    if (state == "pausing") return "Pausing Run";
    if (state == "paused") return "Run Paused";
    if (state == "stepping") return "Run Stepping";
    if (state == "finished") return "Run Finished";
    if (state == "exited" || state == "failed") return "Run Ended";
    return "Run Connected";
}

std::string metric_text(const RunSample& sample, bool accuracy, std::optional<std::int64_t> checkpoint) {
    char text[64];
    if (accuracy) std::snprintf(text, sizeof text, "Batch Accuracy %.1f%%", 100.0 * sample.value);
    else std::snprintf(text, sizeof text, "Loss %.4g", sample.value);
    if (!sample.step) return std::string(text) + " (step unknown)";
    if (sample.step != checkpoint) return std::string(text) + " (step " + std::to_string(*sample.step) + ")";
    return text;
}

}  // namespace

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

void ProjectLoading::cover(const ImRect& area, const LoadSurface& surface, const InstrumentGuide* guide) {
    using namespace sternbild;
    if (area.GetWidth() < 1.0f || area.GetHeight() < 1.0f) return;
    ImGui::SetCursorScreenPos(area.Min);
    ImGui::PushStyleColor(ImGuiCol_ChildBg, to_vec4(col::ground));
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(metric::pad, metric::pad));
    if (ImGui::BeginChild("##project-loading", area.GetSize(), ImGuiChildFlags_AlwaysUseWindowPadding)) {
        const ImVec2 space = ImGui::GetContentRegionAvail();
        const float width = std::max(1.0f, std::min(space.x, 32.0f * font_size::ui));
        const float x = ImGui::GetCursorPosX() + std::max(0.0f, (space.x - width) * 0.5f);
        const char* title = guide ? guide->title : surface.title.c_str();
        std::string detail = surface.detail;
        if (!surface.stopped && surface.activity && surface.elapsed >= 1.0)
            detail += " (" + cb::format_elapsed_seconds(surface.elapsed) + ")";

        ImGui::PushFont(fonts().ui, metric::pane_header);
        const float title_height = ImGui::CalcTextSize(title, nullptr, false, width).y;
        ImGui::PopFont();
        ImGui::PushFont(fonts().ui, font_size::ui);
        const float gap = ImGui::GetStyle().ItemSpacing.y;
        float height = title_height + gap + ImGui::CalcTextSize(detail.c_str(), nullptr, false, width).y;
        if (guide) {
            height += ImGui::CalcTextSize(guide->question, nullptr, false, width).y + gap;
            height += ImGui::CalcTextSize(guide->use, nullptr, false, width).y + gap;
        }
        const float track_height = ImGui::GetStyle().FramePadding.y;
        if (!surface.stopped) height += track_height + gap;
        ImGui::SetCursorPosY(ImGui::GetCursorPosY() + std::max(0.0f, (space.y - height) * 0.5f));
        auto line = [x, width](const char* text, ImU32 color) {
            ImGui::SetCursorPosX(x);
            ImGui::PushTextWrapPos(x + width);
            ImGui::PushStyleColor(ImGuiCol_Text, to_vec4(color));
            ImGui::TextUnformatted(text);
            ImGui::PopStyleColor();
            ImGui::PopTextWrapPos();
        };
        ImGui::PushFont(fonts().ui, metric::pane_header);
        line(title, col::parchment);
        ImGui::PopFont();
        if (guide) {
            line(guide->question, col::plot_highlight);
            line(guide->use, col::parchment);
        }
        if (!surface.stopped) {
            ImGui::SetCursorPosX(x);
            const ImVec2 start = ImGui::GetCursorScreenPos();
            const ImVec2 end(start.x + width, start.y + track_height);
            auto* draw = ImGui::GetWindowDrawList();
            draw->AddRectFilled(start, end, col::rule);
            if (surface.stage_fraction && *surface.stage_fraction > 0.0) {
                const float filled = width * static_cast<float>(*surface.stage_fraction);
                draw->AddRectFilled(start, ImVec2(start.x + filled, end.y), col::live_mark);
            } else if (surface.activity) {
                caliper_ui::draw_activity_mark(draw, start, end, col::live_mark, 1.0f);
            }
            ImGui::Dummy(ImVec2(width, track_height));
        }
        line(detail.c_str(), col::secondary);
        ImGui::PopFont();
    }
    ImGui::EndChild();
    ImGui::PopStyleVar();
    ImGui::PopStyleColor();
}

void ProjectLoading::strip(ImRect& area, const LoadSurface* status, const RunReadout* run, const char* hint) {
    using namespace sternbild;
    if (run && run->state != "connected" && status && status->title != run_title(run->state)) status = nullptr;
    if (!status && !run && !hint) return;
    const float pad = std::min(metric::pad, area.GetWidth() * 0.25f);
    const float width = area.GetWidth() - 2.0f * pad;
    if (width < 1.0f || area.GetHeight() < 1.0f) return;

    struct Field { std::string text; ImU32 color; ImVec2 at = {}; };
    std::vector<Field> fields;
    if (status) fields.push_back({status->title, col::parchment});
    else if (run) fields.push_back({run_title(run->state), col::live_mark});
    if (run) {
        if (run->step) fields.push_back({"Step " + std::to_string(*run->step), col::plot_highlight});
        if (run->accuracy) fields.push_back({metric_text(*run->accuracy, true, run->step), col::plot_highlight});
        if (run->loss) fields.push_back({metric_text(*run->loss, false, run->step), col::plot_highlight});
    }
    if (status && !status->detail.empty()) fields.push_back({status->detail, col::secondary});

    ImGui::PushFont(fonts().ui, font_size::ui);
    const float line_height = ImGui::GetTextLineHeight();
    const float row_gap = ImGui::GetStyle().ItemSpacing.y;
    const float vertical_pad = std::max(0.0f, (metric::row - line_height) * 0.5f);
    const float gap = 2.0f * metric::gap;
    float x = 0.0f, y = 0.0f, row_height = line_height;
    for (auto& field : fields) {
        const ImVec2 size = ImGui::CalcTextSize(field.text.c_str(), nullptr, false, width);
        if (x > 0.0f && x + size.x > width) {
            x = 0.0f;
            y += row_height + row_gap;
            row_height = line_height;
        }
        field.at = ImVec2(area.Min.x + pad + x, area.Min.y + vertical_pad + y);
        x += size.x + gap;
        row_height = std::max(row_height, size.y);
    }
    if (hint) {
        const ImVec2 size = ImGui::CalcTextSize(hint);
        if (x + size.x <= width)
            fields.push_back({hint, col::secondary, ImVec2(area.Min.x + pad + x, area.Min.y + vertical_pad + y)});
    }
    if (fields.empty()) {
        ImGui::PopFont();
        return;
    }
    auto* draw = ImGui::GetWindowDrawList();
    const float bottom = std::min(area.Max.y, area.Min.y + y + row_height + 2.0f * vertical_pad);
    draw->PushClipRect(area.Min, ImVec2(area.Max.x, bottom), true);
    draw->AddRectFilled(area.Min, ImVec2(area.Max.x, bottom), col::plate);
    for (const auto& field : fields)
        draw->AddText(ImGui::GetFont(), ImGui::GetFontSize(), field.at, field.color, field.text.c_str(), nullptr, width);
    draw->PopClipRect();
    ImGui::PopFont();
    area.Min.y = bottom;
}

ProjectLoading::InstrumentDraw ProjectLoading::draw_instrument(BlueprintRuntime& runtime, ImRect area, const BlueprintLook& look,
                                     const std::optional<LoadSurface>& status, const LoadFacts& facts,
                                     bool group_panel_loading) {
    const ImRect full_area = area;
    strip(area, status ? &*status : nullptr, nullptr);
    // The stored page cover of the instrument scope (BlueprintRuntime::page_covered): while it is covered
    // the panels leave their loading surfaces to one surface for the whole instrument.
    const bool page_cover = runtime.page_covered();
    ViewLoading loading(true, page_cover);
    runtime.draw(area, look);
    const bool waiting = loading.gate() && !loading.gate()->complete();
    if (waiting) runtime.collect_loading_sources();
    if (runtime.page_covered() || (group_panel_loading && waiting)) {
        const caliper::LoadStage stage =
            loading.stage().value_or(caliper::LoadStage{caliper::LoadStageId::frame, "Waiting for the first frame"});
        const LoadSurface surface = report(stage, facts, status);
        cover(surface.stopped ? full_area : area, surface);
        return surface.stopped && !surface.can_evaluate
            ? InstrumentDraw::terminal_cover : InstrumentDraw::loading_cover;
    }
    if (page_cover || group_panel_loading)
        if (const auto surface = settle_scan()) {
            cover(area, *surface);
            return InstrumentDraw::loading_cover;
        }
    (void)end(!loading.has_status());
    return InstrumentDraw::instrument;
}

}  // namespace caliper_host
