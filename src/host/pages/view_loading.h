#pragma once

#include "pages/load_progress.h"
#include <caliper_builder/source_gate.h>

namespace caliper_host {

// What the views of a thread reported: a wait with no frame to show, and a kept frame while newer
// data is pending. Source Unavailable is an answer, not a wait. A panel reported one when its count
// grew while it drew (the runtime's stored panel state).
struct ViewReports {
    std::uint64_t waits = 0;
    std::uint64_t holds = 0;
};

// A complete retained panel contributes its sources without blocking the view.
class ViewLoading {
public:
    explicit ViewLoading(bool collect, bool project = false)
        : previous_(current_), project_(collect && (project || (previous_ && previous_->project_))) {
        current_ = collect ? this : nullptr;
    }
    ~ViewLoading() {
        current_ = previous_;
        if (gate_) observe(*gate_, gate_held_);
        if (stage_) observe(*stage_, stage_held_);
        if (current_) current_->collect_sources(sources_);
    }
    ViewLoading(const ViewLoading&) = delete;
    ViewLoading& operator=(const ViewLoading&) = delete;

    static bool project() { return current_ && current_->project_; }

    // What the views of this thread reported since the thread began.
    using Reports = ViewReports;
    static Reports reports() { return reports_; }

    // Give each cold UI piece a presented frame before compiling the next one.
    static bool prepare_piece(bool cold) {
        if (!project()) return true;
        auto& view = *current_;
        ++view.pieces_;
        if (cold && view.prepared_cold_piece_) {
            observe(caliper::SourceGate{});
            return false;
        }
        if (cold) view.prepared_cold_piece_ = true;
        ++view.prepared_;
        return true;
    }

    static void note_live_ui_pieces(std::int64_t compiled, std::int64_t total) {
        if (!project() || total <= 0) return;
        auto& view = *current_;
        view.live_compiled_ = std::max<std::int64_t>(0, std::min(compiled, total));
        view.live_total_ = total;
    }

    static void sources(const caliper::SourceGate& gate) {
        if (current_) current_->collect_sources(gate.sources);
    }
    static void observe(const caliper::SourceGate& gate, bool held = false) {
        if (!gate.unavailable) ++(held ? reports_.holds : reports_.waits);
        if (!current_) return;
        sources(gate);
        if (!current_->gate_ || current_->gate_->unavailable ||
            (!gate.unavailable && !gate.complete() && current_->gate_->complete())) {
            current_->gate_ = gate;
            current_->gate_held_ = held;
        }
    }
    static void observe(const caliper::LoadStage& stage, bool held = false) {
        ++(held ? reports_.holds : reports_.waits);
        if (!current_) return;
        if (!current_->stage_ || current_->stage_->id == caliper::LoadStageId::frame) {
            current_->stage_ = stage;
            current_->stage_held_ = held;
        }
        if (!current_->gate_) current_->gate_.emplace();
    }
    const caliper::SourceGate* gate() const {
        return gate_ && !gate_->unavailable ? &*gate_ : nullptr;
    }
    bool has_status() const { return gate_.has_value() || live_compiled_ < live_total_; }

    std::optional<caliper::LoadStage> stage() const {
        const std::int64_t done = live_total_ > 0 ? live_compiled_ : prepared_;
        const std::int64_t total = live_total_ > 0 ? live_total_ : pieces_;
        if (done < total) {
            const std::int64_t remaining = total - done;
            const std::string reason = remaining == 1
                ? std::string("compiling 1 piece")
                : "compiling " + std::to_string(remaining) + " pieces";
            return caliper::LoadStage{caliper::LoadStageId::ui_compile, reason,
                                      caliper::LoadUnits{done, total}, reason};
        }
        if (stage_ && stage_->id != caliper::LoadStageId::frame) return stage_;
        if (stage_ && gate_ && gate_->sources.empty()) return stage_;
        if (!gate_ || gate_->unavailable) return {};
        auto stage = caliper::source_load_stage(*gate_);
        if (stage.id == caliper::LoadStageId::sources && !sources_.empty()) {
            // A shared binding counts once, even when two pieces read it.
            std::int64_t ready = 0, total = 0;
            for (const auto& [key, state] : sources_) {
                if (state == caliper::SourceState::unavailable) continue;
                ++total;
                if (state == caliper::SourceState::ready) ++ready;
            }
            if (total) stage.units = caliper::LoadUnits{ready, total};
        }
        return stage;
    }

private:
    void collect_sources(const std::map<std::string, caliper::SourceState>& sources) {
        for (const auto& [key, state] : sources) {
            auto& seen = sources_[key];
            seen = std::max(seen, state);
        }
    }

    inline static thread_local ViewLoading* current_ = nullptr;
    inline static thread_local Reports reports_;
    ViewLoading* previous_;
    bool project_, prepared_cold_piece_ = false;
    bool gate_held_ = false, stage_held_ = false;
    std::int64_t prepared_ = 0, pieces_ = 0;
    std::int64_t live_compiled_ = 0, live_total_ = 0;
    std::map<std::string, caliper::SourceState> sources_;
    std::optional<caliper::SourceGate> gate_;
    std::optional<caliper::LoadStage> stage_;
};

}  // namespace caliper_host
