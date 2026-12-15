#pragma once

#include "pages/load_progress.h"
#include <caliper_builder/source_gate.h>

#include <algorithm>
#include <cmath>
#include <cstdio>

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
    struct PanelRunStage {
        caliper::LoadStage stage{caliper::LoadStageId::data, {}};
        double elapsed_s = -1.0;
        bool active_run = false;
    };

    class PanelScope {
    public:
        explicit PanelScope(const PanelRunStage* run_stage = nullptr);
        ~PanelScope();
        PanelScope(const PanelScope&) = delete;
        PanelScope& operator=(const PanelScope&) = delete;

        bool drew_loading_surface() const { return drew_loading_surface_; }

    private:
        friend class ViewLoading;
        PanelScope* previous_;
        const PanelRunStage* run_stage_;
        bool drew_loading_surface_ = false;
    };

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
    static const PanelRunStage* panel_run_stage() {
        return current_panel_ ? current_panel_->run_stage_ : nullptr;
    }
    static void note_panel_loading_surface() {
        if (current_panel_) current_panel_->drew_loading_surface_ = true;
    }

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
    inline static thread_local PanelScope* current_panel_ = nullptr;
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

inline ViewLoading::PanelScope::PanelScope(const PanelRunStage* run_stage)
    : previous_(ViewLoading::current_panel_), run_stage_(run_stage) {
    ViewLoading::current_panel_ = this;
}

inline ViewLoading::PanelScope::~PanelScope() {
    ViewLoading::current_panel_ = previous_;
}

inline std::string format_panel_run_reason(const ViewLoading::PanelRunStage& rs) {
    std::string base;
    if (!rs.stage.detail.empty()) {
        base = rs.stage.detail;
    } else if (rs.stage.units && rs.stage.units->total > 0 &&
               rs.stage.label.find('(') == std::string::npos &&
               rs.stage.label.find('/') == std::string::npos) {
        base = rs.stage.description();
    } else {
        base = rs.stage.label;
    }
    if (std::isfinite(rs.elapsed_s) && rs.elapsed_s >= 0.0) {
        char buf[48];
        const double rounded_tenths = std::round(rs.elapsed_s * 10.0) / 10.0;
        if (rounded_tenths < 60.0) {
            std::snprintf(buf, sizeof buf, "%.1f s", rounded_tenths);
        } else {
            const long long total = static_cast<long long>(std::floor(std::min(rounded_tenths, 1e12)));
            std::snprintf(buf, sizeof buf, "%lldm %02llds", total / 60, total % 60);
        }
        return base.empty() ? std::string(buf) : (base + " \xC2\xB7 " + buf);
    }
    return base;
}

}  // namespace caliper_host
