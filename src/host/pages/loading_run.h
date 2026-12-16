#pragma once

#include "pages/load_progress.h"
#include <caliper_builder/session/run_control.h>

#include <cstdint>
#include <optional>
#include <string>
#include <utility>

namespace caliper_live { class Attachment; }

namespace caliper_host {

struct RunSample {
    double value;
    std::optional<std::int64_t> step;
};

struct RunReadout {
    std::string state;
    std::optional<std::int64_t> step;
    std::optional<RunSample> accuracy, loss;
    // The incoming demo has a different ID. An attached stream can also report "starting".
    bool awaiting_attachment = false;
};

// All loading cards drawn for this page share the attached run's state.
// Read it at most once per frame when the page shares the desktop run.
// The current page can supply a replacement surface for its loading cards.
class LoadingRun {
public:
    explicit LoadingRun(caliper_builder::RunControl* run, std::optional<LoadSurface> instead = {})
        : run_(run), instead_(std::move(instead)), previous_(current_) { current_ = this; }
    LoadingRun(caliper_builder::RunControl* run, const caliper_live::Attachment& attachment,
               bool mnist_project, bool mnist_attachment, bool starting_demo = false);
    ~LoadingRun() { current_ = previous_; }
    LoadingRun(const LoadingRun&) = delete;
    LoadingRun& operator=(const LoadingRun&) = delete;

    static const char* state() {
        const auto* live = snapshot();
        return live ? live->state.c_str() : "";
    }

    static const LoadSurface* instead() { return current_ && current_->instead_ ? &*current_->instead_ : nullptr; }

    static const caliper_builder::RunState* snapshot() {
        if (!current_ || !current_->run_) return nullptr;
        auto* scope = desktop_frame();
        if (!scope || scope->run_ != current_->run_) scope = current_;
        if (!scope->state_) scope->state_ = scope->run_->state();
        return &*scope->state_;
    }

    static const RunReadout* readout() {
        const auto* frame = desktop_frame();
        return frame && frame->readout_ ? &*frame->readout_ : nullptr;
    }

    static bool mnist_project() {
        const auto* frame = desktop_frame();
        return frame && frame->mnist_project_;
    }

private:
    static LoadingRun* desktop_frame() {
        auto* frame = current_;
        while (frame && !frame->desktop_) frame = frame->previous_;
        return frame;
    }

    caliper_builder::RunControl* run_;
    std::optional<LoadSurface> instead_;
    LoadingRun* previous_;
    std::optional<caliper_builder::RunState> state_;
    std::optional<RunReadout> readout_;
    bool desktop_ = false;
    bool mnist_project_ = false;
    inline static thread_local LoadingRun* current_ = nullptr;
};

}  // namespace caliper_host
