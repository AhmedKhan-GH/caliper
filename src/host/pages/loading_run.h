#pragma once

#include <caliper_builder/session/run_control.h>

#include <optional>

namespace caliper_host {

// All loading cards drawn for this page share the attached run's state.
// Read it only if a card needs it, and at most once per frame.
class LoadingRun {
public:
    explicit LoadingRun(caliper_builder::RunControl* run) : run_(run), previous_(current_) { current_ = this; }
    ~LoadingRun() { current_ = previous_; }
    LoadingRun(const LoadingRun&) = delete;
    LoadingRun& operator=(const LoadingRun&) = delete;

    static const char* state() {
        const auto* live = snapshot();
        return live ? live->state.c_str() : "";
    }

    static const caliper_builder::RunState* snapshot() {
        if (!current_ || !current_->run_) return nullptr;
        if (!current_->state_) current_->state_ = current_->run_->state();
        return &*current_->state_;
    }

private:
    caliper_builder::RunControl* run_;
    LoadingRun* previous_;
    std::optional<caliper_builder::RunState> state_;
    inline static thread_local LoadingRun* current_ = nullptr;
};

}  // namespace caliper_host
