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
        if (!current_ || !current_->run_) return "";
        if (!current_->state_) current_->state_ = current_->run_->state().state;
        return current_->state_->c_str();
    }

private:
    caliper_builder::RunControl* run_;
    LoadingRun* previous_;
    std::optional<std::string> state_;
    inline static thread_local LoadingRun* current_ = nullptr;
};

}  // namespace caliper_host
