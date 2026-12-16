#pragma once

#include "pages/load_progress.h"
#include <caliper_builder/session/run_control.h>

#include <optional>

namespace caliper_host {

// All loading cards drawn for this page share the attached run's state.
// Read it only if a card needs it, and at most once per frame.
// A page can also give the one surface that every loading card shows instead of its own, as Caliper Web's
// page does for an instrument that the app does not have open (web/wasm/src/page_runtime.cpp).
class LoadingRun {
public:
    explicit LoadingRun(caliper_builder::RunControl* run, std::optional<LoadSurface> instead = {})
        : run_(run), instead_(std::move(instead)), previous_(current_) { current_ = this; }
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
        if (!current_->state_) current_->state_ = current_->run_->state();
        return &*current_->state_;
    }

private:
    caliper_builder::RunControl* run_;
    std::optional<LoadSurface> instead_;
    LoadingRun* previous_;
    std::optional<caliper_builder::RunState> state_;
    inline static thread_local LoadingRun* current_ = nullptr;
};

}  // namespace caliper_host
