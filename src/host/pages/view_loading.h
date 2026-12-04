#pragma once

#include <caliper_builder/source_gate.h>

#include <optional>

namespace caliper_host {

// Collect the first loading card that a visible panel actually draws. A panel
// that can display a complete retained frame does not draw a loading card.
class ViewLoading {
public:
    explicit ViewLoading(bool collect) : previous_(current_) {
        current_ = collect ? this : nullptr;
    }
    ~ViewLoading() {
        current_ = previous_;
        if (gate_) observe(*gate_);
    }
    ViewLoading(const ViewLoading&) = delete;
    ViewLoading& operator=(const ViewLoading&) = delete;

    static void observe(const caliper::SourceGate& gate) {
        if (current_ && (!current_->gate_ || current_->gate_->unavailable)) current_->gate_ = gate;
    }
    // An unavailable source already has a complete, actionable empty state.
    const caliper::SourceGate* gate() const {
        return gate_ && !gate_->unavailable ? &*gate_ : nullptr;
    }
    bool has_status() const { return gate_.has_value(); }

private:
    inline static thread_local ViewLoading* current_ = nullptr;
    ViewLoading* previous_;
    std::optional<caliper::SourceGate> gate_;
};

}  // namespace caliper_host
