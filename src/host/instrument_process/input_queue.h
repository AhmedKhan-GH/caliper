#pragma once

#include "protocol.h"
#include <cstddef>
#include <vector>

namespace caliper_surface {

// Estimate for one frame's input burst. See registry/limits.toml.
// One batch can wait for the child while the next batch collects input.
inline constexpr std::size_t kFrameInputLimit = 256;

class InputQueue {
public:
    void push(Request request) {
        if (overflow_) return;
        if (request.kind == Kind::pointer && !events_.empty() && events_.back().kind == Kind::pointer) {
            events_.back() = request;
        } else if (events_.size() < kFrameInputLimit) {
            events_.push_back(request);
        } else {
            reset();
        }
    }

    // A release may be among the discarded edges. Reset both devices before
    // the child handles another batch, including input already queued by ImGui.
    void reset() {
        events_.clear();
        overflow_ = true;
    }

    void geometry_changed() {
        events_.clear();
        overflow_ = false;
        reset_before_ = true;
    }

    void append_to(std::vector<Request>& batch, bool geometry_matches = true) {
        if (overflow_ || reset_before_) batch.push_back({Kind::reset_input});
        if (geometry_matches) {
            batch.insert(batch.end(), events_.begin(), events_.end());
            events_.clear();
        }
        overflow_ = false;
        reset_before_ = false;
    }

    bool overflowed() const { return overflow_; }

private:
    std::vector<Request> events_;
    bool overflow_ = false;
    bool reset_before_ = false;
};

} // namespace caliper_surface
