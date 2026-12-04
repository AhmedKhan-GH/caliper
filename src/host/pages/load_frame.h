// Frame-thread state for one instrument load. The renderer submits the frame
// after the page collects the status of all its visible panels.
#pragma once

#include "../../builder/load_log.h"

namespace caliper_host {

class LoadFrame {
public:
    void begin(std::string_view id) {
        instrument_ = id;
        start_ = caliper_load::now();
        state_ = nullptr;
        first_draw_ = true;
        complete_ = false;
        submit_ = false;
    }

    std::int64_t draw_start() const {
        return first_draw_ ? caliper_load::now() : 0;
    }

    void drew(std::int64_t start) {
        if (start) {
            caliper_load::record("viewer.draw", instrument_, start, caliper_load::now());
            first_draw_ = false;
        }
    }

    void gate(bool waiting, bool unavailable) {
        if (!start_) return;
        const char* state = waiting ? "view.loading" : unavailable ? "view.unavailable" : "view.ready";
        if (!state_ || std::string_view(state_) != state) {
            const auto end = caliper_load::now();
            caliper_load::record(state, instrument_, end, end);
            state_ = state;
        }
        submit_ = !waiting && !unavailable && !complete_;
    }

    void submitted() {
        if (submit_) {
            caliper_load::record("first.frame", instrument_, start_, caliper_load::now());
            complete_ = true;
            submit_ = false;
        }
    }

private:
    std::string instrument_;
    const char* state_ = nullptr;
    std::int64_t start_ = 0;
    bool first_draw_ = false, complete_ = false, submit_ = false;
};

inline LoadFrame& load_frame() {
    static thread_local LoadFrame trace;
    return trace;
}

}  // namespace caliper_host
