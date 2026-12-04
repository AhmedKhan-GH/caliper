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
        submit_frame_ = -1;
    }

    void panel() { saw_panel_ = true; }
    void error_card() { error_ = true; }

    std::int64_t draw_start() {
        error_ = false;
        saw_panel_ = false;
        return first_draw_ ? caliper_load::now() : 0;
    }

    void drew(std::int64_t start) {
        if (start) {
            caliper_load::record("viewer.draw", instrument_, start, caliper_load::now());
            first_draw_ = false;
        }
    }

    void gate(bool waiting, bool unavailable, int frame) {
        if (!start_) return;
        const char* state = "view.ready";
        if (waiting) state = "view.loading";
        else if (unavailable) state = "view.unavailable";
        else if (error_) state = "view.error";
        else if (!saw_panel_) state = "view.empty";
        if (!state_ || std::string_view(state_) != state) {
            const auto end = caliper_load::now();
            caliper_load::record(state, instrument_, end, end);
            state_ = state;
        }
        submit_frame_ = !waiting && !unavailable && !error_ && saw_panel_ && !complete_ ? frame : -1;
    }

    void submitted(int frame) {
        if (submit_frame_ == frame) {
            caliper_load::record("first.frame", instrument_, start_, caliper_load::now());
            complete_ = true;
            submit_frame_ = -1;
        }
    }

private:
    std::string instrument_;
    const char* state_ = nullptr;
    std::int64_t start_ = 0;
    int submit_frame_ = -1;
    bool first_draw_ = false, complete_ = false, saw_panel_ = false, error_ = false;
};

inline LoadFrame& load_frame() {
    static thread_local LoadFrame trace;
    return trace;
}

}  // namespace caliper_host
