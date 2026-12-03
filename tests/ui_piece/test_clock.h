#pragma once

#include "../../src/host/ui_piece/ui_clock.h"

struct ScopedUiClock {
    caliper_ui::UiClock::Now previous = caliper_ui::UiClock::override_now();
    std::chrono::steady_clock::time_point time{};
    std::chrono::milliseconds tick{0};

    explicit ScopedUiClock(int tick_ms = 0) : tick(tick_ms) {
        caliper_ui::UiClock::override_now() = [this] {
            const auto current = time;
            time += tick;
            return current;
        };
    }
    ~ScopedUiClock() { caliper_ui::UiClock::override_now() = std::move(previous); }
    void advance(int ms) { time += std::chrono::milliseconds(ms); }
};
