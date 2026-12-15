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

struct ScopedLiveWaitClock {
    caliper_ui::UiLiveWaitClock* previous = caliper_ui::UiLiveWaitClock::current();
    caliper_ui::UiLiveWaitClock clock;
    std::chrono::steady_clock::time_point time{};

    explicit ScopedLiveWaitClock(
        std::chrono::steady_clock::duration await_grace = std::chrono::seconds(5)) {
        clock.now = [this] { return time; };
        clock.await_grace = await_grace;
        caliper_ui::UiLiveWaitClock::current() = &clock;
    }

    ~ScopedLiveWaitClock() { caliper_ui::UiLiveWaitClock::current() = previous; }

    void advance(int ms) { time += std::chrono::milliseconds(ms); }
    void advance(std::chrono::steady_clock::duration delta) { time += delta; }
};
