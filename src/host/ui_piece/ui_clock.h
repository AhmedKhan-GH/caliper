#pragma once

#include <chrono>
#include <cstdlib>
#include <functional>
#if defined(__EMSCRIPTEN__)
#include <emscripten.h>
#endif

namespace caliper_ui {

// This clock measures budget costs only: the watchdog, host draw time, and frame quality.
// Input, animation, and asynchronous progress use their own clocks in native and WebAssembly builds.
struct UiClock {
    using Clock = std::chrono::steady_clock;
    using Now = std::function<Clock::time_point()>;

    static Now& override_now() {
        static thread_local Now fn;
        return fn;
    }

    static Clock::time_point now() {
        if (auto& fn = override_now()) return fn();
        static const bool fixed = [] {
#if defined(__EMSCRIPTEN__)
            if (EM_ASM_INT({ return globalThis.__caliperTestUiClock === true; })) return true;
#endif
            const char* value = std::getenv("CALIPER_TEST_UI_CLOCK");
            return value && value[0] == '1';
        }();
        return fixed ? Clock::time_point{} : Clock::now();
    }
};

// Optional test-only virtual clock for UiLivePanel::draw's display-frame wait loop.
// Null by default in production and standard tests so UiClock::override_now() never
// interferes with live-panel wait deadlines.
struct UiLiveWaitClock {
    using Clock = std::chrono::steady_clock;

    std::function<Clock::time_point()> now;
    Clock::duration await_grace = std::chrono::seconds(5);
    std::function<bool(Clock::duration remaining_budget)> on_await;

    static UiLiveWaitClock*& current() {
        static thread_local UiLiveWaitClock* hook = nullptr;
        return hook;
    }
};

}  // namespace caliper_ui
