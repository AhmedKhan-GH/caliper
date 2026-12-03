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

}  // namespace caliper_ui
