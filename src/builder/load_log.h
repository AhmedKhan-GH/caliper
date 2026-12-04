// Native load diagnostics. Local producers and the viewer share a monotonic clock.
#pragma once

#include "../host/env_gen.h"

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <string_view>
#include <thread>
#include <functional>
#ifdef _WIN32
#include <process.h>
#else
#include <unistd.h>
#endif
#ifdef __APPLE__
#include <time.h>
#endif

namespace caliper_load {

inline std::FILE* const file = []() -> std::FILE* {
#ifndef __EMSCRIPTEN__
    const char* path = std::getenv(caliper_env::kLoadLog);
    if (path && *path) {
        if (auto* f = std::fopen(path, "ab")) {
            std::setvbuf(f, nullptr, _IONBF, 0);
            return f;
        }
    }
#endif
    return nullptr;
}();

inline std::int64_t now() {
#ifdef __APPLE__
    // The same clock as Python's time.monotonic_ns() and the SNAPSHOT stamp.
    return static_cast<std::int64_t>(clock_gettime_nsec_np(CLOCK_UPTIME_RAW));
#else
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
#endif
}

inline void record(std::string_view stage, std::string_view item, std::int64_t start,
                   std::int64_t end, std::int64_t step = -1) {
#ifdef _WIN32
    const auto pid = _getpid();
#else
    const auto pid = getpid();
#endif
    static thread_local const auto thread = std::hash<std::thread::id>{}(std::this_thread::get_id());
    std::string row(stage);
    row += '\t';
    for (char c : item) row += c == '\t' || c == '\n' || c == '\r' ? ' ' : c;
    row += '\t' + std::to_string(start) + '\t' + std::to_string(end) + '\t' + std::to_string(step);
    row += '\t' + std::to_string(pid) + '\t' + std::to_string(thread) + '\n';
    std::fwrite(row.data(), 1, row.size(), file);
}

struct Span {
    std::string_view stage, item;
    std::int64_t start = file ? now() : 0;
    void finish() {
        if (start) {
            record(stage, item, start, now());
            start = 0;
        }
    }
    ~Span() { finish(); }
};

}  // namespace caliper_load
