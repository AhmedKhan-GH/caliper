#pragma once
// Factor for existing waits in tests.
//
// The default factor for scaled_wait() is 1. tools/sanitize.sh sets it to 4.
// This factor applies only to waits that call scaled_wait().
// CTest entries use TIMEOUT 0 to disable the CTest timeout.
//
// For new and changed tests, wait for the event that proves the behavior.

#ifndef CALIPER_TEST_TIMEOUT_SCALE
#define CALIPER_TEST_TIMEOUT_SCALE 1
#endif

namespace caliper_test {

constexpr int kWaitScale = CALIPER_TEST_TIMEOUT_SCALE;

// `bound` is a count of milliseconds or seconds, or a std::chrono duration.
template <typename T>
constexpr T scaled_wait(T bound) {
    return bound * kWaitScale;
}

}   // namespace caliper_test
