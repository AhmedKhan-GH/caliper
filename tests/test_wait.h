#pragma once
// The bound of a wait in a test, under a sanitizer.
//
// A sanitizer build runs a test many times slower than a release build. A wait of a test (a poll
// until a deadline, a wait for a child process) is a hang guard, as the test's CTest TIMEOUT is.
// Thus a wait takes the same factor: CALIPER_TEST_TIMEOUT_SCALE. The top CMakeLists.txt defines it
// for the targets of the main build when the factor is not 1 (tools/sanitize.sh configures 4). The
// factor is 1 in every other build, and in a separate project such as python/netio.
//
// A helper that waits applies scaled_wait() to its bound where it computes its deadline. Thus the
// call sites keep their bounds as written for a release build.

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
