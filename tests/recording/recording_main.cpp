// The runner of caliper_recording_tests: doctest, then the suite's limit on
// what its tests wrote (test_util.h, account()).
#define DOCTEST_CONFIG_IMPLEMENT
#include <doctest/doctest.h>

#include "test_util.h"

#include <cstdio>

namespace rectest {
std::atomic<uint64_t> g_bytes_written{0};
}

int main(int argc, char** argv) {
    doctest::Context ctx(argc, argv);
    const int rc = ctx.run();
    if (ctx.shouldExit()) return rc;
    const uint64_t written = rectest::g_bytes_written.load();
    std::printf("caliper_recording_tests: the tests wrote %llu bytes in all (limit %llu)\n",
                (unsigned long long)written, (unsigned long long)rectest::kSuiteByteLimit);
    if (written > rectest::kSuiteByteLimit) {
        std::fprintf(stderr, "caliper_recording_tests: over the limit of bytes written\n");
        return 1;
    }
    return rc;
}
