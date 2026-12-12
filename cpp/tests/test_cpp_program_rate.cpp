// The own rate of a GPU program in the C++ SDK (cpp/src/program_rate.h): the same rule as the Python
// library's (python/tests/test_programs.py), on given pass times.
#include <doctest/doctest.h>

#include "program_rate.h"

#include <deque>
#include <limits>

namespace cd = caliper::detail;

TEST_CASE("program rate: a slow program waits for 3 passes, then runs one pass in ceil(median / time_ms)") {
    std::deque<double> pass_ms;
    CHECK(cd::own_every(pass_ms, 4.0, 10000) == 1);
    pass_ms = {9.0};                          // one cold first pass decides nothing
    CHECK(cd::own_every(pass_ms, 4.0, 10000) == 1);
    pass_ms = {9.0, 9.0};
    CHECK(cd::own_every(pass_ms, 4.0, 10000) == 1);
    pass_ms = {9.0, 9.0, 9.0};                // the median of 3: ceil(9 / 4) = 3
    CHECK(cd::own_every(pass_ms, 4.0, 10000) == 3);
    pass_ms = {9.0, 9.0, 1.0};                // one fast pass does not move the median
    CHECK(cd::own_every(pass_ms, 4.0, 10000) == 3);
    pass_ms = {9.0, 1.0, 1.0};                // two of three within the wish: the rate comes back
    CHECK(cd::own_every(pass_ms, 4.0, 10000) == 1);
}

TEST_CASE("program rate: a cold first pass alone never lowers the rate") {
    const std::deque<double> pass_ms = {500.0, 1.0, 1.0};
    CHECK(cd::own_every(pass_ms, 4.0, 10000) == 1);
}

TEST_CASE("program rate: no stated time_ms is no wish, and the rate is bounded by every_max") {
    const std::deque<double> slow = {500.0, 500.0, 500.0};
    CHECK(cd::own_every(slow, 0.0, 10000) == 1);
    CHECK(cd::own_every(slow, 0.01, 10000) == 10000);   // 50,000 is above the bound
    CHECK(cd::own_every(slow, std::numeric_limits<double>::denorm_min(), 10000) == 10000);
}
