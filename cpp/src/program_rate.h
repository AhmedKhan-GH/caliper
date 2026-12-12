// program_rate.h: the own rate of a GPU program from the GPU times of its passes
// (docs/agents/gpu-programs.md, the stated time_ms). The Python library keeps the same rule in
// python/caliper/_programs_cadence.py (_note_pass_time).
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <vector>

namespace caliper::detail {

// The passes in the median of a program's own rate: the smallest odd median that one slow pass
// cannot move (python/caliper/_programs.py, PACED_SAMPLES).
inline constexpr std::size_t kPacedSamples = 3;

// The median of `xs`, which is not empty.
inline double median_of(const std::deque<double>& xs) {
    std::vector<double> s(xs.begin(), xs.end());
    std::sort(s.begin(), s.end());
    const std::size_t n = s.size();
    return n % 2 ? s[n / 2] : (s[n / 2 - 1] + s[n / 2]) / 2.0;
}

// The own rate of a program whose stated time_ms is `time_ms` (0 when it states none), after the GPU
// times of its last passes `pass_ms`: one pass in the returned number. From its kPacedSamples-th pass
// on, that is ceil(median / time_ms), at least 1 and at most `every_max`; before, and without a stated
// time_ms, 1.
inline std::uint32_t own_every(const std::deque<double>& pass_ms, double time_ms, std::uint32_t every_max) {
    if (!(time_ms > 0) || pass_ms.size() < kPacedSamples) return 1;
    const double q = median_of(pass_ms) / time_ms;
    if (!std::isfinite(q) || q >= double(every_max)) return every_max;
    return std::max<std::uint32_t>(1, static_cast<std::uint32_t>(std::ceil(q)));
}

}  // namespace caliper::detail
