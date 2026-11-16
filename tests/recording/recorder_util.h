#pragma once
// recorder_util.h: a fake wall clock and the recorder options the recording
// tests share, and a loop that records a sample session.
#include "recording/recorder.h"
#include "sample_session.h"
#include "test_util.h"

#include <functional>
#include <memory>

namespace rectest {

struct Clock {
    std::shared_ptr<int64_t> now = std::make_shared<int64_t>(kT0);
    std::function<int64_t()> fn() const {
        auto p = now;
        return [p] { return *p; };
    }
};

inline caliper_rec::RecorderOptions test_options(const std::string& path, const Clock& clock) {
    caliper_rec::RecorderOptions o;
    o.path = path;
    o.software = "test";
    o.limit_bytes = kTestByteLimit;
    o.clock = clock.fn();
    return o;
}

// Records frames [from, to), advancing the clock to each frame's receive time.
inline void record_frames(caliper_rec::Recorder& r, const std::vector<SampleFrame>& frames, const Clock& clock,
                          size_t from = 0, size_t to = SIZE_MAX) {
    if (to > frames.size()) to = frames.size();
    for (size_t i = from; i < to && i < 100000; ++i) {
        *clock.now = frames[i].receive_ns;
        std::string err;
        REQUIRE_MESSAGE(r.record(frames[i].bytes.data(), frames[i].bytes.size(), frames[i].receive_ns, &err), err);
    }
}

}  // namespace rectest
