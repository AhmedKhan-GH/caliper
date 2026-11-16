#pragma once
// sample_session.h: a small synthetic session with every kind a recording
// stores, for the recording tests: VIEWS with step, time and a timeline of the
// script's own, CONTROLS, heatmaps (one of them large enough to go raw into a
// chunk of its own), an image, points, a histogram, bars, a series with a stamp
// per value, a text log, and a scene with entity parts, entity transforms, a
// class table, clears and static items. Its size is bounded by its step count,
// which the callers keep small.
#include "test_util.h"

#include <cstdint>
#include <string>
#include <vector>

namespace rectest {

struct SampleFrame {
    std::vector<uint8_t> bytes;
    int64_t receive_ns = 0;
};

constexpr int64_t kT0 = 1763200000000000000ll;   // the session's start, ns since the epoch
constexpr int kMaxSampleSteps = 400;             // a bound in the code, whatever the caller asks

// The frames of `steps` training steps, in the order a recorder receives them.
// `large_every` > 0 adds a big_rows x 136 heatmap every that many steps: 69,632 bytes of
// data with the default 128 rows, at least 64 KiB, so that it goes raw into a chunk of its own.
inline std::vector<SampleFrame> sample_session(int steps, int large_every = 5, int big_rows = 128) {
    if (steps > kMaxSampleSteps) steps = kMaxSampleSteps;
    if (big_rows < 1 || big_rows > 128) big_rows = 128;
    std::vector<SampleFrame> out;
    auto add = [&](std::vector<uint8_t> f, int64_t t) { out.push_back(SampleFrame{std::move(f), t}); };
    int64_t t = kT0;
    add(views_frame({{"loss", CALIPER_NET_KIND_SERIES},
                     {"weights", CALIPER_NET_KIND_HEATMAP},
                     {"big", CALIPER_NET_KIND_HEATMAP},
                     {"sample", CALIPER_NET_KIND_IMAGE},
                     {"embed", CALIPER_NET_KIND_POINTS},
                     {"grads", CALIPER_NET_KIND_HISTOGRAM},
                     {"classes", caliper_rec::kKindBars},
                     {"log", caliper_rec::kKindText},
                     {"world", CALIPER_NET_KIND_SCENE}},
                    {timeline("episode", "sequence", false)}),
        t);
    add(controls_frame("running", Stamp::none()), t);
    // The scene's setup: a reset, a static floor, a static class table.
    add(scene_clear_frame("world", "", 0, true, {}, true, Stamp::fixed()), t);
    add(scene_update_frame("world", "floor", "mesh", 1, std::vector<float>(36, 0.25f), Stamp::fixed()), t);
    add(scene_classes_frame("world", 2, Stamp::fixed()), t);
    uint64_t seq = 3;
    TextBuf tb;
    for (int s = 0; s < steps; ++s) {
        t += 10000000;   // 10 ms a step
        const int64_t episode = s / 7;
        auto stamp = [&](int64_t time) {
            Stamp st;
            st.values = {s, time, episode};
            return st;
        };
        // A series value per step, two values every 5 steps.
        {
            std::vector<float> v{1.0f / (1 + s)};
            std::vector<int64_t> rows{s, t};
            if (s % 5 == 4) {
                v.push_back(0.5f / (1 + s));
                rows.push_back(s);
                rows.push_back(t + 1);
            }
            add(series_frame("loss", (uint64_t)s, v, rows), t);
        }
        // A small heatmap every step.
        {
            std::vector<float> d(8 * 8);
            for (size_t i = 0; i < d.size(); ++i) d[i] = (float)(s * 100 + (int)i);
            add(snapshot_frame("weights", CALIPER_NET_KIND_HEATMAP, (uint64_t)s, d, {8, 8}, stamp(t)), t + 5);
        }
        if (large_every > 0 && s % large_every == 0) {
            std::vector<float> d((size_t)big_rows * 136);
            for (size_t i = 0; i < d.size(); ++i) d[i] = (float)((s + 1) * (int)(i % 977));
            add(snapshot_frame("big", CALIPER_NET_KIND_HEATMAP, (uint64_t)s, d, {big_rows, 136}, stamp(t)), t + 6);
        }
        if (s % 3 == 0) {
            std::vector<float> img(4 * 4 * 4 / 4, 0.0f);   // the image's bytes, packed four to a float
            add(snapshot_frame("sample", CALIPER_NET_KIND_IMAGE, (uint64_t)s, img, {4, 4}, stamp(t)), t + 7);
            std::vector<float> pts(30, (float)s);
            add(snapshot_frame("embed", CALIPER_NET_KIND_POINTS, (uint64_t)s, pts, {10, 3}, stamp(t)), t + 8);
            std::vector<float> h(16, (float)s);
            add(snapshot_frame("grads", CALIPER_NET_KIND_HISTOGRAM, (uint64_t)s, h, {16}, stamp(t)), t + 9);
            std::vector<float> b(5, (float)s);
            add(snapshot_frame("classes", caliper_rec::kKindBars, (uint64_t)s, b, {5}, stamp(t)), t + 9);
        }
        if (s % 4 == 0) add(text_frame("log", (uint64_t)s / 4, {"step " + std::to_string(s)}, stamp(t), tb), t + 2);
        // The scene: the robot's links move every step, the arm's mesh every 2.
        {
            std::vector<float> m(32, 0.0f);
            m[0] = m[5] = m[10] = m[15] = 1.0f;
            m[12] = (float)s;
            m[16] = m[21] = m[26] = m[31] = 1.0f;
            add(scene_transforms_frame("world", {"robot", "robot/arm"}, seq++, m, stamp(t)), t + 3);
        }
        if (s % 2 == 0)
            add(scene_update_frame("world", "robot/arm", "mesh", seq++, std::vector<float>(9, (float)s), stamp(t)), t + 4);
        add(scene_update_frame("world", "robot/arm/tip", "points", seq++, std::vector<float>(6, (float)s), stamp(t)),
            t + 4);
        if (s % 11 == 10) add(scene_clear_frame("world", "robot/arm", seq++, true, {}, false, stamp(t)), t + 4);
        if (s % 13 == 12) add(scene_classes_frame("world", seq++, stamp(t)), t + 4);
        if (s % 9 == 8) add(controls_frame(s % 18 == 17 ? "paused" : "running", stamp(t)), t + 5);
    }
    return out;
}

}  // namespace rectest
