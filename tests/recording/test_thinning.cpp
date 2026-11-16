// Thinning and the budget: the band rule, compaction of closed segments that
// keeps every item that is never thinned and leaves keyframes valid, and the
// later steps when the budget is still exceeded.
#include "recorder_util.h"
#include "recording/recording_reader.h"
#include "recording/thinning.h"

#include <doctest/doctest.h>

#include <cstring>
#include <map>

using namespace caliper_rec;
using namespace rectest;

TEST_CASE("the band rule keeps about h items a band and only ever removes" * doctest::timeout(60)) {
    CHECK(thinning_band(99, 100, 8) == 0);
    CHECK(thinning_band(92, 100, 8) == 0);    // age 7
    CHECK(thinning_band(91, 100, 8) == 1);    // age 8 = 8 * (2^1 - 1)
    CHECK(thinning_band(76, 100, 8) == 1);    // age 23
    CHECK(thinning_band(75, 100, 8) == 2);    // age 24 = 8 * (2^2 - 1)
    // The design's examples, h = 1,024: about h * (B + 1) items, at most that.
    const uint64_t k72 = thinning_kept(72000, 1024), k1m = thinning_kept(1000000, 1024);
    MESSAGE("72,000 keep " << k72 << ", 1,000,000 keep " << k1m);
    CHECK(k72 == 6261);
    CHECK(k72 <= 7 * 1024);
    CHECK(k1m == 10148);
    CHECK(k1m <= 10 * 1024);
    // Only ever removes: an item that a count of N removes stays removed at every larger count.
    for (uint64_t h : {1, 2, 3, 8, 16}) {
        for (uint64_t N = 1; N < 400; ++N)
            for (uint64_t n = 0; n < N; ++n)
                if (!thinning_keeps(n, N, h)) CHECK_FALSE(thinning_keeps(n, N + 1, h));
        CHECK(thinning_keeps(0, 1000000, h));   // the first item stays
    }
    Entry e;
    e.type = CALIPER_NET_MSG_SNAPSHOT;
    CHECK(thinnable(e));
    e.flags = kFlagStatic;
    CHECK_FALSE(thinnable(e));
    e.type = CALIPER_NET_MSG_SCENE_UPDATE;
    e.flags = 0;
    CHECK(thinnable(e));
    e.flags = kFlagReturns;
    CHECK_FALSE(thinnable(e));
    for (uint16_t t : {(uint16_t)CALIPER_NET_MSG_SERIES, kMsgText, kMsgSceneTransforms, kMsgSceneClasses,
                       (uint16_t)CALIPER_NET_MSG_SCENE_CLEAR, (uint16_t)CALIPER_NET_MSG_VIEWS,
                       (uint16_t)CALIPER_NET_MSG_CONTROLS}) {
        Entry x;
        x.type = t;
        CHECK_FALSE(thinnable(x));
    }
}

TEST_CASE("at its budget a recording compacts closed segments and keeps what is never thinned" * doctest::timeout(120)) {
    TestDir dir("compaction");
    Clock clock;
    const std::string path = dir.file("run.mcap");
    RecorderOptions o = test_options(path, clock);
    o.budget = 600u << 10;      // segments of 150 KiB, a quarter of it
    o.horizon = 8;
    o.sync_seconds = 0.1;
    o.keyframes.items = 16;
    std::string err;
    auto rec = Recorder::create(o, &err);
    REQUIRE_MESSAGE(rec, err);
    const auto frames = sample_session(150, 5);
    record_frames(*rec, frames, clock);
    REQUIRE(rec->close(&err));
    const RecorderStats st = rec->stats();
    account(st.written);
    MESSAGE(st.segments << " segments, " << st.compactions << " compactions, " << st.thinned << " items thinned, "
                        << dir.bytes() << " bytes on disk, horizon " << st.horizon);
    for (const auto& line : st.status) MESSAGE(line);
    CHECK(st.compactions >= 1);
    CHECK(st.thinned >= 1);

    auto r = Recording::open(path, OpenOptions(), &err);
    REQUIRE_MESSAGE(r, err);
    CHECK(r->state() == Recording::State::kComplete);
    Manifest m;
    REQUIRE(Manifest::read(join_path(path, kManifestName), &m, &err));
    uint64_t compacted = 0;
    for (const auto& s : m.segments) {
        compacted += s.compactions;
        auto seg = SegmentReader::open(join_path(path, s.file), SegmentReader::Options(), &err);
        REQUIRE(seg);
        CHECK(seg->file_size() == s.bytes);
        CHECK(seg->index().entries.size() == s.items);
    }
    CHECK(compacted == st.compactions);
    // Every kept item is its frame byte for byte; everything never thinned is there; each
    // thinnable channel keeps its first item.
    std::map<uint16_t, bool> first_kept;
    size_t never_thinned = 0, never_thinned_kept = 0;
    for (size_t i = 0; i < frames.size(); ++i) {
        FrameInfo info;
        REQUIRE(describe_frame(frames[i].bytes.data(), frames[i].bytes.size(), &info, &err));
        const int64_t at = r->find_item(i);
        // Whether thinning could take it: a returning update (kFlagReturns) is never thinned.
        bool thin = !(info.flags & kFlagStatic) &&
                    (info.item == ItemKind::kSnapshot || info.item == ItemKind::kSceneUpdate);
        if (at >= 0 && (r->item((size_t)at).entry.flags & kFlagReturns)) thin = false;
        if (!thin) {
            ++never_thinned;
            if (at >= 0) ++never_thinned_kept;
        }
        if (at < 0) continue;
        FrameRef f;
        REQUIRE(r->frame((size_t)at, &f, &err));
        REQUIRE(f.size == frames[i].bytes.size());
        CHECK(std::memcmp(f.data, frames[i].bytes.data(), f.size) == 0);
        const Entry& e = r->item((size_t)at).entry;
        if (thin && e.ordinal == 0) first_kept[e.channel] = true;
    }
    CHECK(never_thinned_kept == never_thinned);
    CHECK(r->size() + st.thinned == frames.size());
    for (const auto& c : r->channels())
        if (c.role == "view" && c.kind != "series" && c.kind != "text") CHECK(first_kept[c.id]);
    // Thinning never invalidates a keyframe: the keyframes' states equal a full replay.
    const ChannelDef* world = r->view("world");
    REQUIRE(world);
    int with_kf = 0;
    for (int64_t v = -1; v <= 151; v += 2) {
        const SceneState a = r->scene_state(world->id, 0, v);
        CHECK(a == r->scene_state_by_replay(world->id, 0, v));
        if (a.used_keyframe) ++with_kf;
    }
    CHECK(with_kf > 0);
}

TEST_CASE("past compaction the budget drops the oldest snapshots, then stops them" * doctest::timeout(120)) {
    TestDir dir("budget-steps");
    Clock clock;
    const std::string path = dir.file("run.mcap");
    RecorderOptions o = test_options(path, clock);
    o.budget = 160u << 10;      // segments of 40 KiB
    o.horizon = 64;
    o.sync = SyncMode::kCommit; // a commit point, and a budget step, at every chunk close
    std::string err;
    auto rec = Recorder::create(o, &err);
    REQUIRE_MESSAGE(rec, err);
    const auto frames = sample_session(200, 4);
    size_t refused = 0;
    for (size_t i = 0; i < frames.size() && i < 100000; ++i) {
        *clock.now = frames[i].receive_ns;
        RecorderError code = RecorderError::kNone;
        if (!rec->record(frames[i].bytes.data(), frames[i].bytes.size(), frames[i].receive_ns, &err, &code)) {
            REQUIRE(code == RecorderError::kLimit);
            ++refused;
        }
    }
    REQUIRE(rec->close(&err));
    const RecorderStats st = rec->stats();
    account(st.written);
    for (const auto& line : st.status) MESSAGE(line);
    MESSAGE(st.compactions << " compactions, horizon " << st.horizon << ", " << st.dropped_budget << " refused");
    CHECK(st.horizon == 16);
    CHECK(st.dropped_budget == refused);
    CHECK(refused > 0);
    bool dropped_oldest = false, stopped = false;
    for (const auto& line : st.status) {
        if (line.find("oldest snapshots") != std::string::npos) dropped_oldest = true;
        if (line.find("no longer recorded") != std::string::npos) stopped = true;
    }
    CHECK(dropped_oldest);
    CHECK(stopped);
    // Series values were recorded to the end.
    auto r = Recording::open(path, OpenOptions(), &err);
    REQUIRE_MESSAGE(r, err);
    const ChannelDef* loss = r->view("loss");
    REQUIRE(loss);
    auto last = r->latest_at(loss->id, 0, 1000);
    REQUIRE(last);
    CHECK(r->item(*last).entry.stamp[0] == 199);
}
