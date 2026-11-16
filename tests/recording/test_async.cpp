// The recorder on its own thread: a full queue replaces, reserves and drops as
// stated and never blocks the producer; flush and stop reach commit points
// with counted durability calls; compaction beside the writer brings a fast
// recording within its budget.
#include "recorder_util.h"
#include "recording/async_recorder.h"
#include "recording/recording_reader.h"

#include <doctest/doctest.h>

#include <atomic>
#include <cstring>

using namespace caliper_rec;
using namespace rectest;

namespace {

// A wall clock the writer thread may read while the test sets it.
struct AtomicClock {
    std::shared_ptr<std::atomic<int64_t>> now = std::make_shared<std::atomic<int64_t>>(kT0);
    std::function<int64_t()> fn() const {
        auto p = now;
        return [p] { return p->load(); };
    }
};

RecorderOptions async_options(const std::string& path, const AtomicClock& clock) {
    RecorderOptions o;
    o.path = path;
    o.software = "test";
    o.limit_bytes = kTestByteLimit;
    o.clock = clock.fn();
    o.sync_seconds = 3600;   // commits come from the test, the close and roll-overs
    return o;
}

constexpr int64_t kSecond = 1000000000;

}  // namespace

TEST_CASE("a full queue replaces pending snapshots, reserves structural items and drops the rest" *
          doctest::timeout(60)) {
    TestDir dir("async-queue");
    AtomicClock clock;
    const std::string path = dir.file("run.mcap");
    AsyncOptions ao;
    ao.queue_bytes = 16u << 10;
    ao.reserve_bytes = 4u << 10;
    std::string err;
    auto rec = AsyncRecorder::start(async_options(path, clock), ao, &err);
    REQUIRE_MESSAGE(rec, err);
    rec->pause_writer_for_tests(true);

    auto views = views_frame({{"weights", CALIPER_NET_KIND_HEATMAP},
                              {"grads", CALIPER_NET_KIND_HEATMAP},
                              {"loss", CALIPER_NET_KIND_SERIES},
                              {"world", CALIPER_NET_KIND_SCENE}});
    CHECK(rec->push(views, kT0) == PushResult::kQueued);
    // Snapshots of one view until the queue is full. With the writer paused, every
    // push must return, which is what "never blocks the producer" means here.
    std::vector<std::vector<uint8_t>> weights;
    int queued = 0, replaced = 0;
    for (int s = 0; s < 200; ++s) {
        std::vector<float> d(64, (float)s);
        weights.push_back(snapshot_frame("weights", CALIPER_NET_KIND_HEATMAP, (uint64_t)s, d, {8, 8},
                                         Stamp::at(s, kT0 + s)));
        const PushResult r = rec->push(weights.back(), kT0 + s);
        REQUIRE((r == PushResult::kQueued || r == PushResult::kReplaced));
        if (r == PushResult::kQueued) ++queued;
        if (r == PushResult::kReplaced) ++replaced;
    }
    CHECK(queued > 10);
    CHECK(replaced == 200 - queued);
    // A snapshot of a view with nothing pending, and a series value, are dropped.
    CHECK(rec->push(snapshot_frame("grads", CALIPER_NET_KIND_HEATMAP, 0, std::vector<float>(64, 1.f), {8, 8},
                                   Stamp::at(1, kT0)),
                    kT0) == PushResult::kDropped);
    // The series frame is larger than a snapshot, so it cannot fit in the room the snapshots left.
    std::vector<float> values(100, 0.5f);
    std::vector<int64_t> rows;
    for (int k = 0; k < 100; ++k) {
        rows.push_back(k);
        rows.push_back(kT0 + k);
    }
    CHECK(rec->push(series_frame("loss", 0, values, rows), kT0) == PushResult::kDropped);
    // A clear goes into the reserve; a frame a recording does not store is refused.
    CHECK(rec->push(scene_clear_frame("world", "robot", 1, true, {}, false, Stamp::at(2, kT0 + 2)), kT0) ==
          PushResult::kQueued);
    Json ping = Json::object();
    ping.set("nonce", 1);
    CHECK(rec->push(encode(CALIPER_NET_MSG_PING, ping, {}), kT0) == PushResult::kRefused);
    QueueStats qs = rec->queue_stats();
    CHECK(qs.queued_bytes <= ao.queue_bytes + ao.reserve_bytes);
    CHECK(qs.dropped == 2);
    CHECK(qs.dropped_by_kind["series"] == 1);
    CHECK(qs.dropped_by_kind["snapshot"] == 1);
    CHECK(qs.replaced == (uint64_t)replaced);
    CHECK(qs.refused == 1);
    CHECK(qs.recorded == 0);

    rec->pause_writer_for_tests(false);
    REQUIRE_MESSAGE(rec->flush(&err), err);
    REQUIRE(rec->stop(&err));
    account(rec->recorder_stats().written);
    CHECK(rec->push(views, kT0) == PushResult::kStopped);

    auto r = Recording::open(path, OpenOptions(), &err);
    REQUIRE_MESSAGE(r, err);
    // VIEWS, the queued snapshots (the last one replaced by the newest) and the clear.
    REQUIRE(r->size() == 1 + (size_t)queued + 1);
    FrameRef f;
    REQUIRE(r->frame(r->size() - 2, &f, &err));
    CHECK(f.size == weights.back().size());
    CHECK(std::memcmp(f.data, weights.back().data(), f.size) == 0);
    for (int i = 0; i + 1 < queued; ++i) {
        REQUIRE(r->frame((size_t)i + 1, &f, &err));
        CHECK(std::memcmp(f.data, weights[(size_t)i].data(), f.size) == 0);
    }
    const ChannelDef* loss = r->view("loss");
    CHECK(loss == nullptr);   // its only value was dropped
}

TEST_CASE("flush and stop reach commit points, with one sync each" * doctest::timeout(60)) {
    TestDir dir("async-commit");
    AtomicClock clock;
    const std::string path = dir.file("run.mcap");
    std::string err;
    auto rec = AsyncRecorder::start(async_options(path, clock), AsyncOptions(), &err);
    REQUIRE_MESSAGE(rec, err);
    const auto frames = sample_session(30, 5);
    size_t pushed = 0;
    int flushes = 0;
    for (size_t i = 0; i < frames.size() && i < 10000; ++i) {
        CHECK(rec->push(frames[i].bytes, frames[i].receive_ns) == PushResult::kQueued);
        ++pushed;
        if (i % 50 == 49) {
            REQUIRE(rec->flush(&err));
            ++flushes;
            // A reader sees exactly what was pushed before the flush.
            auto r = Recording::open(path, OpenOptions(), &err);
            REQUIRE_MESSAGE(r, err);
            CHECK(r->state() == Recording::State::kRecording);
            CHECK(r->size() == pushed);
        }
    }
    rec->request_commit();
    REQUIRE(rec->stop(&err));
    const RecorderStats st = rec->recorder_stats();
    account(st.written);
    CHECK(st.items == frames.size());
    // Each flush commits, the request too when frames came after the last flush, and the
    // close once more; one sync per commit.
    CHECK(st.commits == (uint64_t)flushes + (frames.size() % 50 != 0 ? 1 : 0) + 1);
    CHECK(st.file_syncs == st.commits);
    CHECK(st.dir_syncs == 0);
    auto r = Recording::open(path, OpenOptions(), &err);
    REQUIRE(r);
    CHECK(r->state() == Recording::State::kComplete);
    REQUIRE(r->size() == frames.size());
    for (size_t i = 0; i < frames.size(); ++i) {
        FrameRef f;
        REQUIRE(r->frame(i, &f, &err));
        CHECK(std::memcmp(f.data, frames[i].bytes.data(), f.size) == 0);
    }
}

TEST_CASE("compaction beside the writer brings a fast recording within its budget" * doctest::timeout(120)) {
    TestDir dir("async-budget");
    AtomicClock clock;
    const std::string path = dir.file("run.mcap");
    RecorderOptions o = async_options(path, clock);
    o.budget = 600u << 10;
    o.horizon = 8;
    o.sync = SyncMode::kCommit;   // commit points at every chunk close, so roll-overs happen
    o.keyframes.items = 16;
    std::string err;
    auto rec = AsyncRecorder::start(o, AsyncOptions(), &err);
    REQUIRE_MESSAGE(rec, err);
    const auto frames = sample_session(150, 5);
    for (size_t i = 0; i < frames.size() && i < 10000; ++i)
        CHECK(rec->push(frames[i].bytes, frames[i].receive_ns) == PushResult::kQueued);
    REQUIRE(rec->flush(&err));
    REQUIRE(rec->wait_compaction_idle(60 * kSecond));
    const RecorderStats mid = rec->recorder_stats();
    MESSAGE(mid.segments << " segments, " << mid.compactions << " compactions, " << mid.thinned << " thinned, "
                         << mid.bytes << " bytes against a budget of " << o.budget);
    for (const auto& line : mid.status) MESSAGE(line);
    CHECK(mid.bytes < o.budget);
    REQUIRE(rec->stop(&err));
    const RecorderStats st = rec->recorder_stats();
    account(st.written);
    CHECK(rec->error().empty());
    const uint64_t rolls = st.segments - 1;
    // One sync per commit; per roll-over and close, the manifest's file and folder; the first
    // roll-over's new folder and parent; per compaction, its segment, the folder after the
    // rename and the manifest's file and folder.
    CHECK(st.file_syncs == st.commits + rolls + 2 + 2 * st.compactions);
    CHECK(st.dir_syncs == rolls + 4 + 2 * st.compactions);

    auto r = Recording::open(path, OpenOptions(), &err);
    REQUIRE_MESSAGE(r, err);
    CHECK(r->state() == Recording::State::kComplete);
    CHECK(r->size() + st.thinned == frames.size());
    for (size_t i = 0; i < r->size(); i += 7) {
        FrameRef f;
        REQUIRE(r->frame(i, &f, &err));
        const uint64_t item = r->item(i).entry.item;
        CHECK(std::memcmp(f.data, frames[item].bytes.data(), f.size) == 0);
    }
    const ChannelDef* world = r->view("world");
    REQUIRE(world);
    for (int64_t v = -1; v <= 151; v += 3) CHECK(r->scene_state(world->id, 0, v) == r->scene_state_by_replay(world->id, 0, v));
}
