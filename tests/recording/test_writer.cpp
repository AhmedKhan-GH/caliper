// The recorder: every kind round-trips byte for byte through one segment, large
// frames are aligned and raw, small ones compressed, syncs happen only at
// commit points, and the writer's lock refuses a second writer.
#include "recording/recorder.h"
#include "recording/segment_reader.h"
#include "sample_session.h"
#include "test_util.h"

#include <doctest/doctest.h>

#include <memory>

using namespace caliper_rec;
using namespace rectest;

namespace {

struct Clock {
    std::shared_ptr<int64_t> now = std::make_shared<int64_t>(kT0);
    std::function<int64_t()> fn() const {
        auto p = now;
        return [p] { return *p; };
    }
};

RecorderOptions options(const std::string& path, const Clock& clock) {
    RecorderOptions o;
    o.path = path;
    o.title = "test run";
    o.software = "test";
    o.limit_bytes = kTestByteLimit;
    o.clock = clock.fn();
    o.uid = "0123456789abcdef0123456789abcdef";
    return o;
}

// Records the frames, advancing the clock to each frame's receive time; returns the frames recorded.
size_t record_all(Recorder& r, const std::vector<SampleFrame>& frames, const Clock& clock) {
    size_t n = 0;
    for (size_t i = 0; i < frames.size() && i < 100000; ++i) {
        *clock.now = frames[i].receive_ns;
        std::string err;
        REQUIRE_MESSAGE(r.record(frames[i].bytes.data(), frames[i].bytes.size(), frames[i].receive_ns, &err), err);
        ++n;
    }
    return n;
}

}  // namespace

TEST_CASE("every recorded kind round-trips byte for byte through one segment" * doctest::timeout(30)) {
    TestDir dir("roundtrip");
    Clock clock;
    const auto frames = sample_session(60, 5);
    const std::string path = dir.file("run.mcap");
    std::string err;
    RecorderOptions o = options(path, clock);
    o.keyframes.items = 16;   // the sample's 60 steps hold about 150 scene items
    auto rec = Recorder::create(o, &err);
    REQUIRE_MESSAGE(rec, err);
    record_all(*rec, frames, clock);
    REQUIRE_MESSAGE(rec->close(&err), err);
    const RecorderStats st = rec->stats();
    account(st.bytes);
    CHECK(st.items == frames.size());
    CHECK(st.segments == 1);
    CHECK_FALSE(rec->is_folder());

    auto seg = SegmentReader::open(path, SegmentReader::Options(), &err);
    REQUIRE_MESSAGE(seg, err);
    CHECK(seg->complete());
    CHECK_FALSE(seg->rebuilt());
    CHECK(seg->header().profile == "caliper");
    CHECK(meta_value(seg->segment_meta(), "uid") == "0123456789abcdef0123456789abcdef");
    CHECK(meta_value(seg->segment_meta(), "wire_protocol") == "3.2");
    const SegmentIndex& idx = seg->index();
    REQUIRE(idx.entries.size() == frames.size());
    REQUIRE(idx.timelines.size() == 3);
    CHECK(idx.timelines[2].name == "episode");
    bool saw_raw = false, saw_zstd = false;
    for (const auto& c : seg->chunks()) {
        if (c.header.compression.empty()) saw_raw = true;
        if (c.header.compression == "zstd") saw_zstd = true;
    }
    CHECK(saw_raw);
    CHECK(saw_zstd);
    size_t large = 0;
    for (size_t i = 0; i < frames.size(); ++i) {
        const Entry& e = idx.entries[i];
        CHECK(e.item == i);
        FrameRef f;
        REQUIRE_MESSAGE(seg->frame(e, &f, &err), err);
        REQUIRE(f.size == frames[i].bytes.size());
        CHECK(std::memcmp(f.data, frames[i].bytes.data(), f.size) == 0);
        FrameInfo info;
        REQUIRE(describe_frame(f.data, f.size, &info, &err));
        if (f.size >= (64u << 10)) {
            ++large;
            // In place, in the mapping, its largest section on a 16 KiB boundary of the file.
            const uint64_t file_off = (uint64_t)(f.data - seg->mapping()->data()) + info.largest_offset;
            CHECK(file_off % (16u << 10) == 0);
            CHECK((uintptr_t)(f.data + info.largest_offset) % (16u << 10) == 0);
        }
        // The stamp: static items have none, unstamped ones their time on `time` only.
        if (info.flags & kFlagStatic) {
            CHECK((e.flags & kFlagStatic));
            CHECK(e.stamp[0] == kStampAbsent);
        } else if (info.stamp.empty()) {
            CHECK((e.flags & kFlagUnstamped));
            CHECK(e.stamp[0] == kStampAbsent);
            CHECK(e.stamp[1] != kStampAbsent);
        } else {
            for (size_t t = 0; t < info.stamp.size(); ++t) CHECK(e.stamp[t] == info.stamp[t]);
        }
    }
    CHECK(large == 12);
    // The channels of design/recordings.md: a view each, the scene's own, one per entity part, the session's two.
    int views = 0, scene_control = 0, parts = 0, session = 0;
    for (const auto& c : seg->channels()) {
        if (c.role == "view") ++views;
        if (c.role == "scene_control") ++scene_control;
        if (c.role == "scene_part") ++parts;
        if (c.role == "session") ++session;
    }
    CHECK(views == 8);
    CHECK(scene_control == 1);
    CHECK(parts == 3);
    CHECK(session == 2);
    CHECK(!idx.keyframes.empty());
    CHECK(!idx.transforms.empty());
}

TEST_CASE("syncs happen at commit points only, and are counted" * doctest::timeout(30)) {
    TestDir dir("syncs");
    const auto frames = sample_session(40, 0);
    for (SyncMode mode : {SyncMode::kInterval, SyncMode::kNone, SyncMode::kCommit}) {
        Clock clock;
        const std::string path = dir.file(std::string("run-") + std::to_string((int)mode) + ".mcap");
        RecorderOptions o = options(path, clock);
        o.sync = mode;
        o.sync_seconds = 0.1;   // the sample's 40 steps take 0.4 s: about four commits
        o.full = true;
        std::string err;
        auto rec = Recorder::create(o, &err);
        REQUIRE_MESSAGE(rec, err);
        record_all(*rec, frames, clock);
        // A last frame after a pause of 1.5 s: every mode's cadence asks for a commit at the next tick.
        *clock.now += 1500000000;
        REQUIRE(rec->record(frames[1].bytes.data(), frames[1].bytes.size(), *clock.now, &err));
        REQUIRE(rec->tick(&err));
        const uint64_t commits_before_close = rec->stats().commits;
        REQUIRE(rec->close(&err));
        const RecorderStats st = rec->stats();
        account(st.bytes);
        CHECK(st.commits == commits_before_close + 1);   // the close
        CHECK(st.dir_syncs == 0);
        if (mode == SyncMode::kNone) {
            CHECK(st.file_syncs == 0);
            CHECK(commits_before_close >= 1);
        } else {
            // One sync per commit, the close's included, and none per message.
            CHECK(st.file_syncs == st.commits);
            CHECK(st.file_syncs < frames.size() / 4);
            if (mode == SyncMode::kInterval) CHECK(commits_before_close >= 3);
        }
        auto seg = SegmentReader::open(path, SegmentReader::Options(), &err);
        REQUIRE_MESSAGE(seg, err);
        CHECK(seg->index().entries.size() == frames.size() + 1);
    }
}

TEST_CASE("commits keep their cadence when the wall clock steps back" * doctest::timeout(30)) {
    TestDir dir("clock-back");
    Clock clock;
    const std::string path = dir.file("run.mcap");
    RecorderOptions o = options(path, clock);
    o.sync_seconds = 0.1;
    std::string err;
    auto rec = Recorder::create(o, &err);
    REQUIRE(rec);
    const auto frames = sample_session(20, 0);
    record_all(*rec, frames, clock);
    const uint64_t before = rec->stats().commits;
    CHECK(before >= 1);
    // The clock steps back by an hour; the next commit is due 0.1 s after that.
    *clock.now -= 3600ll * 1000000000ll;
    REQUIRE(rec->record(frames[1].bytes.data(), frames[1].bytes.size(), *clock.now, &err));
    *clock.now += 150000000;
    REQUIRE(rec->tick(&err));
    CHECK(rec->stats().commits == before + 1);
    REQUIRE(rec->close(&err));
    account(rec->stats().bytes);
}

TEST_CASE("a second writer is refused while the first holds the lock" * doctest::timeout(30)) {
    TestDir dir("lock");
    Clock clock;
    const std::string path = dir.file("run.mcap");
    std::string err;
    RecorderError code = RecorderError::kNone;
    auto first = Recorder::create(options(path, clock), &err, &code);
    REQUIRE_MESSAGE(first, err);
    // A second recorder at the same path.
    auto second = Recorder::create(options(path, clock), &err, &code);
    CHECK_FALSE(second);
    CHECK(code == RecorderError::kExists);
    // A second writer of the existing file, as recovery would be: the lock is taken.
    File f;
    REQUIRE(File::open_rw(path, &f, &err));
    bool busy = false;
    CHECK_FALSE(f.try_lock(&busy, &err));
    CHECK(busy);
    f.close();
    // A bad path.
    CHECK_FALSE(Recorder::create(options(dir.file("run.txt"), clock), &err, &code));
    CHECK(code == RecorderError::kBadPath);
    REQUIRE(first->close(&err));
    account(first->stats().bytes);
    // Once the first writer is gone the lock is free.
    REQUIRE(File::open_rw(path, &f, &err));
    CHECK(f.try_lock(&busy, &err));
}
