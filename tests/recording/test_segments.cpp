// Segments and the manifest: a recording past its segment limit becomes a
// folder of segments, each a complete MCAP file alone; a reader follows it
// through a roll-over while it is written; a folder whose writer died is
// repaired and its manifest says so; an interrupted roll-over is completed or
// undone.
#include "recorder_util.h"
#include "recording/recording_reader.h"
#include "recording/segment_reader.h"

#include <doctest/doctest.h>

#include <cstring>

using namespace caliper_rec;
using namespace rectest;

namespace {

void check_items(const Recording& r, const std::vector<SampleFrame>& frames, size_t count) {
    REQUIRE(r.size() == count);
    std::string err;
    for (size_t i = 0; i < count; ++i) {
        REQUIRE(r.item(i).entry.item == i);
        FrameRef f;
        REQUIRE_MESSAGE(r.frame(i, &f, &err), err);
        REQUIRE(f.size == frames[i].bytes.size());
        CHECK(std::memcmp(f.data, frames[i].bytes.data(), f.size) == 0);
    }
}

}  // namespace

TEST_CASE("a recording past its segment limit becomes a folder of valid segments" * doctest::timeout(60)) {
    TestDir dir("segments");
    Clock clock;
    const std::string path = dir.file("run.mcap");
    RecorderOptions o = test_options(path, clock);
    o.segment_limit = 150u << 10;
    o.sync_seconds = 0.1;
    std::string err;
    auto rec = Recorder::create(o, &err);
    REQUIRE_MESSAGE(rec, err);
    const auto frames = sample_session(80, 5);
    record_frames(*rec, frames, clock);
    CHECK(rec->is_folder());
    // A second writer of the folder finds LOCK taken.
    {
        File lock;
        bool busy = false;
        REQUIRE(File::open_lock_file(join_path(path, kLockName), &lock, &err));
        CHECK_FALSE(lock.try_lock(&busy, &err));
        CHECK(busy);
    }
    REQUIRE(rec->close(&err));
    const RecorderStats st = rec->stats();
    account(dir.bytes());
    const uint64_t rolls = st.segments - 1;
    MESSAGE(st.segments << " segments, " << st.commits << " commits, " << st.bytes << " bytes");
    REQUIRE(st.segments >= 4);
    // Durability calls: one per commit (each segment's close included) and two per manifest
    // replacement, which happens at the first roll-over (twice), at each later one and at the close;
    // the first roll-over also syncs the new folder and its parent.
    CHECK(st.file_syncs == st.commits + rolls + 2);
    CHECK(st.dir_syncs == rolls + 2 + 2);

    CHECK(is_directory(path));
    CHECK_FALSE(path_exists(path + ".tmp"));
    CHECK(path_exists(join_path(path, kLockName)));
    Manifest m;
    REQUIRE_MESSAGE(Manifest::read(join_path(path, kManifestName), &m, &err), err);
    CHECK(m.uid == rec->uid());
    REQUIRE(m.segments.size() == st.segments);
    uint64_t items = 0;
    for (size_t k = 0; k < m.segments.size(); ++k) {
        const ManifestSegment& s = m.segments[k];
        CHECK(s.file == segment_file_name((uint32_t)k));
        CHECK(s.state == "closed");
        CHECK(s.first_item == items);
        CHECK_FALSE(s.recovered);
        items += s.items;
        // Each segment alone: complete, its own metadata, and the next segment's name.
        auto seg = SegmentReader::open(join_path(path, s.file), SegmentReader::Options(), &err);
        REQUIRE_MESSAGE(seg, err);
        CHECK(seg->complete());
        CHECK(seg->file_size() == s.bytes);
        CHECK(meta_value(seg->segment_meta(), "segment") == std::to_string(k));
        CHECK(meta_value(seg->segment_meta(), "first_item") == std::to_string(s.first_item));
        CHECK(seg->index().entries.size() == s.items);
        if (k + 1 < m.segments.size()) {
            CHECK(seg->has_segment_end());
            CHECK(seg->next_segment() == segment_file_name((uint32_t)k + 1));
        } else {
            CHECK_FALSE(seg->has_segment_end());
        }
    }
    CHECK(items == frames.size());

    for (const std::string& p : {path, join_path(path, kManifestName)}) {
        auto r = Recording::open(p, OpenOptions(), &err);
        REQUIRE_MESSAGE(r, err);
        CHECK(r->is_folder());
        CHECK(r->state() == Recording::State::kComplete);
        CHECK(r->segment_count() == st.segments);
        check_items(*r, frames, frames.size());
    }
    // A later segment opened alone reads as its part of the recording.
    auto part = Recording::open(join_path(path, segment_file_name(2)), OpenOptions(), &err);
    REQUIRE_MESSAGE(part, err);
    CHECK(part->size() == m.segments[2].items);
    CHECK(part->item(0).entry.item == m.segments[2].first_item);
    REQUIRE_FALSE(part->warnings().empty());
    CHECK(part->warnings()[0].find("segment 2 of recording") != std::string::npos);
}

TEST_CASE("a tailing reader follows a recording through its roll-over" * doctest::timeout(60)) {
    TestDir dir("tail-rollover");
    Clock clock;
    const std::string path = dir.file("run.mcap");
    RecorderOptions o = test_options(path, clock);
    o.segment_limit = 100u << 10;
    o.sync_seconds = 3600;   // commits only when the test asks
    std::string err;
    auto rec = Recorder::create(o, &err);
    REQUIRE_MESSAGE(rec, err);
    const auto frames = sample_session(60, 5);
    record_frames(*rec, frames, clock, 0, 20);
    REQUIRE(rec->commit(&err));
    auto r = Recording::open(path, OpenOptions(), &err);
    REQUIRE_MESSAGE(r, err);
    CHECK(r->state() == Recording::State::kRecording);
    CHECK_FALSE(r->is_folder());
    check_items(*r, frames, 20);
    size_t committed = 20;
    for (size_t to : {(size_t)90, (size_t)180, (size_t)300, frames.size()}) {
        record_frames(*rec, frames, clock, committed, to);
        REQUIRE_MESSAGE(r->refresh(&err), err);
        CHECK(r->size() == committed);   // nothing new until the commit
        REQUIRE(rec->commit(&err));
        committed = to;
        REQUIRE_MESSAGE(r->refresh(&err), err);
        CHECK(r->state() == Recording::State::kRecording);
        check_items(*r, frames, committed);
    }
    CHECK(rec->is_folder());
    CHECK(r->is_folder());
    REQUIRE(rec->close(&err));
    account(dir.bytes());
    REQUIRE_MESSAGE(r->refresh(&err), err);
    CHECK(r->state() == Recording::State::kComplete);
    check_items(*r, frames, frames.size());
}

TEST_CASE("a folder whose writer died is repaired and its manifest says so" * doctest::timeout(60)) {
    TestDir dir("folder-recovery");
    Clock clock;
    const std::string path = dir.file("run.mcap");
    RecorderOptions o = test_options(path, clock);
    o.segment_limit = 100u << 10;
    o.sync_seconds = 3600;
    std::string err;
    auto rec = Recorder::create(o, &err);
    REQUIRE_MESSAGE(rec, err);
    const auto frames = sample_session(50, 5);
    record_frames(*rec, frames, clock, 0, 150);
    REQUIRE(rec->commit(&err));
    record_frames(*rec, frames, clock, 150, 250);
    REQUIRE(rec->commit(&err));
    REQUIRE(rec->is_folder());
    record_frames(*rec, frames, clock, 250, 290);   // never committed
    rec->crash_for_tests();
    account(dir.bytes());

    // Read-only, nothing changes: up to the last commit, torn.
    OpenOptions ro;
    ro.recover = false;
    auto torn = Recording::open(path, ro, &err);
    REQUIRE_MESSAGE(torn, err);
    CHECK(torn->state() == Recording::State::kTorn);
    check_items(*torn, frames, 250);
    torn.reset();

    auto r = Recording::open(path, OpenOptions(), &err);
    REQUIRE_MESSAGE(r, err);
    CHECK(r->state() == Recording::State::kRecovered);
    check_items(*r, frames, 250);
    Manifest m;
    REQUIRE(Manifest::read(join_path(path, kManifestName), &m, &err));
    REQUIRE(!m.segments.empty());
    CHECK(m.segments.back().recovered);
    CHECK(m.segments.back().state == "closed");
    uint64_t items = 0;
    for (const auto& s : m.segments) items += s.items;
    CHECK(items == 250);
    r.reset();
    auto again = Recording::open(path, OpenOptions(), &err);
    REQUIRE(again);
    CHECK(again->state() == Recording::State::kComplete);
    check_items(*again, frames, 250);
}

TEST_CASE("an interrupted roll-over is completed, or undone without a manifest" * doctest::timeout(60)) {
    TestDir dir("interrupted");
    const auto frames = sample_session(10, 0);
    std::string err;
    for (const char* name : {"done.mcap", "undone.mcap"}) {
        Clock clock;
        const std::string path = dir.file(name);
        auto rec = Recorder::create(test_options(path, clock), &err);
        REQUIRE(rec);
        record_frames(*rec, frames, clock);
        REQUIRE(rec->close(&err));
        const std::string tmp = path + ".tmp";
        REQUIRE(make_directory(tmp, &err));
        File lock;
        REQUIRE(File::open_lock_file(join_path(tmp, kLockName), &lock, &err));
        lock.close();
        if (std::string(name) == "done.mcap") {
            // The crash came after the manifest was written, before the file moved in.
            Manifest m;
            m.uid = rec->uid();
            m.generation = 1;
            m.segments.push_back(ManifestSegment{segment_file_name(0), "closed", 0, 0, frames.size(), false, 0});
            REQUIRE(replace_file(join_path(tmp, kManifestName), m.to_json(), nullptr, &err));
        }
        auto r = Recording::open(path, OpenOptions(), &err);
        REQUIRE_MESSAGE(r, err);
        CHECK_FALSE(path_exists(tmp));
        CHECK(r->is_folder() == (std::string(name) == "done.mcap"));
        CHECK(is_directory(path) == (std::string(name) == "done.mcap"));
        check_items(*r, frames, frames.size());
        REQUIRE_FALSE(r->warnings().empty());
    }
    account(dir.bytes());
}
