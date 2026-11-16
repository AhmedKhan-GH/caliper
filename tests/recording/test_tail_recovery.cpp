// Tailing and recovery: a reader of a file being written sees exactly what was
// committed, and a file cut at any record boundary is repaired to its last
// commit point, holding exactly the items that commit made visible.
#include "recorder_util.h"
#include "recording/recording_reader.h"
#include "recording/recovery.h"
#include "recording/segment_reader.h"

#include <doctest/doctest.h>

#include <cstring>
#include <fstream>

using namespace caliper_rec;
using namespace rectest;

namespace {

RecorderOptions options(const std::string& path, const Clock& clock) {
    RecorderOptions o = test_options(path, clock);
    o.keyframes.items = 8;
    return o;
}

std::vector<uint8_t> read_file(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    return std::vector<uint8_t>((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
}

void write_file(const std::string& path, const uint8_t* data, size_t n) {
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    out.write((const char*)data, (std::streamsize)n);
    account(n);
}

void check_frames(const SegmentReader& seg, const std::vector<SampleFrame>& frames, size_t count) {
    REQUIRE(seg.index().entries.size() == count);
    std::string err;
    for (size_t i = 0; i < count; ++i) {
        const Entry& e = seg.index().entries[i];
        REQUIRE(e.item == i);
        FrameRef f;
        REQUIRE_MESSAGE(seg.frame(e, &f, &err), err);
        REQUIRE(f.size == frames[i].bytes.size());
        CHECK(std::memcmp(f.data, frames[i].bytes.data(), f.size) == 0);
    }
}

}  // namespace

TEST_CASE("a tailing reader sees exactly the committed prefix" * doctest::timeout(60)) {
    TestDir dir("tail");
    Clock clock;
    const std::string path = dir.file("run.mcap");
    RecorderOptions o = options(path, clock);
    o.sync_seconds = 3600;   // commits happen only when the test asks
    std::string err;
    auto rec = Recorder::create(o, &err);
    REQUIRE_MESSAGE(rec, err);
    const auto frames = sample_session(24, 3);
    ReadError code = ReadError::kNone;
    auto seg = SegmentReader::open(path, SegmentReader::Options(), &err, &code);
    REQUIRE_MESSAGE(seg, err);
    CHECK_FALSE(seg->complete());
    CHECK(seg->index().entries.empty());

    size_t committed = 0;
    int commits = 0;
    for (size_t i = 0; i < frames.size() && i < 10000; ++i) {
        *clock.now = frames[i].receive_ns;
        REQUIRE(rec->record(frames[i].bytes.data(), frames[i].bytes.size(), frames[i].receive_ns, &err));
        if (i % 23 == 22 || i + 1 == frames.size()) {
            // Before the commit: the frames since the last one, large ones already in
            // the file in chunks of their own, are not visible.
            REQUIRE_MESSAGE(seg->refresh(&err), err);
            CHECK(seg->index().entries.size() == committed);
            REQUIRE(rec->commit(&err));
            committed = i + 1;
            ++commits;
            REQUIRE_MESSAGE(seg->refresh(&err), err);
            CHECK_FALSE(seg->complete());
            check_frames(*seg, frames, committed);
        }
    }
    CHECK(commits >= 5);
    CHECK(rec->stats().commits == (uint64_t)commits);
    // Another reader opened now sees the same prefix.
    auto other = SegmentReader::open(path, SegmentReader::Options(), &err);
    REQUIRE(other);
    CHECK(other->index().entries.size() == committed);
    REQUIRE(rec->close(&err));
    account(rec->stats().bytes);
    REQUIRE_MESSAGE(seg->refresh(&err), err);
    CHECK(seg->complete());
    check_frames(*seg, frames, frames.size());
}

TEST_CASE("a file cut at every record boundary recovers to its last commit point" * doctest::timeout(120)) {
    TestDir dir("truncate");
    Clock clock;
    const std::string path = dir.file("run.mcap");
    RecorderOptions o = options(path, clock);
    o.sync_seconds = 0.1;   // a commit every ten steps of the sample
    // Large frames of 8.7 KB, raw and aligned at 4 KiB, keep the file and its copies small.
    o.large_frame = 4u << 10;
    o.align = 4u << 10;
    std::string err;
    auto rec = Recorder::create(o, &err);
    REQUIRE_MESSAGE(rec, err);
    const auto frames = sample_session(40, 8, 16);
    for (size_t i = 0; i < frames.size() && i < 10000; ++i) {
        *clock.now = frames[i].receive_ns;
        REQUIRE(rec->record(frames[i].bytes.data(), frames[i].bytes.size(), frames[i].receive_ns, &err));
    }
    REQUIRE(rec->close(&err));
    account(rec->stats().bytes);
    const std::vector<uint8_t> orig = read_file(path);
    REQUIRE(orig.size() == rec->stats().bytes);

    // The record boundaries of the file, and its commit points with the items each made visible.
    struct Point {
        uint64_t end;
        size_t items;
    };
    std::vector<uint64_t> bounds;
    std::vector<Point> points;
    {
        uint64_t pos = mcap::kMagicSize;
        size_t items = 0;
        mcap::RecordView rv;
        for (int guard = 0; guard < 10000; ++guard) {
            const uint64_t at = pos;
            if (mcap::next_record(orig.data(), orig.size() - mcap::kMagicSize, &pos, &rv, &err) != mcap::Step::kRecord)
                break;
            bounds.push_back(at);
            if (rv.op == mcap::kMetadata) {
                mcap::Metadata m;
                REQUIRE(mcap::parse_metadata(rv, &m, &err));
                if (m.name == "caliper.segment") points.push_back(Point{rv.end(), 0});
            }
            if (rv.op == mcap::kAttachment) {
                mcap::Attachment a;
                REQUIRE(mcap::parse_attachment(rv, &a, &err));
                SegmentIndex idx;
                REQUIRE(decode_index(rv.body + a.data_offset, (size_t)a.data_size, IndexLimits(), &idx, &err));
                items = idx.final ? idx.entries.size() : items + idx.entries.size();
                points.push_back(Point{rv.end(), items});
            }
        }
        bounds.push_back(orig.size() - mcap::kMagicSize);
        bounds.push_back(orig.size());
    }
    REQUIRE(points.size() >= 5);           // the base point, several deltas and the final index
    CHECK(points.back().items == frames.size());
    MESSAGE(bounds.size() << " boundaries, " << points.size() << " commit points, " << orig.size() << " bytes");

    // Each cut: at every boundary, and 5 bytes into the record after every third.
    const uint64_t kMaxBytes = 24ull << 20;
    uint64_t written = 0;
    int cuts = 0;
    std::vector<uint64_t> cut_points;
    for (size_t i = 0; i < bounds.size(); ++i) {
        cut_points.push_back(bounds[i]);
        if (i % 3 == 0 && bounds[i] + 5 < orig.size()) cut_points.push_back(bounds[i] + 5);
    }
    cut_points.push_back(4);   // inside the magic
    for (size_t k = 0; k < cut_points.size() && k < 2000; ++k) {
        const uint64_t b = cut_points[k];
        REQUIRE_MESSAGE(written + b <= kMaxBytes, "the truncation test would write more than its limit");
        const std::string cut = dir.file("cut.mcap");
        write_file(cut, orig.data(), (size_t)b);
        written += b;
        ++cuts;
        const Point* expect = nullptr;
        for (const auto& p : points)
            if (p.end <= b) expect = &p;
        RecoveryResult rr;
        ReadError code = ReadError::kNone;
        SyncCounter syncs;
        const bool ok = recover_segment(cut, true, false, &syncs, &rr, &err, &code);
        INFO("cut at " << b << " of " << orig.size() << ": " << err);
        if (!expect) {
            CHECK_FALSE(ok);
            CHECK((code == ReadError::kEmpty || code == ReadError::kNotMcap));
        } else {
            REQUIRE(ok);
            if (b == orig.size()) {
                CHECK(rr.was_complete);
                CHECK(syncs.file_syncs == 0);
            } else {
                CHECK(rr.recovered);
                CHECK(rr.cut_at == expect->end);
                CHECK(syncs.file_syncs == 1);
                written += rr.bytes_after - b;
                account(rr.bytes_after - b);
            }
            auto seg = SegmentReader::open(cut, SegmentReader::Options(), &err);
            REQUIRE_MESSAGE(seg, err);
            CHECK(seg->complete());
            CHECK_FALSE(seg->rebuilt());
            check_frames(*seg, frames, expect->items);
            CHECK(rr.items == expect->items);
            // A second recovery finds nothing to do.
            RecoveryResult again;
            REQUIRE(recover_segment(cut, true, false, nullptr, &again, &err));
            CHECK(again.was_complete);
        }
        remove_file(cut, nullptr);
    }
    MESSAGE(cuts << " cuts recovered, " << written << " bytes written");
}

TEST_CASE("recovery is refused while the writer holds its lock" * doctest::timeout(30)) {
    TestDir dir("recover-locked");
    Clock clock;
    const std::string path = dir.file("run.mcap");
    std::string err;
    auto rec = Recorder::create(options(path, clock), &err);
    REQUIRE(rec);
    const auto frames = sample_session(3, 0);
    for (size_t i = 0; i < frames.size() && i < 1000; ++i)
        REQUIRE(rec->record(frames[i].bytes.data(), frames[i].bytes.size(), frames[i].receive_ns, &err));
    REQUIRE(rec->commit(&err));
    RecoveryResult rr;
    ReadError code = ReadError::kNone;
    CHECK_FALSE(recover_segment(path, true, false, nullptr, &rr, &err, &code));
    CHECK(code == ReadError::kLocked);
    CHECK(err == "caliper: recording is locked by another writer: " + path);
    REQUIRE(rec->close(&err));
    account(rec->stats().bytes);
    REQUIRE(recover_segment(path, true, false, nullptr, &rr, &err, &code));
    CHECK(rr.was_complete);
}

TEST_CASE("a damaged or foreign file is refused with a reason" * doctest::timeout(30)) {
    TestDir dir("refuse");
    std::string err;
    ReadError code = ReadError::kNone;
    // Not MCAP.
    const std::string text = dir.file("text.mcap");
    const std::string hello = "hello, this is not a recording";
    write_file(text, (const uint8_t*)hello.data(), hello.size());
    CHECK_FALSE(SegmentReader::open(text, SegmentReader::Options(), &err, &code));
    CHECK(code == ReadError::kNotMcap);
    CHECK(err.find("not an MCAP file") != std::string::npos);
    // MCAP of another profile.
    {
        std::vector<uint8_t> b;
        mcap::put_magic(b);
        mcap::put_header(b, mcap::Header{"ros2", "other"});
        mcap::put_data_end(b, 0);
        const std::string ros = dir.file("ros.mcap");
        write_file(ros, b.data(), b.size());
        CHECK_FALSE(SegmentReader::open(ros, SegmentReader::Options(), &err, &code));
        CHECK(code == ReadError::kForeign);
        CHECK(err.find("profile is 'ros2'") != std::string::npos);
    }
    // A Caliper file whose chunks were rewritten with lz4 is refused with the compression's name.
    {
        std::vector<uint8_t> b;
        mcap::put_magic(b);
        mcap::put_header(b, mcap::Header{"caliper", "x"});
        mcap::Metadata m;
        m.name = "caliper.segment";
        m.metadata = {{"uid", "u"}};
        mcap::put_metadata(b, m);
        mcap::ChunkHeader h;
        h.compression = "lz4";
        h.uncompressed_size = 4;
        h.records_size = 4;
        mcap::put_chunk_head(b, h);
        b.insert(b.end(), {1, 2, 3, 4});
        const std::string lz = dir.file("lz4.mcap");
        write_file(lz, b.data(), b.size());
        CHECK_FALSE(SegmentReader::open(lz, SegmentReader::Options(), &err, &code));
        CHECK(code == ReadError::kUnsupported);
        CHECK(err.find("'lz4'") != std::string::npos);
    }
    // A finished recording with one byte of a large frame flipped: the chunk's CRC refuses the frame.
    {
        Clock clock;
        const std::string path = dir.file("flip.mcap");
        auto rec = Recorder::create(options(path, clock), &err);
        REQUIRE(rec);
        const auto frames = sample_session(2, 1);
        for (size_t i = 0; i < frames.size() && i < 1000; ++i)
            REQUIRE(rec->record(frames[i].bytes.data(), frames[i].bytes.size(), frames[i].receive_ns, &err));
        REQUIRE(rec->close(&err));
        account(rec->stats().bytes);
        std::vector<uint8_t> bytes = read_file(path);
        auto seg = SegmentReader::open(path, SegmentReader::Options(), &err);
        REQUIRE(seg);
        const Entry* large = nullptr;
        for (const auto& e : seg->index().entries)
            if (e.len >= (64u << 10)) large = &e;
        REQUIRE(large);
        const ChunkInfo& ci = seg->chunks()[large->chunk];
        const uint64_t at = ci.records_at + large->offset + 1000;
        seg.reset();
        bytes[at] ^= 0x40;
        const std::string bad = dir.file("flipped.mcap");
        write_file(bad, bytes.data(), bytes.size());
        auto seg2 = SegmentReader::open(bad, SegmentReader::Options(), &err);
        REQUIRE(seg2);   // the summary and the index are intact
        FrameRef f;
        const Entry* e2 = nullptr;
        for (const auto& e : seg2->index().entries)
            if (e.len >= (64u << 10)) e2 = &e;
        REQUIRE(e2);
        CHECK_FALSE(seg2->frame(*e2, &f, &err));
        CHECK(err.find("CRC") != std::string::npos);
    }
}

TEST_CASE("random damage is refused or read around, never followed" * doctest::timeout(120)) {
    TestDir dir("damage");
    Clock clock;
    const std::string path = dir.file("run.mcap");
    RecorderOptions o = options(path, clock);
    o.large_frame = 2u << 10;   // raw chunks and padding in a small file
    o.align = 2u << 10;
    o.sync_seconds = 0.1;
    std::string err;
    auto rec = Recorder::create(o, &err);
    REQUIRE(rec);
    const auto frames = sample_session(24, 6, 4);
    record_frames(*rec, frames, clock);
    REQUIRE(rec->close(&err));
    account(rec->stats().bytes);
    const std::vector<uint8_t> orig = read_file(path);
    MESSAGE(orig.size() << " bytes");
    // A fixed seed: the same damage on every run.
    uint64_t state = 0x9E3779B97F4A7C15ull;
    auto next = [&]() {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        return state;
    };
    const uint64_t kMaxBytes = 8ull << 20;
    uint64_t written = 0;
    int opened = 0, refused = 0, frames_read = 0, frames_refused = 0;
    for (int round = 0; round < 200 && written + orig.size() <= kMaxBytes; ++round) {
        std::vector<uint8_t> b = orig;
        const int flips = 1 + (int)(next() % 8);
        for (int k = 0; k < flips; ++k) b[next() % b.size()] ^= (uint8_t)(1 + next() % 255);
        if (round % 4 == 3) b.resize(next() % b.size());
        const std::string bad = dir.file("bad.mcap");
        write_file(bad, b.data(), b.size());
        written += b.size();
        OpenOptions ro;
        ro.recover = false;
        auto r = Recording::open(bad, ro, &err);
        if (!r) {
            ++refused;
            CHECK(!err.empty());
        } else {
            ++opened;
            for (size_t i = 0; i < r->size() && i < 10000; ++i) {
                FrameRef f;
                if (r->frame(i, &f, &err)) {
                    ++frames_read;
                    CHECK(f.size == r->item(i).entry.len);
                } else {
                    ++frames_refused;
                }
            }
            if (r->size()) (void)r->scene_state(1, 0, 1000);
        }
        remove_file(bad, nullptr);
    }
    MESSAGE(opened << " opened, " << refused << " refused, " << frames_read << " frames read, " << frames_refused
                   << " frames refused");
    CHECK(opened + refused > 100);
}
