// The format layer of recordings: CRC-32, the zstd calls, the MCAP records,
// the index attachment and the description of 3.2 frames. No file is written.
#include "recording/crc32.h"
#include "recording/frame_info.h"
#include "recording/index.h"
#include "recording/mcap.h"
#include "recording/zstd_codec.h"
#include "test_util.h"

#include <doctest/doctest.h>

#include <cstring>
#include <random>

using namespace caliper_rec;
using namespace rectest;

TEST_CASE("crc32 matches the standard check value and combines" * doctest::timeout(10)) {
    const char* check = "123456789";
    CHECK(crc32(check, 9) == 0xCBF43926u);
    CHECK(crc32_soft_for_tests(check, 9) == 0xCBF43926u);
    CHECK(crc32("", 0) == 0u);
    std::vector<uint8_t> buf(10007);
    std::mt19937 rng(7);
    for (auto& b : buf) b = (uint8_t)rng();
    for (size_t off : {0, 1, 3, 8, 13}) {
        const size_t n = buf.size() - off;
        CHECK(crc32(buf.data() + off, n) == crc32_soft_for_tests(buf.data() + off, n));
    }
    for (size_t split : {0, 1, 7, 4096, 10006, 10007}) {
        const uint32_t a = crc32(buf.data(), split);
        const uint32_t b = crc32(buf.data() + split, buf.size() - split);
        CHECK(crc32_combine(a, b, buf.size() - split) == crc32(buf.data(), buf.size()));
    }
    Crc32 running;
    running.update(buf.data(), 100);
    running.update(buf.data() + 100, buf.size() - 100);
    CHECK(running.value() == crc32(buf.data(), buf.size()));
}

TEST_CASE("zstd decompression produces exactly the declared size or fails" * doctest::timeout(10)) {
    std::vector<uint8_t> src(50000);
    for (size_t i = 0; i < src.size(); ++i) src[i] = (uint8_t)(i * 7 % 251);
    std::vector<uint8_t> z;
    std::string err;
    REQUIRE(zstd_compress(src.data(), src.size(), 1, &z, &err));
    std::vector<uint8_t> out(src.size());
    REQUIRE(zstd_decompress_exact(z.data(), z.size(), out.data(), out.size(), &err));
    CHECK(out == src);
    // Declared too small: the stream has more to give.
    std::vector<uint8_t> small(src.size() - 1);
    CHECK_FALSE(zstd_decompress_exact(z.data(), z.size(), small.data(), small.size(), &err));
    // Declared too large: the stream ends early.
    std::vector<uint8_t> large(src.size() + 1);
    CHECK_FALSE(zstd_decompress_exact(z.data(), z.size(), large.data(), large.size(), &err));
    // Truncated input.
    CHECK_FALSE(zstd_decompress_exact(z.data(), z.size() - 3, out.data(), out.size(), &err));
    // Bytes left over after the stream.
    std::vector<uint8_t> extra = z;
    extra.push_back(0x42);
    extra.push_back(0x17);
    CHECK_FALSE(zstd_decompress_exact(extra.data(), extra.size(), out.data(), out.size(), &err));
    // Garbage.
    std::vector<uint8_t> junk(100, 0xAB);
    CHECK_FALSE(zstd_decompress_exact(junk.data(), junk.size(), out.data(), out.size(), &err));
}

TEST_CASE("MCAP records round-trip and a reader refuses records past the end" * doctest::timeout(10)) {
    std::vector<uint8_t> b;
    mcap::put_magic(b);
    const uint64_t first = b.size();
    mcap::put_header(b, {"caliper", "test"});
    mcap::Schema sc{3, "caliper.wire3.heatmap", "caliper.wire3", "{\"a\":1}"};
    mcap::put_schema(b, sc);
    mcap::Channel ch;
    ch.id = 9;
    ch.schema_id = 3;
    ch.topic = "loss";
    ch.message_encoding = "caliper.wire3";
    ch.metadata = {{"caliper.role", "view"}, {"caliper.kind", "series"}};
    mcap::put_channel(b, ch);
    const std::string payload = "CALWpayload";
    mcap::put_message_head(b, {9, 41, 1000, 2000}, payload.size());
    b.insert(b.end(), payload.begin(), payload.end());
    mcap::ChunkIndex ci;
    ci.message_start_time = 5;
    ci.message_end_time = 6;
    ci.chunk_start_offset = 100;
    ci.chunk_length = 200;
    ci.message_index_offsets = {{9, 300}, {10, 340}};
    ci.message_index_length = 80;
    ci.compression = "zstd";
    ci.compressed_size = 150;
    ci.uncompressed_size = 400;
    mcap::put_chunk_index(b, ci);
    mcap::Attachment at;
    at.log_time = 11;
    at.create_time = 12;
    at.name = kIndexDeltaName;
    at.media_type = kIndexMediaType;
    const std::string adata = "index bytes";
    mcap::put_attachment(b, at, (const uint8_t*)adata.data(), adata.size());
    mcap::Statistics st;
    st.message_count = 1;
    st.schema_count = 1;
    st.channel_count = 1;
    st.chunk_count = 2;
    st.message_start_time = 1000;
    st.message_end_time = 1000;
    st.channel_message_counts = {{9, 1}};
    mcap::put_statistics(b, st);
    mcap::put_padding(b, 40);
    mcap::put_data_end(b, 0x12345678u);
    mcap::put_footer(b, {7, 8, 9});

    uint64_t pos = first;
    mcap::RecordView r;
    std::string why;
    REQUIRE(mcap::next_record(b.data(), b.size(), &pos, &r, &why) == mcap::Step::kRecord);
    mcap::Header h;
    REQUIRE(mcap::parse_header(r, &h, &why));
    CHECK(h.profile == "caliper");
    REQUIRE(mcap::next_record(b.data(), b.size(), &pos, &r, &why) == mcap::Step::kRecord);
    mcap::Schema sc2;
    REQUIRE(mcap::parse_schema(r, &sc2, &why));
    CHECK(sc2 == sc);
    REQUIRE(mcap::next_record(b.data(), b.size(), &pos, &r, &why) == mcap::Step::kRecord);
    mcap::Channel ch2;
    REQUIRE(mcap::parse_channel(r, &ch2, &why));
    CHECK(ch2 == ch);
    REQUIRE(mcap::next_record(b.data(), b.size(), &pos, &r, &why) == mcap::Step::kRecord);
    mcap::MessageHeader mh;
    REQUIRE(mcap::parse_message(r, &mh, &why));
    CHECK(mh.channel_id == 9);
    CHECK(mh.sequence == 41);
    CHECK(std::string((const char*)r.body + mcap::kMessageFields, r.length - mcap::kMessageFields) == payload);
    REQUIRE(mcap::next_record(b.data(), b.size(), &pos, &r, &why) == mcap::Step::kRecord);
    mcap::ChunkIndex ci2;
    REQUIRE(mcap::parse_chunk_index(r, &ci2, &why));
    CHECK(ci2.message_index_offsets == ci.message_index_offsets);
    CHECK(ci2.compression == "zstd");
    CHECK(ci2.uncompressed_size == 400);
    REQUIRE(mcap::next_record(b.data(), b.size(), &pos, &r, &why) == mcap::Step::kRecord);
    mcap::Attachment at2;
    REQUIRE(mcap::parse_attachment(r, &at2, &why));
    CHECK(at2.crc == at2.computed_crc);
    CHECK(std::string((const char*)r.body + at2.data_offset, at2.data_size) == adata);
    REQUIRE(mcap::next_record(b.data(), b.size(), &pos, &r, &why) == mcap::Step::kRecord);
    mcap::Statistics st2;
    REQUIRE(mcap::parse_statistics(r, &st2, &why));
    CHECK(st2.channel_message_counts == st.channel_message_counts);
    CHECK(st2.chunk_count == 2);
    REQUIRE(mcap::next_record(b.data(), b.size(), &pos, &r, &why) == mcap::Step::kRecord);
    CHECK(r.op == mcap::kPadding);
    CHECK(r.length == 31);
    CHECK(mcap::padding_is_zeros(r));
    REQUIRE(mcap::next_record(b.data(), b.size(), &pos, &r, &why) == mcap::Step::kRecord);
    uint32_t dcrc = 0;
    REQUIRE(mcap::parse_data_end(r, &dcrc, &why));
    CHECK(dcrc == 0x12345678u);
    REQUIRE(mcap::next_record(b.data(), b.size(), &pos, &r, &why) == mcap::Step::kRecord);
    mcap::Footer f;
    REQUIRE(mcap::parse_footer(r, &f, &why));
    CHECK(f.summary_crc == 9);
    CHECK(mcap::next_record(b.data(), b.size(), &pos, &r, &why) == mcap::Step::kEnd);

    // Every cut inside the records reads as truncated, never as a record.
    for (uint64_t cut = first; cut < b.size(); ++cut) {
        uint64_t p = first;
        mcap::Step s;
        while ((s = mcap::next_record(b.data(), cut, &p, &r, &why)) == mcap::Step::kRecord) {
            CHECK(r.end() <= cut);
        }
        CHECK((s == mcap::Step::kEnd || s == mcap::Step::kTruncated));
    }
    // A damaged attachment: its CRC no longer matches.
    {
        std::vector<uint8_t> c;
        mcap::put_attachment(c, at, (const uint8_t*)adata.data(), adata.size());
        c[c.size() - 8] ^= 1;
        uint64_t p = 0;
        REQUIRE(mcap::next_record(c.data(), c.size(), &p, &r, &why) == mcap::Step::kRecord);
        REQUIRE(mcap::parse_attachment(r, &at2, &why));
        CHECK(at2.crc != at2.computed_crc);
    }
    // A string that claims more bytes than its record holds.
    {
        std::vector<uint8_t> c;
        mcap::put_header(c, {"caliper", "x"});
        c[9] = 0xFF;
        uint64_t p = 0;
        REQUIRE(mcap::next_record(c.data(), c.size(), &p, &r, &why) == mcap::Step::kRecord);
        CHECK_FALSE(mcap::parse_header(r, &h, &why));
    }
    // A record longer than the reader's limit.
    {
        uint64_t p = first;
        CHECK(mcap::next_record(b.data(), b.size(), &p, &r, &why, 4) == mcap::Step::kTruncated);
    }
}

namespace {

SegmentIndex sample_index() {
    SegmentIndex idx;
    idx.final = false;
    idx.segment = 2;
    idx.uid = "00112233445566778899aabbccddeeff";
    idx.timelines = {{"step", "sequence", false}, {"time", "time", true}, {"sim", "time", false}};
    idx.first_entry = 100;
    idx.first_chunk = 4;
    idx.chunk_offsets = {1000, 5000, 90000};
    ChannelDef c;
    c.id = 3;
    c.topic = "world/arm#mesh";
    c.kind = "scene";
    c.role = "scene_part";
    c.view = "world";
    c.path = "arm";
    c.part = "mesh";
    c.scene_channel = 2;
    idx.channels.push_back(c);
    for (int i = 0; i < 50; ++i) {
        Entry e;
        e.item = 100 + (uint64_t)i * 2;
        e.chunk = 4 + (uint32_t)(i / 20);
        e.offset = (uint32_t)i * 100;
        e.len = 64;
        e.channel = (uint16_t)(1 + i % 3);
        e.type = CALIPER_NET_MSG_SCENE_UPDATE;
        e.flags = (uint16_t)(i % 5 == 0 ? kFlagStatic : 0);
        e.ordinal = (uint32_t)i;
        e.entity = i % 4 == 0 ? -1 : i;
        e.clear_mask = (uint32_t)i;
        e.stamp[0] = i;
        e.stamp[1] = 1763200000123456789ll + i;
        e.stamp[2] = i < 10 ? kStampAbsent : -i;
        idx.entries.push_back(e);
    }
    idx.entities = {{0, 2, ""}, {1, 2, "arm"}, {2, 2, "arm/hand"}};
    idx.transforms = {{102, 1}, {102, 2}, {130, 1}};
    Keyframe k;
    k.scene_channel = 2;
    k.after_item = 120;
    k.stamp[0] = 10;
    k.stamp[1] = 99;
    k.keys = {{KeyKind::kPart, 3, 7}, {KeyKind::kTransforms, 1, 2}, {KeyKind::kClasses, 2, 0}};
    idx.keyframes.push_back(k);
    Keyframe k2;
    k2.scene_channel = 2;
    k2.after_item = 140;
    idx.keyframes.push_back(k2);
    return idx;
}

}  // namespace

TEST_CASE("the index attachment round-trips and refuses a damaged one" * doctest::timeout(10)) {
    const SegmentIndex idx = sample_index();
    std::vector<uint8_t> data;
    std::string err;
    REQUIRE(encode_index(idx, &data, &err));
    SegmentIndex back;
    REQUIRE_MESSAGE(decode_index(data.data(), data.size(), IndexLimits(), &back, &err), err);
    CHECK(back.final == idx.final);
    CHECK(back.segment == idx.segment);
    CHECK(back.uid == idx.uid);
    CHECK(back.timelines == idx.timelines);
    CHECK(back.first_entry == idx.first_entry);
    CHECK(back.first_chunk == idx.first_chunk);
    CHECK(back.chunk_offsets == idx.chunk_offsets);
    CHECK(back.channels == idx.channels);
    CHECK(back.entries == idx.entries);
    CHECK(back.entities == idx.entities);
    CHECK(back.transforms == idx.transforms);
    CHECK(back.keyframes == idx.keyframes);

    // An empty index too.
    SegmentIndex empty;
    empty.final = true;
    empty.uid = "u";
    REQUIRE(encode_index(empty, &data, &err));
    REQUIRE(decode_index(data.data(), data.size(), IndexLimits(), &back, &err));
    CHECK(back.entries.empty());
    CHECK(back.final);

    REQUIRE(encode_index(idx, &data, &err));
    // A budget smaller than the raw index.
    IndexLimits tight;
    tight.memory_budget = 64;
    CHECK_FALSE(decode_index(data.data(), data.size(), tight, &back, &err));
    // Every truncation fails cleanly.
    for (size_t cut = 0; cut < data.size(); cut += 7) CHECK_FALSE(decode_index(data.data(), cut, IndexLimits(), &back, &err));
    // A raw length that lies.
    std::vector<uint8_t> bad = data;
    uint64_t rl = 0;
    std::memcpy(&rl, bad.data() + 8, 8);
    rl += 8;
    std::memcpy(bad.data() + 8, &rl, 8);
    CHECK_FALSE(decode_index(bad.data(), bad.size(), IndexLimits(), &back, &err));
    // An entry that names a chunk outside the index.
    SegmentIndex outside = idx;
    outside.entries[3].chunk = 99;
    REQUIRE(encode_index(outside, &data, &err));
    CHECK_FALSE(decode_index(data.data(), data.size(), IndexLimits(), &back, &err));
    CHECK(err.find("outside the index") != std::string::npos);
}

TEST_CASE("frames of every recorded kind are described" * doctest::timeout(10)) {
    FrameInfo fi;
    std::string err;
    {
        auto f = views_frame({{"loss", CALIPER_NET_KIND_SERIES}, {"world", CALIPER_NET_KIND_SCENE}},
                             {timeline("sim", "time", false)});
        REQUIRE_MESSAGE(describe_frame(f.data(), f.size(), &fi, &err), err);
        CHECK(fi.item == ItemKind::kViews);
        CHECK(fi.views.size() == 2);
        CHECK(fi.views[1].name == "world");
        CHECK(fi.has_timelines);
        REQUIRE(fi.timelines.size() == 3);
        CHECK(fi.timelines[2].name == "sim");
        CHECK(item_kind_name(fi) == "session");
    }
    {
        std::vector<float> d(12, 1.0f);
        auto f = snapshot_frame("heat", CALIPER_NET_KIND_HEATMAP, 3, d, {3, 4}, Stamp::at(7, 1700));
        REQUIRE_MESSAGE(describe_frame(f.data(), f.size(), &fi, &err), err);
        CHECK(fi.item == ItemKind::kSnapshot);
        CHECK(fi.view == "heat");
        CHECK(fi.kind == CALIPER_NET_KIND_HEATMAP);
        CHECK(fi.stamp == std::vector<int64_t>{7, 1700});
        CHECK(fi.largest_size == 48);
        CHECK(fi.largest_offset % 8 == 0);
        auto g = snapshot_frame("heat", CALIPER_NET_KIND_HEATMAP, 3, d, {3, 4}, Stamp::fixed());
        REQUIRE(describe_frame(g.data(), g.size(), &fi, &err));
        CHECK((fi.flags & kFlagStatic));
        CHECK(fi.stamp.empty());
    }
    {
        auto f = series_frame("loss", 10, {1.f, 2.f, 3.f}, {5, 50, 6, 60, 7, 70});
        REQUIRE_MESSAGE(describe_frame(f.data(), f.size(), &fi, &err), err);
        CHECK(fi.item == ItemKind::kSeries);
        CHECK(fi.stamp == std::vector<int64_t>{7, 70});   // the last value's
    }
    {
        TextBuf tb;
        auto f = text_frame("log", 0, {"hello", "world"}, Stamp::at(1, 2), tb);
        REQUIRE_MESSAGE(describe_frame(f.data(), f.size(), &fi, &err), err);
        CHECK(fi.item == ItemKind::kText);
        CHECK(fi.kind == kKindText);
    }
    {
        std::vector<float> p(9, 0.5f);
        auto f = scene_update_frame("world", "robot/arm", "mesh", 1, p, Stamp::at(3, 30));
        REQUIRE_MESSAGE(describe_frame(f.data(), f.size(), &fi, &err), err);
        CHECK(fi.item == ItemKind::kSceneUpdate);
        CHECK(fi.path == "robot/arm");
        CHECK(fi.part == "mesh");
        auto bad = scene_update_frame("world", "robot//arm", "mesh", 1, p, Stamp::at(3, 30));
        CHECK_FALSE(describe_frame(bad.data(), bad.size(), &fi, &err));
        auto badpart = scene_update_frame("world", "robot", "teapot", 1, p, Stamp::at(3, 30));
        CHECK_FALSE(describe_frame(badpart.data(), badpart.size(), &fi, &err));
    }
    {
        std::vector<float> m(32, 0.f);
        auto f = scene_transforms_frame("world", {"robot", "robot/arm"}, 2, m, Stamp::at(3, 30));
        REQUIRE_MESSAGE(describe_frame(f.data(), f.size(), &fi, &err), err);
        CHECK(fi.item == ItemKind::kSceneTransforms);
        CHECK(fi.paths == std::vector<std::string>{"robot", "robot/arm"});
    }
    {
        auto f = scene_clear_frame("world", "robot", 3, true, {"mesh", "transform"}, false, Stamp::at(4, 40));
        REQUIRE_MESSAGE(describe_frame(f.data(), f.size(), &fi, &err), err);
        CHECK(fi.item == ItemKind::kSceneClear);
        CHECK((fi.flags & kFlagRecursive));
        CHECK(fi.clear_parts == (kPartMesh | kPartTransform));
        auto all = scene_clear_frame("world", "", 4, false, {}, true, Stamp::fixed());
        REQUIRE(describe_frame(all.data(), all.size(), &fi, &err));
        CHECK(fi.clear_parts == kPartAll);
        CHECK((fi.flags & kFlagReset));
        CHECK((fi.flags & kFlagStatic));
    }
    {
        auto f = scene_classes_frame("world", 5, Stamp::at(5, 50));
        REQUIRE_MESSAGE(describe_frame(f.data(), f.size(), &fi, &err), err);
        CHECK(fi.item == ItemKind::kSceneClasses);
    }
    {
        auto f = controls_frame("running", Stamp::at(1, 9));
        REQUIRE_MESSAGE(describe_frame(f.data(), f.size(), &fi, &err), err);
        CHECK(fi.item == ItemKind::kControls);
        CHECK(fi.stamp == std::vector<int64_t>{1, 9});
    }
    {
        // A message a recording does not store, and a frame that is not one.
        Json m = Json::object();
        m.set("nonce", 1);
        auto ping = encode(CALIPER_NET_MSG_PING, m, {});
        CHECK_FALSE(describe_frame(ping.data(), ping.size(), &fi, &err));
        std::vector<uint8_t> junk(40, 0);
        CHECK_FALSE(describe_frame(junk.data(), junk.size(), &fi, &err));
    }
}
