#pragma once
// test_util.h: the folders the recording tests write in, the suite's byte
// accounting, and builders of wire protocol 3.2 frames (the draft's keys and
// sections, design/wire-protocol-3-2.md) for the tests to record.
#include "caliper/live_net.h"
#include "net/json.h"
#include "net/wire.h"
#include "recording/frame_info.h"

#include <doctest/doctest.h>

#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <string>
#include <vector>

namespace rectest {

using caliper_net::Json;
namespace wire = caliper_net::wire;

// What all tests of the suite may write, in bytes.
constexpr uint64_t kSuiteByteLimit = 64ull << 20;
// What one test may write; the recorder's own hard limit in the tests.
constexpr uint64_t kTestByteLimit = 16ull << 20;
extern std::atomic<uint64_t> g_bytes_written;

inline void account(uint64_t bytes) { g_bytes_written.fetch_add(bytes); }

// The folder of one test: <CALIPER_RECORDING_TEST_DIR>/<name>, made empty at
// the start and removed at the end. The root comes from ctest; without it the
// test fails rather than write elsewhere.
class TestDir {
public:
    explicit TestDir(const std::string& name) {
        const char* root = std::getenv("CALIPER_RECORDING_TEST_DIR");
        REQUIRE_MESSAGE(root != nullptr, "CALIPER_RECORDING_TEST_DIR is not set; run the suite through ctest");
        REQUIRE(std::string(root).size() > 1);
        path_ = std::string(root) + "/" + name;
        std::error_code ec;
        std::filesystem::remove_all(path_, ec);
        std::filesystem::create_directories(path_, ec);
        REQUIRE_MESSAGE(!ec, "cannot create " << path_);
    }
    ~TestDir() {
        const uint64_t b = bytes();
        CHECK_MESSAGE(b <= kTestByteLimit, "the test left " << b << " bytes");
        std::error_code ec;
        std::filesystem::remove_all(path_, ec);
    }
    const std::string& path() const { return path_; }
    std::string file(const std::string& name) const { return path_ + "/" + name; }
    uint64_t bytes() const {
        uint64_t total = 0;
        std::error_code ec;
        for (auto it = std::filesystem::recursive_directory_iterator(path_, ec);
             !ec && it != std::filesystem::recursive_directory_iterator(); it.increment(ec))
            if (it->is_regular_file(ec)) total += it->file_size(ec);
        return total;
    }

private:
    std::string path_;
};

// ---- frames of protocol 3.2 --------------------------------------------------------

inline std::vector<uint8_t> encode(uint16_t type, Json meta, const std::vector<wire::Section>& sections) {
    std::vector<uint8_t> out;
    wire::FrameError err;
    const bool ok = wire::encode_frame(type, meta, sections, &out, &err, CALIPER_NET_MINOR_3_2);
    REQUIRE_MESSAGE(ok, "encode_frame: " << err.reason << " " << err.message);
    return out;
}

// A stamp section over caller-owned values (they must outlive encode()).
inline wire::Section stamp_section(const std::vector<int64_t>& stamp) {
    return wire::Section::make("stamp", CALIPER_NET_DTYPE_I64, {(int64_t)stamp.size()}, stamp.data(),
                               stamp.size() * 8);
}

struct Stamp {
    bool is_static = false;
    std::vector<int64_t> values;   // empty and not static: no stamp section
    static Stamp at(int64_t step, int64_t time) { return Stamp{false, {step, time}}; }
    static Stamp fixed() { return Stamp{true, {}}; }
    static Stamp none() { return Stamp{}; }
};

inline void put_stamp(Json& meta, std::vector<wire::Section>& sections, const Stamp& s) {
    if (s.is_static) meta.set("static", true);
    if (!s.values.empty()) sections.push_back(stamp_section(s.values));
}

inline Json timeline(const std::string& name, const std::string& kind, bool epoch) {
    Json t = Json::object();
    t.set("name", name);
    t.set("kind", kind);
    t.set("epoch", epoch);
    return t;
}

// VIEWS with the given (name, kind) views, ids from 1, and the timelines step and time.
inline std::vector<uint8_t> views_frame(const std::vector<std::pair<std::string, int64_t>>& views,
                                        const std::vector<Json>& extra_timelines = {}) {
    Json list = Json::array();
    uint64_t id = 1;
    for (const auto& v : views) {
        Json o = Json::object();
        o.set("id", id++);
        o.set("name", v.first);
        o.set("kind", v.second);
        o.set("sources", Json::array());
        list.push(std::move(o));
    }
    Json tls = Json::array();
    tls.push(timeline("step", "sequence", false));
    tls.push(timeline("time", "time", true));
    for (const auto& t : extra_timelines) tls.push(t);
    Json m = Json::object();
    m.set("views", std::move(list));
    m.set("session", "clp-1-test");
    m.set("timelines", std::move(tls));
    return encode(CALIPER_NET_MSG_VIEWS, m, {});
}

inline std::vector<uint8_t> controls_frame(const std::string& state, const Stamp& stamp) {
    Json run = Json::object();
    run.set("state", state);
    Json m = Json::object();
    m.set("run", run);
    m.set("params", Json::array());
    m.set("actions", Json::array());
    std::vector<wire::Section> s;
    put_stamp(m, s, stamp);
    return encode(CALIPER_NET_MSG_CONTROLS, m, s);
}

// A heatmap, image, points, histogram or bars snapshot whose `data` is `values`
// floats (u8 bytes for an image) of the given shape.
inline std::vector<uint8_t> snapshot_frame(const std::string& view, int64_t kind, uint64_t seq,
                                           const std::vector<float>& values, std::vector<int64_t> shape,
                                           const Stamp& stamp) {
    Json m = Json::object();
    m.set("sub", 1);
    m.set("view", view);
    m.set("seq", seq);
    m.set("stamp_ns", (uint64_t)1000 + seq);
    m.set("kind", kind);
    m.set("data_view", Json::object());
    std::vector<wire::Section> s;
    s.push_back(wire::Section::make("data", CALIPER_NET_DTYPE_F32, std::move(shape), values.data(), values.size() * 4));
    put_stamp(m, s, stamp);
    return encode(CALIPER_NET_MSG_SNAPSHOT, m, s);
}

// SERIES values with one stamp row per value.
inline std::vector<uint8_t> series_frame(const std::string& view, uint64_t start, const std::vector<float>& values,
                                         const std::vector<int64_t>& stamps_rows /* M x 2 */) {
    Json m = Json::object();
    m.set("sub", 1);
    m.set("view", view);
    m.set("start", start);
    m.set("total", start + values.size());
    m.set("stamp_ns", (uint64_t)77);
    std::vector<wire::Section> s;
    s.push_back(wire::Section::make("values", CALIPER_NET_DTYPE_F32, {(int64_t)values.size()}, values.data(),
                                    values.size() * 4));
    s.push_back(wire::Section::make("stamps", CALIPER_NET_DTYPE_I64, {(int64_t)values.size(), 2}, stamps_rows.data(),
                                    stamps_rows.size() * 8));
    return encode(CALIPER_NET_MSG_SERIES, m, s);
}

struct TextBuf {
    std::string text;
    std::vector<int32_t> offsets{0};
    std::vector<uint8_t> levels;
};

inline std::vector<uint8_t> text_frame(const std::string& view, uint64_t start, const std::vector<std::string>& lines,
                                       const Stamp& stamp, TextBuf& buf) {
    buf = TextBuf();
    for (const auto& l : lines) {
        buf.text += l;
        buf.offsets.push_back((int32_t)buf.text.size());
        buf.levels.push_back(1);
    }
    Json m = Json::object();
    m.set("sub", 1);
    m.set("view", view);
    m.set("start", start);
    m.set("total", start + lines.size());
    m.set("stamp_ns", (uint64_t)78);
    std::vector<wire::Section> s;
    s.push_back(wire::Section::make("text", CALIPER_NET_DTYPE_U8, {(int64_t)buf.text.size()}, buf.text.data(),
                                    buf.text.size()));
    s.push_back(wire::Section::make("offsets", CALIPER_NET_DTYPE_I32, {(int64_t)buf.offsets.size()},
                                    buf.offsets.data(), buf.offsets.size() * 4));
    s.push_back(wire::Section::make("levels", CALIPER_NET_DTYPE_U8, {(int64_t)buf.levels.size()}, buf.levels.data(),
                                    buf.levels.size()));
    put_stamp(m, s, stamp);
    return encode(caliper_rec::kMsgText, m, s);
}

inline std::vector<uint8_t> scene_update_frame(const std::string& view, const std::string& path,
                                               const std::string& part, uint64_t seq,
                                               const std::vector<float>& positions, const Stamp& stamp) {
    Json m = Json::object();
    m.set("sub", 2);
    m.set("view", view);
    m.set("seq", seq);
    m.set("stamp_ns", (uint64_t)5000 + seq);
    m.set("path", path);
    m.set("part", part);
    std::vector<wire::Section> s;
    s.push_back(wire::Section::make("positions", CALIPER_NET_DTYPE_F32, {(int64_t)positions.size() / 3, 3},
                                    positions.data(), positions.size() * 4));
    put_stamp(m, s, stamp);
    return encode(CALIPER_NET_MSG_SCENE_UPDATE, m, s);
}

inline std::vector<uint8_t> scene_transforms_frame(const std::string& view, const std::vector<std::string>& paths,
                                                   uint64_t seq, const std::vector<float>& matrices,
                                                   const Stamp& stamp) {
    Json m = Json::object();
    m.set("sub", 2);
    m.set("view", view);
    m.set("seq", seq);
    m.set("stamp_ns", (uint64_t)6000 + seq);
    Json p = Json::array();
    for (const auto& x : paths) p.push(x);
    m.set("paths", std::move(p));
    std::vector<wire::Section> s;
    s.push_back(wire::Section::make("matrices", CALIPER_NET_DTYPE_F32, {(int64_t)paths.size(), 16}, matrices.data(),
                                    matrices.size() * 4));
    put_stamp(m, s, stamp);
    return encode(caliper_rec::kMsgSceneTransforms, m, s);
}

inline std::vector<uint8_t> scene_clear_frame(const std::string& view, const std::string& path, uint64_t seq,
                                              bool recursive, const std::vector<std::string>& parts, bool reset,
                                              const Stamp& stamp) {
    Json m = Json::object();
    m.set("sub", 2);
    m.set("view", view);
    m.set("seq", seq);
    m.set("stamp_ns", (uint64_t)7000 + seq);
    m.set("path", path);
    if (recursive) m.set("recursive", true);
    if (reset) m.set("reset", true);
    if (!parts.empty()) {
        Json p = Json::array();
        for (const auto& x : parts) p.push(x);
        m.set("parts", std::move(p));
    }
    std::vector<wire::Section> s;
    put_stamp(m, s, stamp);
    return encode(CALIPER_NET_MSG_SCENE_CLEAR, m, s);
}

inline std::vector<uint8_t> scene_classes_frame(const std::string& view, uint64_t seq, const Stamp& stamp) {
    Json m = Json::object();
    m.set("sub", 2);
    m.set("view", view);
    m.set("seq", seq);
    m.set("stamp_ns", (uint64_t)8000 + seq);
    Json c = Json::array();
    Json e = Json::object();
    e.set("id", 1);
    e.set("label", "robot");
    Json col = Json::array();
    for (int i = 0; i < 4; ++i) col.push(200);
    e.set("color", std::move(col));
    c.push(std::move(e));
    m.set("classes", std::move(c));
    std::vector<wire::Section> s;
    put_stamp(m, s, stamp);
    return encode(caliper_rec::kMsgSceneClasses, m, s);
}

}  // namespace rectest
