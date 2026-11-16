// write_fixtures <folder>: writes the recording fixtures that the web package's
// reader tests share with the C++ reader (tests/fixtures/recordings), the same
// bytes on every run: a fixed clock, a fixed uid and the pinned zstd.
//   small.mcap   a finished recording of every kind, with raw chunks after padding
//   torn.mcap    a recording whose writer stopped without its footer, two commits in
//   expected.json  what the C++ reader answers on each: items, frames' CRC-32,
//                  channels, timelines, ranges, latest-at and scene states
// Stamps travel as decimal strings, since JavaScript numbers hold 53 bits.
#define DOCTEST_CONFIG_DISABLE
#include "net/json.h"
#include "recording/crc32.h"
#include "recording/recorder.h"
#include "recording/recording_reader.h"
#include "sample_session.h"

#include <cstdio>
#include <set>
#include <string>

using namespace caliper_rec;
using caliper_net::Json;

namespace {

int64_t g_now = rectest::kT0;

RecorderOptions fixture_options(const std::string& path) {
    RecorderOptions o;
    o.path = path;
    o.title = "fixture";
    o.software = "fixtures";
    o.uid = "00112233445566778899aabbccddeeff";
    o.large_frame = 4u << 10;
    o.align = 4u << 10;
    o.sync_seconds = 0.1;
    o.keyframes.items = 8;
    o.limit_bytes = 1u << 20;
    o.clock = [] { return g_now; };
    return o;
}

bool record(Recorder& rec, const std::vector<rectest::SampleFrame>& frames, std::string* err) {
    for (size_t i = 0; i < frames.size() && i < 10000; ++i) {
        g_now = frames[i].receive_ns;
        if (!rec.record(frames[i].bytes.data(), frames[i].bytes.size(), frames[i].receive_ns, err)) return false;
    }
    return true;
}

std::string s64(int64_t v) { return std::to_string(v); }

Json describe(const Recording& r) {
    Json out = Json::object();
    out.set("complete", r.state() == Recording::State::kComplete);
    out.set("items", (uint64_t)r.size());
    Json tls = Json::array();
    Json ranges = Json::object();
    for (size_t t = 0; t < r.timelines().size(); ++t) {
        tls.push(r.timelines()[t].name);
        const TimelineRange rg = r.range((int)t);
        Json a = Json::array();
        if (!rg.empty) {
            a.push(s64(rg.min));
            a.push(s64(rg.max));
        }
        ranges.set(r.timelines()[t].name, std::move(a));
    }
    out.set("timelines", std::move(tls));
    out.set("ranges", std::move(ranges));
    Json chans = Json::array();
    for (const auto& c : r.channels()) {
        Json o = Json::object();
        o.set("id", (uint64_t)c.id);
        o.set("topic", c.topic);
        o.set("role", c.role);
        o.set("kind", c.kind);
        o.set("view", c.view);
        o.set("path", c.path);
        o.set("part", c.part);
        o.set("scene_channel", (uint64_t)c.scene_channel);
        chans.push(std::move(o));
    }
    out.set("channels", std::move(chans));
    Json frames = Json::array();
    std::string err;
    for (size_t i = 0; i < r.size(); ++i) {
        FrameRef f;
        Json row = Json::array();
        row.push(r.item(i).entry.item);
        row.push((uint64_t)r.item(i).entry.channel);
        if (r.frame(i, &f, &err)) {
            row.push((uint64_t)f.size);
            row.push((uint64_t)crc32(f.data, f.size));
        }
        frames.push(std::move(row));
    }
    out.set("frames", std::move(frames));
    // Latest-at: on every timeline, at the ends of its range and around a sample of stamps.
    Json latest = Json::array();
    Json scenes = Json::array();
    for (size_t t = 0; t < r.timelines().size(); ++t) {
        const TimelineRange rg = r.range((int)t);
        if (rg.empty) continue;
        std::set<int64_t> values{rg.min - 1, rg.min, rg.max, rg.max + 1};
        size_t k = 0;
        for (size_t i = 0; i < r.size(); ++i) {
            const int64_t s = r.item(i).entry.stamp[t];
            if (s == kStampAbsent || (r.item(i).entry.flags & kFlagStatic)) continue;
            if (k++ % 17 == 0) {
                values.insert(s);
                values.insert(s - 1);
            }
        }
        for (int64_t v : values) {
            for (const auto& c : r.channels()) {
                if (c.role != "view" && c.role != "scene_part") continue;
                const auto a = r.latest_at(c.id, (int)t, v);
                Json q = Json::array();
                q.push((uint64_t)c.id);
                q.push((uint64_t)t);
                q.push(s64(v));
                if (a) q.push(r.item(*a).entry.item);
                else q.push(nullptr);
                latest.push(std::move(q));
            }
            for (const auto& c : r.channels()) {
                if (c.role != "scene_control") continue;
                const SceneState st = r.scene_state(c.id, (int)t, v);
                Json q = Json::object();
                q.set("scene", (uint64_t)c.id);
                q.set("timeline", (uint64_t)t);
                q.set("value", s64(v));
                Json parts = Json::array();
                for (const auto& p : st.parts) {
                    Json e = Json::array();
                    e.push((uint64_t)p.first);
                    e.push(r.item(p.second).entry.item);
                    parts.push(std::move(e));
                }
                q.set("parts", std::move(parts));
                Json xf = Json::array();
                for (const auto& p : st.transforms) {
                    Json e = Json::array();
                    e.push(*r.entity_path(p.first));
                    e.push(r.item(p.second).entry.item);
                    xf.push(std::move(e));
                }
                q.set("transforms", std::move(xf));
                if (st.classes) q.set("classes", r.item(*st.classes).entry.item);
                else q.set("classes", nullptr);
                scenes.push(std::move(q));
            }
        }
    }
    out.set("latest_at", std::move(latest));
    out.set("scene_states", std::move(scenes));
    return out;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 2) {
        std::fprintf(stderr, "usage: write_fixtures <folder>\n");
        return 2;
    }
    const std::string dir = argv[1];
    std::string err;
    if (!make_directory(dir, &err)) {
        std::fprintf(stderr, "write_fixtures: %s\n", err.c_str());
        return 1;
    }
    {
        g_now = rectest::kT0;
        auto rec = Recorder::create(fixture_options(join_path(dir, "small.mcap")), &err);
        if (!rec || !record(*rec, rectest::sample_session(16, 4, 8), &err) || !rec->close(&err)) {
            std::fprintf(stderr, "write_fixtures: small.mcap: %s\n", err.c_str());
            return 1;
        }
    }
    {
        // Stopped as a killed writer would: after its second commit and some frames more.
        g_now = rectest::kT0;
        auto rec = Recorder::create(fixture_options(join_path(dir, "torn.mcap")), &err);
        if (!rec || !record(*rec, rectest::sample_session(24, 6, 8), &err)) {
            std::fprintf(stderr, "write_fixtures: torn.mcap: %s\n", err.c_str());
            return 1;
        }
        rec->crash_for_tests();
    }
    Json expected = Json::object();
    for (const char* name : {"small.mcap", "torn.mcap"}) {
        OpenOptions o;
        o.recover = false;   // read as it is; the fixture stays torn
        auto r = Recording::open(join_path(dir, name), o, &err);
        if (!r) {
            std::fprintf(stderr, "write_fixtures: reading %s: %s\n", name, err.c_str());
            return 1;
        }
        expected.set(name, describe(*r));
    }
    const std::string text = expected.dump() + "\n";
    File f;
    if (!File::create_new(join_path(dir, "expected.json"), &f, &err) || !f.append(text.data(), text.size(), &err)) {
        std::fprintf(stderr, "write_fixtures: expected.json: %s\n", err.c_str());
        return 1;
    }
    std::printf("wrote small.mcap, torn.mcap and expected.json\n");
    return 0;
}
