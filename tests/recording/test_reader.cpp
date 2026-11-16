// The recording reader's queries: latest-at on every timeline and the state
// of a scene through keyframes, each against a brute force written here
// independently, and the order of a forward replay.
#include "recorder_util.h"
#include "recording/recording_reader.h"

#include <doctest/doctest.h>

#include <algorithm>
#include <cstring>
#include <map>
#include <optional>
#include <set>

using namespace caliper_rec;
using namespace rectest;

namespace {

std::unique_ptr<Recording> record_sample(const TestDir& dir, int steps, std::vector<SampleFrame>* frames) {
    Clock clock;
    const std::string path = dir.file("run.mcap");
    RecorderOptions o = test_options(path, clock);
    o.keyframes.items = 16;
    std::string err;
    auto rec = Recorder::create(o, &err);
    REQUIRE_MESSAGE(rec, err);
    *frames = sample_session(steps, 7);
    record_frames(*rec, *frames, clock);
    REQUIRE(rec->close(&err));
    account(rec->stats().bytes);
    auto r = Recording::open(path, OpenOptions(), &err);
    REQUIRE_MESSAGE(r, err);
    return r;
}

std::pair<int64_t, size_t> key(const Recording& r, size_t i, int t) { return {r.item(i).entry.stamp[t], i}; }

std::optional<size_t> brute_latest(const Recording& r, uint16_t ch, int t, int64_t c) {
    std::optional<size_t> best, stat;
    for (size_t i = 0; i < r.size(); ++i) {
        const Entry& e = r.item(i).entry;
        if (e.channel != ch) continue;
        if (e.flags & kFlagStatic) {
            stat = i;
            continue;
        }
        if (e.stamp[t] == kStampAbsent || e.stamp[t] > c) continue;
        if (!best || key(r, i, t) > key(r, *best, t)) best = i;
    }
    return best ? best : stat;
}

// The facts of a scene item that the brute force needs, from its frame.
struct Fact {
    size_t i;
    Entry e;
    FrameInfo info;
};

bool covers(const std::string& root, bool recursive, const std::string& path) {
    if (root == path) return true;
    if (!recursive) return false;
    if (root.empty()) return true;
    return path.size() > root.size() && path.compare(0, root.size(), root) == 0 && path[root.size()] == '/';
}

SceneState brute_scene(const Recording& r, uint16_t scene, int t, int64_t c) {
    std::vector<Fact> facts;
    std::string err;
    for (size_t i = 0; i < r.size(); ++i) {
        const Entry& e = r.item(i).entry;
        const ChannelDef* d = r.channel(e.channel);
        if (!(e.channel == scene || (d->role == "scene_part" && d->scene_channel == scene))) continue;
        FrameRef f;
        REQUIRE(r.frame(i, &f, &err));
        Fact fact{i, e, FrameInfo()};
        REQUIRE(describe_frame(f.data, f.size, &fact.info, &err));
        facts.push_back(std::move(fact));
    }
    auto entity_of = [&](const std::string& path) -> uint32_t {
        for (uint32_t id = 0; id < 100000; ++id) {
            const std::string* p = r.entity_path(id);
            if (!p) break;
            if (*p == path && r.channel(scene)) {
                // Entities are per scene; this test has one scene.
                return id;
            }
        }
        FAIL("no entity " << path);
        return 0;
    };
    SceneState out;
    // Static layer: arrival order; a reset of either kind empties it.
    std::map<uint16_t, size_t> sparts;
    std::map<std::string, size_t> sxf;
    std::optional<size_t> sclasses;
    std::optional<size_t> last_static_reset;
    for (const auto& f : facts) {
        if (f.e.flags & kFlagReset) {
            sparts.clear();
            sxf.clear();
            sclasses.reset();
        }
        if (!(f.e.flags & kFlagStatic)) continue;
        if (f.e.flags & kFlagReset) last_static_reset = f.i;
        switch (f.info.item) {
            case ItemKind::kSceneUpdate: sparts[f.e.channel] = f.i; break;
            case ItemKind::kSceneTransforms:
                for (const auto& p : f.info.paths) sxf[p] = f.i;
                break;
            case ItemKind::kSceneClasses: sclasses = f.i; break;
            case ItemKind::kSceneClear:
                if (f.e.flags & kFlagReset) break;
                for (auto it = sparts.begin(); it != sparts.end();) {
                    const ChannelDef* d = r.channel(it->first);
                    if ((part_bit(d->part) & f.info.clear_parts) &&
                        covers(f.info.path, (f.e.flags & kFlagRecursive) != 0, d->path))
                        it = sparts.erase(it);
                    else
                        ++it;
                }
                if (f.info.clear_parts & kPartTransform)
                    for (auto it = sxf.begin(); it != sxf.end();)
                        it = covers(f.info.path, (f.e.flags & kFlagRecursive) != 0, it->first) ? sxf.erase(it) : ++it;
                break;
            default: break;
        }
    }
    // Stamped layer: per part, the newest update at or before the cursor by
    // (stamp, arrival), unless a clear or a reset at or before the cursor comes after it.
    std::vector<const Fact*> cand;
    for (const auto& f : facts) {
        if (f.e.flags & kFlagStatic) continue;
        if (last_static_reset && f.i < *last_static_reset) continue;
        if (f.e.stamp[t] == kStampAbsent || f.e.stamp[t] > c) continue;
        cand.push_back(&f);
    }
    auto later = [&](const Fact* a, const Fact* b) { return key(r, a->i, t) > key(r, b->i, t); };
    auto cleared = [&](const Fact* u, uint32_t bit, const std::string& path) {
        for (const Fact* k : cand) {
            if (k->info.item != ItemKind::kSceneClear || !later(k, u)) continue;
            if (k->e.flags & kFlagReset) return true;
            if ((k->info.clear_parts & bit) && covers(k->info.path, (k->e.flags & kFlagRecursive) != 0, path)) return true;
        }
        return false;
    };
    for (const auto& c2 : r.channels()) {
        if (c2.role != "scene_part" || c2.scene_channel != scene) continue;
        const Fact* best = nullptr;
        for (const Fact* f : cand)
            if (f->info.item == ItemKind::kSceneUpdate && f->e.channel == c2.id && (!best || later(f, best))) best = f;
        if (best && !cleared(best, part_bit(c2.part), c2.path)) out.parts[c2.id] = best->i;
        else if (sparts.count(c2.id)) out.parts[c2.id] = sparts[c2.id];
    }
    std::set<std::string> paths;
    for (const auto& f : facts)
        for (const auto& p : f.info.paths) paths.insert(p);
    for (const auto& p : paths) {
        const Fact* best = nullptr;
        for (const Fact* f : cand)
            if (f->info.item == ItemKind::kSceneTransforms &&
                std::find(f->info.paths.begin(), f->info.paths.end(), p) != f->info.paths.end() && (!best || later(f, best)))
                best = f;
        if (best && !cleared(best, kPartTransform, p)) out.transforms[entity_of(p)] = best->i;
        else if (sxf.count(p)) out.transforms[entity_of(p)] = sxf[p];
    }
    const Fact* best = nullptr;
    for (const Fact* f : cand)
        if (f->info.item == ItemKind::kSceneClasses && (!best || later(f, best))) best = f;
    bool reset_after = false;
    if (best)
        for (const Fact* k : cand)
            if ((k->e.flags & kFlagReset) && later(k, best)) reset_after = true;
    if (best && !reset_after) out.classes = best->i;
    else if (sclasses) out.classes = sclasses;
    return out;
}

}  // namespace

TEST_CASE("latest-at answers as a brute force on every timeline" * doctest::timeout(60)) {
    TestDir dir("latest-at");
    std::vector<SampleFrame> frames;
    auto r = record_sample(dir, 60, &frames);
    REQUIRE(r->state() == Recording::State::kComplete);
    REQUIRE(r->size() == frames.size());
    std::string err;
    for (size_t i = 0; i < r->size(); ++i) {
        FrameRef f;
        REQUIRE(r->frame(i, &f, &err));
        REQUIRE(f.size == frames[i].bytes.size());
        CHECK(std::memcmp(f.data, frames[i].bytes.data(), f.size) == 0);
    }
    REQUIRE(r->timelines().size() == 3);
    const int step = r->timeline("step"), time = r->timeline("time"), episode = r->timeline("episode");
    REQUIRE((step == 0 && time == 1 && episode == 2));
    int checked = 0;
    for (const auto& c : r->channels()) {
        if (c.role != "view" && c.role != "scene_part") continue;
        for (int64_t v = -1; v <= 61; ++v) {
            CHECK(r->latest_at(c.id, step, v) == brute_latest(*r, c.id, step, v));
            CHECK(r->latest_at(c.id, episode, v / 7) == brute_latest(*r, c.id, episode, v / 7));
            const int64_t tv = kT0 + v * 10000000 + (v % 3);
            CHECK(r->latest_at(c.id, time, tv) == brute_latest(*r, c.id, time, tv));
            checked += 3;
        }
    }
    MESSAGE(checked << " latest-at queries");
    // The static floor is the fallback of its part before anything else.
    const ChannelDef* floor = nullptr;
    for (const auto& c : r->channels())
        if (c.role == "scene_part" && c.path == "floor") floor = &c;
    REQUIRE(floor);
    auto f = r->latest_at(floor->id, step, -100);
    REQUIRE(f);
    CHECK((r->item(*f).entry.flags & kFlagStatic));
}

TEST_CASE("a scene's state through keyframes equals a replay and a brute force" * doctest::timeout(120)) {
    TestDir dir("scene-state");
    std::vector<SampleFrame> frames;
    auto r = record_sample(dir, 90, &frames);
    const ChannelDef* world = r->view("world");
    REQUIRE(world);
    REQUIRE(world->role == "scene_control");
    REQUIRE(!r->segment(0).index().keyframes.empty());
    const int step = 0, time = 1, episode = 2;
    CHECK(r->monotonic(world->id, step));
    CHECK(r->monotonic(world->id, time));
    CHECK(r->monotonic(world->id, episode));
    int with_keyframe = 0, checked = 0;
    for (int64_t v = -1; v <= 91; ++v) {
        for (int t : {step, time, episode}) {
            const int64_t c = t == step ? v : t == episode ? v / 7 : kT0 + v * 10000000 + 4;
            const SceneState a = r->scene_state(world->id, t, c);
            const SceneState b = r->scene_state_by_replay(world->id, t, c);
            const SceneState brute = brute_scene(*r, world->id, t, c);
            INFO("timeline " << t << " at " << c);
            CHECK(a == brute);
            CHECK(b == brute);
            if (a.used_keyframe) ++with_keyframe;
            ++checked;
        }
    }
    MESSAGE(checked << " scene states, " << with_keyframe << " from a keyframe");
    CHECK(with_keyframe > checked / 2);
    // At step 10 the recursive clear of robot/arm removed its mesh, its tip and its
    // transform after their updates, leaving the static floor and robot's transform;
    // at step 11 the tip is back.
    const SceneState s10 = r->scene_state(world->id, step, 10);
    CHECK(s10.parts.size() == 1);
    CHECK(s10.transforms.size() == 1);
    const SceneState s11 = r->scene_state(world->id, step, 11);
    CHECK(s11.parts.size() == 2);
    CHECK(s11.transforms.size() == 2);
    // At the end the floor (static), the arm's mesh and its tip are there, and both links' transforms.
    const SceneState end = r->scene_state(world->id, step, 1000);
    CHECK(end.parts.size() == 3);
    CHECK(end.transforms.size() == 2);
    CHECK(end.classes.has_value());
}

TEST_CASE("a forward replay passes the items between two positions in stamp order" * doctest::timeout(30)) {
    TestDir dir("between");
    std::vector<SampleFrame> frames;
    auto r = record_sample(dir, 40, &frames);
    const ChannelDef* world = r->view("world");
    const ChannelDef* weights = r->view("weights");
    REQUIRE((world && weights));
    for (int64_t lo = -1; lo < 40; lo += 3) {
        const int64_t hi = lo + 5;
        for (uint16_t ch : {world->id, weights->id}) {
            const std::vector<size_t> got = r->between(ch, 0, lo, hi);
            size_t expect = 0;
            for (size_t i = 0; i < r->size(); ++i) {
                const Entry& e = r->item(i).entry;
                const ChannelDef* d = r->channel(e.channel);
                const bool mine = e.channel == ch || (d->role == "scene_part" && d->scene_channel == ch);
                if (mine && !(e.flags & kFlagStatic) && e.stamp[0] != kStampAbsent && e.stamp[0] > lo && e.stamp[0] <= hi)
                    ++expect;
            }
            CHECK(got.size() == expect);
            for (size_t k = 1; k < got.size(); ++k)
                CHECK(key(*r, got[k - 1], 0) < key(*r, got[k], 0));
        }
    }
}

namespace {

std::vector<int64_t> brute_positions(const Recording& r, const std::vector<uint16_t>& chans, int t) {
    std::set<int64_t> pos;
    for (size_t i = 0; i < r.size(); ++i) {
        const Entry& e = r.item(i).entry;
        if ((e.flags & kFlagStatic) || e.stamp[t] == kStampAbsent) continue;
        const ChannelDef* d = r.channel(e.channel);
        bool mine = chans.empty() ? (d->role == "view" || d->role == "scene_control" || d->role == "scene_part") : false;
        for (uint16_t c : chans)
            if (e.channel == c || (d->role == "scene_part" && d->scene_channel == c)) mine = true;
        if (mine) pos.insert(e.stamp[t]);
    }
    return std::vector<int64_t>(pos.begin(), pos.end());
}

std::optional<int64_t> brute_step(const std::vector<int64_t>& pos, int64_t value, int count) {
    if (count > 0) {
        int k = 0;
        for (int64_t p : pos)
            if (p > value && ++k == count) return p;
    } else {
        int k = 0;
        for (auto it = pos.rbegin(); it != pos.rend(); ++it)
            if (*it < value && ++k == -count) return *it;
    }
    return std::nullopt;
}

}  // namespace

TEST_CASE("the scrubber's queries answer as a brute force" * doctest::timeout(120)) {
    TestDir dir("scrubber");
    std::vector<SampleFrame> frames;
    auto r = record_sample(dir, 60, &frames);
    const int step = 0, time = 1, episode = 2;
    // Ranges.
    for (int t : {step, time, episode}) {
        TimelineRange b;
        for (size_t i = 0; i < r->size(); ++i) {
            const Entry& e = r->item(i).entry;
            if ((e.flags & kFlagStatic) || e.stamp[t] == kStampAbsent) continue;
            if (b.empty || e.stamp[t] < b.min) b.min = e.stamp[t];
            if (b.empty || e.stamp[t] > b.max) b.max = e.stamp[t];
            b.empty = false;
        }
        CHECK(r->range(t) == b);
    }
    CHECK(r->range(step).min == 0);
    CHECK(r->range(step).max == 59);
    CHECK(r->range(5).empty);
    // The state of every view and scene at a cursor, and the first positions.
    const ChannelDef* world = r->view("world");
    REQUIRE(world);
    int states = 0;
    for (int64_t v = -2; v <= 61; v += 3) {
        for (int t : {step, time, episode}) {
            const int64_t c = t == step ? v : t == episode ? v / 7 : kT0 + v * 10000000 + 5;
            const CursorState s = r->state_at(t, c);
            for (const auto& ch : r->channels()) {
                if (ch.role != "view") continue;
                REQUIRE(s.views.count(ch.id));
                CHECK(s.views.at(ch.id) == brute_latest(*r, ch.id, t, c));
            }
            REQUIRE(s.scenes.size() == 1);
            CHECK(s.scenes.at(world->id) == brute_scene(*r, world->id, t, c));
            ++states;
        }
    }
    MESSAGE(states << " cursor states");
    for (const auto& ch : r->channels()) {
        if (ch.role != "view" && ch.role != "scene_control") continue;
        const auto pos = brute_positions(*r, {ch.id}, step);
        const auto first = r->first_position(ch.id, step);
        CHECK(first.has_value() == !pos.empty());
        if (first && !pos.empty()) CHECK(*first == pos.front());
    }
    // Stepping forward and back, over every view and scene, one view, a scene, two views.
    const uint16_t weights = r->view("weights")->id, embed = r->view("embed")->id, loss = r->view("loss")->id;
    int steps = 0;
    for (const std::vector<uint16_t>& chans :
         {std::vector<uint16_t>{}, std::vector<uint16_t>{embed}, std::vector<uint16_t>{world->id},
          std::vector<uint16_t>{loss, embed}}) {
        for (int t : {step, time, episode}) {
            const auto pos = brute_positions(*r, chans, t);
            REQUIRE(!pos.empty());
            std::vector<int64_t> probes{pos.front() - 1, pos.back() + 1};
            for (size_t k = 0; k < pos.size(); k += 3) {
                probes.push_back(pos[k]);
                probes.push_back(pos[k] + 1);
            }
            for (int64_t v : probes)
                for (int count : {1, 3, -1, -3, 1000}) {
                    CHECK(r->step(t, v, count, chans) == brute_step(pos, v, count));
                    ++steps;
                }
        }
    }
    MESSAGE(steps << " steps");
    (void)weights;
    // Switching timelines keeps the moment.
    for (int64_t v = -1; v <= 60; ++v) {
        std::optional<size_t> newest;
        for (size_t i = 0; i < r->size(); ++i) {
            const Entry& e = r->item(i).entry;
            if ((e.flags & kFlagStatic) || e.stamp[step] == kStampAbsent || e.stamp[step] > v) continue;
            if (!newest || std::make_pair(e.stamp[step], i) > std::make_pair(r->item(*newest).entry.stamp[step], *newest))
                newest = i;
        }
        for (int to : {time, episode}) {
            std::optional<int64_t> want;
            if (newest && r->item(*newest).entry.stamp[to] != kStampAbsent) want = r->item(*newest).entry.stamp[to];
            CHECK(r->switch_timeline(step, v, to) == want);
        }
    }
}

TEST_CASE("the scrubber follows a recording while it is written" * doctest::timeout(60)) {
    TestDir dir("scrubber-follow");
    Clock clock;
    const std::string path = dir.file("run.mcap");
    RecorderOptions o = test_options(path, clock);
    o.sync_seconds = 3600;
    o.keyframes.items = 16;
    std::string err;
    auto rec = Recorder::create(o, &err);
    REQUIRE_MESSAGE(rec, err);
    const auto frames = sample_session(40, 5);
    record_frames(*rec, frames, clock, 0, 30);
    REQUIRE(rec->commit(&err));
    auto r = Recording::open(path, OpenOptions(), &err);
    REQUIRE_MESSAGE(r, err);
    REQUIRE(r->state() == Recording::State::kRecording);
    size_t done = 30;
    for (size_t to : {(size_t)80, (size_t)140, (size_t)200, frames.size()}) {
        record_frames(*rec, frames, clock, done, to);
        REQUIRE(rec->commit(&err));
        done = to;
        REQUIRE_MESSAGE(r->refresh(&err), err);
        REQUIRE(r->size() == done);
        // The range reaches the newest committed step, the state there is what a brute force
        // finds, and there is nothing to step forward to.
        const TimelineRange range = r->range(0);
        int64_t newest = INT64_MIN;
        for (size_t i = 0; i < done; ++i) {
            FrameInfo info;
            REQUIRE(describe_frame(frames[i].bytes.data(), frames[i].bytes.size(), &info, &err));
            if (!info.stamp.empty()) newest = std::max(newest, info.stamp[0]);
        }
        CHECK(range.max == newest);
        const CursorState s = r->state_at(0, range.max);
        for (const auto& ch : r->channels())
            if (ch.role == "view") CHECK(s.views.at(ch.id) == brute_latest(*r, ch.id, 0, range.max));
        const ChannelDef* world = r->view("world");
        REQUIRE(world);
        CHECK(s.scenes.at(world->id) == brute_scene(*r, world->id, 0, range.max));
        CHECK_FALSE(r->step(0, range.max, 1, {}).has_value());
        CHECK(r->step(0, range.max, -1, {}).has_value());
    }
    REQUIRE(rec->close(&err));
    account(rec->stats().bytes);
    REQUIRE(r->refresh(&err));
    CHECK(r->state() == Recording::State::kComplete);
}
