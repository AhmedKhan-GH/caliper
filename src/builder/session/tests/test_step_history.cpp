// The session tests of the kept steps (design/instrument-interface.md, Step
// History): the depth, the history point, one value per step, the budget,
// the reset, and the cursor's moves over the kept steps.
#include <doctest/doctest.h>

#include <caliper_builder/session/history.h>
#include <caliper_builder/session/resolve.h>
#include <caliper_builder/session/values.h>
#include <caliper_builder/blueprint/format.h>

#include "../../../host/env_gen.h"

#include <cstdlib>
#include <cstring>
#include <limits>
#include <map>
#include <string>
#include <vector>

#ifdef _WIN32
#define setenv(k, v, overwrite) _putenv_s(k, v)
#define unsetenv(k) _putenv_s(k, "")
#endif

using namespace caliper_builder;

namespace {

struct ScopedEnv {
    std::string key;
    bool had_old = false;
    std::string old_val;

    ScopedEnv(const char* name, const char* value) : key(name) {
        if (const char* cur = std::getenv(name)) {
            had_old = true;
            old_val = cur;
        }
        if (value) setenv(key.c_str(), value, 1);
        else unsetenv(key.c_str());
    }
    ~ScopedEnv() {
        if (had_old) setenv(key.c_str(), old_val.c_str(), 1);
        else unsetenv(key.c_str());
    }
};

blueprint::Blueprint parse(const std::string& toml) {
    blueprint::ParseResult r = blueprint::parse_toml(toml);
    INFO(toml);
    REQUIRE(r.ok());
    return r.blueprint;
}

// A f32 tensor of `shape`, every element `fill`; a fresh buffer each call.
TensorData filled(std::vector<std::int64_t> shape, float fill) {
    TensorResult r = TensorData::allocate(DType::f32, shape);
    REQUIRE(r.error.ok());
    auto* p = reinterpret_cast<float*>(r.tensor.mutable_data());
    for (std::uint64_t i = 0; i < r.tensor.numel(); ++i) p[i] = fill;
    return r.tensor;
}

const char* kHead = "caliper_blueprint = 4\n";

}  // namespace

TEST_CASE("a live tensor source keeps 64 steps by default and its history when given") {
    const blueprint::Blueprint s = parse(std::string(kHead) +
                               "[[source]]\nid = \"act\"\ncatalog = \"live:act\"\n"
                               "[[source]]\nid = \"deep\"\ncatalog = \"live:act\"\nhistory = 100\n"
                               "[[source]]\nid = \"none\"\ncatalog = \"live:act\"\nhistory = 0\n"
                               "[[source]]\nid = \"derived\"\nfrom = \"act\"\n"
                               "[[source]]\nid = \"file\"\ncatalog = \"tensor:w\"\n");
    CHECK(history_depth(s, *s.find_source("act")) == kDefaultLiveDepth);
    CHECK(history_depth(s, *s.find_source("deep")) == 100);
    CHECK(history_depth(s, *s.find_source("none")) == 0);
    CHECK(history_depth(s, *s.find_source("derived")) == 0);
    CHECK(history_depth(s, *s.find_source("file")) == 0);

    StepHistory h;
    h.configure(s);
    for (int step = 1; step <= 150; ++step) h.append("live:act", step, filled({4}, float(step)));
    std::map<std::string, KeptSource> kept;
    for (const KeptSource& k : h.kept()) kept[k.id] = k;
    REQUIRE(kept.size() == 2);
    CHECK(kept["act"].steps == 64);
    CHECK(kept["act"].first == 87);
    CHECK(kept["act"].last == 150);
    CHECK(kept["act"].requested == 64);
    CHECK(kept["act"].bytes == 64 * 16);
    CHECK(kept["deep"].steps == 100);
    CHECK(kept["deep"].first == 51);
    const std::vector<std::string> ids = kept_catalog_ids(h);
    CHECK(ids == std::vector<std::string>{"live:act"});
}

TEST_CASE("the kept value is the value after the longest reference-free run of shipped steps") {
    const blueprint::Blueprint s = parse(std::string(kHead) +
                               "[[state]]\nid = \"token\"\ntype = \"integer\"\n"
                               "[[source]]\nid = \"act\"\ncatalog = \"live:act\"\n"
                               "transform = [{ op = \"reduce\", fn = \"sum\", axis = 1 },"
                               " { op = \"slice\", axis = 0, index = { state = \"token\" } }]\n");
    const blueprint::Source& act = *s.find_source("act");
    CHECK(history_point(s, act) == 1);
    StepHistory h;
    h.configure(s);
    h.append("live:act", 7, filled({3, 2}, 1.5f));
    const auto v = h.at("act", 7);
    REQUIRE(v);
    CHECK(v->first == 7);
    CHECK(v->second.shape() == std::vector<std::int64_t>{3});
    CHECK(v->second.element(0) == doctest::Approx(3.0));
}

TEST_CASE("one value per step, the newest at or before a step, and a window by step numbers") {
    const blueprint::Blueprint s = parse(std::string(kHead) + "[[source]]\nid = \"act\"\ncatalog = \"live:act\"\n");
    StepHistory h;
    h.configure(s);
    h.append("live:other", 3, filled({1}, 9));   // not a root of the blueprint: nothing kept
    CHECK(h.kept_steps().empty());
    for (int step : {10, 20, 30}) h.append("live:act", step, filled({1}, float(step)));
    h.append("live:act", 30, filled({1}, 31));   // a later value of the newest step replaces it
    CHECK(h.kept_steps() == std::vector<std::int64_t>{10, 20, 30});
    CHECK(h.at("act", 25)->first == 20);
    CHECK(h.at("act", 25)->second.element(0) == doctest::Approx(20));
    CHECK(h.at("act", 35)->second.element(0) == doctest::Approx(31));
    CHECK_FALSE(h.at("act", 5));
    const auto w = h.window("act", 15, 30);
    REQUIRE(w.size() == 2);
    CHECK(w[0].first == 20);
    CHECK(w[1].first == 30);
    // A new shape keeps older point values but starts a new stacked window.
    h.append("live:act", 40, filled({2}, 1));
    CHECK(h.kept_steps() == std::vector<std::int64_t>{10, 20, 30, 40});
    CHECK(h.at("act", 30)->second.shape() == std::vector<std::int64_t>{1});
    CHECK(h.at("act", 30)->second.element(0) == 31);
    const auto reshaped = h.window("act", 15, 40);
    REQUIRE(reshaped.size() == 1);
    CHECK(reshaped.front().first == 40);
}

TEST_CASE("a change of a source's chain clears its steps, and an unrelated edit keeps them") {
    const std::string base = std::string(kHead) + "[[source]]\nid = \"act\"\ncatalog = \"live:act\"\n";
    StepHistory h;
    h.configure(parse(base));
    h.append("live:act", 1, filled({2}, 1));
    h.configure(parse(base + "[[source]]\nid = \"other\"\ncatalog = \"live:b\"\n"));
    CHECK(h.kept_steps() == std::vector<std::int64_t>{1});
    h.configure(parse(std::string(kHead) + "[[source]]\nid = \"act\"\ncatalog = \"live:act\"\n"
                                           "transform = [{ op = \"reduce\", fn = \"mean\", axis = 0 }]\n"));
    CHECK(h.kept_steps().empty());
    h.append("live:act", 2, filled({2}, 1));
    h.clear();
    CHECK(h.kept_steps().empty());
    CHECK(h.cursor().live);
}

TEST_CASE("saved instruments keep their own source shapes at the same step") {
    const blueprint::Blueprint s = parse(std::string(kHead) +
                                         "[[source]]\nid = \"eval_result\"\ncatalog = \"live:eval.classification\"\nhistory = 64\n");
    StepHistory h;
    h.configure(s, "digit_occlusion");
    h.append_view("live:eval.classification", 3, filled({2, 2}, 1));
    h.configure(s, "spatial_robustness");
    h.append_view("live:eval.classification", 3, filled({3, 2}, 2));
    h.append_view("live:eval.classification", 400, filled({3, 2}, 3));

    h.configure(s, "digit_occlusion");
    auto kept = h.at("eval_result", 3);
    REQUIRE(kept);
    CHECK(kept->second.shape() == std::vector<std::int64_t>{2, 2});
    CHECK(kept->second.element(0) == 1);
    h.append_view("live:eval.classification", 400, filled({2, 2}, 4));
    CHECK(h.at("eval_result", 400)->second.element(0) == 4);

    h.configure(s, "spatial_robustness");
    kept = h.at("eval_result", 3);
    REQUIRE(kept);
    CHECK(kept->second.shape() == std::vector<std::int64_t>{3, 2});
    CHECK(kept->second.element(0) == 2);
    CHECK(h.at("eval_result", 400)->second.element(0) == 3);
}

TEST_CASE("a new instrument never inherits raw evaluations from another instrument") {
    const blueprint::Blueprint morph = parse(std::string(kHead) +
        "[[source]]\nid = \"eval_result\"\ncatalog = \"live:eval.classification\"\nhistory = 64\n");
    const blueprint::Blueprint draw = parse(std::string(kHead) +
        "[[source]]\nid = \"eval_result\"\ncatalog = \"live:eval.single.classification\"\nhistory = 64\n");
    StepHistory h;
    h.configure(morph, "morph");
    h.append_view("live:eval.single.classification", 400, filled({1, 2}, 7));
    h.configure(draw, "draw");
    CHECK_FALSE(h.at("eval_result", 400));
    REQUIRE(h.at("live:eval.single.classification", 400));

    h.append_view("live:eval.single.classification", 400, filled({1, 2}, 9));
    h.configure(morph, "morph");
    h.configure(draw, "draw");
    const auto kept = h.at("eval_result", 400);
    REQUIRE(kept);
    CHECK(kept->second.element(0) == 9);
}

TEST_CASE("saved instruments rebuild training sources from newer raw snapshots") {
    const blueprint::Blueprint s = parse(std::string(kHead) +
                                         "[[source]]\nid = \"accuracy_history\"\ncatalog = \"live:accuracy\"\nhistory = 64\n");
    StepHistory h;
    h.configure(s, "class_separation");
    h.append_view("live:accuracy", 10, filled({1}, 10));
    h.configure(s, "draw");
    h.append_view("live:accuracy", 20, filled({1}, 20));
    h.append_view("live:accuracy", 30, filled({1}, 30));
    h.configure(s, "class_separation");
    const auto values = h.window("accuracy_history", 0, 30);
    REQUIRE(values.size() == 3);
    CHECK(values.back().first == 30);
    CHECK(values.back().second.element(0) == 30);
}

TEST_CASE("a run that becomes active again keeps the depth that the project asks now") {
    // Rule G3. Run a's raw ring begins before the project asks more than 64 steps; the project asks
    // 200 while run b is active, and run a then becomes active again: its raw ring keeps 200.
    const blueprint::Blueprint other = parse(std::string(kHead) +
        "[[source]]\nid = \"accuracy\"\ncatalog = \"live:accuracy\"\n");
    const blueprint::Blueprint kept = parse(std::string(kHead) +
        "[[source]]\nid = \"logits\"\ncatalog = \"live:probe.logits\"\nhistory = 200\n");
    StepHistory h;
    h.select_run("a");
    h.configure(other, "grand_tour");
    h.append_view("live:probe.logits", 1, filled({2}, 1));
    h.select_run("b");
    h.retain_depths(requested_depths(kept));
    h.select_run("a");
    for (int step = 2; step <= 150; ++step) h.append_view("live:probe.logits", step, filled({2}, float(step)));
    h.configure(kept, "kept_frames");
    const auto values = h.window("logits", 0, 150);
    REQUIRE(values.size() == 150);
    CHECK(values.front().first == 1);
}

TEST_CASE("the budget shortens the largest rings first") {
    // Every view shares this 64 KiB buffer. The history counts each retained
    // value, but the test allocates no large payload. Each large ring asks
    // for 125 MiB, below the per-source cap. Add enough rings to exceed the
    // total budget while the small ring retains all of its steps.
    ScopedEnv clear_override(caliper_env::kHistoryBudget, nullptr);
    StepHistory h;
    const std::uint64_t budget = h.budget_bytes();
    REQUIRE(budget >= kHistoryBudgetFloorBytes);

    const TensorData value = filled({16384}, 1);
    constexpr std::int64_t large_steps = 2000, small_steps = 64;
    const std::uint64_t step_bytes = value.nbytes();
    const std::uint64_t small_bytes = small_steps * step_bytes;
    const std::uint64_t large_bytes = large_steps * step_bytes;
    REQUIRE(large_bytes < kHistorySourceBytes);
    const std::size_t rings = (budget - small_bytes) / large_bytes + 1;
    REQUIRE(rings * large_bytes + small_bytes > budget);
    std::string toml = std::string(kHead) + "[[source]]\nid = \"small\"\ncatalog = \"live:b\"\nhistory = 64\n";
    for (std::size_t i = 1; i <= rings; ++i)
        toml += "[[source]]\nid = \"big" + std::to_string(i) + "\"\ncatalog = \"live:a\"\nhistory = 2000\n";
    const blueprint::Blueprint s = parse(toml);
    h.configure(s);
    for (std::int64_t step = 0; step < large_steps; ++step) {
        h.append("live:a", step, value);
        h.append("live:b", step, value);
    }
    std::map<std::string, KeptSource> kept;
    std::uint64_t total = 0;
    for (const KeptSource& k : h.kept()) {
        kept[k.id] = k;
        total += k.bytes;
    }
    REQUIRE(kept.size() == rings + 1);
    CHECK(total <= budget);
    CHECK(budget - total < rings * step_bytes);
    CHECK(kept["small"].steps == small_steps);
    CHECK(kept["small"].note.empty());
    const auto expected = static_cast<std::int64_t>((budget - small_bytes) / rings / step_bytes);
    REQUIRE(expected < large_steps);
    for (std::size_t i = 1; i <= rings; ++i) {
        const std::string id = "big" + std::to_string(i);
        CAPTURE(id);
        CHECK(kept[id].requested == large_steps);
        CHECK(kept[id].steps == expected);
        CHECK(kept[id].last == large_steps - 1);
        CHECK(kept[id].note.find(id) != std::string::npos);
    }
}

TEST_CASE("one raw source keeps at most 128 MiB and says which step keeps more") {
    // A raw activation uses 8 MiB per step. Its default 64 steps request
    // 512 MiB, above the per-source cap. The views share one buffer, and
    // the reduced source makes 16 KiB values.
    const TensorData value = filled({512, 4096}, 1);
    const blueprint::Blueprint s = parse(std::string(kHead) +
                               "[[source]]\nid = \"raw\"\ncatalog = \"live:mlp.act\"\n"
                               "[[source]]\nid = \"mean\"\ncatalog = \"live:mlp.act\"\n"
                               "[[source.transform]]\nop = \"reduce\"\nfn = \"mean\"\naxis = 0\n");
    StepHistory h;
    h.configure(s);
    for (int step = 1; step <= 64; ++step) h.append("live:mlp.act", step, value);
    std::map<std::string, KeptSource> kept;
    for (const KeptSource& k : h.kept()) kept[k.id] = k;
    REQUIRE(kept.size() == 2);
    CHECK(kHistorySourceBytes == std::uint64_t(128) << 20);
    CHECK(kept["raw"].requested == kDefaultLiveDepth);
    CHECK(kept["raw"].steps == (std::int64_t)(kHistorySourceBytes / value.nbytes()));
    CHECK(kept["raw"].steps == 16);
    CHECK(kept["raw"].bytes <= kHistorySourceBytes);
    CHECK(kept["raw"].last == 64);
    CHECK(kept["raw"].note.find("The source raw keeps 16 of its 64 steps") == 0);
    CHECK(kept["raw"].note.find("reduce step") != std::string::npos);
    CHECK(kept["mean"].steps == 64);
    CHECK(kept["mean"].note.empty());
}

TEST_CASE("the cursor is live, holds at the nearest kept step, steps, plays and clamps") {
    const blueprint::Blueprint s = parse(std::string(kHead) + "[[source]]\nid = \"act\"\ncatalog = \"live:act\"\nhistory = 3\n"
                                                    "[[control]]\nid = \"t\"\nkind = \"transport\"\nbind = \"cursor\"\n"
                                                    "options = { speed = 20 }\n");
    StepHistory h;
    h.configure(s);
    CHECK(h.cursor().live);
    CHECK(h.cursor().speed == doctest::Approx(20));
    for (int step : {10, 20, 30}) h.append("live:act", step, filled({1}, float(step)));
    CursorState c = h.cursor();
    CHECK(c.live);
    CHECK(c.step == 30);
    CHECK(c.first == 10);
    CHECK(c.latest == 30);

    CursorState want = c;
    want.live = false;
    want.step = 14;
    c = h.set_cursor(want);
    CHECK_FALSE(c.live);
    CHECK(c.step == 10);   // the nearest kept step
    c = h.step_cursor(1);
    CHECK(c.step == 20);
    c = h.step_cursor(-5);
    CHECK(c.step == 10);
    c = h.step_cursor(100);
    CHECK(c.step == 30);
    CHECK_FALSE(c.live);

    // A held cursor stays while the run goes on, until its step falls out.
    want = h.cursor();
    want.step = 10;
    h.set_cursor(want);
    h.append("live:act", 40, filled({1}, 40));
    CHECK(h.cursor().step == 20);   // 10 fell out: the cursor moved to first
    CHECK(h.cursor().latest == 40);

    // Play moves at the speed and goes live at the newest step.
    want = h.cursor();
    want.playing = true;
    c = h.set_cursor(want);
    CHECK(c.playing);
    h.tick(0.5);   // 10 steps at 20 a second
    CHECK(h.cursor().step == 30);
    h.tick(1.0);
    CHECK(h.cursor().live);
    CHECK(h.cursor().step == 40);
    CHECK_FALSE(h.cursor().playing);

    want = h.cursor();
    want.live = true;
    CHECK(h.set_cursor(want).step == 40);
}

TEST_CASE("history memory of the default depth" * doctest::skip(std::getenv(caliper_env::kHistoryMeasure) == nullptr)) {
    // Measured under /usr/bin/time -l: the default 64 steps of one raw
    // hidden activation of the small (256, 1024) and the medium (512, 4096)
    // multilayer perceptron, each value a fresh copy as the live catalog
    // makes one per snapshot.
    const std::string size = std::getenv(caliper_env::kHistoryMeasure);
    const std::vector<std::int64_t> shape =
        size == "medium" ? std::vector<std::int64_t>{512, 4096} : std::vector<std::int64_t>{256, 1024};
    const blueprint::Blueprint s = parse(std::string(kHead) + "[[source]]\nid = \"act\"\ncatalog = \"live:act\"\n");
    StepHistory h;
    h.configure(s);
    for (int step = 0; step < 80; ++step) h.append("live:act", step, filled(shape, float(step)));
    const KeptSource k = h.kept().front();
    MESSAGE("history " << size << ": " << k.steps << " steps, " << k.bytes << " bytes");
    CHECK(k.steps == kDefaultLiveDepth);
}

TEST_CASE("a live series keeps its newest value at each step only for a source that states history") {
    const blueprint::Blueprint s = parse(std::string(kHead) +
                               "[[source]]\nid = \"loss\"\ncatalog = \"live:loss\"\nhistory = 2048\n"
                               "[[source]]\nid = \"plain\"\ncatalog = \"live:loss\"\n");
    StepHistory h;
    h.configure(s);
    for (int step = 1; step <= 5; ++step) h.append_series("live:loss", step * 10, 1.0 / step);
    std::map<std::string, KeptSource> kept;
    for (const KeptSource& k : h.kept()) kept[k.id] = k;
    CHECK(kept["loss"].steps == 5);
    CHECK(kept["loss"].first == 10);
    CHECK(kept["loss"].last == 50);
    CHECK(kept["plain"].steps == 0);
    const auto at = h.at("loss", 35);
    REQUIRE(at);
    CHECK(at->first == 30);
    CHECK(at->second.rank() == 0);
    CHECK(at->second.element(0) == doctest::Approx(1.0 / 3));
}

// A step counter that restarts within one attachment (a new run on the same
// link, or a fork from an earlier step) starts a new epoch: the old run's
// steps after the new step go, so that a full ring keeps the new values, and
// a cursor held after the new step goes live.
TEST_CASE("a step counter that restarts starts a new epoch and keeps the new values") {
    const blueprint::Blueprint s = parse(std::string(kHead) +
                               "[[source]]\nid = \"act\"\ncatalog = \"live:act\"\nhistory = 3\n"
                               "[[source]]\nid = \"other\"\ncatalog = \"live:other\"\nhistory = 3\n");
    StepHistory h;
    h.configure(s);
    for (int step : {100, 101, 102, 103}) {
        h.append("live:act", step, filled({1}, float(step)));
        h.append("live:other", step, filled({1}, float(step)));
    }
    CHECK(h.kept_steps() == std::vector<std::int64_t>{101, 102, 103});
    CursorState held = h.cursor();
    held.live = false;
    held.step = 102;
    h.set_cursor(held);
    REQUIRE_FALSE(h.cursor().live);

    // The new run counts from 0: its values are kept, and the old steps go.
    for (int step : {0, 1}) h.append("live:act", step, filled({1}, float(step)));
    CHECK(h.kept_steps() == std::vector<std::int64_t>{0, 1});
    CHECK(h.at("act", 1)->second.element(0) == doctest::Approx(1));
    CHECK_FALSE(h.at("other", 103));
    CursorState c = h.cursor();
    CHECK(c.live);
    CHECK(c.latest == 1);
    CHECK(c.first == 0);
    CHECK(c.step == 1);
    // The other view of the new run continues in the same epoch.
    h.append("live:other", 1, filled({1}, 1));
    for (int step : {2, 3, 4, 5}) h.append("live:act", step, filled({1}, float(step)));
    CHECK(h.window("act", 0, 10).size() == 3);
    CHECK(h.window("act", 0, 10).front().first == 3);
    CHECK(h.at("other", 1).has_value());
    CHECK(h.cursor().latest == 5);
    // A step that repeats the newest is a later value of that step, not a restart.
    h.append("live:act", 5, filled({1}, 50));
    CHECK(h.kept_steps().size() == 4);
}

// A fork from step 30 of a run at step 50 keeps the shared steps up to 30 and
// a cursor held there, and drops the old run's steps after it.
TEST_CASE("a fork from an earlier step keeps the shared steps and a cursor held on them") {
    const blueprint::Blueprint s = parse(std::string(kHead) + "[[source]]\nid = \"act\"\ncatalog = \"live:act\"\nhistory = 8\n");
    StepHistory h;
    h.configure(s);
    for (int step : {10, 20, 30, 40, 50}) h.append("live:act", step, filled({1}, float(step)));
    CursorState held = h.cursor();
    held.live = false;
    held.step = 20;
    h.set_cursor(held);
    h.append("live:act", 30, filled({1}, 300));
    CHECK(h.kept_steps() == std::vector<std::int64_t>{10, 20, 30});
    CHECK(h.at("act", 35)->second.element(0) == doctest::Approx(300));
    CHECK_FALSE(h.cursor().live);
    CHECK(h.cursor().step == 20);
    CHECK(h.cursor().latest == 30);
    h.append("live:act", 31, filled({1}, 31));
    CHECK(h.kept_steps() == std::vector<std::int64_t>{10, 20, 30, 31});
}

// The nearest kept step of a held cursor compares distances that do not fit a
// signed 64-bit value: the step 100 between the stamps -2^63 + 10 and
// 2^63 - 10 is nearer the upper one.
TEST_CASE("the nearest kept step is exact for stamps far apart") {
    const blueprint::Blueprint s = parse(std::string(kHead) + "[[source]]\nid = \"act\"\ncatalog = \"live:act\"\nhistory = 3\n");
    StepHistory h;
    h.configure(s);
    const std::int64_t low = std::numeric_limits<std::int64_t>::min() + 10;
    const std::int64_t high = std::numeric_limits<std::int64_t>::max() - 10;
    h.append("live:act", low, filled({1}, 1));
    h.append("live:act", high, filled({1}, 2));
    CursorState want = h.cursor();
    want.live = false;
    want.step = 100;
    CHECK(h.set_cursor(want).step == high);
    want.step = -100;
    CHECK(h.set_cursor(want).step == low);
}


TEST_CASE("resource history leaves 256 MiB for sources at the full piece budget floor") {
    CHECK(kHistoryBudgetFloorBytes == std::uint64_t(768) << 20);
    CHECK(kHistoryBudgetBytes == kHistoryBudgetFloorBytes);
    CHECK(kHistoryResourceBytes == std::uint64_t(512) << 20);
    CHECK(kHistoryBudgetFloorBytes - kHistoryResourceBytes == std::uint64_t(256) << 20);
    CHECK(kHistorySourceBytes == std::uint64_t(128) << 20);
}

TEST_CASE("history budget scales with RAM without a ceiling and honors CALIPER_HISTORY_BUDGET") {
    constexpr std::uint64_t kGiB = std::uint64_t(1) << 30;
    {
        ScopedEnv clear_override(caliper_env::kHistoryBudget, nullptr);
        CHECK(history_budget_bytes(0) == kHistoryBudgetFloorBytes);
        CHECK(history_budget_bytes(8 * kGiB) == kHistoryBudgetFloorBytes);
        const std::uint64_t ram64 = 64 * kGiB;
        const std::uint64_t ram256 = 256 * kGiB;
        CHECK(history_budget_bytes(ram64) == static_cast<std::uint64_t>(static_cast<double>(ram64) * 0.02));
        CHECK(history_budget_bytes(ram256) == static_cast<std::uint64_t>(static_cast<double>(ram256) * 0.02));
        CHECK(history_budget_bytes(ram256) > history_budget_bytes(ram64));
    }
    {
        ScopedEnv set_override(caliper_env::kHistoryBudget, "2GiB");
        CHECK(history_budget_bytes() == std::uint64_t(2) << 30);
        StepHistory h;
        CHECK(h.budget_bytes() == std::uint64_t(2) << 30);
    }
    {
        ScopedEnv bad_override(caliper_env::kHistoryBudget, "not-a-size");
        CHECK(history_budget_bytes(0) == kHistoryBudgetFloorBytes);
    }
}

TEST_CASE("shrink_for_pressure drops older steps while keeping the latest and held cursor step") {
    const blueprint::Blueprint s = parse(std::string(kHead) +
                               "[[source]]\nid = \"act\"\ncatalog = \"live:act\"\nhistory = 32\n");
    SUBCASE("live cursor keeps only the latest step") {
        StepHistory h;
        h.configure(s);
        for (int step = 1; step <= 12; ++step) h.append("live:act", step, filled({16}, float(step)));
        REQUIRE(h.kept().size() == 1);
        const std::uint64_t before_bytes = h.kept().front().bytes;
        REQUIRE(h.kept().front().steps == 12);

        h.shrink_for_pressure();
        const KeptSource after = h.kept().front();
        CHECK(after.steps == 1);
        CHECK(after.first == 12);
        CHECK(after.last == 12);
        CHECK(after.bytes < before_bytes);
        CHECK(h.cursor().live);
        CHECK(h.cursor().step == 12);
    }
    SUBCASE("held cursor keeps both the held step and the latest step") {
        StepHistory h;
        h.configure(s);
        for (int step = 1; step <= 12; ++step) h.append("live:act", step, filled({16}, float(step)));
        CursorState want = h.cursor();
        want.live = false;
        want.step = 5;
        h.set_cursor(want);
        REQUIRE(h.cursor().step == 5);

        h.shrink_for_pressure();
        CHECK(h.kept_steps() == std::vector<std::int64_t>{5, 12});
        CHECK_FALSE(h.cursor().live);
        CHECK(h.cursor().step == 5);
        REQUIRE(h.at("act", 5));
        CHECK(h.at("act", 5)->second.element(0) == doctest::Approx(5.0f));
        REQUIRE(h.at("act", 12));
        CHECK(h.at("act", 12)->second.element(0) == doctest::Approx(12.0f));
    }
}

TEST_CASE("the instrument cursor starts when every kept panel source can serve it after pressure") {
    const blueprint::Blueprint s = parse(std::string(kHead) + R"(
[[source]]
id = "probe"
catalog = "live:probe"
history = 8

[[source]]
id = "trajectory"
from = "probe"
transform = [{ op = "window", steps = 8 }]

[[source]]
id = "accuracy"
catalog = "live:accuracy"
history = 4096

[[source]]
id = "labels"
catalog = "live:labels"
history = 0

[[source]]
id = "reply"
catalog = "live:eval.reply"
history = 4

[[panel]]
id = "class_projection"
primitive = "ui"
bind = { logits = "probe", labels = "labels", trajectory = "trajectory" }

[[panel]]
id = "digit_inspector"
primitive = "ui"
bind = { logits = "probe", trajectory = "trajectory", accuracy = "accuracy", reply = "reply" }
)");
    StepHistory h;
    h.configure(s, "class_separation");
    h.append_view("live:labels", 0, filled({1}, 7));
    h.append_view("live:probe", 0, filled({1}, 0));
    h.append_series("live:accuracy", 0, 0);
    h.append_series("live:accuracy", 295, 0.9);
    h.append_view("live:probe", 296, filled({1}, 296));
    CHECK(h.cursor().first == 0);

    h.shrink_for_pressure();
    for (int step = 296; step < 400; ++step) h.append_series("live:accuracy", step, 0.9);
    h.append_view("live:probe", 400, filled({1}, 400));
    h.append_view("live:labels", 400, filled({1}, 7));
    h.append_view("live:eval.reply", 400, filled({1}, 1));

    REQUIRE(h.at("accuracy", 295));
    CHECK_FALSE(h.at("probe", 295));
    CHECK(h.cursor().first == 296);
    std::vector<std::int64_t> expected;
    for (int step = 296; step <= 400; ++step) expected.push_back(step);
    CHECK(h.kept_steps() == expected);
    CursorState wanted = h.cursor();
    wanted.live = false;
    wanted.step = 0;
    CHECK(h.set_cursor(wanted).step == 296);
    CHECK(h.step_cursor(-1).step == 296);
    const CursorState next = h.step_cursor(1);
    CHECK(next.step == 297);
    REQUIRE(h.at("probe", next.step));
    CHECK(h.at("probe", next.step)->first == 296);
    REQUIRE(h.window("probe", 0, next.step).size() == 1);
    CHECK(h.window("probe", 0, next.step).front().first == 296);
    CHECK(h.at("accuracy", next.step)->first == 297);

    blueprint::Blueprint independent = s;
    for (auto& panel : independent.panels) panel.bind.erase("trajectory");
    h.configure(independent, "class_separation");
    expected.insert(expected.begin(), 295);
    CHECK(h.kept_steps() == expected);
    CHECK(h.set_cursor(wanted).step == 295);
}

TEST_CASE("the UI history range follows the current window references and leaves independent plots alone") {
    const blueprint::Blueprint s = parse(std::string(kHead) + R"(
[[source]]
id = "probe"
catalog = "live:probe"

[[source]]
id = "other"
catalog = "live:other"

[[source]]
id = "first_window"
from = "probe"
transform = [{ op = "window", start = { state = "start" }, stop = { state = "stop" } }]

[[source]]
id = "other_window"
from = "other"
transform = [{ op = "window", start = { state = "start" }, stop = { state = "stop" } }]

[[source]]
id = "relative_window"
from = "probe"
transform = [{ op = "window", start = { state = "cursor" } }]

[[source]]
id = "not_published"
catalog = "live:not_published"
history = 8

[[source]]
id = "accuracy"
catalog = "live:accuracy"
history = 32

[[state]]
id = "probe_choice"
type = "text"
default = "first_window"
choices = ["first_window", "other_window"]

[[state]]
id = "start"
type = "integer"
default = 12

[[state]]
id = "stop"
type = "integer"
default = 100

[[panel]]
id = "projection"
primitive = "ui"
bind = { trajectory = { state = "probe_choice" } }

[[panel]]
id = "inspector"
primitive = "ui"
bind = { accuracy = "accuracy", relative = "relative_window" }

[[panel]]
id = "independent"
primitive = "heatmap"
bind = { values = "not_published" }

[[panel]]
id = "independent_ui"
primitive = "ui"
bind = { values = "not_published" }
)");
    ValueStore values;
    values.reset(s);
    StepHistory h;
    h.configure(s, "class", &values);
    h.append_series("live:accuracy", 0, 0.2);
    for (int step : {10, 30, 90}) h.append_view("live:probe", step, filled({1}, float(step)));
    for (int step : {50, 70, 80}) h.append_view("live:other", step, filled({1}, float(step)));
    CHECK(h.kept_steps() == std::vector<std::int64_t>{30, 50, 70, 80, 90});

    CursorState wanted = h.cursor();
    wanted.live = false;
    wanted.step = 30;
    CHECK(h.set_cursor(wanted).step == 30);
    REQUIRE(values.set_state("start", 55, "test", CommandOrigin::ui, nullptr).ok());
    CHECK(h.cursor().step == 90);
    CHECK(h.kept_steps() == std::vector<std::int64_t>{90});
    const auto snapshot = h.clone();

    REQUIRE(values.set_state("stop", 80, "test", CommandOrigin::ui, nullptr).ok());
    CHECK(h.kept_steps().empty());
    REQUIRE(values.set_state("probe_choice", "other_window", "test", CommandOrigin::ui, nullptr).ok());
    CHECK(h.kept_steps() == std::vector<std::int64_t>{70, 80, 90});
    CHECK(h.set_cursor(wanted).step == 70);
    REQUIRE(h.window("other", 55, 70).size() == 1);
    CHECK(h.window("other", 55, 70).front().first == 70);
    CHECK(snapshot->kept_steps() == std::vector<std::int64_t>{90});
}

TEST_CASE("the transport speed of the blueprint holds when the run changes, and a speed the person set stays with its run") {
    const blueprint::Blueprint s = parse(std::string(kHead) + "[[source]]\nid = \"act\"\ncatalog = \"live:act\"\nhistory = 3\n"
                                                    "[[control]]\nid = \"t\"\nkind = \"transport\"\nbind = \"cursor\"\n"
                                                    "options = { speed = 2 }\n");
    StepHistory h;
    h.configure(s);
    h.select_run("first");
    CHECK(h.cursor().speed == doctest::Approx(2));
    CursorState want = h.cursor();
    want.speed = 5;
    h.set_cursor(want);
    CHECK(h.cursor().speed == doctest::Approx(5));
    h.select_run("second");
    CHECK(h.cursor().speed == doctest::Approx(2));
    h.select_run("first");
    CHECK(h.cursor().speed == doctest::Approx(5));
}

TEST_CASE("a stamped series keeps each value of its content at its own step") {
    const blueprint::Blueprint s = parse(std::string(kHead) +
                               "[[source]]\nid = \"loss\"\ncatalog = \"live:loss\"\nhistory = 65536\n"
                               "[[source]]\nid = \"plain\"\ncatalog = \"live:loss\"\n");
    StepHistory h;
    h.configure(s, "grand_tour");

    h.sync_series("live:loss", 4, {0, 1, 4, 9}, {10, 20, 50, 60}, 0, h.epoch());

    std::map<std::string, KeptSource> kept;
    for (const KeptSource& k : h.kept()) kept[k.id] = k;
    CHECK(kept["loss"].steps == 4);
    CHECK(kept["loss"].first == 0);
    CHECK(kept["loss"].last == 9);
    CHECK(kept["plain"].steps == 0);
    REQUIRE(h.at("loss", 0));
    CHECK(h.at("loss", 0)->second.element(0) == doctest::Approx(10));
    REQUIRE(h.at("loss", 1));
    CHECK(h.at("loss", 1)->second.element(0) == doctest::Approx(20));
    REQUIRE(h.at("loss", 4));
    CHECK(h.at("loss", 4)->second.element(0) == doctest::Approx(50));
    REQUIRE(h.at("loss", 9));
    CHECK(h.at("loss", 9)->second.element(0) == doctest::Approx(60));

    // A full 400-point batch is retained in both the source ring and the raw view ring.
    StepHistory h400;
    h400.retain_depths(requested_depths(s));
    h400.configure(s, "grand_tour");
    std::vector<float> vals400(400);
    std::vector<std::int64_t> steps400(400);
    for (int i = 0; i < 400; ++i) {
        vals400[i] = float(i) * 0.25f;
        steps400[i] = i;
    }
    h400.sync_series("live:loss", 4, steps400, vals400, 0, h400.epoch());
    CHECK(h400.window("loss", 0, 400).size() == 400);
    // Switching away and reopening rebuilds all 400 steps from the raw view ring.
    h400.configure(parse(kHead), "other");
    h400.configure(s, "grand_tour");
    const auto rebuilt = h400.window("loss", 0, 400);
    REQUIRE(rebuilt.size() == 400);
    CHECK(rebuilt.front().first == 0);
    CHECK(rebuilt.back().first == 399);
    CHECK(rebuilt.back().second.element(0) == doctest::Approx(399.0f * 0.25f));
}

namespace {

const char* kSeriesBlueprint = "[[source]]\nid = \"loss\"\ncatalog = \"live:loss\"\nhistory = 65536\n";

// One value for each stamp of a tail: ten times the step.
std::vector<float> values_for(const std::vector<std::int64_t>& tail) {
    std::vector<float> out;
    for (const std::int64_t step : tail) out.push_back(float(step) * 10);
    return out;
}

std::vector<std::int64_t> steps_of(const StepHistory& h, const std::string& source) {
    std::vector<std::int64_t> out;
    for (const auto& [step, value] : h.window(source, std::numeric_limits<std::int64_t>::min() + 1,
                                              std::numeric_limits<std::int64_t>::max()))
        out.push_back(step);
    return out;
}

}  // namespace

TEST_CASE("a source bound after the series arrived receives every step at the next sync") {
    // No instrument is open and the project asks for nothing: the raw ring keeps 64 steps.
    StepHistory h;
    std::vector<std::int64_t> steps(400);
    std::vector<float> values(400);
    for (int i = 0; i < 400; ++i) {
        steps[i] = i;
        values[i] = float(i);
    }
    h.sync_series("live:loss", 4, steps, values, 0, h.epoch());
    CHECK(steps_of(h, "live:loss").size() == 64);

    // The instrument opens. A sync that reports no change fills its ring from step 0.
    h.configure(parse(std::string(kHead) + kSeriesBlueprint), "late");
    h.sync_series("live:loss", 4, steps, values, steps.size(), h.epoch());
    const auto kept = h.window("loss", 0, 399);
    REQUIRE(kept.size() == 400);
    CHECK(kept.front().first == 0);
    CHECK(kept.front().second.element(0) == 0);
    CHECK(kept.back().second.element(0) == 399);

    // A live value then costs only its own entry.
    steps.push_back(400);
    values.push_back(400);
    h.sync_series("live:loss", 4, steps, values, 400, h.epoch());
    CHECK(h.window("loss", 0, 400).size() == 401);
}

TEST_CASE("an appended series value below the newest step of the series starts a new epoch for every source") {
    StepHistory h;
    h.configure(parse(std::string(kHead) + kSeriesBlueprint +
                      "[[source]]\nid = \"other\"\ncatalog = \"live:other\"\nhistory = 64\n"),
                "rewound");
    CHECK(h.series_events("live:other", 4, {}, {0, 9}, values_for({0, 9}), h.epoch()).restarts.empty());
    h.sync_series("live:other", 4, {0, 9}, {1, 2}, 0, h.epoch());
    CHECK(h.series_events("live:loss", 4, {}, {0, 5}, values_for({0, 5}), h.epoch()).restarts.empty());
    h.sync_series("live:loss", 4, {0, 5}, {10, 15}, 0, h.epoch());
    const SeriesEvents events = h.series_events("live:loss", 4, {}, {7, 1, 2}, values_for({7, 1, 2}), h.epoch());
    CHECK(events.restarts == std::vector<std::size_t>{1});
    CHECK(events.epoch == h.epoch());
    h.sync_series("live:loss", 4, {1, 2}, {31, 32}, 0, events.epoch);
    CHECK(steps_of(h, "loss") == std::vector<std::int64_t>{0, 1, 2});
    CHECK(steps_of(h, "other") == std::vector<std::int64_t>{0});
    // The epoch lowered the newest step of every series: step 2 of the other series is no restart.
    CHECK(h.series_events("live:other", 4, {}, {2}, values_for({2}), h.epoch()).restarts.empty());
}

TEST_CASE("the corrections of a series replace and erase kept steps without a new epoch") {
    StepHistory h;
    h.configure(parse(std::string(kHead) + kSeriesBlueprint), "events");
    h.series_events("live:loss", 4, {}, {0, 1, 4}, values_for({0, 1, 4}), h.epoch());
    h.sync_series("live:loss", 4, {0, 1, 4}, {10, 11, 14}, 0, h.epoch());
    // The value at step 4 moves to step 2: step 4 goes, and the next value at step 3 is no restart.
    SeriesCorrections moved;
    moved.values = {{4, std::nullopt}, {2, 14.0f}};
    moved.previous_last = 4;
    moved.last = 2;
    CHECK(h.series_events("live:loss", 4, moved, {3}, values_for({3}), h.epoch()).restarts.empty());
    CHECK(steps_of(h, "loss") == std::vector<std::int64_t>{0, 1, 2, 3});
    CHECK(h.at("loss", 2)->second.element(0) == 14);
}

TEST_CASE("a content that begins later keeps the steps that the rings hold") {
    StepHistory h;
    h.configure(parse(std::string(kHead) + kSeriesBlueprint), "attached_again");
    h.sync_series("live:loss", 4, {0, 1, 2, 3, 4, 5}, {0, 1, 2, 3, 4, 5}, 0, h.epoch());
    // Another attachment holds only the steps from 3 on, without step 4. The call erases nothing:
    // only a correction or a new epoch takes a kept step away.
    h.sync_series("live:loss", 4, {3, 5, 6}, {30, 50, 60}, 0, h.epoch());
    CHECK(steps_of(h, "loss") == std::vector<std::int64_t>{0, 1, 2, 3, 4, 5, 6});
    CHECK(h.at("loss", 3)->second.element(0) == 30);
}

TEST_CASE("memory pressure suspends the refill of a series and the normal level resumes it") {
    StepHistory h;
    h.configure(parse(std::string(kHead) + kSeriesBlueprint), "pressed");
    std::vector<std::int64_t> steps{0, 1, 2, 3};
    std::vector<float> values{0, 1, 2, 3};
    CHECK_FALSE(h.sync_series("live:loss", 4, steps, values, 0, h.epoch()).suspended);
    h.shrink_for_pressure();
    CHECK(steps_of(h, "loss") == std::vector<std::int64_t>{3});
    // Under pressure the values that arrive are kept, and the dropped steps stay dropped.
    steps.push_back(4);
    values.push_back(4);
    CHECK(h.sync_series("live:loss", 4, steps, values, 4, h.epoch()).suspended);
    CHECK(h.sync_series("live:loss", 4, steps, values, 5, h.epoch()).suspended);
    CHECK(steps_of(h, "loss") == std::vector<std::int64_t>{3, 4});
    h.resume_after_pressure();
    CHECK_FALSE(h.sync_series("live:loss", 4, steps, values, 5, h.epoch()).suspended);
    CHECK(steps_of(h, "loss") == std::vector<std::int64_t>{0, 1, 2, 3, 4});
}

TEST_CASE("a series that the budget cuts short names its first kept step") {
    // Each kept value is one f32. A budget of 64 bytes holds 8 steps in each of the two rings.
    StepHistory h(64);
    h.configure(parse(std::string(kHead) + kSeriesBlueprint), "short");
    std::vector<std::int64_t> steps(100);
    std::vector<float> values(100);
    for (int i = 0; i < 100; ++i) {
        steps[i] = i;
        values[i] = float(i);
    }
    const SeriesSync kept = h.sync_series("live:loss", 4, steps, values, 0, h.epoch());
    const auto ring = steps_of(h, "loss");
    REQUIRE_FALSE(ring.empty());
    CHECK(ring.size() < 100);
    CHECK(ring.back() == 99);
    REQUIRE(kept.budget_first);
    CHECK(*kept.budget_first == std::max(ring.front(), steps_of(h, "live:loss").front()));
    // The same content again changes nothing and reports the same.
    CHECK(h.sync_series("live:loss", 4, steps, values, 100, h.epoch()).budget_first == kept.budget_first);
    CHECK(steps_of(h, "loss") == ring);
}

TEST_CASE("a content made before another source began a new epoch is not written") {
    StepHistory h;
    h.configure(parse(std::string(kHead) + kSeriesBlueprint +
                      "[[source]]\nid = \"other\"\ncatalog = \"live:other\"\nhistory = 64\n"),
                "stale");
    h.sync_series("live:loss", 4, {0, 5, 9}, {0, 5, 9}, 0, h.epoch());
    const std::uint64_t seen = h.epoch();
    // A snapshot of another view goes back to step 2 between the look and the write.
    h.append("live:other", 7, filled({1}, 7));
    h.append("live:other", 2, filled({1}, 2));
    REQUIRE(h.epoch() != seen);
    CHECK(steps_of(h, "loss") == std::vector<std::int64_t>{0});
    const SeriesSync kept = h.sync_series("live:loss", 4, {0, 5, 9}, {0, 5, 9}, 3, seen);
    CHECK(kept.skipped);
    CHECK(steps_of(h, "loss") == std::vector<std::int64_t>{0});
}

TEST_CASE("the events of a series report an epoch that began after the caller's look") {
    StepHistory h;
    h.configure(parse(std::string(kHead) + kSeriesBlueprint +
                      "[[source]]\nid = \"other\"\ncatalog = \"live:other\"\nhistory = 64\n"),
                "foreign");
    CHECK_FALSE(h.series_events("live:loss", 4, {}, {0, 1}, values_for({0, 1}), h.epoch()).foreign);
    const std::uint64_t seen = h.epoch();
    h.append("live:other", 7, filled({1}, 7));
    h.append("live:other", 2, filled({1}, 2));
    const SeriesEvents events = h.series_events("live:loss", 4, {}, {2, 3}, values_for({2, 3}), seen);
    CHECK(events.foreign);
    CHECK(events.restarts.empty());
    CHECK(events.epoch == h.epoch());
}

// The receive thread can begin a new epoch (a snapshot of another view that goes back) at any
// point of the frame thread's update of a series. In each order the result is the result of
// one call that appends the values, with the epoch before the call or after it.
TEST_CASE("an epoch of another view at any point of a series update keeps the appended values") {
    const std::string blueprint = std::string(kHead) + kSeriesBlueprint +
                                  "[[source]]\nid = \"other\"\ncatalog = \"live:other\"\nhistory = 64\n";
    const std::vector<std::int64_t> content{98, 99, 100, 101, 102};
    const std::vector<float> values{980, 990, 1000, 1010, 1020};
    // A fork above every step of the series erases nothing of it. A fork at step 99 erases the
    // steps after it: the appended values stay only when the fork came before them.
    for (const std::int64_t fork_step : {std::int64_t(150), std::int64_t(99)}) {
        for (const int when : {0, 1, 2}) {
            CAPTURE(fork_step);
            CAPTURE(when);
            StepHistory h;
            h.configure(parse(blueprint), "race");
            h.append("live:other", 200, filled({1}, 200));
            h.series_events("live:loss", 4, {}, {98, 99, 100}, {980, 990, 1000}, h.epoch());
            h.sync_series("live:loss", 4, {98, 99, 100}, {980, 990, 1000}, 0, h.epoch());
            const auto fork = [&] { h.append("live:other", fork_step, filled({1}, float(fork_step))); };
            const std::uint64_t looked = h.epoch();
            if (when == 0) fork();   // before the events of the update
            const SeriesEvents events = h.series_events("live:loss", 4, {}, {101, 102}, {1010, 1020}, looked);
            CHECK(events.foreign == (when == 0));
            CHECK(events.restarts.empty());
            if (when == 1) fork();   // between the events and the refill
            // The catalog's content after the events: the appended values alone when the fork
            // came first, as its track then drops what it saw before.
            const SeriesSync kept = when == 0 ? h.sync_series("live:loss", 4, {101, 102}, {1010, 1020}, 2, events.epoch)
                                              : h.sync_series("live:loss", 4, content, values, 5, events.epoch);
            CHECK(kept.skipped == (when == 1));
            if (when == 2) fork();   // after the update
            if (fork_step == 150) {
                CHECK(steps_of(h, "loss") == content);
                CHECK(h.at("loss", 102)->second.element(0) == 1020);
                CHECK(h.cursor().latest == 150);
            } else if (when == 0) {
                CHECK(steps_of(h, "loss") == std::vector<std::int64_t>{98, 99, 101, 102});
                CHECK(h.cursor().latest == 102);
            } else {
                CHECK(steps_of(h, "loss") == std::vector<std::int64_t>{98, 99});
                CHECK(h.cursor().latest == 99);
            }
        }
    }
}

TEST_CASE("a complete archive shares its exact byte budget with a late direct window") {
    const auto source = parse(std::string(kHead) + "[[source]]\nid = \"act\"\ncatalog = \"live:act\"\nhistory = 3\n");
    auto a = filled({2, 10}, 1), b = filled({2, 10}, 2);
    StepHistory h(a.nbytes() + b.nbytes());
    REQUIRE(h.reserve_frames("live:act", h.budget_bytes()));
    CHECK_FALSE(h.reserve_frames("live:act", h.budget_bytes() + 1));
    h.refill_view("live:act", 1, {{0, a}, {4, b}}, 0);
    h.configure(source);
    const auto window = h.window("act", 0, 4);
    REQUIRE(window.size() == 2);
    CHECK(window.front().second.data() == a.data());
    CHECK(window.back().second.data() == b.data());
    CHECK(h.retained_bytes() == h.budget_bytes());
    h.shrink_for_pressure();
    CHECK(h.window("act", 0, 4).size() == 1);
    h.resume_after_pressure();
    CHECK(h.window("act", 0, 4).size() == 2);
    h.configure(parse(std::string(kHead) + "[[source]]\nid = \"act\"\ncatalog = \"live:act\"\nhistory = 1\n"));
    CHECK(h.window("act", 0, 4).size() == 1);
    h.configure(source);
    CHECK(h.window("act", 0, 4).size() == 2);
    h.forget_view("live:act");
    CHECK(h.window("act", 0, 4).empty());
    CHECK(h.retained_bytes() == 0);
}

TEST_CASE("backfill after a live snapshot does not restart the run") {
    StepHistory h;
    h.append_view("live:act", 8, filled({2, 10}, 8));
    h.append_view("live:other", 9, filled({1}, 9));
    const auto epoch = h.epoch();
    h.refill_view("live:act", 1, {{0, filled({2, 10}, 0)}, {4, filled({2, 10}, 4)}}, 0);
    CHECK(h.window("live:act", 0, 8).size() == 3);
    CHECK(h.window("live:other", 9, 9).size() == 1);
    CHECK(h.epoch() == epoch);
    h.append_view("live:act", 2, filled({2, 10}, 2));
    CHECK(h.epoch() != epoch);
    CHECK(h.window("live:act", 4, 8).empty());
}
