// The tests of the live catalog's steps (design/instrument-interface.md,
// Step History): the step of each view's newest snapshot, from its stamp or
// the run's step at arrival, and the history that each kept snapshot feeds.
#include <doctest/doctest.h>

#include "catalog_providers/live_catalog.h"
#include "live/live_source.h"
#include "net/hub.h"

#include <caliper/live_views.h>
#include <caliper_builder/loaders/store.h>
#include <caliper_builder/session/events.h>
#include <caliper_builder/session/history.h>
#include <caliper_builder/session/resolve.h>
#include <caliper_builder/blueprint/format.h>
#include <caliper_builder/source_gate.h>

#include <algorithm>
#include <atomic>
#include <filesystem>
#include <map>
#include <random>
#include <optional>
#include <string>
#include <thread>
#include <vector>

using namespace caliper_host;
using namespace caliper_builder;

namespace {

struct Recorder : EventSink {
    std::vector<Event> events;
    std::uint64_t push(Event e) override {
        events.push_back(std::move(e));
        return events.size();
    }
};

LiveCatalog::ViewFrame frame(const std::string& name, std::uint64_t updates, const std::vector<float>& values,
                             std::optional<std::int64_t> step) {
    LiveCatalog::ViewFrame f;
    f.name = name;
    f.kind = CALIPER_LIVE_KIND_HEATMAP;
    f.updates = updates;
    f.has_payload = true;
    f.dtype = DType::f32;
    f.shape = {static_cast<std::int64_t>(values.size())};
    f.data = reinterpret_cast<const std::uint8_t*>(values.data());
    f.payload_bytes = values.size() * 4;
    f.step = step;
    return f;
}

LiveCatalog::ViewFrame stamped_series(const std::string& name, std::uint64_t updates,
                                      const std::vector<float>& values, std::vector<std::int64_t> steps) {
    auto f = frame(name, updates, values, steps.back());
    f.kind = CALIPER_LIVE_KIND_SERIES;
    f.series_total = values.size();
    f.series_steps = std::move(steps);
    return f;
}

struct Fixture {
    StepHistory history;
    Recorder events;
    std::optional<std::int64_t> run_step;
    bool finished = false;
    std::shared_ptr<LiveCatalog> catalog;
    std::uint64_t clock = 1;
    Fixture(const std::string& depth = "") {
        blueprint::ParseResult r = blueprint::parse_toml("caliper_blueprint = 4\n[[source]]\nid = \"act\"\n"
                                               "catalog = \"live:act\"\n" + depth);
        REQUIRE(r.ok());
        history.configure(r.blueprint);
        LiveCatalog::Options o;
        o.history = &history;
        o.events = &events;
        o.run_step = [this] { return run_step; };
        o.run_held = [this] { return finished; };
        o.clock = [this] { return clock; };
        catalog = std::make_shared<LiveCatalog>(o);
    }
};

}  // namespace

TEST_CASE("the live catalog keeps the step of each view's newest snapshot") {
    Fixture f;
    const std::vector<float> a{1, 2}, b{3, 4};
    CHECK_FALSE(f.catalog->step("live:act"));
    f.catalog->apply(true, "s1", {frame("act", 1, a, 5), frame("other", 1, b, 5)});
    CHECK(f.catalog->step("live:act") == 5);
    CHECK(f.catalog->step("act") == 5);
    // Without a stamp, the run's step when the snapshot arrived.
    f.run_step = 9;
    f.catalog->apply(true, "s1", {frame("act", 2, b, std::nullopt), frame("other", 1, b, 5)});
    CHECK(f.catalog->step("live:act") == 9);
    // Without either, no step and nothing kept.
    f.run_step.reset();
    f.catalog->apply(true, "s1", {frame("act", 3, a, std::nullopt), frame("other", 1, b, 5)});
    CHECK_FALSE(f.catalog->step("live:act"));
    CHECK(f.history.kept_steps() == std::vector<std::int64_t>{5, 9});
    const auto kept = f.history.at("act", 9);
    REQUIRE(kept);
    CHECK(kept->second.element(0) == doctest::Approx(3));
}

TEST_CASE("each snapshot of a kept view is copied, also while no reader wants it") {
    Fixture f;
    const std::vector<float> v{1};
    for (std::uint64_t u = 1; u <= 5; ++u) {
        f.catalog->apply(true, "s1", {frame("act", u, v, std::int64_t(u) * 10)});
        f.clock += 1000;   // well inside the idle interval, which would skip an unwanted view
    }
    CHECK(f.history.kept_steps() == std::vector<std::int64_t>{10, 20, 30, 40, 50});
    CHECK(f.catalog->copies() == 5);
}

TEST_CASE("an unchanged live series refills a missing history step") {
    Fixture f("history = 2\n");
    const std::vector<float> values{1, 2};
    auto series = frame("act", 1, values, 1);
    series.kind = CALIPER_LIVE_KIND_SERIES;
    f.catalog->apply(true, "s1", {series});
    auto kept = f.history.at("act", 1);
    REQUIRE(kept);
    CHECK(kept->second.element(0) == 2);
    f.history.clear();
    CHECK(f.history.kept_steps().empty());
    f.catalog->apply(true, "s1", {series});
    kept = f.history.at("act", 1);
    REQUIRE(kept);
    CHECK(kept->second.element(0) == 2);
    f.history.clear();
    f.run_step = 2;
    f.finished = true;
    series.step.reset();
    f.catalog->apply(true, "s1", {series});
    kept = f.history.at("act", 2);
    REQUIRE(kept);
    CHECK(kept->second.element(0) == 2);
}

TEST_CASE("a finished run keeps the stamp of an unchanged series") {
    Fixture f("history = 2\n");
    const std::vector<float> values{1, 2};
    auto series = frame("act", 1, values, 350);
    series.kind = CALIPER_LIVE_KIND_SERIES;
    f.catalog->apply(true, "s1", {series});
    f.run_step = 400;
    f.finished = true;
    f.catalog->apply(true, "s1", {series});
    CHECK(f.catalog->step("live:act") == 350);
    const ServedData served = f.catalog->read("live:act", {});
    REQUIRE(served.error.ok());
    CHECK(served.step == 350);
    CHECK(f.history.kept_steps() == std::vector<std::int64_t>{350});
}

TEST_CASE("a held run does not re-stamp an older unstamped frame") {
    for (const std::uint32_t kind : {CALIPER_LIVE_KIND_SERIES, CALIPER_LIVE_KIND_HISTOGRAM}) {
        CAPTURE(kind);
        Fixture f("history = 2\n");
        const std::vector<float> values{1, 2};
        auto view = frame("act", 1, values, std::nullopt);
        view.kind = kind;
        f.run_step = 350;
        f.catalog->apply(true, "s1", {view});
        f.run_step = 400;
        f.finished = true;
        f.catalog->apply(true, "s1", {view});
        CHECK(f.catalog->step("live:act") == 350);
        const ServedData served = f.catalog->read("live:act", {});
        REQUIRE(served.error.ok());
        CHECK(served.step == 350);
        CHECK(f.history.kept_steps() == std::vector<std::int64_t>{350});
    }
}

TEST_CASE("a held series adds its aligned checkpoint without changing the copy stamp") {
    Fixture f("history = 2\n");
    const std::vector<float> values(161, 0.25f);
    auto series = frame("act", 1, values, 160);
    series.kind = CALIPER_LIVE_KIND_SERIES;
    f.catalog->apply(true, "s1", {series});
    f.run_step = 161;
    f.finished = true;
    f.catalog->apply(true, "s1", {series});
    CHECK(f.catalog->step("live:act") == 160);
    const ServedData served = f.catalog->read("live:act", {});
    REQUIRE(served.error.ok());
    CHECK(served.step == 160);
    CHECK(f.history.kept_steps() == std::vector<std::int64_t>{160, 161});
    const auto kept = f.history.at("act", 161);
    REQUIRE(kept);
    CHECK(kept->second.element(0) == doctest::Approx(0.25));
}

TEST_CASE("a delayed full series backfills the held step without re-stamping its copy") {
    Fixture f("history = 2\n");
    const std::vector<float> values(400, 0.75f);
    auto series = frame("act", 1, values, std::nullopt);
    series.kind = CALIPER_LIVE_KIND_SERIES;
    f.run_step = 325;
    f.catalog->apply(true, "s1", {series});
    f.run_step = 400;
    f.finished = true;
    f.catalog->apply(true, "s1", {series});
    CHECK(f.catalog->step("live:act") == 325);
    const ServedData served = f.catalog->read("live:act", {});
    REQUIRE(served.error.ok());
    CHECK(served.step == 325);
    const auto kept = f.history.at("act", 400);
    REQUIRE(kept);
    CHECK(kept->first == 400);
    CHECK(kept->second.element(0) == doctest::Approx(0.75));
}

TEST_CASE("series length does not backfill an unrelated producer-stamped step") {
    for (const std::int64_t stamp : {325, 401}) {
        CAPTURE(stamp);
        Fixture f("history = 2\n");
        const std::vector<float> values(400, 0.75f);
        auto series = frame("act", 1, values, stamp);
        series.kind = CALIPER_LIVE_KIND_SERIES;
        f.catalog->apply(true, "s1", {series});
        f.run_step = 400;
        f.finished = true;
        f.catalog->apply(true, "s1", {series});
        CHECK(f.history.window("act", 400, 400).empty());
    }
}

TEST_CASE("a new attachment clears the kept steps, and a held cursor that falls out says clamped") {
    Fixture f("history = 2\n");
    const std::vector<float> v{1};
    f.catalog->apply(true, "s1", {frame("act", 1, v, 1)});
    f.catalog->apply(true, "s1", {frame("act", 2, v, 2)});
    CursorState hold = f.history.cursor();
    hold.live = false;
    hold.step = 1;
    f.history.set_cursor(hold);
    f.catalog->apply(true, "s1", {frame("act", 3, v, 3)});
    CHECK(f.history.cursor().step == 2);
    REQUIRE(f.events.events.size() == 1);
    CHECK(f.events.events[0].kind == EventKind::cursor);
    CHECK(f.events.events[0].fields["change"] == "clamped");
    CHECK(f.events.events[0].fields["step"] == 2);
    // A live cursor's moves add no event.
    hold.live = true;
    f.history.set_cursor(hold);
    f.catalog->apply(true, "s1", {frame("act", 4, v, 4)});
    CHECK(f.events.events.size() == 1);

    f.catalog->apply(true, "s2", {frame("act", 1, v, 1)});
    CHECK(f.history.kept_steps() == std::vector<std::int64_t>{1});
    f.catalog->apply(false, "", {});
    CHECK(f.history.kept_steps().empty());
}

TEST_CASE("a view bound after capture receives all retained steps") {
    Fixture f;
    const std::vector<float> v{1, 2};
    for (int step = 1; step <= 51; ++step)
        f.catalog->apply(true, "capture", {frame("daam_words", step, v, step)});
    const auto parsed = blueprint::parse_toml(
        "caliper_blueprint = 4\n[[source]]\nid = 'words'\ncatalog = 'live:daam_words'\nhistory = 64\n");
    REQUIRE(parsed.ok());
    f.history.configure(parsed.blueprint);
    CHECK(f.history.window("words", 1, 51).size() == 51);
    f.history.configure({});
    f.history.configure(parsed.blueprint);
    CHECK(f.history.window("words", 1, 51).size() == 51);
    // The raw cache has the same depth bound before a reader opens.
    for (int step = 52; step <= 100; ++step)
        f.catalog->apply(true, "capture", {frame("daam_words", step, v, step)});
    CHECK(f.history.window("live:daam_words", 0, 100).size() == 64);
    CHECK(f.history.window("words", 0, 100).front().first == 37);
    // A different run with the same snapshot counter cannot reuse old data.
    f.catalog->apply(true, "next", {frame("daam_words", 100, v, 1)});
    CHECK(f.history.window("words", 0, 100).size() == 1);
    f.catalog->apply(false, "", {});
    CHECK(f.history.window("live:daam_words", 0, 100).empty());
}

TEST_CASE("unbound view history shares the total byte budget") {
    StepHistory history(64);
    LiveCatalog::Options options;
    options.history = &history;
    LiveCatalog catalog(options);
    const std::vector<float> values{1, 2, 3, 4};
    for (int step = 1; step <= 20; ++step)
        catalog.apply(true, "capture", {frame("a", step, values, step), frame("b", step, values, step)});
    auto bytes = [&] {
        std::uint64_t total = 0;
        for (const auto* id : {"live:a", "live:b", "bound"})
            for (const auto& item : history.window(id, 0, 20)) total += item.second.nbytes();
        return total;
    };
    CHECK(bytes() <= 64);
    const auto parsed = blueprint::parse_toml(
        "caliper_blueprint = 4\n[[source]]\nid = 'bound'\ncatalog = 'live:a'\nhistory = 64\n");
    REQUIRE(parsed.ok());
    history.configure(parsed.blueprint);
    CHECK(bytes() <= 64);
    CHECK_FALSE(history.window("bound", 0, 20).empty());
}

TEST_CASE("live catalog: another run serves no view of the old run") {
    StepHistory history(512);
    LiveCatalog::Options options;
    options.history = &history;
    LiveCatalog catalog(options);
    history.select_run("run-a");
    catalog.apply(true, "run-a-session", {frame("act", 1, {7}, 5)});
    const ServedData old_run = catalog.read("live:act", {});
    REQUIRE_MESSAGE(!old_run.error, old_run.error.message);
    CHECK(old_run.tensor.element(0) == 7);
    // A new run attaches (AppProviders::connect selects it) and has published nothing yet.
    history.select_run("run-b");
    catalog.apply(true, "run-b-session", {});
    const ServedData new_run = catalog.read("live:act", {});
    CHECK((new_run.error || !new_run.tensor.valid() || new_run.tensor.element(0) != 7));
    // A switch back to the first run (AppProviders::restore) serves that run's own view again.
    history.select_run("run-a");
    catalog.restore();
    const ServedData restored = catalog.read("live:act", {});
    REQUIRE_MESSAGE(!restored.error, restored.error.message);
    CHECK(restored.tensor.element(0) == 7);
    CHECK(restored.step == 5);
    // And a switch to the second run again serves no view of the first.
    history.select_run("run-b");
    catalog.restore();
    const ServedData second = catalog.read("live:act", {});
    CHECK((second.error || !second.tensor.valid() || second.tensor.element(0) != 7));
}

TEST_CASE("live catalog: capture survives Fine-Tune and Word Attribution reopens it") {
    StepHistory history(512);
    LiveCatalog::Options options;
    options.history = &history;
    LiveCatalog catalog(options);
    blueprint::Program program;
    program.id = "words";
    program.piece = blueprint::PieceRef{};
    program.piece->hash = "capture-pin";
    history.retain_programs({program});
    history.select_run("capture");
    for (int step = 1; step <= 3; ++step) {
        float values[] = {float(step), 2, 3, 4};
        caliper_live::Snapshot snapshot;
        snapshot.host_base = values;
        snapshot.kind = CALIPER_LIVE_KIND_HEATMAP;
        snapshot.dtype = CALIPER_DT_F32;
        snapshot.ndim = 2;
        snapshot.shape[0] = snapshot.shape[1] = 2;
        snapshot.step = step;
        snapshot.copied_bytes = sizeof values;
        caliper_live::PayloadMap map;
        map.axes = {{"word", 0, 1, 2, 2}, {"pixel", 0, 1, 2, 2}};
        snapshot.map = &map;
        catalog.retain_snapshot("attention", snapshot);
        ResourceVersion resource;
        resource.step = step;
        resource.count = 1;
        resource.stride = 4;
        resource.bytes = std::make_shared<const std::vector<uint8_t>>(4, uint8_t(step));
        history.append_resource("words", "maps", 64, {}, resource);
    }
    // A new run attaches after capture exits. Its step counter starts again.
    history.select_run("finetune");
    catalog.apply(true, "finetune-session", {frame("loss", 1, {42}, 0)});
    CHECK_FALSE(history.resource_at("words/maps", 1));
    // Word Attribution binds the captured view after Fine-Tune finishes.
    const auto words = blueprint::parse_toml(
        "caliper_blueprint = 4\n[[source]]\nid = 'attention'\ncatalog = 'live:attention'\nhistory = 64\n");
    REQUIRE(words.ok());
    history.configure(words.blueprint);
    history.select_run("capture");
    catalog.restore();
    CHECK(history.window("attention", 1, 3).size() == 3);
    for (int step = 1; step <= 3; ++step) {
        const auto value = history.at("attention", step);
        REQUIRE(value);
        CHECK(value->first == step);
        CHECK(value->second.element(0) == step);
        const auto resource = history.resource_at("words/maps", step);
        REQUIRE(resource);
        CHECK(resource->step == step);
        CHECK(resource->bytes->at(0) == step);
    }
    CHECK(catalog.step("live:attention") == 3);
    CHECK(catalog.dim_names("live:attention") == std::vector<std::string>{"word", "pixel"});
    CHECK(history.retained_bytes() <= history.budget_bytes());
    // Every subsequent run shares that budget, including inactive captures.
    for (int run = 0; run < 40; ++run) {
        history.select_run("run-" + std::to_string(run));
        for (int step = 1; step <= 20; ++step)
            catalog.apply(true, history.run(), {frame("attention", step, {1, 2, 3, 4}, step)});
        CHECK(history.retained_bytes() <= history.budget_bytes());
    }
    history.select_run("capture");
    CHECK(history.latest_views().empty());
    CHECK_FALSE(history.resource_at("words/maps", 1));
}

namespace {

// An instrument that binds the scores reply twice: without history, as the
// hallmark pieces do, and with a stated history of 64 steps.
const char* kEvalInstrument = R"(caliper_blueprint = 4

[[source]]
id = "accuracy"
catalog = "live:accuracy"

[[source]]
id = "eval_reply"
catalog = "live:eval.reply"

[[source]]
id = "eval_recorded"
catalog = "live:eval.reply"
history = 64

[[panel]]
id = "scores"
primitive = "ui"
bind = { accuracy = "accuracy", eval_reply = "eval_reply", eval_recorded = "eval_recorded" }
)";

// One run on the live link: its accuracy at each step and, after the piece
// asks, its newest scores reply (the tag, the model step and two scores).
struct EvalRun {
    LiveCatalog& catalog;
    std::string session;
    LivePublicationState state;
    std::uint64_t accuracy_updates = 0, reply_updates = 0;
    std::vector<float> accuracy{0};
    std::vector<float> reply;
    std::int64_t step = 0, reply_step = 0;

    void publish() {
        std::vector<LiveCatalog::ViewFrame> views{frame("accuracy", accuracy_updates, accuracy, step)};
        if (!reply.empty()) views.push_back(frame("eval.reply", reply_updates, reply, reply_step));
        catalog.apply(true, session, views, state);
    }
    void train(std::int64_t to) {
        step = to;
        accuracy = {float(to)};
        ++accuracy_updates;
        publish();
    }
    void answer(float tag) {
        reply = {tag, float(step), -0.1f, -2.3f};
        reply_step = step;
        ++reply_updates;
        publish();
    }
};

struct EvalPanel {
    const blueprint::Blueprint& blueprint;
    LoaderStore& store;
    DataSources& sources;
    const StepHistory& history;
    PanelData read() const {
        const CursorState c = history.cursor();
        const ChainContext chain{nullptr, &history, c.step, c.live};
        return resolve_panel(blueprint, "scores", store, {}, &sources, &chain);
    }
    // The tag of the reply that `slot` shows, or nothing when it shows none.
    std::optional<float> tag(const std::string& slot) const {
        const PanelData d = read();
        REQUIRE(d.error.ok());
        CHECK(caliper::source_gate(d.sources, history.cursor().step).complete());
        for (const SlotData& s : d.slots)
            if (s.slot == slot) return float(s.tensor.element(0));
        return std::nullopt;
    }
};

CursorState held_at(std::int64_t step) {
    CursorState c;
    c.live = false;
    c.step = step;
    return c;
}

}  // namespace

// An evaluation answers the present model (docs/development/ui-pieces.md,
// Scores Reply). Thus a source of it that states no history reads the newest
// reply of the open run at any cursor, during training, on pause and after
// the run finished, and a source that states history reads the reply kept at
// the cursor (docs/builder/time-cursor.md).
TEST_CASE("an evaluation source without history reads the newest reply of its run at a held cursor") {
    // A store in a new temporary folder of the test's own, which it removes at the end.
    std::filesystem::path root;
    for (unsigned n = std::random_device{}();; ++n) {
        root = std::filesystem::temp_directory_path() / ("caliper-eval-held-" + std::to_string(n));
        if (std::filesystem::create_directory(root)) break;
    }
    StoreOpen opened = LoaderStore::open(root.string());
    REQUIRE(opened.error.ok());
    const auto parsed = blueprint::parse_toml(kEvalInstrument);
    REQUIRE(parsed.ok());
    const blueprint::Blueprint& bp = parsed.blueprint;

    StepHistory history;
    bool held_run = false;
    LiveCatalog::Options options;
    options.history = &history;
    options.run_held = [&] { return held_run; };
    auto catalog = std::make_shared<LiveCatalog>(options);
    DataSources sources;
    sources.set(CatalogKind::live, catalog);
    history.select_run("run-a");
    history.configure(bp, "robustness");
    const EvalPanel panel{bp, *opened.store, sources, history};
    EvalRun run{*catalog, "run-a"};

    // Training: one reply at step 20, then the person holds the cursor there.
    run.train(10);
    run.train(20);
    run.answer(1);
    run.train(30);
    REQUIRE(history.set_cursor(held_at(20)).step == 20);
    // The run goes on, and the piece asks again while the cursor is held.
    run.train(40);
    run.train(48);
    run.answer(2);
    CHECK(panel.tag("eval_reply") == 2.0f);
    CHECK(panel.tag("eval_recorded") == 1.0f);
    CHECK(panel.tag("accuracy") == 20.0f);

    // The cursor moves while a request is in flight; the reply comes after.
    REQUIRE(history.set_cursor(held_at(30)).step == 30);
    run.train(50);
    run.answer(3);
    CHECK(panel.tag("eval_reply") == 3.0f);
    CHECK(panel.tag("eval_recorded") == 1.0f);
    CHECK(panel.tag("accuracy") == 30.0f);

    // On pause the run answers at once, at the step it holds.
    held_run = true;
    run.answer(4);
    CHECK(panel.tag("eval_reply") == 4.0f);
    CHECK(panel.tag("eval_recorded") == 1.0f);

    // After the run finished, its views keep their last copies.
    held_run = false;
    run.train(60);
    held_run = true;
    run.answer(5);
    run.state.ended = true;
    catalog->apply(true, run.session, {}, run.state);
    CHECK_FALSE(history.cursor().live);
    CHECK(history.cursor().step == 30);
    CHECK(panel.tag("eval_reply") == 5.0f);
    CHECK(panel.tag("eval_recorded") == 1.0f);
    // The view keeps only its newest reply; the source that states history keeps them by step.
    CHECK(history.window("live:eval.reply", 0, 1000).size() == 1);
    CHECK(history.window("eval_recorded", 0, 1000).size() == 4);

    // Another instrument opens and this one opens again: the source without
    // history still reads the newest reply, and the stated history comes back.
    const auto other = blueprint::parse_toml("caliper_blueprint = 4\n[[source]]\nid = 'accuracy'\ncatalog = 'live:accuracy'\n");
    REQUIRE(other.ok());
    history.configure(other.blueprint, "grand_tour");
    history.configure(bp, "robustness");
    REQUIRE(history.set_cursor(held_at(30)).step == 30);
    CHECK(panel.tag("eval_reply") == 5.0f);
    CHECK(panel.tag("eval_recorded") == 1.0f);

    // Another run: no reply of run-a is served, at a held cursor either.
    history.select_run("run-b");
    EvalRun next{*catalog, "run-b"};
    next.train(5);
    next.train(6);
    REQUIRE(history.set_cursor(held_at(5)).step == 5);
    CHECK_FALSE(panel.tag("eval_reply").has_value());
    CHECK_FALSE(panel.tag("eval_recorded").has_value());
    next.answer(7);
    CHECK(panel.tag("eval_reply") == 7.0f);
    // An instrument switch sets the depth of each raw ring again (rule G3), and
    // the view of the evaluation still keeps only its newest reply.
    history.configure(other.blueprint, "grand_tour");
    history.configure(bp, "robustness");
    next.train(8);
    next.answer(8);
    next.train(9);
    next.answer(9);
    CHECK(history.window("live:eval.reply", 0, 1000).size() == 1);

    // Back to run-a, which the app restores from its kept views: its own
    // newest reply, not the one of run-b.
    history.select_run("run-a");
    catalog->restore();
    CHECK(history.cursor().step == 30);
    CHECK(panel.tag("eval_reply") == 5.0f);
    CHECK(panel.tag("eval_recorded") == 1.0f);
    std::filesystem::remove_all(root);
}

TEST_CASE("a series with per-value step stamps keeps each value at its own step across coalesced arrivals") {
    Fixture f("history = 2048\n");
    f.run_step = 100;   // one reported step across both updates

    const std::vector<float> v1{1, 2, 3, 4, 5};
    auto s1 = frame("act", 1, v1, 4);
    s1.kind = CALIPER_LIVE_KIND_SERIES;
    s1.series_total = 5;
    s1.series_steps = {0, 1, 2, 3, 4};
    f.catalog->apply(true, "s1", {s1});

    const std::vector<float> v2{1, 2, 3, 4, 5, 6, 7, 8, 9, 10};
    auto s2 = frame("act", 2, v2, 9);
    s2.kind = CALIPER_LIVE_KIND_SERIES;
    s2.series_total = 10;
    s2.series_steps = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9};
    f.catalog->apply(true, "s1", {s2});

    const auto kept = f.history.window("act", 0, 100);
    REQUIRE(kept.size() == 10);
    for (int i = 0; i < 10; ++i) {
        CHECK(kept[i].first == i);
        CHECK(kept[i].second.element(0) == doctest::Approx(float(i + 1)));
    }
    CHECK(f.catalog->step("live:act") == 9);

    // When the run finishes at step 10 (after optimizer.step()), the stamped series stays at 0..9.
    f.run_step = 10;
    f.finished = true;
    f.catalog->apply(true, "s1", {s2});
    CHECK(f.history.window("act", 0, 100).size() == 10);
    CHECK(f.history.window("act", 10, 10).empty());

    // Two values stamped at the same step keep the last value.
    const std::vector<float> v3{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 110, 120};
    auto s3 = frame("act", 3, v3, 9);
    s3.kind = CALIPER_LIVE_KIND_SERIES;
    s3.series_total = 12;
    s3.series_steps = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9};
    f.catalog->apply(true, "s1", {s3});
    REQUIRE(f.history.at("act", 9));
    CHECK(f.history.at("act", 9)->second.element(0) == doctest::Approx(120.0f));
}

TEST_CASE("overlapping stamped series correct earlier values without rewinding other history") {
    Fixture f("history = 64\n[[source]]\nid = 'quiet'\ncatalog = 'live:quiet'\nhistory = 64\n");
    const std::vector<float> initial{10, 12, 22, 15}, quiet_values{1, 2};
    const auto quiet = stamped_series("quiet", 1, quiet_values, {0, 6});
    f.catalog->apply(true, "s1", {stamped_series("act", 1, initial, {0, 2, 2, 5}), quiet});

    const std::vector<float> corrected{10, 12, 33, 15};
    f.catalog->apply(true, "s1", {stamped_series("act", 2, corrected, {0, 2, 3, 5}), quiet});
    const auto same_total = f.history.window("act", 0, 6);
    REQUIRE(same_total.size() == 4);
    CHECK(same_total[1].first == 2);
    CHECK(same_total[1].second.element(0) == 12);
    CHECK(same_total[2].first == 3);
    CHECK(same_total[2].second.element(0) == 33);

    const std::vector<float> appended{10, 12, 44, 15, 16};
    f.catalog->apply(true, "s1", {stamped_series("act", 3, appended, {0, 2, 4, 5, 6}), quiet});
    CHECK(f.history.window("act", 3, 3).empty());
    for (const auto& id : {"act", "live:act"}) {
        const auto history = f.history.window(id, 4, 6);
        REQUIRE(history.size() == 3);
        CHECK(history[0].second.element(0) == 44);
        CHECK(history[1].second.element(0) == 15);
        CHECK(history[2].second.element(0) == 16);
    }
    CHECK(f.history.window("quiet", 6, 6).size() == 1);
}

TEST_CASE("an unchanged stamped series does not refill history after a run rewind") {
    Fixture f("history = 64\n[[source]]\nid = 'quiet'\ncatalog = 'live:quiet'\nhistory = 64\n");
    const std::vector<float> initial{10, 15}, quiet_values{1, 2};
    const auto quiet = stamped_series("quiet", 1, quiet_values, {0, 8});
    f.catalog->apply(true, "s1", {stamped_series("act", 1, initial, {0, 5}), quiet});
    CHECK(f.history.window("quiet", 8, 8).size() == 1);

    const std::vector<float> reset_values{10, 15, 31};
    const auto reset = stamped_series("act", 2, reset_values, {0, 5, 1});
    f.catalog->apply(true, "s1", {reset, quiet});
    f.catalog->apply(true, "s1", {reset, quiet});
    CHECK(f.history.window("quiet", 8, 8).empty());
    CHECK(f.history.window("live:quiet", 8, 8).empty());
    CHECK(f.history.window("act", 5, 5).empty());
    const auto current = f.history.window("act", 1, 1);
    REQUIRE(current.size() == 1);
    CHECK(current.front().second.element(0) == 31);
}

TEST_CASE("an append after a correction to the final series stamp does not rewind the run") {
    Fixture f("history = 64\n[[source]]\nid = 'quiet'\ncatalog = 'live:quiet'\nhistory = 64\n");
    const std::vector<float> initial{10, 11, 12}, quiet_values{1, 2};
    const auto quiet = stamped_series("quiet", 1, quiet_values, {0, 6});
    f.catalog->apply(true, "s1", {stamped_series("act", 1, initial, {0, 1, 4}), quiet});
    f.catalog->apply(true, "s1", {stamped_series("act", 2, initial, {0, 1, 2}), quiet});

    const std::vector<float> appended{10, 11, 12, 13};
    f.catalog->apply(true, "s1", {stamped_series("act", 3, appended, {0, 1, 2, 3}), quiet});
    REQUIRE(f.history.window("act", 0, 3).size() == 4);
    CHECK(f.history.window("act", 4, 4).empty());
    CHECK(f.history.window("quiet", 6, 6).size() == 1);
}

TEST_CASE("opening an instrument mid-run or after the run backfills stamped series from step 0 and continues live") {
    Fixture f;
    std::vector<float> values;
    std::vector<std::int64_t> steps;
    for (int i = 0; i < 120; ++i) {
        values.push_back(0.1f + 0.005f * static_cast<float>(i));
        steps.push_back(i * 2);
    }
    const auto s120 = stamped_series("robust.natural", 1, values, steps);
    const std::vector<float> probe_vals{42.0f};
    const auto probe = frame("act", 1, probe_vals, 238);
    f.catalog->apply(true, "s1", {s120, probe});

    // Before the Spatial Robustness blueprint opens, the raw cache kept only kDefaultLiveDepth (64) steps.
    CHECK(f.history.window("live:robust.natural", 0, 1000).size() == static_cast<std::size_t>(kDefaultLiveDepth));
    CHECK(f.history.window("live:robust.natural", 0, 1000).front().first > 0);
    const std::uint64_t gen_before_open = f.catalog->generation("live:robust.natural");

    // Opening the instrument while the series is unchanged (paused or finished) refills from step 0 without rewinding.
    const auto spatial = blueprint::parse_toml(
        "caliper_blueprint = 4\n"
        "[[source]]\nid = 'act'\ncatalog = 'live:act'\nhistory = 64\n"
        "[[source]]\nid = 'robust_natural'\ncatalog = 'live:robust.natural'\nhistory = 1024\n"
        "[[source]]\nid = 'robust_natural_steps'\nfrom = 'robust_natural'\ntransform = [{ op = 'window' }]\n");
    REQUIRE(spatial.ok());
    f.history.configure(spatial.blueprint, "spatial_robustness");
    f.catalog->apply(true, "s1", {s120, probe});
    const std::uint64_t gen_after_open = f.catalog->generation("live:robust.natural");
    CHECK(gen_after_open > gen_before_open);

    auto full = f.history.window("robust_natural", 0, 1000);
    REQUIRE(full.size() == 120);
    CHECK(full.front().first == 0);
    CHECK(full.back().first == 238);
    CHECK(full.front().second.element(0) == doctest::Approx(values.front()));
    // Snapshot history on other views was not wiped by a false run rewind.
    REQUIRE(f.history.at("act", 238));
    CHECK(f.history.at("act", 238)->second.element(0) == doctest::Approx(42.0f));

    // A frame during pressure leaves the cache shrunk. Recovery refills every retained step.
    f.history.shrink_for_pressure();
    CHECK(f.history.window("robust_natural", 0, 1000).empty());
    f.catalog->apply(true, "s1", {s120, probe});
    CHECK(f.history.window("robust_natural", 0, 1000).empty());
    CHECK(f.history.at("robust_natural", 238));
    f.history.resume_after_pressure();
    f.catalog->apply(true, "s1", {s120, probe});
    CHECK(f.catalog->generation("live:robust.natural") > gen_after_open);
    full = f.history.window("robust_natural", 0, 1000);
    REQUIRE(full.size() == 120);
    CHECK(full.front().first == 0);
    CHECK(full.back().first == 238);

    // Live updates continue appending onto the full series from step 0.
    for (int i = 120; i < 125; ++i) {
        values.push_back(0.1f + 0.005f * static_cast<float>(i));
        steps.push_back(i * 2);
    }
    f.catalog->apply(true, "s1", {stamped_series("robust.natural", 2, values, steps), probe});
    full = f.history.window("robust_natural", 0, 1000);
    REQUIRE(full.size() == 125);
    CHECK(full.front().first == 0);
    CHECK(full.back().first == 248);
}

TEST_CASE("retain_series preserves stamped history across wire chunks and restores full series across runs") {
    StepHistory history;
    LiveCatalog::Options options;
    options.history = &history;
    LiveCatalog catalog(options);
    history.select_run("run-a");

    // Simulate a late subscriber receiving 5,000 samples in two wire chunks before the instrument opens.
    for (std::size_t chunk_start : {std::size_t(0), std::size_t(4096)}) {
        const std::size_t chunk_len = std::min<std::size_t>(4096, 5000 - chunk_start);
        std::vector<float> vals(chunk_len);
        std::vector<std::int64_t> stps(chunk_len);
        for (std::size_t i = 0; i < chunk_len; ++i) {
            const std::size_t idx = chunk_start + i;
            vals[i] = static_cast<float>(idx) * 0.0001f;
            stps[i] = static_cast<std::int64_t>(idx);
        }
        catalog.retain_series("accuracy", chunk_start, vals, stps);
    }

    // Now open Class Separation after all 5,000 samples arrived. Use a shorter synthetic display window.
    const auto bp = blueprint::parse_toml(
        "caliper_blueprint = 4\n"
        "[[source]]\nid = 'accuracy'\ncatalog = 'live:accuracy'\nhistory = 65536\n"
        "[[source]]\nid = 'accuracy_history'\nfrom = 'accuracy'\ntransform = [{ op = 'window' }]\n");
    REQUIRE(bp.ok());
    history.configure(bp.blueprint, "class_separation");

    std::vector<float> display_vals(4096);
    std::vector<std::int64_t> display_steps(4096);
    for (std::size_t i = 0; i < 4096; ++i) {
        const std::size_t idx = 5000 - 4096 + i;
        display_vals[i] = static_cast<float>(idx) * 0.0001f;
        display_steps[i] = static_cast<std::int64_t>(idx);
    }
    auto display = stamped_series("accuracy", 1, display_vals, display_steps);
    display.series_total = 5000;
    catalog.apply(true, "run-a-session", {display});

    const auto kept = history.window("accuracy", 0, 10000);
    REQUIRE(kept.size() == 5000);
    CHECK(kept.front().first == 0);
    CHECK(kept.back().first == 4999);
    CHECK(kept.front().second.element(0) == doctest::Approx(0.0f));
    CHECK(kept.back().second.element(0) == doctest::Approx(0.4999f));

    // Switch from an active/ended run (where update(nullptr) preserves attached_/session_) to run-b,
    // delivering pre-apply retain_series chunks before the first run-b catalog frame, then restore run-a.
    catalog.update(nullptr, {}, {false, true, {}});
    catalog.reset_retained_series();
    history.select_run("run-b");
    for (std::size_t chunk_start : {std::size_t(0), std::size_t(4096)}) {
        const std::size_t chunk_len = std::min<std::size_t>(4096, 5000 - chunk_start);
        std::vector<float> vals(chunk_len);
        std::vector<std::int64_t> stps(chunk_len);
        for (std::size_t i = 0; i < chunk_len; ++i) {
            const std::size_t idx = chunk_start + i;
            vals[i] = 0.5f + static_cast<float>(idx) * 0.0001f;
            stps[i] = static_cast<std::int64_t>(idx);
        }
        catalog.retain_series("accuracy", chunk_start, vals, stps);
    }
    catalog.apply(true, "run-b-session", {display});
    history.configure(bp.blueprint, "class_separation");
    catalog.apply(true, "run-b-session", {display});
    const auto kept_b = history.window("accuracy", 0, 10000);
    REQUIRE(kept_b.size() == 5000);
    CHECK(kept_b.front().first == 0);
    CHECK(kept_b.back().first == 4999);
    CHECK(kept_b.front().second.element(0) == doctest::Approx(0.5f));

    history.select_run("run-a");
    catalog.restore();

    const ServedData restored = catalog.read("live:accuracy", {});
    REQUIRE_MESSAGE(restored.error.ok(), restored.error.message);
    REQUIRE(restored.tensor.valid());
    CHECK(restored.tensor.shape() == std::vector<std::int64_t>{5000});
    CHECK(restored.tensor.element(0) == doctest::Approx(0.0f));
    CHECK(restored.tensor.element(4999) == doctest::Approx(0.4999f));
    CHECK(restored.step == 4999);
}

TEST_CASE("concurrent retain_series backfill and catalog apply never trigger a false epoch wipe") {
    const auto bp = blueprint::parse_toml(
        "caliper_blueprint = 4\n"
        "[[source]]\nid = 'act'\ncatalog = 'live:act'\nhistory = 64\n"
        "[[source]]\nid = 'accuracy'\ncatalog = 'live:accuracy'\nhistory = 65536\n");
    REQUIRE(bp.ok());

    for (int round = 0; round < 24; ++round) {
        StepHistory history;
        history.select_run("run-concurrent");
        history.configure(bp.blueprint, "class_separation");
        LiveCatalog::Options options;
        options.history = &history;
        LiveCatalog catalog(options);
        catalog.reset_retained_series();

        const std::vector<float> probe_vals{42.0f};
        const LiveCatalog::ViewFrame probe = frame("act", 1, probe_vals, 50);
        catalog.apply(true, "s-concurrent", {probe});
        REQUIRE(history.at("act", 50));

        std::vector<float> vals(51);
        std::vector<std::int64_t> stps(51);
        for (int i = 0; i <= 50; ++i) {
            vals[static_cast<std::size_t>(i)] = static_cast<float>(i) * 0.01f;
            stps[static_cast<std::size_t>(i)] = i;
        }
        auto series_frame = stamped_series("accuracy", 1, vals, stps);

        std::atomic<bool> go{false};
        std::thread receiver([&] {
            while (!go.load(std::memory_order_acquire)) {}
            catalog.retain_series("accuracy", 0, vals, stps);
        });
        go.store(true, std::memory_order_release);
        catalog.apply(true, "s-concurrent", {series_frame, probe});
        receiver.join();

        REQUIRE(history.at("act", 50));
        CHECK(history.at("act", 50)->second.element(0) == doctest::Approx(42.0f));
        const auto acc = history.window("accuracy", 0, 100);
        REQUIRE(acc.size() == 51);
        CHECK(acc.front().first == 0);
        CHECK(acc.back().first == 50);
    }
}

TEST_CASE("pending stream attach, hub session switch, and detached ended-run refill preserve step 0") {
    const auto bp = blueprint::parse_toml(
        "caliper_blueprint = 4\n"
        "[[source]]\nid = 'accuracy'\ncatalog = 'live:accuracy'\nhistory = 65536\n");
    REQUIRE(bp.ok());

    StepHistory history;
    history.select_run("run-net");
    LiveCatalog::Options options;
    options.history = &history;
    LiveCatalog catalog(options);
    catalog.reset_retained_series();

    // Pending attach: frame 1 observes the display URL before VIEWS/SESSIONS arrive.
    catalog.apply(true, "ws://127.0.0.1:9999/caliper", {});

    // VIEWS and initial SERIES chunk [0..99] arrive for wire session clp-a before the display ring syncs.
    catalog.set_retained_session("clp-a");
    std::vector<float> vals_a1(100), vals_a2(50), vals_a_all(150);
    std::vector<std::int64_t> stps_a1(100), stps_a2(50), stps_a_all(150);
    for (int i = 0; i < 150; ++i) {
        const float v = 0.1f + 0.001f * static_cast<float>(i);
        vals_a_all[static_cast<std::size_t>(i)] = v;
        stps_a_all[static_cast<std::size_t>(i)] = i;
        if (i < 100) {
            vals_a1[static_cast<std::size_t>(i)] = v;
            stps_a1[static_cast<std::size_t>(i)] = i;
        } else {
            vals_a2[static_cast<std::size_t>(i - 100)] = v;
            stps_a2[static_cast<std::size_t>(i - 100)] = i;
        }
    }
    catalog.retain_series("clp-a", "accuracy", 0, vals_a1, stps_a1);

    // Frame 2 transitions label from URL to clp-a while payload is still pending, then chunk 2 [100..149] lands.
    LiveCatalog::ViewFrame announced;
    announced.name = "accuracy";
    announced.kind = CALIPER_LIVE_KIND_SERIES;
    catalog.apply(true, "clp-a", {announced});
    catalog.retain_series("clp-a", "accuracy", 100, vals_a2, stps_a2);

    const auto frame_a = stamped_series("accuracy", 1, vals_a_all, stps_a_all);
    catalog.apply(true, "clp-a", {frame_a});

    // Run ends and detaches BEFORE Class Separation opens: opening on the detached run refills all 150 steps.
    catalog.update(nullptr, {}, {false, true, {}});
    const std::uint64_t gen_before_detached_open = catalog.generation("live:accuracy");
    history.configure(bp.blueprint, "class_separation");
    catalog.update(nullptr, {}, {false, true, {}});
    CHECK(catalog.generation("live:accuracy") > gen_before_detached_open);
    auto kept_a = history.window("accuracy", 0, 1000);
    REQUIRE(kept_a.size() == 150);
    CHECK(kept_a.front().first == 0);
    CHECK(kept_a.back().first == 149);
    CHECK(kept_a.front().second.element(0) == doctest::Approx(0.1f));

    // A detached run can refill from the archive when pressure passes.
    const std::uint64_t gen_before_shrink = catalog.generation("live:accuracy");
    history.shrink_for_pressure();
    CHECK(history.window("accuracy", 0, 1000).empty());
    catalog.update(nullptr, {}, {false, true, {}});
    CHECK(history.window("accuracy", 0, 1000).empty());
    CHECK(history.at("accuracy", 149));
    history.resume_after_pressure();
    catalog.update(nullptr, {}, {false, true, {}});
    CHECK(catalog.generation("live:accuracy") > gen_before_shrink);
    CHECK(history.window("accuracy", 0, 1000).size() == 150);

    // Hub switches to session clp-b without AppProviders::connect(): clp-a's tail is cleared and clp-b keeps 0..79.
    catalog.set_retained_session("clp-b");
    std::vector<float> vals_b(80);
    std::vector<std::int64_t> stps_b(80);
    for (int i = 0; i < 80; ++i) {
        vals_b[static_cast<std::size_t>(i)] = 0.8f + 0.001f * static_cast<float>(i);
        stps_b[static_cast<std::size_t>(i)] = i;
    }
    catalog.retain_series("clp-b", "accuracy", 0, vals_b, stps_b);
    const auto frame_b = stamped_series("accuracy", 1, vals_b, stps_b);
    catalog.apply(true, "clp-b", {frame_b});
    const auto kept_b = history.window("accuracy", 0, 1000);
    REQUIRE(kept_b.size() == 80);
    CHECK(kept_b.front().first == 0);
    CHECK(kept_b.back().first == 79);
    CHECK(kept_b.front().second.element(0) == doctest::Approx(0.8f));
}

TEST_CASE("a frame from the previous session cannot supply a retained prefix for the next session") {
    const auto bp = blueprint::parse_toml(
        "caliper_blueprint = 4\n"
        "[[source]]\nid = 'accuracy'\ncatalog = 'live:accuracy'\nhistory = 64\n");
    REQUIRE(bp.ok());

    StepHistory history;
    history.configure(bp.blueprint, "class_separation");
    LiveCatalog::Options options;
    options.history = &history;
    LiveCatalog catalog(options);

    const std::vector<float> old_values{0.1f, 0.2f, 0.3f};
    const std::vector<std::int64_t> old_steps{0, 1, 2};
    catalog.retain_series("old", "accuracy", 0, old_values, old_steps);
    const auto old_frame = stamped_series("accuracy", 1, old_values, old_steps);
    catalog.apply(true, "old", {old_frame});
    REQUIRE(history.window("accuracy", 0, 2).size() == 3);

    // The new session can retain a tail before the frame thread has applied
    // its VIEWS. A stale frame must never fill its missing prefix.
    const std::vector<float> new_values{0.7f, 0.8f};
    const std::vector<std::int64_t> new_steps{1, 2};
    catalog.retain_series("new", "accuracy", 1, new_values, new_steps);
    catalog.apply(true, "old", {old_frame});

    auto new_frame = stamped_series("accuracy", 1, new_values, new_steps);
    new_frame.series_total = 3;
    catalog.apply(true, "new", {new_frame});
    const auto kept = history.window("accuracy", 0, 2);
    REQUIRE(kept.size() == 2);
    CHECK(kept.front().first == 1);
    CHECK(kept.front().second.element(0) == doctest::Approx(0.7f));
    CHECK(kept.back().first == 2);
    CHECK(kept.back().second.element(0) == doctest::Approx(0.8f));
}

TEST_CASE("a new wire ID replaces a series without clearing other histories") {
    Fixture f("history = 64\n");
    const std::vector<float> old_values{10, 11, 12};
    const std::vector<std::int64_t> old_steps{10, 11, 12};
    auto old_frame = stamped_series("act", 1, old_values, old_steps);
    old_frame.wire_series_id = 4;
    const std::vector<float> other_values{7, 8};
    const auto other = frame("other", 1, other_values, 24);
    const std::map<std::string, std::uint64_t> old_ids{{"act", 4}};
    const std::map<std::string, std::uint64_t> no_ids;
    const std::map<std::string, std::uint64_t> new_ids{{"act", 9}};

    f.history.select_run("inactive");
    const std::vector<float> inactive_values{30};
    f.catalog->apply(true, "prior", {frame("act", 1, inactive_values, 30)});
    f.history.select_run("run");
    f.catalog->set_retained_session("stream", std::nullopt, &old_ids);
    f.catalog->retain_series("stream", "act", 0, old_values, old_steps, old_values.size(), 4);
    f.catalog->apply(true, "stream", {old_frame, other});
    REQUIRE(f.history.window("act", 0, 24).size() == 3);
    const auto other_generation = f.catalog->generation("live:other");

    std::uint64_t start = 0;
    std::int64_t new_step = 0;
    SUBCASE("one VIEWS update announces the replacement") {}
    SUBCASE("a stale frame can offer an old absolute prefix") {
        f.catalog->set_retained_session("stream", std::nullopt, &no_ids);
        start = 1;
        new_step = 20;
    }
    f.catalog->set_retained_session("stream", std::nullopt, &new_ids);
    const std::vector<float> new_values{42};
    const std::vector<std::int64_t> new_steps{new_step};
    f.catalog->retain_series("stream", "act", start, new_values, new_steps, start + new_values.size(), 9);

    // The stale frame must neither publish its copy nor merge the old prefix.
    f.catalog->retain_series("stream", "act", 0, old_values, old_steps, old_values.size(), 4);
    f.catalog->apply(true, "stream", {old_frame, other});
    CHECK(f.catalog->read("live:act", {}).error);
    auto new_frame = stamped_series("act", 1, new_values, new_steps);
    new_frame.wire_series_id = 9;
    new_frame.series_total = start + new_values.size();
    f.catalog->apply(true, "stream", {new_frame, other});

    const auto kept = f.history.window("act", 0, 24);
    REQUIRE(kept.size() == 1);
    CHECK(kept.front().first == new_step);
    CHECK(kept.front().second.element(0) == 42);
    const auto served = f.catalog->read("live:act", {});
    REQUIRE(served.error.ok());
    CHECK(served.tensor.shape() == std::vector<std::int64_t>{1});
    CHECK(served.tensor.element(0) == 42);
    CHECK(f.catalog->generation("live:other") == other_generation);
    CHECK(f.history.window("live:other", 24, 24).size() == 1);
    CHECK(f.history.cursor().latest == 24);

    f.history.select_run("inactive");
    const auto inactive = f.history.at("live:act", 30);
    REQUIRE(inactive);
    CHECK(inactive->second.element(0) == 30);
}

TEST_CASE("run restore keeps the latest unstamped value and the stamped scalar history") {
    Fixture f("history = 64\n");
    f.history.select_run("original");
    const std::vector<float> first_values{1, 2}, latest_values{1, 2, 3};
    auto first = frame("act", 1, first_values, std::nullopt);
    first.kind = CALIPER_LIVE_KIND_SERIES;
    auto latest = frame("act", 2, latest_values, std::nullopt);
    latest.kind = CALIPER_LIVE_KIND_SERIES;
    const std::vector<float> stamped_values{5, 6}, snapshot_values{7, 8};
    const auto stamped = stamped_series("stamped", 1, stamped_values, {0, 3});
    const auto snapshot = frame("snapshot", 1, snapshot_values, 4);
    f.run_step = 1;
    f.catalog->apply(true, "stream", {first});
    f.run_step = 2;
    f.catalog->apply(true, "stream", {latest, stamped, snapshot});

    const auto scalars = f.history.window("act", 0, 4);
    REQUIRE(scalars.size() == 2);
    CHECK(scalars.front().second.rank() == 0);
    CHECK(scalars.front().second.element(0) == 2);
    CHECK(scalars.back().second.element(0) == 3);

    f.history.select_run("next");
    f.catalog->restore();
    CHECK(f.catalog->read("live:act", {}).error);
    f.history.select_run("original");
    f.catalog->restore();

    const auto restored = f.catalog->read("live:act", {});
    REQUIRE(restored.error.ok());
    CHECK(restored.step == 2);
    REQUIRE(restored.tensor.rank() == 0);
    CHECK(restored.tensor.element(0) == 3);
    const auto restored_views = f.history.latest_views();
    CHECK(restored_views.at("live:act").series_steps.empty());
    CHECK(restored_views.at("live:stamped").series_steps == std::vector<std::int64_t>{0, 3});
    const auto stamped_copy = f.catalog->read("live:stamped", {});
    REQUIRE(stamped_copy.error.ok());
    CHECK(stamped_copy.step == 3);
    REQUIRE(stamped_copy.tensor.shape() == std::vector<std::int64_t>{2});
    CHECK(stamped_copy.tensor.element(0) == 5);
    CHECK(stamped_copy.tensor.element(1) == 6);
    const auto snapshot_copy = f.catalog->read("live:snapshot", {});
    REQUIRE(snapshot_copy.error.ok());
    CHECK(snapshot_copy.step == 4);
    REQUIRE(snapshot_copy.tensor.shape() == std::vector<std::int64_t>{2});
    CHECK(snapshot_copy.tensor.element(0) == 7);
    CHECK(snapshot_copy.tensor.element(1) == 8);
}

TEST_CASE("a late Class Separation viewer receives the complete probe replay before the live view") {
    const std::string name = "probe.class_separation.logits";
    const std::string key = "live:" + name;
    const auto bp = blueprint::parse_toml(
        "caliper_blueprint = 4\n"
        "[[source]]\nid = 'probe'\ncatalog = 'live:probe.class_separation.logits'\nhistory = 64\n");
    REQUIRE(bp.ok());

    StepHistory history;
    history.select_run("run");
    history.configure(bp.blueprint, "class_separation");
    LiveCatalog::Options options;
    options.history = &history;
    LiveCatalog catalog(options);

    const auto receive_snapshot = [&](std::vector<float>& values, std::int64_t step, std::uint64_t updates) {
        caliper_live::Snapshot snapshot;
        snapshot.host_base = values.data();
        snapshot.kind = CALIPER_LIVE_KIND_HEATMAP;
        snapshot.dtype = CALIPER_DT_F32;
        snapshot.ndim = 2;
        snapshot.shape[0] = 2;
        snapshot.shape[1] = 10;
        snapshot.step = step;
        snapshot.copied_bytes = values.size() * sizeof(float);
        catalog.retain_snapshot(name, snapshot);
        auto live = frame(name, updates, values, step);
        live.shape = {2, 10};
        live.dims = {"digit", "class"};
        live.retained = true;
        return live;
    };
    const auto send_column = [&](int column, std::uint64_t start, std::uint64_t total,
                                 const std::vector<float>& values, const std::vector<std::int64_t>& steps) {
        catalog.retain_series("stream", "probe.class_separation.logits_history.2." + std::to_string(column),
                              start, values, steps, total);
    };

    catalog.set_retained_session("stream", 2);
    std::vector<float> before_replay(20, -1.0f);
    const auto ordinary = receive_snapshot(before_replay, 2, 1);
    CHECK(history.window("probe", 0, 2).empty());
    catalog.apply(true, "stream", {ordinary});
    CHECK(history.window("probe", 0, 2).empty());
    CHECK(catalog.read(key, {}).error);
    CHECK(catalog.generation(key) == 0);

    // One matrix is complete. The first column announced a second matrix.
    for (int c = 0; c < 10; ++c) {
        const float value = static_cast<float>(c);
        if (c == 0)
            send_column(c, 0, 4, {value, value + 10, value + 20}, {0, 0, 2});
        else
            send_column(c, 0, 2, {value, value + 10}, {0, 0});
    }
    catalog.apply(true, "stream", {ordinary});
    CHECK(history.window("probe", 0, 2).empty());
    CHECK(catalog.read(key, {}).error);

    send_column(0, 3, 4, {30.0f}, {2});
    for (int c = 1; c < 10; ++c)
        send_column(c, 2, 4, {static_cast<float>(c + 20), static_cast<float>(c + 30)}, {2, 2});
    catalog.apply(true, "stream", {ordinary});
    const auto kept = history.window("probe", 0, 2);
    REQUIRE(kept.size() == 2);
    REQUIRE(kept.front().first == 0);
    REQUIRE(kept.back().first == 2);
    REQUIRE(kept.front().second.shape() == std::vector<std::int64_t>{2, 10});
    for (int i = 0; i < 20; ++i) {
        CHECK(kept.front().second.element(i) == static_cast<float>(i));
        CHECK(kept.back().second.element(i) == static_cast<float>(i + 20));
    }
    const auto current = catalog.read(key, {});
    REQUIRE_FALSE(current.error);
    CHECK(current.step == 2);
    CHECK(current.tensor.element(19) == 39.0);

    for (int c = 0; c < 10; ++c)
        send_column(c, 4, 6, {static_cast<float>(c + 40), static_cast<float>(c + 50)}, {4, 4});
    catalog.apply(true, "stream", {ordinary});
    REQUIRE(history.window("probe", 0, 4).size() == 3);
    CHECK(catalog.read(key, {}).step == 4);

    std::weak_ptr<const void> old_snapshot_storage;
    {
        auto old = TensorData::allocate(DType::f32, {2, 2});
        auto latest = TensorData::allocate(DType::f32, {2, 2});
        REQUIRE_FALSE(old.error);
        REQUIRE_FALSE(latest.error);
        old_snapshot_storage = old.tensor.storage_owner();
        history.append_view("live:disposable", 0, old.tensor, false, CALIPER_LIVE_KIND_HEATMAP);
        history.append_view("live:disposable", 4, latest.tensor, false, CALIPER_LIVE_KIND_HEATMAP);
    }
    REQUIRE_FALSE(old_snapshot_storage.expired());
    history.shrink_for_pressure();
    CHECK(old_snapshot_storage.expired());
    CHECK(history.window("probe", 0, 4).empty());
    std::vector<float> latest(20, 60.0f);
    auto live = receive_snapshot(latest, 6, 2);
    live.retained = false;
    catalog.apply(true, "stream", {live});
    CHECK(catalog.read(key, {}).step == 6);
    CHECK(catalog.read(key, {}).tensor.element(0) == 60.0f);
    for (int c = 0; c < 10; ++c)
        send_column(c, 6, 8, {static_cast<float>(c + 60), static_cast<float>(c + 70)}, {6, 6});
    catalog.update(nullptr, {}, {false, true, {}});
    CHECK(history.window("probe", 0, 6).empty());
    const auto held = history.at("probe", 6);
    REQUIRE(held);
    CHECK(held->first == 4);
    history.resume_after_pressure();
    catalog.update(nullptr, {}, {false, true, {}});
    const auto refilled = history.window("probe", 0, 6);
    REQUIRE(refilled.size() == 4);
    CHECK(refilled.front().first == 0);
    CHECK(refilled[2].second.element(19) == 59.0);
    CHECK(refilled.back().first == 6);
    CHECK(refilled.back().second.element(19) == 79.0);
    CHECK(catalog.read(key, {}).tensor.element(19) == 79.0);

    catalog.set_retained_session("older-producer");
    catalog.apply(true, "older-producer", {receive_snapshot(latest, 6, 1)});
    const auto ordinary_history = history.window("probe", 0, 6);
    REQUIRE(ordinary_history.size() == 1);
    CHECK(ordinary_history.front().first == 6);
    CHECK(ordinary_history.front().second.element(19) == 60.0);
    CHECK(catalog.read(key, {}).tensor.element(19) == 60.0);
}

TEST_CASE("subscription replay refills the same run without rewinding and isolates a new wire session") {
    Fixture f("history = 64\n[[source]]\nid = 'probe'\ncatalog = 'live:probe'\nhistory = 64\n");
    f.history.select_run("managed");
    const std::vector<float> prior_values{0.0f, 1.0f}, probe_values{9.0f};
    const auto prior = stamped_series("act", 1, prior_values, {0, 1});
    const auto probe = frame("probe", 1, probe_values, 2);
    f.catalog->apply(true, "wire-a", {prior, probe});
    REQUIRE(f.history.at("probe", 2));

    f.catalog->reset_retained_series();
    f.catalog->set_retained_session("wire-a");
    f.catalog->retain_series("wire-a", "act", 0, {0.0f}, {0}, 3);
    f.catalog->retain_series("wire-a", "act", 1, {1.0f, 2.0f}, {1, 2}, 3);
    const auto replayed = f.history.window("act", 0, 2);
    REQUIRE(replayed.size() == 3);
    CHECK(replayed.back().first == 2);
    CHECK(f.history.at("probe", 2));

    f.catalog->set_retained_session("wire-b");
    f.catalog->retain_series("wire-b", "act", 0, {4.0f}, {4}, 1);
    const auto switched = f.history.window("act", 0, 4);
    REQUIRE(switched.size() == 1);
    CHECK(switched.front().first == 4);
    CHECK(f.history.window("probe", 0, 4).empty());
}

TEST_CASE("retained vector samples preserve the first step past 65536 samples") {
    Fixture f("history = 64\n");
    constexpr std::size_t width = 4096;
    constexpr std::size_t count = 17 * width;
    std::vector<float> values(count);
    std::vector<std::int64_t> steps(count);
    for (std::size_t i = 0; i < count; ++i) {
        values[i] = static_cast<float>(i);
        steps[i] = static_cast<std::int64_t>(i / width);
    }
    for (std::size_t start = 0; start < count; start += width) {
        f.catalog->retain_series("stream", "act", start,
                                 {values.begin() + start, values.begin() + start + width},
                                 {steps.begin() + start, steps.begin() + start + width}, count);
    }
    const auto kept = f.history.window("act", 0, 16);
    REQUIRE(kept.size() == 17);
    CHECK(kept.front().first == 0);
    CHECK(kept.front().second.element(0) == static_cast<float>(width - 1));
    CHECK(kept.back().first == 16);
    CHECK(kept.back().second.element(0) == static_cast<float>(count - 1));
}

TEST_CASE("default-size probe replay keeps the complete wire window across rollover") {
    Fixture f("history = 65536\n[[source]]\nid = 'probe'\n"
              "catalog = 'live:probe.class_separation.logits'\nhistory = 65536\n");
    constexpr std::size_t rows = 512;  // The default MNIST probe size.
    const std::size_t frames = caliper_net::HubOptions{}.series_retain / rows;
    std::size_t first_frame = 0;
    SUBCASE("the initial probe still fits") { first_frame = 0; }
    SUBCASE("the producer evicted the initial probe before attachment") { first_frame = 1; }
    const auto stamp = [](std::size_t frame) -> std::int64_t { return frame < 2 ? frame : 2 * (frame - 1); };
    std::vector<std::int64_t> steps(frames * rows);
    for (std::size_t i = 0; i < frames; ++i)
        std::fill_n(steps.begin() + i * rows, rows, stamp(first_frame + i));
    const auto first = first_frame * rows;
    const auto total = first + steps.size();
    for (std::size_t col = 0; col < caliper_live::kProbeClasses; ++col) {
        const std::string name = "probe.class_separation.logits_history." + std::to_string(rows) + "." +
                                 std::to_string(col);
        for (std::size_t offset = 0; offset < steps.size(); offset += CALIPER_NET_SERIES_MAX_VALUES) {
            const auto count = std::min<std::size_t>(CALIPER_NET_SERIES_MAX_VALUES, steps.size() - offset);
            std::vector<float> samples(count);
            for (std::size_t i = 0; i < count; ++i) samples[i] = static_cast<float>(col + steps[offset + i]);
            f.catalog->retain_series("stream", name, first + offset, samples,
                                     {steps.begin() + offset, steps.begin() + offset + count}, total);
        }
    }
    LiveCatalog::ViewFrame announced;
    announced.name = "probe.class_separation.logits";
    announced.kind = CALIPER_LIVE_KIND_HEATMAP;
    f.catalog->apply(true, "stream", {announced});
    const auto kept = f.history.window("probe", 0, steps.back());
    REQUIRE(kept.size() == frames);
    for (std::size_t i = 0; i < frames; ++i) CHECK(kept[i].first == steps[rows * i]);
    const auto last_class = caliper_live::kProbeClasses - 1;
    const auto last_value = rows * caliper_live::kProbeClasses - 1;
    CHECK(kept.front().second.element(last_value) == static_cast<double>(steps.front() + last_class));
    CHECK(kept.back().second.element(last_value) == static_cast<double>(steps.back() + last_class));
}

TEST_CASE("same-session replay replaces a fork without discarding matching history") {
    Fixture f("history = 64\n[[source]]\nid = 'probe'\ncatalog = 'live:probe'\nhistory = 64\n");
    f.history.select_run("managed");
    const std::vector<float> old{10, 11, 12, 13};
    const std::vector<float> snapshot{42};
    const std::vector<float> branch{10, 11, 12, 13, 21, 22};
    const std::vector<std::int64_t> branch_steps{0, 1, 2, 3, 1, 2};
    f.catalog->apply(true, "stream", {stamped_series("act", 1, old, {0, 1, 2, 3}),
                                     frame("probe", 1, snapshot, 3)});
    REQUIRE(f.history.at("probe", 3));
    const auto replay = [&] {
        f.catalog->reset_retained_series();
        f.catalog->retain_series("stream", "act", 0, branch, branch_steps, branch.size());
    };
    replay();
    const auto kept = f.history.window("act", 0, 3);
    REQUIRE(kept.size() == 3);
    CHECK(kept.front().first == 0);
    CHECK(kept[1].second.element(0) == 21);
    CHECK(kept.back().first == 2);
    CHECK(kept.back().second.element(0) == 22);
    CHECK_FALSE(f.history.at("probe", 3));

    f.history.append_view("live:probe", 2, kept.back().second, false, CALIPER_LIVE_KIND_HEATMAP);
    replay();
    CHECK(f.history.at("probe", 2));
}

TEST_CASE("series replay allocations share the step history budget") {
    const auto blueprint = blueprint::parse_toml(
        "caliper_blueprint = 4\n"
        "[[source]]\nid = 'first'\ncatalog = 'live:first'\nhistory = 64\n"
        "[[source]]\nid = 'second'\ncatalog = 'live:second'\nhistory = 64\n");
    REQUIRE(blueprint.ok());
    // A small budget simulates a full archive without allocating production-size data.
    StepHistory history(256);
    history.configure(blueprint.blueprint);
    LiveCatalog::Options options;
    options.history = &history;
    LiveCatalog catalog(options);
    const std::vector<float> samples{0, 1, 2, 3};
    const std::vector<std::int64_t> steps{0, 1, 2, 3};
    catalog.retain_series("stream", "first", 0, samples, steps, steps.size());
    catalog.retain_series("stream", "second", 0, samples, steps, steps.size());
    CHECK(history.retained_bytes() >= 2 * samples.size() * (sizeof(float) + sizeof(std::int64_t)));
    const auto kept = history.retained_bytes();
    CHECK(kept <= history.budget_bytes());
    catalog.retain_series("stream", "oversized", 0, std::vector<float>(32, 1),
                          std::vector<std::int64_t>(32, 0), 32);
    CHECK(history.retained_bytes() == kept);
    CHECK(history.window("first", 0, 3).size() == steps.size());
    CHECK(history.window("second", 0, 3).size() == steps.size());
    catalog.reset_retained_series();
    CHECK(history.retained_bytes() < kept);
}

TEST_CASE("subscription and pressure refill keep the shared prefix of a fork") {
    Fixture f("history = 64\n");
    const std::vector<float> values{10, 11, 12, 21, 22, 23};
    const std::vector<std::int64_t> steps{0, 1, 2, 1, 2, 3};
    f.catalog->retain_series("stream", "act", 0, values, steps, values.size());
    const auto display = stamped_series("act", 1, values, steps);
    f.catalog->apply(true, "stream", {display});
    const auto check = [&] {
        const auto kept = f.history.window("act", 0, 3);
        REQUIRE(kept.size() == 4);
        CHECK(kept.front().first == 0);
        CHECK(kept.front().second.element(0) == 10);
        CHECK(kept[1].second.element(0) == 21);
        CHECK(kept.back().second.element(0) == 23);
    };
    check();
    f.history.shrink_for_pressure();
    f.catalog->apply(true, "stream", {display});
    CHECK(f.history.window("act", 0, 3).empty());
    CHECK(f.history.at("act", 3));
    f.history.resume_after_pressure();
    f.catalog->apply(true, "stream", {display});
    check();
}
