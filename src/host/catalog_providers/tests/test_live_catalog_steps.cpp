// The tests of the live catalog's steps (design/instrument-interface.md,
// Step History): the step of each view's newest snapshot, from its stamp or
// the run's step at arrival, and the history that each kept snapshot feeds.
#include <doctest/doctest.h>

#include "catalog_providers/live_catalog.h"
#include "live/live_source.h"

#include <caliper/live_views.h>
#include <caliper_builder/loaders/store.h>
#include <caliper_builder/session/events.h>
#include <caliper_builder/session/history.h>
#include <caliper_builder/session/evaluation_scope.h>
#include <caliper_builder/session/resolve.h>
#include <caliper_builder/blueprint/format.h>
#include <caliper_builder/source_gate.h>

#include <filesystem>
#include <random>
#include <optional>
#include <string>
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

TEST_CASE("live evaluation: receipt and control have independent, scoped outcomes") {
    using Signal = caliper_live::EvaluationEvent;
    Fixture f;
    f.run_step = 77;
    f.history.select_run("run");
    DataSources sources;
    sources.set(CatalogKind::live, f.catalog);
    caliper_live::Retention sink;
    f.catalog->connect_evaluations(sink, "run");
    CommandInvocation inv;
    inv.name = "run.eval";
    inv.source_panel = "pad";
    inv.evaluation_owner = "stroke";
    inv.evaluation_attachment = "session/9";
    inv.evaluation_run = "run";
    inv.evaluation_id = std::string(32, 'a');
    inv.args = {{"reply", "full"}, {"expand", {{"occlude", {{"size", 3}, {"stride", 1}, {"fill", 0}}}}}};
    const auto lane = evaluation_lane(inv.evaluation_owner, "", false);
    const std::string name = "eval.own1." + lane;
    CHECK_FALSE(watch_evaluation(&sources, inv));
    sink.evaluation({Signal::Connection, 9, {}, 0, 0, true});
    REQUIRE(evaluation_route(&sources, lane).available);
    const Signal pending{Signal::Pending, 9, name, 1, 4};
    const Signal open{Signal::Open, 9, name, 1, 4};
    const Signal refused{Signal::Refused, 9, name, 1, 4};

    SUBCASE("a refusal before admission lasts until a fresh descriptor") {
        sink.evaluation(pending);
        sink.evaluation(refused);
        CHECK_FALSE(evaluation_route(&sources, lane).available);
        CHECK_FALSE(watch_evaluation(&sources, inv));
        sink.evaluation({Signal::Removed, 9, name, 1, 4});
        sink.evaluation({Signal::Pending, 9, name, 2, 5});
        sink.evaluation(refused);
        CHECK(watch_evaluation(&sources, inv));
        return;
    }

    auto w = watch_evaluation(&sources, inv);
    REQUIRE(w);
    CHECK_FALSE(watch_evaluation(&sources, inv));
    CHECK(f.catalog->admits(inv, lane));
    auto control = sink.evaluation_control(name, inv.evaluation_id);
    REQUIRE(control);
    SUBCASE("a retired inline command cannot issue") {
        w->retire();
        CHECK_FALSE(f.catalog->admits(inv, lane));
        CHECK_FALSE(control->can_issue(9));
        CHECK(watch_evaluation(&sources, inv));
        return;
    }
    bool sent = false;
    const auto send = [&] { sent = true; return true; };
    CHECK_FALSE(control->issue(8, 42, send));
    CHECK_FALSE(sent);
    SUBCASE("retirement in the outbox prevents the socket handoff") {
        w->retire();
        CHECK_FALSE(control->issue(9, 42, send));
        CHECK_FALSE(sent);
        return;
    }
    REQUIRE(control->issue(9, 42, send));
    CHECK(sent);
    CHECK_FALSE(control->issue(9, 43, send));
    SUBCASE("only terminal success promises the first offer") {
        CHECK(w->read().error.empty());
        control->finish(true, {});
        CHECK_FALSE(w->read().error.empty());
        return;
    }
    sink.evaluation(pending);
    const auto packet = [&](char id, std::int64_t step, bool lost, std::uint32_t sub = 4) {
        const std::string text = "{\"format\":\"instrument_eval/1\",\"id\":\"" + std::string(32, id) +
            "\",\"step\":0,\"single\":true,\"views\":[[\"occlusion\",[1]]]}";
        std::vector<float> values{float(text.size())};
        values.insert(values.end(), text.begin(), text.end());
        values.push_back(42);
        caliper_live::Snapshot snap;
        snap.host_base = values.data();
        snap.kind = CALIPER_LIVE_KIND_HEATMAP;
        snap.dtype = CALIPER_DT_F32;
        snap.ndim = 2;
        snap.shape[0] = 1;
        snap.shape[1] = values.size();
        snap.copied_bytes = values.size() * sizeof(float);
        snap.step = step;
        const auto data = caliper_net::wire::Section::make("data", CALIPER_NET_DTYPE_F32, {1, snap.shape[1]},
                                                          values.data(), snap.copied_bytes);
        CHECK(sink.evaluation({Signal::Packet, 9, name, 1, sub, false, 12, &data, lost ? nullptr : &snap}));
        if (!lost && step == INT64_MIN) f.catalog->apply(true, "session", {frame(name, 1, values, {})});
    };
    SUBCASE("early data survives foreign replay and duplicate loss") {
        packet('a', 0, false);
        CHECK_FALSE(w->read().frame.valid());
        sink.evaluation(open);
        packet('b', 0, false);
        packet('a', 0, true);
        control->finish(true, {});
        control->finish(false, "duplicate");
        const auto result = w->read();
        REQUIRE(result.frame.valid());
        CHECK(result.error.empty());
        CHECK(result.stamp == 0);
        CHECK(result.request_id == 42);
        CHECK(result.terminal == true);
        CHECK(read_evaluation_tensor(result.frame, "single.occlusion").id == inv.evaluation_id);
        sink.evaluation({Signal::Removed, 9, name, 1, 4});
        CHECK_FALSE(w->read().frame.valid());
    }
    SUBCASE("unstamped receipt stays live through the later catalog poll") {
        control->finish(true, {});
        sink.evaluation(open);
        packet('a', INT64_MIN, false);
        CHECK(w->read().frame.valid());
        CHECK_FALSE(w->read().stamp);
        CHECK_FALSE(f.catalog->step(name));
        CHECK(f.history.kept_steps().empty());
    }
    SUBCASE("only the current loss rejects delivery and it does not drain the control") {
        sink.evaluation(open);
        packet('b', 0, true);
        packet('a', 0, true, 3);
        CHECK(w->read().error.empty());
        packet('a', 0, true);
        packet('a', 0, false);
        CHECK_FALSE(w->read().frame.valid());
        CHECK_FALSE(w->read().error.empty());
        CHECK_FALSE(w->read().terminal.has_value());
        control->finish(true, {});
        CHECK(w->read().terminal == true);
        CHECK(evaluation_route(&sources, lane).available);
    }
    SUBCASE("a different evaluated step cannot enter history") {
        sink.evaluation(open);
        packet('a', 1, false);
        CHECK_FALSE(w->read().error.empty());
        CHECK(f.history.kept_steps().empty());
    }
    SUBCASE("a reconnect retires the first scope even for the same run") {
        sink.evaluation({Signal::Connection, 10, {}, 0, 0, true});
        CHECK(w->read().terminal == false);
        CHECK_FALSE(f.catalog->admits(inv, lane));
        CHECK_FALSE(watch_evaluation(&sources, inv));
        inv.evaluation_attachment = "session/10";
        CHECK(watch_evaluation(&sources, inv));
    }
    sink.close();
}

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

namespace {

std::vector<std::int64_t> kept_steps_of(const StepHistory& history, const std::string& source) {
    std::vector<std::int64_t> out;
    for (const auto& item : history.window(source, 0, 1 << 20)) out.push_back(item.first);
    return out;
}

std::vector<std::string> warnings_of(LiveCatalog& catalog, const std::string& id) {
    const auto described = catalog.describe(id);
    REQUIRE(described.entry);
    return described.entry->warnings;
}

blueprint::Blueprint series_blueprint(const std::string& id, const std::string& catalog, int depth) {
    const auto parsed = blueprint::parse_toml("caliper_blueprint = 4\n[[source]]\nid = '" + id + "'\ncatalog = '" +
                                              catalog + "'\nhistory = " + std::to_string(depth) + "\n");
    REQUIRE(parsed.ok());
    return parsed.blueprint;
}

}  // namespace

TEST_CASE("an instrument opened during the run receives the series from its first step") {
    // No source reads the series while the run trains, so its raw ring keeps 64 steps.
    Fixture f;
    std::vector<float> values;
    std::vector<std::int64_t> steps;
    for (int i = 0; i < 300; ++i) {
        values.push_back(float(i) * 0.5f);
        steps.push_back(i);
        if (i % 50 == 49) f.catalog->apply(true, "run", {stamped_series("accuracy", i, values, steps)});
    }
    CHECK(f.history.window("live:accuracy", 0, 1000).size() == 64);

    // The instrument opens. The next frame fills its ring from step 0 although the series did not change.
    f.history.configure(series_blueprint("accuracy", "live:accuracy", 65536));
    f.catalog->apply(true, "run", {stamped_series("accuracy", 299, values, steps)});
    const auto kept = f.history.window("accuracy", 0, 1000);
    REQUIRE(kept.size() == 300);
    for (int i = 0; i < 300; ++i) {
        CHECK(kept[i].first == i);
        CHECK(kept[i].second.element(0) == float(i) * 0.5f);
    }
    CHECK(warnings_of(*f.catalog, "live:accuracy").empty());

    // The run continues: each new value follows at its step.
    values.push_back(150);
    steps.push_back(300);
    f.catalog->apply(true, "run", {stamped_series("accuracy", 300, values, steps)});
    CHECK(f.history.window("accuracy", 0, 1000).size() == 301);
    CHECK(f.history.at("accuracy", 300)->second.element(0) == 150);
}

TEST_CASE("an instrument opened after the run ended receives the series from its first step") {
    Fixture f;
    const std::vector<float> values{5, 4, 3, 2, 1};
    const auto ended = stamped_series("loss", 1, values, {0, 1, 2, 3, 4});
    f.finished = true;
    f.catalog->apply(true, "run", {ended}, {false, true, {}});
    f.history.configure(series_blueprint("loss", "live:loss", 4096));
    f.catalog->apply(true, "run", {ended}, {false, true, {}});
    CHECK(kept_steps_of(f.history, "loss") == std::vector<std::int64_t>{0, 1, 2, 3, 4});
}

TEST_CASE("a correction before an append keeps the corrected boundary") {
    Fixture f("history = 64\n[[source]]\nid = 'quiet'\ncatalog = 'live:quiet'\nhistory = 64\n");
    const std::vector<float> quiet_values{1, 2};
    const auto quiet = stamped_series("quiet", 1, quiet_values, {0, 9});
    const std::vector<float> initial{10, 11, 12, 13, 14};
    f.catalog->apply(true, "s1", {stamped_series("act", 1, initial, {0, 1, 2, 3, 4}), quiet});
    // The last stamp is corrected to 1 and a sixth value at step 2 arrives in the same frame.
    const std::vector<float> next{10, 11, 12, 13, 14, 15};
    f.catalog->apply(true, "s1", {stamped_series("act", 2, next, {0, 1, 2, 3, 1, 2}), quiet});
    CHECK(kept_steps_of(f.history, "act") == std::vector<std::int64_t>{0, 1, 2, 3});
    CHECK(f.history.at("act", 1)->second.element(0) == 14);
    CHECK(f.history.at("act", 2)->second.element(0) == 15);
    CHECK(f.history.at("act", 3)->second.element(0) == 13);
    // No new epoch: the other source keeps its later step.
    CHECK(kept_steps_of(f.history, "quiet") == std::vector<std::int64_t>{0, 9});
}

TEST_CASE("a correction that puts a stamp out of order keeps the steps around it") {
    Fixture f("history = 64\n");
    const std::vector<float> initial{10, 11, 12, 13, 14};
    f.catalog->apply(true, "s1", {stamped_series("act", 1, initial, {0, 1, 2, 3, 4})});
    const std::vector<float> corrected{10, 11, 22, 13, 14};
    f.catalog->apply(true, "s1", {stamped_series("act", 2, corrected, {0, 1, 0, 3, 4})});
    CHECK(kept_steps_of(f.history, "act") == std::vector<std::int64_t>{0, 1, 3, 4});
    CHECK(f.history.at("act", 0)->second.element(0) == 22);
    // A value without a stamp is not kept.
    const std::vector<float> appended{10, 11, 22, 13, 14, 15, 16};
    f.catalog->apply(true, "s1", {stamped_series("act", 3, appended, {0, 1, 0, 3, 4, INT64_MIN, 6})});
    CHECK(kept_steps_of(f.history, "act") == std::vector<std::int64_t>{0, 1, 3, 4, 6});
}

TEST_CASE("a series whose first values left the stream says where its history begins") {
    Fixture f("history = 64\n");
    // The view holds the newest four of ten values.
    std::vector<float> values{6, 7, 8, 9};
    auto late = stamped_series("act", 1, values, {6, 7, 8, 9});
    late.series_total = 10;
    f.catalog->apply(true, "s1", {late});
    CHECK(kept_steps_of(f.history, "act") == std::vector<std::int64_t>{6, 7, 8, 9});
    const auto warnings = warnings_of(*f.catalog, "live:act");
    REQUIRE(warnings.size() == 1);
    CHECK(warnings[0].find("The history before step 6 is unavailable") == 0);

    // The window slides: the ring keeps the steps that left the view.
    values = {8, 9, 10, 11};
    auto slid = stamped_series("act", 2, values, {8, 9, 10, 11});
    slid.series_total = 12;
    f.catalog->apply(true, "s1", {slid});
    CHECK(kept_steps_of(f.history, "act") == std::vector<std::int64_t>{6, 7, 8, 9, 10, 11});
    // The note names the first step that the source lacks, not the first step of the view.
    REQUIRE(warnings_of(*f.catalog, "live:act").size() == 1);
    CHECK(warnings_of(*f.catalog, "live:act")[0].find("The history before step 6 is unavailable") == 0);
}

TEST_CASE("a spent history budget shortens the chart, says so, and never stops the display") {
    StepHistory history(64);
    LiveCatalog::Options options;
    options.history = &history;
    LiveCatalog catalog(options);
    history.configure(series_blueprint("act", "live:act", 65536));
    std::vector<float> values;
    std::vector<std::int64_t> steps;
    for (int i = 0; i < 100; ++i) {
        values.push_back(float(i));
        steps.push_back(i);
        catalog.apply(true, "s1", {stamped_series("act", i + 1, values, steps)});
        // Each frame serves the newest copy of the whole series.
        const auto read = catalog.read("live:act", {});
        REQUIRE(read.tensor.valid());
        REQUIRE(read.tensor.numel() == std::uint64_t(i + 1));
        CHECK(read.tensor.element(i) == float(i));
    }
    const auto kept = kept_steps_of(history, "act");
    REQUIRE_FALSE(kept.empty());
    CHECK(kept.size() < 100);
    CHECK(kept.back() == 99);
    const auto warnings = warnings_of(catalog, "live:act");
    REQUIRE(warnings.size() == 1);
    CHECK(warnings[0].find("is unavailable, because the history budget") != std::string::npos);
}

TEST_CASE("memory pressure leaves the series live and the history returns afterwards") {
    Fixture f("history = 64\n");
    std::vector<float> values{0, 1, 2, 3};
    std::vector<std::int64_t> steps{0, 1, 2, 3};
    f.catalog->apply(true, "s1", {stamped_series("act", 1, values, steps)});
    f.history.shrink_for_pressure();
    values.push_back(4);
    steps.push_back(4);
    f.catalog->apply(true, "s1", {stamped_series("act", 2, values, steps)});
    CHECK(kept_steps_of(f.history, "act") == std::vector<std::int64_t>{3, 4});
    REQUIRE(warnings_of(*f.catalog, "live:act").size() == 1);
    CHECK(warnings_of(*f.catalog, "live:act")[0].find("memory pressure") != std::string::npos);
    CHECK(f.catalog->read("live:act", {}).tensor.numel() == 5);

    f.history.resume_after_pressure();
    f.catalog->apply(true, "s1", {stamped_series("act", 2, values, steps)});
    CHECK(kept_steps_of(f.history, "act") == std::vector<std::int64_t>{0, 1, 2, 3, 4});
    CHECK(warnings_of(*f.catalog, "live:act").empty());
}

TEST_CASE("a series without step stamps says that it keeps only arriving values") {
    Fixture f("history = 64\n");
    f.run_step = 7;
    const std::vector<float> values{1, 2, 3};
    auto plain = frame("act", 1, values, std::nullopt);
    plain.kind = CALIPER_LIVE_KIND_SERIES;
    plain.series_total = 3;
    f.catalog->apply(true, "s1", {plain});
    CHECK(kept_steps_of(f.history, "act") == std::vector<std::int64_t>{7});
    const auto warnings = warnings_of(*f.catalog, "live:act");
    REQUIRE(warnings.size() == 1);
    CHECK(warnings[0].find("has no step stamps") != std::string::npos);
}

TEST_CASE("a full view that slides keeps every step that passed through it") {
    Fixture f("history = 65536\n");
    const int window = 512;
    std::vector<float> values(window);
    std::vector<std::int64_t> steps(window);
    for (int total = window; total <= 3 * window; total += 7) {
        for (int i = 0; i < window; ++i) {
            steps[i] = total - window + i;
            values[i] = float(steps[i]);
        }
        auto f1 = stamped_series("act", total, values, steps);
        f1.series_total = total;
        f.catalog->apply(true, "s1", {f1});
    }
    const auto kept = f.history.window("act", 0, 1 << 20);
    const int last = window + ((2 * window) / 7) * 7 - 1;
    REQUIRE(kept.size() == std::size_t(last + 1));
    for (int i = 0; i <= last; ++i) {
        CHECK(kept[i].first == i);
        CHECK(kept[i].second.element(0) == float(i));
    }
}

TEST_CASE("another attachment to a kept run keeps the older steps and gives no warning") {
    Fixture f("history = 64\n");
    f.history.select_run("run-1");
    f.history.configure(series_blueprint("act", "live:act", 64));
    const std::vector<float> early{0, 1, 2, 3, 4, 5};
    f.catalog->apply(true, "s1", {stamped_series("act", 1, early, {0, 1, 2, 3, 4, 5})});
    f.catalog->apply(false, "", {});
    // The new attachment holds only the newest four of ten values.
    const std::vector<float> late{6, 7, 8, 9};
    auto held = stamped_series("act", 1, late, {6, 7, 8, 9});
    held.series_total = 10;
    f.catalog->apply(true, "s2", {held});
    CHECK(kept_steps_of(f.history, "act") == std::vector<std::int64_t>{0, 1, 2, 3, 4, 5, 6, 7, 8, 9});
    CHECK(warnings_of(*f.catalog, "live:act").empty());
}

TEST_CASE("probe columns supplement ordinary logits without a replay barrier") {
    constexpr auto name = "probe.class_separation.logits";
    constexpr auto id = "live:probe.class_separation.logits";
    const auto column = [](int c) { return "probe.class_separation.logits_history.2." + std::to_string(c); };
    constexpr auto bytes = 2 * 10 * sizeof(float);
    StepHistory history(2 * bytes);
    history.select_run("mnist");
    auto parsed = blueprint::parse_toml("caliper_blueprint = 4\n[[source]]\nid = \"probe\"\n"
                                        "catalog = \"live:probe.class_separation.logits\"\nhistory = 4\n");
    REQUIRE(parsed.ok());
    history.configure(parsed.blueprint);
    LiveCatalog::Options options;
    options.history = &history;
    LiveCatalog catalog(options);
    std::map<std::string, std::uint64_t> offer;
    for (int c = 0; c < 10; ++c) offer[column(c)] = c + 1;
    catalog.set_probe_offer("session", 2, offer);
    const auto send = [&](int c, std::uint64_t start, std::vector<float> values, std::vector<std::int64_t> steps) {
        catalog.retain_column("session", column(c), c + 1, start, values, steps);
    };
    const auto ordinary = [&](int step) {
        const std::vector<float> values(20, float(step));
        auto f = frame(name, step + 1, values, step);
        f.shape = {2, 10};
        catalog.apply(true, "session", {f});
        CHECK(catalog.step(id) == step);
        CHECK(catalog.read(id, {}).tensor.element(0) == float(step));
    };
    SUBCASE("empty or incomplete offers do not suppress either snapshot") {
        ordinary(0);
        ordinary(1);
        send(0, 0, {0}, {0});
        ordinary(2);
    }
    SUBCASE("partial columns join once and share the exact budget with the window") {
        for (int c = 0; c < 9; ++c) send(c, 0, {float(c), 10.f, 20.f, 30.f}, {0, 0, 7, 7});
        CHECK(history.window("probe", 0, 7).empty());
        send(9, 0, {9}, {0});
        CHECK(history.window("probe", 0, 7).empty());
        send(9, 1, {19, 29, 39}, {0, 7, 7});
        const auto kept = history.window("probe", 0, 7);
        REQUIRE(kept.size() == 2);
        CHECK(kept.front().first == 0);
        CHECK(kept.back().first == 7);
        CHECK(kept.front().second.element(9) == 9);
        CHECK(kept.back().second.element(19) == 39);
        CHECK(history.retained_bytes() == 2 * bytes);
        LiveCatalog::ViewFrame empty;
        empty.name = name;
        empty.kind = CALIPER_LIVE_KIND_HEATMAP;
        catalog.apply(true, "session", {empty});
        CHECK(catalog.step(id) == 7);
        CHECK(catalog.read(id, {}).tensor.element(19) == 39);
        ordinary(8);
    }
    SUBCASE("a prefix that arrives after the last snapshot invalidates the cached trace") {
        ordinary(7);
        const auto before = catalog.generation(id);
        auto held = catalog.served_state();
        for (int c = 0; c < 10; ++c) send(c, 0, {0, 0}, {0, 0});
        CHECK(catalog.generation(id) > before);
        CHECK(catalog.served_state() != held);
        CHECK(catalog.step(id) == 7);
        CHECK(catalog.read(id, {}).tensor.element(0) == 7);
        CHECK(kept_steps_of(history, "probe") == std::vector<std::int64_t>{0, 7});
    }
    SUBCASE("a rejected batch stays rejected across a smaller chunk of the same offer") {
        send(0, 0, {0, 0, 1, 1, 2, 2}, {0, 0, 1, 1, 2, 2});
        catalog.set_probe_offer("session", 2, offer);
        for (int c = 0; c < 10; ++c) send(c, 6, {3, 3}, {3, 3});
        CHECK(history.window("probe", 0, 3).empty());
        ordinary(4);
        CHECK_FALSE(warnings_of(catalog, id).empty());
    }
    SUBCASE("a replacement column cannot complete a matrix of the old group") {
        for (int c = 0; c < 9; ++c) send(c, 0, {0, 1}, {0, 0});
        offer[column(9)] = 100;
        catalog.set_probe_offer("session", 2, offer);
        catalog.retain_column("session", column(9), 100, 0, {2, 3}, {0, 0});
        CHECK(history.window("probe", 0, 0).empty());
        catalog.apply(false, {}, {});
        CHECK(history.retained_bytes() == 0);
    }
}
