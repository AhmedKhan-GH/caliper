// Tests of the resolved data of a panel: tensors after their transforms down a
// chain of `from`, columns and tables of catalog tables and `sql` sources, the
// table panel's columns option, the bounds on rows, cells and tensor sizes,
// and the sources the session cannot read yet.
#include <caliper_builder/session/history.h>
#include <caliper_builder/session/panel_data.h>
#include <caliper_builder/session/resolve.h>
#include <caliper_builder/session/session.h>
#include <caliper_builder/session/values.h>

#include <doctest/doctest.h>

#include "helpers.h"

#include <cstring>
#include <limits>
#include <map>

using namespace caliper_builder;
using namespace session_test;
using nlohmann::json;

namespace {

std::vector<double> values_of(const TensorData& t) {
    std::vector<double> out;
    for (uint64_t i = 0; i < t.numel(); ++i) out.push_back(t.element(i));
    return out;
}

struct Fixture {
    std::string ws;
    std::unique_ptr<Session> s;
    explicit Fixture(const std::string& name, ResolveLimits limits = {}) {
        ws = fresh_dir(name) + "/workspace";
        std::string csv = "step,loss,label\n";
        for (int i = 0; i < 10; ++i) csv += std::to_string(i) + "," + std::to_string(10 - i) + ".5,row" + std::to_string(i) + "\n";
        write_text(ws + "/data/metrics.csv", csv);
        // [2, 2, 3]: two layers of 2 x 3.
        write_safetensors_f32(ws + "/data/acts.safetensors", "x", {2, 2, 3}, {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12});
        SessionOptions options;
        options.registry.check_results = true;
        options.resolve = limits;
        auto opened = Session::open(ws, options);
        REQUIRE(opened.error.ok());
        s = std::move(opened.session);
        ok(*s, "data.import", {{"paths", {"data/metrics.csv", "data/acts.safetensors"}}});
        ok(*s, "blueprint.new");
    }
};

}  // namespace

TEST_CASE("a tensor binding resolves to the tensor after every transform down the chain") {
    Fixture f("tensor");
    ok(*f.s, "source.add", {{"id", "acts"}, {"catalog", "tensor:acts_x"},
                            {"transform", {{{"op", "slice"}, {"axis", 0}, {"index", 1}}}}});  // [[7,8,9],[10,11,12]]
    ok(*f.s, "source.add", {{"id", "mean"}, {"from", "acts"},
                            {"transform", {{{"op", "reduce"}, {"axis", 1}, {"fn", "mean"}}}}});  // [8, 11]
    ok(*f.s, "source.add", {{"id", "unit"}, {"from", "mean"}, {"transform", {{{"op", "normalise"}, {"mode", "minmax"}}}}});
    ok(*f.s, "panel.create", {{"id", "heat"}, {"primitive", "heatmap"}, {"bind", {{"values", "acts"}}}});
    ok(*f.s, "panel.create", {{"id", "line"}, {"primitive", "series"}, {"bind", {{"x", "mean"}, {"y", {"unit", "mean"}}}}});

    const PanelData heat = f.s->resolve("heat");
    REQUIRE_MESSAGE(heat.error.ok(), heat.error.message);
    REQUIRE(heat.slots.size() == 1);
    CHECK(heat.slots[0].kind == SlotData::Kind::tensor);
    CHECK(heat.slots[0].tensor.shape() == std::vector<int64_t>{2, 3});
    CHECK(values_of(heat.slots[0].tensor) == std::vector<double>{7, 8, 9, 10, 11, 12});

    const PanelData line = f.s->resolve("line");
    REQUIRE_MESSAGE(line.error.ok(), line.error.message);
    REQUIRE(line.slots.size() == 3);
    CHECK(line.slots[0].slot == "x");
    CHECK(values_of(line.slots[0].tensor) == std::vector<double>{8, 11});
    CHECK(line.slots[1].slot == "y");
    CHECK(line.slots[1].index == 0);
    CHECK(values_of(line.slots[1].tensor) == std::vector<double>{0, 1});
    CHECK(line.slots[2].index == 1);
    CHECK(line.slots[2].binding == "mean");
    const json summary = panel_data_summary(line);
    CHECK(summary["slots"][1]["values"] == json{0.0, 1.0});
}

TEST_CASE("columns and tables resolve through the store's bounded query") {
    Fixture f("table");
    ok(*f.s, "source.add", {{"id", "m"}, {"catalog", "table:metrics"}});
    ok(*f.s, "source.add", {{"id", "q"}, {"sql", "SELECT step * 2 AS twice, label FROM metrics WHERE step < 3 ORDER BY step"}});
    ok(*f.s, "source.add", {{"id", "alias"}, {"from", "m"}});
    ok(*f.s, "panel.create", {{"id", "line"}, {"primitive", "series"}, {"bind", {{"x", "m.step"}, {"y", {"m.loss"}}}}});
    ok(*f.s, "panel.create", {{"id", "alias"}, {"primitive", "histogram"}, {"bind", {{"values", "alias.loss"}}}});
    ok(*f.s, "panel.create", {{"id", "rows"}, {"primitive", "table"}, {"bind", {{"rows", "m"}}},
                              {"options", {{"columns", {"label", "step"}}}}});
    ok(*f.s, "panel.create", {{"id", "sql"}, {"primitive", "table"}, {"bind", {{"rows", "q"}}}});
    ok(*f.s, "panel.create", {{"id", "last"}, {"primitive", "text"}, {"bind", {{"value", "q.label"}}}});

    const PanelData line = f.s->resolve("line");
    REQUIRE_MESSAGE(line.error.ok(), line.error.message);
    REQUIRE(line.slots.size() == 2);
    CHECK(line.slots[0].kind == SlotData::Kind::column);
    CHECK(line.slots[0].columns[0].type == "BIGINT");
    CHECK(line.slots[0].values == json{0, 1, 2, 3, 4, 5, 6, 7, 8, 9});
    CHECK(line.slots[1].values[0] == 10.5);
    CHECK(line.slots[1].values[9] == 1.5);
    // A source derived with `from` reads its root's rows.
    const PanelData alias = f.s->resolve("alias");
    REQUIRE_MESSAGE(alias.error.ok(), alias.error.message);
    CHECK(alias.slots[0].values == line.slots[1].values);

    const PanelData rows = f.s->resolve("rows");
    REQUIRE(rows.error.ok());
    CHECK(rows.slots[0].kind == SlotData::Kind::table);
    REQUIRE(rows.slots[0].columns.size() == 2);
    CHECK(rows.slots[0].columns[0].name == "label");
    CHECK(rows.slots[0].values[2] == json{"row2", 2});

    const PanelData sql = f.s->resolve("sql");
    REQUIRE(sql.error.ok());
    CHECK(sql.slots[0].values == json{{0, "row0"}, {2, "row1"}, {4, "row2"}});
    const PanelData last = f.s->resolve("last");
    REQUIRE(last.error.ok());
    CHECK(last.slots[0].values == json{"row0", "row1", "row2"});
    CHECK(f.s->resolve("none").error.code == "panel.not_found");
}

TEST_CASE("the bounds cut rows and refuse a tensor that grows too large") {
    ResolveLimits limits;
    limits.max_rows = 4;
    limits.max_cells = 6;  // with two columns, three rows
    limits.max_tensor_bytes = 16;
    Fixture f("bounds", limits);
    ok(*f.s, "source.add", {{"id", "m"}, {"catalog", "table:metrics"}});
    ok(*f.s, "source.add", {{"id", "q"}, {"sql", "SELECT step, loss FROM metrics"}});
    ok(*f.s, "source.add", {{"id", "a"}, {"catalog", "tensor:acts_x"}, {"transform", {{{"op", "normalise"}, {"mode", "l2"}}}}});
    ok(*f.s, "panel.create", {{"id", "one"}, {"primitive", "series"}, {"bind", {{"y", "m.loss"}}}});
    ok(*f.s, "panel.create", {{"id", "two"}, {"primitive", "table"}, {"bind", {{"rows", "q"}}}});
    ok(*f.s, "panel.create", {{"id", "big"}, {"primitive", "histogram"}, {"bind", {{"values", "a"}}}});
    const PanelData one = f.s->resolve("one");
    REQUIRE(one.error.ok());
    CHECK(one.slots[0].values.size() == 4);
    CHECK(one.slots[0].truncated);
    const PanelData two = f.s->resolve("two");
    REQUIRE(two.error.ok());
    CHECK(two.slots[0].values.size() == 3);
    CHECK(two.slots[0].truncated);
    // A normalised f32 tensor of 12 elements is 48 bytes, past the 16 allowed.
    CHECK(f.s->resolve("big").error.code == "resolve.too_large");
}

TEST_CASE("sources the session cannot read answer clearly") {
    Fixture f("unavailable");
    ok(*f.s, "source.add", {{"id", "live"}, {"catalog", "live:attn.weights"}});
    ok(*f.s, "source.add", {{"id", "gone"}, {"catalog", "tensor:not_loaded"}});
    ok(*f.s, "source.add", {{"id", "bad"}, {"sql", "SELECT * FROM nowhere"}});
    ok(*f.s, "panel.create", {{"id", "a"}, {"primitive", "heatmap"}, {"bind", {{"values", "live"}}}});
    ok(*f.s, "panel.create", {{"id", "b"}, {"primitive", "heatmap"}, {"bind", {{"values", "gone"}}}});
    ok(*f.s, "panel.create", {{"id", "c"}, {"primitive", "table"}, {"bind", {{"rows", "bad"}}}});
    CHECK(f.s->resolve("a").error.code == "resolve.unavailable");
    CHECK(f.s->resolve("b").error.code == "catalog.not_found");
    CHECK(f.s->resolve("c").error.code == "resolve.query_failed");

    // Without an open blueprint there is nothing to resolve.
    ok(*f.s, "history.undo", {{"steps", 7}});
    CHECK(!f.s->open_blueprint());
    CHECK(f.s->resolve("a").error.code == "blueprint.no_open_blueprint");
}

TEST_CASE("resolve_panel follows a blueprint that the validator would refuse without looping") {
    Fixture f("cycle");
    blueprint::Blueprint s;
    blueprint::Source a;
    a.id = "a";
    a.from = "b";
    blueprint::Source b;
    b.id = "b";
    b.from = "a";
    s.sources = {a, b};
    blueprint::Panel p;
    p.id = "p";
    p.primitive = blueprint::Primitive::heatmap;
    p.bind["values"] = blueprint::SlotValue{{"a"}, false};
    s.panels = {p};
    CHECK(resolve_panel(s, "p", f.s->store()).error.code == "resolve.cycle");
    s.sources[1].from = "zz";
    CHECK(resolve_panel(s, "p", f.s->store()).error.code == "resolve.unknown_source");
}

// ---- the time cursor (design/instrument-interface.md, Latest at the Cursor
// and Window Step) -------------------------------------------------------------

namespace {

// A live view that the app serves: its newest value, a new generation on
// each put.
class LiveFake : public CatalogDataSource {
public:
    std::uint64_t generation(const std::string& id) override { return id == "live:act" ? gen : 0; }
    ServedData read(const std::string& id, const ServedRequest&) override {
        ServedData out;
        if (id != "live:act" || !newest.valid()) {
            out.error = Error("resolve.unavailable", "No data yet.");
            return out;
        }
        out.generation = gen;
        out.tensor = newest;
        out.step = stamp;
        return out;
    }
    void put(const TensorData& t) {
        newest = t;
        ++gen;
    }
    TensorData newest;
    std::optional<std::int64_t> stamp;
    std::uint64_t gen = 0;
};

TensorData row(float v, std::int64_t n = 2) {
    TensorResult r = TensorData::allocate(DType::f32, {n});
    REQUIRE(r.error.ok());
    for (std::int64_t i = 0; i < n; ++i) reinterpret_cast<float*>(r.tensor.mutable_data())[i] = v + float(i);
    return r.tensor;
}

const char* kCursorBlueprint = R"(caliper_blueprint = 4

[[source]]
id = "act"
catalog = "live:act"

[[source]]
id = "first"
from = "act"
transform = [{ op = "slice", axis = 0, index = 0 }]

[[source]]
id = "recent"
from = "act"
transform = [{ op = "window", steps = 2 }]

[[panel]]
id = "now"
primitive = "series"
bind = { y = "act" }

[[panel]]
id = "derived"
primitive = "text"
bind = { value = "first" }

[[panel]]
id = "trail"
primitive = "series"
bind = { y = "recent" }

[[panel]]
id = "world"
primitive = "scene"

[[panel.entity]]
path = "trail"
draw = "lines"
bind = { x = "recent.step", z = "recent.value" }

[[panel.entity]]
path = "flat"
draw = "surface"
bind = "act"
)";

}  // namespace

TEST_CASE("each panel shows the newest kept value at or before a held cursor") {
    const std::string ws = fresh_dir("resolve-cursor");
    StoreOpen opened = LoaderStore::open(ws);
    REQUIRE(opened.error.ok());
    LoaderStore& store = *opened.store;
    blueprint::ParseResult parsed = blueprint::parse_toml(kCursorBlueprint);
    INFO((parsed.diagnostics.empty() ? std::string() : parsed.diagnostics.front().message));
    REQUIRE(parsed.ok());
    const blueprint::Blueprint& s = parsed.blueprint;
    auto live = std::make_shared<LiveFake>();
    DataSources sources;
    sources.set(CatalogKind::live, live);
    StepHistory history;
    history.configure(s);
    for (int step : {10, 20, 30}) {
        history.append("live:act", step, row(float(step)));
        live->put(row(float(step)));
    }
    live->put(row(99));   // a newest value that no kept step holds yet

    ChainContext at_live{nullptr, &history, 30, true};
    PanelData d = resolve_panel(s, "now", store, {}, &sources, &at_live);
    REQUIRE(d.error.ok());
    CHECK(values_of(d.slots[0].tensor) == std::vector<double>{99, 100});
    CHECK_FALSE(d.slots[0].step);

    ChainContext held{nullptr, &history, 25, false};
    d = resolve_panel(s, "now", store, {}, &sources, &held);
    REQUIRE(d.error.ok());
    CHECK(values_of(d.slots[0].tensor) == std::vector<double>{20, 21});
    CHECK(d.slots[0].step == 20);
    // A source with `from` runs its own steps on the kept value.
    d = resolve_panel(s, "derived", store, {}, &sources, &held);
    REQUIRE(d.error.ok());
    CHECK(values_of(d.slots[0].tensor) == std::vector<double>{20});
    // panel.data says which step it shows.
    const json result = panel_data_result(s, resolve_panel(s, "now", store, {}, &sources, &held), 1);
    CHECK(result["data"]["cursor"]["step"] == 20);
    CHECK(result["data"]["cursor"]["live_only"] == false);

    // Before every kept step the panel shows its newest value: Live only.
    ChainContext early{nullptr, &history, 5, false};
    d = resolve_panel(s, "now", store, {}, &sources, &early);
    CHECK(values_of(d.slots[0].tensor) == std::vector<double>{99, 100});
    CHECK(d.slots[0].live_only);

    // A newer stamped publication cannot supply an earlier frame.
    live->stamp = 40;
    live->put(row(40));
    CHECK(resolve_panel(s, "now", store, {}, &sources, &early).error.code == "resolve.unavailable");
    // A retained raw view can supply that frame, including a derived source.
    auto raw_only = s;
    raw_only.sources.front().history = 0;
    StepHistory raw_history;
    raw_history.configure(raw_only);
    raw_history.append_view("live:act", 4, row(4));
    ChainContext raw_cursor{nullptr, &raw_history, 5, false};
    d = resolve_panel(raw_only, "derived", store, {}, &sources, &raw_cursor);
    REQUIRE(d.error.ok());
    REQUIRE(d.slots.size() == 1);
    CHECK(values_of(d.slots[0].tensor) == std::vector<double>{4});
    CHECK(d.slots[0].snapshot_step == 4);
    // Rule G1: a source that keeps no history has no older copy, so before its first raw copy a held
    // cursor shows its newest publication, and the gate counts that source in range.
    ChainContext before_raw{nullptr, &raw_history, 3, false};
    d = resolve_panel(raw_only, "derived", store, {}, &sources, &before_raw);
    REQUIRE(d.error.ok());
    REQUIRE(d.slots.size() == 1);
    CHECK(values_of(d.slots[0].tensor) == std::vector<double>{40});
    CHECK(d.slots[0].snapshot_step == 40);
    REQUIRE(d.sources.size() == 1);
    CHECK(d.sources[0].no_history);
    CHECK(caliper::source_gate(d.sources, 3).complete());
    const auto newest_only = panel_data_result(raw_only, d, 2);
    CHECK(newest_only["data"]["bound_sources"][0]["no_history"] == true);

    // The generation follows a held cursor, and panel_generation() agrees.
    const std::uint64_t g25 = resolve_panel(s, "now", store, {}, &sources, &held).generation;
    ChainContext held2{nullptr, &history, 10, false};
    const std::uint64_t g10 = resolve_panel(s, "now", store, {}, &sources, &held2).generation;
    CHECK(g25 != g10);
    CHECK(panel_generation(s, "now", sources, &held) == g25);
    CHECK(panel_generation(s, "now", sources, &at_live) == panel_generation(s, "now", sources));
}

TEST_CASE("an implicit series reads recent raw steps after a declared source closes") {
    StoreOpen opened = LoaderStore::open(fresh_dir("resolve-series-switch"));
    REQUIRE(opened.error.ok());
    const blueprint::ParseResult parsed = blueprint::parse_toml(kCursorBlueprint);
    REQUIRE(parsed.ok());
    const auto& implicit = parsed.blueprint;
    auto declared = implicit;
    declared.sources.front().history = 4096;

    DataSources sources;
    sources.set(CatalogKind::live, std::make_shared<LiveFake>());
    StepHistory history;
    history.configure(declared, "declared");
    history.sync_series("live:act", 4, {262}, {262.0f}, 0, history.epoch());
    REQUIRE(history.at("act", 262));

    history.configure(implicit, "implicit");
    history.sync_series("live:act", 4, {262, 398, 399}, {262.0f, 398.0f, 399.0f}, 1, history.epoch());
    const auto raw = history.at("live:act", 398);
    REQUIRE(raw);
    CHECK(raw->first == 398);
    CHECK(raw->second.element(0) == 398);

    const ChainContext held{nullptr, &history, 398, false};
    const PanelData panel = resolve_panel(implicit, "now", *opened.store, {}, &sources, &held);
    REQUIRE(panel.error.ok());
    REQUIRE(panel.slots.size() == 1);
    REQUIRE(panel.slots[0].snapshot_step);
    CHECK(*panel.slots[0].snapshot_step == 398);
    REQUIRE(panel.slots[0].tensor.numel() == 1);
    CHECK(panel.slots[0].tensor.element(0) == 398);

    history.configure(declared, "declared");
    const auto restored = history.window("act", 0, 399);
    REQUIRE(restored.size() == 3);
    CHECK(restored.front().first == 262);
    CHECK(restored[1].first == 398);
    CHECK(restored.back().first == 399);
}

TEST_CASE("a window stacks the kept steps up to the cursor with the step of each row") {
    const std::string ws = fresh_dir("resolve-window");
    StoreOpen opened = LoaderStore::open(ws);
    REQUIRE(opened.error.ok());
    blueprint::ParseResult parsed = blueprint::parse_toml(kCursorBlueprint);
    REQUIRE(parsed.ok());
    const blueprint::Blueprint& s = parsed.blueprint;
    auto live = std::make_shared<LiveFake>();
    DataSources sources;
    sources.set(CatalogKind::live, live);
    StepHistory history;
    history.configure(s);
    for (int step : {10, 20, 30}) {
        history.append("live:act", step, row(float(step)));
        live->put(row(float(step)));
    }
    ChainContext at_live{nullptr, &history, 30, true};
    PanelData d = resolve_panel(s, "trail", *opened.store, {}, &sources, &at_live);
    REQUIRE(d.error.ok());
    CHECK(d.slots[0].tensor.shape() == std::vector<std::int64_t>{2, 2});
    CHECK(values_of(d.slots[0].steps) == std::vector<double>{20, 30});
    CHECK(d.slots[0].snapshot_step == 30);
    CHECK(caliper::source_gate(d.sources).step == 30);

    ChainContext held{nullptr, &history, 20, false};
    d = resolve_panel(s, "trail", *opened.store, {}, &sources, &held);
    REQUIRE(d.error.ok());
    CHECK(values_of(d.slots[0].steps) == std::vector<double>{10, 20});
    CHECK(d.slots[0].snapshot_step == 20);
    CHECK(values_of(d.slots[0].tensor) == std::vector<double>{10, 11, 20, 21});

    // The entities of a scene panel bind the window's columns; a tensor
    // source without an operator gives no geometry.
    d = resolve_panel(s, "world", *opened.store, {}, &sources, &held);
    REQUIRE(d.error.ok());
    REQUIRE(d.entities.size() == 2);
    CHECK(d.entities[0].path == "trail");
    CHECK(d.entities[0].error.ok());
    REQUIRE(d.entities[0].slots.size() == 2);
    CHECK(d.entities[0].slots[0].slot == "x");
    CHECK(values_of(d.entities[0].slots[0].tensor) == std::vector<double>{10, 20});
    CHECK(d.entities[0].slots[1].slot == "z");
    CHECK(d.entities[0].slots[1].tensor.shape() == std::vector<std::int64_t>{2, 2});
    CHECK(d.entities[1].error.code == "entity.shape");
    CHECK(d.generation != 0);

    // A window with no kept step up to the cursor is not available yet.
    StepHistory empty;
    empty.configure(s);
    ChainContext none{nullptr, &empty, 0, true};
    CHECK(resolve_panel(s, "trail", *opened.store, {}, &sources, &none).error.code == "resolve.unavailable");
}

TEST_CASE("the loading gate resolves a live history window and a slower snapshot at their own cadences") {
    StoreOpen opened = LoaderStore::open(fresh_dir("resolve-aligned-window"));
    REQUIRE(opened.error.ok());
    auto parsed = blueprint::parse_toml(kCursorBlueprint);
    REQUIRE(parsed.ok());
    auto& bp = parsed.blueprint;
    blueprint::Panel pair;
    pair.id = "pair";
    pair.primitive = blueprint::Primitive::ui;
    pair.bind["latest"] = blueprint::SlotValue{{"act"}, false};
    pair.bind["window"] = blueprint::SlotValue{{"recent"}, false};
    bp.panels.push_back(pair);
    auto live = std::make_shared<LiveFake>();
    live->stamp = 20;
    live->put(row(20));
    DataSources sources;
    sources.set(CatalogKind::live, live);
    StepHistory history;
    history.configure(bp);
    for (int step : {10, 20, 30}) history.append("live:act", step, row(float(step)));
    ChainContext at_live{nullptr, &history, 30, true};
    const auto data = resolve_panel(bp, "pair", *opened.store, {}, &sources, &at_live);
    REQUIRE(data.error.ok());
    REQUIRE(data.slots.size() == 2);
    CHECK(caliper::source_gate(data.sources).complete());
    CHECK(caliper::source_gate(data.sources).step == 30);
    CHECK(values_of(data.slots[0].tensor) == std::vector<double>{20, 21});
    CHECK(data.slots[0].snapshot_step == 20);
    // `recent` uses a 2-step window over history {10, 20, 30} at live cursor 30.
    CHECK(values_of(data.slots[1].steps) == std::vector<double>{20, 30});
    CHECK_FALSE(data.slots[0].step.has_value());
    CHECK_FALSE(data.slots[0].live_only);
    CHECK(data.generation == panel_generation(bp, "pair", sources, &at_live));
    CHECK(panel_data_result(bp, data, 1)["data"]["cursor"]["step"].is_null());
    CHECK(at_live.cursor_live);
}

TEST_CASE("a UI panel can keep its complete frame across a gap before the first retained sample") {
    StoreOpen opened = LoaderStore::open(fresh_dir("resolve-ui-history-gap"));
    REQUIRE(opened.error.ok());
    auto parsed = blueprint::parse_toml(kCursorBlueprint);
    REQUIRE(parsed.ok());
    auto& spec = parsed.blueprint;
    for (auto& panel : spec.panels) {
        if (panel.id == "now" || panel.id == "trail") panel.primitive = blueprint::Primitive::ui;
    }

    auto live = std::make_shared<LiveFake>();
    live->stamp = 10;
    live->put(row(10));
    DataSources sources;
    sources.set(CatalogKind::live, live);
    StepHistory history;
    history.configure(spec);
    history.append("live:act", 10, row(10));

    for (const char* panel : {"now", "trail"}) {
        ChainContext cursor{nullptr, &history, 0, false};
        const auto gap = resolve_panel(spec, panel, *opened.store, {}, &sources, &cursor);
        REQUIRE(gap.error.ok());
        const auto waiting = caliper::source_gate(gap.sources);
        CHECK_FALSE(waiting.complete());
        CHECK_FALSE(waiting.unavailable);

        cursor.cursor_step = 10;
        const auto complete = resolve_panel(spec, panel, *opened.store, {}, &sources, &cursor);
        REQUIRE(complete.error.ok());
        const auto ready = caliper::source_gate(complete.sources);
        CHECK(ready.complete());
        CHECK(ready.step == 10);
    }
}

TEST_CASE("a fixed window cursor can use a direct live input without a stamp") {
    StoreOpen opened = LoaderStore::open(fresh_dir("resolve-ui-unstamped-direct"));
    REQUIRE(opened.error.ok());
    const auto parsed = blueprint::parse_toml(R"(caliper_blueprint = 4

[[source]]
id = "probe"
catalog = "live:probe"

[[source]]
id = "trajectory"
from = "probe"
transform = [{ op = "window", steps = 2 }]

[[source]]
id = "detail"
catalog = "live:act"
history = 8

[[panel]]
id = "view"
primitive = "ui"
bind = { trajectory = "trajectory", detail = "detail" }
)");
    REQUIRE(parsed.ok());
    auto live = std::make_shared<LiveFake>();
    live->put(row(3));
    DataSources sources;
    sources.set(CatalogKind::live, live);
    StepHistory history;
    history.configure(parsed.blueprint);
    history.append_view("live:probe", 10, row(10));
    history.append_view("live:probe", 20, row(20));
    CursorState requested = history.cursor();
    requested.step = 10;
    requested.live = false;
    const ChainContext held{nullptr, &history, 10, false};
    const auto legacy = resolve_panel(parsed.blueprint, "view", *opened.store, {}, &sources, &held);
    CHECK(caliper::source_gate(legacy.sources, 10).complete());
    REQUIRE(legacy.slots.size() == 2);
    CHECK(legacy.slots.front().slot == "detail");
    CHECK_FALSE(legacy.slots.front().snapshot_step);
    CHECK(values_of(legacy.slots.front().tensor) == std::vector<double>{3, 4});
    CHECK(history.kept_steps() == std::vector<std::int64_t>{10, 20});
    CHECK(history.set_cursor(requested).step == 10);

    live->stamp = 20;
    live->put(row(20));
    const auto future = resolve_panel(parsed.blueprint, "view", *opened.store, {}, &sources, &held);
    CHECK(caliper::source_gate(future.sources, 10).missing == "detail");
    history.append_view("live:act", 20, row(20));
    CHECK(history.kept_steps() == std::vector<std::int64_t>{20});
    CHECK(history.set_cursor(requested).step == 20);

    StepHistory empty_window;
    empty_window.configure(parsed.blueprint);
    empty_window.append_view("live:act", 20, row(20));
    CHECK(empty_window.kept_steps().empty());
    CHECK(empty_window.set_cursor(requested).live);
}

TEST_CASE("the loading gate accepts mixed cadences, holds pending sources, and skips on-demand eval sources") {
    class LivePair final : public CatalogDataSource {
    public:
        std::map<std::string, ServedData> values;
        std::uint64_t generation(const std::string& id) override {
            const auto it = values.find(id);
            return it == values.end() ? 0 : it->second.generation;
        }
        ServedData read(const std::string& id, const ServedRequest&) override {
            const auto it = values.find(id);
            if (it != values.end()) return it->second;
            ServedData missing;
            missing.error = Error("resolve.unavailable", "missing " + id);
            return missing;
        }
    };
    StoreOpen opened = LoaderStore::open(fresh_dir("resolve-common-stamp"));
    REQUIRE(opened.error.ok());
    blueprint::Blueprint bp;
    auto live = std::make_shared<LivePair>();
    for (const auto& [id, step] : std::map<std::string, int>{{"a", 20}, {"b", 30}}) {
        blueprint::Source source;
        source.id = id;
        source.catalog = "live:" + id;
        bp.sources.push_back(source);
        ServedData value;
        value.tensor = row(float(step));
        value.step = step;
        value.generation = 1;
        live->values[*source.catalog] = value;
    }
    blueprint::Source eval_src;
    eval_src.id = "eval_probs";
    eval_src.catalog = "live:eval.probs";
    bp.sources.push_back(eval_src);

    blueprint::Source prog_src;
    prog_src.id = "probe_logits";
    prog_src.catalog = "live:program.probe_logits";
    prog_src.history = 16;
    bp.sources.push_back(prog_src);

    blueprint::Source prog_win;
    prog_win.id = "probe_trail";
    prog_win.from = "probe_logits";
    blueprint::Transform win;
    win.op = blueprint::TransformOp::window;
    win.steps = 8;
    prog_win.transforms.push_back(win);
    bp.sources.push_back(prog_win);

    blueprint::Source stray_prog;
    stray_prog.id = "stray_prog";
    stray_prog.catalog = "live:program.stray";
    bp.sources.push_back(stray_prog);

    blueprint::Program producer;
    producer.id = "probe_logits";
    bp.programs.push_back(producer);

    blueprint::Panel panel;
    panel.id = "pair";
    panel.primitive = blueprint::Primitive::ui;
    panel.bind["a"].bindings = {"a"};
    panel.bind["b"].bindings = {"b"};
    bp.panels.push_back(panel);

    blueprint::Panel with_eval;
    with_eval.id = "with_eval";
    with_eval.primitive = blueprint::Primitive::ui;
    with_eval.bind["a"].bindings = {"a"};
    with_eval.bind["probs"].bindings = {"eval_probs"};
    bp.panels.push_back(with_eval);

    blueprint::Panel warmup;
    warmup.id = "warmup";
    warmup.primitive = blueprint::Primitive::ui;
    warmup.bind["logits"].bindings = {"probe_logits"};
    warmup.bind["trail"].bindings = {"probe_trail"};
    bp.panels.push_back(warmup);

    blueprint::Panel undeclared;
    undeclared.id = "undeclared";
    undeclared.primitive = blueprint::Primitive::ui;
    undeclared.bind["stray"].bindings = {"stray_prog"};
    bp.panels.push_back(undeclared);

    DataSources sources;
    sources.set(CatalogKind::live, live);
    StepHistory history;
    history.configure(bp);
    ChainContext current{nullptr, &history, 30, true};

    // Mixed cadences (a@20, b@30) are complete at max step 30.
    const auto mixed = resolve_panel(bp, "pair", *opened.store, {}, &sources, &current);
    REQUIRE(mixed.error.ok());
    const auto mixed_gate = caliper::source_gate(mixed.sources);
    CHECK(mixed_gate.complete());
    CHECK(mixed_gate.ready == 2);
    CHECK(mixed_gate.total == 2);
    CHECK(mixed_gate.step == 30);
    REQUIRE(mixed.slots.size() == 2);
    CHECK(values_of(mixed.slots[0].tensor) == std::vector<double>{20, 21});
    CHECK(values_of(mixed.slots[1].tensor) == std::vector<double>{30, 31});

    // An unpopulated live:eval.* source on a ui panel is on-demand and does not block.
    const auto eval_panel = resolve_panel(bp, "with_eval", *opened.store, {}, &sources, &current);
    REQUIRE(eval_panel.error.ok());
    REQUIRE(eval_panel.sources.size() == 2);
    CHECK(eval_panel.sources[1].on_demand);
    const auto eval_gate = caliper::source_gate(eval_panel.sources);
    CHECK(eval_gate.complete());
    CHECK_FALSE(eval_gate.unavailable);

    // The piece can request an evaluation while the only result is in the cursor's future.
    live->values["live:eval.probs"] = live->values["live:b"];
    // An evaluation reply stamped after a held cursor does not hold the panel: it answers the present model.
    const auto replied = resolve_panel(bp, "with_eval", *opened.store, {}, &sources, &current);
    REQUIRE(replied.error.ok());
    REQUIRE(replied.sources.size() == 2);
    REQUIRE(replied.sources[1].on_demand);
    // The reply has no time axis, so it gives the gate no step (its data holds the model step).
    REQUIRE_FALSE(replied.sources[1].step.has_value());
    const auto replied_gate = caliper::source_gate(replied.sources, 20);
    CHECK(replied_gate.complete());
    CHECK(replied_gate.step == 20);
    // At the held cursor the panel reads that reply, the newest one, because the source states no history.
    const ChainContext held{nullptr, &history, 20, false};
    const auto before_eval = resolve_panel(bp, "with_eval", *opened.store, {}, &sources, &held);
    REQUIRE(before_eval.error.ok());
    REQUIRE(before_eval.slots.size() == 2);
    CHECK(before_eval.slots[0].slot == "a");
    CHECK(before_eval.slots[1].slot == "probs");
    CHECK(values_of(before_eval.slots[1].tensor) == std::vector<double>{30, 31});
    CHECK(caliper::source_gate(before_eval.sources).complete());

    // A pending live source keeps complete() false without marking unavailable.
    ServedData waiting_value;
    waiting_value.error = Error("resolve.waiting", "waiting for first snapshot");
    live->values["live:b"] = waiting_value;
    const auto waiting = resolve_panel(bp, "pair", *opened.store, {}, &sources, &current);
    REQUIRE(waiting.error.ok());
    const auto waiting_gate = caliper::source_gate(waiting.sources);
    CHECK_FALSE(waiting_gate.complete());
    CHECK_FALSE(waiting_gate.unavailable);
    CHECK(waiting_gate.ready == 1);
    CHECK(waiting_gate.total == 2);

    // A declared producer program and its window stay pending during warmup; an undeclared program is unavailable.
    live->values["live:program.probe_logits"] = waiting_value;
    live->values["live:program.stray"] = waiting_value;
    const auto warm = resolve_panel(bp, "warmup", *opened.store, {}, &sources, &current);
    REQUIRE(warm.error.ok());
    const auto warm_gate = caliper::source_gate(warm.sources);
    CHECK_FALSE(warm_gate.complete());
    CHECK_FALSE(warm_gate.unavailable);
    CHECK(warm_gate.ready == 0);
    CHECK(warm_gate.total == 2);
    const auto bad = resolve_panel(bp, "undeclared", *opened.store, {}, &sources, &current);
    REQUIRE(bad.error.ok());
    const auto bad_gate = caliper::source_gate(bad.sources);
    CHECK_FALSE(bad_gate.complete());
    CHECK(bad_gate.unavailable);
    CHECK(current.cursor_live);
}

namespace {

// The live views of a run as the app holds them: the newest copy of each
// view, and each snapshot also kept in the step history, as LiveCatalog does.
struct LiveRun final : public CatalogDataSource {
    std::map<std::string, ServedData> newest;
    StepHistory* history = nullptr;
    std::uint64_t serial = 0;
    std::uint64_t generation(const std::string& id) override {
        const auto it = newest.find(id);
        return it == newest.end() ? 0 : it->second.generation;
    }
    ServedData read(const std::string& id, const ServedRequest&) override {
        const auto it = newest.find(id);
        if (it != newest.end()) return it->second;
        ServedData missing;
        missing.error = Error("resolve.unavailable", "No data for " + id + ".");
        return missing;
    }
    void publish(const std::string& id, std::int64_t step, const TensorData& value) {
        ServedData d;
        d.tensor = value;
        d.step = step;
        d.generation = ++serial;
        newest[id] = d;
        history->append_view(id, step, value);
    }
};

// A scores reply of one row: the tag, the model step and two scores.
TensorData scores_reply(float tag, float step) {
    TensorResult r = TensorData::allocate(DType::f32, {1, 4});
    REQUIRE(r.error.ok());
    float* p = reinterpret_cast<float*>(r.tensor.mutable_data());
    p[0] = tag;
    p[1] = step;
    p[2] = -0.1f;
    p[3] = -2.3f;
    return r.tensor;
}

const char* kEvaluationBlueprint = R"(caliper_blueprint = 4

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

[[source]]
id = "eval_probs"
catalog = "live:eval.probs"

[[panel]]
id = "scores"
primitive = "ui"
bind = { accuracy = "accuracy", eval_reply = "eval_reply", eval_recorded = "eval_recorded", eval_probs = "eval_probs" }
)";

const SlotData* slot_named(const PanelData& d, const std::string& name) {
    for (const SlotData& s : d.slots)
        if (s.slot == name) return &s;
    return nullptr;
}

}  // namespace

// An evaluation answers the present model, so a panel reads the newest reply
// of an evaluation source that states no history at a held cursor: a piece
// that asks while the cursor is held must see its answer
// (docs/development/ui-pieces.md, Scores Reply). A source that states
// `history` keeps the replies by step and reads the one at the cursor
// (docs/builder/time-cursor.md).
TEST_CASE("a held cursor reads the newest evaluation reply, also one stamped after the cursor") {
    StoreOpen opened = LoaderStore::open(fresh_dir("resolve-eval-held"));
    REQUIRE(opened.error.ok());
    const blueprint::ParseResult parsed = blueprint::parse_toml(kEvaluationBlueprint);
    REQUIRE(parsed.ok());
    const blueprint::Blueprint& bp = parsed.blueprint;
    StepHistory history;
    history.configure(bp);
    auto live = std::make_shared<LiveRun>();
    live->history = &history;
    DataSources sources;
    sources.set(CatalogKind::live, live);

    // Training reaches step 30 with one evaluation at step 20.
    for (int step : {10, 20, 30}) live->publish("live:accuracy", step, row(float(step)));
    live->publish("live:eval.reply", 20, scores_reply(1, 20));
    live->publish("live:eval.probs", 20, row(0.5f));

    // The person holds the cursor at step 20, and the run goes on to step 48.
    CursorState hold;
    hold.live = false;
    hold.step = 20;
    REQUIRE(history.set_cursor(hold).step == 20);
    for (int step : {40, 48}) live->publish("live:accuracy", step, row(float(step)));

    // The piece asks again; the run answers at its present step 48.
    live->publish("live:eval.reply", 48, scores_reply(2, 48));
    live->publish("live:eval.probs", 48, row(0.75f));

    const ChainContext held{nullptr, &history, history.cursor().step, history.cursor().live};
    REQUIRE_FALSE(held.cursor_live);
    const PanelData d = resolve_panel(bp, "scores", *opened.store, {}, &sources, &held);
    REQUIRE(d.error.ok());
    CHECK(caliper::source_gate(d.sources, held.cursor_step).complete());
    // The training source stays at the cursor.
    const SlotData* accuracy = slot_named(d, "accuracy");
    REQUIRE(accuracy);
    CHECK(values_of(accuracy->tensor) == std::vector<double>{20, 21});
    // Every evaluation source without history gives its newest reply.
    const SlotData* reply = slot_named(d, "eval_reply");
    REQUIRE(reply);
    CHECK(values_of(reply->tensor).front() == 2);
    CHECK(reply->snapshot_step == 48);
    CHECK(reply->live_only);
    CHECK(panel_data_result(bp, d, 1)["data"]["cursor"]["live_only"] == true);
    const SlotData* probs = slot_named(d, "eval_probs");
    REQUIRE(probs);
    CHECK(values_of(probs->tensor) == std::vector<double>{0.75, 1.75});
    // The same view with a stated history gives the reply kept at the cursor.
    const SlotData* recorded = slot_named(d, "eval_recorded");
    REQUIRE(recorded);
    CHECK(values_of(recorded->tensor).front() == 1);
    CHECK(recorded->step == 20);
    // The newest reply gives the gate no step, so the panel shows the
    // cursor's step, also to the browser, which drops a frame after the cursor.
    for (const caliper::BoundSource& b : d.sources)
        if (b.slot == "eval_reply" || b.slot == "eval_probs") CHECK_FALSE(b.step.has_value());
    CHECK(caliper::source_gate(d.sources).step == 20);
    CHECK(panel_data_result(bp, d, 1)["source_gate"]["step"] == 20);
    // Only the source that states history keeps steps.
    std::vector<std::string> kept;
    for (const KeptSource& k : history.kept()) kept.push_back(k.id);
    CHECK(kept == std::vector<std::string>{"accuracy", "eval_recorded"});

    // A cursor held before every kept reply also reads the newest one.
    hold.step = 10;
    REQUIRE(history.set_cursor(hold).step == 10);
    const ChainContext early{nullptr, &history, history.cursor().step, history.cursor().live};
    const PanelData e = resolve_panel(bp, "scores", *opened.store, {}, &sources, &early);
    REQUIRE(e.error.ok());
    reply = slot_named(e, "eval_reply");
    REQUIRE(reply);
    CHECK(values_of(reply->tensor).front() == 2);
    // The recorded source has no reply at or before step 10 to show.
    CHECK_FALSE(slot_named(e, "eval_recorded"));
    CHECK(caliper::source_gate(e.sources, early.cursor_step).complete());

    // A live cursor reads the same reply. It gives the gate no step at a
    // live cursor either, so that a move from live to held changes no shown
    // step through it; the source with a stated history keeps its step.
    const ChainContext live_cursor{nullptr, &history, 48, true};
    const PanelData l = resolve_panel(bp, "scores", *opened.store, {}, &sources, &live_cursor);
    REQUIRE(l.error.ok());
    reply = slot_named(l, "eval_reply");
    REQUIRE(reply);
    CHECK(values_of(reply->tensor).front() == 2);
    CHECK(reply->snapshot_step == 48);
    CHECK_FALSE(reply->live_only);
    for (const caliper::BoundSource& b : l.sources) {
        if (b.slot == "eval_reply" || b.slot == "eval_probs") CHECK_FALSE(b.step.has_value());
        if (b.slot == "eval_recorded") CHECK(b.step == 48);
    }
    CHECK(caliper::source_gate(l.sources).step == 48);
}

// A window whose steps read a state stops with resolve.out_of_range for a
// value outside 1 to 65,536, and never erases past the stacked steps.
TEST_CASE("a window whose steps read a state refuses a value outside the range of steps") {
    const std::string ws = fresh_dir("resolve-window-range");
    StoreOpen opened = LoaderStore::open(ws);
    REQUIRE(opened.error.ok());
    blueprint::ParseResult parsed = blueprint::parse_toml(R"(caliper_blueprint = 4

[[state]]
id = "n"
type = "integer"

[[source]]
id = "act"
catalog = "live:act"

[[source]]
id = "recent"
from = "act"
transform = [{ op = "window", steps = { state = "n" } }]

[[panel]]
id = "trail"
primitive = "series"
bind = { y = "recent" }
)");
    INFO((parsed.diagnostics.empty() ? std::string() : parsed.diagnostics.front().message));
    REQUIRE(parsed.ok());
    const blueprint::Blueprint& s = parsed.blueprint;
    auto live = std::make_shared<LiveFake>();
    DataSources sources;
    sources.set(CatalogKind::live, live);
    StepHistory history;
    history.configure(s);
    for (int step : {10, 20, 30}) {
        history.append("live:act", step, row(float(step)));
        live->put(row(float(step)));
    }
    ValueStore values;
    values.reset(s);
    const ChainContext ctx{&values, &history, 30, true};

    REQUIRE(values.set_state("n", 2, "test", CommandOrigin::ui, nullptr).ok());
    PanelData d = resolve_panel(s, "trail", *opened.store, {}, &sources, &ctx);
    REQUIRE_MESSAGE(d.error.ok(), d.error.message);
    CHECK(values_of(d.slots[0].steps) == std::vector<double>{20, 30});
    for (const json bad : {json(-3), json(0), json(65537), json(std::numeric_limits<std::int64_t>::min())}) {
        INFO(bad.dump());
        REQUIRE(values.set_state("n", bad, "test", CommandOrigin::ui, nullptr).ok());
        d = resolve_panel(s, "trail", *opened.store, {}, &sources, &ctx);
        CHECK(d.error.code == "resolve.out_of_range");
        CHECK(d.error.where == "source recent, transform[0]");
    }
    REQUIRE(values.set_state("n", 1, "test", CommandOrigin::ui, nullptr).ok());
    d = resolve_panel(s, "trail", *opened.store, {}, &sources, &ctx);
    REQUIRE(d.error.ok());
    CHECK(values_of(d.slots[0].steps) == std::vector<double>{30});
}

// The arrays of one panel stop at 64 MiB, counted as float32 values in
// entity order before the app stages any: the entity that passes the limit
// has entity.limit, which names it, and the entities before it resolve.
TEST_CASE("the arrays of one panel stop at 64 MiB, at the entity that passes the limit") {
    const std::string ws = fresh_dir("resolve-panel-arrays");
    StoreOpen opened = LoaderStore::open(ws);
    REQUIRE(opened.error.ok());
    std::string text = "caliper_blueprint = 4\n[[source]]\nid = \"cloud\"\ncatalog = \"live:act\"\n"
                       "[[panel]]\nid = \"world\"\nprimitive = \"scene\"\n";
    for (int k = 1; k <= 6; ++k)
        text += "[[panel.entity]]\npath = \"e" + std::to_string(k) +
                "\"\ndraw = \"points\"\nbind = { positions = \"cloud\" }\n";
    blueprint::ParseResult parsed = blueprint::parse_toml(text);
    INFO((parsed.diagnostics.empty() ? std::string() : parsed.diagnostics.front().message));
    REQUIRE(parsed.ok());
    auto live = std::make_shared<LiveFake>();
    DataSources sources;
    sources.set(CatalogKind::live, live);
    // 1,048,576 points of 3 values: 12 MiB as float32, one block shared by the six entities.
    TensorResult cloud = TensorData::allocate(DType::f32, {blueprint::limits::kEntityItems, 3});
    REQUIRE(cloud.error.ok());
    std::memset(cloud.tensor.mutable_data(), 0, cloud.tensor.nbytes());
    live->put(cloud.tensor);

    const PanelData d = resolve_panel(parsed.blueprint, "world", *opened.store, {}, &sources);
    REQUIRE(d.error.ok());
    REQUIRE(d.entities.size() == 6);
    for (int k = 0; k < 5; ++k) {
        INFO(k);
        CHECK(d.entities[size_t(k)].error.ok());
        CHECK(d.entities[size_t(k)].slots.size() == 1);
    }
    CHECK(d.entities[5].error.code == "entity.limit");
    CHECK(d.entities[5].error.where == "e6");
    CHECK(d.entities[5].error.message.find("e6") != std::string::npos);
    CHECK(d.entities[5].error.message.find("world") != std::string::npos);
    CHECK(d.entities[5].slots.empty());
}

TEST_CASE("the generation of a tensor slot does not change when the selected slice changes at the same step") {
    // A selection of another digit changes the slice that a source serves, and the piece cannot tell the new slice
    // from the old one by the generation, because the generation is the one of the served root source.
    const std::string ws = fresh_dir("resolve-slice-generation");
    StoreOpen opened = LoaderStore::open(ws);
    REQUIRE(opened.error.ok());
    LoaderStore& store = *opened.store;
    blueprint::ParseResult parsed = blueprint::parse_toml(R"(caliper_blueprint = 4

[[state]]
id = "pick"
type = "integer"
default = 0
min = 0
max = 1

[[source]]
id = "act"
catalog = "live:act"

[[source]]
id = "chosen"
from = "act"
  [[source.transform]]
  op = "slice"
  axis = 0
  index = { state = "pick" }

[[panel]]
id = "one"
primitive = "text"
bind = { value = "chosen" }
)");
    INFO((parsed.diagnostics.empty() ? std::string() : parsed.diagnostics.front().message));
    REQUIRE(parsed.ok());
    const blueprint::Blueprint& s = parsed.blueprint;
    auto live = std::make_shared<LiveFake>();
    DataSources sources;
    sources.set(CatalogKind::live, live);
    live->put(row(10));   // [10, 11]
    ValueStore values;
    values.reset(s);
    ChainContext at_live{&values, nullptr, 0, true};
    PanelData first = resolve_panel(s, "one", store, {}, &sources, &at_live);
    REQUIRE(first.error.ok());
    CHECK(values_of(first.slots[0].tensor) == std::vector<double>{10});
    REQUIRE(values.set_state("pick", 1, "test", CommandOrigin::ui, nullptr).ok());
    PanelData second = resolve_panel(s, "one", store, {}, &sources, &at_live);
    REQUIRE(second.error.ok());
    CHECK(values_of(second.slots[0].tensor) == std::vector<double>{11});          // the slice changed
    CHECK(second.slots[0].generation == first.slots[0].generation);              // the slot generation did not
}

// A keyed scores request replies in eval.reply.<key>; every place that knows an evaluation source by its
// name (caliper::is_on_demand_catalog) treats that view as it treats eval.reply. This is a guard, not a
// proof of new behavior: it passes before keys too, because the predicate matches the prefix live:eval.,
// and it fails if an exact name check of eval.reply comes in.
TEST_CASE("guard: a keyed evaluation reply is on demand and in range at a held cursor, as eval.reply is") {
    class LiveReplies final : public CatalogDataSource {
    public:
        std::map<std::string, ServedData> values;
        std::uint64_t generation(const std::string& id) override { return values.count(id) ? 1 : 0; }
        ServedData read(const std::string& id, const ServedRequest&) override {
            const auto it = values.find(id);
            if (it != values.end()) return it->second;
            ServedData missing;
            missing.error = Error("resolve.unavailable", "missing " + id);
            return missing;
        }
    };
    StoreOpen opened = LoaderStore::open(fresh_dir("resolve-keyed-reply"));
    REQUIRE(opened.error.ok());
    // The panel states of each view, before and after its reply: the bound source and its state in the gate.
    using States = std::vector<std::pair<caliper::SourceState, caliper::SourceState>>;
    std::map<std::string, States> states;
    for (const char* catalog : {"live:eval.reply", "live:eval.reply.scan", "live:eval.reply.a.b-c_1"}) {
        INFO(catalog);
        CHECK(caliper::is_on_demand_catalog(catalog));
        blueprint::Blueprint bp;
        blueprint::Source reply;
        reply.id = "reply";
        reply.catalog = catalog;
        bp.sources.push_back(reply);
        blueprint::Panel panel;
        panel.id = "scores";
        panel.primitive = blueprint::Primitive::ui;
        panel.bind["reply"].bindings = {"reply"};
        bp.panels.push_back(panel);
        auto live = std::make_shared<LiveReplies>();
        DataSources sources;
        sources.set(CatalogKind::live, live);
        StepHistory history;
        history.configure(bp);
        const ChainContext held{nullptr, &history, 20, false};

        // Before the first reply the panel does not wait for it.
        const auto empty = resolve_panel(bp, "scores", *opened.store, {}, &sources, &held);
        REQUIRE(empty.error.ok());
        REQUIRE(empty.sources.size() == 1);
        CHECK(empty.sources[0].on_demand);
        const caliper::SourceGate empty_gate = caliper::source_gate(empty.sources, 20);
        CHECK(empty_gate.complete());
        states[catalog].emplace_back(empty.sources[0].state, empty_gate.sources.at("reply"));

        // A reply stamped after the held cursor answers the present model and is in range (host rule H1).
        ServedData value;
        value.tensor = row(7.0f, 12);
        value.step = 30;
        value.generation = 1;
        live->values[catalog] = value;
        const ChainContext current{nullptr, &history, 30, true};
        const auto replied = resolve_panel(bp, "scores", *opened.store, {}, &sources, &current);
        REQUIRE(replied.error.ok());
        REQUIRE(replied.sources.size() == 1);
        CHECK(replied.sources[0].on_demand);
        CHECK_FALSE(replied.sources[0].step.has_value());
        const caliper::SourceGate replied_gate = caliper::source_gate(replied.sources, 20);
        CHECK(replied_gate.complete());
        states[catalog].emplace_back(replied.sources[0].state, replied_gate.sources.at("reply"));
    }
    // A keyed reply view gets the panel states of eval.reply.
    CHECK(states.at("live:eval.reply.scan") == states.at("live:eval.reply"));
    CHECK(states.at("live:eval.reply.a.b-c_1") == states.at("live:eval.reply"));
}
