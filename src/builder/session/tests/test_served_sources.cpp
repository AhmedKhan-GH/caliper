// Tests of the sources the app serves, through the seam the session gives it:
// a CatalogDataSource registered per kind in DataSources, a live tensor with
// the blueprint's transforms on it (entropy and mean, checked by hand), the
// generation of a panel and the cheap probe that predicts it, the cache that
// runs a chain's transforms once per generation, columns of a served table,
// a source that went away, a tensor past the limit, and the registry's rules.
#include <caliper_builder/catalog/memory_provider.h>
#include <caliper_builder/blueprint/format.h>
#include <caliper_builder/session/evaluation_scope.h>
#include <caliper_builder/session/page_snapshot.h>
#include <caliper_builder/session/resolve.h>
#include <caliper_builder/session/session.h>

#include <doctest/doctest.h>

#include "helpers.h"

#include <array>
#include <cmath>
#include <cstring>
#include <functional>
#include <map>
#include <mutex>
#include <thread>
#include <type_traits>

using namespace caliper_builder;
using namespace session_test;
using nlohmann::json;

namespace {

// A data source that holds one tensor or one table per id, with a generation
// that the test bumps, and counts its reads.
class FakeSource : public CatalogDataSource {
public:
    struct Item {
        std::uint64_t generation = 0;
        bool unavailable = false;
        ServedData data;
    };
    std::uint64_t generation(const std::string& id) override {
        std::lock_guard<std::mutex> lock(mutex);
        const auto it = items.find(id);
        return it == items.end() ? 0 : it->second.generation;
    }
    ServedData read(const std::string& id, const ServedRequest& request) override {
        std::lock_guard<std::mutex> lock(mutex);
        ++reads;
        last_request = request;
        const auto it = items.find(id);
        if (it == items.end() || it->second.unavailable) {
            ServedData gone;
            gone.error = Error("resolve.unavailable", "The source " + id + " went away.");
            return gone;
        }
        ServedData out = it->second.data;
        out.generation = it->second.generation;
        return out;
    }
    void put_tensor(const std::string& id, std::vector<int64_t> shape, const std::vector<float>& values) {
        std::vector<uint8_t> bytes(values.size() * 4);
        std::memcpy(bytes.data(), values.data(), bytes.size());
        TensorResult t = TensorData::from_bytes(DType::f32, std::move(shape), std::move(bytes));
        REQUIRE(t.error.ok());
        std::lock_guard<std::mutex> lock(mutex);
        Item& item = items[id];
        ++item.generation;
        item.unavailable = false;
        item.data = ServedData{};
        item.data.tensor = t.tensor;
    }
    void put_table(const std::string& id, std::vector<ColumnInfo> columns, json rows) {
        std::lock_guard<std::mutex> lock(mutex);
        Item& item = items[id];
        ++item.generation;
        item.unavailable = false;
        item.data = ServedData{};
        item.data.tabular = true;
        item.data.columns = std::move(columns);
        item.data.rows = std::move(rows);
    }
    void mark_unavailable(const std::string& id) {
        std::lock_guard<std::mutex> lock(mutex);
        Item& item = items[id];
        ++item.generation;
        item.unavailable = true;
        item.data = ServedData{};
    }
    void erase(const std::string& id) {
        std::lock_guard<std::mutex> lock(mutex);
        items.erase(id);
    }

    std::mutex mutex;
    std::map<std::string, Item> items;
    int reads = 0;
    ServedRequest last_request;
};

std::vector<float> packed_evaluation(char request, std::int64_t step, float ink, float activation, char parent = '\0') {
    const json views = json::array({{"input", {1, 2}}, {"conv1.act", {1, 2}}});
    json metadata{
        {"format", "instrument_eval/1"}, {"id", std::string(32, request)}, {"step", step},
        {"views", views}, {"single", true}};
    if (parent) metadata["parent"] = std::string(32, parent);
    const std::string header = metadata.dump();
    std::vector<float> packed{static_cast<float>(header.size())};
    for (unsigned char byte : header) packed.push_back(static_cast<float>(byte));
    packed.insert(packed.end(), {ink, ink, activation, activation});
    return packed;
}

// [layers=2, heads=2, tokens=2, tokens=3]: the rows of the last axis.
const std::vector<float> kAttention = {
    1, 1, 1,  1, 2, 1,    // layer 0, head 0
    4, 0, 0,  1, 1, 2,    // layer 0, head 1
    1, 3, 0,  2, 2, 2,    // layer 1, head 0
    0, 0, 5,  3, 1, 0,    // layer 1, head 1
};

// The entropy in nats of one row, dividing by its sum and skipping values <= 0.
double entropy(std::vector<double> row) {
    double sum = 0;
    for (double v : row) sum += v > 0 ? v : 0;
    double h = 0;
    for (double v : row)
        if (v > 0) h -= (v / sum) * std::log(v / sum);
    return h;
}

// Entropy over the last axis, then the mean over the query tokens: [layers, heads].
std::vector<double> expected_entropy(const std::vector<float>& a) {
    std::vector<double> out;
    for (int lh = 0; lh < 4; ++lh) {
        double m = 0;
        for (int q = 0; q < 2; ++q) {
            const float* r = &a[static_cast<std::size_t>(lh * 6 + q * 3)];
            m += entropy({r[0], r[1], r[2]});
        }
        out.push_back(m / 2);
    }
    return out;
}

std::vector<double> values_of(const TensorData& t) {
    std::vector<double> out;
    for (uint64_t i = 0; i < t.numel(); ++i) out.push_back(t.element(i));
    return out;
}

CatalogEntry live_entry(const std::string& name, std::vector<int64_t> shape) {
    CatalogEntry e;
    e.kind = CatalogKind::live;
    e.name = name;
    e.id = make_catalog_id(e.kind, name);
    e.title = name;
    e.dtype = CatalogDtype::f32;
    e.shape = std::move(shape);
    e.wire = true;
    return e;
}

CatalogEntry feed_entry(const std::string& name) {
    CatalogEntry e;
    e.kind = CatalogKind::feed;
    e.name = name;
    e.id = make_catalog_id(e.kind, name);
    e.title = name;
    e.columns = std::vector<CatalogColumn>{{"seq", "BIGINT"}, {"t_ns", "BIGINT"}, {"value", "FLOAT"}};
    e.rows = 0;
    return e;
}

struct Fixture {
    std::unique_ptr<Session> s;
    std::shared_ptr<FakeSource> live = std::make_shared<FakeSource>();
    std::shared_ptr<FakeSource> feed = std::make_shared<FakeSource>();
    explicit Fixture(const std::string& name) {
        s = open_session(fresh_dir(name) + "/workspace");
        auto entries = std::make_shared<InMemoryCatalogProvider>();
        REQUIRE(entries->put(live_entry("attn.weights", {2, 2, 2, 3})).ok());
        REQUIRE(entries->put(feed_entry("sys.cpu.util")).ok());
        REQUIRE(s->catalog().add_provider("served", entries).ok());
        live->put_tensor("live:attn.weights", {2, 2, 2, 3}, kAttention);
        feed->put_table("feed:sys.cpu.util", {{"seq", "BIGINT"}, {"t_ns", "BIGINT"}, {"value", "FLOAT"}},
                        json{{1, 100, 0.5}, {2, 200, "nan"}, {3, 300, 0.75}});
        ok(*s, "blueprint.new");
        ok(*s, "source.add", {{"id", "attn"}, {"catalog", "live:attn.weights"}});
        ok(*s, "source.add", {{"id", "entropy"}, {"from", "attn"},
                              {"transform", {{{"op", "reduce"}, {"axis", -1}, {"fn", "entropy"}},
                                             {{"op", "reduce"}, {"axis", -1}, {"fn", "mean"}}}}});
        ok(*s, "source.add", {{"id", "cpu"}, {"catalog", "feed:sys.cpu.util"}});
        ok(*s, "panel.create", {{"id", "heat"}, {"primitive", "heatmap"}, {"bind", {{"values", "entropy"}}}});
        ok(*s, "panel.create", {{"id", "line"}, {"primitive", "series"},
                                {"bind", {{"x", "cpu.t_ns"}, {"y", {"cpu.value"}}}}});
    }
};

}  // namespace

TEST_CASE("served sources answer resolve.unavailable until their kind has a data source") {
    Fixture f("served-unregistered");
    CHECK(f.s->resolve("heat").error.code == "resolve.unavailable");
    CHECK(f.s->resolve("line").error.code == "resolve.unavailable");
    CHECK(f.s->resolve("heat").generation == 0);
    ok(*f.s, "preview.begin", {{"id", "draft"}});
    CommandInvocation edit;
    edit.name = "panel.patch";
    edit.preview = "draft";
    edit.args = {{"id", "heat"}, {"patch", {{"title", "Live draft"}}}};
    REQUIRE(f.s->invoke(std::move(edit)).ok);
    const auto ws = f.s->workspace();
    f.s.reset();
    f.s = open_session(ws);
    const auto draft = f.s->preview("draft");
    REQUIRE(draft.error.ok());
    const auto* heat = draft.blueprint.blueprint.find_panel("heat");
    REQUIRE(heat);
    CHECK(heat->title == "Live draft");
    CHECK(f.s->resolve("heat", "draft").error.code == "resolve.unavailable");
    // The registry takes only the three served kinds.
    CHECK_FALSE(f.s->data_sources().set(CatalogKind::table, f.live));
    CHECK_FALSE(f.s->data_sources().set(CatalogKind::tensor, f.live));
    CHECK(f.s->data_sources().set(CatalogKind::live, f.live));
    CHECK(f.s->data_sources().get(CatalogKind::live) == f.live);
    CHECK(f.s->data_sources().get(CatalogKind::feed) == nullptr);
    CHECK(f.s->resolve("heat", "draft").error.ok());
    CHECK(f.s->resolve("heat").error.ok());
    CHECK(f.s->resolve("line").error.code == "resolve.unavailable");
    CHECK(f.s->data_sources().set(CatalogKind::live, nullptr));
    CHECK(f.s->resolve("heat").error.code == "resolve.unavailable");
}

TEST_CASE("a live tensor takes the blueprint's transforms: entropy over the last axis, then the mean over tokens") {
    Fixture f("served-entropy");
    f.s->data_sources().set(CatalogKind::live, f.live);
    const PanelData heat = f.s->resolve("heat");
    REQUIRE_MESSAGE(heat.error.ok(), heat.error.message);
    REQUIRE(heat.slots.size() == 1);
    CHECK(heat.slots[0].kind == SlotData::Kind::tensor);
    CHECK(heat.slots[0].tensor.shape() == std::vector<int64_t>{2, 2});
    CHECK(heat.slots[0].tensor.dtype() == DType::f32);
    const std::vector<double> want = expected_entropy(kAttention);
    const std::vector<double> got = values_of(heat.slots[0].tensor);
    REQUIRE(got.size() == want.size());
    for (std::size_t i = 0; i < want.size(); ++i) CHECK(got[i] == doctest::Approx(want[i]).epsilon(1e-6));
    CHECK(heat.slots[0].generation == 1);
    // The request carried the session's bounds.
    CHECK(f.live->last_request.max_bytes == ResolveLimits{}.max_tensor_bytes);
}

TEST_CASE("the panel's generation is predicted by panel_generation and changes with each new snapshot") {
    Fixture f("served-generation");
    f.s->data_sources().set(CatalogKind::live, f.live);
    f.s->data_sources().set(CatalogKind::feed, f.feed);
    const blueprint::Blueprint blueprint = f.s->open_blueprint()->blueprint;
    DataSources& sources = f.s->data_sources();

    const PanelData first = f.s->resolve("heat");
    REQUIRE(first.error.ok());
    CHECK(first.generation != 0);
    CHECK(panel_generation(blueprint, "heat", sources) == first.generation);
    // Resolving again with nothing new reads the generation only and reuses
    // the transformed tensor.
    const int reads = f.live->reads;
    const auto before = sources.cache_stats();
    const PanelData again = f.s->resolve("heat");
    CHECK(again.generation == first.generation);
    CHECK(f.live->reads == reads);
    CHECK(sources.cache_stats().reused == before.reused + 1);
    CHECK(sources.cache_stats().computed == before.computed);
    CHECK(values_of(again.slots[0].tensor) == values_of(first.slots[0].tensor));

    // A new snapshot changes the probe before anything is read.
    std::vector<float> next = kAttention;
    next[0] = 9;
    f.live->put_tensor("live:attn.weights", {2, 2, 2, 3}, next);
    CHECK(panel_generation(blueprint, "heat", sources) != first.generation);
    const PanelData third = f.s->resolve("heat");
    REQUIRE(third.error.ok());
    CHECK(third.generation == panel_generation(blueprint, "heat", sources));
    CHECK(f.live->reads == reads + 1);
    CHECK(sources.cache_stats().computed == before.computed + 1);
    CHECK(values_of(third.slots[0].tensor)[0] == doctest::Approx(expected_entropy(next)[0]).epsilon(1e-6));

    // An unknown panel has generation 0.
    CHECK(panel_generation(blueprint, "nothing", sources) == 0);
    // The table panel follows its feed's generation.
    const PanelData line = f.s->resolve("line");
    REQUIRE(line.error.ok());
    CHECK(line.generation == panel_generation(blueprint, "line", sources));
    f.feed->put_table("feed:sys.cpu.util", {{"seq", "BIGINT"}, {"t_ns", "BIGINT"}, {"value", "FLOAT"}},
                      json{{4, 400, 1.0}});
    CHECK(panel_generation(blueprint, "line", sources) != line.generation);
}

TEST_CASE("a frame keeps each read of a source without a set of copies, on its own thread") {
    static_assert(!std::is_copy_constructible_v<DataSources::Frame>);
    static_assert(!std::is_move_constructible_v<DataSources::Frame>);
    Fixture f("served-frame-snapshot");
    f.s->data_sources().set(CatalogKind::live, f.live);
    DataSources& sources = f.s->data_sources();
    std::vector<float> next = kAttention;
    next[0] = 9;
    CHECK_FALSE(sources.frame_open());
    {
        const DataSources::Frame frame(sources);
        CHECK(sources.frame_open());
        CHECK(sources.frame_keeps_reads("live:attn.weights"));
        const TensorResult first = resolve_source_tensor(nullptr, "live:attn.weights", nullptr, {}, &sources);
        REQUIRE_MESSAGE(first.error.ok(), first.error.message);
        const auto kept = sources.generation("live:attn.weights");
        f.live->put_tensor("live:attn.weights", {2, 2, 2, 3}, next);
        const TensorResult second = resolve_source_tensor(nullptr, "live:attn.weights", nullptr, {}, &sources);
        REQUIRE_MESSAGE(second.error.ok(), second.error.message);
        CHECK(values_of(first.tensor) == values_of(second.tensor));
        CHECK(second.tensor.element(0) == kAttention[0]);
        CHECK(f.live->reads == 1);
        // The frame's generation is the generation of the data it keeps, so a chain cached from the
        // newer one stays out.
        CHECK(sources.generation("live:attn.weights") == kept);
        CHECK(kept != f.live->generation("live:attn.weights"));
        // A reader on another thread, such as the session worker, never sees this thread's frame.
        TensorResult worker;
        bool worker_frame = true;
        std::thread([&] {
            worker_frame = sources.frame_open();
            worker = resolve_source_tensor(nullptr, "live:attn.weights", nullptr, {}, &sources);
        }).join();
        CHECK_FALSE(worker_frame);
        REQUIRE_MESSAGE(worker.error.ok(), worker.error.message);
        CHECK(worker.tensor.element(0) == next[0]);
        CHECK(resolve_source_tensor(nullptr, "live:attn.weights", nullptr, {}, &sources).tensor.element(0) == kAttention[0]);
    }
    CHECK_FALSE(sources.frame_open());
    const TensorResult third = resolve_source_tensor(nullptr, "live:attn.weights", nullptr, {}, &sources);
    REQUIRE_MESSAGE(third.error.ok(), third.error.message);
    CHECK(third.tensor.element(0) == next[0]);
    CHECK(f.live->reads == 3);
}

TEST_CASE("page.snapshot keeps one publication for all panels of an open or saved instrument") {
    struct ChangingFeed : FakeSource {
        enum class Update { before, after, none } update = Update::after;
        void tick() {
            put_table("feed:sys.clock", {{"seq", "BIGINT"}, {"t_ns", "BIGINT"}, {"value", "FLOAT"}},
                      json{{1, 100, 0.0}});
        }
        void publish(double value) {
            put_table("feed:sys.cpu.util", {{"seq", "BIGINT"}, {"t_ns", "BIGINT"}, {"value", "FLOAT"}},
                      json{{1, 100, value}});
        }
        ServedData read(const std::string& id, const ServedRequest& request) override {
            if (id != "feed:sys.cpu.util") return FakeSource::read(id, request);
            if (update == Update::before) publish(generation(id) + 1);
            ServedData result = FakeSource::read(id, request);
            if (update == Update::after) publish(result.generation + 1);
            return result;
        }
    };
    Fixture f("page-publication");
    auto clock = std::make_shared<InMemoryCatalogProvider>();
    REQUIRE(clock->put(feed_entry("sys.clock")).ok());
    REQUIRE(f.s->catalog().add_provider("clock", clock).ok());
    ok(*f.s, "source.add", {{"id", "clock"}, {"catalog", "feed:sys.clock"}});
    ok(*f.s, "panel.create", {{"id", "second"}, {"primitive", "ui"},
                              {"bind", {{"clock", "clock.t_ns"}, {"value", "cpu.value"}}}});
    ok(*f.s, "instrument.save", {{"id", "cpu"}});
    REQUIRE(f.s->data_sources().set(CatalogKind::live, f.live));
    auto feed = std::make_shared<ChangingFeed>();
    feed->tick();
    feed->publish(1);
    REQUIRE(f.s->data_sources().set(CatalogKind::feed, feed));

    using Update = ChangingFeed::Update;
    const auto check = [&](bool open, Update update) {
        feed->update = update;
        const auto before = feed->generation("feed:sys.cpu.util");
        const auto result = page_snapshot_from_json(ok(*f.s, "page.snapshot", {{"instrument", "cpu"}}));
        REQUIRE_MESSAGE(result.ok(), result.why);
        CHECK(result.snapshot.open_in_app == open);
        REQUIRE(result.snapshot.frame);
        const auto& panels = result.snapshot.frame->panels;
        REQUIRE(panels.size() == 3);
        for (const auto& panel : {panels[1], panels[2]}) {
            REQUIRE(panel->slots.size() == 2);
            CHECK(panel->slots[1].binding == "cpu.value");
            CHECK(panel->slots[1].values == json{before + (update == Update::before)});
        }
        CHECK(feed->generation("feed:sys.cpu.util") == before + (update != Update::none));
        CHECK_FALSE(f.s->data_sources().frame_open());
        if (update != Update::after) {
            const auto reads = feed->reads;
            const json same = ok(*f.s, "page.snapshot", {{"instrument", "cpu"}, {"known_frame", result.snapshot.frame_version}});
            CHECK_FALSE(same.contains("frame"));
            CHECK(feed->reads == reads);
        }
    };
    check(true, Update::after);
    check(true, Update::none);
    // Only the second panel misses the cache. The shared feed advances during its read.
    feed->tick();
    check(true, Update::before);
    ok(*f.s, "blueprint.new", {{"title", "Other"}});
    check(false, Update::after);
    check(false, Update::before);
}

TEST_CASE("a served table gives columns like a catalog table") {
    Fixture f("served-table");
    f.s->data_sources().set(CatalogKind::feed, f.feed);
    const PanelData line = f.s->resolve("line");
    REQUIRE_MESSAGE(line.error.ok(), line.error.message);
    REQUIRE(line.slots.size() == 2);
    CHECK(line.slots[0].kind == SlotData::Kind::column);
    CHECK(line.slots[0].columns[0].type == "BIGINT");
    CHECK(line.slots[0].values == json{100, 200, 300});
    CHECK(line.slots[1].values == json{0.5, "nan", 0.75});
    CHECK(line.slots[1].generation == 1);
    CHECK(f.feed->last_request.max_rows == ResolveLimits{}.max_rows);
    // A whole-source binding gives every column.
    ok(*f.s, "panel.create", {{"id", "whole"}, {"primitive", "table"}, {"bind", {{"rows", "cpu"}}}});
    const PanelData whole = f.s->resolve("whole");
    REQUIRE(whole.error.ok());
    CHECK(whole.slots[0].columns.size() == 3);
    CHECK(whole.slots[0].values.size() == 3);
}

TEST_CASE("a served source that went away reports it, and the probe follows") {
    Fixture f("served-gone");
    f.s->data_sources().set(CatalogKind::live, f.live);
    const blueprint::Blueprint blueprint = f.s->open_blueprint()->blueprint;
    const PanelData before = f.s->resolve("heat");
    REQUIRE(before.error.ok());
    f.live->erase("live:attn.weights");
    const PanelData gone = f.s->resolve("heat");
    CHECK(gone.error.code == "resolve.unavailable");
    CHECK(gone.error.message.find("went away") != std::string::npos);
    CHECK(gone.error.where == "attn");
    CHECK(gone.generation == panel_generation(blueprint, "heat", f.s->data_sources()));
    CHECK(gone.generation != before.generation);
    // It comes back with a new snapshot.
    f.live->put_tensor("live:attn.weights", {2, 2, 2, 3}, kAttention);
    CHECK(f.s->resolve("heat").error.ok());
}

TEST_CASE("a served tensor past the session's limit is refused, and so is a tensor source that gives a table") {
    SessionOptions options;
    options.registry.check_results = true;
    options.resolve.max_tensor_bytes = 64;
    auto opened = Session::open(fresh_dir("served-limit") + "/workspace", options);
    REQUIRE(opened.error.ok());
    Session& s = *opened.session;
    auto live = std::make_shared<FakeSource>();
    live->put_tensor("live:big", {2, 2, 2, 3}, kAttention);  // 96 bytes
    live->put_table("live:odd", {{"a", "BIGINT"}}, json{{1}});
    s.data_sources().set(CatalogKind::live, live);
    ok(s, "blueprint.new");
    ok(s, "source.add", {{"id", "big"}, {"catalog", "live:big"}});
    ok(s, "source.add", {{"id", "odd"}, {"catalog", "live:odd"}});
    ok(s, "panel.create", {{"id", "a"}, {"primitive", "heatmap"}, {"bind", {{"values", "big"}}}});
    ok(s, "panel.create", {{"id", "b"}, {"primitive", "heatmap"}, {"bind", {{"values", "odd"}}}});
    CHECK(s.resolve("a").error.code == "resolve.too_large");
    CHECK(live->last_request.max_bytes == 64);
    CHECK(s.resolve("b").error.code == "resolve.not_a_tensor");
}

TEST_CASE("the cache of transformed tensors keeps to its bounds and forgets on a new registration") {
    DataSources::Options options;
    options.max_cache_entries = 2;
    options.max_cache_bytes = 1000;
    DataSources sources(options);
    TensorResult small = TensorData::from_bytes(DType::u8, {10}, std::vector<uint8_t>(10, 1));
    TensorResult large = TensorData::from_bytes(DType::u8, {2000}, std::vector<uint8_t>(2000, 1));
    REQUIRE(small.error.ok());
    REQUIRE(large.error.ok());
    TensorData out;
    sources.store_cached("a", 1, small.tensor);
    sources.store_cached("b", 1, small.tensor);
    CHECK(sources.find_cached("a", 1, &out));  // a is now the most recently used
    CHECK_FALSE(sources.find_cached("a", 2, &out));
    sources.store_cached("c", 1, small.tensor);  // evicts b
    CHECK_FALSE(sources.find_cached("b", 1, &out));
    CHECK(sources.find_cached("c", 1, &out));
    CHECK(sources.cache_stats().entries == 2);
    sources.store_cached("d", 1, large.tensor);  // too large to keep
    CHECK_FALSE(sources.find_cached("d", 1, &out));
    CHECK(sources.cache_stats().bytes == 20);
    sources.set(CatalogKind::metric, std::make_shared<FakeSource>());
    CHECK(sources.cache_stats().entries == 0);
    CHECK(sources.cache_stats().bytes == 0);
    CHECK(sources.generation("metric:1/loss") == 0);
    // The run sources of the model runner register as the others do.
    CHECK(sources.set(CatalogKind::run, std::make_shared<FakeSource>()));
    CHECK(sources.get(CatalogKind::run) != nullptr);
    CHECK(sources.generation("not an id") == 0);
}

TEST_CASE("a ui panel skips unavailable live sources while keeping other errors and non-ui failures") {
    Fixture f("served-ui-unavailable");
    ok(*f.s, "source.add", {{"id", "eval_probs"}, {"catalog", "live:eval.probs"}});
    ok(*f.s, "source.add", {{"id", "eval_input"}, {"catalog", "live:eval.input"}});
    ok(*f.s, "panel.create", {{"id", "mixed_ui"}, {"primitive", "ui"},
                              {"bind", {{"available", "attn"}, {"pending", "eval_probs"}}}});
    ok(*f.s, "panel.create", {{"id", "cold_ui"}, {"primitive", "ui"},
                              {"bind", {{"eval_input", "eval_input"}, {"eval_probs", "eval_probs"}}}});

    const blueprint::Blueprint bp = f.s->open_blueprint()->blueprint;
    DataSources& sources = f.s->data_sources();

    // Before live is registered (note_binding hits resolve.unavailable): ui panels still resolve cleanly.
    const PanelData unregistered_mixed = f.s->resolve("mixed_ui");
    CHECK(unregistered_mixed.error.ok());
    CHECK(unregistered_mixed.slots.empty());
    CHECK(unregistered_mixed.generation == panel_generation(bp, "mixed_ui", sources));

    const PanelData unregistered_cold = f.s->resolve("cold_ui");
    CHECK(unregistered_cold.error.ok());
    CHECK(unregistered_cold.slots.empty());
    CHECK(unregistered_cold.generation == panel_generation(bp, "cold_ui", sources));

    // Register live (live:attn.weights exists; live:eval.* not published yet) and feed.
    f.s->data_sources().set(CatalogKind::live, f.live);
    f.s->data_sources().set(CatalogKind::feed, f.feed);

    // Mixed ui panel: available slot is present, unavailable on-demand live:eval.* slot is omitted without blocking.
    const PanelData mixed = f.s->resolve("mixed_ui");
    REQUIRE_MESSAGE(mixed.error.ok(), mixed.error.message);
    REQUIRE(mixed.slots.size() == 1);
    CHECK(mixed.slots[0].slot == "available");
    CHECK(mixed.slots[0].kind == SlotData::Kind::tensor);
    CHECK(mixed.slots[0].tensor.shape() == std::vector<int64_t>{2, 2, 2, 3});
    CHECK(mixed.generation == panel_generation(bp, "mixed_ui", sources));
    CHECK(caliper::source_gate(mixed.sources).complete());
    CHECK_FALSE(caliper::source_gate(mixed.sources).unavailable);

    // Cold ui panel with all on-demand live:eval.* bindings unavailable: no error, gate stays complete.
    const PanelData cold = f.s->resolve("cold_ui");
    REQUIRE_MESSAGE(cold.error.ok(), cold.error.message);
    CHECK(cold.slots.empty());
    CHECK(cold.generation == panel_generation(bp, "cold_ui", sources));
    CHECK(caliper::source_gate(cold.sources).complete());
    CHECK_FALSE(caliper::source_gate(cold.sources).unavailable);

    // Publishing live:eval.probs bumps the generation probe and populates the slot on re-resolve.
    f.live->put_tensor("live:eval.probs", {10}, {0.1f, 0.2f, 0.3f, 0.05f, 0.05f, 0.05f, 0.05f, 0.05f, 0.05f, 0.1f});
    CHECK(panel_generation(bp, "mixed_ui", sources) != mixed.generation);
    CHECK(panel_generation(bp, "cold_ui", sources) != cold.generation);

    const PanelData mixed_ready = f.s->resolve("mixed_ui");
    REQUIRE_MESSAGE(mixed_ready.error.ok(), mixed_ready.error.message);
    REQUIRE(mixed_ready.slots.size() == 2);
    CHECK(mixed_ready.slots[0].slot == "available");
    CHECK(mixed_ready.slots[1].slot == "pending");
    CHECK(mixed_ready.slots[1].tensor.shape() == std::vector<int64_t>{10});
    CHECK(mixed_ready.generation == panel_generation(bp, "mixed_ui", sources));

    const PanelData cold_partial = f.s->resolve("cold_ui");
    REQUIRE_MESSAGE(cold_partial.error.ok(), cold_partial.error.message);
    REQUIRE(cold_partial.slots.size() == 1);
    CHECK(cold_partial.slots[0].slot == "eval_probs");
    CHECK(cold_partial.generation == panel_generation(bp, "cold_ui", sources));

    // An evicted live key that retains a non-zero generation still omits the slot
    // and keeps PanelData::generation aligned with panel_generation().
    f.live->mark_unavailable("live:eval.probs");
    REQUIRE(sources.generation("live:eval.probs") > 0);
    const PanelData mixed_evicted = f.s->resolve("mixed_ui");
    REQUIRE_MESSAGE(mixed_evicted.error.ok(), mixed_evicted.error.message);
    REQUIRE(mixed_evicted.slots.size() == 1);
    CHECK(mixed_evicted.slots[0].slot == "available");
    CHECK(mixed_evicted.generation == panel_generation(bp, "mixed_ui", sources));
    CHECK(mixed_evicted.generation != mixed_ready.generation);
    CHECK(caliper::source_gate(mixed_evicted.sources).complete());

    const PanelData cold_evicted = f.s->resolve("cold_ui");
    REQUIRE_MESSAGE(cold_evicted.error.ok(), cold_evicted.error.message);
    CHECK(cold_evicted.slots.empty());
    CHECK(cold_evicted.generation == panel_generation(bp, "cold_ui", sources));
    CHECK(cold_evicted.generation != cold.generation);

    // Structural and schema errors still fail on ui panels even alongside an unavailable live binding.
    blueprint::Blueprint broken = bp;
    blueprint::Panel broken_source_ui;
    broken_source_ui.id = "broken_source_ui";
    broken_source_ui.primitive = blueprint::Primitive::ui;
    broken_source_ui.bind["pending"] = blueprint::SlotValue{{"eval_input"}, false};
    broken_source_ui.bind["missing"] = blueprint::SlotValue{{"does_not_exist"}, false};
    broken.panels.push_back(broken_source_ui);
    CHECK(resolve_panel(broken, "broken_source_ui", f.s->store(), {}, &sources).error.code == "resolve.unknown_source");

    blueprint::Panel broken_col_ui;
    broken_col_ui.id = "broken_col_ui";
    broken_col_ui.primitive = blueprint::Primitive::ui;
    broken_col_ui.bind["pending"] = blueprint::SlotValue{{"eval_input"}, false};
    broken_col_ui.bind["bad"] = blueprint::SlotValue{{"cpu.missing_col"}, false};
    broken.panels.push_back(broken_col_ui);
    CHECK(resolve_panel(broken, "broken_col_ui", f.s->store(), {}, &sources).error.code == "resolve.unknown_column");

    ResolveLimits tight;
    tight.max_tensor_bytes = 16;  // live:attn.weights is 96 bytes
    f.live->put_tensor("live:attn.weights", {2, 2, 2, 3}, kAttention);  // bump generation to bypass prior cache entry
    CHECK(resolve_panel(bp, "mixed_ui", f.s->store(), tight, &sources).error.code == "resolve.too_large");

    // Non-ui primitives still report resolve.unavailable when a bound live source is not published.
    ok(*f.s, "panel.create", {{"id", "cold_heat"}, {"primitive", "heatmap"}, {"bind", {{"values", "eval_input"}}}});
    const auto cold_heat = f.s->resolve("cold_heat");
    CHECK(cold_heat.error.code == "resolve.unavailable");
    CHECK(caliper::source_gate(cold_heat.sources).unavailable);
    CHECK(caliper::source_gate(cold_heat.sources).total == 1);
}

TEST_CASE("served source gate keeps step stamps through transforms and cache hits") {
    Fixture f("source-gate-stamps");
    f.live->items.at("live:attn.weights").data.step = 7;
    REQUIRE(f.s->data_sources().set(CatalogKind::live, f.live));
    const auto first = f.s->resolve("heat");
    REQUIRE(first.error.ok());
    REQUIRE(first.slots.size() == 1);
    CHECK(first.slots.front().snapshot_step == 7);
    CHECK_FALSE(first.slots.front().step.has_value());
    CHECK(caliper::source_gate(first.sources).complete());
    const auto cached = f.s->resolve("heat");
    REQUIRE(cached.error.ok());
    CHECK(cached.slots.front().snapshot_step == 7);
    CHECK_FALSE(cached.slots.front().step.has_value());
    CHECK(caliper::source_gate(cached.sources).step == 7);
    CHECK(f.s->data_sources().cache_stats().reused > 0);
    const auto encoded = ok(*f.s, "panel.data", {{"panel", "heat"}});
    CHECK_FALSE(encoded["data"].contains("cursor"));
    CHECK(encoded["data"]["bound_sources"][0]["step"] == 7);
    CHECK(encoded["source_gate"]["complete"] == true);
    CHECK(encoded["source_gate"]["step"] == 7);
    CHECK(encoded["source_gate"]["ready"] == 1);
    CHECK(encoded["source_gate"]["total"] == 1);

    const json request = {{"panel", "heat"}, {"cursor_step", 6}, {"known", encoded["version"]}};
    const auto before = ok(*f.s, "panel.data", request, CommandOrigin::viewer);
    CHECK(before["source_gate"]["unavailable"] == true);
    CHECK(before["data"].is_null());
    f.s->history().append_view("live:attn.weights", 6, f.live->items.at("live:attn.weights").data.tensor);
    const auto retained = ok(*f.s, "panel.data", request, CommandOrigin::viewer);
    CHECK(retained["source_gate"]["complete"] == true);
    CHECK(retained["data"]["bound_sources"][0]["step"] == 6);
    CHECK(f.s->history().cursor().live);
}

TEST_CASE("owned evaluations isolate tabs and retain one complete reply at a repeated step") {
    Fixture f("owned-evaluations");
    REQUIRE(f.s->data_sources().set(CatalogKind::live, f.live));
    const auto parsed = blueprint::parse_toml(R"(
caliper_blueprint = 4
[instrument]
title = "Evaluation"
[[source]]
id = "input"
catalog = "live:eval.single.input"
history = 8
[[source]]
id = "activation"
catalog = "live:eval.single.conv1.act"
history = 8
[[panel]]
id = "ink"
primitive = "heatmap"
bind = { values = "input" }
[[panel]]
id = "activation"
primitive = "heatmap"
bind = { values = "activation" }
)");
    REQUIRE(parsed.ok());
    auto draw = parsed.blueprint;
    auto morph = parsed.blueprint;
    scope_evaluation_sources(draw, f.s->workspace(), "draw", 0);
    scope_evaluation_sources(morph, f.s->workspace(), "morph", 0);
    const std::string draw_catalog = draw.find_source("input")->evaluation_catalog;
    const std::string morph_catalog = morph.find_source("input")->evaluation_catalog;
    CHECK(draw_catalog != morph_catalog);
    CHECK(draw.find_source("activation")->evaluation_catalog == draw_catalog);

    auto& history = f.s->history();
    history.configure(draw, "draw");
    ChainContext ctx{&f.s->values(), &history};
    const auto resolve = [&](const blueprint::Blueprint& bp, const char* panel) {
        return resolve_panel(bp, panel, f.s->store(), {}, &f.s->data_sources(), &ctx);
    };
    const auto publish = [&](const std::string& catalog, char request, std::int64_t measured,
                             float ink, float activation) {
        const auto packed = packed_evaluation(request, measured, ink, activation);
        f.live->put_tensor(catalog, {1, static_cast<std::int64_t>(packed.size())}, packed);
        history.append_view(catalog, 50, f.live->read(catalog, {}).tensor);
    };
    f.live->put_tensor("live:eval.single.input", {1, 2}, {9, 9});
    publish(morph_catalog, 'a', 4, 9, 10);
    CHECK_FALSE(resolve(draw, "ink").error.ok());
    const auto morph_result = resolve(morph, "ink");
    REQUIRE(morph_result.error.ok());
    CHECK(morph_result.slots.front().tensor.element(0) == 9);

    publish(draw_catalog, 'b', 4, 1, 2);
    publish(draw_catalog, 'c', 4, 3, 4);
    publish(draw_catalog, 'd', 9, 5, 6);
    publish(draw_catalog, 'e', 10, 7, 8);
    CHECK(history.kept_steps() == std::vector<std::int64_t>{4, 9, 10});
    CHECK(history.cursor().first == 4);
    REQUIRE(history.at("input", 4).has_value());
    CHECK(history.at("input", 4)->second.element(0) == 3);
    const auto window = history.window("input", 9, 10);
    REQUIRE(window.size() == 2);
    CHECK(window[0].first == 9);
    CHECK(window[0].second.element(0) == 5);
    CHECK(window[1].first == 10);
    CHECK(window[1].second.element(0) == 7);
    ctx.cursor_live = false;
    ctx.cursor_step = 4;
    const auto ink = resolve(draw, "ink");
    const auto activation = resolve(draw, "activation");
    REQUIRE(ink.error.ok());
    REQUIRE(activation.error.ok());
    CHECK(ink.slots.front().snapshot_step == 4);
    CHECK(activation.slots.front().snapshot_step == 4);
    CHECK(ink.slots.front().evaluation_id == std::string(32, 'c'));
    CHECK(activation.slots.front().evaluation_id == ink.slots.front().evaluation_id);
    CHECK(ink.slots.front().tensor.element(0) == 3);
    CHECK(activation.slots.front().tensor.element(0) == 4);

    {
        DataSources::Frame frame(f.s->data_sources());
        const auto before = resolve(draw, "ink");
        REQUIRE(before.error.ok());
        publish(draw_catalog, 'f', 4, 11, 12);
        const auto sibling = resolve(draw, "activation");
        REQUIRE(sibling.error.ok());
        CHECK(sibling.slots.front().evaluation_id == before.slots.front().evaluation_id);
        CHECK(sibling.slots.front().tensor.element(0) == 4);
    }
    const auto replacement = resolve(draw, "activation");
    REQUIRE(replacement.error.ok());
    CHECK(replacement.slots.front().evaluation_id == std::string(32, 'f'));
    CHECK(replacement.slots.front().tensor.element(0) == 12);

    for (auto& source : draw.sources)
        if (source.id == "activation") source.history = 1;
    history.configure(draw, "draw");
    CHECK_FALSE(history.at("activation", 4).has_value());
    CHECK_FALSE(kept_value_at(history, &draw, "activation", 4).has_value());
    CHECK_FALSE(resolve(draw, "activation").error.ok());
    CHECK(resolve(draw, "ink").error.ok());
    ctx.cursor_step = 10;
    const auto newest = resolve(draw, "activation");
    REQUIRE(newest.error.ok());
    CHECK(newest.slots.front().evaluation_id == std::string(32, 'e'));
}

TEST_CASE("panel.data pins one held evaluation for all UI slots at a repeated step") {
    struct InterleavedSource : FakeSource {
        std::function<void()> replace;
        int requests = 0;
        std::uint64_t generation(const std::string& id) override {
            // Two calls read the data version. The next call follows resolution of the first slot.
            if (replace && ++requests == 3) replace();
            return FakeSource::generation(id);
        }
    };
    SessionOptions options;
    options.scope_instrument_evaluations = true;
    auto s = open_session(fresh_dir("owned-ui-response") + "/workspace", options);
    auto live = std::make_shared<InterleavedSource>();
    REQUIRE(s->data_sources().set(CatalogKind::live, live));
    ok(*s, "blueprint.new");
    ok(*s, "blueprint.set_text", {{"text", R"(
caliper_blueprint = 4
[instrument]
title = "Held UI Evaluation"
[[source]]
id = "input"
catalog = "live:eval.single.input"
history = 8
[[source]]
id = "activation"
catalog = "live:eval.single.conv1.act"
history = 8
[[panel]]
id = "digit"
primitive = "ui"
bind = { ink = "input", activation = "activation" }
)"}});
    const auto bp = s->open_blueprint();
    REQUIRE(bp);
    const std::string catalog = bp->blueprint.find_source("input")->evaluation_catalog;
    REQUIRE_FALSE(catalog.empty());
    const auto publish = [&](char request, float ink, float activation) {
        const auto packed = packed_evaluation(request, 12, ink, activation);
        live->put_tensor(catalog, {1, static_cast<std::int64_t>(packed.size())}, packed);
        s->history().append_view(catalog, 12, live->read(catalog, {}).tensor);
    };
    publish('a', 1, 2);
    bool replaced = false;
    live->replace = [&] {
        publish('b', 3, 4);
        replaced = true;
    };
    const auto read = [&] {
        return ok(*s, "panel.data", {{"panel", "digit"}, {"cursor_step", 12}}, CommandOrigin::viewer)["data"];
    };
    const auto before = read();
    REQUIRE(replaced);
    const auto after = read();
    for (const auto& [data, request] : {std::pair{before, 'a'}, std::pair{after, 'b'}}) {
        const auto& sources = data.at("bound_sources");
        REQUIRE(sources.size() == 2);
        for (const auto& source : sources) {
            CHECK(source.at("evaluation_id") == std::string(32, request));
            CHECK(source.at("step") == 12);
            CHECK(data.at("tensors").at(source.at("slot").get<std::string>()).at("shape") == json{1, 2});
        }
    }
}

TEST_CASE("page.snapshot reads each instrument's owned evaluations and refreshes a held reply") {
    SessionOptions options;
    options.scope_instrument_evaluations = true;
    auto s = open_session(fresh_dir("owned-page-snapshot") + "/workspace", options);
    auto live = std::make_shared<FakeSource>();
    REQUIRE(s->data_sources().set(CatalogKind::live, live));
    const auto save = [&](const char* id) {
        ok(*s, "blueprint.new");
        ok(*s, "blueprint.set_text", {{"text", R"(
caliper_blueprint = 4
[instrument]
title = "Owned Page"
[[source]]
id = "input"
catalog = "live:eval.single.input"
history = 8
[[source]]
id = "activation"
catalog = "live:eval.single.conv1.act"
history = 8
[[panel]]
id = "ink"
primitive = "ui"
bind = { ink = "input" }
[[panel]]
id = "layer"
primitive = "ui"
bind = { activation = "activation" }
)"}});
        ok(*s, "instrument.save", {{"id", id}});
        const auto open = s->open_blueprint();
        REQUIRE(open);
        return open->blueprint.find_source("input")->evaluation_catalog;
    };
    const std::string stroke = save("stroke_evidence");
    const std::string morph = save("morph");
    REQUIRE_FALSE(stroke.empty());
    REQUIRE_FALSE(morph.empty());
    REQUIRE(stroke != morph);

    const auto publish = [&](const std::string& catalog, char request, float ink, float activation) {
        const auto packed = packed_evaluation(request, 4, ink, activation, 'a');
        live->put_tensor(catalog, {1, static_cast<std::int64_t>(packed.size())}, packed);
        s->history().append_view(catalog, 4, live->read(catalog, {}).tensor);
    };
    const auto snapshot = [&](const json& args) {
        auto decoded = page_snapshot_from_json(ok(*s, "page.snapshot", args, CommandOrigin::viewer));
        REQUIRE_MESSAGE(decoded.ok(), decoded.why);
        return std::move(decoded.snapshot);
    };
    const auto check_reply = [](const PageSnapshot& view, char request, float ink, float activation) {
        REQUIRE(view.frame);
        REQUIRE(view.frame->panels.size() == 2);
        const std::array<float, 2> expected{ink, activation};
        for (std::size_t i = 0; i < expected.size(); ++i) {
            const auto& panel = *view.frame->panels[i];
            REQUIRE_MESSAGE(panel.error.ok(), panel.error.message);
            REQUIRE(panel.slots.size() == 1);
            REQUIRE(panel.sources.size() == 1);
            CHECK(panel.slots.front().evaluation_id == std::string(32, request));
            CHECK(panel.slots.front().parent_evaluation == std::string(32, 'a'));
            CHECK(panel.sources.front().evaluation_id == std::string(32, request));
            CHECK(panel.sources.front().parent_evaluation == std::string(32, 'a'));
            CHECK(panel.slots.front().tensor.element(0) == expected[i]);
        }
    };

    live->put_tensor("live:eval.single.input", {1, 2}, {99, 99});
    publish(morph, 'b', 1, 2);
    const auto first = snapshot({{"instrument", "morph"}});
    CHECK(first.open_in_app);
    check_reply(first, 'b', 1, 2);

    const auto saved = snapshot({{"instrument", "stroke_evidence"}});
    CHECK_FALSE(saved.open_in_app);
    REQUIRE(saved.frame);
    REQUIRE(saved.frame->panels.size() == 2);
    for (const auto& panel : saved.frame->panels) CHECK(panel->slots.empty());

    ok(*s, "instrument.open", {{"id", "stroke_evidence"}});
    const auto cold = snapshot({{"known_blueprint", first.blueprint_version}, {"known_frame", first.frame_version}});
    CHECK(cold.open_in_app);
    CHECK(cold.instrument == "stroke_evidence");
    REQUIRE(cold.frame);
    REQUIRE(cold.frame->panels.size() == 2);
    for (const auto& panel : cold.frame->panels) CHECK(panel->slots.empty());

    publish(stroke, 'c', 3, 4);
    const auto held = snapshot({{"cursor_step", 0}});
    check_reply(held, 'c', 3, 4);
    CHECK(held.frame->page_step == 4);
    CHECK(held.frame->cursor.live);
    const auto same = snapshot({{"cursor_step", 4}, {"known_frame", held.frame_version}});
    CHECK(same.frame_version == held.frame_version);
    CHECK_FALSE(same.frame);

    const auto generation = live->generation(stroke);
    const auto packed = packed_evaluation('d', 4, 5, 6, 'a');
    std::vector<std::uint8_t> bytes(packed.size() * sizeof(float));
    std::memcpy(bytes.data(), packed.data(), bytes.size());
    const auto retained = TensorData::from_bytes(DType::f32, {1, static_cast<std::int64_t>(packed.size())},
                                                std::move(bytes));
    REQUIRE(retained.error.ok());
    s->history().append_view(stroke, 4, retained.tensor);
    REQUIRE(live->generation(stroke) == generation);
    const auto replacement = snapshot({{"cursor_step", 4}, {"known_frame", held.frame_version}});
    CHECK(replacement.frame_version != held.frame_version);
    check_reply(replacement, 'd', 5, 6);
    const auto other = snapshot({{"instrument", "morph"}});
    CHECK_FALSE(other.open_in_app);
    check_reply(other, 'b', 1, 2);
}
