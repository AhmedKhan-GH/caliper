// Tests of the panel data written field by field for the browser module (panel_snapshot.h): every
// field of PanelData, SlotData and EntityData comes back equal from its JSON, for every dtype of
// loaders/tensor.h and for the slots of every primitive, and a field that does not decode is named.
#include <caliper_builder/session/panel_snapshot.h>

#include <caliper_builder/blueprint/blueprint.h>

#include <doctest/doctest.h>

#include <cmath>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

using namespace caliper_builder;
using nlohmann::json;

namespace {

TensorData tensor_of(DType dtype, std::vector<std::int64_t> shape, std::vector<std::uint8_t> bytes) {
    TensorResult r = TensorData::from_bytes(dtype, std::move(shape), std::move(bytes));
    REQUIRE_MESSAGE(r.error.ok(), r.error.message);
    return r.tensor;
}

template <class T>
TensorData typed(DType dtype, std::vector<std::int64_t> shape, const std::vector<T>& values) {
    std::vector<std::uint8_t> bytes(values.size() * sizeof(T));
    if (!values.empty()) std::memcpy(bytes.data(), values.data(), bytes.size());
    return tensor_of(dtype, std::move(shape), std::move(bytes));
}

void same_tensor(const TensorData& a, const TensorData& b) {
    REQUIRE(a.valid() == b.valid());
    if (!a.valid()) return;
    CHECK(a.dtype() == b.dtype());
    CHECK(a.shape() == b.shape());
    REQUIRE(a.nbytes() == b.nbytes());
    if (a.nbytes() != 0) CHECK(std::memcmp(a.data(), b.data(), a.nbytes()) == 0);
}

void same_error(const Error& a, const Error& b) {
    CHECK(a.code == b.code);
    CHECK(a.message == b.message);
    CHECK(a.where == b.where);
}

void same_slot(const SlotData& a, const SlotData& b) {
    CAPTURE(a.slot);
    CAPTURE(a.index);
    CHECK(a.slot == b.slot);
    CHECK(a.index == b.index);
    CHECK(a.binding == b.binding);
    CHECK(a.source == b.source);
    CHECK(a.column == b.column);
    CHECK(a.kind == b.kind);
    same_tensor(a.tensor, b.tensor);
    REQUIRE(a.columns.size() == b.columns.size());
    for (std::size_t i = 0; i < a.columns.size(); ++i) {
        CHECK(a.columns[i].name == b.columns[i].name);
        CHECK(a.columns[i].type == b.columns[i].type);
    }
    CHECK(a.values == b.values);
    CHECK(a.truncated == b.truncated);
    CHECK(a.generation == b.generation);
    same_tensor(a.steps, b.steps);
    CHECK(a.step == b.step);
    CHECK(a.snapshot_step == b.snapshot_step);
    CHECK(a.live_only == b.live_only);
    REQUIRE(a.geometry.size() == b.geometry.size());
    for (const auto& entry : a.geometry) {
        const std::string& name = entry.first;
        CAPTURE(name);
        REQUIRE(b.geometry.count(name) == 1);
        same_tensor(entry.second, b.geometry.at(name));
    }
}

void same_panel(const PanelData& a, const PanelData& b) {
    CHECK(a.panel == b.panel);
    CHECK(a.primitive == b.primitive);
    CHECK(a.generation == b.generation);
    same_error(a.error, b.error);
    REQUIRE(a.sources.size() == b.sources.size());
    for (std::size_t i = 0; i < a.sources.size(); ++i) {
        CHECK(a.sources[i].source == b.sources[i].source);
        CHECK(a.sources[i].slot == b.sources[i].slot);
        CHECK(a.sources[i].state == b.sources[i].state);
        CHECK(a.sources[i].step == b.sources[i].step);
        CHECK(a.sources[i].on_demand == b.sources[i].on_demand);
        CHECK(a.sources[i].no_history == b.sources[i].no_history);
    }
    REQUIRE(a.slots.size() == b.slots.size());
    for (std::size_t i = 0; i < a.slots.size(); ++i) same_slot(a.slots[i], b.slots[i]);
    REQUIRE(a.entities.size() == b.entities.size());
    for (std::size_t i = 0; i < a.entities.size(); ++i) {
        CHECK(a.entities[i].path == b.entities[i].path);
        CHECK(a.entities[i].generation == b.entities[i].generation);
        same_error(a.entities[i].error, b.entities[i].error);
        REQUIRE(a.entities[i].slots.size() == b.entities[i].slots.size());
        for (std::size_t k = 0; k < a.entities[i].slots.size(); ++k) same_slot(a.entities[i].slots[k], b.entities[i].slots[k]);
    }
}

// Through the JSON text, as the page receives it.
PanelData round_trip(const PanelData& d) {
    const json parsed = json::parse(panel_snapshot_json(d).dump());
    PanelSnapshotDecode r = panel_from_snapshot_json(parsed);
    REQUIRE_MESSAGE(r.ok(), r.why);
    return std::move(r.data);
}

SlotData column(const std::string& slot, std::size_t index, const std::string& binding, json values) {
    SlotData s;
    s.slot = slot;
    s.index = index;
    s.binding = binding;
    s.source = binding.substr(0, binding.find('.'));
    s.column = binding.substr(binding.find('.') + 1);
    s.kind = SlotData::Kind::column;
    s.columns = {{s.column, "DOUBLE"}};
    s.values = std::move(values);
    return s;
}

}  // namespace

TEST_CASE("panel snapshot: a series keeps every line of a list slot, its kind, binding and cursor fields") {
    PanelData d;
    d.panel = "losses";
    d.primitive = blueprint::Primitive::series;
    d.generation = 0xfedcba9876543210ull;
    d.sources = {{"m", "x", caliper::SourceState::ready, 1200, false, false},
                 {"m", "y", caliper::SourceState::pending, std::nullopt, false, true},
                 {"eval", "y", caliper::SourceState::unavailable, -3, true, false}};
    SlotData x = column("x", 0, "m.step", {0, 1, 2, 3});
    x.generation = 7;
    SlotData a = column("y", 0, "m.loss", {2.0, 1.0, nullptr, 0.25});
    a.truncated = true;
    a.step = 1199;
    a.snapshot_step = 1200;
    SlotData b = column("y", 1, "m.acc", {0.1, "nan", "inf", -1e300});
    b.live_only = true;
    // A window over a served tensor: the step of each row.
    SlotData w;
    w.slot = "y";
    w.index = 2;
    w.binding = "probe_window";
    w.source = "probe_window";
    w.kind = SlotData::Kind::tensor;
    w.tensor = typed<float>(DType::f32, {4}, {0.5f, std::numeric_limits<float>::quiet_NaN(), -0.0f, 3.25f});
    w.steps = typed<std::int64_t>(DType::i64, {4}, {10, 20, 30, std::numeric_limits<std::int64_t>::max()});
    w.generation = std::numeric_limits<std::uint64_t>::max();
    d.slots = {x, a, b, w};
    const PanelData back = round_trip(d);
    same_panel(d, back);
    REQUIRE(back.slots.size() == 4);
    CHECK(back.slots[2].index == 1);
    CHECK(back.slots[2].kind == SlotData::Kind::column);
    CHECK(std::isnan(back.slots[3].tensor.element(1)));
    CHECK(std::signbit(back.slots[3].tensor.element(2)));
}

TEST_CASE("panel snapshot: every dtype keeps its bytes, shape and type") {
    const std::vector<std::pair<DType, std::size_t>> dtypes = {
        {DType::u8, 1},  {DType::i8, 1},  {DType::u16, 2}, {DType::i16, 2}, {DType::u32, 4},  {DType::i32, 4},
        {DType::u64, 8}, {DType::i64, 8}, {DType::f16, 2}, {DType::f32, 4}, {DType::f64, 8}, {DType::boolean, 1}};
    for (const auto& entry : dtypes) {
        const DType dtype = entry.first;
        const std::size_t width = entry.second;
        CAPTURE(dtype_name(dtype));
        REQUIRE(dtype_size(dtype) == width);
        // Many byte values, in a shape of rank 3 whose byte count is not always a multiple of 3, so
        // that the base64 of some dtypes ends in padding.
        const std::int64_t n = dtype == DType::boolean ? 5 : 7;
        std::vector<std::uint8_t> bytes(static_cast<std::size_t>(n) * 2 * width);
        for (std::size_t i = 0; i < bytes.size(); ++i)
            bytes[i] = dtype == DType::boolean ? static_cast<std::uint8_t>(i % 2) : static_cast<std::uint8_t>(i * 37 + 11);
        SlotData s;
        s.slot = "values";
        s.binding = "w";
        s.source = "w";
        s.tensor = tensor_of(dtype, {1, n, 2}, bytes);
        PanelData d;
        d.panel = "p";
        d.primitive = blueprint::Primitive::heatmap;
        d.slots = {s};
        same_panel(d, round_trip(d));
    }
    // A scalar and an empty tensor.
    PanelData d;
    d.panel = "p";
    d.primitive = blueprint::Primitive::text;
    SlotData scalar;
    scalar.slot = "value";
    scalar.tensor = typed<double>(DType::f64, {}, {std::numeric_limits<double>::infinity()});
    SlotData empty;
    empty.slot = "values";
    empty.tensor = tensor_of(DType::f32, {0, 3}, {});
    d.slots = {scalar, empty};
    same_panel(d, round_trip(d));
}

TEST_CASE("panel snapshot: tables, texts and cells keep their columns, rows and truncation") {
    PanelData d;
    d.panel = "runs";
    d.primitive = blueprint::Primitive::table;
    SlotData t;
    t.slot = "rows";
    t.binding = "runs";
    t.source = "runs";
    t.kind = SlotData::Kind::table;
    t.columns = {{"name", "VARCHAR"}, {"loss", "DOUBLE"}, {"tags", "VARCHAR[]"}, {"steps", "BIGINT"}};
    t.values = json::array({json::array({"a", 0.5, json::array({"x", "y"}), 100}),
                            json::array({std::string(300, 'z'), nullptr, json::array(), -1}),
                            json::array({"\xe2\x80\x94 unicode", "-inf", json::object({{"k", 1}}), 9007199254740993ll})});
    t.truncated = true;
    t.generation = 3;
    d.slots = {t};
    same_panel(d, round_trip(d));

    // A number cell that is not finite is written as the catalog spells it.
    PanelData n;
    n.panel = "text";
    n.primitive = blueprint::Primitive::text;
    n.slots = {column("value", 0, "m.loss", {std::numeric_limits<double>::quiet_NaN(), 1.5,
                                             -std::numeric_limits<double>::infinity()})};
    const PanelData back = round_trip(n);
    REQUIRE(back.slots.size() == 1);
    CHECK(back.slots[0].values == json::array({"nan", 1.5, "-inf"}));
}

TEST_CASE("panel snapshot: a scene panel keeps its entities, their errors and an operator's geometry") {
    PanelData d;
    d.panel = "world";
    d.primitive = blueprint::Primitive::scene;
    d.error = Error("resolve.out_of_range", "The index 12 is past 9.", "source[2].transform[0].index");
    SlotData surface;
    surface.slot = "geometry";
    surface.binding = "grid";
    surface.source = "grid";
    surface.geometry["positions"] = typed<float>(DType::f32, {2, 2, 3}, {0, 0, 1, 1, 0, 2, 0, 1, 3, 1, 1, 4});
    surface.geometry["values"] = typed<double>(DType::f64, {2, 2}, {1, 2, 3, 4});
    surface.geometry["rows"] = typed<std::int32_t>(DType::i32, {2}, {0, 1});
    EntityData e1;
    e1.path = "net/layers";
    e1.generation = 99;
    e1.slots = {surface, column("color", 0, "m.acc", {0.1, 0.2, 0.3, 0.4})};
    EntityData e2;
    e2.path = "net/broken";
    e2.error = Error("entity.length", "positions has 4 rows and color 3.", "entity[1].color");
    d.entities = {e1, e2};
    same_panel(d, round_trip(d));
}

TEST_CASE("panel snapshot: base64 of every length round-trips, and a bad text is refused") {
    for (std::size_t n = 0; n < 9; ++n) {
        std::vector<std::uint8_t> bytes(n);
        for (std::size_t i = 0; i < n; ++i) bytes[i] = static_cast<std::uint8_t>(255 - i * 29);
        std::vector<std::uint8_t> back;
        REQUIRE(snapshot_unbase64(snapshot_base64(bytes.data(), bytes.size()), &back));
        CHECK(back == bytes);
    }
    std::vector<std::uint8_t> out;
    CHECK(snapshot_base64(reinterpret_cast<const std::uint8_t*>("Man"), 3) == "TWFu");
    CHECK(snapshot_base64(reinterpret_cast<const std::uint8_t*>("Ma"), 2) == "TWE=");
    CHECK(!snapshot_unbase64("TWF", &out));
    CHECK(!snapshot_unbase64("TW=u", &out));
    CHECK(!snapshot_unbase64("TWF*", &out));
    CHECK(!snapshot_unbase64("TQ==TWFu", &out));
}

TEST_CASE("panel snapshot: the first field that does not decode is named") {
    PanelData d;
    d.panel = "p";
    d.primitive = blueprint::Primitive::series;
    SlotData s;
    s.slot = "y";
    s.tensor = typed<float>(DType::f32, {2}, {1.0f, 2.0f});
    d.slots = {s};
    const json good = panel_snapshot_json(d);
    {
        json bad = good;
        bad["slots"][0]["tensor"]["base64"] = "AAAA";   // 3 bytes for two f32 values
        const PanelSnapshotDecode r = panel_from_snapshot_json(bad);
        CHECK(r.why.rfind("panel.slots[0].tensor:", 0) == 0);
    }
    {
        json bad = good;
        bad["slots"][0]["kind"] = "cube";
        CHECK(panel_from_snapshot_json(bad).why == "panel.slots[0].kind: not tensor, column or table");
    }
    {
        json bad = good;
        bad["slots"][0].erase("binding");
        CHECK(panel_from_snapshot_json(bad).why == "panel.slots[0].binding: missing");
    }
    {
        json bad = good;
        bad["primitive"] = "chart";
        CHECK(panel_from_snapshot_json(bad).why == "panel.primitive: not a primitive");
    }
    {
        json bad = good;
        bad["slots"][0]["tensor"]["dtype"] = "f128";
        CHECK(panel_from_snapshot_json(bad).why == "panel.slots[0].tensor: no known dtype");
    }
    CHECK(panel_from_snapshot_json(json::array()).why == "panel: not an object");
}
