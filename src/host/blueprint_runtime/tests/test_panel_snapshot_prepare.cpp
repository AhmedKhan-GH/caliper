// The browser module prepares the panel data that it decodes from the app's snapshot
// (caliper_builder/session/panel_snapshot.h) with the same prepare_panel() as the app. These tests
// prepare the app's PanelData and its copy through the snapshot's JSON text, for every primitive, and
// find the same prepared panel: the same lines and names, colours, points, counts, cells, text and
// piece data.
#include "blueprint_runtime/blueprint_prepare.h"

#include "blueprint_test_data.h"

#include <caliper_builder/session/panel_snapshot.h>

#include <doctest/doctest.h>

#include <cmath>
#include <cstring>
#include <limits>

using namespace caliper_host;
using namespace blueprint_test;
using caliper_builder::DType;

namespace {

const char* kMetrics = "[[source]]\nid = \"m\"\ncatalog = \"table:run\"";
const char* kTensor = "[[source]]\nid = \"w\"\ncatalog = \"tensor:w\"";

PanelData through_snapshot(const PanelData& d) {
    caliper_builder::PanelSnapshotDecode r =
        caliper_builder::panel_from_snapshot_json(json::parse(caliper_builder::panel_snapshot_json(d).dump()));
    REQUIRE_MESSAGE(r.ok(), r.why);
    return std::move(r.data);
}

template <class T>
void same_numbers(const std::vector<T>& a, const std::vector<T>& b) {
    REQUIRE(a.size() == b.size());
    for (std::size_t i = 0; i < a.size(); ++i) {
        CAPTURE(i);
        CHECK(((std::isnan(double(a[i])) && std::isnan(double(b[i]))) || a[i] == b[i]));
    }
}

void same_state(const PanelState& a, const PanelState& b) {
    CHECK(a.kind == b.kind);
    CHECK(a.label == b.label);
    CHECK(a.detail == b.detail);
}

// Prepares the data and its copy through the snapshot, and checks that every part a panel draws from
// is the same.
PreparedPanel same_prepared(const blueprint::Blueprint& s, const PanelData& d) {
    REQUIRE(!s.panels.empty());
    const PreparedPanel a = prepare_panel(s, s.panels[0], d);
    const PreparedPanel b = prepare_panel(s, s.panels[0], through_snapshot(d));
    CHECK(a.id == b.id);
    CHECK(a.title == b.title);
    CHECK(a.primitive == b.primitive);
    same_state(a.state, b.state);
    same_state(a.notice, b.notice);
    CHECK(a.info == b.info);
    CHECK(a.x_label == b.x_label);
    CHECK(a.y_label == b.y_label);
    CHECK(a.z_label == b.z_label);
    CHECK(a.bounds == b.bounds);
    REQUIRE(a.series.lines.size() == b.series.lines.size());
    for (std::size_t i = 0; i < a.series.lines.size(); ++i) {
        CHECK(a.series.lines[i].name == b.series.lines[i].name);
        same_numbers(a.series.lines[i].x, b.series.lines[i].x);
        same_numbers(a.series.lines[i].y, b.series.lines[i].y);
        CHECK(a.series.lines[i].count == b.series.lines[i].count);
    }
    CHECK(a.series.x_name == b.series.x_name);
    CHECK(a.series.x_index == b.series.x_index);
    CHECK(a.grid.rows == b.grid.rows);
    CHECK(a.grid.cols == b.grid.cols);
    CHECK(a.grid.rgba == b.grid.rgba);
    same_numbers(a.grid.values, b.grid.values);
    CHECK(a.grid.vmin == b.grid.vmin);
    CHECK(a.grid.vmax == b.grid.vmax);
    same_numbers(a.points.x, b.points.x);
    same_numbers(a.points.y, b.points.y);
    same_numbers(a.points.z, b.points.z);
    CHECK(a.points.rgba == b.points.rgba);
    same_numbers(a.points.scale, b.points.scale);
    CHECK(a.points.classes == b.points.classes);
    CHECK(a.points.total == b.points.total);
    same_numbers(a.histogram.counts, b.histogram.counts);
    CHECK(a.histogram.lo == b.histogram.lo);
    CHECK(a.histogram.hi == b.histogram.hi);
    CHECK(a.table.columns == b.table.columns);
    CHECK(a.table.numeric == b.table.numeric);
    CHECK(a.table.cells == b.table.cells);
    CHECK(a.table.truncated == b.table.truncated);
    CHECK(a.text.text == b.text.text);
    CHECK(a.text.value == b.text.value);
    CHECK(a.text.has_value == b.text.has_value);
    REQUIRE(a.ui.series.size() == b.ui.series.size());
    for (const auto& [k, v] : a.ui.series) {
        same_numbers(v.x, b.ui.series.at(k).x);
        same_numbers(v.y, b.ui.series.at(k).y);
    }
    REQUIRE(a.ui.tensors.size() == b.ui.tensors.size());
    for (const auto& [k, v] : a.ui.tensors) {
        CHECK(v.shape == b.ui.tensors.at(k).shape);
        CHECK(v.dtype == b.ui.tensors.at(k).dtype);
        same_numbers(v.values, b.ui.tensors.at(k).values);
    }
    REQUIRE(a.ui.tables.size() == b.ui.tables.size());
    for (const auto& [k, v] : a.ui.tables) {
        CHECK(v.columns == b.ui.tables.at(k).columns);
        CHECK(v.rows == b.ui.tables.at(k).rows);
    }
    REQUIRE(a.ui.raw_sources.size() == b.ui.raw_sources.size());
    for (const auto& [k, v] : a.ui.raw_sources) {
        const PreparedUiRawSource& w = b.ui.raw_sources.at(k);
        CHECK(v.source_id == w.source_id);
        CHECK(v.step == w.step);
        REQUIRE(v.tensor.nbytes() == w.tensor.nbytes());
        if (v.tensor.nbytes()) CHECK(std::memcmp(v.tensor.data(), w.tensor.data(), v.tensor.nbytes()) == 0);
        CHECK(v.column_names == w.column_names);
        CHECK(v.table_rows == w.table_rows);
    }
    return a;
}

}  // namespace

TEST_CASE("panel snapshot prepare: a series of two columns over an x column, and a window of a tensor") {
    const blueprint::Blueprint s = one_panel(kMetrics, "primitive = \"series\"\nbind = { x = \"m.step\", y = [\"m.loss\", \"m.acc\"] }");
    const PreparedPanel p = same_prepared(
        s, data({column("x", "m.step", {0, 1, 2, 3}), column("y", "m.loss", {2.0, 1.0, 0.5, 0.0}, 0),
                 column("y", "m.acc", {0.1, 0.2, nullptr, 0.4}, 1)},
                blueprint::Primitive::series));
    CHECK(p.series.lines.size() == 2);
    const blueprint::Blueprint w = one_panel(kTensor, "primitive = \"series\"\nbind = { y = \"w\" }");
    SlotData y = f32("y", "w", {4}, {0.5f, 0.25f, 0.125f, 0.0625f});
    y.steps = tensor<std::int64_t>("steps", "w", DType::i64, {4}, std::vector<std::int64_t>{10, 20, 40, 80}).tensor;
    y.snapshot_step = 80;
    same_prepared(w, data({y}, blueprint::Primitive::series));
}

TEST_CASE("panel snapshot prepare: heatmaps and images of several dtypes") {
    const blueprint::Blueprint h = one_panel(kTensor, "primitive = \"heatmap\"\nbind = { values = \"w\" }");
    same_prepared(h, data({f32("values", "w", {2, 3}, {0, 1, 2, NAN, 4, 5})}, blueprint::Primitive::heatmap));
    same_prepared(h, data({tensor<double>("values", "w", DType::f64, {2, 2}, {-1.5, 0.0, 1e-9, 7.0})},
                          blueprint::Primitive::heatmap));
    const blueprint::Blueprint i = one_panel(kTensor, "primitive = \"image\"\nbind = { values = \"w\" }");
    same_prepared(i, data({tensor<uint8_t>("values", "w", DType::u8, {1, 2, 3}, std::vector<uint8_t>{255, 0, 0, 0, 128, 255})},
                          blueprint::Primitive::image));
    same_prepared(i, data({tensor<uint16_t>("values", "w", DType::f16, {2, 1}, std::vector<uint16_t>{0x3c00, 0x3800})},
                          blueprint::Primitive::image));
}

TEST_CASE("panel snapshot prepare: points with a colour list and class labels, and a histogram") {
    const blueprint::Blueprint s = one_panel(kTensor, "primitive = \"points\"\nbind = { positions = \"w\", color = \"w\" }");
    same_prepared(s, data({f32("positions", "w", {4, 2}, {0, 0, 1, 1, 2, 0, 3, 1}), f32("color", "w", {4}, {0, 3, 3, 7})},
                          blueprint::Primitive::points));
    const blueprint::Blueprint c = one_panel(kMetrics, "primitive = \"points\"\nbind = { x = \"m.x\", y = \"m.y\", color = \"m.k\" }");
    SlotData k = column("color", "m.k", {0, 1, 2});
    k.columns = {{"k", "BIGINT"}};
    same_prepared(c, data({column("x", "m.x", {0.0, 1.0, 2.0}), column("y", "m.y", {0.0, 1.0, 2.0}), k},
                          blueprint::Primitive::points));
    const blueprint::Blueprint hist = one_panel(kTensor, "primitive = \"histogram\"\nbind = { values = \"w\" }\noptions = { bins = 4 }");
    same_prepared(hist, data({f32("values", "w", {2, 4}, {0.0f, 0.5f, 1.0f, 2.5f, 3.9f, 4.0f, 9.0f, NAN})},
                             blueprint::Primitive::histogram));
}

TEST_CASE("panel snapshot prepare: a table with its columns and truncation, and a text") {
    const blueprint::Blueprint s = one_panel(kMetrics, "primitive = \"table\"\nbind = { rows = \"m\" }");
    SlotData rows = table("rows", "m", {{"step", "BIGINT"}, {"loss", "DOUBLE"}, {"name", "VARCHAR"}},
                          json::array({json::array({1, 0.5, "a"}), json::array({2, "nan", std::string(300, 'b')}),
                                       json::array({3, nullptr, "c"})}));
    rows.truncated = true;
    same_prepared(s, data({rows}, blueprint::Primitive::table));
    const blueprint::Blueprint t = one_panel(kMetrics, "primitive = \"text\"\nbind = { value = \"m.loss\" }\noptions = { text = \"Loss\" }");
    same_prepared(t, data({column("value", "m.loss", {0.5, 0.25, nullptr})}, blueprint::Primitive::text));
}

TEST_CASE("panel snapshot prepare: a ui panel gets the same series, tensors, tables and raw sources") {
    const auto bp = one_panel(kTensor, "primitive = \"ui\"\nbind = { value = \"w\", grid = \"w\", rows = \"w\" }");
    SlotData value = f32("value", "w", {}, {0.25f});
    value.snapshot_step = 88;
    SlotData grid = f32("grid", "w", {2, 3}, {1, 2, 3, 4, 5, 6});
    grid.generation = 5;
    SlotData rows = table("rows", "w", {{"step", "BIGINT"}, {"label", "VARCHAR"}}, json::array({json::array({1, "x"})}));
    same_prepared(bp, data({grid, rows, value}, blueprint::Primitive::ui));
}
