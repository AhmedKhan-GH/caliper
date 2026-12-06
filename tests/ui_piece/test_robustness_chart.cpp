#include <doctest/doctest.h>

#include "ui_piece/ui_vm.h"

#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

// The training chart of Spatial Robustness: the values at the cursor step are computed when the step or the points
// change, and the frames in between write nothing.

namespace {

struct Backend final : caliper_ui::UiBackend {
    int lines = 0;
    int scatters = 0;
    std::vector<std::string> names;

    void text(std::string_view, bool, bool) override {}
    bool button(std::string_view, float, float) override { return false; }
    std::pair<double, bool> slider(std::string_view, double v, double, double) override { return {v, false}; }
    std::pair<bool, bool> checkbox(std::string_view, bool v) override { return {v, false}; }
    bool plot_begin(std::string_view, const caliper_ui::UiPlotOptions&) override { return true; }
    void plot_line(std::string_view name, const double*, const double*, std::size_t) override {
        ++lines;
        names.emplace_back(name);
    }
    void plot_finish() override {}
};

std::string read_piece() {
    const auto path = std::filesystem::path(CALIPER_TEST_SOURCE_ROOT) / "examples/mnist/pieces/robustness_chart/1/ui.luau";
    std::ifstream in(path, std::ios::binary);
    REQUIRE_MESSAGE(in.good(), path.string());
    std::ostringstream ss;
    ss << in.rdbuf();
    return ss.str();
}

// 1,024 probe steps of history, the depth of probe.logits, for each of the three series.
caliper_ui::UiSeriesData series(double level) {
    caliper_ui::UiSeriesData s;
    for (int k = 0; k < 1024; ++k) {
        s.x.push_back(2.0 * (k + 1));
        s.y.push_back(level + 0.0001 * k);
    }
    return s;
}

struct Chart {
    caliper_ui::UiVm vm;
    Backend backend;
    caliper_ui::UiFrameInput input;
    std::vector<caliper_ui::UiStateWrite> writes;

    Chart() {
        REQUIRE_MESSAGE(vm.load(read_piece()), vm.diagnostic().message);
        input.panel_id = "robustness_chart";
        input.width = 900.0f;
        input.height = 300.0f;
        input.series["natural"] = series(0.9);
        input.series["random"] = series(0.8);
        input.series["worst"] = series(0.5);
        input.cursor.has_history = true;
        input.cursor.live = false;
        input.cursor.step = 100;
        input.cursor.latest = 2048;
    }

    caliper_ui::UiFrameResult frame() {
        backend.lines = 0;
        ++input.frame;
        auto out = vm.frame(input, backend);
        REQUIRE_MESSAGE(out.ok(), out.error.message);
        writes = out.state_writes;
        for (const auto& w : out.state_writes) input.states[w.id] = w.value;
        return out;
    }
};

}  // namespace

TEST_CASE("robustness chart: the values at the cursor step are the last probe-step values at or before it") {
    Chart c;
    c.frame();
    // Step 100 is the probe step 100, the 50th point of each series.
    CHECK(c.input.states.at("sr_acc_natural").get<double>() == doctest::Approx(0.9 + 0.0001 * 49));
    CHECK(c.input.states.at("sr_acc_random").get<double>() == doctest::Approx(0.8 + 0.0001 * 49));
    CHECK(c.input.states.at("sr_acc_worst").get<double>() == doctest::Approx(0.5 + 0.0001 * 49));
    CHECK(c.input.states.at("sr_acc_step").get<double>() == 100.0);
    // Step 101 lies between probe steps, so the value of step 100 stays.
    c.input.cursor.step = 101;
    c.frame();
    CHECK(c.input.states.at("sr_acc_step").get<double>() == 100.0);
}

TEST_CASE("robustness chart: the frames after a change of step write no state") {
    Chart c;
    c.frame();
    for (int k = 0; k < 30; ++k) {
        c.frame();
        CHECK(c.writes.empty());
    }
    c.input.cursor.step = 400;
    c.frame();
    CHECK_FALSE(c.writes.empty());
    c.frame();
    CHECK(c.writes.empty());
}

TEST_CASE("robustness chart: it draws one line for each series that has points") {
    Chart c;
    c.frame();
    CHECK(c.backend.lines == 3);
    c.input.series["grid"] = caliper_ui::UiSeriesData{{400.0}, {0.35}};
    c.frame();
    CHECK(c.backend.lines == 4);
    CHECK(c.input.states.at("sr_acc_grid").get<double>() == -1.0);  // the grid point is after step 100
    c.input.cursor.step = 400;
    c.frame();
    CHECK(c.input.states.at("sr_acc_grid").get<double>() == doctest::Approx(0.35));
}

TEST_CASE("robustness chart: before any series has a point it says so and draws no plot") {
    Chart c;
    c.input.series.clear();
    c.frame();
    CHECK(c.backend.lines == 0);
}
