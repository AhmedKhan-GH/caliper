#include <doctest/doctest.h>

#include "ui_piece/ui_vm.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

// The shift scan of the mnist_probe_scores piece (Scores And Measures): it sends scores requests of whole digits, keeps its last
// complete scan with the step label and the measures until a newer scan is complete, and starts one scan at a
// time. A synthetic reply stands in for the run (shape [rows, 12]: the tag, the step, 10 log-probabilities).

namespace {

constexpr int kDigits = 512;

struct Backend final : caliper_ui::UiBackend {
    std::vector<std::string> texts;
    int progress_bars = 0;
    int rect_fills = 0;
    std::vector<float> bars;  // the fractions of the progress bars of this frame
    bool click_rescan = false;
    float panel_width = 320.0f;
    float panel_height = 240.0f;
    float probabilities_height = 0.0f;

    void text(std::string_view content, bool, bool) override { texts.emplace_back(content); }
    bool button(std::string_view label, float, float) override { return click_rescan && label.find("Rescan") != std::string_view::npos; }
    std::pair<double, bool> slider(std::string_view, double v, double, double) override { return {v, false}; }
    std::pair<bool, bool> checkbox(std::string_view, bool v) override { return {v, false}; }
    bool plot_begin(std::string_view, const caliper_ui::UiPlotOptions&) override { return true; }
    void plot_line(std::string_view, const double*, const double*, std::size_t) override {}
    void plot_finish() override {}
    std::pair<float, float> avail_size() override { return {panel_width, panel_height}; }
    bool area_begin(std::string_view id, float, float, float, float height, const caliper_ui::UiAreaOptions&) override {
        if (id == "probabilities") probabilities_height = height * panel_height;
        return true;
    }
    void progress_bar(float fraction, std::optional<std::string_view>) override {
        ++progress_bars;
        bars.push_back(fraction);
    }
    void canvas_rect_filled(float, float, float, float, std::uint32_t) override { ++rect_fills; }
    bool shows(const std::string& part) const {
        return std::any_of(texts.begin(), texts.end(), [&](const std::string& s) { return s.find(part) != std::string::npos; });
    }
    bool has_bar(float fraction) const {
        return std::any_of(bars.begin(), bars.end(), [&](float f) { return std::fabs(f - fraction) < 1e-4f; });
    }
    std::string all_texts() const {
        std::string out;
        for (const std::string& s : texts) out += "[" + s + "]";
        return out;
    }
};

std::string read_file(const std::filesystem::path& p) {
    std::ifstream in(p, std::ios::binary);
    REQUIRE_MESSAGE(in.good(), p.string());
    std::ostringstream ss;
    ss << in.rdbuf();
    return ss.str();
}

caliper_ui::UiTensorData tensor(std::vector<std::int64_t> shape, std::vector<double> values, std::uint64_t generation = 0) {
    caliper_ui::UiTensorData t;
    t.shape = std::move(shape);
    t.dtype = "f32";
    t.values = std::move(values);
    t.generation = generation;
    return t;
}

struct Probe {
    caliper_ui::UiVm vm;
    Backend backend;
    caliper_ui::UiFrameInput input;
    std::vector<caliper_ui::UiCommandCall> sent;
    std::uint64_t generation = 0;
    std::uint64_t last_steps = 0;
    double last_ms = 0.0;
    int next_id = 1;  // first position of the next request that a reply answers

    Probe() {
        REQUIRE_MESSAGE(vm.load(read_file(std::filesystem::path(CALIPER_TEST_SOURCE_ROOT) / "examples/mnist/pieces/mnist_probe_scores/2/ui.luau")),
                        vm.diagnostic().message);
        input.panel_id = "probe_stage";
        input.run_state = "running";  // every test starts in a running run, so that a change of the state is a real change
        input.width = 960.0f;
        input.height = 600.0f;
        input.dt = 1.0f / 60.0f;
        // The landscape panel has published the scores of digit 0, as it does once its job is complete.
        input.states = {{"probe_digit", 0}, {"sr_digit", 0}};
        for (int page = 0; page < 8; ++page)
            input.tensors["images_" + std::to_string(page)] = tensor({64, 784}, std::vector<double>(64 * 784, 0.25));
        input.tensors["labels"] = tensor({kDigits}, std::vector<double>(kDigits, 3.0));
        model_step(10);
    }

    void model_step(std::int64_t step) {
        input.step = step;
        input.cursor.step = input.cursor.latest = step;
        input.cursor.has_history = true;
        input.series["loss"] = {{static_cast<double>(step - 1)}, {0.5}};
        input.tensors["loss"] = tensor({}, {0.5}, static_cast<std::uint64_t>(step));
    }

    void frame() {
        backend.texts.clear();
        backend.progress_bars = 0;
        backend.rect_fills = 0;
        backend.bars.clear();
        ++input.frame;
        const auto out = vm.frame(input, backend);
        REQUIRE_MESSAGE(out.ok(), out.error.message);
        last_steps = out.steps_used;
        last_ms = out.frame_ms;
        for (const auto& w : out.state_writes) input.states[w.id] = w.value;
        for (const auto& c : out.commands) sent.push_back(c);
    }

    static std::size_t rows_of(const caliper_ui::UiCommandCall& c) { return c.buffers.at("values")->size() / (784 * sizeof(float)); }

    // The reply to the last request. Every digit of the probe set predicts class 3, except that each fourth digit
    // predicts class 5 one pixel down (position 8 of its nine), so that the measures are known.
    caliper_ui::UiTensorData reply(const caliper_ui::UiCommandCall& call, double step, int tag_offset = 0) {
        const std::size_t rows = rows_of(call);
        std::vector<double> v(rows * 12, 0.0);
        for (std::size_t r = 0; r < rows; ++r) {
            const int id = next_id + static_cast<int>(r);
            const int digit = (id - 1) / 9;
            const int cell = (id - 1) % 9;
            const int top = (digit % 4 == 0 && cell == 7) ? 5 : 3;
            v[r * 12] = call.args.at("tag").get<int>() + tag_offset;
            v[r * 12 + 1] = step;
            for (int c = 0; c < 10; ++c) v[r * 12 + 2 + static_cast<std::size_t>(c)] = std::log(c == top ? 0.8 : 0.2 / 9.0);
        }
        return tensor({static_cast<std::int64_t>(rows), 12}, std::move(v), ++generation);
    }

    // Answers the last request and runs one frame.
    void answer_last(double step) {
        REQUIRE_FALSE(sent.empty());
        const auto& call = sent.back();
        input.tensors["eval_reply"] = reply(call, step);
        next_id += static_cast<int>(rows_of(call));
        frame();
    }

    void complete_first_scan(double step_a, double step_b) {
        frame();
        answer_last(step_a);
        answer_last(step_b);
        next_id = 1;
    }
};

}  // namespace

TEST_CASE("probe scan: a compact Scores panel keeps space for the class bars and labels") {
    Probe p;
    p.backend.panel_height = 250.0f;
    p.frame();
    CHECK(p.backend.probabilities_height > p.backend.text_line_height());
}

TEST_CASE("probe scan: the shift scan sends requests of whole digits that cover every digit and shift once") {
    Probe p;
    p.frame();
    REQUIRE(p.sent.size() == 1);
    CHECK(p.sent[0].name == "run.eval");
    CHECK(p.sent[0].args.at("reply") == "scores");
    CHECK(p.sent[0].args.at("key") == "scan");
    const std::size_t first = Probe::rows_of(p.sent[0]);
    CHECK(first % 9 == 0);
    p.answer_last(10);
    REQUIRE(p.sent.size() == 2);
    const std::size_t second = Probe::rows_of(p.sent[1]);
    CHECK(second % 9 == 0);
    CHECK(first + second == static_cast<std::size_t>(kDigits * 9));
}

TEST_CASE("probe scan: the request holds each digit moved by each of the nine one-pixel shifts with black fill") {
    Probe p;
    // A bright pixel at column 5, row 5 of digit 0, on a gray background.
    for (std::size_t k = 0; k < 784; ++k) p.input.tensors["images_0"].values[k] = 0.25;
    p.input.tensors["images_0"].values[5 * 28 + 5] = 1.0;
    p.frame();
    REQUIRE(p.sent.size() == 1);
    const auto& bytes = *p.sent[0].buffers.at("values");
    auto value = [&](int cell, int row, int col) {
        float v;
        std::memcpy(&v, bytes.data() + ((static_cast<std::size_t>(cell) * 784) + static_cast<std::size_t>(row * 28 + col)) * sizeof(float), sizeof(float));
        return static_cast<double>(v);
    };
    const double fill = (0.0 - 0.1307) / 0.3081;
    const double gray = (0.25 - 0.1307) / 0.3081;
    const double bright = (1.0 - 0.1307) / 0.3081;
    // Cell 5 is the shift of +1 pixel right and 0 down (cell = (dy + 1) * 3 + dx + 1).
    CHECK(value(5, 5, 6) == doctest::Approx(bright));
    CHECK(value(5, 5, 5) == doctest::Approx(gray));
    CHECK(value(5, 5, 0) == doctest::Approx(fill));
    // Cell 0 is the shift of 1 pixel left and 1 up, and cell 8 is 1 pixel right and 1 down.
    CHECK(value(0, 4, 4) == doctest::Approx(bright));
    CHECK(value(0, 27, 27) == doctest::Approx(fill));
    CHECK(value(8, 6, 6) == doctest::Approx(bright));
    CHECK(value(8, 0, 10) == doctest::Approx(fill));
    // Cell 4 is no shift.
    CHECK(value(4, 5, 5) == doctest::Approx(bright));
    CHECK(value(4, 20, 20) == doctest::Approx(gray));
}

TEST_CASE("probe scan: a complete scan is processed once, and the frames after it cost a fraction of the frame that took it") {
    Probe p;
    p.frame();
    const double request_ms = p.last_ms;
    p.answer_last(10);
    const std::uint64_t request_frame = p.last_steps;
    p.answer_last(11);
    const std::uint64_t accept_frame = p.last_steps;
    const double accept_ms = p.last_ms;
    double steady_ms = 0.0;  // the frame that takes the last reply and measures the scan
    p.next_id = 1;
    // The scan is complete, the model has no newer step, and nothing changes: the draw reads cached values.
    std::uint64_t most = 0;
    for (int k = 0; k < 40; ++k) {
        p.frame();
        steady_ms = std::max(steady_ms, p.last_ms);
        most = std::max(most, p.last_steps);
        CHECK(p.backend.shows("Top-1 Change: 25.0%"));
    }
    CHECK(most * 3 < accept_frame);
    MESSAGE("frame ms: first request " << request_ms << ", accept " << accept_ms << ", steady max " << steady_ms << "; steps: request " << request_frame << ", accept " << accept_frame << ", steady max " << most);
}

TEST_CASE("probe scan: a complete scan gives the measures and a label with both steps") {
    Probe p;
    p.complete_first_scan(10, 11);
    p.frame();
    CHECK(p.backend.shows("Top-1 Change: 25.0%"));
    CHECK(p.backend.shows("Consistency: 95.1%"));
    CHECK(p.backend.shows("scanned at steps 10 to 11"));
    // The published steps are the numbers of the label.
    CHECK(p.input.states["sr_scan_step_lo"].get<int>() == 10);
    CHECK(p.input.states["sr_scan_step_hi"].get<int>() == 11);
}

TEST_CASE("probe scan: the label names one step when both requests are served at one step") {
    Probe p;
    p.complete_first_scan(12, 12);
    p.frame();
    CHECK(p.backend.shows("scanned at step 12"));
    CHECK_FALSE(p.backend.shows("steps 12"));
    CHECK(p.input.states["sr_scan_step_lo"].get<int>() == 12);
    CHECK(p.input.states["sr_scan_step_hi"].get<int>() == 12);
}

TEST_CASE("probe scan: a new step keeps the shown scan, its label and its measures while the next scan builds") {
    Probe p;
    p.complete_first_scan(10, 11);
    p.model_step(12);
    p.frame();
    p.frame();
    CHECK(p.backend.shows("Top-1 Change: 25.0%"));
    CHECK(p.backend.shows("Consistency: 95.1%"));
    CHECK(p.backend.shows("scanned at steps 10 to 11"));
    CHECK(p.backend.progress_bars == 0);
    // The published steps keep the shown scan's steps while the next scan builds.
    CHECK(p.input.states["sr_scan_step_lo"].get<int>() == 10);
    CHECK(p.input.states["sr_scan_step_hi"].get<int>() == 11);
}

TEST_CASE("probe scan: a new step starts the next scan once the shown scan is complete") {
    Probe p;
    p.complete_first_scan(10, 11);
    const auto before = p.sent.size();
    p.frame();
    CHECK(p.sent.size() == before);  // the model has no newer step
    p.model_step(12);
    p.frame();
    CHECK(p.sent.size() == before + 1);
}

TEST_CASE("probe scan: a step while a scan is in flight starts no second scan and no second request") {
    Probe p;
    p.frame();
    REQUIRE(p.sent.size() == 1);
    for (int step = 11; step <= 14; ++step) {
        p.model_step(step);
        p.frame();
    }
    CHECK(p.sent.size() == 1);
    p.answer_last(14);
    CHECK(p.sent.size() == 2);
}

TEST_CASE("probe scan: the next scan replaces the shown scan only when it is complete") {
    Probe p;
    p.complete_first_scan(10, 11);
    p.model_step(12);
    p.frame();
    p.answer_last(12);
    p.frame();
    CHECK(p.backend.shows("scanned at steps 10 to 11"));
    p.answer_last(13);
    p.frame();
    CHECK(p.backend.shows("scanned at steps 12 to 13"));
}

TEST_CASE("probe scan: a reply that carries another tag is dropped") {
    Probe p;
    p.frame();
    p.input.tensors["eval_reply"] = p.reply(p.sent.back(), 10, 1);
    p.frame();
    CHECK(p.sent.size() == 1);
    CHECK_FALSE(p.backend.shows("Top-1 Change"));
}

TEST_CASE("probe scan: a reattached paused run ignores the retired reply and completes the new scan") {
    Probe p;
    p.input.run_state = "paused";
    auto scan_requests = [&] {
        std::vector<const caliper_ui::UiCommandCall*> requests;
        for (const auto& call : p.sent)
            if (call.args.value("key", "") == "scan") requests.push_back(&call);
        return requests;
    };

    p.frame();
    REQUIRE(scan_requests().size() == 1);
    const auto retired = *scan_requests().front();
    p.input.run_state = std::nullopt;
    p.frame();
    CHECK(scan_requests().size() == 1);
    p.input.run_state = "paused";
    p.frame();
    REQUIRE(scan_requests().size() == 2);
    const auto first = *scan_requests().back();
    CHECK(first.args.at("tag") != retired.args.at("tag"));

    p.input.tensors["eval_reply"] = p.reply(retired, 10);
    p.frame();
    CHECK(scan_requests().size() == 2);
    CHECK(p.input.states.at("sr_scan_digits") == 0);

    p.input.tensors["eval_reply"] = p.reply(first, 10);
    p.next_id += static_cast<int>(Probe::rows_of(first));
    p.frame();
    REQUIRE(scan_requests().size() == 3);
    const auto& second = *scan_requests().back();
    CHECK(Probe::rows_of(first) + Probe::rows_of(second) == static_cast<std::size_t>(kDigits * 9));
    p.input.tensors["eval_reply"] = p.reply(second, 10);
    p.frame();
    CHECK(p.input.states.at("sr_scan_digits") == kDigits);
    CHECK(p.input.states.at("sr_scan_step_lo") == 10);
    CHECK(p.input.states.at("sr_scan_step_hi") == 10);
}

TEST_CASE("probe scan: a reply that is no newer than the data at the send is dropped") {
    Probe p;
    p.input.tensors["eval_reply"] = tensor({1, 12}, std::vector<double>(12, 0.0), 5);
    p.frame();
    auto stale = p.reply(p.sent.back(), 10);
    stale.generation = 5;
    p.input.tensors["eval_reply"] = stale;
    p.frame();
    CHECK(p.sent.size() == 1);
}

TEST_CASE("probe scan: another digit only changes what is shown, with no request and no scan reset") {
    Probe p;
    p.complete_first_scan(10, 11);
    const auto before = p.sent.size();
    p.input.states["probe_digit"] = 7;
    p.frame();
    p.frame();
    CHECK(p.sent.size() == before);
    CHECK(p.backend.shows("Top-1 Change: 25.0%"));
}

TEST_CASE("probe scan: Rescan starts a new scan and the shown scan stays") {
    Probe p;
    p.complete_first_scan(10, 11);
    const auto before = p.sent.size();
    p.backend.click_rescan = true;
    p.frame();
    p.backend.click_rescan = false;
    p.frame();
    CHECK(p.sent.size() == before + 1);
    CHECK(p.backend.shows("Top-1 Change: 25.0%"));
}

TEST_CASE("probe scan: no request is sent again because of time alone") {
    Probe p;
    p.frame();
    const auto count = p.sent.size();
    REQUIRE(count >= 1);
    p.input.dt = 5.0f;
    for (int k = 0; k < 12; ++k) p.frame();
    CHECK(p.sent.size() == count);
}

TEST_CASE("probe scan: when the run ends the request and the scan in flight are dropped, the shown scan stays, and a returning run starts a scan") {
    Probe p;
    p.complete_first_scan(10, 11);
    p.frame();
    REQUIRE(p.backend.shows("Top-1 Change: 25.0%"));
    p.model_step(12);  // a newer step starts the next scan
    p.frame();
    const auto request = p.sent.back();
    const auto before = p.sent.size();
    p.input.run_state = std::nullopt;
    for (int k = 0; k < 4; ++k) {
        p.frame();
        CHECK_MESSAGE(p.sent.size() == before, "frame " << k << " sent a request while no run was attached");
        CHECK(p.backend.shows("Top-1 Change: 25.0%"));
        CHECK(p.backend.shows("scanned at steps 10 to 11"));
    }
    p.input.tensors["eval_reply"] = p.reply(request, 12);
    p.frame();
    CHECK(p.sent.size() == before);
    CHECK(p.backend.shows("scanned at steps 10 to 11"));
    p.input.run_state = "running";
    p.frame();
    CHECK(p.sent.size() > before);
}

TEST_CASE("probe scan: a new run before its first step drops the shown scan and its measures and starts again") {
    Probe p;
    p.complete_first_scan(10, 11);
    p.frame();
    REQUIRE(p.backend.shows("Top-1 Change: 25.0%"));
    p.input.run_state = "none";
    p.frame();
    CHECK_MESSAGE(!p.backend.shows("Top-1 Change"), p.backend.all_texts());
    CHECK_MESSAGE(p.backend.shows("Scanning 0 of 512 digits"), p.backend.all_texts());
}

TEST_CASE("probe scan: a panel that cannot evaluate sends nothing and shows no loading text") {
    Probe p;
    p.input.can_evaluate = false;
    p.frame();
    // The newest native scan reply contains only the second half of the digits.
    caliper_ui::UiCommandCall last_chunk;
    last_chunk.buffers["values"] = std::make_shared<const std::vector<std::uint8_t>>(kDigits / 2 * 9 * 784 * sizeof(float));
    last_chunk.args = nlohmann::json{{"tag", 4}};
    p.input.tensors["eval_reply"] = p.reply(last_chunk, 12);
    p.frame();
    CHECK(p.sent.empty());
    CHECK(p.backend.progress_bars == 0);
    CHECK_FALSE(p.backend.shows("Loading"));
    CHECK_FALSE(p.backend.shows("Awaiting"));
    CHECK_FALSE(p.backend.shows("Top-1 Change"));
    CHECK(p.input.states.at("sr_scan_digits") == 0);
    CHECK(p.backend.shows("Read-only view: model evaluation is unavailable."));
}

TEST_CASE("probe scan: a panel that cannot evaluate measures the stored scan of its source") {
    Probe p;
    p.input.can_evaluate = false;
    // One whole scan: every digit with its nine shifts, as a stored reply holds it.
    caliper_ui::UiCommandCall whole;
    whole.buffers["values"] = std::make_shared<const std::vector<std::uint8_t>>(kDigits * 9 * 784 * sizeof(float));
    whole.args = nlohmann::json{{"tag", 4}};
    p.input.tensors["eval_reply"] = p.reply(whole, 12);
    p.frame();
    p.frame();
    CHECK(p.sent.empty());
    CHECK(p.backend.shows("Top-1 Change: 25.0%"));
    CHECK(p.backend.shows("scanned at step 12"));
}

TEST_CASE("probe scan: a read-only view sends nothing (the old piece also passes this)") {
    Probe p;
    p.input.viewer_only = true;
    p.frame();
    CHECK(p.sent.empty());
}

TEST_CASE("probe scan: after a change of digit no score, true class or wrong count of the old digit shows") {
    Probe p;
    p.complete_first_scan(7, 8);
    auto labels = p.input.tensors["labels"];
    labels.values[9] = 7.0;
    p.input.tensors["labels"] = labels;
    // The landscape published digit 0: its scores, its prediction and its wrong count.
    p.input.states["sr_wrong"] = 55;
    p.input.states["sr_pred"] = 4;
    p.input.states["sr_loss"] = 0.3;
    for (int c = 0; c < 10; ++c) p.input.states["sr_score_" + std::to_string(c)] = 0.1;
    p.input.states["sr_land_done"] = 13;
    p.input.states["sr_land_total"] = 13;
    p.frame();
    CHECK(p.backend.shows("Wrong grid points: 55 of 775"));
    CHECK(p.backend.shows("Predicted 4"));
    CHECK(p.backend.progress_bars == 0);
    // Another digit, which the landscape has not published yet: what is known of it shows, and nothing of digit 0.
    p.input.states["probe_digit"] = 9;
    p.input.states["sr_land_done"] = 0;
    p.frame();
    CHECK(p.backend.shows("Probe 9  /  True Class 7"));
    CHECK_FALSE(p.backend.shows("55 of 775"));
    CHECK_FALSE(p.backend.shows("Predicted 4"));
    CHECK(p.backend.shows("Wrong grid points: \xe2\x80\x94"));
    CHECK(p.backend.shows("Scanning 0 of 13 up-down shifts"));
    CHECK(p.backend.progress_bars == 1);
}

// ---- The grid pass: the grid accuracy of the paper over the probe digits, one digit for each request with key "grid",
// only while the run is paused or finished. Each test below must fail on a piece with no grid pass.

namespace {

constexpr int kGridRows = 776;  // the natural digit, then the 775 grid points

std::size_t grid_count(const Probe& p) {
    return static_cast<std::size_t>(std::count_if(p.sent.begin(), p.sent.end(), [](const caliper_ui::UiCommandCall& c) {
        return c.name == "run.eval" && c.args.value("key", std::string()) == "grid";
    }));
}

const caliper_ui::UiCommandCall& last_grid(const Probe& p) {
    for (auto it = p.sent.rbegin(); it != p.sent.rend(); ++it)
        if (it->name == "run.eval" && it->args.value("key", std::string()) == "grid") return *it;
    FAIL("no request with key grid was sent");
    return p.sent.back();
}

// The digits that the plan makes wrong at one grid row only, by the position of their request: the row differs.
int wrong_row_of(std::size_t position) {
    switch (position) {
        case 10: return 1;
        case 200: return 400;
        case 511: return 775;
        default: return 0;
    }
}

caliper_ui::UiTensorData grid_reply(Probe& p, const caliper_ui::UiCommandCall& call, std::size_t position, double step, int tag_offset = 0) {
    std::vector<double> v(static_cast<std::size_t>(kGridRows) * 12, 0.0);
    const int wrong_row = wrong_row_of(position);
    for (int r = 0; r < kGridRows; ++r) {
        const std::size_t base = static_cast<std::size_t>(r) * 12;
        v[base] = call.args.at("tag").get<int>() + tag_offset;
        v[base + 1] = step;
        const int top = (r == wrong_row && r > 0) ? 5 : 3;
        for (int c = 0; c < 10; ++c) v[base + 2 + static_cast<std::size_t>(c)] = std::log(c == top ? 0.8 : 0.2 / 9.0);
    }
    return tensor({kGridRows, 12}, std::move(v), ++p.generation);
}

// Answers the newest grid request and runs frames until the next grid request is sent, or up to six frames.
void answer_grid(Probe& p, double step, int tag_offset = 0) {
    const std::size_t position = grid_count(p) - 1;
    p.input.tensors["grid_reply"] = grid_reply(p, last_grid(p), position, step, tag_offset);
    const std::size_t before = grid_count(p);
    for (int k = 0; k < 6; ++k) {
        p.frame();
        if (grid_count(p) > before) return;
    }
}

}  // namespace

TEST_CASE("grid pass: while the run is running no request with key grid is sent") {
    Probe p;
    p.input.run_state = "running";
    p.model_step(12);
    for (int k = 0; k < 30; ++k) p.frame();
    CHECK(grid_count(p) == 0);
    CHECK_FALSE(p.backend.shows("on the grid"));
}

TEST_CASE("grid pass: with the run paused one request is sent for one digit over the 5 by 5 by 31 attack space of the paper") {
    Probe p;
    p.input.run_state = "paused";
    p.model_step(12);
    p.frame();
    REQUIRE(grid_count(p) == 1);
    const auto& call = last_grid(p);
    CHECK(call.args.at("reply") == "scores");
    REQUIRE(call.args.at("shape").size() == 4);
    CHECK(call.args.at("shape")[0] == 1);
    CHECK(call.args.at("shape")[1] == 1);
    CHECK(call.args.at("shape")[2] == 28);
    CHECK(call.args.at("shape")[3] == 28);
    const auto& affine = call.args.at("expand").at("affine");
    const std::vector<double> five = {-3.0, -1.5, 0.0, 1.5, 3.0};
    REQUIRE(affine.at("dx").size() == five.size());
    REQUIRE(affine.at("dy").size() == five.size());
    for (std::size_t k = 0; k < five.size(); ++k) {
        CHECK(affine.at("dx")[k].get<double>() == doctest::Approx(five[k]));
        CHECK(affine.at("dy")[k].get<double>() == doctest::Approx(five[k]));
    }
    REQUIRE(affine.at("angles").size() == 31);
    for (std::size_t k = 0; k < 31; ++k) CHECK(affine.at("angles")[k].get<double>() == doctest::Approx(-30.0 + 2.0 * static_cast<double>(k)));
    CHECK(affine.at("fill").get<double>() == doctest::Approx((0.0 - 0.1307) / 0.3081));
    // The Grid line shows the progress of the pass with its counts.
    CHECK_MESSAGE(p.backend.shows("Scanning 0 of 512 digits"), p.backend.all_texts());
    CHECK(p.backend.has_bar(0.0f));
}

TEST_CASE("grid pass: each reply is taken by its tag, the next digit follows, and the 512th reply gives the step and the value") {
    Probe p;
    p.input.run_state = "paused";
    p.model_step(12);
    p.frame();
    REQUIRE(grid_count(p) == 1);
    // A reply that carries another tag is ignored: no next request, the same count.
    p.input.tensors["grid_reply"] = grid_reply(p, last_grid(p), 0, 12.0, 1);
    p.frame();
    CHECK(grid_count(p) == 1);
    CHECK(p.backend.shows("Scanning 0 of 512 digits"));
    // Digits 10, 200 and 511 are wrong at a single grid row each, thus 509 of 512 are right.
    for (int digit = 0; digit < 512; ++digit) {
        REQUIRE_MESSAGE(grid_count(p) == static_cast<std::size_t>(digit) + 1, "digit " << digit);
        answer_grid(p, 12.0);
        if (digit == 0) {
            CHECK_MESSAGE(p.backend.shows("Scanning 1 of 512 digits"), p.backend.all_texts());
            CHECK(p.backend.has_bar(1.0f / 512.0f));
        }
        if (digit == 255) CHECK(p.backend.has_bar(256.0f / 512.0f));
    }
    p.frame();
    CHECK(grid_count(p) == 512);
    REQUIRE(p.input.states.contains("sr_grid_step"));
    REQUIRE(p.input.states.contains("sr_grid_value"));
    CHECK(p.input.states.at("sr_grid_step").get<int>() == 12);
    CHECK(p.input.states.at("sr_grid_value").get<double>() == doctest::Approx(509.0 / 512.0));
    CHECK_FALSE(p.backend.shows("on the grid"));
    // The same step while the run stays paused starts no second pass.
    for (int k = 0; k < 40; ++k) p.frame();
    CHECK(grid_count(p) == 512);
}

TEST_CASE("grid pass: a change to running in the middle of the pass drops it, and no further grid request is sent") {
    Probe p;
    p.input.run_state = "paused";
    p.model_step(12);
    p.frame();
    for (int digit = 0; digit < 5; ++digit) answer_grid(p, 12.0);
    REQUIRE(grid_count(p) == 6);
    p.input.run_state = "running";
    for (int k = 0; k < 40; ++k) p.frame();
    CHECK(grid_count(p) == 6);
    CHECK_FALSE(p.input.states.contains("sr_grid_value"));
    // A late reply of the dropped pass changes nothing.
    p.input.tensors["grid_reply"] = grid_reply(p, last_grid(p), 5, 12.0);
    p.frame();
    CHECK(grid_count(p) == 6);
    CHECK_FALSE(p.input.states.contains("sr_grid_value"));
}

TEST_CASE("grid pass: a panel that cannot evaluate sends no grid request") {
    Probe p;
    p.input.can_evaluate = false;
    p.input.run_state = "paused";
    p.model_step(12);
    for (int k = 0; k < 20; ++k) p.frame();
    CHECK(grid_count(p) == 0);
}

TEST_CASE("grid pass: replies from different model steps discard the pass") {
    Probe p;
    p.input.run_state = "paused";
    p.model_step(12);
    p.frame();
    REQUIRE(grid_count(p) == 1);
    answer_grid(p, 12.0);
    REQUIRE(grid_count(p) == 2);
    answer_grid(p, 13.0);
    for (int k = 0; k < 6 && grid_count(p) < 3; ++k) p.frame();
    CHECK(grid_count(p) == 3);
    CHECK_FALSE(p.input.states.contains("sr_grid_value"));
}

TEST_CASE("probe scores v4: changing probe_digit and running a second grid pass keep complete scores and grid accuracy without progress bars") {
    Probe p;
    REQUIRE_MESSAGE(p.vm.load(read_file(std::filesystem::path(CALIPER_TEST_SOURCE_ROOT) / "examples/mnist/pieces/mnist_probe_scores/4/ui.luau")),
                    p.vm.diagnostic().message);
    p.complete_first_scan(7, 8);
    auto labels = p.input.tensors["labels"];
    labels.values[9] = 7.0;
    p.input.tensors["labels"] = labels;

    p.input.states["sr_digit"] = 0;
    p.input.states["sr_true"] = 3;
    p.input.states["sr_wrong"] = 55;
    p.input.states["sr_pred"] = 4;
    p.input.states["sr_loss"] = 0.3;
    for (int c = 0; c < 10; ++c) p.input.states["sr_score_" + std::to_string(c)] = (c == 4) ? 0.82 : 0.02;
    p.input.states["sr_land_done"] = 13;
    p.input.states["sr_land_total"] = 13;
    p.input.states["sr_acc_grid"] = 0.75;
    p.input.states["sr_grid_step"] = 8;
    p.frame();
    REQUIRE(p.backend.progress_bars == 0);
    REQUIRE(p.backend.shows("Wrong grid points: 55 of 775"));
    REQUIRE(p.backend.shows("Predicted 4"));
    REQUIRE(p.backend.shows("Grid: 75.0% at step 8"));

    // Change probe_digit to 9 while landscape scan is in flight (sr_digit still 0, sr_land_done = 7):
    // keeps prior class bars and wrong-point readout with zero ui.progress_bar calls.
    p.input.states["probe_digit"] = 9;
    p.input.states["sr_land_done"] = 7;
    p.frame();
    CHECK(p.backend.progress_bars == 0);
    CHECK(p.backend.shows("Probe 9  /  True Class 7"));
    CHECK(p.backend.shows("Wrong grid points: 55 of 775"));
    CHECK(p.backend.shows("Predicted 4"));

    // Narrow panels narrower than theme.space_3 (8 px and 0 px) during an active second chunk (eff_done = 7)
    // clamp the thin recompute bar safely without throwing a Luau math.clamp error.
    p.input.states["sr_digit"] = 9;
    p.backend.panel_width = 8.0f;
    p.frame();
    CHECK(p.backend.progress_bars == 0);
    p.backend.panel_width = 0.0f;
    p.frame();
    CHECK(p.backend.progress_bars == 0);
    p.backend.panel_width = 320.0f;
    p.input.states["sr_digit"] = 0;

    // Pause at a newer model step (16): starts both a shift rescan and a second grid pass while keeping prior Grid and Shift Measures visible.
    p.input.run_state = "paused";
    p.model_step(16);
    p.frame();
    const int busy_rects = p.backend.rect_fills;
    CHECK(p.backend.progress_bars == 0);
    CHECK(p.backend.shows("Grid: 75.0% at step 8"));
    CHECK(p.backend.shows("Updating: 0 of 512 digits"));
    CHECK(p.backend.shows("Top-1 Change:"));
    CHECK(p.backend.shows("Consistency:"));

    // Detaching mid-scan hides the thin recompute bar above the retained class bars even if can_evaluate stays true.
    p.input.run_state.reset();
    p.frame();
    CHECK(p.backend.rect_fills + 2 == busy_rects);

    // Reattaching in "paused" at step 16 and completing the second 512-digit grid pass updates both the Grid
    // percentage and step 16 on the same completion frame without a 1-frame stale-percentage skew.
    p.sent.clear();
    p.input.run_state = "paused";
    p.frame();
    REQUIRE(grid_count(p) == 1);
    for (int digit = 0; digit < 511; ++digit) answer_grid(p, 16.0);
    p.input.tensors["grid_reply"] = grid_reply(p, last_grid(p), 511, 16.0);
    p.frame();
    CHECK_MESSAGE(p.backend.shows("Grid: 99.2% at step 16"), p.backend.all_texts());
    CHECK_FALSE(p.backend.shows("Grid: 75.0% at step 16"));
}
