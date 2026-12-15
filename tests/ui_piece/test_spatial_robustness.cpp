#include <doctest/doctest.h>

#include "ui_piece/ui_imgui.h"
#include "ui_piece/ui_imgui_internal.h"
#include "ui_piece/ui_vm.h"

#include <imgui.h>
#include <imgui_internal.h>
#include <implot.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

// The Spatial Robustness landscape piece: the requests it sends, the frame it takes from the replies, and the
// digit it draws for the cursor transform. A synthetic reply stands in for the run (scores replies of shape
// [rows, 12]: the tag, the step, 10 log-probabilities).

namespace {

constexpr int kCols = 12;
constexpr int kAngles = 31;
constexpr int kShifts = 13;

struct Backend final : caliper_ui::UiBackend {
    std::vector<std::string> texts;
    std::vector<std::uint32_t> digit;
    int digit_images = 0;
    float avail_w = 900.0f;
    float avail_h = 600.0f;
    std::array<float, 4> digit_rect{};
    std::vector<std::array<float, 5>> outlines;  // x, y, w, h, thickness
    std::vector<std::array<float, 4>> fills;
    std::vector<float> bars;  // the fractions of the progress bars of this frame

    void text(std::string_view content, bool, bool) override { texts.emplace_back(content); }
    std::string click;  // the label of a button that this frame presses
    bool button(std::string_view label, float, float) override { return !click.empty() && label.find(click) != std::string_view::npos; }
    std::pair<double, bool> slider(std::string_view, double v, double, double) override { return {v, false}; }
    std::pair<bool, bool> checkbox(std::string_view, bool v) override { return {v, false}; }
    bool plot_begin(std::string_view, const caliper_ui::UiPlotOptions&) override { return true; }
    void plot_line(std::string_view, const double*, const double*, std::size_t) override {}
    void plot_finish() override {}
    std::pair<float, float> avail_size() override { return {avail_w, avail_h}; }
    void progress_bar(float fraction, std::optional<std::string_view>) override { bars.push_back(fraction); }
    void canvas_rect_filled(float x, float y, float w, float h, std::uint32_t) override { fills.push_back({x, y, w, h}); }
    // A fill over most of the panel would dim the content under it.
    bool covers_panel() const {
        return std::any_of(fills.begin(), fills.end(), [&](const std::array<float, 4>& f) {
            return f[2] >= 0.9f * avail_w && f[3] >= 0.5f * avail_h;
        });
    }
    void canvas_rect(float x, float y, float w, float h, std::uint32_t, float thickness) override {
        outlines.push_back({x, y, w, h, thickness});
    }
    void canvas_text(float, float, std::string_view t, std::uint32_t, bool) override { texts.emplace_back(t); }
    void canvas_image(float x, float y, float dw, float dh, int w, int h, const std::uint32_t* rgba, bool) override {
        if (w == 28 && h == 28) {
            digit_rect = {x, y, dw, dh};
            digit.assign(rgba, rgba + w * h);
            ++digit_images;
        }
    }
    bool shows(const std::string& part) const {
        return std::any_of(texts.begin(), texts.end(), [&](const std::string& s) { return s.find(part) != std::string::npos; });
    }
    std::string all_texts() const {
        std::string out;
        for (const std::string& s : texts) out += "[" + s + "]";
        return out;
    }
};

std::string read_piece() {
    const auto path = std::filesystem::path(CALIPER_TEST_SOURCE_ROOT) / "examples/mnist/pieces/spatial_robustness/1/ui.luau";
    std::ifstream in(path, std::ios::binary);
    REQUIRE_MESSAGE(in.good(), path.string());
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

// One bright pixel at (col, row), as the 28 by 28 image of a probe digit.
std::vector<double> one_pixel(int col, int row) {
    std::vector<double> v(784, 0.0);
    v[static_cast<std::size_t>(row * 28 + col)] = 1.0;
    return v;
}

struct Harness {
    caliper_ui::UiVm vm;
    Backend backend;
    caliper_ui::UiFrameInput input;
    std::vector<caliper_ui::UiCommandCall> sent;
    std::uint64_t generation = 0;

    explicit Harness(std::string source = read_piece()) {
        REQUIRE_MESSAGE(vm.load(source), vm.diagnostic().message);
        input.panel_id = "spatial_robustness";
        input.run_state = "running";  // every test starts in a running run, so that a change of the state is a real change
        input.width = 900.0f;
        input.height = 600.0f;
        input.dt = 1.0f / 60.0f;
        input.step = 5;
        input.cursor.step = 5;
        input.cursor.first = 1;
        input.cursor.latest = 5;
        input.cursor.has_history = true;
        input.cursor.steps = {1, 5};
        for (int page = 0; page < 8; ++page)
            input.tensors["images_" + std::to_string(page)] = tensor({64, 784}, std::vector<double>(64 * 784, 0.0));
        set_digit_image(0, one_pixel(14, 14));
        input.tensors["labels"] = tensor({512, 1}, std::vector<double>(512, 3.0));
    }

    // The probe pages hold 64 digits of 784 values each.
    void set_digit_image(int digit, const std::vector<double>& pixels) {
        auto& page = input.tensors["images_" + std::to_string(digit / 64)];
        std::copy(pixels.begin(), pixels.end(), page.values.begin() + (digit % 64) * 784);
    }

    void frame() {
        backend.texts.clear();
        backend.digit.clear();
        backend.fills.clear();
        backend.bars.clear();
        backend.outlines.clear();
        backend.digit_images = 0;
        ++input.frame;
        last = vm.frame(input, backend);
        REQUIRE_MESSAGE(last.ok(), last.error.message);
        for (const auto& w : last.state_writes) input.states[w.id] = w.value;
        for (const auto& c : last.commands) sent.push_back(c);
    }
    caliper_ui::UiFrameResult last;

    int tag_of_last_request() const {
        REQUIRE_FALSE(sent.empty());
        return sent.back().args.at("tag").get<int>();
    }

    static std::size_t up_down_count(const caliper_ui::UiCommandCall& call) { return call.args.at("expand").at("affine").at("dy").size(); }

    // The reply to a request. Every grid point predicts class 3, except that the left-right shift index 9 (+1.5 px)
    // predicts class 5 from the angle index 20 (+10 degrees) upward. Of the 775 grid points of the paper, 5 up-down
    // shifts times 11 angles are wrong, thus 55.
    caliper_ui::UiTensorData reply(const caliper_ui::UiCommandCall& call, int step, int tag_offset = 0) {
        const auto& affine = call.args.at("expand").at("affine");
        const std::size_t ndy = affine.at("dy").size();
        const std::size_t rows = 1 + kShifts * ndy * kAngles;
        std::vector<double> v(rows * kCols, 0.0);
        for (std::size_t r = 0; r < rows; ++r) {
            const std::size_t base = r * kCols;
            v[base] = call.args.at("tag").get<int>() + tag_offset;
            v[base + 1] = step;
            int cls = 3;
            if (r > 0) {
                const std::size_t k = r - 1;
                const int ai = static_cast<int>(k % kAngles);
                const int dxi = static_cast<int>(k / kAngles / ndy);
                if (dxi == 9 && ai >= 20) cls = 5;
            }
            for (int c = 0; c < 10; ++c) v[base + 2 + static_cast<std::size_t>(c)] = (c == cls) ? -0.1 : -3.0;
        }
        return tensor({static_cast<std::int64_t>(rows), kCols}, std::move(v), ++generation);
    }

    // Answers the last request and runs one frame.
    void answer_last(int step) {
        REQUIRE_FALSE(sent.empty());
        input.tensors["eval_reply"] = reply(sent.back(), step);
        frame();
    }

    // The first job: its first request, then every later request of the job, answered at the given steps.
    void complete(const std::vector<int>& steps) {
        frame();
        for (const int step : steps) answer_last(step);
    }
};

std::pair<int, int> brightest(const std::vector<std::uint32_t>& rgba) {
    int best = 0;
    std::uint32_t best_value = 0;
    for (int i = 0; i < 784; ++i) {
        const std::uint32_t v = rgba[static_cast<std::size_t>(i)] & 0xFFu;
        if (v > best_value) {
            best_value = v;
            best = i;
        }
    }
    return {best % 28, best / 28};
}

}  // namespace

TEST_CASE("landscape: the requests carry the key, the half-pixel shifts and the 31 angles, and together hold every up-down shift once") {
    Harness h;
    h.frame();
    REQUIRE(h.sent.size() == 1);
    const auto& first = h.sent[0];
    CHECK(first.name == "run.eval");
    CHECK(first.args.at("reply") == "scores");
    CHECK(first.args.at("key") == "landscape");
    const auto& affine = first.args.at("expand").at("affine");
    REQUIRE(affine.at("dx").size() == 13);
    CHECK(affine.at("dx").front() == -3.0);
    CHECK(affine.at("dx").back() == 3.0);
    CHECK(affine.at("dx")[1].get<double>() - affine.at("dx")[0].get<double>() == 0.5);
    REQUIRE(affine.at("angles").size() == 31);
    CHECK(affine.at("angles").front() == -30.0);
    CHECK(affine.at("angles").back() == 30.0);
    CHECK(affine.at("fill").get<double>() == doctest::Approx((0.0 - 0.1307) / 0.3081));
    std::size_t total_dy = Harness::up_down_count(first);
    h.answer_last(7);
    // The second request is sent in the frame that took the first reply.
    for (std::size_t k = 1; k < h.sent.size(); ++k) total_dy += Harness::up_down_count(h.sent[k]);
    CHECK(total_dy == 13);
    CHECK(h.sent.size() >= 2);
}

TEST_CASE("landscape: before the first complete reply the panel draws the digit, its ring and the progress of its job") {
    Harness h;
    h.frame();
    // From the first frame: the digit with its header, and the progress bar at zero with its counts.
    CHECK(h.backend.digit_images == 1);
    CHECK_MESSAGE(h.backend.shows("Digit 0  label 3"), h.backend.all_texts());
    REQUIRE(h.backend.bars.size() == 1);
    CHECK(h.backend.bars[0] == doctest::Approx(0.0f));
    CHECK(h.backend.shows("Scanning 0 of 13 up-down shifts"));
    const std::size_t first_rows = Harness::up_down_count(h.sent.back());
    h.answer_last(7);  // one request of two
    CHECK(h.backend.digit_images == 1);
    REQUIRE(h.backend.bars.size() == 1);
    CHECK(h.backend.bars[0] == doctest::Approx(static_cast<float>(first_rows) / 13.0f));
    CHECK_FALSE(h.backend.shows("of 775 grid points"));
    CHECK_FALSE(h.backend.shows("View Loading"));
}

TEST_CASE("landscape: a complete job gives the wrong count of the 775 grid points of the paper and its steps") {
    Harness h;
    h.complete({7, 8});
    CHECK_FALSE(h.backend.shows("View Loading"));
    CHECK(h.backend.shows("wrong 55 of 775 grid points"));
    CHECK(h.backend.shows("steps 7 to 8"));
    CHECK(h.backend.shows("Digit 0  label 3"));
    CHECK(h.backend.digit_images == 1);
}

TEST_CASE("landscape: the step label names one step when both requests are served at one step") {
    Harness h;
    h.complete({9, 9});
    CHECK(h.backend.shows("step 9"));
    CHECK_FALSE(h.backend.shows("steps"));
}

TEST_CASE("landscape: a reply with a tag that no request carries is ignored") {
    Harness h;
    h.frame();
    h.input.tensors["eval_reply"] = h.reply(h.sent.back(), 7, 1);
    h.frame();
    CHECK(h.sent.size() == 1);
    CHECK(h.backend.shows("Scanning 0 of 13 up-down shifts"));
    CHECK_FALSE(h.backend.shows("of 775 grid points"));
}

TEST_CASE("landscape: a reply that is no newer than the data at the send is ignored") {
    Harness h;
    h.input.tensors["eval_reply"] = tensor({1, 12}, std::vector<double>(12, 0.0), 5);
    h.frame();
    h.generation = 4;
    auto stale = h.reply(h.sent.back(), 7);
    stale.generation = 5;
    h.input.tensors["eval_reply"] = stale;
    h.frame();
    CHECK(h.sent.size() == 1);
}

TEST_CASE("landscape: a reply with a value that is not finite is ignored") {
    Harness h;
    h.frame();
    auto r = h.reply(h.sent.back(), 7);
    r.values[100] = std::nan("");
    h.input.tensors["eval_reply"] = r;
    h.frame();
    CHECK(h.sent.size() == 1);
}

TEST_CASE("landscape: a new model step keeps the shown frame whole while the next job builds") {
    Harness h;
    h.complete({7, 8});
    const auto before = h.sent.size();
    for (int step = 6; step < 9; ++step) {
        h.input.cursor.latest = step;
        h.frame();
    }
    // The first new step started a job of its own, and the frame of the last complete job stays at full strength.
    CHECK(h.sent.size() == before + 1);
    CHECK(h.backend.shows("steps 7 to 8"));
    CHECK(h.backend.shows("wrong 55 of 775 grid points"));
    CHECK(h.backend.digit_images == 1);
    CHECK_FALSE(h.backend.covers_panel());
    // The waiting state belongs to a new input, never to the time between two complete frames of one input.
    CHECK_FALSE(h.backend.shows("Waiting for scores"));
    CHECK_FALSE(h.backend.shows("View Loading"));
}

TEST_CASE("landscape: a complete job is processed once and later frames draw the cached result") {
    auto source = read_piece();
    const auto entry = source.find("local function finish_job(current: Job): Frame");
    REQUIRE(entry != std::string::npos);
    const auto line_end = source.find('\n', entry);
    REQUIRE(line_end != std::string::npos);
    source.insert(line_end + 1, "\tstate.set(\"test_job_finished\", true)\n");
    Harness h(std::move(source));
    const auto finished = [&] {
        return std::any_of(h.last.state_writes.begin(), h.last.state_writes.end(),
            [](const auto& write) { return write.id == "test_job_finished"; });
    };
    h.frame();
    h.answer_last(7);
    h.answer_last(8);
    REQUIRE(finished());
    for (int k = 0; k < 40; ++k) {
        h.frame();
        CHECK_FALSE(finished());
        CHECK(h.backend.shows("wrong 55 of 775 grid points"));
    }
}

TEST_CASE("landscape: another digit removes the old frame in the same frame and sends at once") {
    Harness h;
    h.complete({7, 8});
    REQUIRE(h.backend.shows("wrong 55"));
    h.input.states["probe_digit"] = 9;
    h.set_digit_image(9, one_pixel(10, 10));
    const auto before = h.sent.size();
    h.frame();
    CHECK(h.sent.size() == before + 1);
    CHECK_FALSE(h.backend.shows("of 775 grid points"));
    CHECK_FALSE(h.backend.shows("Digit 0"));
    // The new digit replaces the input in this frame: its header shows, with no result and no waiting text, because
    // the piece draws only complete frames and a first frame was already shown.
    CHECK_MESSAGE(h.backend.shows("Digit 9  label 3"), h.backend.all_texts());
    CHECK_FALSE(h.backend.shows("Waiting for scores"));
}

TEST_CASE("landscape: the next digit button replaces the rendered frame and the pending request together") {
    Harness h;
    h.set_digit_image(1, one_pixel(10, 10));
    h.complete({7, 8});
    REQUIRE(h.backend.shows("Digit 0  label 3  wrong 55"));
    h.input.cursor.latest = 9;
    const auto before = h.sent.size();
    h.backend.click = ">";
    h.frame();
    CHECK(h.input.states.at("probe_digit") == 1);
    CHECK(h.input.states.at("sr_digit") == -1);
    CHECK(h.backend.shows("Digit 1  label 3"));
    CHECK_FALSE(h.backend.shows("of 775 grid points"));
    REQUIRE(h.sent.size() == before + 1);
    REQUIRE(h.backend.digit.size() == 784);
    CHECK(brightest(h.backend.digit) == std::pair{10, 10});
}

TEST_CASE("landscape: while the scores of a new digit are pending the grid area shows the progress bar and its counts") {
    Harness h;
    h.complete({7, 8});
    REQUIRE(h.backend.shows("wrong 55"));
    REQUIRE(h.backend.bars.empty());  // the settled frame has no bar
    h.input.states["probe_digit"] = 9;
    h.set_digit_image(9, one_pixel(10, 10));
    h.frame();
    // No result of the old digit, the header of the new digit, and the progress with its counts.
    CHECK_FALSE(h.backend.shows("of 775 grid points"));
    CHECK_FALSE(h.backend.shows("Digit 0"));
    CHECK(h.backend.shows("Digit 9  label 3"));
    REQUIRE(h.backend.bars.size() == 1);
    CHECK(h.backend.bars[0] == doctest::Approx(0.0f));
    CHECK_MESSAGE(h.backend.shows("Scanning 0 of 13 up-down shifts"), h.backend.all_texts());
    // The first request is answered: the bar moves on to the shifts that have their scores, and never back.
    const std::size_t first_rows = Harness::up_down_count(h.sent.back());
    h.answer_last(9);
    REQUIRE(h.backend.bars.size() == 1);
    CHECK(h.backend.bars[0] == doctest::Approx(static_cast<float>(first_rows) / 13.0f));
    CHECK(h.backend.shows("Scanning " + std::to_string(first_rows) + " of 13 up-down shifts"));
    // The last reply completes the frame: the area changes in one step to the result, with no bar and no counts.
    h.answer_last(9);
    CHECK(h.backend.bars.empty());
    CHECK_FALSE(h.backend.shows("Scanning"));
    CHECK(h.backend.shows("Digit 9  label 3  wrong 55"));
}

TEST_CASE("landscape: a late reply for the old digit changes nothing") {
    Harness h;
    h.frame();
    auto old_request = h.sent.back();
    h.input.states["probe_digit"] = 9;
    h.set_digit_image(9, one_pixel(10, 10));
    h.frame();
    h.input.tensors["eval_reply"] = h.reply(old_request, 7);
    h.frame();
    // No frame was ever complete, so the job of digit 9 is still at its start, and the late reply of digit 0
    // changed nothing.
    CHECK_MESSAGE(h.backend.shows("Scanning 0 of 13 up-down shifts"), h.backend.all_texts());
    CHECK(h.backend.shows("Digit 9"));
    CHECK_FALSE(h.backend.shows("of 775 grid points"));
    CHECK_FALSE(h.backend.shows("Digit 0"));
}

TEST_CASE("landscape: no request is sent again because of time alone") {
    Harness h;
    h.frame();
    h.input.dt = 5.0f;
    for (int k = 0; k < 12; ++k) h.frame();
    CHECK(h.sent.size() == 1);
}

TEST_CASE("landscape: when the run ends the job in flight is dropped and the shown frame stays, and a returning run sends one request") {
    Harness h;
    h.complete({7, 8});
    REQUIRE(h.backend.shows("steps 7 to 8"));
    h.input.cursor.latest = 9;  // a newer step starts a job of its own
    h.frame();
    const auto request = h.sent.back();
    const auto before = h.sent.size();
    h.input.run_state = std::nullopt;  // the script ended or detached
    for (int k = 0; k < 4; ++k) {
        h.frame();
        CHECK_MESSAGE(h.sent.size() == before, "frame " << k << " sent a request while no run was attached");
        CHECK(h.backend.shows("steps 7 to 8"));
        CHECK(h.backend.shows("wrong 55 of 775 grid points"));
    }
    // A reply with the tag of the dropped job is ignored.
    h.input.tensors["eval_reply"] = h.reply(request, 9);
    h.frame();
    CHECK(h.sent.size() == before);
    CHECK(h.backend.shows("steps 7 to 8"));
    CHECK_FALSE(h.backend.shows("steps 9"));
    // The run is back: one new request.
    h.input.run_state = "running";
    h.frame();
    CHECK(h.sent.size() == before + 1);
}

TEST_CASE("landscape: a new run before its first step drops the job and the shown frame in the same frame, then sends one request") {
    Harness h;
    h.complete({7, 8});
    REQUIRE(h.backend.shows("wrong 55 of 775 grid points"));
    const auto before = h.sent.size();
    h.input.run_state = "none";
    h.frame();
    CHECK_MESSAGE(!h.backend.shows("of 775 grid points"), h.backend.all_texts());
    CHECK(h.backend.shows("Digit 0  label 3"));
    h.frame();
    CHECK(h.sent.size() == before + 1);
    for (int k = 0; k < 4; ++k) h.frame();
    CHECK(h.sent.size() == before + 1);
}

TEST_CASE("landscape: a panel that cannot evaluate sends nothing, shows no loading or waiting text, and draws the digit") {
    Harness h;
    h.input.can_evaluate = false;
    h.frame();
    // A native landscape publishes seven shifts followed by six. The last reply cannot fill the whole map.
    caliper_ui::UiCommandCall last_chunk;
    last_chunk.args = nlohmann::json{{"tag", 9}, {"expand", {{"affine", {{"dy", std::vector<double>(6, 0.0)}}}}}};
    h.input.tensors["eval_reply"] = h.reply(last_chunk, 7);
    h.frame();
    CHECK(h.sent.empty());
    CHECK_FALSE(h.backend.shows("View Loading"));
    CHECK_FALSE(h.backend.shows("Waiting for scores"));
    CHECK_FALSE(h.backend.shows("of 775 grid points"));
    CHECK(h.input.states.at("sr_land_done") == 0);
    CHECK(h.backend.shows("Read-only view: model evaluation is unavailable."));
    CHECK(h.backend.digit_images == 1);
    CHECK(h.backend.shows("Digit 0  label 3"));
}

TEST_CASE("landscape: a panel that cannot evaluate draws the stored volume of its source and notes that evaluation is unavailable") {
    Harness h;
    h.input.can_evaluate = false;
    // One whole volume (the natural digit and 13 by 13 by 31 transforms), as a stored reply or a served fixture holds it.
    caliper_ui::UiCommandCall whole;
    whole.args = nlohmann::json{{"tag", 9}, {"expand", {{"affine", {{"dy", std::vector<double>(13, 0.0)}}}}}};
    h.input.tensors["eval_reply"] = h.reply(whole, 7);
    h.frame();
    h.frame();
    CHECK(h.sent.empty());
    CHECK(h.backend.shows("wrong 55 of 775 grid points"));
    CHECK(h.backend.shows("step 7"));
    CHECK(h.backend.shows("Read-only view: model evaluation is unavailable."));
    CHECK_FALSE(h.backend.shows("View Loading"));
    CHECK(h.backend.digit_images == 1);
}

TEST_CASE("landscape: a read-only view sends nothing") {
    Harness h;
    h.input.viewer_only = true;
    h.frame();
    CHECK(h.sent.empty());
}

TEST_CASE("landscape: the Worst button moves the transform to the worst of the 775 grid points of the paper") {
    Harness h;
    h.complete({7, 8});
    h.backend.click = "Worst";
    h.frame();
    h.backend.click.clear();
    // The wrong cells all have the same loss, and the first in grid order is +1.5 px, -3 px up-down, +10 degrees.
    CHECK(h.input.states.at("sr_dx").get<double>() == doctest::Approx(1.5));
    CHECK(h.input.states.at("sr_dy").get<double>() == doctest::Approx(-3.0));
    CHECK(h.input.states.at("sr_angle").get<int>() == 10);
}

TEST_CASE("landscape: the Reset button returns the transform to the natural digit") {
    Harness h;
    h.complete({7, 8});
    h.input.states["sr_dx"] = 2.5;
    h.input.states["sr_angle"] = 14;
    h.backend.click = "Reset";
    h.frame();
    h.backend.click.clear();
    CHECK(h.input.states.at("sr_dx").get<double>() == doctest::Approx(0.0));
    CHECK(h.input.states.at("sr_angle").get<int>() == 0);
}

TEST_CASE("landscape: the color mode names itself and the top class mode draws a digit legend") {
    Harness h;
    h.complete({7, 8});
    h.input.states["sr_color"] = 3;
    h.frame();
    CHECK(h.backend.shows("Top Class at dy"));
    for (int c = 0; c < 10; ++c) CHECK(h.backend.shows(std::to_string(c)));
    h.input.states["sr_color"] = 2;
    h.frame();
    CHECK(h.backend.shows("True-Class P at dy"));
    h.input.states["sr_color"] = 1;
    h.frame();
    CHECK(h.backend.shows("Loss at dy"));
}

TEST_CASE("landscape: a horizontal shift of 3 px moves the digit 3 pixels right") {
    Harness h;
    h.complete({7, 8});
    h.input.states["sr_dx"] = 3.0;
    h.frame();
    h.frame();
    REQUIRE(h.backend.digit.size() == 784);
    CHECK(brightest(h.backend.digit) == std::pair<int, int>{17, 14});
}

TEST_CASE("landscape: a positive angle turns the digit counterclockwise as displayed") {
    Harness h;
    // The pixel at column 18, row 13 sits 4.5 right and 0.5 up from the center. A turn of 30 degrees
    // counterclockwise moves it to column 17.15, row 10.82.
    h.set_digit_image(0, one_pixel(18, 13));
    h.complete({7, 8});
    h.input.states["sr_angle"] = 30;
    h.frame();
    h.frame();
    REQUIRE(h.backend.digit.size() == 784);
    const auto [col, row] = brightest(h.backend.digit);
    CHECK(col == 17);
    CHECK(row == 11);
}

namespace {

struct HeadlessImGui {
    ImGuiContext* imgui = nullptr;
    ImPlotContext* implot = nullptr;
    bool left_down = false;

    HeadlessImGui() {
        imgui = ImGui::CreateContext();
        implot = ImPlot::CreateContext();
        ImGuiIO& io = ImGui::GetIO();
        io.IniFilename = nullptr;
        io.LogFilename = nullptr;
        io.DisplaySize = ImVec2(960.0f, 640.0f);
        io.DeltaTime = 1.0f / 60.0f;
        io.ConfigErrorRecoveryEnableAssert = false;
        io.ConfigInputTrickleEventQueue = false;
        unsigned char* pixels = nullptr;
        int w = 0;
        int h = 0;
        io.Fonts->GetTexDataAsRGBA32(&pixels, &w, &h);
        io.Fonts->SetTexID(static_cast<ImTextureID>(1));
        io.AddFocusEvent(true);
    }
    ~HeadlessImGui() {
        if (ImGui::GetCurrentContext() && ImGui::GetCurrentContext()->WithinFrameScope) ImGui::EndFrame();
        ImPlot::DestroyContext(implot);
        ImGui::DestroyContext(imgui);
    }
};

// The piece in a real panel with a pointer. Shape and positions of its drawing come from a second run of
// the same piece on the recording backend, sized to the panel that the first run found.
struct Panel {
    HeadlessImGui gui;
    Harness h;
    ImVec2 origin{0.0f, 0.0f};

    // One frame with the pointer at a screen position.
    void frame(float mx, float my, bool down) {
        ImGuiIO& io = ImGui::GetIO();
        io.AddMousePosEvent(mx, my);
        if (down != gui.left_down) {
            io.AddMouseButtonEvent(ImGuiMouseButton_Left, down);
            gui.left_down = down;
        }
        ImGui::NewFrame();
        ImGui::SetNextWindowPos(ImVec2(0.0f, 0.0f), ImGuiCond_Always);
        ImGui::SetNextWindowSize(ImVec2(900.0f, 600.0f), ImGuiCond_Always);
        ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(0.0f, 0.0f));
        ImGui::PushStyleVar(ImGuiStyleVar_WindowBorderSize, 0.0f);
        ImGui::Begin("##spatial_robustness_win", nullptr,
                     ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_NoMove | ImGuiWindowFlags_NoResize |
                         ImGuiWindowFlags_NoSavedSettings | ImGuiWindowFlags_NoScrollbar);
        caliper_ui::UiLookColors look;
        std::vector<caliper_ui::UiWidgetRect> widgets;
        caliper_ui::ImGuiUiBackend backend(look, ImVec2(0.0f, 0.0f), ImVec2(900.0f, 600.0f), widgets, "spatial_robustness", nullptr);
        ++h.input.frame;
        const auto out = h.vm.frame(h.input, backend);
        REQUIRE_MESSAGE(out.ok(), out.error.message);
        origin = ImGui::GetItemRectMin();
        for (const auto& w : out.state_writes) h.input.states[w.id] = w.value;
        for (const auto& c : out.commands) h.sent.push_back(c);
        ImGui::End();
        ImGui::PopStyleVar(2);
        ImGui::Render();
    }

    // The drawing of the same inputs on the recording backend, in panel-local pixels.
    Backend geometry() {
        Harness g;
        g.input.states = h.input.states;
        g.input.tensors["images_0"] = h.input.tensors["images_0"];
        g.backend.avail_w = 900.0f;
        g.backend.avail_h = 600.0f - origin.y;
        g.complete({7, 8});
        g.frame();
        return g.backend;
    }

    // Takes the job of the panel through its two replies, with the pointer away.
    void complete() {
        frame(-50, -50, false);
        for (const int step : {7, 8}) {
            h.input.tensors["eval_reply"] = h.reply(h.sent.back(), step);
            frame(-50, -50, false);
        }
        frame(-50, -50, false);
    }

    static ImVec2 center(const std::array<float, 4>& r) { return ImVec2(r[0] + r[2] / 2, r[1] + r[3] / 2); }
};

// The marker of the shown transform: the last outline of its stroke, because the key under the digit draws a
// sample of the same mark before the landscape.
const std::array<float, 5>* cursor_cell(const Backend& b) {
    const std::array<float, 5>* found = nullptr;
    for (const auto& r : b.outlines)
        if (r[4] > 2.4f && r[4] < 2.6f) found = &r;
    return found;
}

}  // namespace

TEST_CASE("landscape: a drag of the digit by 1.5 px sets the shift and moves the cursor on the same replies") {
    Panel p;
    p.complete();
    // The grid point of +1.5 px and +10 degrees is wrong, so the header can show that point.
    p.h.input.states["sr_angle"] = 10;
    p.frame(-50, -50, false);
    const Backend before = p.geometry();
    REQUIRE(before.digit_rect[2] > 0.0f);
    REQUIRE(cursor_cell(before) != nullptr);
    const auto cell_before = *cursor_cell(before);
    const ImVec2 c = Panel::center(before.digit_rect);
    const float px_per_pixel = before.digit_rect[2] / 28.0f;
    const float sx = p.origin.x + c.x;
    const float sy = p.origin.y + c.y;
    const auto requests = p.h.sent.size();
    p.frame(sx, sy, false);
    p.frame(sx, sy, true);
    p.frame(sx + 0.75f * px_per_pixel, sy, true);
    p.frame(sx + 1.5f * px_per_pixel, sy, true);
    p.frame(sx + 1.5f * px_per_pixel, sy, false);
    p.frame(sx + 1.5f * px_per_pixel, sy, false);

    CHECK(p.h.input.states["sr_dx"].get<double>() == doctest::Approx(1.5));
    CHECK(p.h.sent.size() == requests);
    const Backend after = p.geometry();
    REQUIRE(cursor_cell(after) != nullptr);
    CHECK((*cursor_cell(after))[0] == doctest::Approx(cell_before[0] + 3.0f * cell_before[2]));
    CHECK(after.shows("dx +1.5"));
    CHECK(after.shows("steps 7 to 8"));
}

TEST_CASE("landscape: a click on the landscape sets the shift and the angle of that cell and turns the digit") {
    Panel p;
    p.complete();
    const Backend before = p.geometry();
    REQUIRE(cursor_cell(before) != nullptr);
    const auto cell = *cursor_cell(before);
    // Four columns left and five rows up from the cursor cell: -2 px and +10 degrees.
    const float sx = p.origin.x + cell[0] + cell[2] / 2 - 4 * cell[2];
    const float sy = p.origin.y + cell[1] + cell[3] / 2 - 5 * cell[3];
    const auto requests = p.h.sent.size();
    p.frame(sx, sy, false);
    p.frame(sx, sy, true);
    p.frame(sx, sy, false);
    p.frame(sx, sy, false);

    CHECK(p.h.input.states["sr_dx"].get<double>() == doctest::Approx(-2.0));
    CHECK(p.h.input.states["sr_angle"].get<int>() == 10);
    CHECK(p.h.sent.size() == requests);
    const Backend after = p.geometry();
    CHECK(after.shows("dx -2.0"));
    CHECK(after.shows("angle +10"));
    CHECK(after.digit != before.digit);
}

TEST_CASE("landscape: a click on the strip chooses the up-down slice and the landscape shows it") {
    Panel p;
    p.complete();
    const Backend before = p.geometry();
    REQUIRE(cursor_cell(before) != nullptr);
    const auto cell = *cursor_cell(before);
    // The strip lies under the landscape, one cell wide for each up-down shift, below the lowest row.
    float strip_y = 0.0f;
    for (const auto& r : before.fills) strip_y = std::max(strip_y, r[1]);
    const float sx = p.origin.x + cell[0] + cell[2] / 2 + 2 * cell[2];  // two columns right of the cursor: dy +1
    const float sy = p.origin.y + strip_y + 2.0f;
    p.frame(sx, sy, false);
    p.frame(sx, sy, true);
    p.frame(sx, sy, false);
    p.frame(sx, sy, false);
    CHECK(p.h.input.states["sr_dy"].get<double>() == doctest::Approx(1.0));
    const Backend after = p.geometry();
    CHECK(after.shows("at dy +1.0"));
}

// ---- Held cursor and small panel. Each test below must fail on a piece that ignores the cursor's live flag or the panel size.

TEST_CASE("landscape: a held cursor sends no request and keeps the shown frame, and following it again sends one") {
    Harness h;
    h.complete({7, 8});
    REQUIRE(h.backend.shows("steps 7 to 8"));
    const auto before = h.sent.size();
    // The person holds the cursor at an earlier step while the run goes on to a newer step.
    h.input.cursor.live = false;
    h.input.cursor.step = 3;
    h.input.cursor.latest = 12;
    for (int k = 0; k < 6; ++k) {
        h.frame();
        CHECK_MESSAGE(h.sent.size() == before, "frame " << k << " sent a request while the cursor was held");
        CHECK_MESSAGE(h.backend.shows("steps 7 to 8"), h.backend.all_texts());
        CHECK_FALSE(h.backend.shows("View Loading"));
    }
    h.input.cursor.live = true;
    h.input.cursor.step = 12;
    h.frame();
    CHECK(h.sent.size() == before + 1);
}

TEST_CASE("landscape: another digit while the cursor is held sends a request at once") {
    Harness h;
    h.complete({7, 8});
    h.input.cursor.live = false;
    h.input.cursor.step = 3;
    h.frame();
    const auto before = h.sent.size();
    h.input.states["probe_digit"] = 9;
    h.set_digit_image(9, one_pixel(10, 10));
    h.frame();
    CHECK(h.sent.size() == before + 1);
    CHECK(h.backend.shows("Digit 9  label 3"));
}

TEST_CASE("landscape: in a 320 by 240 panel no fill or outline leaves the panel, in every colour mode, and the piece raises no error") {
    Harness h;
    h.backend.avail_w = 320.0f;
    h.backend.avail_h = 240.0f;
    h.input.width = 320.0f;
    h.input.height = 240.0f;
    h.complete({7, 8});
    for (int mode = 1; mode <= 3; ++mode) {
        h.input.states["sr_color"] = mode;
        h.frame();  // REQUIRE inside frame(): the piece raised no error
        CHECK_FALSE(h.last.error.code == "program.ui_error");
        for (const auto& f : h.backend.fills) {
            CHECK_MESSAGE(f[0] >= -0.01f, "mode " << mode << " fill x " << f[0]);
            CHECK_MESSAGE(f[1] >= -0.01f, "mode " << mode << " fill y " << f[1]);
            CHECK_MESSAGE(f[0] + f[2] <= 320.01f, "mode " << mode << " fill right edge " << f[0] + f[2]);
            CHECK_MESSAGE(f[1] + f[3] <= 240.01f, "mode " << mode << " fill bottom edge " << f[1] + f[3]);
        }
        for (const auto& o : h.backend.outlines) {
            CHECK_MESSAGE(o[0] >= -0.01f, "mode " << mode << " outline x " << o[0]);
            CHECK_MESSAGE(o[1] >= -0.01f, "mode " << mode << " outline y " << o[1]);
            CHECK_MESSAGE(o[0] + o[2] <= 320.01f, "mode " << mode << " outline right edge " << o[0] + o[2]);
            CHECK_MESSAGE(o[1] + o[3] <= 240.01f, "mode " << mode << " outline bottom edge " << o[1] + o[3]);
        }
    }
}

TEST_CASE("landscape: draw projection identifies a different or unknown model step") {
    Harness h;
    std::vector<double> draws(512 * 51, 0.0);
    for (int digit = 0; digit < 512; ++digit) draws[digit * 51 + 50] = 3;
    h.input.tensors["draws"] = tensor({512, 51}, std::move(draws), 1);
    h.complete({7, 7});
    CHECK_MESSAGE(h.backend.shows("draws: step 3"), h.backend.all_texts());
    CHECK(h.backend.shows("any dy"));
    h.input.tensors["draws"] = tensor({512, 50}, std::vector<double>(512 * 50, 0.0), 2);
    h.frame();
    CHECK_MESSAGE(h.backend.shows("draws: step unknown"), h.backend.all_texts());
}

TEST_CASE("landscape v2: changing probe_digit keeps the previous complete landscape with a thin recompute bar and swaps in one frame") {
    Harness h;
    const auto v2_path = std::filesystem::path(CALIPER_TEST_SOURCE_ROOT) / "examples/mnist/pieces/spatial_robustness/2/ui.luau";
    std::ifstream in_file(v2_path, std::ios::binary);
    REQUIRE_MESSAGE(in_file.good(), v2_path.string());
    std::ostringstream ss;
    ss << in_file.rdbuf();
    REQUIRE_MESSAGE(h.vm.load(ss.str()), h.vm.diagnostic().message);

    auto labels = h.input.tensors["labels"];
    labels.values[9] = 7.0;
    h.input.tensors["labels"] = labels;
    h.set_digit_image(9, one_pixel(6, 20));

    h.complete({7, 8});
    REQUIRE(h.input.states["sr_digit"].get<int>() == 0);
    REQUIRE(h.input.states["sr_land_done"].get<int>() == 13);
    REQUIRE(h.backend.bars.empty());
    const std::size_t settled_fills = h.backend.fills.size();
    REQUIRE(settled_fills >= static_cast<std::size_t>(kShifts * kAngles));
    const auto digit0_pixels = h.backend.digit;

    // Switch to probe_digit 9: left input preview updates immediately, while digit 0's complete 13x31 landscape stays on screen.
    h.input.states["probe_digit"] = 9;
    h.frame();
    CHECK(h.backend.bars.empty());
    CHECK(h.backend.shows("Digit 9  label 7"));
    CHECK(h.backend.digit != digit0_pixels);
    CHECK(h.backend.shows("0/13"));
    CHECK(h.backend.shows("map: digit 0"));
    CHECK(h.backend.fills.size() > settled_fills);
    CHECK(h.input.states["sr_digit"].get<int>() == 0);
    CHECK(h.input.states["sr_land_done"].get<int>() == 0);

    // Answer chunk 1 (7 of 13 shifts): still keeps digit 0's complete landscape with 7/13 progress and no partial half-map.
    h.input.tensors["eval_reply"] = h.reply(h.sent.back(), 10);
    h.frame();
    CHECK(h.backend.bars.empty());
    CHECK(h.backend.shows("7/13"));
    CHECK(h.backend.shows("map: digit 0"));
    CHECK(h.backend.fills.size() > settled_fills);
    CHECK(h.input.states["sr_digit"].get<int>() == 0);
    CHECK(h.input.states["sr_land_done"].get<int>() == 7);

    // Answer chunk 2 (13 of 13 shifts): swaps in one frame to digit 9's complete landscape and clears the recompute bar.
    h.input.tensors["eval_reply"] = h.reply(h.sent.back(), 10);
    h.frame();
    CHECK(h.backend.bars.empty());
    CHECK_FALSE(h.backend.shows("/13"));
    CHECK_FALSE(h.backend.shows("map: digit 0"));
    CHECK(h.backend.shows("step 10"));
    CHECK(h.backend.fills.size() == settled_fills);
    CHECK(h.input.states["sr_digit"].get<int>() == 9);
    CHECK(h.input.states["sr_land_done"].get<int>() == 13);

    // Advance the live step to 15, start switching back to digit 0, then abort back to digit 9 before digit 0
    // finishes: digit 9 must still refresh to step 15 rather than staying pinned to step 10.
    h.input.step = 15;
    h.input.cursor.step = 15;
    h.input.cursor.latest = 15;
    h.input.states["probe_digit"] = 0;
    h.frame();
    const std::size_t after_switch_cmds = h.sent.size();
    h.input.states["probe_digit"] = 9;
    h.frame();
    CHECK(h.sent.size() == after_switch_cmds + 1u);
}
