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

// Spatial Robustness piece: the request it sends, the frame it takes from a reply, and the digit it draws
// for the cursor transform. A synthetic reply stands in for the run (shape [776, 12], as the scores reply).

namespace {

constexpr int kRows = 776;
constexpr int kCols = 12;
constexpr int kAngles = 31;

struct Backend final : caliper_ui::UiBackend {
    std::vector<std::string> texts;
    std::vector<std::uint32_t> digit;
    int digit_images = 0;
    float avail_w = 900.0f;
    float avail_h = 600.0f;
    std::array<float, 4> digit_rect{};
    std::vector<std::array<float, 5>> outlines;  // x, y, w, h, thickness
    std::vector<std::array<float, 4>> fills;

    void text(std::string_view content, bool, bool) override { texts.emplace_back(content); }
    bool button(std::string_view, float, float) override { return false; }
    std::pair<double, bool> slider(std::string_view, double v, double, double) override { return {v, false}; }
    std::pair<bool, bool> checkbox(std::string_view, bool v) override { return {v, false}; }
    bool plot_begin(std::string_view, const caliper_ui::UiPlotOptions&) override { return true; }
    void plot_line(std::string_view, const double*, const double*, std::size_t) override {}
    void plot_finish() override {}
    std::pair<float, float> avail_size() override { return {avail_w, avail_h}; }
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

    Harness() {
        REQUIRE_MESSAGE(vm.load(read_piece()), vm.diagnostic().message);
        input.panel_id = "spatial_robustness";
        input.width = 900.0f;
        input.height = 600.0f;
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
        backend.outlines.clear();
        backend.digit_images = 0;
        ++input.frame;
        const auto out = vm.frame(input, backend);
        REQUIRE_MESSAGE(out.ok(), out.error.message);
        for (const auto& w : out.state_writes) input.states[w.id] = w.value;
        for (const auto& c : out.commands) sent.push_back(c);
    }

    int tag_of_last_request() const {
        REQUIRE_FALSE(sent.empty());
        return sent.back().args.at("tag").get<int>();
    }

    // A reply to the request with `tag`: every grid point is right (class 3) except the angle indexes of
    // `wrong_from` and above at the horizontal shift index `wrong_dxi`, which predict class 5.
    caliper_ui::UiTensorData reply(int tag, int step, std::uint64_t generation, int wrong_dxi = -1, int wrong_from = 99) const {
        std::vector<double> v(static_cast<std::size_t>(kRows * kCols), 0.0);
        for (int r = 0; r < kRows; ++r) {
            const auto base = static_cast<std::size_t>(r * kCols);
            v[base] = tag;
            v[base + 1] = step;
            int cls = 3;
            if (r > 0) {
                const int k = r - 1;
                const int dxi = k / (5 * kAngles);
                const int ai = k % kAngles;
                if (dxi == wrong_dxi && ai >= wrong_from) cls = 5;
            }
            for (int c = 0; c < 10; ++c) v[base + 2 + static_cast<std::size_t>(c)] = (c == cls) ? -0.1 : -3.0;
        }
        return tensor({kRows, kCols}, std::move(v), generation);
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

TEST_CASE("spatial_robustness: the first request carries the published grid of Engstrom and others") {
    Harness h;
    h.frame();
    REQUIRE(h.sent.size() == 1);
    const auto& call = h.sent[0];
    CHECK(call.name == "run.eval");
    CHECK(call.args.at("reply") == "scores");
    CHECK(call.args.at("key") == "landscape");
    CHECK(call.args.at("shape") == nlohmann::json::array({1, 1, 28, 28}));
    const auto& affine = call.args.at("expand").at("affine");
    CHECK(affine.at("dx") == nlohmann::json::array({-3.0, -1.5, 0.0, 1.5, 3.0}));
    CHECK(affine.at("dy") == affine.at("dx"));
    REQUIRE(affine.at("angles").size() == 31);
    CHECK(affine.at("angles").front() == -30.0);
    CHECK(affine.at("angles").back() == 30.0);
    CHECK(affine.at("angles")[1].get<double>() - affine.at("angles")[0].get<double>() == 2.0);
    CHECK(affine.at("fill").get<double>() == doctest::Approx((0.0 - 0.1307) / 0.3081));
}

TEST_CASE("spatial_robustness: the request carries the digit as a normalized buffer") {
    Harness h;
    h.frame();
    REQUIRE(h.sent.size() == 1);
    const auto& values = *h.sent[0].buffers.at("values");
    REQUIRE(values.size() == 784 * sizeof(float));
    std::vector<float> x(784);
    std::memcpy(x.data(), values.data(), values.size());
    CHECK(x[14 * 28 + 14] == doctest::Approx((1.0 - 0.1307) / 0.3081));
    CHECK(x[0] == doctest::Approx((0.0 - 0.1307) / 0.3081));
}

TEST_CASE("spatial_robustness: before the first reply the panel draws only the loading text") {
    Harness h;
    h.frame();
    h.frame();
    CHECK(h.backend.shows("View Loading"));
    CHECK_FALSE(h.backend.shows("wrong"));
    CHECK(h.backend.digit_images == 0);
}

TEST_CASE("spatial_robustness: a reply to the request gives a complete frame with the wrong count and step") {
    Harness h;
    h.frame();
    // Angle indexes 20 to 30 at the horizontal shift index 1 are wrong: 11 points for each vertical shift.
    h.input.tensors["eval_reply"] = h.reply(h.tag_of_last_request(), 7, 1, 1, 20);
    h.frame();
    CHECK_FALSE(h.backend.shows("View Loading"));
    CHECK(h.backend.shows("wrong 55 of 775"));
    CHECK(h.backend.shows("step 7"));
    CHECK(h.backend.shows("Digit 0  label 3"));
    CHECK(h.backend.digit_images == 1);
}

TEST_CASE("spatial_robustness: the wrong count equals a direct count over rows 1 to 775 of the reply") {
    Harness h;
    h.frame();
    auto r = h.reply(h.tag_of_last_request(), 7, 1);
    // An irregular pattern of wrong rows, with row 0 (the natural digit) wrong too, which the count leaves out.
    int direct = 0;
    for (int row = 0; row < kRows; ++row) {
        const bool wrong = row == 0 || row % 7 == 0 || row % 11 == 3;
        if (!wrong) continue;
        const auto base = static_cast<std::size_t>(row * kCols);
        r.values[base + 2 + 3] = -3.0;
        r.values[base + 2 + 5] = -0.1;
        if (row > 0) ++direct;
    }
    h.input.tensors["eval_reply"] = r;
    h.frame();
    CHECK(h.backend.shows("wrong " + std::to_string(direct) + " of 775 grid points"));
}

TEST_CASE("spatial_robustness: a reply with a tag that no request carries is ignored") {
    Harness h;
    h.frame();
    h.input.tensors["eval_reply"] = h.reply(h.tag_of_last_request() + 1, 7, 1);
    h.frame();
    CHECK(h.backend.shows("View Loading"));
    CHECK(h.backend.digit_images == 0);
}

TEST_CASE("spatial_robustness: a reply that is no newer than the data at the send is ignored") {
    Harness h;
    h.input.tensors["eval_reply"] = h.reply(1, 3, 4);
    h.frame();
    h.input.tensors["eval_reply"] = h.reply(h.tag_of_last_request(), 7, 4);
    h.frame();
    CHECK(h.backend.shows("View Loading"));
}

TEST_CASE("spatial_robustness: a reply of the wrong shape is ignored") {
    Harness h;
    h.frame();
    h.input.tensors["eval_reply"] = tensor({10, 12}, std::vector<double>(120, 0.0), 1);
    h.frame();
    CHECK(h.backend.shows("View Loading"));
}

TEST_CASE("spatial_robustness: a reply with a value that is not finite is ignored") {
    Harness h;
    h.frame();
    auto r = h.reply(h.tag_of_last_request(), 7, 1);
    r.values[100] = std::nan("");
    h.input.tensors["eval_reply"] = r;
    h.frame();
    CHECK(h.backend.shows("View Loading"));
}

// Picks another test digit, as the slider and the sliced image source do together.
void pick_digit(Harness& h, int digit) {
    h.input.states["probe_digit"] = digit;
    h.set_digit_image(digit, one_pixel(5 + digit, 10));
}

TEST_CASE("spatial_robustness: another digit removes the old result in the same frame and sends at once") {
    Harness h;
    h.frame();
    h.input.tensors["eval_reply"] = h.reply(h.tag_of_last_request(), 7, 1, 1, 20);
    h.frame();
    REQUIRE(h.backend.shows("wrong 55 of 775 grid points"));
    pick_digit(h, 9);
    h.frame();
    REQUIRE(h.sent.size() == 2);
    CHECK(h.sent[1].args.at("tag").get<int>() != h.sent[0].args.at("tag").get<int>());
    CHECK(h.backend.shows("Digit 9"));
    CHECK_FALSE(h.backend.shows("Digit 0"));
    CHECK_FALSE(h.backend.shows("wrong"));
    CHECK_FALSE(h.backend.shows("loss"));
    CHECK_FALSE(h.backend.shows("predicted"));
    CHECK(h.backend.shows("Waiting for scores"));
    CHECK(h.backend.digit_images == 1);
}

TEST_CASE("spatial_robustness: the frame after another digit draws no landscape cursor and fewer marks than the answered frame") {
    Harness h;
    h.frame();
    h.input.tensors["eval_reply"] = h.reply(h.tag_of_last_request(), 7, 1);
    h.frame();
    const auto answered_fills = h.backend.fills.size();
    REQUIRE(answered_fills > 100);
    pick_digit(h, 9);
    h.frame();
    CHECK(h.backend.fills.size() < answered_fills / 10);
    CHECK(std::none_of(h.backend.outlines.begin(), h.backend.outlines.end(), [](const std::array<float, 5>& r) { return r[4] > 2.4f; }));
}

TEST_CASE("spatial_robustness: a late reply for the old digit changes nothing, and the reply of the new digit shows") {
    Harness h;
    h.frame();
    const int first = h.tag_of_last_request();
    h.input.tensors["eval_reply"] = h.reply(first, 7, 1);
    h.frame();
    pick_digit(h, 9);
    h.frame();
    const int second = h.tag_of_last_request();
    h.input.tensors["eval_reply"] = h.reply(first, 8, 2);
    h.frame();
    CHECK_FALSE(h.backend.shows("wrong"));
    CHECK(h.backend.shows("Waiting for scores"));
    h.input.tensors["eval_reply"] = h.reply(second, 9, 3);
    h.frame();
    CHECK(h.backend.shows("Digit 9"));
    CHECK(h.backend.shows("step 9"));
    CHECK_FALSE(h.backend.shows("Waiting for scores"));
}

TEST_CASE("spatial_robustness: another digit before the first reply sends at once and the old request is refused") {
    Harness h;
    h.frame();
    const int first = h.tag_of_last_request();
    pick_digit(h, 4);
    h.frame();
    REQUIRE(h.sent.size() == 2);
    h.input.tensors["eval_reply"] = h.reply(first, 7, 1);
    h.frame();
    CHECK(h.backend.shows("View Loading"));
    h.input.tensors["eval_reply"] = h.reply(h.tag_of_last_request(), 7, 2);
    h.frame();
    CHECK(h.backend.shows("Digit 4"));
}

TEST_CASE("spatial_robustness: a new step while a request waits sends nothing, and sends after the reply in the same frame") {
    Harness h;
    h.frame();
    h.input.cursor.latest = 6;
    h.frame();
    h.input.cursor.latest = 7;
    h.frame();
    CHECK(h.sent.size() == 1);
    h.input.tensors["eval_reply"] = h.reply(h.tag_of_last_request(), 5, 1);
    h.frame();
    CHECK(h.sent.size() == 2);
    CHECK(h.backend.shows("step 5"));
}

TEST_CASE("spatial_robustness: no frame between two replies of one digit is blank or covered") {
    Harness h;
    h.frame();
    std::uint64_t generation = 1;
    h.input.tensors["eval_reply"] = h.reply(h.tag_of_last_request(), 1, generation);
    h.frame();
    for (int step = 2; step < 12; ++step) {
        h.input.cursor.latest = step;
        h.frame();
        // A request is out, and the frame of the last reply stays whole and at full strength.
        CHECK(h.backend.shows("Digit 0"));
        CHECK(h.backend.shows("wrong"));
        CHECK(h.backend.digit_images == 1);
        CHECK_FALSE(h.backend.covers_panel());
        h.input.tensors["eval_reply"] = h.reply(h.tag_of_last_request(), step, ++generation);
        h.frame();
        CHECK(h.backend.shows("step " + std::to_string(step)));
        CHECK_FALSE(h.backend.covers_panel());
    }
}

TEST_CASE("spatial_robustness: each change of digit sends one request and the reply of the newest digit shows") {
    Harness h;
    h.frame();
    std::uint64_t generation = 1;
    int replies = 0;
    for (int d = 1; d <= 8; ++d) {
        pick_digit(h, d);
        h.frame();
        if (d % 2 == 0) {
            h.input.tensors["eval_reply"] = h.reply(h.tag_of_last_request(), d, ++generation);
            h.frame();
            ++replies;
            CHECK(h.backend.shows("Digit " + std::to_string(d)));
        }
    }
    CHECK(h.sent.size() == 9);
    CHECK(replies == 4);
}

TEST_CASE("spatial_robustness: a request that no reply answers is sent again after the hang guard") {
    Harness h;
    h.frame();
    h.input.dt = 4.0f;
    h.frame();
    h.frame();
    CHECK(h.sent.size() == 1);
    h.frame();
    CHECK(h.sent.size() == 2);
}

TEST_CASE("spatial_robustness: a horizontal shift of 3 px moves the digit 3 pixels right") {
    Harness h;
    h.frame();
    h.input.tensors["eval_reply"] = h.reply(h.tag_of_last_request(), 5, 1);
    h.input.states["sr_dx"] = 3.0;
    h.frame();
    h.frame();
    REQUIRE(h.backend.digit.size() == 784);
    CHECK(brightest(h.backend.digit) == std::pair<int, int>{17, 14});
}

TEST_CASE("spatial_robustness: a vertical shift of 3 px moves the digit 3 pixels down") {
    Harness h;
    h.frame();
    h.input.tensors["eval_reply"] = h.reply(h.tag_of_last_request(), 5, 1);
    h.input.states["sr_dy"] = 3.0;
    h.frame();
    h.frame();
    REQUIRE(h.backend.digit.size() == 784);
    CHECK(brightest(h.backend.digit) == std::pair<int, int>{14, 17});
}

TEST_CASE("spatial_robustness: a positive angle turns the digit counterclockwise as displayed") {
    Harness h;
    // The pixel at column 18, row 13 sits 4.5 right and 0.5 up from the center. A turn of 30 degrees
    // counterclockwise moves it to 3.65 right and 2.68 up: column 17.15, row 10.82.
    h.set_digit_image(0, one_pixel(18, 13));
    h.frame();
    h.input.tensors["eval_reply"] = h.reply(h.tag_of_last_request(), 5, 1);
    h.input.states["sr_angle"] = 30;
    h.frame();
    h.frame();
    REQUIRE(h.backend.digit.size() == 784);
    const auto [col, row] = brightest(h.backend.digit);
    CHECK(col == 17);
    CHECK(row == 11);
}

TEST_CASE("spatial_robustness: the grid point under the cursor decides whether the digit shows as wrong") {
    Harness h;
    h.frame();
    // The horizontal shift index 4 (+3 px) is wrong from the angle index 15 (0 degrees) upward.
    h.input.tensors["eval_reply"] = h.reply(h.tag_of_last_request(), 5, 1, 4, 15);
    h.input.states["sr_dx"] = 3.0;
    h.input.states["sr_angle"] = 0;
    h.frame();
    CHECK(h.backend.shows("(wrong)"));
    h.input.states["sr_dx"] = 0.0;
    h.frame();
    CHECK_FALSE(h.backend.shows("(wrong)"));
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
        g.input.tensors = h.input.tensors;
        g.backend.avail_w = 900.0f;
        g.backend.avail_h = 600.0f - origin.y;
        g.input.tensors.erase("eval_reply");
        g.frame();
        // The same reply, with the tag of the request of this run.
        auto reply = h.input.tensors["eval_reply"];
        for (std::size_t r = 0; r < 776; ++r) reply.values[r * 12] = g.tag_of_last_request();
        g.input.tensors["eval_reply"] = reply;
        g.frame();
        g.frame();
        return g.backend;
    }

    static ImVec2 center(const std::array<float, 4>& r) { return ImVec2(r[0] + r[2] / 2, r[1] + r[3] / 2); }
};

const std::array<float, 5>* cursor_cell(const Backend& b) {
    for (const auto& r : b.outlines)
        if (r[4] > 2.4f && r[4] < 2.6f) return &r;
    return nullptr;
}

}  // namespace

TEST_CASE("spatial_robustness: a drag of the digit by 3 px sets the shift and moves the landscape cursor on the same reply") {
    Panel p;
    p.frame(-50, -50, false);
    const int tag = p.h.tag_of_last_request();
    // The grid point at +3 px, 0 degrees is wrong, so the header can show that point.
    p.h.input.tensors["eval_reply"] = p.h.reply(tag, 7, 1, 4, 15);
    p.frame(-50, -50, false);
    p.frame(-50, -50, false);
    const Backend before = p.geometry();
    REQUIRE(before.digit_rect[2] > 0.0f);
    REQUIRE(cursor_cell(before) != nullptr);
    const auto cell_before = *cursor_cell(before);
    const ImVec2 c = Panel::center(before.digit_rect);
    const float px_per_pixel = before.digit_rect[2] / 28.0f;
    const float sx = p.origin.x + c.x;
    const float sy = p.origin.y + c.y;
    p.frame(sx, sy, false);
    p.frame(sx, sy, true);
    p.frame(sx + 1.5f * px_per_pixel, sy, true);
    p.frame(sx + 3.0f * px_per_pixel, sy, true);
    p.frame(sx + 3.0f * px_per_pixel, sy, false);
    p.frame(sx + 3.0f * px_per_pixel, sy, false);

    CHECK(p.h.input.states["sr_dx"].get<double>() == doctest::Approx(3.0));
    CHECK(p.h.input.states.value("sr_dy", 0.0) == doctest::Approx(0.0));
    CHECK(p.h.sent.size() == 1);
    const Backend after = p.geometry();
    REQUIRE(cursor_cell(after) != nullptr);
    CHECK((*cursor_cell(after))[0] == doctest::Approx(cell_before[0] + 2.0f * cell_before[2]));
    CHECK((*cursor_cell(after))[1] == doctest::Approx(cell_before[1]));
    CHECK(after.shows("dx +3.0  dy +0.0  angle +0  loss 3.00  predicted 5 (wrong)"));
    CHECK(after.shows("step 7"));
    CHECK(brightest(after.digit) == std::pair<int, int>{17, 14});
}

TEST_CASE("spatial_robustness: a click on the landscape sets the shift and the angle of that cell and turns the digit") {
    Panel p;
    p.frame(-50, -50, false);
    p.h.input.tensors["eval_reply"] = p.h.reply(p.h.tag_of_last_request(), 7, 1);
    p.frame(-50, -50, false);
    p.frame(-50, -50, false);
    const Backend before = p.geometry();
    REQUIRE(cursor_cell(before) != nullptr);
    const auto cell = *cursor_cell(before);
    // Two columns left and five rows up from the cursor cell: the shift -3 px and the angle +10 degrees.
    const float sx = p.origin.x + cell[0] + cell[2] / 2 - 2 * cell[2];
    const float sy = p.origin.y + cell[1] + cell[3] / 2 - 5 * cell[3];
    p.frame(sx, sy, false);
    p.frame(sx, sy, true);
    p.frame(sx, sy, false);
    p.frame(sx, sy, false);

    CHECK(p.h.input.states["sr_dx"].get<double>() == doctest::Approx(-3.0));
    CHECK(p.h.input.states["sr_angle"].get<int>() == 10);
    CHECK(p.h.sent.size() == 1);
    const Backend after = p.geometry();
    CHECK(after.shows("dx -3.0  dy +0.0  angle +10"));
    CHECK(after.digit != before.digit);
}
