// panel.render: a fake SessionHost that renders with OffscreenPanelRenderer,
// as the app's host will, bound to a session over a real workspace; the
// command returns a PNG of the panel at the size asked. The encoding helpers
// run headless.
#define STB_IMAGE_IMPLEMENTATION
#define STBI_ONLY_PNG
#include <stb_image.h>

#include "blueprint_runtime/blueprint_annotations.h"
#include "blueprint_runtime/blueprint_offscreen.h"
#include "blueprint_runtime/blueprint_runtime.h"

#include "blueprint_test_canvas.h"
#include "blueprint_test_workspace.h"
#include "../../../../tests/ui_piece/test_clock.h"

#include <caliper_builder/programs/pieces.h>
#include <caliper_builder/session/panel_data.h>
#include <caliper_builder/blueprint/format.h>

#include <doctest/doctest.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <sstream>

using namespace caliper_host;
using namespace blueprint_test;
using nlohmann::json;

namespace {

std::string read_file_text(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    std::ostringstream ss;
    ss << in.rdbuf();
    return ss.str();
}

caliper_builder::TensorData make_f32_tensor(const std::vector<int64_t>& shape, const std::vector<float>& vals) {
    auto res = caliper_builder::TensorData::allocate(caliper_builder::DType::f32, shape);
    REQUIRE_MESSAGE(res.error.ok(), res.error.message);
    REQUIRE(res.tensor.nbytes() == vals.size() * sizeof(float));
    if (!vals.empty()) std::memcpy(res.tensor.mutable_data(), vals.data(), res.tensor.nbytes());
    return std::move(res.tensor);
}

class SyntheticLiveSource final : public caliper_builder::CatalogDataSource {
public:
    std::string pending_source;

    void set_tensor(const std::string& id, caliper_builder::TensorData t) {
        tensors_[id] = std::move(t);
        ++gen_;
    }
    void set_series(const std::string& id, const std::string&, const std::vector<std::pair<int, double>>& pts) {
        std::vector<float> vals;
        vals.reserve(pts.size());
        for (const auto& [step, v] : pts) {
            (void)step;
            vals.push_back(static_cast<float>(v));
        }
        tensors_[id] = make_f32_tensor({static_cast<int64_t>(vals.size())}, vals);
        ++gen_;
    }
    std::uint64_t generation(const std::string& id) override {
        return (tensors_.count(id) || tables_.count(id)) ? gen_ : 0;
    }
    caliper_builder::ServedData read(const std::string& id, const caliper_builder::ServedRequest&) override {
        caliper_builder::ServedData out;
        if (const auto it = tensors_.find(id); it != tensors_.end()) {
            out.generation = gen_;
            out.tabular = false;
            out.tensor = it->second;
            return out;
        }
        if (const auto it = tables_.find(id); it != tables_.end()) {
            out = it->second;
            out.generation = gen_;
            return out;
        }
        out.error = caliper_builder::Error(id == pending_source ? "resolve.waiting" : "resolve.unavailable",
                                          "Live source " + id + " is not populated.");
        return out;
    }

private:
    std::uint64_t gen_ = 1;
    std::map<std::string, caliper_builder::TensorData> tensors_;
    std::map<std::string, caliper_builder::ServedData> tables_;
};

std::shared_ptr<SyntheticLiveSource> make_mnist_live_source(bool include_eval) {
    auto live = std::make_shared<SyntheticLiveSource>();

    // Class Separation publishes 512 probe digits with 10 scores, a label, and 784 pixels each.
    std::vector<float> logits(512 * 10, -2.0f);
    std::vector<float> labels(512, 0.0f);
    for (int i = 0; i < 512; ++i) {
        const int cls = i % 10;
        labels[i] = static_cast<float>(cls);
        for (int c = 0; c < 10; ++c) {
            logits[i * 10 + c] = (c == cls) ? 4.5f : (-1.5f + 0.1f * static_cast<float>((i + c) % 5));
        }
    }
    live->set_tensor("live:probe.class_separation.logits", make_f32_tensor({512, 10}, logits));
    live->set_tensor("live:probe.class_separation.labels", make_f32_tensor({1, 512}, labels));

    std::vector<float> images(512 * 784, 0.0f);
    for (int i = 0; i < 512; ++i) {
        for (int p = 0; p < 784; ++p) {
            images[i * 784 + p] = static_cast<float>((p % 28) > 6 && (p % 28) < 22) * 0.8f;
        }
    }
    live->set_tensor("live:probe.class_separation.images", make_f32_tensor({512, 784}, images));

    // Scalar training series.
    std::vector<std::pair<int, double>> loss_pts, acc_pts;
    for (int step = 1; step <= 32; ++step) {
        loss_pts.push_back({step * 10, 2.0 / std::sqrt(static_cast<double>(step))});
        acc_pts.push_back({step * 10, std::min(0.99, 0.4 + 0.018 * static_cast<double>(step))});
    }
    live->set_series("live:loss", "loss", loss_pts);
    live->set_series("live:accuracy", "accuracy", acc_pts);

    // Stroke Evidence conv1 filters [32, 1, 3, 3].
    std::vector<float> filters(32 * 9, 0.0f);
    for (size_t i = 0; i < filters.size(); ++i) filters[i] = std::sin(static_cast<float>(i) * 0.37f) * 0.5f;
    live->set_tensor("live:conv1.filters", make_f32_tensor({32, 1, 3, 3}, filters));

    // Decision Boundary digit atlas [280, 224] and metadata [80, 4].
    std::vector<float> bank(280 * 224, 0.0f);
    for (int r = 0; r < 280; ++r) {
        for (int c = 0; c < 224; ++c) {
            const int lr = r % 28, lc = c % 28;
            bank[r * 224 + c] = (lr >= 6 && lr <= 21 && lc >= 8 && lc <= 19) ? 0.85f : 0.05f;
        }
    }
    live->set_tensor("live:program.probe_digit_bank", make_f32_tensor({280, 224}, bank));
    std::vector<float> meta(80 * 4, 0.0f);
    for (int slot = 0; slot < 80; ++slot) {
        const float cls = static_cast<float>(slot / 8);
        meta[slot * 4 + 0] = cls;
        meta[slot * 4 + 1] = cls;
        meta[slot * 4 + 2] = 0.96f;
        meta[slot * 4 + 3] = static_cast<float>(slot);
    }
    live->set_tensor("live:program.probe_digit_meta", make_f32_tensor({80, 4}, meta));

    if (include_eval) {
        std::vector<float> img(28 * 28, -0.42f);
        for (int r = 6; r < 22; ++r)
            for (int c = 10; c < 18; ++c) img[r * 28 + c] = 2.4f;
        live->set_tensor("live:eval.input", make_f32_tensor({1, 1, 28, 28}, img));

        std::vector<float> conv1(32 * 26 * 26, 0.0f);
        for (size_t i = 0; i < conv1.size(); ++i) conv1[i] = 0.2f + 0.5f * std::sin(static_cast<float>(i) * 0.13f);
        live->set_tensor("live:eval.conv1.act", make_f32_tensor({1, 32, 26, 26}, conv1));

        std::vector<float> conv2(64 * 24 * 24, 0.0f);
        for (size_t i = 0; i < conv2.size(); ++i) conv2[i] = 0.25f + 0.4f * std::cos(static_cast<float>(i) * 0.11f);
        live->set_tensor("live:eval.conv2.act", make_f32_tensor({1, 64, 24, 24}, conv2));

        std::vector<float> pool1(64 * 12 * 12, 0.0f);
        for (size_t i = 0; i < pool1.size(); ++i) pool1[i] = 0.3f + 0.35f * std::sin(static_cast<float>(i) * 0.17f);
        live->set_tensor("live:eval.dropout1.act", make_f32_tensor({1, 64, 12, 12}, pool1));

        std::vector<float> fc1(128, 0.0f);
        for (size_t i = 0; i < fc1.size(); ++i) fc1[i] = 0.5f * std::sin(static_cast<float>(i) * 0.23f);
        live->set_tensor("live:eval.fc1.act", make_f32_tensor({1, 128}, fc1));
        live->set_tensor("live:eval.dropout2.act", make_f32_tensor({1, 128}, fc1));

        std::vector<float> fc2 = {-1.2f, -0.8f, 0.4f, 4.1f, -1.5f, 0.2f, -1.0f, -0.5f, 0.1f, -0.9f};
        live->set_tensor("live:eval.fc2.act", make_f32_tensor({1, 10}, fc2));
        live->set_tensor("live:eval.output", make_f32_tensor({1, 10}, fc2));

        std::vector<float> probs = {0.004f, 0.006f, 0.022f, 0.910f, 0.003f, 0.018f, 0.005f, 0.009f, 0.016f, 0.007f};
        live->set_tensor("live:eval.probs", make_f32_tensor({1, 10}, probs));
        std::vector<float> paired(795);
        paired[0] = 40;
        std::copy(img.begin(), img.end(), paired.begin() + 1);
        std::copy(probs.begin(), probs.end(), paired.begin() + 785);
        live->set_tensor("live:eval.classification", make_f32_tensor({1, 795}, paired));
        for (const char* name : {"input", "conv1.act", "conv2.act", "dropout1.act", "fc1.act", "dropout2.act",
                                 "fc2.act", "output", "probs", "classification"}) {
            const std::string base = std::string("live:eval.") + name;
            live->set_tensor("live:eval.single." + std::string(name), live->read(base, {}).tensor);
        }
        {
            // The original digit precedes the grid of 6 px squares at stride 1.
            constexpr int side = 28 - 6 + 1;
            constexpr int rows = 1 + side * side;
            constexpr int cols = 12;
            std::vector<float> reply(rows * cols);
            std::vector<float> occlusion(rows * cols);
            for (int r = 0; r < rows; ++r) {
                const int base = r * cols;
                reply[base] = occlusion[base] = 1;
                reply[base + 1] = occlusion[base + 1] = paired[0];
                const float keep = 0.9f - 0.2f * static_cast<float>(r % side) / side;
                for (int c = 0; c < 10; ++c) {
                    reply[base + 2 + c] = std::log(c == 3 ? keep : 0.011f);
                    occlusion[base + 2 + c] = std::log(c == 3 ? keep : (1.0f - keep) / 9.0f);
                }
            }
            // The paired reply uses the full prediction for its first row.
            std::transform(probs.begin(), probs.end(), occlusion.begin() + 2,
                           [](float p) { return std::log(p); });
            live->set_tensor("live:eval.reply.evidence", make_f32_tensor({rows, cols}, reply));
            live->set_tensor("live:eval.single.occlusion", make_f32_tensor({rows, cols}, occlusion));
        }
    }
    return live;
}

std::string base64_decode(const std::string& in) {
    auto val = [](char c) -> int {
        if (c >= 'A' && c <= 'Z') return c - 'A';
        if (c >= 'a' && c <= 'z') return c - 'a' + 26;
        if (c >= '0' && c <= '9') return c - '0' + 52;
        if (c == '+') return 62;
        if (c == '/') return 63;
        return -1;
    };
    std::string out;
    uint32_t buf = 0;
    int bits = 0;
    for (char c : in) {
        const int v = val(c);
        if (v < 0) continue;
        buf = buf << 6 | (uint32_t)v;
        bits += 6;
        if (bits >= 8) {
            bits -= 8;
            out += (char)((buf >> bits) & 0xff);
        }
    }
    return out;
}

// The app's host, reduced to panel.render: it draws with the runtime's
// renderer and records what the session handed it.
class FakeHost : public caliper_builder::SessionHost {
public:
    std::vector<std::string> panels;
    std::vector<size_t> slots;
    caliper_builder::CommandOutput app_info() override { return fail(); }
    caliper_builder::CommandOutput app_instruments() override { return fail(); }
    caliper_builder::CommandOutput app_launch(const std::string&) override { return fail(); }
    caliper_builder::CommandOutput capture_frame() override { return fail(); }
    explicit FakeHost(BlueprintOffscreen* canvas, caliper_builder::Session* session = nullptr)
        : renderer(canvas), session_(session) {}
    caliper_builder::CommandOutput render_panel(const caliper_builder::blueprint::Blueprint& blueprint,
                                                const caliper_builder::PanelData& data, int width, int height) override {
        panels.push_back(data.panel);
        slots.push_back(data.slots.size());
        if (session_) {
            renderer.set_workspace(session_->workspace());
            renderer.set_instrument_state(&session_->values(), &session_->history());
        }
        return panel_render_output(renderer.render_panel(blueprint, data, width, height));
    }
    caliper_builder::CommandOutput check_blueprint(const caliper_builder::blueprint::Blueprint& blueprint,
                                                   const std::vector<caliper_builder::PanelData>& panel_data,
                                                   int width, int height) override {
        return check_blueprint(blueprint, panel_data, width, height, caliper_builder::BlueprintCheckOptions{});
    }
    caliper_builder::CommandOutput check_blueprint(const caliper_builder::blueprint::Blueprint& blueprint,
                                                   const std::vector<caliper_builder::PanelData>& panel_data,
                                                   int width, int height,
                                                   const caliper_builder::BlueprintCheckOptions& options) override {
        if (session_) {
            renderer.set_workspace(session_->workspace());
            renderer.set_instrument_state(&session_->values(), &session_->history());
        }
        return blueprint_check_output(renderer.check_blueprint(blueprint, panel_data, width, height, options));
    }

private:
    static caliper_builder::CommandOutput fail() {
        return caliper_builder::CommandOutput::fail(caliper_builder::Error("command.not_bound", "not in this test"));
    }
    OffscreenPanelRenderer renderer;
    caliper_builder::Session* session_ = nullptr;
};

}  // namespace

TEST_CASE("panel.render: base64 and the command's result form") {
    CHECK(blueprint_base64("") == "");
    CHECK(blueprint_base64("f") == "Zg==");
    CHECK(blueprint_base64("fo") == "Zm8=");
    CHECK(blueprint_base64("foo") == "Zm9v");
    CHECK(blueprint_base64("foobar") == "Zm9vYmFy");
    CHECK(base64_decode(blueprint_base64(std::string("\x00\xff\x10", 3))) == std::string("\x00\xff\x10", 3));
    PanelPng png;
    png.png = "abc";
    png.width = 64;
    png.height = 65;
    const auto out = panel_render_output(png);
    CHECK(out.error.ok());
    CHECK(out.result == json{{"png_base64", "YWJj"}, {"width", 64}, {"height", 65}});
    png.error = "The panel could not be drawn.";
    const auto bad = panel_render_output(png);
    CHECK(bad.error.code == "panel.render_failed");
    CHECK(bad.error.message == "The panel could not be drawn.");
}

TEST_SUITE("gpu") {

TEST_CASE("panel.render: the session's panel drawn by the host's renderer, as a PNG of the size asked") {
    if (!canvas()) return;
    const std::string root = fresh_dir("panel-render");
    auto s = dashboard_workspace(root + "/workspace", root);
    auto host = std::make_shared<FakeHost>(canvas());
    s->set_host(host);

    const json r = ok(*s, "panel.render", {{"id", "attention"}, {"width", 320}, {"height", 200}});
    REQUIRE(host->panels == std::vector<std::string>{"attention"});
    CHECK(host->slots[0] == 1);
    CHECK(r["width"] == 320);
    CHECK(r["height"] == 200);
    const std::string png = base64_decode(r["png_base64"].get<std::string>());
    int w = 0, h = 0, ch = 0;
    unsigned char* px = stbi_load_from_memory((const unsigned char*)png.data(), (int)png.size(), &w, &h, &ch, 4);
    REQUIRE(px);
    CHECK(w == 320);
    CHECK(h == 200);
    Image img;
    img.w = w;
    img.h = h;
    img.px.assign(px, px + (size_t)w * h * 4);
    stbi_image_free(px);
    // The decoded PNG from panel.render matches a direct offscreen draw of the
    // resolved panel byte-for-byte, and shows the 8x8 diagonal heatmap (8 cells
    // at lut[255], 56 at lut[0]; rgba8unorm +/-1 rounding).
    const auto bp = s->open_blueprint()->blueprint;
    const auto* panel = bp.find_panel("attention");
    REQUIRE(panel != nullptr);
    BlueprintColorKey key;
    key.reset(bp);
    BlueprintPanelView direct_view;
    direct_view.data = prepare_panel(bp, *panel, s->resolve("attention"));
    direct_view.key = &key;
    BlueprintLiveHost live_host;
    live_host.blueprint = &bp;
    direct_view.blueprint_panel = panel;
    direct_view.instruments = &live_host;
    const Image direct = render(320, 200, [&](const ImRect& area) {
        const BlueprintPanelFrame f = draw_blueprint_panel(direct_view, area, canvas()->look(), canvas()->textures());
        draw_panel_overlays(*panel, f.content, canvas()->look(), live_host);
    });
    canvas()->with_context([&] { canvas()->textures().release(direct_view.texture); });
    CHECK(img.px == direct.px);
    const uint32_t* lut = blueprint_colormap_lut(kCmapMagma);
    const auto hi = img.count(near(lut[255], 1));
    const auto lo = img.count(near(lut[0], 1));
    CHECK(hi.n > 0);
    CHECK(lo.n > hi.n);

    // Another panel, another size: the canvas follows.
    const json c = ok(*s, "panel.render", {{"id", "curves"}, {"width", 640}, {"height", 360}});
    CHECK(c["width"] == 640);
    const std::string png2 = base64_decode(c["png_base64"].get<std::string>());
    px = stbi_load_from_memory((const unsigned char*)png2.data(), (int)png2.size(), &w, &h, &ch, 4);
    REQUIRE(px);
    CHECK(w == 640);
    CHECK(h == 360);
    stbi_image_free(px);

    // A panel the blueprint does not have never reaches the host.
    caliper_builder::CommandInvocation inv;
    inv.name = "panel.render";
    inv.args = {{"id", "nowhere"}};
    const auto miss = s->invoke(std::move(inv));
    CHECK_FALSE(miss.ok);
    CHECK(miss.error.code == "panel.not_found");
    CHECK(host->panels.size() == 2);
    s->set_host(nullptr);
    s->close();
}

#if defined(__APPLE__)
TEST_CASE("panel.render: OffscreenPanelRenderer renders a ui panel with scene.begin and scene.points on Metal") {
    if (!canvas()) return;

    caliper_builder::blueprint::Piece ui_piece;
    ui_piece.name = "offscreen_scene_ui";
    ui_piece.version = 1;
    ui_piece.ui = caliper_builder::blueprint::Ui{8.0};
    ui_piece.files["ui.luau"] = R"luau(
--!strict
return {
    draw = function(_ctx: UiContext): ()
        if scene.begin("vp", 240, 180, { center_x = 0.0, center_y = 0.0, half_height = 1.0 }) then
            scene.points("pts", {
                xs = { 0.0 },
                ys = { 0.0 },
                color = theme.rgba(255, 48, 48, 255),
                size = 36.0,
            })
            scene.finish()
        end
    end,
}
)luau";
    ui_piece.hash = caliper_builder::programs::piece_hash(ui_piece);

    caliper_builder::blueprint::Blueprint bp;
    bp.version = caliper_builder::blueprint::kFormatVersion;
    caliper_builder::blueprint::Panel panel;
    panel.id = "scene_ui";
    panel.primitive = caliper_builder::blueprint::Primitive::ui;
    bp.panels.push_back(panel);
    bp.pieces.push_back(ui_piece);
    caliper_builder::blueprint::Program prog;
    prog.id = "ui_prog";
    prog.panel = "scene_ui";
    prog.piece = caliper_builder::blueprint::PieceRef{
        ui_piece.name, ui_piece.version, ui_piece.hash, caliper_builder::blueprint::PieceFrom::inline_piece};
    bp.programs.push_back(prog);

    caliper_builder::PanelData pd;
    pd.panel = "scene_ui";
    pd.primitive = caliper_builder::blueprint::Primitive::ui;

    OffscreenPanelRenderer renderer(canvas());
    const PanelPng png = renderer.render_panel(bp, pd, 320, 260);
    REQUIRE_MESSAGE(png.ok(), png.error);
    CHECK(png.width == 320);
    CHECK(png.height == 260);

    int w = 0, h = 0, ch = 0;
    unsigned char* px = stbi_load_from_memory(
        reinterpret_cast<const unsigned char*>(png.png.data()), static_cast<int>(png.png.size()), &w, &h, &ch, 4);
    REQUIRE(px != nullptr);
    CHECK(w == 320);
    CHECK(h == 260);
    Image img;
    img.w = w;
    img.h = h;
    img.px.assign(px, px + static_cast<std::size_t>(w) * static_cast<std::size_t>(h) * 4);
    stbi_image_free(px);

    const auto red = img.count([](uint32_t rgb) {
        const int r = int(rgb & 0xff), g = int((rgb >> 8) & 0xff), b = int((rgb >> 16) & 0xff);
        return r > 200 && g < 80 && b < 80;
    });
    CHECK(red.n > 300);
}
#endif

TEST_CASE("blueprint.check: Class Separation, Stroke Evidence, and Decision Boundary pass offscreen self-check with zero lint or text faults") {
    if (!canvas()) return;
    namespace fs = std::filesystem;

    auto verify_png = [](const json& panel_json) {
        REQUIRE(panel_json.contains("png_base64"));
        const std::string png = base64_decode(panel_json["png_base64"].get<std::string>());
        int w = 0, h = 0, ch = 0;
        unsigned char* px = stbi_load_from_memory(reinterpret_cast<const unsigned char*>(png.data()),
                                                  static_cast<int>(png.size()), &w, &h, &ch, 4);
        REQUIRE(px != nullptr);
        CHECK(w == panel_json["width"].get<int>());
        CHECK(h == panel_json["height"].get<int>());
        stbi_image_free(px);
    };

    const fs::path mnist_dir = fs::path(CALIPER_EXAMPLES_DIR) / "mnist";
    REQUIRE(fs::is_directory(mnist_dir / "pieces"));

    struct Case {
        const char* name;
        const char* rel_bp;
        bool include_eval;
        std::size_t expected_panels;
    };
    const Case cases[] = {
        {"class_separation", "instruments/class_separation/class_separation.blueprint.toml", true, 2},
        {"stroke_evidence_primed", "instruments/stroke_evidence/stroke_evidence.blueprint.toml", true, 5},
        {"stroke_evidence_unprimed", "instruments/stroke_evidence/stroke_evidence.blueprint.toml", false, 5},
        {"decision_boundary", "instruments/decision_boundary/decision_boundary.blueprint.toml", true, 2},
    };

    for (const Case& c : cases) {
        CAPTURE(c.name);
        const std::string ws = fresh_dir(std::string("check-") + c.name);
        fs::copy(mnist_dir / "pieces", fs::path(ws) / "pieces", fs::copy_options::recursive);
        fs::copy(mnist_dir / "instruments", fs::path(ws) / "instruments", fs::copy_options::recursive);

        auto opened = caliper_builder::Session::open(ws);
        REQUIRE_MESSAGE(opened.error.ok(), opened.error.message);
        auto& s = *opened.session;
        auto live = make_mnist_live_source(c.include_eval);
        s.data_sources().set(caliper_builder::CatalogKind::live, live);
        auto host = std::make_shared<FakeHost>(canvas(), &s);
        s.set_host(host);

        REQUIRE(ok(s, "blueprint.open", {{"path", c.rel_bp}}).contains("path"));
        // Seed the trajectory and accuracy windows from the fixture.
        if (std::string(c.name) == "class_separation") {
            const auto logits_served = live->read("live:probe.class_separation.logits", {});
            const auto accuracy = live->read("live:accuracy", {});
            const auto loss = live->read("live:loss", {});
            for (int step = 10; step <= 40; step += 10) {
                s.history().append("live:probe.class_separation.logits", step, logits_served.tensor);
                s.history().append_series("live:accuracy", step, accuracy.tensor.element(step / 10 - 1));
                s.history().append_series("live:loss", step, loss.tensor.element(step / 10 - 1));
            }
            // Accuracy updates every optimizer step, including between the 1,024 kept projections.
            for (int step = 41; step <= 40 + 1024; ++step)
                s.history().append_series("live:accuracy", step, 1.0);
            const auto early = s.history().window("accuracy", 10, 20);
            REQUIRE(early.size() == 2);
            CHECK(early.front().second.element(0) == accuracy.tensor.element(0));
        } else if (std::string(c.name) == "decision_boundary") {
            const auto meta = live->read("live:program.probe_digit_meta", {});
            s.history().append_view("live:program.probe_digit_meta", 40, meta.tensor);
        }

        const json res = ok(s, "blueprint.check", {{"width", 1440}, {"height", 900}});
        INFO("result=", res.dump(2));
        CHECK(res["ok"] == true);
        CHECK(res["runtime_errors"].empty());
        CHECK(res["nan_values"].empty());
        CHECK(res["clipped_text"].empty());
        CHECK(res["overlapping_text"].empty());
        CHECK(res["missing_sources"].empty());
        if (c.include_eval) {
            CHECK(res["empty_sources"].empty());
        }
        CHECK(res["lint"].empty());
        REQUIRE(res["panels"].size() == c.expected_panels);
        for (const auto& p : res["panels"]) {
            CAPTURE(p["id"].get<std::string>());
            CHECK(p["partial_frame"] == false);
            CHECK(p["empty_state"] == false);
            CHECK(p["loading"] == false);
            CHECK(p["runtime_error"] == "");
            CHECK(p["clipped_text"].empty());
            CHECK(p["overlapping_text"].empty());
            CHECK(p["nan_sources"].empty());
            CHECK(p["frame_ms"].get<double>() <= 16.0);
            verify_png(p);
        }
        s.set_host(nullptr);
        s.close();
    }
}

TEST_CASE("Decision Boundary offers steps with retained digit metadata for both panels") {
    const std::string ws = fresh_dir("decision-boundary-retained-metadata");
    auto opened = caliper_builder::Session::open(ws);
    REQUIRE(opened.error.ok());
    auto& s = *opened.session;
    auto live = make_mnist_live_source(true);
    s.data_sources().set(caliper_builder::CatalogKind::live, live);
    const auto decision_boundary = std::filesystem::path(CALIPER_EXAMPLES_DIR) /
                                   "mnist/instruments/decision_boundary/decision_boundary.blueprint.toml";
    REQUIRE(ok(s, "blueprint.new", {{"title", "Decision Boundary History"}}).contains("text"));
    REQUIRE(ok(s, "blueprint.set_text", {{"text", read_file_text(decision_boundary.string())}}).contains("diff"));

    std::map<int, caliper_builder::TensorData> metadata;
    for (const int step : {0, 10, 400}) {
        std::vector<float> values(80 * 4);
        for (std::size_t i = 0; i < values.size(); ++i)
            values[i] = static_cast<float>(step) + static_cast<float>(i) / 1024;
        const auto tensor = make_f32_tensor({80, 4}, values);
        metadata.emplace(step, tensor);
        live->set_tensor("live:program.probe_digit_meta", tensor);
        s.history().append_view("live:program.probe_digit_meta", step, tensor);
    }
    for (const int step : {0, 10, 11, 399}) {
        s.history().append_series("live:accuracy", step, 0.9);
        s.history().append_series("live:loss", step, 0.6);
    }

    const auto check = [&](int requested, int expected, int probe, int metric) {
        CAPTURE(requested);
        auto want = s.history().cursor();
        want.step = requested;
        want.live = false;
        const auto held = s.history().set_cursor(want);
        REQUIRE_FALSE(held.live);
        REQUIRE(held.step == expected);
        s.values().set_cursor(held);
        for (const std::string panel : {"morph_stage", "digit_selector"}) {
            CAPTURE(panel);
            const auto resolved = s.resolve(panel);
            REQUIRE(resolved.error.ok());
            REQUIRE(caliper::source_gate(resolved.sources, held.step).complete());
            const auto slot = std::find_if(resolved.slots.begin(), resolved.slots.end(),
                                           [](const auto& value) { return value.slot == "meta"; });
            REQUIRE(slot != resolved.slots.end());
            CHECK(slot->snapshot_step == probe);
            const auto& expected_meta = metadata.at(probe);
            REQUIRE(slot->tensor.shape() == expected_meta.shape());
            REQUIRE(slot->tensor.nbytes() == expected_meta.nbytes());
            CHECK(std::memcmp(slot->tensor.data(), expected_meta.data(), expected_meta.nbytes()) == 0);
            if (panel == "digit_selector") {
                for (const std::string name : {"acc", "loss"}) {
                    const auto metric_source = std::find_if(resolved.sources.begin(), resolved.sources.end(),
                                                            [&](const auto& source) { return source.slot == name; });
                    REQUIRE(metric_source != resolved.sources.end());
                    CHECK(metric_source->step == metric);
                }
            }
        }
    };

    check(0, 0, 0, 0);
    check(10, 10, 10, 10);
    check(11, 11, 10, 11);
    check(400, 400, 400, 399);

    auto current = s.history().cursor();
    current.live = true;
    s.history().set_cursor(current);
    s.history().shrink_for_pressure();
    REQUIRE(s.history().at("train_accuracy", 399));
    REQUIRE(s.history().at("train_loss", 399));
    CHECK_FALSE(s.history().at("digit_meta", 399));
    CHECK(s.history().kept_steps() == std::vector<std::int64_t>{400});
    check(10, 400, 400, 399);
    check(399, 400, 400, 399);
}


TEST_CASE("blueprint.check: old M9 MNIST dashboard is rejected with dashboard lint codes") {
    if (!canvas()) return;
    namespace fs = std::filesystem;

    const fs::path fixture_dir = fs::path(CALIPER_TEST_FIXTURES) / "mnist_dashboard";
    REQUIRE(fs::is_regular_file(fixture_dir / "mnist_dashboard.blueprint.toml"));

    const std::string ws = fresh_dir("check-m9-dashboard");
    fs::copy(fixture_dir / "pieces", fs::path(ws) / "pieces", fs::copy_options::recursive);
    const std::string bp_text = read_file_text((fixture_dir / "mnist_dashboard.blueprint.toml").string());

    auto opened = caliper_builder::Session::open(ws);
    REQUIRE_MESSAGE(opened.error.ok(), opened.error.message);
    auto& s = *opened.session;
    s.data_sources().set(caliper_builder::CatalogKind::live, make_mnist_live_source(false));
    auto host = std::make_shared<FakeHost>(canvas(), &s);
    s.set_host(host);

    const json res = ok(s, "blueprint.check", {{"text", bp_text}, {"width", 1440}, {"height", 900}});
    INFO("m9 result=", res.dump(2));
    CHECK(res["ok"] == false);
    REQUIRE_FALSE(res["lint"].empty());
    bool has_dashboard_lint = false;
    for (const auto& item : res["lint"]) {
        const std::string code = item.value("code", "");
        if (code.rfind("piece.ui_lint_", 0) == 0 || code.rfind("blueprint.lint_", 0) == 0) {
            has_dashboard_lint = true;
        }
    }
    CHECK(has_dashboard_lint);
    s.set_host(nullptr);
    s.close();
}

TEST_CASE("blueprint.check: design lints return warnings with ok true while correctness lints fail ok") {
    if (!canvas()) return;

    const std::string ws = fresh_dir("check-design-warnings");
    auto opened = caliper_builder::Session::open(ws);
    REQUIRE_MESSAGE(opened.error.ok(), opened.error.message);
    auto& s = *opened.session;
    s.set_review(caliper_builder::CommandOrigin::agent, false);

    auto live = std::make_shared<SyntheticLiveSource>();
    std::vector<float> grid(8 * 8, 0.0f);
    for (int r = 0; r < 8; ++r) {
        for (int c = 0; c < 8; ++c) {
            grid[static_cast<std::size_t>(r * 8 + c)] = 0.1f * static_cast<float>(r + c);
        }
    }
    live->set_tensor("live:probe_grid", make_f32_tensor({2, 4, 8}, grid));
    live->set_tensor("live:flat_grid", make_f32_tensor({8, 8}, grid));
    s.data_sources().set(caliper_builder::CatalogKind::live, live);
    auto host = std::make_shared<FakeHost>(canvas(), &s);
    s.set_host(host);

    auto make_ui_bp = [](const std::string& piece_name, const std::string& luau, bool with_linked_heatmap = false) {
        caliper_builder::blueprint::Piece piece;
        piece.name = piece_name;
        piece.version = 1;
        piece.ui = caliper_builder::blueprint::Ui{16.0};
        piece.files["ui.luau"] = luau;
        piece.hash = caliper_builder::programs::piece_hash(piece);

        caliper_builder::blueprint::Blueprint bp;
        bp.version = caliper_builder::blueprint::kFormatVersion;
        bp.instrument.title = "Lint Check";
        caliper_builder::blueprint::StateVar sv;
        sv.id = "v";
        sv.type = caliper_builder::blueprint::StateType::integer;
        sv.default_value = std::int64_t{0};
        sv.min = 0.0;
        sv.max = 1.0;
        bp.states.push_back(sv);

        caliper_builder::blueprint::Panel panel;
        panel.id = "main";
        panel.primitive = caliper_builder::blueprint::Primitive::ui;
        panel.title = "Main";
        bp.panels.push_back(panel);

        if (with_linked_heatmap) {
            caliper_builder::blueprint::Source raw;
            raw.id = "raw";
            raw.catalog = "live:probe_grid";
            bp.sources.push_back(raw);

            caliper_builder::blueprint::Source sliced;
            sliced.id = "sliced";
            sliced.from = "raw";
            caliper_builder::blueprint::Transform tr;
            tr.op = caliper_builder::blueprint::TransformOp::slice;
            tr.axis = {0};
            caliper_builder::blueprint::Reference ref;
            ref.kind = caliper_builder::blueprint::Reference::Kind::state;
            ref.target = "v";
            tr.references["index"] = std::move(ref);
            sliced.transforms.push_back(std::move(tr));
            bp.sources.push_back(std::move(sliced));

            caliper_builder::blueprint::Panel heat;
            heat.id = "view";
            heat.primitive = caliper_builder::blueprint::Primitive::heatmap;
            heat.title = "View";
            heat.bind["values"] = caliper_builder::blueprint::SlotValue{{"sliced"}};
            bp.panels.push_back(std::move(heat));

            caliper_builder::blueprint::Control ctrl;
            ctrl.id = "v_slider";
            ctrl.kind = caliper_builder::blueprint::ControlKind::slider;
            ctrl.bind = "state:v";
            ctrl.options.min = 0.0;
            ctrl.options.max = 1.0;
            ctrl.options.step = 1.0;
            bp.controls.push_back(std::move(ctrl));
        }

        bp.pieces.push_back(piece);
        caliper_builder::blueprint::Program prog;
        prog.id = "main_ui";
        prog.panel = "main";
        prog.piece = caliper_builder::blueprint::PieceRef{
            piece.name, piece.version, piece.hash, caliper_builder::blueprint::PieceFrom::inline_piece};
        bp.programs.push_back(prog);
        return caliper_builder::blueprint::to_toml(bp);
    };

    // 1. Blueprint with only blueprint.lint_no_continuous_link passes blueprint.check, reveals staged draft,
    //    and returns the warning with its concrete remedy, source citation, and doc section.
    {
        ok(s, "blueprint.new", {{"title", "Static Pair"}, {"staged", true}});
        ok(s, "source.add", {{"id", "grid"}, {"catalog", "live:flat_grid"}});
        ok(s, "panel.create",
           {{"id", "heat"}, {"primitive", "heatmap"}, {"title", "Confusion"}, {"bind", {{"values", "grid"}}}});
        CHECK(s.open_blueprint_staged());

        const json r = ok(s, "blueprint.check", {{"width", 960}, {"height", 600}});
        INFO("no_continuous_link=", r.dump(2));
        CHECK(r["ok"] == true);
        CHECK(r["staged"] == false);
        CHECK(r["revealed"] == true);
        CHECK_FALSE(s.open_blueprint_staged());
        REQUIRE(r["lint"].size() == 1);
        CHECK(r["lint"][0]["code"] == "blueprint.lint_no_continuous_link");
        CHECK(r["lint"][0]["severity"] == "warning");
        const std::string msg = r["lint"][0]["message"].get<std::string>();
        CHECK(msg.find("add a slider or the step transport and link it to a view") != std::string::npos);
        CHECK(msg.find("Shneiderman, IEEE Computer 16(8):57-69, 1983") != std::string::npos);
        CHECK(msg.find("docs/agents/instrument-design.md#continuous-control") != std::string::npos);

        // Multi-size and bad-data probes also keep ok == true and populate severity on check lints.
        const json probed =
            ok(s, "blueprint.check", {{"width", 960}, {"height", 600}, {"check_sizes", true}, {"check_bad_data", true}});
        INFO("probed=", probed.dump(2));
        CHECK(probed["ok"] == true);
        for (const auto& item : probed["lint"]) {
            CHECK((item["severity"] == "warning" || item["severity"] == "error"));
        }
        for (const auto& chk : probed["checks"]) {
            for (const auto& item : chk["lint"]) {
                CHECK((item["severity"] == "warning" || item["severity"] == "error"));
            }
        }
    }

    // 2. Blueprint with only correctness lints still fails with severity == "error".
    {
        const std::string clipped_bp = make_ui_bp("only_clipped", R"luau(
--!strict
return {
    draw = function(_ctx: UiContext): ()
        canvas.begin("c", 200, 120)
        local nx, _ny, drag = canvas.drag("h", 40, 40)
        if drag.changed then state.set("v", math.floor(nx)) end
        canvas.rect_filled(10, 10, 60, 40, theme.accent)
        canvas.text(175, 20, "Clipped label extending past right edge", theme.text)
        canvas.finish()
    end,
}
)luau");
        const json r = ok(s, "blueprint.check", {{"text", clipped_bp}, {"width", 640}, {"height", 480}});
        INFO("only_clipped=", r.dump(2));
        CHECK(r["ok"] == false);
        bool saw_clipped_error = false;
        for (const auto& item : r["lint"]) {
            CHECK(item["severity"] == "error");
            if (item["code"] == "piece.ui_lint_text_clipped") saw_clipped_error = true;
        }
        CHECK(saw_clipped_error);

        const std::string empty_bp = make_ui_bp("only_empty_ui", R"luau(
--!strict
return {
    draw = function(_ctx: UiContext): ()
        local _w, _h = ui.avail_size()
    end,
}
)luau", true);
        const json empty_r = ok(s, "blueprint.check", {{"text", empty_bp}, {"width", 960}, {"height", 600}});
        INFO("only_empty_ui=", empty_r.dump(2));
        CHECK(empty_r["ok"] == false);
        bool saw_empty_panel = false;
        bool saw_empty_render = false;
        for (const auto& item : empty_r["lint"]) {
            CHECK(item["severity"] == "error");
            if (item["code"] == "piece.ui_lint_empty_panel") saw_empty_panel = true;
            if (item["code"] == "blueprint.lint_empty_render") saw_empty_render = true;
        }
        CHECK(saw_empty_panel);
        CHECK(saw_empty_render);
    }

    // 3. Blueprint with both a design warning and a correctness error fails, stays staged, and returns both.
    {
        const std::string both_bp = make_ui_bp("both_warn_and_err", R"luau(
--!strict
return {
    draw = function(_ctx: UiContext): ()
        canvas.begin("c", 200, 120)
        canvas.rect_filled(10, 10, 60, 40, theme.accent)
        canvas.text(175, 20, "Clipped label extending past right edge", theme.text)
        canvas.finish()
    end,
}
)luau");
        ok(s, "blueprint.set_text", {{"text", both_bp}, {"staged", true}});
        CHECK(s.open_blueprint_staged());

        const json r = ok(s, "blueprint.check", {{"width", 640}, {"height", 480}});
        INFO("both=", r.dump(2));
        CHECK(r["ok"] == false);
        CHECK(r["staged"] == true);
        CHECK(r["revealed"] == false);
        bool saw_warning = false;
        bool saw_error = false;
        for (const auto& item : r["lint"]) {
            if (item["code"] == "blueprint.lint_no_continuous_link" && item["severity"] == "warning") {
                saw_warning = true;
            }
            if (item["code"] == "piece.ui_lint_text_clipped" && item["severity"] == "error") {
                saw_error = true;
            }
        }
        CHECK(saw_warning);
        CHECK(saw_error);
    }

    // 4. Every reclassified design lint passes blueprint.check with severity == "warning" and a concrete remedy.
    auto check_single_warning = [&](const char* label, const std::string& bp_toml, const char* expected_code,
                                    const char* expected_remedy, const char* expected_source) {
        CAPTURE(label);
        const json r = ok(s, "blueprint.check", {{"text", bp_toml}, {"width", 1440}, {"height", 900}});
        INFO(label, "=", r.dump(2));
        CHECK(r["ok"] == true);
        REQUIRE(r["lint"].size() == 1);
        CHECK(r["lint"][0]["code"] == expected_code);
        CHECK(r["lint"][0]["severity"] == "warning");
        const std::string msg = r["lint"][0]["message"].get<std::string>();
        CHECK(msg.find(expected_remedy) != std::string::npos);
        CHECK(msg.find(expected_source) != std::string::npos);
    };

    // piece.ui_lint_unreadable_text stays a correctness error for size < 9.0 (including <= 0),
    // while large display text (> 72 px) without clipping or overlap passes with no unreadable-text finding.
    for (double bad_size : {7.0, 0.0}) {
        CAPTURE(bad_size);
        const std::string bp_toml = make_ui_bp("err_tiny_text", R"luau(
--!strict
return {
    draw = function(_ctx: UiContext): ()
        canvas.begin("c", 320, 200)
        local nx, _ny, drag = canvas.drag("h", 40, 40)
        if drag.changed then state.set("v", math.floor(nx)) end
        canvas.rect_filled(12, 12, 80, 50, theme.accent)
        canvas.text(12, 80, "Small", theme.text, { size = )luau" + std::to_string(bad_size) +
                                                                     R"luau( })
        canvas.finish()
    end,
}
)luau");
        ok(s, "blueprint.set_text", {{"text", bp_toml}, {"staged", true}});
        CHECK(s.open_blueprint_staged());
        const json r = ok(s, "blueprint.check", {{"width", 1440}, {"height", 900}});
        INFO("unreadable_text_small=", r.dump(2));
        CHECK(r["ok"] == false);
        CHECK(r["staged"] == true);
        CHECK(r["revealed"] == false);
        bool saw_unreadable = false;
        for (const auto& item : r["lint"]) {
            if (item["code"] == "piece.ui_lint_unreadable_text") {
                saw_unreadable = true;
                CHECK(item["severity"] == "error");
                const std::string msg = item["message"].get<std::string>();
                CHECK(msg.find("below the 9.0 px minimum") != std::string::npos);
                CHECK(msg.find("use theme.small_size, theme.ui_size, or theme.mono_size, or set size to at least 9") !=
                      std::string::npos);
                CHECK(msg.find("ISO 9241-303:2011; docs/agents/instrument-design.md#layout-and-readability") !=
                      std::string::npos);
            }
        }
        CHECK(saw_unreadable);
    }

    {
        const std::string large_bp = make_ui_bp("ok_large_text", R"luau(
--!strict
return {
    draw = function(_ctx: UiContext): ()
        canvas.begin("c", 360, 240)
        local nx, _ny, drag = canvas.drag("h", 40, 40)
        if drag.changed then state.set("v", math.floor(nx)) end
        canvas.rect_filled(12, 12, 80, 50, theme.accent)
        canvas.text(12, 80, "A", theme.text, { size = 80 })
        canvas.finish()
    end,
}
)luau");
        const json r = ok(s, "blueprint.check", {{"text", large_bp}, {"width", 1440}, {"height", 900}});
        INFO("ok_large_text=", r.dump(2));
        CHECK(r["ok"] == true);
        CHECK(r["lint"].empty());
    }

    check_single_warning(
        "stock_chart_stack",
        make_ui_bp("warn_chart_stack", R"luau(
--!strict
return {
    draw = function(_ctx: UiContext): ()
        local xs: { number } = { 0, 1, 2 }
        local ys: { number } = { 0.2, 0.8, 0.5 }
        if plot.begin("Chart A", { height = 180 }) then
            plot.line("A", xs, ys)
            plot.finish()
        end
        if plot.begin("Chart B", { height = 180 }) then
            plot.line("B", xs, ys)
            plot.finish()
        end
        if plot.begin("Chart C", { height = 180 }) then
            plot.line("C", xs, ys)
            plot.finish()
        end
    end,
}
)luau", true),
        "piece.ui_lint_stock_chart_stack",
        "merge series into at most 2 plots or draw custom geometry with canvas or scene",
        "Tufte, The Visual Display of Quantitative Information, 2001; docs/agents/instrument-design.md#dashboard-patterns-to-avoid");

    check_single_warning(
        "button_panel_run_deck",
        make_ui_bp("warn_run_deck", R"luau(
--!strict
return {
    draw = function(_ctx: UiContext): ()
        canvas.begin("c", 220, 120)
        local nx, _ny, drag = canvas.drag("h", 40, 40)
        if drag.changed then state.set("v", math.floor(nx)) end
        canvas.rect_filled(12, 12, 80, 50, theme.accent)
        canvas.finish()
        if ui.button("Pause") then cmd.run("run.pause", { op = "pause" }) end
        if ui.button("Step") then cmd.run("run.pause", { op = "step", count = 1 }) end
        if ui.button("Resume") then cmd.run("run.pause", { op = "resume" }) end
    end,
}
)luau"),
        "piece.ui_lint_button_panel",
        "replace run-mutation buttons with a blueprint transport control or at most 2 run actions",
        "Shneiderman, IEEE Computer 16(8):57-69, 1983; docs/agents/instrument-design.md#dashboard-patterns-to-avoid");

    check_single_warning(
        "button_panel_fader_bank",
        make_ui_bp("warn_fader_bank", R"luau(
--!strict
local a, b, c = 0.2, 0.5, 0.8
return {
    draw = function(_ctx: UiContext): ()
        a = ui.slider("Alpha", a, 0.0, 1.0)
        b = ui.slider("Beta", b, 0.0, 1.0)
        c = ui.slider("Gamma", c, 0.0, 1.0)
    end,
}
)luau", true),
        "piece.ui_lint_button_panel",
        "add a canvas, scene, or plot view or move standalone sliders to [[control]] entries",
        "Shneiderman, IEEE Computer 16(8):57-69, 1983; docs/agents/instrument-design.md#dashboard-patterns-to-avoid");

    check_single_warning(
        "button_panel_grid",
        make_ui_bp("warn_button_grid", R"luau(
--!strict
return {
    draw = function(_ctx: UiContext): ()
        for i = 0, 3 do
            if ui.button("Class " .. tostring(i)) then
                state.set("v", i % 2)
            end
        end
    end,
}
)luau", true),
        "piece.ui_lint_button_panel",
        "add a canvas, scene, or plot view and select items directly on that geometry",
        "Shneiderman, IEEE Computer 16(8):57-69, 1983; docs/agents/instrument-design.md#dashboard-patterns-to-avoid");

    check_single_warning(
        "discrete_filter_table",
        make_ui_bp("warn_filter_table", R"luau(
--!strict
return {
    draw = function(_ctx: UiContext): ()
        if ui.begin_table("tbl", 2) then
            ui.table_setup_column("Class", 90)
            ui.table_setup_column("Count", 90)
            ui.table_headers_row()
            ui.table_next_row()
            ui.table_next_column()
            if ui.selectable("Digit 4", false) then state.set("v", 0) end
            ui.table_next_column()
            ui.text("18")
            ui.end_table()
        end
    end,
}
)luau", true),
        "piece.ui_lint_discrete_filter_table",
        "add a canvas, scene, or plot view or link a slider or canvas.drag control to the selection",
        "Shneiderman, IEEE Computer 16(8):57-69, 1983; docs/agents/instrument-design.md#dashboard-patterns-to-avoid");

    check_single_warning(
        "raw_color",
        make_ui_bp("warn_raw_color", R"luau(
--!strict
return {
    draw = function(_ctx: UiContext): ()
        canvas.begin("c", 220, 120)
        local nx, _ny, drag = canvas.drag("h", 40, 40)
        if drag.changed then state.set("v", math.floor(nx)) end
        canvas.rect_filled(12, 12, 80, 50, theme.rgba(210, 90, 60, 255))
        canvas.finish()
    end,
}
)luau"),
        "piece.ui_lint_raw_color",
        "Use a theme color token, theme.series_color, or theme.colormap instead of a constant color",
        "docs/agents/instrument-design.md#ui-lint-rules");

    check_single_warning(
        "raw_spacing",
        make_ui_bp("warn_raw_spacing", R"luau(
--!strict
return {
    draw = function(_ctx: UiContext): ()
        canvas.begin("c", 220, 120)
        local nx, _ny, drag = canvas.drag("h", 40, 40)
        if drag.changed then state.set("v", math.floor(nx)) end
        canvas.rect_filled(12, 12, 80, 50, theme.accent)
        canvas.finish()
        ui.text("Left")
        ui.same_line(0, 12)
        ui.text("Right")
    end,
}
)luau"),
        "piece.ui_lint_raw_spacing",
        "Use theme.pad, theme.gap, theme.space_1, theme.space_2, theme.space_3, or theme.row_height instead of a pixel spacing constant",
        "docs/agents/instrument-design.md#ui-lint-rules");

    check_single_warning(
        "manual_drag",
        make_ui_bp("warn_manual_drag", R"luau(
--!strict
local dragging = false
return {
    draw = function(_ctx: UiContext): ()
        canvas.begin("c", 220, 120)
        local p = canvas.local_pointer()
        local dx = p.x - 50
        local dy = p.y - 50
        if p.pressed and dx * dx + dy * dy < 100 then dragging = true end
        if dragging and p.down then state.set("v", math.floor(p.x)) end
        if p.released then dragging = false end
        canvas.rect_filled(12, 12, 80, 50, theme.accent)
        canvas.finish()
    end,
}
)luau"),
        "piece.ui_lint_manual_drag",
        "Replace manual pointer capture state with canvas.drag, canvas.brush, or canvas.lasso",
        "docs/agents/instrument-design.md#ui-lint-rules");

    s.set_host(nullptr);
    s.close();
}

TEST_CASE("blueprint.check: detects runtime error, NaN, missing source, clipped text, overlapping text, and blank render") {
    if (!canvas()) return;

    auto make_inline_ui_blueprint = [](const std::string& piece_name, const std::string& luau,
                                       bool bind_live_tensor = false,
                                       const std::string& catalog_id = "live:probe") -> std::string {
        caliper_builder::blueprint::Piece piece;
        piece.name = piece_name;
        piece.version = 1;
        piece.ui = caliper_builder::blueprint::Ui{16.0};
        piece.files["ui.luau"] = luau;
        piece.hash = caliper_builder::programs::piece_hash(piece);

        caliper_builder::blueprint::Blueprint bp;
        bp.version = caliper_builder::blueprint::kFormatVersion;
        bp.instrument.title = "Fault Check";
        caliper_builder::blueprint::StateVar sv;
        sv.id = "v";
        sv.type = caliper_builder::blueprint::StateType::number;
        sv.default_value = 0.0;
        bp.states.push_back(sv);

        if (bind_live_tensor) {
            caliper_builder::blueprint::Source src;
            src.id = "s";
            src.catalog = catalog_id;
            bp.sources.push_back(src);
        }

        caliper_builder::blueprint::Panel panel;
        panel.id = "main";
        panel.primitive = caliper_builder::blueprint::Primitive::ui;
        panel.title = "Main";
        if (bind_live_tensor) {
            panel.bind["vals"] = caliper_builder::blueprint::SlotValue{{"s"}};
        }
        bp.panels.push_back(panel);
        bp.pieces.push_back(piece);

        caliper_builder::blueprint::Program prog;
        prog.id = "main_ui";
        prog.panel = "main";
        prog.piece = caliper_builder::blueprint::PieceRef{
            piece.name, piece.version, piece.hash, caliper_builder::blueprint::PieceFrom::inline_piece};
        bp.programs.push_back(prog);
        return caliper_builder::blueprint::to_toml(bp);
    };

    const std::string ws = fresh_dir("check-faults");
    auto opened = caliper_builder::Session::open(ws);
    REQUIRE_MESSAGE(opened.error.ok(), opened.error.message);
    auto& s = *opened.session;
    auto live = std::make_shared<SyntheticLiveSource>();
    live->set_tensor("live:nan_tensor",
                     make_f32_tensor({4}, {1.0f, std::numeric_limits<float>::quiet_NaN(), 2.0f, 3.0f}));
    s.data_sources().set(caliper_builder::CatalogKind::live, live);
    auto host = std::make_shared<FakeHost>(canvas(), &s);
    s.set_host(host);

    // 1. Luau runtime error -> runtime_errors non-empty.
    {
        const std::string bp = make_inline_ui_blueprint("fault_err", R"luau(
--!strict
return {
    draw = function(_ctx: UiContext): ()
        local inp = canvas.begin("c", 200, 120)
        if inp.active then state.set("v", inp.x) end
        canvas.finish()
        error("boom")
    end,
}
)luau");
        const json r = ok(s, "blueprint.check", {{"text", bp}, {"width", 640}, {"height", 480}});
        CHECK(r["ok"] == false);
        CHECK_FALSE(r["runtime_errors"].empty());
    }

    // 2a. NaN in plot.line -> nan_values non-empty.
    {
        const std::string bp = make_inline_ui_blueprint("fault_nan_plot", R"luau(
--!strict
return {
    draw = function(_ctx: UiContext): ()
        if plot.begin("p", { width = 320, height = 220 }) then
            local x, dragged = plot.drag_line_x(1, 0.5)
            if dragged then state.set("v", x) end
            plot.line("bad", { 0, 1, 2 }, { 1.0, 0 / 0, 2.0 })
            plot.finish()
        end
    end,
}
)luau");
        const json r = ok(s, "blueprint.check", {{"text", bp}, {"width", 640}, {"height", 480}});
        CHECK(r["ok"] == false);
        CHECK_FALSE(r["nan_values"].empty());
    }

    // 2b. NaN in bound tensor source -> nan_values non-empty.
    {
        const std::string bp = make_inline_ui_blueprint("fault_nan_tensor", R"luau(
--!strict
return {
    draw = function(_ctx: UiContext): ()
        local t = sources.tensor("vals")
        local inp = canvas.begin("c", 240, 160)
        if inp.active then state.set("v", inp.x) end
        canvas.rect_filled(10, 10, 40, 40, theme.accent)
        canvas.text(12, 60, t ~= nil and "loaded" or "missing", theme.text, { size = 14 })
        canvas.finish()
    end,
}
)luau", true, "live:nan_tensor");
        const json r = ok(s, "blueprint.check", {{"text", bp}, {"width", 640}, {"height", 480}});
        INFO("2b=", r.dump());
        CHECK(r["ok"] == false);
        CHECK_FALSE(r["nan_values"].empty());
    }

    // 3. Missing / unresolved source -> missing_sources non-empty.
    {
        const std::string bp = make_inline_ui_blueprint("fault_missing_src", R"luau(
--!strict
return {
    draw = function(_ctx: UiContext): ()
        local _ = sources.tensor("does_not_exist")
        local inp = canvas.begin("c", 240, 160)
        if inp.active then state.set("v", inp.x) end
        canvas.rect_filled(10, 10, 40, 40, theme.accent)
        canvas.text(12, 60, "fallback", theme.text, { size = 14 })
        canvas.finish()
    end,
}
)luau");
        const json r = ok(s, "blueprint.check", {{"text", bp}, {"width", 640}, {"height", 480}});
        INFO("3=", r.dump());
        CHECK(r["ok"] == false);
        CHECK_FALSE(r["missing_sources"].empty());
    }

    // 4. Clipped canvas.text extending past right edge -> clipped_text + piece.ui_lint_text_clipped.
    {
        const std::string bp = make_inline_ui_blueprint("fault_clipped", R"luau(
--!strict
return {
    draw = function(_ctx: UiContext): ()
        local inp = canvas.begin("c", 200, 140)
        if inp.active then state.set("v", inp.x) end
        canvas.rect(0, 0, 200, 140, theme.rule, 1.0)
        canvas.text(165, 40, "VeryLongClippedLabel", theme.text, { size = 16 })
        canvas.finish()
    end,
}
)luau");
        const json r = ok(s, "blueprint.check", {{"text", bp}, {"width", 640}, {"height", 480}});
        INFO("4=", r.dump());
        CHECK(r["ok"] == false);
        CHECK_FALSE(r["clipped_text"].empty());
        bool found_code = false;
        for (const auto& l : r["lint"])
            if (l.value("code", "") == "piece.ui_lint_text_clipped") found_code = true;
        CHECK(found_code);
    }

    // 5. Overlapping canvas.text at same (x, y) -> overlapping_text + piece.ui_lint_text_overlap.
    {
        const std::string bp = make_inline_ui_blueprint("fault_overlap", R"luau(
--!strict
return {
    draw = function(_ctx: UiContext): ()
        local inp = canvas.begin("c", 300, 160)
        if inp.active then state.set("v", inp.x) end
        canvas.rect(0, 0, 300, 160, theme.rule, 1.0)
        canvas.text(40, 40, "AlphaLabel", theme.text, { size = 16 })
        canvas.text(42, 41, "BetaLabel", theme.accent, { size = 16 })
        canvas.finish()
    end,
}
)luau");
        const json r = ok(s, "blueprint.check", {{"text", bp}, {"width", 640}, {"height", 480}});
        INFO("5=", r.dump());
        CHECK(r["ok"] == false);
        CHECK_FALSE(r["overlapping_text"].empty());
        bool found_code = false;
        for (const auto& l : r["lint"])
            if (l.value("code", "") == "piece.ui_lint_text_overlap") found_code = true;
        CHECK(found_code);
    }

    // 6. Blank empty panel -> blueprint.lint_empty_render.
    {
        const std::string bp = make_inline_ui_blueprint("fault_blank", R"luau(
--!strict
return {
    draw = function(_ctx: UiContext): ()
    end,
}
)luau");
        const json r = ok(s, "blueprint.check", {{"text", bp}, {"width", 640}, {"height", 480}});
        CHECK(r["ok"] == false);
        bool found_code = false;
        for (const auto& l : r["lint"])
            if (l.value("code", "") == "blueprint.lint_empty_render") found_code = true;
        CHECK(found_code);
    }

    // 7. Two plot.draw_text labels completely outside plot viewport must not report overlap or clip faults.
    {
        const std::string bp = make_inline_ui_blueprint("off_viewport_plot_text", R"luau(
--!strict
return {
    draw = function(_ctx: UiContext): ()
        if plot.begin("p", { width = 320, height = 220 }) then
            local x, dragged = plot.drag_line_x(1, 0.5)
            if dragged then state.set("v", x) end
            plot.line("curve", { 0, 1, 2 }, { 0.2, 0.8, 0.5 })
            plot.draw_text(-500, -500, "OffAlpha", theme.text)
            plot.draw_text(-500, -500, "OffBeta", theme.accent)
            plot.finish()
        end
    end,
}
)luau");
        const json r = ok(s, "blueprint.check", {{"text", bp}, {"width", 640}, {"height", 480}});
        INFO("7=", r.dump());
        CHECK(r["ok"] == true);
        CHECK(r["clipped_text"].empty());
        CHECK(r["overlapping_text"].empty());
        CHECK(r["lint"].empty());
    }

    // 8. Unprimed live:eval.* on a non-UI panel normalizes to live:eval.* in empty_sources rather than failing.
    {
        caliper_builder::blueprint::Piece ctrl_piece;
        ctrl_piece.name = "eval_ctrl_view";
        ctrl_piece.version = 1;
        ctrl_piece.ui = caliper_builder::blueprint::Ui{16.0};
        ctrl_piece.files["ui.luau"] = R"luau(
--!strict
return {
    draw = function(_ctx: UiContext): ()
        local cur = state.get("v")
        local _ = canvas.begin("c", 240, 140)
        local lp = canvas.local_pointer()
        if lp.active then state.set("v", lp.x) end
        canvas.rect_filled(8, 8, 40, 40, theme.accent)
        canvas.text(12, 64, tostring(cur), theme.text, { size = 14 })
        canvas.finish()
    end,
}
)luau";
        ctrl_piece.hash = caliper_builder::programs::piece_hash(ctrl_piece);

        caliper_builder::blueprint::Blueprint bp;
        bp.version = caliper_builder::blueprint::kFormatVersion;
        bp.instrument.title = "Unprimed Eval Heatmap";
        caliper_builder::blueprint::StateVar sv;
        sv.id = "v";
        sv.type = caliper_builder::blueprint::StateType::number;
        sv.default_value = 0.0;
        bp.states.push_back(sv);

        caliper_builder::blueprint::Source src;
        src.id = "eval_grid";
        src.catalog = "live:eval.grid";
        bp.sources.push_back(src);

        caliper_builder::blueprint::Panel panel;
        panel.id = "eval_heat";
        panel.primitive = caliper_builder::blueprint::Primitive::heatmap;
        panel.title = "Eval Grid";
        panel.bind["values"] = caliper_builder::blueprint::SlotValue{{"eval_grid"}};
        bp.panels.push_back(panel);

        caliper_builder::blueprint::Panel ctrl_panel;
        ctrl_panel.id = "ctrl";
        ctrl_panel.primitive = caliper_builder::blueprint::Primitive::ui;
        ctrl_panel.title = "Control";
        bp.panels.push_back(ctrl_panel);
        bp.pieces.push_back(ctrl_piece);

        caliper_builder::blueprint::Program prog;
        prog.id = "ctrl_ui";
        prog.panel = "ctrl";
        prog.piece = caliper_builder::blueprint::PieceRef{
            ctrl_piece.name, ctrl_piece.version, ctrl_piece.hash, caliper_builder::blueprint::PieceFrom::inline_piece};
        bp.programs.push_back(prog);

        const std::string text = caliper_builder::blueprint::to_toml(bp);

        const json r = ok(s, "blueprint.check", {{"text", text}, {"width", 960}, {"height", 540}});
        INFO("8=", r.dump());
        CHECK(r["ok"] == true);
        CHECK(r["missing_sources"].empty());
        REQUIRE(r["empty_sources"].size() == 1);
        CHECK(r["empty_sources"][0].get<std::string>().find("live:eval.grid") != std::string::npos);

        // Also verify slot-name pd.error.where without "live:eval." normalizes to "live:eval.grid".
        caliper_builder::PanelData pd;
        pd.panel = "eval_heat";
        pd.primitive = caliper_builder::blueprint::Primitive::heatmap;
        pd.error = caliper_builder::Error("resolve.unavailable", "Live source live:eval.grid is not populated.", "values");
        caliper_builder::PanelData ctrl_pd;
        ctrl_pd.panel = "ctrl";
        ctrl_pd.primitive = caliper_builder::blueprint::Primitive::ui;
        OffscreenPanelRenderer direct(canvas());
        const BlueprintCheckResult direct_res = direct.check_blueprint(bp, {pd, ctrl_pd}, 960, 540);
        REQUIRE_MESSAGE(direct_res.ok(), direct_res.error);
        CHECK(direct_res.missing_sources.empty());
        REQUIRE(direct_res.empty_sources.size() == 1);
        CHECK(direct_res.empty_sources[0] == "eval_heat: live:eval.grid");

        // Both the ordinary panel and the UI piece wait for the same required source.
        live->pending_source = "live:weights";
        bp.sources.front().catalog = live->pending_source;
        bp.panels.back().bind["weights"].bindings = {src.id};
        REQUIRE(ok(s, "blueprint.new", {{"title", "Waiting for Weights"}}).contains("text"));
        REQUIRE(ok(s, "blueprint.set_text", {{"text", caliper_builder::blueprint::to_toml(bp)}, {"staged", true}})
                    .contains("diff"));
        const json args = {{"width", 960}, {"height", 540}, {"reveal", true}};
        const json loading = ok(s, "blueprint.check", args);
        CHECK(loading["ok"] == false);
        CHECK(loading["revealed"] == false);
        CHECK(loading["staged"] == true);
        CHECK(loading["runtime_errors"].empty());
        CHECK_FALSE(loading["missing_sources"].empty());
        REQUIRE(loading["panels"].size() == 2);
        for (const auto& p : loading["panels"]) {
            CHECK(p["loading"] == true);
            CHECK(p["empty_state"] == false);
            CHECK(p["partial_frame"] == false);
        }

        live->set_tensor(live->pending_source, make_f32_tensor({2, 2}, {0.1f, 0.4f, 0.7f, 1.0f}));
        const json ready = ok(s, "blueprint.check", args);
        CHECK(ready["ok"] == true);
        CHECK(ready["revealed"] == true);
        CHECK(ready["staged"] == false);
        CHECK(ready["missing_sources"].empty());
        for (const auto& p : ready["panels"]) CHECK(p["loading"] == false);
    }

    // 9. SessionPanelSource resolves displayed_blueprint while a staged set_text is pending.
    {
        REQUIRE(ok(s, "blueprint.new", {{"title", "Source V1"}}).contains("text"));
        REQUIRE(ok(s, "source.add", {{"id", "q1"}, {"sql", "SELECT 11 AS x"}}).contains("diff"));
        REQUIRE(ok(s, "panel.create", {{"id", "tbl"}, {"primitive", "table"}, {"bind", {{"rows", "q1"}}}})
                    .contains("diff"));
        std::string v2 = s.open_blueprint()->text;
        const auto pos = v2.find("SELECT 11 AS x");
        REQUIRE(pos != std::string::npos);
        v2.replace(pos, std::string("SELECT 11 AS x").size(), "SELECT 77 AS x");
        REQUIRE(ok(s, "blueprint.set_text", {{"text", v2}, {"staged", true}}).contains("diff"));
        REQUIRE(s.open_blueprint_staged());
        REQUIRE(s.displayed_open_blueprint().has_value());

        SessionPanelSource source(s);
        const caliper_builder::PanelData shown = source.resolve(s.displayed_open_blueprint()->blueprint, "tbl");
        REQUIRE_MESSAGE(shown.error.ok(), shown.error.message);
        REQUIRE(shown.slots.size() == 1);
        CHECK(shown.slots[0].values == json{{11}});

        const caliper_builder::PanelData draft = s.resolve("tbl");
        REQUIRE_MESSAGE(draft.error.ok(), draft.error.message);
        REQUIRE(draft.slots.size() == 1);
        CHECK(draft.slots[0].values == json{{77}});
    }

    // 10. Baked static numeric table (> 128 literals) -> blueprint.check fails with piece.ui_lint_baked_data.
    {
        std::string arr;
        for (int i = 0; i < 200; ++i) {
            if (i > 0) arr += ", ";
            arr += std::to_string(i) + ".25";
        }
        const std::string bp = make_inline_ui_blueprint("fault_baked_data",
            "--!strict\n"
            "local BAKED: { number } = { " + arr + " }\n"
            "return {\n"
            "    draw = function(_ctx: UiContext): ()\n"
            "        local inp = canvas.begin(\"c\", 240, 140)\n"
            "        if inp.dragging then state.set(\"v\", inp.x) end\n"
            "        canvas.rect_filled(10, 10, 60, 40, theme.accent)\n"
            "        canvas.text(12, 64, tostring(#BAKED), theme.text, { size = 14 })\n"
            "        canvas.finish()\n"
            "    end,\n"
            "}\n");
        const json r = ok(s, "blueprint.check", {{"text", bp}, {"width", 640}, {"height", 480}});
        INFO("10=", r.dump());
        CHECK(r["ok"] == false);
        REQUIRE(r["lint"].size() == 1);
        CHECK(r["lint"][0].value("code", "") == "piece.ui_lint_baked_data");
        CHECK(r["lint"][0].value("severity", "") == "error");
    }

    s.set_host(nullptr);
    s.close();
}

TEST_CASE("blueprint.check: an empty keyed reply source keeps its true view name, a trailing dot included") {
    if (!canvas()) return;
    // eval.reply.<key> takes the view name grammar of caliper.show, which allows a key that ends with a dot.
    for (const std::string catalog : {std::string("live:eval.reply.scan"), std::string("live:eval.reply.scan.")}) {
        INFO(catalog);
        caliper_builder::blueprint::Blueprint bp;
        bp.version = caliper_builder::blueprint::kFormatVersion;
        bp.instrument.title = "Keyed Reply";
        caliper_builder::blueprint::Source src;
        src.id = "reply";
        src.catalog = catalog;
        bp.sources.push_back(src);
        caliper_builder::blueprint::Panel panel;
        panel.id = "scores";
        panel.primitive = caliper_builder::blueprint::Primitive::heatmap;
        panel.title = "Scores";
        panel.bind["values"] = caliper_builder::blueprint::SlotValue{{"reply"}};
        bp.panels.push_back(panel);
        OffscreenPanelRenderer direct(canvas());
        // The resolver names the source in the place of the error or only in its message.
        for (const std::string where : {catalog, std::string()}) {
            INFO("where " << where);
            caliper_builder::PanelData pd;
            pd.panel = "scores";
            pd.primitive = caliper_builder::blueprint::Primitive::heatmap;
            pd.error = caliper_builder::Error("resolve.unavailable", "Live source " + catalog + " is not populated.", where);
            const BlueprintCheckResult res = direct.check_blueprint(bp, {pd}, 960, 540);
            REQUIRE_MESSAGE(res.ok(), res.error);
            CHECK(res.missing_sources.empty());
            REQUIRE(res.empty_sources.size() == 1);
            CHECK(res.empty_sources[0] == "scores: " + catalog);
        }
    }
}

TEST_CASE("blueprint.check reports peak heap, heap growth, guard_usage, and slow-frame lint") {
    if (!canvas()) return;

    auto make_ui_bp = [](const std::string& piece_name, const std::string& luau, double frame_ms = 16.0) -> std::string {
        caliper_builder::blueprint::Piece piece;
        piece.name = piece_name;
        piece.version = 1;
        piece.ui = caliper_builder::blueprint::Ui{frame_ms};
        piece.files["ui.luau"] = luau;
        piece.hash = caliper_builder::programs::piece_hash(piece);

        caliper_builder::blueprint::Blueprint bp;
        bp.version = caliper_builder::blueprint::kFormatVersion;
        bp.instrument.title = "Guard Telemetry";
        caliper_builder::blueprint::StateVar sv;
        sv.id = "v";
        sv.type = caliper_builder::blueprint::StateType::number;
        sv.default_value = 0.0;
        bp.states.push_back(sv);

        caliper_builder::blueprint::Panel panel;
        panel.id = "main";
        panel.primitive = caliper_builder::blueprint::Primitive::ui;
        panel.title = "Main";
        bp.panels.push_back(panel);
        bp.pieces.push_back(piece);

        caliper_builder::blueprint::Program prog;
        prog.id = "main_ui";
        prog.panel = "main";
        prog.piece = caliper_builder::blueprint::PieceRef{
            piece.name, piece.version, piece.hash, caliper_builder::blueprint::PieceFrom::inline_piece};
        bp.programs.push_back(prog);
        return caliper_builder::blueprint::to_toml(bp);
    };

    const std::string ws = fresh_dir("check-telemetry");
    auto opened = caliper_builder::Session::open(ws);
    REQUIRE_MESSAGE(opened.error.ok(), opened.error.message);
    auto& s = *opened.session;
    auto host = std::make_shared<FakeHost>(canvas(), &s);
    s.set_host(host);

    // 1. Clean UI piece: peak_heap_bytes > 0, flat post-GC heap growth, full guard_usage populated.
    {
        const std::string bp = make_ui_bp("clean_telemetry", R"luau(
--!strict
local xs: { number } = { 0, 1, 2, 3 }
local ys: { number } = { 0.2, 0.8, 0.4, 0.9 }
return {
    draw = function(_ctx: UiContext): ()
        local inp = canvas.begin("c", 260, 110)
        if inp.dragging then state.set("v", inp.x) end
        canvas.rect_filled(4, 4, 252, 102, theme.plate)
        canvas.text(12, 16, "Telemetry OK", theme.text, { size = 14 })
        canvas.finish()
        if plot.begin("p", { width = 260, height = 140 }) then
            local x, dragged = plot.drag_line_x(1, 0.5)
            if dragged then state.set("v", x) end
            plot.line("sig", xs, ys)
            plot.finish()
        end
    end,
}
)luau");
        const json r = ok(s, "blueprint.check", {{"text", bp}, {"width", 640}, {"height", 480}});
        INFO("clean_telemetry=", r.dump());
        CHECK(r["ok"] == true);
        CHECK(r["peak_heap_bytes"].get<std::uint64_t>() > 0);
        CHECK(r["heap_growth_bytes"].get<std::int64_t>() <= 4096);
        REQUIRE(r["panels"].size() == 1);
        const json& p = r["panels"][0];
        CHECK(p["peak_heap_bytes"] == r["peak_heap_bytes"]);
        CHECK(p["heap_growth_bytes"] == r["heap_growth_bytes"]);
        const json& gu = p["guard_usage"];
        REQUIRE(gu.is_object());
        for (const char* key : {"memory_bytes", "frame_host_bytes", "source_bytes", "scene_views", "tensor_values",
                                "table_rows", "resource_elements", "commands", "cmd_array_values", "cmd_buffer_bytes"}) {
            CAPTURE(key);
            REQUIRE(gu.contains(key));
            CHECK(gu[key]["limit"].get<std::uint64_t>() > 0);
            CHECK(gu[key]["ratio"].get<double>() >= 0.0);
            CHECK(gu[key]["ratio"].get<double>() <= 1.0);
        }
        CHECK(gu["source_bytes"]["used"].get<std::uint64_t>() > 0);
        CHECK(gu["memory_bytes"]["used"].get<std::uint64_t>() == r["peak_heap_bytes"].get<std::uint64_t>());
    }

    // 1b. A piece whose draw data clearly exceeds its Luau heap reports it under frame_host_bytes.
    {
        const std::string bp = make_ui_bp("draw_heavy_telemetry", R"luau(
--!strict
return {
    draw = function(_ctx: UiContext): ()
        canvas.begin("c", 600, 400)
        for i = 0, 19999 do
            canvas.rect_filled((i % 200) * 3, (i // 200) * 3, 2, 2, theme.accent)
        end
        canvas.finish()
    end,
}
)luau");
        const json r = ok(s, "blueprint.check", {{"text", bp}, {"width", 640}, {"height", 480}});
        INFO("draw_heavy_telemetry=", r.dump());
        REQUIRE(r["panels"].size() == 1);
        const json& gu = r["panels"][0]["guard_usage"];
        REQUIRE(gu.contains("frame_host_bytes"));
        CHECK(gu["frame_host_bytes"]["used"].get<std::uint64_t>() > r["peak_heap_bytes"].get<std::uint64_t>());
        CHECK(gu["frame_host_bytes"]["used"].get<std::uint64_t>() <= gu["frame_host_bytes"]["limit"].get<std::uint64_t>());
    }

    // 2. Intentionally leaking piece reports positive post-GC heap_growth_bytes.
    {
        const std::string bp = make_ui_bp("leaky_telemetry", R"luau(
--!strict
local leak: { { number } } = {}
return {
    draw = function(_ctx: UiContext): ()
        table.insert(leak, table.create(2048, 1.0))
        local inp = canvas.begin("c", 220, 120)
        if inp.active then state.set("v", inp.x) end
        canvas.rect_filled(8, 8, 80, 40, theme.accent)
        canvas.text(12, 60, tostring(#leak), theme.text, { size = 14 })
        canvas.finish()
    end,
}
)luau");
        const json r = ok(s, "blueprint.check", {{"text", bp}, {"width", 640}, {"height", 480}});
        INFO("leaky_telemetry=", r.dump());
        CHECK(r["peak_heap_bytes"].get<std::uint64_t>() > 0);
        CHECK(r["heap_growth_bytes"].get<std::int64_t>() > 16384);
        CHECK(r["panels"][0]["heap_growth_bytes"].get<std::int64_t>() > 16384);
        CHECK(r["ok"] == false);
        CHECK(r["lint"].dump().find("piece.ui_lint_heap_growth") != std::string::npos);
    }

    // A leak that begins after input must also fail the replay check.
    {
        const auto bp = make_ui_bp("replay_leak", R"luau(
local leak = {}
local started = false
return {draw=function(ctx: UiContext)
    local p = canvas.begin("c",ctx.width,ctx.height)
    if p.pressed then started = true end
    if started then table.insert(leak,table.create(256,1)) end
    if p.dragging then state.set("v",p.x) end
    canvas.rect_filled(8,8,80,40,theme.accent)
    canvas.text(12,60,tostring(#leak),theme.text)
    canvas.finish()
end}
)luau");
        const auto initial = ok(s, "blueprint.check", {{"text", bp}});
        CHECK(initial["lint"].dump().find("piece.ui_lint_heap_growth") == std::string::npos);
        // The public replay limit is 32 frames per step. Three waits span the
        // four heap checkpoints defined by kLintHeapSampleFrames and kLintHeapSamples.
        const json gestures = json::array({
            {{"op", "click"}, {"panel", "main"}, {"fx", 0.5}, {"fy", 0.5}},
            {{"op", "wait"}, {"frames", 32}},
            {{"op", "wait"}, {"frames", 32}},
            {{"op", "wait"}, {"frames", 32}},
        });
        const auto replay = ok(s, "blueprint.check", {{"text", bp}, {"gestures", gestures}});
        CHECK(replay["ok"] == false);
        CHECK(replay["lint"].dump().find("piece.ui_lint_heap_growth") != std::string::npos);
        // The public heap-growth allowance defines the diagnostic threshold.
        CHECK(replay["heap_growth_bytes"].get<std::int64_t>() >
              static_cast<std::int64_t>(caliper_ui::limits::kLintHeapDriftBytes));
    }

    // 3. Slow frame above declared quality budget emits piece.ui_lint_slow_frame warning (ok stays true and reveals).
    {
        ScopedUiClock clock(10);
        const std::string bp = make_ui_bp("slow_quality_lint", R"luau(
--!strict
return {
    draw = function(_ctx: UiContext): ()
        local acc = 3.5
        local inp = canvas.begin("c", 240, 120)
        if inp.active then state.set("v", inp.x) end
        canvas.rect_filled(8, 8, 80, 40, theme.accent)
        canvas.text(12, 60, string.format("%.2f", acc), theme.text, { size = 14 })
        canvas.finish()
    end,
}
)luau", 0.0014);
        const json r = ok(s, "blueprint.check", {{"text", bp}, {"width", 640}, {"height", 480}});
        INFO("slow_quality_lint=", r.dump());
        CHECK(r["ok"] == true);
        CHECK(r["runtime_errors"].empty());
        bool found_slow_lint = false;
        for (const auto& l : r["lint"]) {
            if (l.value("code", "") == "piece.ui_lint_slow_frame") {
                found_slow_lint = true;
                CHECK(l.value("severity", "") == "warning");
                const std::string msg = l.value("message", "");
                CHECK(msg.find("exceeding its 0.0014 ms") != std::string::npos);
                CHECK(msg.find("settle") != std::string::npos);
                CHECK(msg.find("draw less in a frame or move the work into a program") != std::string::npos);
            }
        }
        CHECK(found_slow_lint);

        // A staged blueprint with only a slow-frame warning passes and reveals.
        const std::string staged_slow_bp = make_ui_bp("slow_only_reveal", R"luau(
--!strict
return {
    draw = function(_ctx: UiContext): ()
        canvas.begin("c", 240, 120)
        local nx, _ny, drag = canvas.drag("h", 40, 40)
        if drag.changed then state.set("v", math.floor(nx)) end
        canvas.rect_filled(8, 8, 80, 40, theme.accent)
        canvas.text(12, 60, "Slow", theme.text, { size = 14 })
        canvas.finish()
    end,
}
)luau", 4.0);
        ok(s, "blueprint.new", {{"title", "Slow Only"}, {"staged", true}});
        ok(s, "blueprint.set_text", {{"text", staged_slow_bp}, {"staged", true}});
        CHECK(s.open_blueprint_staged());
        const json rs = ok(s, "blueprint.check", {{"width", 640}, {"height", 480}});
        INFO("slow_only_reveal=", rs.dump());
        CHECK(rs["ok"] == true);
        CHECK(rs["staged"] == false);
        CHECK(rs["revealed"] == true);
        CHECK(rs["runtime_errors"].empty());
        REQUIRE(rs["lint"].size() == 1);
        CHECK(rs["lint"][0]["code"] == "piece.ui_lint_slow_frame");
        CHECK(rs["lint"][0]["severity"] == "warning");
        const std::string slow_msg = rs["lint"][0]["message"].get<std::string>();
        CHECK(slow_msg.find(" ms, exceeding its 4.0 ms") != std::string::npos);
        CHECK(slow_msg.find("draw less in a frame or move the work into a program") != std::string::npos);
    }

    // 4. Host draw time far above the quality budget is a lint finding, never a refusal.
    {
        ScopedUiClock clock(60);
        const std::string bp = make_ui_bp("host_slow", R"luau(
return {draw = function(_ctx: UiContext) ui.text("Frame") end}
)luau");
        const json r = ok(s, "blueprint.check", {{"text", bp}, {"width", 640}, {"height", 480}});
        INFO("host_slow=", r.dump());
        CHECK(r["ok"] == true);
        CHECK(r["runtime_errors"].empty());
        bool found_slow_lint = false;
        for (const auto& l : r["lint"]) {
            if (l.value("code", "") == "piece.ui_lint_slow_frame") found_slow_lint = true;
        }
        CHECK(found_slow_lint);
    }

    struct PhasedUiClock {
        caliper_ui::UiClock::Now previous = caliper_ui::UiClock::override_now();
        std::chrono::steady_clock::time_point time{};
        std::size_t calls = 0;
        std::size_t switch_at = std::numeric_limits<std::size_t>::max();
        int first_tick_ms = 0;
        int second_tick_ms = 0;

        PhasedUiClock(int first_ms, int second_ms, std::size_t switch_call)
            : switch_at(switch_call), first_tick_ms(first_ms), second_tick_ms(second_ms) {
            caliper_ui::UiClock::override_now() = [this] {
                const auto current = time;
                const int step = (calls < switch_at) ? first_tick_ms : second_tick_ms;
                ++calls;
                time += std::chrono::milliseconds(step);
                return current;
            };
        }
        ~PhasedUiClock() { caliper_ui::UiClock::override_now() = std::move(previous); }
    };

    // 5. Slow host timing in warmup leaves the replay baseline alone. A slow gesture frame warns.
    {
        const std::string bp = make_ui_bp("replay_slow_host_draw", R"luau(
--!strict
return {
    draw = function(_ctx: UiContext): ()
        canvas.begin("c", 240, 120)
        local nx, _ny, drag = canvas.drag("h", 40, 40)
        if drag.changed then state.set("v", math.floor(nx)) end
        canvas.rect_filled(8, 8, 80, 40, theme.accent)
        canvas.text(12, 60, "Replay", theme.text, { size = 14 })
        canvas.finish()
    end,
}
)luau", 16.0);
        const auto frame_number = [&] {
            int frame = 0;
            canvas()->with_context([&] { frame = ImGui::GetFrameCount(); });
            return frame;
        };
        const int before_settle = frame_number();
        {
            ScopedUiClock clock(1);
            const json settle_only = ok(s, "blueprint.check", {{"text", bp}, {"width", 640}, {"height", 480}});
            REQUIRE(settle_only["ok"] == true);
            REQUIRE(settle_only["runtime_errors"].empty());
            REQUIRE(settle_only["lint"].empty());
        }
        const int settle_frames = frame_number() - before_settle;
        REQUIRE(settle_frames > 0);
        const json gestures = json::array({{{"op", "wait"}, {"frames", 2}}});
        for (const bool warm_up : {true, false}) {
            CAPTURE(warm_up);
            ok(s, "blueprint.new", {{"title", "Slow Replay"}, {"staged", true}});
            ok(s, "blueprint.set_text", {{"text", bp}, {"staged", true}});
            CHECK(s.open_blueprint_staged());
            // Use the second neutral frame or the first gesture frame. A later frame is fast in both cases.
            const int slow_frame = frame_number() + settle_frames + (warm_up ? 2 : 4);
            ScopedUiClock clock(1);
            const auto tick = caliper_ui::UiClock::override_now();
            bool sampled_slow_frame = false;
            caliper_ui::UiClock::override_now() = [&clock, &frame_number, &sampled_slow_frame, tick, slow_frame] {
                clock.tick = std::chrono::milliseconds(frame_number() == slow_frame ? 50 : 1);
                sampled_slow_frame |= clock.tick.count() == 50;
                return tick();
            };
            const json r = ok(s, "blueprint.check", {{"width", 640}, {"height", 480}, {"gestures", gestures}});
            CHECK(sampled_slow_frame);
            CHECK(r["ok"] == true);
            CHECK(r["staged"] == false);
            CHECK(r["revealed"] == true);
            REQUIRE(r["replay"].size() == 1);
            CHECK(r["runtime_errors"].empty());
            REQUIRE(r["panels"].size() == 1);
            CHECK(r["panels"][0]["runtime_error"] == "");
            const double frame_ms = r["panels"][0]["frame_ms"].get<double>();
            if (warm_up) {
                CHECK(frame_ms <= 16.0);
                CHECK(r["lint"].empty());
            } else {
                CHECK(frame_ms >= 150.0);
                REQUIRE(r["lint"].size() == 1);
                CHECK(r["lint"][0]["code"] == "piece.ui_lint_slow_frame");
                CHECK(r["lint"][0]["severity"] == "warning");
                const std::string message = r["lint"][0]["message"].get<std::string>();
                CHECK(message.find("replay") != std::string::npos);
                CHECK(message.find(json(frame_ms).dump() + " ms") != std::string::npos);
            }
        }
    }

    // 6. Slower replay sample replaces settle slow-frame warning and names the replay phase.
    {
        const std::string bp = make_ui_bp("replay_slower_than_settle", R"luau(
--!strict
return {
    draw = function(_ctx: UiContext): ()
        canvas.begin("c", 240, 120)
        local nx, _ny, drag = canvas.drag("h", 40, 40)
        if drag.changed then state.set("v", math.floor(nx)) end
        canvas.rect_filled(8, 8, 80, 40, theme.accent)
        canvas.text(12, 60, "Slower Replay", theme.text, { size = 14 })
        canvas.finish()
    end,
}
)luau", 4.0);
        std::size_t settle_calls = 0;
        double settle_frame_ms = 0.0;
        {
            PhasedUiClock probe(5, 5, std::numeric_limits<std::size_t>::max());
            const json settle_only = ok(s, "blueprint.check", {{"text", bp}, {"width", 640}, {"height", 480}});
            REQUIRE(settle_only["ok"] == true);
            REQUIRE(settle_only["panels"].size() == 1);
            settle_frame_ms = settle_only["panels"][0]["frame_ms"].get<double>();
            REQUIRE(settle_frame_ms > 4.0);
            REQUIRE(settle_frame_ms < 30.0);
            REQUIRE(settle_only["lint"].size() == 1);
            CHECK(settle_only["lint"][0]["message"].get<std::string>().find("settle") != std::string::npos);
            settle_calls = probe.calls;
            REQUIRE(settle_calls > 0);
        }
        PhasedUiClock clock(5, 15, settle_calls);
        const json gestures = json::array({{{"op", "wait"}, {"frames", 2}}});
        const json r = ok(s, "blueprint.check", {{"text", bp}, {"width", 640}, {"height", 480}, {"gestures", gestures}});
        INFO("replay_slower_than_settle=", r.dump());
        CHECK(r["ok"] == true);
        CHECK(r["runtime_errors"].empty());
        REQUIRE(r["panels"].size() == 1);
        const double worst_frame_ms = r["panels"][0]["frame_ms"].get<double>();
        CHECK(worst_frame_ms > settle_frame_ms);
        CHECK(worst_frame_ms >= 40.0);
        bool found_replay_slow = false;
        for (const auto& l : r["lint"]) {
            if (l.value("code", "") == "piece.ui_lint_slow_frame") {
                found_replay_slow = true;
                CHECK(l.value("severity", "") == "warning");
                const std::string msg = l.value("message", "");
                CHECK(msg.find("replay") != std::string::npos);
                CHECK(msg.find("4.0 ms") != std::string::npos);
                CHECK(msg.find(json(worst_frame_ms).dump() + " ms") != std::string::npos);
            }
        }
        CHECK(found_replay_slow);
    }

    s.set_host(nullptr);
    s.close();
}

TEST_CASE("blueprint.check: 256x256 heatmap and ui.image draw on Metal GPU with zero refusal") {
    if (!canvas()) return;

    caliper_builder::blueprint::Piece piece;
    piece.name = "map_256_gpu";
    piece.version = 1;
    piece.ui = caliper_builder::blueprint::Ui{16.0};
    piece.files["ui.luau"] = R"luau(
--!strict
return {
    draw = function(_ctx: UiContext): ()
        local t = sources.tensor("map256")
        if t == nil then
            ui.text("missing")
            return
        end
        if plot.begin("h256", { width = 260, height = 260 }) then
            local x, dragged = plot.drag_line_x(1, 0.5)
            if dragged then state.set("v", x) end
            plot.heatmap("map", t, { colormap = "viridis", scale_min = 0.0, scale_max = 1.0 })
            plot.finish()
        end
        ui.same_line()
        ui.image("img256", t, { width = 256, height = 256, colormap = "magma", min = 0.0, max = 1.0 })
    end,
}
)luau";
    piece.hash = caliper_builder::programs::piece_hash(piece);

    caliper_builder::blueprint::Blueprint bp;
    bp.version = caliper_builder::blueprint::kFormatVersion;
    bp.instrument.title = "Map 256x256 GPU";
    caliper_builder::blueprint::StateVar sv;
    sv.id = "v";
    sv.type = caliper_builder::blueprint::StateType::number;
    sv.default_value = 0.5;
    bp.states.push_back(sv);

    caliper_builder::blueprint::Source src;
    src.id = "map256_src";
    src.catalog = "live:map256";
    bp.sources.push_back(src);

    caliper_builder::blueprint::Panel panel;
    panel.id = "main";
    panel.primitive = caliper_builder::blueprint::Primitive::ui;
    panel.title = "Map 256x256";
    panel.bind["map256"] = caliper_builder::blueprint::SlotValue{{"map256_src"}};
    bp.panels.push_back(panel);
    bp.pieces.push_back(piece);

    caliper_builder::blueprint::Program prog;
    prog.id = "main_ui";
    prog.panel = "main";
    prog.piece = caliper_builder::blueprint::PieceRef{
        piece.name, piece.version, piece.hash, caliper_builder::blueprint::PieceFrom::inline_piece};
    bp.programs.push_back(prog);

    const std::string ws = fresh_dir("check-map256");
    auto opened = caliper_builder::Session::open(ws);
    REQUIRE_MESSAGE(opened.error.ok(), opened.error.message);
    auto& s = *opened.session;

    std::vector<float> vals(256u * 256u);
    for (int y = 0; y < 256; ++y) {
        for (int x = 0; x < 256; ++x) {
            vals[static_cast<std::size_t>(y) * 256u + static_cast<std::size_t>(x)] =
                static_cast<float>(x + y) / 510.0f;
        }
    }
    auto live = std::make_shared<SyntheticLiveSource>();
    live->set_tensor("live:map256", make_f32_tensor({256, 256}, vals));
    s.data_sources().set(caliper_builder::CatalogKind::live, live);
    auto host = std::make_shared<FakeHost>(canvas(), &s);
    s.set_host(host);

    const json r = ok(s, "blueprint.check", {{"text", caliper_builder::blueprint::to_toml(bp)}, {"width", 720}, {"height", 420}});
    INFO("map256_gpu=", r.dump());
    CHECK(r["runtime_errors"].empty());
    CHECK(r["ok"] == true);
    CHECK(r["guard_usage"]["tensor_values"]["used"].get<std::uint64_t>() == 65536u);

    s.set_host(nullptr);
    s.close();
}

TEST_CASE("blueprint.check: size matrix and bad-data probes preserve live sources") {
    if (!canvas()) return;
    namespace bp = caliper_builder::blueprint;
    const auto ws = fresh_dir("check-probes");
    auto opened = caliper_builder::Session::open(ws);
    REQUIRE_MESSAGE(opened.error.ok(), opened.error.message);
    auto& session = *opened.session;
    auto source = std::make_shared<SyntheticLiveSource>();
    source->set_tensor("live:probe", make_f32_tensor({4}, {1, 2, 3, 4}));
    session.data_sources().set(caliper_builder::CatalogKind::live, source);
    session.set_host(std::make_shared<FakeHost>(canvas(), &session));

    auto blueprint_text = [](std::string code) {
        bp::Blueprint blueprint;
        blueprint.version = bp::kFormatVersion;
        blueprint.instrument.title = "Source Probes";
        bp::Piece piece;
        piece.name = "source_probe";
        piece.version = 1;
        piece.ui = bp::Ui{caliper_ui::limits::kQualityFrameMs};
        piece.files["ui.luau"] = std::move(code);
        piece.hash = caliper_builder::programs::piece_hash(piece);
        blueprint.pieces.push_back(piece);
        bp::Source source;
        source.id = "s";
        source.catalog = "live:probe";
        blueprint.sources.push_back(source);
        bp::StateVar value;
        value.id = "v";
        value.type = bp::StateType::number;
        value.default_value = 0.0;
        blueprint.states.push_back(value);
        bp::Panel panel;
        panel.id = "main";
        panel.primitive = bp::Primitive::ui;
        panel.bind["values"] = bp::SlotValue{{"s"}};
        blueprint.panels.push_back(panel);
        bp::Program program;
        program.id = "main_ui";
        program.panel = "main";
        program.piece = bp::PieceRef{piece.name, 1, piece.hash, bp::PieceFrom::inline_piece};
        blueprint.programs.push_back(program);
        return bp::to_toml(blueprint);
    };
    const auto text = blueprint_text(R"luau(
--!strict
local data: TensorData? = nil
return {draw=function(ctx: UiContext)
    if data == nil then data = sources.tensor("values") end
    local tensor = data
    local label = "Ready"
    if tensor == nil or #tensor.values == 0 then label = "Empty"
    elseif tensor.truncated then label = "Truncated"
    elseif tensor.values[1] ~= tensor.values[1] then label = "NaN"
    elseif tensor.values[1] == tensor.values[#tensor.values] then label = "Constant" end
    canvas.begin("probe", ctx.width, ctx.height)
    local x, _, drag = canvas.drag("handle", 40, 70)
    if drag.changed then state.set("v", x) end
    canvas.circle_filled(x, 70, 8, theme.accent, {id="handle"})
    canvas.text(12, 16, label, theme.text)
    canvas.finish()
end}
)luau");
    const auto result = ok(session, "blueprint.check", {{"text", text}, {"check_sizes", true}, {"check_bad_data", true}});
    INFO("lint=", result["lint"].dump(), " runtime=", result["runtime_errors"].dump());
    REQUIRE(result["checks"].size() == 10);
    std::set<std::string> fixtures;
    std::set<std::pair<int, int>> sizes;
    for (const auto& check : result["checks"]) {
        fixtures.insert(check["fixture"].get<std::string>());
        sizes.emplace(check["width"].get<int>(), check["height"].get<int>());
        CHECK(check["runtime_errors"].empty());
        CHECK(check["clipped_text"].empty());
        CHECK(check["overlapping_text"].empty());
        REQUIRE(check["panels"].size() == 1);
        CHECK_FALSE(check["panels"][0]["png_base64"].get<std::string>().empty());
        if (check["fixture"] == "nan") CHECK_FALSE(check["nan_values"].empty());
        if (check["fixture"] == "empty") CHECK_FALSE(check["empty_sources"].empty());
    }
    CHECK(fixtures == std::set<std::string>{"live", "empty", "nan", "constant", "oversized"});
    CHECK(sizes == std::set<std::pair<int, int>>{{960, 600}, {1440, 900}});
    const auto original = source->read("live:probe", {});
    CHECK(original.tensor.numel() == 4);
    CHECK(original.tensor.element(0) == 1);
    CHECK(original.tensor.element(3) == 4);
    // The oversized fixture must use more values than the four-value live input.
    CHECK(result["guard_usage"]["tensor_values"]["used"].get<std::uint64_t>() > 4);

    // A fault that occurs only at the small size must fail the whole check.
    const auto clipped = blueprint_text(R"luau(
return {draw=function(ctx: UiContext)
    canvas.begin("probe", ctx.width, ctx.height)
    local x, _, drag = canvas.drag("handle", 40, 70)
    if drag.changed then state.set("v", x) end
    canvas.circle_filled(x,70,8,theme.accent,{id="handle"})
    canvas.text(if ctx.width < 1000 then ctx.width - 4 else 12,16,"Source",theme.text)
    canvas.finish()
end}
)luau");
    const auto failed = ok(session, "blueprint.check", {{"text", clipped}, {"sizes", {{960, 600}, {1440, 900}}}});
    CHECK(failed["ok"] == false);
    CHECK_FALSE(failed["clipped_text"].empty());
    REQUIRE(failed["checks"].size() == 2);
    CHECK_FALSE(failed["checks"][0]["clipped_text"].empty());
    CHECK(failed["checks"][1]["clipped_text"].empty());

    const auto empty_fault = blueprint_text(R"luau(
return {draw=function(ctx: UiContext)
    local tensor = sources.tensor("values")
    if tensor == nil or #tensor.values == 0 then error("empty source fault") end
    canvas.begin("probe",ctx.width,ctx.height)
    local x, _, drag = canvas.drag("handle",40,70)
    if drag.changed then state.set("v",x) end
    canvas.circle_filled(x,70,8,theme.accent,{id="handle"})
    canvas.finish()
end}
)luau");
    // Check only empty input here through the probe result, with all fixtures enabled.
    const auto bad = ok(session, "blueprint.check", {{"text", empty_fault}, {"check_bad_data", true}});
    CHECK(bad["ok"] == false);
    CHECK(bad["runtime_errors"].dump().find("empty source fault") != std::string::npos);
    const auto truncated_fault = blueprint_text(R"luau(
return {draw=function(ctx: UiContext)
    local tensor = sources.tensor("values")
    if tensor ~= nil and tensor.truncated then error("truncated source fault") end
    canvas.begin("probe",ctx.width,ctx.height)
    canvas.circle_filled(40,70,8,theme.accent)
    canvas.finish()
end}
)luau");
    const auto truncated = ok(session, "blueprint.check", {{"text", truncated_fault}, {"check_bad_data", true}});
    CHECK(truncated["ok"] == false);
    CHECK(truncated["runtime_errors"].dump().find("truncated source fault") != std::string::npos);
    for (const auto& check : truncated["checks"])
        CHECK(check["runtime_errors"].empty() == (check["fixture"] != "oversized"));
    session.set_host(nullptr);
    session.close();
}

TEST_CASE("prepare_panel uses window step stamps on native series panels and multi-rank UI piece windows") {
    const std::string ws = fresh_dir("window-step-stamps");
    auto opened = caliper_builder::Session::open(ws);
    REQUIRE_MESSAGE(opened.error.ok(), opened.error.message);
    auto& s = *opened.session;
    s.data_sources().set(caliper_builder::CatalogKind::live, std::make_shared<SyntheticLiveSource>());

    const std::string toml = R"toml(
caliper_blueprint = 4

[[source]]
id = "probe_logits"
catalog = "live:probe.class_separation.logits"
history = 64

[[source]]
id = "digit_trajectory"
from = "probe_logits"
  [[source.transform]]
  op = "window"
  [[source.transform]]
  op = "slice"
  axis = 1
  index = 0

[[source]]
id = "loss"
catalog = "live:loss"
history = 64

[[source]]
id = "loss_history"
from = "loss"
  [[source.transform]]
  op = "window"

[[panel]]
id = "loss_chart"
primitive = "series"
bind = { y = ["loss_history"] }

[[panel]]
id = "inspector"
primitive = "ui"
bind = { loss = "loss_history", trajectory = "digit_trajectory" }
)toml";
    const auto parsed = caliper_builder::blueprint::parse_toml(toml);
    REQUIRE(parsed.ok());
    s.history().configure(parsed.blueprint);

    // Dense batch steps 0..4 for loss alongside sparse probe steps {0, 2, 4}.
    for (int step = 0; step <= 4; ++step) s.history().append_series("live:loss", step, 2.0 - 0.3 * step);
    for (int step : {0, 2, 4})
        s.history().append("live:probe.class_separation.logits", step, make_f32_tensor({2, 10}, std::vector<float>(20, float(step))));

    auto check_at = [&](bool live_cursor, std::int64_t target_step, std::vector<double> expected_loss_x,
                        std::vector<double> expected_traj_x) {
        caliper_builder::CursorState want = s.history().cursor();
        want.live = live_cursor;
        want.step = target_step;
        const auto cur = s.history().set_cursor(want);
        const caliper_builder::ChainContext chain{&s.values(), &s.history(), cur.step, cur.live};

        const auto series_data =
            caliper_builder::resolve_panel(parsed.blueprint, "loss_chart", s.store(), {}, &s.data_sources(), &chain);
        REQUIRE_MESSAGE(series_data.error.ok(), series_data.error.message);
        const auto prepared_series = caliper_host::prepare_panel(parsed.blueprint, *parsed.blueprint.find_panel("loss_chart"), series_data);
        REQUIRE(prepared_series.series.lines.size() == 1);
        CHECK_FALSE(prepared_series.series.x_index);
        CHECK(prepared_series.series.lines[0].x == expected_loss_x);

        const auto ui_data =
            caliper_builder::resolve_panel(parsed.blueprint, "inspector", s.store(), {}, &s.data_sources(), &chain);
        REQUIRE_MESSAGE(ui_data.error.ok(), ui_data.error.message);
        const auto prepared_ui = caliper_host::prepare_panel(parsed.blueprint, *parsed.blueprint.find_panel("inspector"), ui_data);
        REQUIRE(prepared_ui.ui.series.count("loss"));
        CHECK(prepared_ui.ui.series.at("loss").x == expected_loss_x);
        CHECK(prepared_ui.ui.series.count("trajectory") == 0);
        REQUIRE(prepared_ui.ui.tensors.count("trajectory"));
        const auto& trajectory = prepared_ui.ui.tensors.at("trajectory");
        CHECK(trajectory.steps == expected_traj_x);
        REQUIRE(trajectory.values.size() == expected_traj_x.size() * 10);
        for (std::size_t i = 0; i < expected_traj_x.size(); ++i)
            for (std::size_t cls = 0; cls < 10; ++cls) CHECK(trajectory.values[i * 10 + cls] == expected_traj_x[i]);
    };

    check_at(true, 4, {0, 1, 2, 3, 4}, {0, 2, 4});
    check_at(false, 2, {0, 1, 2}, {0, 2});
    check_at(false, 0, {0}, {0});
    s.close();
}


TEST_CASE("series lines keep their own window stamps and decimation endpoints") {
    const auto parsed = caliper_builder::blueprint::parse_toml(R"toml(
caliper_blueprint = 4
[[source]]
id = "values"
catalog = "live:values"
[[panel]]
id = "chart"
primitive = "series"
bind = { y = ["values"] }
)toml");
    REQUIRE(parsed.ok());
    const auto& panel = *parsed.blueprint.find_panel("chart");
    caliper_builder::PanelData data;
    data.panel = "chart";
    auto line = [](std::size_t index, const std::vector<float>& values, const std::vector<float>& stamps) {
        caliper_builder::SlotData slot;
        slot.slot = "y";
        slot.index = index;
        slot.binding = "values";
        slot.source = "values";
        slot.tensor = make_f32_tensor({static_cast<int64_t>(values.size())}, values);
        if (!stamps.empty()) slot.steps = make_f32_tensor({static_cast<int64_t>(stamps.size())}, stamps);
        return slot;
    };
    auto check = [&](const std::vector<std::vector<double>>& expected, std::size_t buckets = 2048) {
        PrepareLimits native_limits;
        native_limits.series_raw_max = buckets == 2048 ? 8192 : 1;
        native_limits.series_buckets = buckets;
        caliper_builder::PanelDataLimits api_limits;
        api_limits.series_raw_max = native_limits.series_raw_max;
        api_limits.series_buckets = buckets;
        const auto native = prepare_panel(parsed.blueprint, panel, data, native_limits);
        const auto encoded = caliper_builder::panel_data_result(parsed.blueprint, data, 1, api_limits);
        REQUIRE(native.series.lines.size() == expected.size());
        REQUIRE(encoded["data"]["lines"].size() == expected.size());
        for (std::size_t i = 0; i < expected.size(); ++i) {
            CHECK(native.series.lines[i].x == expected[i]);
            const auto& x = encoded["data"]["lines"][i]["x"];
            CHECK(x["shape"][0] == expected[i].size());
            const std::string bytes = base64_decode(x["base64"].get<std::string>());
            REQUIRE(bytes.size() == expected[i].size() * sizeof(double));
            std::vector<double> actual(expected[i].size());
            if (!bytes.empty()) std::memcpy(actual.data(), bytes.data(), bytes.size());
            CHECK(actual == expected[i]);
        }
    };
    data.slots = {line(0, {4, 3, 2, 1, 0}, {0, 1, 2, 3, 4}),
                  line(1, {5, 6, 7}, {0, 2, 4}), line(2, {8, 9, 10, 11}, {})};
    check({{0, 1, 2, 3, 4}, {0, 2, 4}, {0, 1, 2, 3}});
    std::swap(data.slots[0].index, data.slots[1].index);
    check({{0, 2, 4}, {0, 1, 2, 3, 4}, {0, 1, 2, 3}});
    auto x = line(0, {10, 20, 30}, {});
    x.slot = "x";
    data.slots.push_back(x);
    check({{10, 20, 30}, {10, 20, 30}, {10, 20, 30}});

    const float nan = std::numeric_limits<float>::quiet_NaN();
    data.slots = {line(0, {nan, 5, 1, 9, 2, 8, 3, 7, 4, 6, nan},
                       {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10})};
    check({{1, 2, 3, 6, 7, 9}}, 3);
    check({{1, 9}}, 1);
}

}  // TEST_SUITE("gpu")
