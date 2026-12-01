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

#include <caliper_builder/programs/pieces.h>

#include <doctest/doctest.h>

using namespace caliper_host;
using namespace blueprint_test;
using nlohmann::json;

namespace {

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
    explicit FakeHost(BlueprintOffscreen* canvas) : renderer(canvas) {}
    caliper_builder::CommandOutput render_panel(const caliper_builder::blueprint::Blueprint& blueprint,
                                                const caliper_builder::PanelData& data, int width, int height) override {
        panels.push_back(data.panel);
        slots.push_back(data.slots.size());
        return panel_render_output(renderer.render_panel(blueprint, data, width, height));
    }

private:
    static caliper_builder::CommandOutput fail() {
        return caliper_builder::CommandOutput::fail(caliper_builder::Error("command.not_bound", "not in this test"));
    }
    OffscreenPanelRenderer renderer;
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

}  // TEST_SUITE("gpu")
