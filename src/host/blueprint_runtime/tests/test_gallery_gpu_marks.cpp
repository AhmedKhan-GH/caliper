#include "blueprint_runtime/blueprint_runtime.h"
#include "blueprint_test_canvas.h"
#include "blueprint_test_data.h"
#include "export_service.h"
#include "live/live_scene.h"
#include "draw/draw_host.h"
#include "draw/library_pieces.h"
#include "draw/key_mask.h"
#include <cstring>
#include <caliper_builder/session/history.h>
#include <caliper_builder/session/values.h>
#include <doctest/doctest.h>
#include <imgui.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <sstream>

#if defined(__APPLE__)
#include "gfx/metal_backend.h"
#include "gfx/shaders/generated/programs_metal.h"
extern "C" void* objc_autoreleasePoolPush(void);
extern "C" void objc_autoreleasePoolPop(void*);
namespace {
using namespace caliper_host;
using namespace blueprint_test;
namespace fs = std::filesystem;
struct Pool {
    void* value = objc_autoreleasePoolPush();
    ~Pool() { objc_autoreleasePoolPop(value); }
};
std::string read(const fs::path& path) {
    std::ifstream file(path);
    std::ostringstream text;
    text << file.rdbuf();
    return text.str();
}
struct Source : BlueprintPanelSource {
    caliper_builder::PanelData panel;
    caliper_builder::PanelData resolve(const blueprint::Blueprint&, std::string_view) override { return panel; }
    std::uint64_t revision() const override { return 1; }
};
bool inside(float x, float y, const std::vector<std::array<float, 2>>& polygon) {
    bool hit = false;
    auto a = polygon.back();
    for (const auto& b : polygon) {
        if ((a[1] > y) != (b[1] > y) && x < (b[0] - a[0]) * (y - a[1]) / (b[1] - a[1]) + a[0]) hit = !hit;
        a = b;
    }
    return hit;
}
void save_gallery(const fs::path& path, const std::vector<std::uint8_t>& image) {
    std::string png;
    REQUIRE(export_encode_png(image.data(), 960, 600, &png));
    CHECK(png.size() < 200u * 1024u);
    if (std::getenv("CALIPER_TEST_UPDATE_GALLERY")) {
        std::ofstream file(path, std::ios::binary);
        file.write(png.data(), std::streamsize(png.size()));
    } else REQUIRE(fs::exists(path));
}
}

TEST_CASE("GPU mark gallery selects occluded million-point rows in both views on the gesture frame" * doctest::test_suite("gpu")) {
    Pool pool;
    auto* offscreen = canvas();
    REQUIRE(offscreen);
    REQUIRE(offscreen->resize(960, 600));
    const auto workspace = fs::path(CALIPER_GALLERY_DIR) / "gpu_mark_selection";
    const auto bp = parse(read(workspace / "gpu_lasso_1m.blueprint.toml"));
    std::vector<float> points;
    points.reserve(3000000);
    // One hundred depth layers share the same grid. Most selected rows are occluded.
    for (int z = 0; z < 100; ++z)
        for (int y = 0; y < 100; ++y)
            for (int x = 0; x < 100; ++x) {
                points.push_back((float(x) + 0.37f) / 60.0f - 0.83f);
                points.push_back((float(y) + 0.61f) / 60.0f - 0.83f);
                points.push_back((float(z) + 0.23f) / 150.0f - 0.33f);
            }
    Source source;
    source.panel = data({f32("manifold", "manifold", {1000000, 3}, points)}, blueprint::Primitive::ui, "gpu_marks");
    caliper_builder::ValueStore values;
    values.reset(bp);
    caliper_builder::StepHistory history;
    std::unique_ptr<BlueprintRuntime> runtime;
    offscreen->with_context([&] {
        runtime = std::make_unique<BlueprintRuntime>(offscreen->textures());
        runtime->set_isolated(workspace.string());
        runtime->set_source(&source);
        runtime->set_instrument_state(&values, &history);
        runtime->set_scene_layer([&](auto* owner, auto** backend, auto** programs, std::string*) {
            *owner = caliper_gfx::make_metal_backend(offscreen->native_device(), offscreen->native_queue());
            *backend = owner->get();
            *programs = caliper_gfx::shaders::kMetalPrograms;
            return *backend != nullptr;
        });
        runtime->set_blueprint(bp);
    });
    std::vector<std::uint8_t> rgba;
    std::string why;
    auto frame = [&](const std::function<void(ImGuiIO&)>& input) {
        Pool frame_pool;
        REQUIRE_MESSAGE(offscreen->render_step(1.0f / 60.0f, input,
            [&](const ImRect& area) { runtime->draw(area, offscreen->look()); }, &rgba, &why), why);
        const auto output = runtime->ui_panel_output("gpu_marks");
        REQUIRE(output);
        REQUIRE_MESSAGE(output->error.ok(), output->error.message);
    };
    for (int i = 0; i < 4; ++i) frame(nullptr);
    save_gallery(workspace / "before.png", rgba);
    auto* front = runtime->ui_viewport_scene("gpu_marks", "front");
    auto* side = runtime->ui_viewport_scene("gpu_marks", "side");
    REQUIRE(front);
    REQUIRE(side);
    std::array<float, 4> rect{};
    const auto gallery_output = runtime->ui_panel_output("gpu_marks");
    for (const auto& widget : gallery_output->widgets)
        if (widget.kind == "scene") { rect = widget.rect; break; }
    REQUIRE(rect[2] > 0);
    REQUIRE(rect[3] > 0);
    // Rectangles store x, y, width, height.
    const std::vector<std::array<float, 2>> fractions{{0.29f, 0.28f}, {0.68f, 0.28f}, {0.68f, 0.73f}, {0.29f, 0.73f}, {0.29f, 0.28f}};
    std::vector<std::array<float, 2>> polygon;
    for (const auto& p : fractions) polygon.push_back({
        (std::floor(rect[0] + p[0] * rect[2]) - rect[0]) * front->width() / rect[2],
        (std::floor(rect[1] + p[1] * rect[3]) - rect[1]) * front->height() / rect[3]});
    auto move = [&](std::size_t i, int button) {
        std::vector<std::uint8_t> a, b;
        REQUIRE(front->read_pixels(&a, &why));
        REQUIRE(side->read_pixels(&b, &why));
        const auto prior = runtime->pick_mask_status().at("manifold").count;
        frame([&](ImGuiIO& io) {
            io.AddMousePosEvent(rect[0] + fractions[i][0] * rect[2], rect[1] + fractions[i][1] * rect[3]);
            if (button >= 0) io.AddMouseButtonEvent(0, button != 0);
        });
        const auto status = runtime->pick_mask_status().at("manifold");
        CHECK(status.version == status.snapshot_version);
        CHECK(status.convergence_frames == 0);
        if (status.count && status.count != prior) {
            std::vector<std::uint8_t> aa, bb;
            REQUIRE(front->read_pixels(&aa, &why));
            REQUIRE(side->read_pixels(&bb, &why));
            CHECK(aa != a);
            CHECK(bb != b);
            if (status.count > 500000) {
                Image image{960, 600, rgba};
                const auto gold = [](std::uint32_t rgb) {
                    const auto r = rgb & 255, g = (rgb >> 8) & 255, b = (rgb >> 16) & 255;
                    return r > g + 10 && g > b + 20;
                };
                CHECK(image.count(gold, 0, 546, 76, 600).n > 20);
                CHECK(image.count(gold, 90, 546, 278, 600).n > 10);
            }
        }
    };
    move(0, -1);
    move(0, 1);
    for (std::size_t i = 1; i < fractions.size(); ++i) move(i, -1);
    move(0, 0);
    const auto camera = caliper_scene::camera_matrices(front->effective_camera(), front->tree(), front->width(), front->height());
    const auto clip = camera.proj * camera.view;
    std::array<float, 16> matrix;
    for (int i = 0; i < 16; ++i) matrix[i] = float(clip.m[i]);
    std::uint32_t expected = 0;
    for (std::size_t i = 0; i < points.size(); i += 3) {
        float c[4];
        for (int row = 0; row < 4; ++row)
            c[row] = matrix[row] * points[i] + matrix[4 + row] * points[i + 1] + matrix[8 + row] * points[i + 2] + matrix[12 + row];
        if (c[3] <= 0 || c[2] < 0) continue;
        const auto x = (c[0] / c[3] * 0.5f + 0.5f) * front->width();
        const auto y = (0.5f - c[1] / c[3] * 0.5f) * front->height();
        expected += inside(x, y, polygon);
    }
    const auto status = runtime->pick_mask_status().at("manifold");
    CHECK(expected > 10000);
    CHECK(status.count == expected);
    MESSAGE("GPU marks: CPU count=" << expected << ", GPU count=" << status.count
        << ", region_gpu_ms=" << status.region_gpu_ms << ", readback_us=" << status.readback_us << ", convergence_frames=" << status.convergence_frames);
    save_gallery(workspace / "after_lasso.png", rgba);
    offscreen->with_context([&] { runtime.reset(); });
}
TEST_CASE("GPU custom position opt-in preserves hover and click without a position function" * doctest::test_suite("gpu")) {
    Pool pool;
    auto* offscreen = canvas();
    REQUIRE(offscreen);
    auto backend = caliper_gfx::make_metal_backend(offscreen->native_device(), offscreen->native_queue());
    REQUIRE(backend);
    for (bool position : {false, true}) {
        CAPTURE(position);
        struct Feed : caliper_draw::DrawFeed {
            caliper_draw::PanelProgram program;
            std::array<std::uint32_t, 8> point{};
            std::uint64_t revision() const override { return 1; }
            std::vector<caliper_draw::PanelProgram> programs() const override { return {program}; }
            void frame(caliper_draw::DrawRuntime& runtime, caliper_draw::FrameInputs*) override {
                caliper_draw::ResourceVersion resource;
                resource.resource = "points";
                resource.count = 1;
                resource.step = 0;
                resource.bytes = reinterpret_cast<const std::uint8_t*>(point.data());
                resource.size = sizeof(point);
                REQUIRE(runtime.set_resource(resource).ok());
            }
            void status(const caliper_draw::DrawRuntime&) override {}
        } feed;
        feed.program.piece = *caliper_draw::library_piece("points");
        feed.program.piece.name = "custom_pick_probe";
        feed.program.piece.hash.clear();
        feed.program.piece.files["draw.wgsl"] += "\nfn custom_position(item: u32) -> vec4<f32> { return item_position(item); }\n";
        if (position) feed.program.piece.draw->pick->position = "custom_position";
        else feed.program.piece.draw->pick->position.reset();
        feed.program.instance.program = "custom_probe";
        feed.program.pick_id = 17;
        feed.program.revision = 1;
        for (auto& param : feed.program.piece.params)
            if (param.name == "size") param.default_value = 24;
        const float one = 1;
        std::memcpy(&feed.point[3], &one, sizeof(one));
        caliper_draw::KeyMasks masks(*backend, caliper_gfx::shaders::kMetalPrograms);
        caliper_live_views::SceneView view(*backend, caliper_gfx::shaders::kMetalPrograms);
        std::string why;
        REQUIRE_MESSAGE(view.init(&why), why);
        view.set_draw_feed(&feed);
        view.set_key_masks(&masks);
        // Focus and accent share one color in the theme, but hover and selection must differ.
        view.set_pick_bindings({}, "custom", 0xff00ff00u, 0xff00ff00u);
        auto draw = [&](bool hover, bool click, std::uint32_t region = 0) {
            view.set_pointer(64, 64, click ? 1 : 0, hover);
            view.set_gpu_pick_input(hover, click, region, {0, 0, 128, 128}, {}, "custom", region);
            REQUIRE_MESSAGE(view.render(128, 128, 1, 0xff000000, &why), why);
            masks.readback(1);
            const auto runtimes = view.draw_runtimes();
            REQUIRE(runtimes.size() == 1);
            REQUIRE_MESSAGE(runtimes[0]->status().error.ok(), runtimes[0]->status().error.message);
        };
        draw(false, false);
        std::vector<std::uint8_t> before, hovered, selected;
        REQUIRE(view.read_pixels(&before, &why));
        draw(true, false);
        REQUIRE(view.read_pixels(&hovered, &why));
        REQUIRE(masks.snapshot("custom"));
        CHECK(masks.snapshot("custom")->hovered == 0);
        CHECK(hovered != before);
        draw(true, true);
        CHECK(masks.snapshot("custom")->selected(0));
        const auto gpu_version = masks.version();
        caliper_pick::MaskSnapshot old_metadata;
        old_metadata.capacity = 1;
        masks.mirror("custom", old_metadata, 1, 1, false, false);
        masks.readback(1);
        CHECK(masks.version() == gpu_version);
        CHECK(masks.snapshot("custom")->selected(0));
        CHECK(masks.snapshot("custom")->hovered == 0);
        draw(false, false);
        REQUIRE(view.read_pixels(&selected, &why));
        CHECK(selected != before);
        CHECK(selected != hovered);
        auto& space = *masks.ensure("custom", 1);
        masks.change(space, true);
        REQUIRE(masks.operation(space, 0));
        draw(false, false, 1);
        CHECK(masks.snapshot("custom")->count == (position ? 1 : 0));
    }
}
#endif
