#include "blueprint_runtime/blueprint_runtime.h"
#include "blueprint_test_canvas.h"
#include "blueprint_test_data.h"
#include "export_service.h"
#include "live/live_scene.h"
#include "live/ui_scene_host.h"
#include "draw/draw_host.h"
#include "draw/library_pieces.h"
#include "draw/key_mask.h"
#include "draw/draw_runtime_impl.h"
#include <cstring>
#include <caliper_builder/programs/pieces.h>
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
#include <thread>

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
    std::uint64_t rev = 1;
    std::uint64_t revision() const override { return rev; }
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
    if (std::getenv("CALIPER_TEST_UPDATE_GALLERY")) {
        std::ofstream file(path, std::ios::binary);
        file.write(png.data(), std::streamsize(png.size()));
    } else REQUIRE(fs::exists(path));
}
}

TEST_CASE("GPU mark gallery selects occluded million-point rows in both views on the gesture frame" * doctest::test_suite("gpu_nightly")) {
    Pool pool;
    auto* offscreen = canvas();
    REQUIRE(offscreen);
    REQUIRE(offscreen->resize(960, 600));
    bool prior_trickle = true;
    offscreen->with_context([&] {
        prior_trickle = ImGui::GetIO().ConfigInputTrickleEventQueue;
        ImGui::GetIO().ConfigInputTrickleEventQueue = false;
    });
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
    const auto camera = caliper_scene::camera_matrices(front->effective_camera(), front->tree(), front->width(), front->height());
    const auto clip = camera.proj * camera.view;
    std::array<float, 16> matrix;
    for (int i = 0; i < 16; ++i) matrix[i] = float(clip.m[i]);
    auto reference = [&](const std::vector<std::array<float, 2>>& region) {
        caliper_pick::MaskSnapshot result;
        result.capacity = 1000000;
        result.bits.resize((result.capacity + 31u) / 32u);
        if (region.size() < 3) return result;
        for (std::size_t i = 0; i < points.size(); i += 3) {
            float c[4];
            for (int row = 0; row < 4; ++row)
                c[row] = matrix[row] * points[i] + matrix[4 + row] * points[i + 1] + matrix[8 + row] * points[i + 2] + matrix[12 + row];
            if (c[3] <= 0 || c[2] < 0) continue;
            const auto x = (c[0] / c[3] * 0.5f + 0.5f) * front->width();
            const auto y = (0.5f - c[1] / c[3] * 0.5f) * front->height();
            if (inside(x, y, region)) {
                const auto key = i / 3;
                result.bits[key / 32] |= 1u << (key % 32);
                ++result.count;
            }
        }
        return result;
    };
    auto check_frame = [&](const caliper_pick::MaskSnapshot& expected) {
        const auto status = runtime->pick_mask_status().at("manifold");
        CHECK(status.count == expected.count);
        CHECK(status.version == status.snapshot_version);
        // Compare each GPU image with a color pass over the independent CPU mask.
        // Restore the original bytes after the reference pass.
        for (auto* view : {front, side}) {
            CAPTURE(view == front);
            std::vector<std::uint8_t> actual, reference_image;
            REQUIRE(view->read_pixels(&actual, &why));
            const auto draws = view->shape_runtimes();
            REQUIRE_FALSE(draws.empty());
            const auto buffer = draws.front()->internals().bound_key_mask;
            auto& gfx = view->backend();
            REQUIRE(gfx.wait(gfx.submit(caliper_gfx::Frame{})));
            const auto* data = static_cast<const std::uint32_t*>(gfx.mapped(buffer));
            REQUIRE(data);
            std::vector<std::uint32_t> saved(data, data + 4 + expected.bits.size()), words = saved;
            CHECK(std::equal(expected.bits.begin(), expected.bits.end(), saved.begin() + 4));
            words[1] = expected.count;
            std::copy(expected.bits.begin(), expected.bits.end(), words.begin() + 4);
            auto repaint = [&](const std::vector<std::uint32_t>& mask) {
                REQUIRE(gfx.write_buffer(buffer, 0, mask.data(), mask.size() * 4));
                caliper_gfx::Frame frame;
                caliper_gfx::RenderTarget target;
                target.color = view->color();
                target.depth = view->depth_target();
                target.clear_rgba = offscreen->look().deep | 0xff000000u;
                frame.render(caliper_gfx::DrawList(target));
                for (const auto* draw : draws) draw->encode_color(&frame);
                REQUIRE(gfx.submit(std::move(frame)));
            };
            repaint(words);
            REQUIRE(view->read_pixels(&reference_image, &why));
            CHECK(actual == reference_image);
            repaint(saved);
        }
        const Image image{960, 600, rgba};
        // Sternbild accent is #B38B59. These gaps separate its antialiased outline
        // from series blue and neutral backgrounds.
        const auto gold = [](std::uint32_t rgb) {
            const auto r = rgb & 255, g = (rgb >> 8) & 255, b = (rgb >> 16) & 255;
            return r > g + 10 && g > b + 20;
        };
        // The canvas and plot precede the GPU views in script order.
        const bool selected = expected.selected(5050);
        CHECK((image.count(gold, 8, 480, 225, 590).n > 0) == selected);
        CHECK((image.count(gold, 255, 480, 570, 590).n > 0) == selected);
    };
    int replay_frame = 0;
    auto step = [&](std::size_t i, int button, const std::vector<std::array<float, 2>>& region, bool escape = false) {
        ++replay_frame;
        INFO("Replay frame " << replay_frame << ", button " << button << ", escape " << escape);
        const auto expected = reference(region);
        REQUIRE(values.set_state("reference_count", expected.count, "test", caliper_builder::CommandOrigin::ui, nullptr).ok());
        frame([&](ImGuiIO& io) {
            io.AddMousePosEvent(rect[0] + fractions[i][0] * rect[2], rect[1] + fractions[i][1] * rect[3]);
            if (button >= 0) io.AddMouseButtonEvent(0, button != 0);
            io.AddKeyEvent(ImGuiKey_Escape, escape);
        });
        check_frame(expected);
    };
    step(0, -1, {});
    step(0, 1, {});
    std::vector<std::array<float, 2>> active{polygon[0]};
    for (std::size_t i = 1; i < polygon.size(); ++i) {
        active.push_back(polygon[i]);
        step(i, -1, active);
    }
    step(0, 0, polygon);
    step(0, -1, polygon); // An unchanged count still requires all four image checks.
    const auto status = runtime->pick_mask_status().at("manifold");
    // A 100 by 100 layer has 10,000 rows. A larger count proves selection through depth.
    REQUIRE(status.count > 10000);
    MESSAGE("GPU marks: CPU count=" << reference(polygon).count << ", GPU count=" << status.count
        << ", region_gpu_ms=" << status.region_gpu_ms << ", readback_us=" << status.readback_us << ", convergence_frames=" << status.convergence_frames);
    save_gallery(workspace / "after_lasso.png", rgba);
    // Cancel a replacement gesture and restore the nonempty selection.
    step(0, 1, {});
    step(1, -1, {polygon[0], polygon[1]});
    step(1, -1, polygon, true);
    step(1, 0, polygon);
    // An empty click clears it. Escape must then restore that empty selection.
    step(0, 1, {});
    step(0, 0, {});
    step(0, 1, {});
    step(1, -1, {polygon[0], polygon[1]});
    step(2, -1, {polygon[0], polygon[1], polygon[2]});
    step(2, -1, {}, true);
    step(2, 0, {});
    offscreen->with_context([&] { runtime.reset(); ImGui::GetIO().ConfigInputTrickleEventQueue = prior_trickle; });
}
TEST_CASE("GPU hover and lasso reach stock points and scene panels" * doctest::test_suite("gpu")) {
    Pool pool;
    auto* offscreen = canvas();
    REQUIRE(offscreen);
    REQUIRE(offscreen->resize(960, 600));
    bool prior_trickle = true;
    offscreen->with_context([&] {
        prior_trickle = ImGui::GetIO().ConfigInputTrickleEventQueue;
        ImGui::GetIO().ConfigInputTrickleEventQueue = false;
    });
    for (bool three_d : {false, true}) {
        CAPTURE(three_d);
        auto bp = parse(R"(caliper_blueprint = 4
[[source]]
id = "cloud"
catalog = "live:cloud"
[[source]]
id = "alias"
from = "cloud"
[[panel]]
id = "ui"
primitive = "ui"
[[panel]]
id = "points"
primitive = "points"
bind = { positions = "alias" }
[[panel]]
id = "scene"
primitive = "scene"
options = { axes = false, labels = false }
[[panel.entity]]
path = "cloud"
draw = "points"
bind = "alias"
options = { size_px = 12.0 }
[layout]
split = "horizontal"
children = ["points", "scene", "ui"]
)");
        blueprint::Piece piece;
        piece.name = "stock_mask_probe";
        piece.version = 1;
        piece.ui = blueprint::Ui{16.0};
        piece.files["ui.luau"] = R"luau(
return { draw = function(ctx)
    if scene.begin("view", 256, 200, {half_height = 1, lock_view = true, axes = false, labels = false}) then
        scene.points("cloud", {xs = {-0.5, 0.5}, ys = {0, 0}, key_space = "cloud", size = 12})
        canvas.lasso("select", {key_space = "cloud"})
        scene.finish()
    end
end }
)luau";
        piece.hash = caliper_builder::programs::piece_hash(piece);
        bp.pieces.push_back(piece);
        blueprint::Program program;
        program.id = "probe";
        program.panel = "ui";
        program.piece = {piece.name, piece.version, piece.hash, blueprint::PieceFrom::inline_piece};
        bp.programs.push_back(program);
        struct StockSource : BlueprintPanelSource {
            bool three_d = false;
            caliper_builder::PanelData resolve(const blueprint::Blueprint&, std::string_view panel) override {
                if (panel == "points") {
                    return three_d
                        ? data({f32("positions", "alias", {2, 3}, {-0.5f, 0, 0, 0.5f, 0, 0})}, blueprint::Primitive::points, "points")
                        : data({f32("positions", "alias", {2, 2}, {-0.5f, 0, 0.5f, 0})}, blueprint::Primitive::points, "points");
                }
                if (panel == "scene") {
                    auto out = data({}, blueprint::Primitive::scene, "scene");
                    caliper_builder::EntityData entity;
                    entity.path = "cloud";
                    entity.slots = {f32("positions", "alias", {2, 3}, {-0.5f, 0, 0, 0.5f, 0, 0})};
                    out.entities.push_back(std::move(entity));
                    return out;
                }
                return data({}, blueprint::Primitive::ui, "ui");
            }
            std::uint64_t revision() const override { return 1; }
        } source;
        source.three_d = three_d;
        std::unique_ptr<BlueprintRuntime> runtime;
        offscreen->with_context([&] {
            runtime = std::make_unique<BlueprintRuntime>(offscreen->textures());
            runtime->set_source(&source);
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
        auto frame = [&](const std::function<void(ImGuiIO&)>& input = nullptr) {
            REQUIRE_MESSAGE(offscreen->render_step(1.0f / 60.0f, input,
                [&](const ImRect& area) { runtime->draw(area, offscreen->look()); }, &rgba, &why), why);
            const auto output = runtime->ui_panel_output("ui");
            REQUIRE(output);
            REQUIRE_MESSAGE(output->error.ok(), output->error.message);
        };
        frame([](ImGuiIO& io) { io.AddMousePosEvent(-100, -100); io.AddMouseButtonEvent(0, false); });
        for (int i = 0; i < 3; ++i) frame();
        std::array<float, 4> rect{};
        const auto output = runtime->ui_panel_output("ui");
        for (const auto& widget : output->widgets)
            if (widget.kind == "scene") rect = widget.rect;
        REQUIRE(rect[2] == 256);
        auto* ui_view = runtime->ui_viewport_scene("ui", "view");
        auto* stock_view = runtime->scene_view_of("scene");
        REQUIRE(ui_view);
        REQUIRE(stock_view);
        REQUIRE_FALSE(stock_view->shape_runtimes().empty());
        REQUIRE_FALSE(ui_view->shape_runtimes().empty());
        CHECK(stock_view->shape_runtimes().front()->internals().bound_key_mask ==
              ui_view->shape_runtimes().front()->internals().bound_key_mask);
        auto stock_pixels = [&](const char* panel) {
            const auto* layout = runtime->layout().find(panel);
            REQUIRE(layout);
            std::vector<std::uint8_t> pixels;
            const auto& r = layout->rect;
            for (int y = int(r.y); y < int(r.bottom()); ++y)
                for (int x = int(r.x); x < int(r.right()); ++x)
                    pixels.insert(pixels.end(), rgba.begin() + (y * 960 + x) * 4, rgba.begin() + (y * 960 + x + 1) * 4);
            return pixels;
        };
        const auto points_before = stock_pixels("points"), scene_before = stock_pixels("scene");
        frame([&](ImGuiIO& io) { io.AddMousePosEvent(rect[0] + 78, rect[1] + 100); });
        CHECK(stock_pixels("points") != points_before);
        CHECK(stock_pixels("scene") != scene_before);
        auto move = [&](float x, float y, int button = -1) {
            frame([&](ImGuiIO& io) {
                io.AddMousePosEvent(rect[0] + x, rect[1] + y);
                if (button >= 0) io.AddMouseButtonEvent(0, button != 0);
            });
        };
        move(50, 60);
        move(50, 60, 1);
        move(106, 60);
        move(106, 140);
        move(50, 140);
        move(50, 60);
        move(50, 60, 0);
        CHECK(runtime->pick_mask_status().at("cloud").count == 1);
        CHECK(stock_pixels("points") != points_before);
        CHECK(stock_pixels("scene") != scene_before);
        offscreen->with_context([&] { runtime.reset(); });
    }
    offscreen->with_context([&] { ImGui::GetIO().ConfigInputTrickleEventQueue = prior_trickle; });
}

TEST_CASE("GPU sparse keys retain item readback and refresh stationary hover and bindings" * doctest::test_suite("gpu")) {
    Pool pool;
    auto* offscreen = canvas();
    REQUIRE(offscreen);
    auto backend = caliper_gfx::make_metal_backend(offscreen->native_device(), offscreen->native_queue());
    REQUIRE(backend);
    caliper_draw::KeyMasks masks(*backend, caliper_gfx::shaders::kMetalPrograms);
    using View = caliper_live_views::SceneView;
    View front(*backend, caliper_gfx::shaders::kMetalPrograms);
    View linked(*backend, caliper_gfx::shaders::kMetalPrograms);
    std::string why;
    std::vector<float> points{-0.5f, 0, 0.5f, 0};
    auto update = [&](View& view, std::uint64_t seq) {
        caliper_net::wire::SceneUpdate u;
        u.path = "cloud";
        u.part = CALIPER_NET_PART_POINTS;
        u.seq = seq;
        u.params = caliper_net::Json::object();
        caliper_net::wire::Section positions;
        positions.name = "positions";
        positions.dtype = CALIPER_NET_DTYPE_F32;
        positions.shape = {2, 2};
        positions.data = reinterpret_cast<const std::uint8_t*>(points.data());
        positions.size = points.size() * sizeof(float);
        u.arrays.push_back(positions);
        REQUIRE_MESSAGE(view.apply(u, &why), why);
    };
    View::PickBinding binding;
    binding.space = "sparse";
    binding.keys = {10, 20};
    auto bind = [&](View& view) {
        view.set_pick_bindings({{{"cloud", int(caliper_scene::Primitive::Points)}, binding}}, "", 0xff00ff00u, 0xff00ff00u);
    };
    for (auto* view : {&front, &linked}) {
        REQUIRE(view->init(&why));
        caliper_net::wire::SceneView info;
        info.space = CALIPER_NET_SPACE_2D;
        view->describe(info);
        caliper_scene::PanZoom camera;
        camera.half_height = 1;
        view->restore_camera(camera, true);
        update(*view, 1);
        view->set_key_masks(&masks);
        bind(*view);
    }
    std::uint64_t frame = 0;
    auto draw = [&](bool hover, bool click = false) {
        front.set_pointer(32, 64, click, hover);
        front.set_gpu_pick_input(hover, click, 0, {}, {}, "", 0);
        REQUIRE(linked.render(128, 128, 1, 0xff000000, &why));
        REQUIRE(front.render(128, 128, 1, 0xff000000, &why));
        linked.refresh_key_colors();
        masks.readback(++frame);
    };
    draw(false);
    std::vector<std::uint8_t> baseline, hovered;
    REQUIRE(linked.read_pixels(&baseline, &why));
    draw(true);
    REQUIRE(masks.snapshot("sparse"));
    CHECK(masks.snapshot("sparse")->hovered == 10);
    REQUIRE(linked.read_pixels(&hovered, &why));
    CHECK(hovered != baseline);
    REQUIRE(front.request_pick(32, 64, &why));
    REQUIRE(backend->wait(backend->submit(caliper_gfx::Frame{})));
    caliper_scene::Hit hit;
    CHECK(front.poll_pick(&hit) == caliper_scene::PickResult::Hit);
    CHECK(hit.item == 0);
    // Hover redraws can finish before a delayed click readback.
    const auto retained_color = front.retain_color_target();
    REQUIRE(front.request_pick(32, 64, &why));
    draw(false);
    REQUIRE(backend->wait(backend->submit(caliper_gfx::Frame{})));
    CHECK(front.poll_pick(&hit) == caliper_scene::PickResult::Hit);
    CHECK(hit.item == 0);
    draw(true, true);
    CHECK(masks.snapshot("sparse")->count == 1);
    CHECK(masks.snapshot("sparse")->selected(10));
    CHECK_FALSE(masks.snapshot("sparse")->selected(0));
    // A tensor update moves the point away from a stationary pointer.
    points[0] = 0;
    update(front, 2);
    draw(true);
    CHECK(masks.snapshot("sparse")->hovered == caliper_pick::kNoKey);
    points[0] = -0.5f;
    update(front, 3);
    draw(true);
    CHECK(masks.snapshot("sparse")->hovered == 10);
    // A camera change must resolve the same pointer against the new ID pass.
    REQUIRE(front.request_pick(32, 64, &why));
    auto camera = std::get<caliper_scene::PanZoom>(front.camera());
    camera.center[0] = 0.5;
    front.restore_camera(camera, true);
    draw(true);
    REQUIRE(backend->wait(backend->submit(caliper_gfx::Frame{})));
    CHECK(front.poll_pick(&hit) == caliper_scene::PickResult::Dropped);
    CHECK(masks.snapshot("sparse")->hovered == caliper_pick::kNoKey);
    camera.center[0] = 0;
    front.restore_camera(camera, true);
    draw(true);
    binding.keys = {30, 40};
    bind(front);
    draw(true);
    CHECK(masks.snapshot("sparse")->hovered == 30);
    binding.space = "replacement";
    bind(front);
    draw(true);
    REQUIRE(masks.snapshot("replacement"));
    CHECK(masks.snapshot("replacement")->hovered == 30);
    CHECK(masks.snapshot("sparse")->hovered == caliper_pick::kNoKey);
    draw(true, true);
    CHECK(masks.snapshot("replacement")->selected(30));
}

TEST_CASE("GPU sparse keys reach UI picks and versioned mask reads" * doctest::test_suite("gpu")) {
    Pool pool;
    auto* offscreen = canvas();
    REQUIRE(offscreen);
    REQUIRE(offscreen->resize(400, 300));
    bool prior_trickle = true;
    offscreen->with_context([&] {
        prior_trickle = ImGui::GetIO().ConfigInputTrickleEventQueue;
        ImGui::GetIO().ConfigInputTrickleEventQueue = false;
    });
    blueprint::Piece piece;
    piece.name = "sparse_keys";
    piece.version = 1;
    piece.ui = blueprint::Ui{16.0};
    piece.files["ui.luau"] = R"luau(
return { draw = function(_ctx)
    ui.area("gpu_view", 0, 0, 1, 1, function()
    if scene.begin("view", 256, 200, {center_x = 0, center_y = 0, half_height = 1,
        lock_view = true, axes = false, labels = false}) then
        scene.points("cloud", {xs = {-0.5, 0.5}, ys = {0, 0}, keys = {10, 20},
            key_space = "sparse", size = 24, color = theme.series_color(1)})
        local r = scene.rect()
        if state.get("y") == -1 then
        for i, x in ipairs({-0.5, 0.5}) do
            local px, py = scene.world_to_pixels(x, 0)
            state.set("x" .. i, r.x + px)
            state.set("y", r.y + py)
        end
        end
        local input = scene.finish()
        if input.pick then
            state.set("hit_key", input.pick.key or -1)
            state.set("hit_index", input.pick.index or -1)
        end
    end
    end)
    ui.image("Frame", "frame", {width = 8, height = 8})
    local h = picks.hovered("sparse")
    if h then state.set("hover_key", h.key or -1) end
    local count, version = picks.count("sparse")
    local mask, mask_version = picks.mask("sparse")
    assert(mask == nil or mask_version == version)
    state.set("count", count)
    state.set("selected10", picks.is_selected(10, "sparse") and 1 or 0)
    state.set("selected20", picks.is_selected(20, "sparse") and 1 or 0)
    if state.get("fail") == 2 then
        picks.select({key = 10, space = "sparse"})
        sources.tensor("missing")
    end
    if state.get("fail") == 1 then
        picks.select({key = 10, space = "sparse"})
        assert(picks.count("sparse") == 1)
        assert(picks.is_selected(10, "sparse"))
        local _big = buffer.create(65 * 1024 * 1024)
    end
end }
)luau";
    piece.hash = caliper_builder::programs::piece_hash(piece);
    auto bp = one_panel("[[source]]\nid = \"frame\"\ncatalog = \"live:frame\"", "primitive = \"ui\"\nbind = { frame = \"frame\" }");
    bp.pieces.push_back(piece);
    blueprint::Program program;
    program.id = "ui";
    program.panel = "p";
    program.piece = {piece.name, piece.version, piece.hash, blueprint::PieceFrom::inline_piece};
    bp.programs.push_back(program);
    for (const char* name : {"x1", "x2", "y", "hit_key", "hit_index", "hover_key", "count", "selected10", "selected20", "fail"}) {
        blueprint::StateVar state;
        state.id = name;
        state.type = blueprint::StateType::number;
        state.default_value = -1;
        bp.states.push_back(state);
    }
    caliper_builder::ValueStore values;
    values.reset(bp);
    Source source;
    auto source_frame = [](std::int64_t step) {
        auto slot = tensor<std::uint8_t>("frame", "frame", caliper_builder::DType::u8,
            {1, 1, 4}, {std::uint8_t(step), 0, 0, 255});
        slot.step = step;
        auto panel = data({slot}, blueprint::Primitive::ui);
        panel.sources = {{"frame", "frame", caliper::SourceState::ready, step}};
        return panel;
    };
    source.panel = source_frame(1);
    std::unique_ptr<BlueprintRuntime> runtime;
    offscreen->with_context([&] {
        runtime = std::make_unique<BlueprintRuntime>(offscreen->textures());
        runtime->set_source(&source);
        runtime->set_instrument_state(&values, nullptr);
        runtime->set_scene_layer([&](auto* owner, auto** backend, auto** programs, std::string*) {
            *owner = caliper_gfx::make_metal_backend(offscreen->native_device(), offscreen->native_queue());
            *backend = owner->get();
            *programs = caliper_gfx::shaders::kMetalPrograms;
            return *backend != nullptr;
        });
        runtime->set_blueprint(bp);
    });
    auto value = [&](const char* name) {
        blueprint::Reference ref;
        ref.kind = blueprint::Reference::Kind::state;
        ref.target = name;
        return values.value(ref).get<double>();
    };
    auto frame = [&](const std::function<void(ImGuiIO&)>& input = nullptr) {
        std::vector<std::uint8_t> rgba;
        std::string why;
        REQUIRE_MESSAGE(offscreen->render_step(1.0f / 60.0f, input,
            [&](const ImRect& area) { runtime->draw(area, offscreen->look()); }, &rgba, &why), why);
        const auto output = runtime->ui_panel_output("p");
        REQUIRE(output);
        REQUIRE_MESSAGE(output->error.ok(), output->error.message);
        if (output->loading || output->empty_state) return;
        const auto area = std::find_if(output->area_links.begin(), output->area_links.end(),
            [](const auto& item) { return item.name == "gpu_view"; });
        REQUIRE(area != output->area_links.end());
        CHECK(area->reads.count({caliper_ui::UiLinkReadKind::hover, "sparse"}) == 1);
        CHECK(area->reads.count({caliper_ui::UiLinkReadKind::selection, "sparse"}) == 1);
    };
    frame([](ImGuiIO& io) { io.AddMousePosEvent(-100, -100); io.AddMouseButtonEvent(0, false); });
    auto complete_frame = [&] {
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
        do {
            frame();
            REQUIRE(std::chrono::steady_clock::now() < deadline);
        } while (runtime->ui_panel_output("p")->loading);
        REQUIRE_MESSAGE(!runtime->ui_panel_output("p")->empty_state, runtime->ui_panel_output("p")->source_gate.missing);
    };
    complete_frame();
    for (int item = 0; item < 2; ++item) {
        const int key = (item + 1) * 10;
        frame([&](ImGuiIO& io) { io.AddMousePosEvent(float(value(item ? "x2" : "x1")), float(value("y"))); });
        // A ten-second hang guard permits asynchronous GPU completion at any frame rate.
        const auto hover_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
        while (value("hover_key") != key && std::chrono::steady_clock::now() < hover_deadline) {
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
            frame();
        }
        CHECK(value("hover_key") == key);
        frame([](ImGuiIO& io) { io.AddMouseButtonEvent(0, true); });
        frame([](ImGuiIO& io) { io.AddMouseButtonEvent(0, false); });
        INFO("Key " << key << ", GPU count " << runtime->pick_mask_status().at("sparse").count);
        CHECK(value("count") == 1);
        CHECK(value(item ? "selected20" : "selected10") == 1);
        CHECK(value(item ? "selected10" : "selected20") == 0);
        const auto click_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
        while (value("hit_key") != key && std::chrono::steady_clock::now() < click_deadline) frame();
        CHECK(value("hit_key") == key);
        CHECK(value("hit_index") == item);
    }
    std::vector<caliper_builder::PanelData> retained{source.panel};
    source.panel.sources.front().state = caliper::SourceState::pending;
    ++source.rev;
    frame();
    CHECK(runtime->ui_panel_output("p")->loading);
    CHECK(runtime->ui_panel_output("p")->kept_last_good_frame);
    CHECK(runtime->ui_panel_output("p")->shown_step == 1);
    CHECK(value("selected20") == 1);
    for (std::int64_t step : {2, 3}) {
        source.panel = source_frame(step);
        retained.push_back(source.panel);
        ++source.rev;
        complete_frame();
        CHECK(value("selected20") == 1);
    }
    for (std::int64_t step : {1, 3, 2, 1}) {
        source.panel = retained.at(std::size_t(step - 1));
        ++source.rev;
        frame();
        const auto output = runtime->ui_panel_output("p");
        CHECK_FALSE(output->loading);
        CHECK(output->shown_step == step);
        CHECK(value("selected20") == 1);
        CHECK(runtime->pick_mask_status().at("sparse").count == 1);
        CHECK(output->guard_usage.at("memory_bytes").used > output->memory_bytes);
    }
    const auto before_failure = runtime->pick_mask_status().at("sparse");
    REQUIRE(before_failure.count == 1);
    REQUIRE(values.set_state("fail", 1, "test", caliper_builder::CommandOrigin::ui, nullptr).ok());
    std::vector<std::uint8_t> failed_pixels;
    std::string failure_why;
    REQUIRE(offscreen->render_step(1.0f / 60.0f, nullptr,
        [&](const ImRect& area) { runtime->draw(area, offscreen->look()); }, &failed_pixels, &failure_why));
    const auto failed = runtime->ui_panel_output("p");
    REQUIRE(failed);
    CHECK(failed->kept_last_good_frame);
    CHECK_FALSE(failed->error.ok());
    CHECK(failed->guard_usage.at("pick_mask_bytes").used > 0);
    const auto restored = runtime->pick_mask_status().at("sparse");
    CHECK(restored.version == before_failure.version);
    CHECK(restored.snapshot_version == before_failure.snapshot_version);
    CHECK(restored.count == before_failure.count);
    REQUIRE(values.set_state("fail", 0, "test", caliper_builder::CommandOrigin::ui, nullptr).ok());
    frame();
    CHECK(value("selected20") == 1);
    CHECK(value("selected10") == 0);
    REQUIRE(values.set_state("fail", 2, "test", caliper_builder::CommandOrigin::ui, nullptr).ok());
    frame();
    CHECK(runtime->ui_panel_output("p")->empty_state);
    REQUIRE(values.set_state("fail", 0, "test", caliper_builder::CommandOrigin::ui, nullptr).ok());
    frame();
    CHECK(value("selected20") == 1);
    CHECK(value("selected10") == 0);
    offscreen->with_context([&] { runtime.reset(); ImGui::GetIO().ConfigInputTrickleEventQueue = prior_trickle; });
}

TEST_CASE("GPU custom position opt-in preserves hover and click without a position function" * doctest::test_suite("gpu_nightly")) {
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
            view.refresh_key_colors();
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
        const auto saved = masks.snapshot("custom");
        REQUIRE(masks.begin_frame());
        auto& failed_space = *masks.ensure("custom", 4096);
        masks.change(failed_space, true);
        REQUIRE(masks.operation(failed_space, 0));
        masks.readback(1);
        CHECK(masks.snapshot("custom")->count == 0);
        CHECK(saved->selected(0));
        masks.finish_frame(false);
        CHECK(masks.snapshot("custom")->version == saved->version);
        REQUIRE(view.refresh_key_colors());
        std::vector<std::uint8_t> restored;
        REQUIRE(view.read_pixels(&restored, &why));
        CHECK(restored == selected);
        auto& space = *masks.ensure("custom", 1);
        CHECK(space.capacity == 1);
        masks.change(space, true);
        REQUIRE(masks.operation(space, 0));
        // A retained image and a late draw must still show the current region.
        const auto retained = view.retain_color_target();
        for (auto* runtime : view.draw_runtimes()) {
            // This exceeds DrawRuntime's kTimeoutMs (1,000 ms).
            const_cast<caliper_draw::DrawRuntime*>(runtime)->frame_pending(1500);
            REQUIRE(runtime->late());
        }
        draw(false, false, 1);
        CHECK(masks.snapshot("custom")->count == (position ? 1 : 0));
        std::vector<std::uint8_t> late;
        REQUIRE(view.read_pixels(&late, &why));
        CHECK(late == (position ? selected : before));
        // The current target now has no lease. A late draw must also apply this clear.
        draw(false, false, 3);
        CHECK(masks.snapshot("custom")->count == 0);
        REQUIRE(view.read_pixels(&late, &why));
        CHECK(late == before);
    }
}

TEST_CASE("ui_scene_host: mask rollback and clear-all skip never clobber sibling global masks (F2, F3)") {
    Pool pool;
    auto* offscreen = canvas();
    if (!offscreen) {
        MESSAGE("Skipping Metal UiSceneHost mask merge test: no Metal device");
        return;
    }
    auto backend = caliper_gfx::make_metal_backend(offscreen->native_device(), offscreen->native_queue());
    REQUIRE(backend != nullptr);
    offscreen->with_context([&] {
    caliper_live_views::UiSceneHost scene_host;
    scene_host.set_backend(backend.get(), caliper_gfx::shaders::kMetalPrograms);
    auto* masks = scene_host.ensure_key_masks();
    REQUIRE(masks != nullptr);

    auto make_mask = [](std::uint32_t key, std::uint64_t version) {
        auto m = std::make_shared<caliper_pick::MaskSnapshot>();
        m->capacity = 32;
        m->count = 1;
        m->version = version;
        m->bits = {1u << key};
        return m;
    };

    // Frame 0: establish saved_spaces_ with space "a" selecting key 1 and space "b" selecting key 2.
    auto snap_a_old = make_mask(1, 1);
    auto snap_b_old = make_mask(2, 1);
    masks->mirror("a", *snap_a_old, 1, 1, false, true);
    masks->mirror("b", *snap_b_old, 1, 1, false, true);
    auto* space_a = masks->ensure("a", 32);
    auto* space_b = masks->ensure("b", 32);
    REQUIRE(space_a != nullptr);
    REQUIRE(space_b != nullptr);
    const auto keep_a = space_a->consumer;
    const auto keep_b = space_b->consumer;
    masks->readback(1);
    REQUIRE(masks->snapshot("a")->selected(1));
    REQUIRE(masks->snapshot("b")->selected(2));

    // Another panel updates global space "b" to key 3.
    std::map<std::string, caliper_ui::UiKeySpaceSnapshot> global_spaces;
    global_spaces["a"].mask = make_mask(1, 1);
    global_spaces["b"].mask = make_mask(3, 5);

    // Begin mask frame, mirror "b" (must NOT count as a GPU mutation), and mutate "a" on GPU.
    REQUIRE(scene_host.begin_key_mask_frame());
    auto snap_b_mirror = make_mask(4, 2);
    masks->mirror("b", *snap_b_mirror, 2, 2, false, true);
    CHECK(scene_host.mutated_key_mask_spaces().empty());

    space_a = masks->ensure("a", 32);
    REQUIRE(space_a != nullptr);
    masks->change(*space_a, true);
    REQUIRE(masks->operation(*space_a, 0));
    CHECK(scene_host.mutated_key_mask_spaces() == std::set<std::string>{"a"});

    // Roll back: finish_key_mask_frame(false) restores saved_spaces_ WITHOUT implicitly setting
    // skip_all_mask_merges; an isolated live caller explicitly calls skip_key_mask_merge({""}).
    // Also verify merge_key_masks is a no-op while mask_frame_active is true.
    scene_host.merge_key_masks(&global_spaces);
    CHECK(global_spaces["a"].mask->selected(1));
    CHECK(global_spaces["b"].mask->selected(3));

    scene_host.finish_key_mask_frame(false);
    CHECK(scene_host.mutated_key_mask_spaces().empty());
    scene_host.skip_key_mask_merge({""});
    scene_host.merge_key_masks(&global_spaces);
    REQUIRE(global_spaces["b"].mask != nullptr);
    CHECK(global_spaces["b"].mask->selected(3));
    CHECK_FALSE(global_spaces["b"].mask->selected(2));

    // Shared synchronous host: Panel 1 commits "b" (key 4), then Panel 2 mutates "a" and rolls back
    // without skip_key_mask_merge({""}); merge_key_masks must still publish Panel 1's committed "b".
    REQUIRE(scene_host.begin_key_mask_frame());
    auto snap_b_committed = make_mask(4, 6);
    masks->mirror("b", *snap_b_committed, 4, 4, false, true);
    scene_host.finish_key_mask_frame(true);

    REQUIRE(scene_host.begin_key_mask_frame());
    space_a = masks->ensure("a", 32);
    REQUIRE(space_a != nullptr);
    masks->change(*space_a, true);
    REQUIRE(masks->operation(*space_a, 0));
    scene_host.finish_key_mask_frame(false);
    scene_host.merge_key_masks(&global_spaces);
    CHECK(global_spaces["a"].mask->selected(1));
    CHECK(global_spaces["b"].mask->selected(4));

    // Skip markers persist across subsequent begin_key_mask_frame() until merge_key_masks() runs.
    scene_host.skip_key_mask_merge({"b"});
    REQUIRE(scene_host.begin_key_mask_frame());
    auto snap_a_new = make_mask(6, 10);
    auto snap_b_skipped = make_mask(7, 11);
    masks->mirror("a", *snap_a_new, 5, 5, false, true);
    masks->mirror("b", *snap_b_skipped, 5, 5, false, true);
    scene_host.finish_key_mask_frame(true);
    scene_host.merge_key_masks(&global_spaces);
    CHECK(global_spaces["a"].mask->selected(6));
    CHECK(global_spaces["b"].mask->selected(4));

    // Clear-all skip ("") suppresses merge for all spaces even after commit.
    REQUIRE(scene_host.begin_key_mask_frame());
    space_a = masks->ensure("a", 32);
    REQUIRE(space_a != nullptr);
    masks->change(*space_a, true);
    REQUIRE(masks->operation(*space_a, 0));
    scene_host.finish_key_mask_frame(true);
    scene_host.skip_key_mask_merge({""});
    scene_host.merge_key_masks(&global_spaces);
    CHECK(global_spaces["a"].mask->selected(6));
    CHECK(global_spaces["b"].mask->selected(4));

    // capture_key_mask_selection + apply_captured_key_mask re-applies a captured post-gesture GPU
    // selection cleanly and survives set_key_spaces(&read_spaces) .. set_key_spaces(nullptr) flush.
    auto gpu_pick = [](caliper_gfx::Backend& gfx, caliper_draw::KeyMasks& m,
                       const std::string& space_name, std::uint32_t capacity,
                       std::uint32_t op, std::uint32_t key) {
        auto* sp = m.ensure(space_name, capacity);
        REQUIRE(sp != nullptr);
        auto ids = gfx.create_texture({1, 1, caliper_gfx::Format::RG32Uint,
                                       caliper_gfx::kSampled | caliper_gfx::kCopyDstTex, "test pick ID"});
        REQUIRE(ids);
        const std::uint32_t pixel[2] = {1u, key};
        REQUIRE(gfx.write_texture(ids, pixel, sizeof(pixel)));
        m.change(*sp, op == 3u);
        const bool ok = m.operation(*sp, op, ids, 1u, 0, 0);
        gfx.release(ids);
        REQUIRE(ok);
    };

    REQUIRE(scene_host.begin_key_mask_frame());
    gpu_pick(*backend, *masks, "a", 32, 3u, 9u);
    auto captured_a = scene_host.capture_key_mask_selection("a");
    REQUIRE(captured_a != nullptr);
    scene_host.finish_key_mask_frame(false);

    std::map<std::string, caliper_ui::UiKeySpaceSnapshot> read_spaces;
    caliper_ui::UiPickData cpu_sel;
    cpu_sel.space = "a";
    cpu_sel.key = caliper_ui::UiPickKey::from_int(6);
    cpu_sel.keys = {*cpu_sel.key};
    read_spaces["a"].selection = cpu_sel;
    read_spaces["a"].selection_seq = 9;
    scene_host.set_key_spaces(&read_spaces);
    scene_host.apply_captured_key_mask("a", captured_a);
    scene_host.set_key_spaces(nullptr);
    scene_host.merge_key_masks(&global_spaces);
    REQUIRE(global_spaces["a"].mask != nullptr);
    CHECK(global_spaces["a"].mask->selected(9));
    CHECK_FALSE(global_spaces["a"].mask->selected(6));

    scene_host.reset();
    });
}

namespace {
void run_gpu_pick_op(caliper_gfx::Backend& gfx, caliper_draw::KeyMasks& masks,
                     const std::string& space_name, std::uint32_t capacity,
                     std::uint32_t op, std::uint32_t key) {
    auto* sp = masks.ensure(space_name, capacity);
    REQUIRE(sp != nullptr);
    auto ids = gfx.create_texture({1, 1, caliper_gfx::Format::RG32Uint,
                                   caliper_gfx::kSampled | caliper_gfx::kCopyDstTex, "test pick ID"});
    REQUIRE(ids);
    const std::uint32_t pixel[2] = {1u, key};
    REQUIRE(gfx.write_texture(ids, pixel, sizeof(pixel)));
    masks.change(*sp, op == 3u);
    const bool ok = masks.operation(*sp, op, ids, 1u, 0, 0);
    gfx.release(ids);
    REQUIRE(ok);
}

struct SharedMetalUploadGate final : caliper_ui::UiSceneProvider {
    caliper_gfx::Backend& gfx;
    caliper_live_views::UiSceneHost& host;
    bool upload_ready = false;
    bool hold_uploads = true;
    bool mutate_a_on_viewport = false;
    bool mutate_b_on_viewport = false;
    std::uint32_t target_key_a = 5;

    SharedMetalUploadGate(caliper_gfx::Backend& g, caliper_live_views::UiSceneHost& h)
        : gfx(g), host(h) {}

    void begin_panel_frame() override { host.begin_panel_frame(); }
    std::function<bool()> end_panel_frame() override {
        if (!hold_uploads) return [] { return true; };
        return [this] { return upload_ready; };
    }
    BeginResult begin_viewport(std::string_view panel_id, std::string_view, ImVec2, ImVec2,
                               const caliper_ui::UiSceneOpts&, const caliper_ui::UiCanvasInput&,
                               const caliper_ui::UiLookColors&) override {
        if (auto* masks = host.ensure_key_masks()) {
            if (panel_id == "panel_a" && mutate_a_on_viewport) {
                mutate_a_on_viewport = false;
                run_gpu_pick_op(gfx, *masks, "a", 32, 3u, target_key_a);
            }
            if (panel_id == "panel_b" && mutate_b_on_viewport) {
                mutate_b_on_viewport = false;
                if (auto* sp = masks->ensure("b", 32)) {
                    masks->change(*sp, true);
                    REQUIRE(masks->operation(*sp, 0));
                }
            }
        }
        return {true, {}};
    }
    void stage_points(std::string_view, const caliper_ui::UiScenePoints&) override {}
    void stage_lines(std::string_view, const caliper_ui::UiSceneLines&) override {}
    std::pair<float, float> world_to_pixels(double, double, double) const override { return {}; }
    std::tuple<double, double, double> pixels_to_world(float, float, double) const override { return {}; }
    caliper_ui::UiSceneInput finish_viewport(ImDrawList*) override { return {}; }
    void abort_viewport() override {}
    void set_key_spaces(const std::map<std::string, caliper_ui::UiKeySpaceSnapshot>* spaces) override {
        host.set_key_spaces(spaces);
    }
    bool begin_key_mask_frame() override { return host.begin_key_mask_frame(); }
    void finish_key_mask_frame(bool commit) override { host.finish_key_mask_frame(commit); }
    void skip_key_mask_merge(const std::set<std::string>& spaces) override { host.skip_key_mask_merge(spaces); }
    std::set<std::string> mutated_key_mask_spaces() const override { return host.mutated_key_mask_spaces(); }
    std::shared_ptr<const caliper_pick::MaskSnapshot> key_mask_snapshot(std::string_view space) override {
        return host.key_mask_snapshot(space);
    }
    std::shared_ptr<const void> capture_key_mask_selection(const std::string& space) override {
        return host.capture_key_mask_selection(space);
    }
    void apply_captured_key_mask(const std::string& space,
                                 const std::shared_ptr<const void>& capture) override {
        host.apply_captured_key_mask(space, capture);
    }
    std::uint64_t key_mask_memory() const override { return host.key_mask_memory(); }
};
}  // namespace

TEST_CASE("ui_scene_host: two synchronous panels share one Metal UiSceneHost across held upload mask promotion and rollback (R2-F1)") {
    Pool pool;
    auto* offscreen = canvas();
    if (!offscreen) {
        MESSAGE("Skipping Metal shared UiSceneHost synchronous test: no Metal device");
        return;
    }
    auto backend = caliper_gfx::make_metal_backend(offscreen->native_device(), offscreen->native_queue());
    REQUIRE(backend != nullptr);
    REQUIRE(offscreen->resize(800, 420));

    caliper_live_views::UiSceneHost scene_host;
    std::shared_ptr<const int> keep_a;
    std::shared_ptr<const int> keep_b;
    std::map<std::string, caliper_ui::UiKeySpaceSnapshot> global_spaces;

    offscreen->with_context([&] {
        scene_host.set_backend(backend.get(), caliper_gfx::shaders::kMetalPrograms);
        auto* masks = scene_host.ensure_key_masks();
        REQUIRE(masks != nullptr);

        // Initial GPU state via real compute op 3: "a" selects key 1, "b" selects key 2
        // (keeping cpu_selection_seq = 0 so GPU-only global_spaces never clobbers the GPU mask).
        run_gpu_pick_op(*backend, *masks, "a", 32, 3u, 1u);
        run_gpu_pick_op(*backend, *masks, "b", 32, 3u, 2u);
        auto* space_a = masks->ensure("a", 32);
        auto* space_b = masks->ensure("b", 32);
        REQUIRE(space_a != nullptr);
        REQUIRE(space_b != nullptr);
        keep_a = space_a->consumer;
        keep_b = space_b->consumer;

        scene_host.merge_key_masks(&global_spaces);
        REQUIRE(global_spaces["a"].mask->selected(1));
        REQUIRE(global_spaces["b"].mask->selected(2));
    });

    SharedMetalUploadGate gate(*backend, scene_host);
    std::unique_ptr<caliper_ui::UiPanelHost> panel_a;
    std::unique_ptr<caliper_ui::UiPanelHost> panel_b;
    offscreen->with_context([&] {
        panel_a = std::make_unique<caliper_ui::UiPanelHost>();
        panel_b = std::make_unique<caliper_ui::UiPanelHost>();
        panel_a->set_scene_provider(&gate);
        panel_b->set_scene_provider(&gate);
        panel_a->set_piece("metal_sync_a", "metal_sync_a", R"luau(
--!strict
return { draw = function(_ctx: UiContext): ()
    if scene.begin("vp_a", 120, 60) then
        scene.finish()
    end
    canvas.begin("candidate", 160, 80)
    canvas.rect_filled(8, 8, 60, 30, 0xFF228844)
    canvas.finish()
    state.set("from_a", 1)
end }
)luau");
        panel_b->set_piece("metal_sync_b", "metal_sync_b", R"luau(
--!strict
return { draw = function(_ctx: UiContext): ()
    if scene.begin("vp_b", 120, 60) then
        scene.finish()
    end
    ui.text("Panel B")
    state.set("from_b", 1)
end }
)luau");
    });

    caliper_ui::UiFrameInput input_a;
    input_a.panel_id = "panel_a";
    input_a.bound_sources = {{"texture", "texture", caliper::SourceState::ready, 4}};
    input_a.key_spaces = global_spaces;
    caliper_ui::UiFrameInput input_b;
    input_b.panel_id = "panel_b";
    input_b.key_spaces = global_spaces;

    auto draw_both = [&](bool run_b) {
        Pool frame_pool;
        caliper_ui::UiPanelDrawOutput out_a;
        caliper_ui::UiPanelDrawOutput out_b;
        std::vector<std::uint8_t> rgba;
        std::string why;
        REQUIRE_MESSAGE(offscreen->render_step(1.0f / 60.0f, nullptr, [&](const ImRect& area) {
            scene_host.set_key_spaces(&input_a.key_spaces);
            out_a = panel_a->draw(
                ImVec2(area.Min.x + 10, area.Min.y + 10),
                ImVec2(area.Min.x + 360, area.Min.y + 300),
                input_a, caliper_ui::sternbild_ui_look());
            scene_host.set_key_spaces(nullptr);
            if (run_b) {
                scene_host.set_key_spaces(&input_b.key_spaces);
                out_b = panel_b->draw(
                    ImVec2(area.Min.x + 380, area.Min.y + 10),
                    ImVec2(area.Min.x + 760, area.Min.y + 300),
                    input_b, caliper_ui::sternbild_ui_look());
                scene_host.set_key_spaces(nullptr);
            }
        }, &rgba, &why), why);
        return std::pair{std::move(out_a), std::move(out_b)};
    };

    // Frame 1: Panel A mutates "a" -> key 5 while holding upload; rolls back immediately so
    // Panel B draws on the SAME UiSceneHost with zero error card and commits clearing "b".
    gate.upload_ready = false;
    gate.mutate_a_on_viewport = true;
    gate.mutate_b_on_viewport = true;
    gate.target_key_a = 5;
    auto [a1, b1] = draw_both(true);
    REQUIRE(a1.loading);
    const auto b1_err = b1.error;
    CHECK_MESSAGE(b1_err.ok(), b1_err.message);
    CHECK_FALSE(b1.error_card);

    // Merge while Panel A is still waiting: "a" stays rolled back (key 1), "b" gets Panel B's clear!
    offscreen->with_context([&] { scene_host.merge_key_masks(&global_spaces); });
    CHECK(global_spaces["a"].mask->selected(1));
    CHECK_FALSE(global_spaces["a"].mask->selected(5));
    CHECK(global_spaces["b"].mask->count == 0);

    // Frame 2: Clean promotion of Panel A re-applies "a" -> key 5 without clobbering Panel B's "b".
    input_a.key_spaces = global_spaces;
    gate.upload_ready = true;
    auto [a2, _b2] = draw_both(false);
    REQUIRE_FALSE(a2.loading);
    CHECK(a2.state_writes.size() == 1);
    offscreen->with_context([&] { scene_host.merge_key_masks(&global_spaces); });
    CHECK(global_spaces["a"].mask->selected(5));
    CHECK(global_spaces["b"].mask->count == 0);

    // Frame 3-4: Stale promotion — Panel A mutates "a" -> key 8 while holding upload,
    // external edit changes "a" -> key 9 before promotion; stale Panel A discards key 8.
    input_a.source_revision = 2;
    input_a.key_spaces = global_spaces;
    gate.upload_ready = false;
    gate.mutate_a_on_viewport = true;
    gate.target_key_a = 8;
    auto [a3, _b3] = draw_both(false);
    REQUIRE(a3.loading);
    offscreen->with_context([&] { scene_host.merge_key_masks(&global_spaces); });
    CHECK(global_spaces["a"].mask->selected(5));

    // External GPU edit updates "a" to key 9 before Panel A promotes.
    offscreen->with_context([&] {
        auto* masks = scene_host.ensure_key_masks();
        REQUIRE(masks != nullptr);
        run_gpu_pick_op(*backend, *masks, "a", 32, 3u, 9u);
        scene_host.merge_key_masks(&global_spaces);
    });
    REQUIRE(global_spaces["a"].mask->selected(9));

    input_a.key_spaces = global_spaces;
    gate.upload_ready = true;
    auto [a4, _b4] = draw_both(false);
    REQUIRE_FALSE(a4.loading);
    CHECK(a4.state_writes.empty());
    offscreen->with_context([&] { scene_host.merge_key_masks(&global_spaces); });
    CHECK(global_spaces["a"].mask->selected(9));
    CHECK_FALSE(global_spaces["a"].mask->selected(8));

    offscreen->with_context([&] {
        panel_a->set_scene_provider(nullptr);
        panel_b->set_scene_provider(nullptr);
        panel_a.reset();
        panel_b.reset();
        scene_host.reset();
    });
}

TEST_CASE("ui_scene_host: synchronous held upload rolls back mirrored CPU picks and hover without leak or self-conflict (R3-F1)") {
    Pool pool;
    auto* offscreen = canvas();
    if (!offscreen) {
        MESSAGE("Skipping Metal R3-F1 synchronous mirror rollback test: no Metal device");
        return;
    }
    auto backend = caliper_gfx::make_metal_backend(offscreen->native_device(), offscreen->native_queue());
    REQUIRE(backend != nullptr);
    REQUIRE(offscreen->resize(800, 420));

    caliper_live_views::UiSceneHost scene_host;
    std::shared_ptr<const int> keep_a;
    std::shared_ptr<const int> keep_b;
    std::map<std::string, caliper_ui::UiKeySpaceSnapshot> global_spaces;

    offscreen->with_context([&] {
        scene_host.set_backend(backend.get(), caliper_gfx::shaders::kMetalPrograms);
        auto* masks = scene_host.ensure_key_masks();
        REQUIRE(masks != nullptr);
        run_gpu_pick_op(*backend, *masks, "a", 32, 3u, 1u);
        run_gpu_pick_op(*backend, *masks, "b", 32, 3u, 2u);
        auto* space_a = masks->ensure("a", 32);
        auto* space_b = masks->ensure("b", 32);
        REQUIRE(space_a != nullptr);
        REQUIRE(space_b != nullptr);
        keep_a = space_a->consumer;
        keep_b = space_b->consumer;
        scene_host.merge_key_masks(&global_spaces);
        REQUIRE(global_spaces["a"].mask->selected(1));
        REQUIRE(global_spaces["a"].mask->hovered == 1u);
        REQUIRE(global_spaces["b"].mask->selected(2));
    });

    SharedMetalUploadGate gate(*backend, scene_host);
    std::unique_ptr<caliper_ui::UiPanelHost> panel_a;
    std::unique_ptr<caliper_ui::UiPanelHost> panel_b;
    offscreen->with_context([&] {
        panel_a = std::make_unique<caliper_ui::UiPanelHost>();
        panel_b = std::make_unique<caliper_ui::UiPanelHost>();
        panel_a->set_scene_provider(&gate);
        panel_b->set_scene_provider(&gate);
        panel_a->set_piece("r3f1_a", "r3f1_a", R"luau(
--!strict
return { draw = function(_ctx: UiContext): ()
    local cur_a = picks.selection("a")
    local cur_b = picks.selection("b")
    local had_a = if cur_a then 1 else 0
    local had_b = if cur_b then 1 else 0
    picks.select({ key = 7, space = "a" })
    picks.select({ clear = true, space = "b" })
    picks.hover({ key = 11, space = "a" })
    canvas.begin("candidate", 160, 80)
    canvas.rect_filled(8, 8, 60, 30, 0xFF228844)
    canvas.finish()
    state.set("from_a", had_a * 10 + had_b)
    cmd.run("run.eval", { tag = "r3f1" })
end }
)luau");
        panel_b->set_piece("r3f1_b", "r3f1_b", R"luau(
--!strict
return { draw = function(_ctx: UiContext): ()
    local a_sel = picks.is_selected(1, "a")
    local a_leaked = picks.is_selected(7, "a")
    local b_sel = picks.is_selected(2, "b")
    local a_hov = picks.hovered("a")
    local hov_clean = (a_hov == nil) or (a_hov.key ~= 11)
    ui.text("Panel B")
    state.set("b_saw_clean", if (a_sel and not a_leaked and b_sel and hov_clean) then 1 else 0)
end }
)luau");
    });

    caliper_ui::UiFrameInput input_a;
    input_a.panel_id = "panel_a";
    input_a.bound_sources = {{"texture", "texture", caliper::SourceState::ready, 4}};
    input_a.key_spaces = global_spaces;

    caliper_ui::UiFrameInput input_b;
    input_b.panel_id = "panel_b";
    input_b.key_spaces = global_spaces;

    // Frame 1: Panel A calls picks.select / picks.select(clear) / picks.hover on active GPU spaces
    // while entering wait_for_sources. Key-mask frame MUST roll back unconditionally so sibling
    // Panel B and merge_key_masks observe zero leaked selections or hovers.
    gate.upload_ready = false;
    caliper_ui::UiPanelDrawOutput a1;
    caliper_ui::UiPanelDrawOutput b1;
    std::shared_ptr<const caliper_pick::MaskSnapshot> mid_a;
    std::shared_ptr<const caliper_pick::MaskSnapshot> mid_b;
    {
        Pool frame_pool;
        std::vector<std::uint8_t> rgba;
        std::string why;
        REQUIRE_MESSAGE(offscreen->render_step(1.0f / 60.0f, nullptr, [&](const ImRect& area) {
            gate.hold_uploads = true;
            scene_host.set_key_spaces(&input_a.key_spaces);
            a1 = panel_a->draw(
                ImVec2(area.Min.x + 10, area.Min.y + 10),
                ImVec2(area.Min.x + 360, area.Min.y + 300),
                input_a, caliper_ui::sternbild_ui_look());
            scene_host.set_key_spaces(nullptr);

            mid_a = scene_host.key_mask_snapshot("a");
            mid_b = scene_host.key_mask_snapshot("b");

            // Sibling panel draws on the same frame against merged shared host masks.
            gate.hold_uploads = false;
            auto sibling_spaces = global_spaces;
            scene_host.merge_key_masks(&sibling_spaces);
            input_b.key_spaces = sibling_spaces;
            scene_host.set_key_spaces(&input_b.key_spaces);
            b1 = panel_b->draw(
                ImVec2(area.Min.x + 380, area.Min.y + 10),
                ImVec2(area.Min.x + 760, area.Min.y + 300),
                input_b, caliper_ui::sternbild_ui_look());
            scene_host.set_key_spaces(nullptr);
            gate.hold_uploads = true;
        }, &rgba, &why), why);
    }

    REQUIRE(a1.loading);
    CHECK(a1.pick_writes.empty());
    CHECK(a1.hover_writes.empty());
    CHECK(a1.state_writes.empty());
    CHECK(a1.commands.empty());
    REQUIRE(mid_a != nullptr);
    REQUIRE(mid_b != nullptr);
    CHECK(mid_a->selected(1));
    CHECK_FALSE(mid_a->selected(7));
    CHECK(mid_a->hovered == 1u);
    CHECK(mid_b->selected(2));
    CHECK(mid_b->count == 1u);

    CHECK_MESSAGE(b1.error.ok(), b1.error.message);
    CHECK_FALSE(b1.error_card);
    CHECK_FALSE(b1.loading);
    REQUIRE(b1.state_writes.size() == 1);
    CHECK(b1.state_writes.front().id == "b_saw_clean");
    CHECK(b1.state_writes.front().value == 1);

    offscreen->with_context([&] { scene_host.merge_key_masks(&global_spaces); });
    REQUIRE(global_spaces["a"].mask != nullptr);
    REQUIRE(global_spaces["b"].mask != nullptr);
    CHECK(global_spaces["a"].mask->selected(1));
    CHECK_FALSE(global_spaces["a"].mask->selected(7));
    CHECK(global_spaces["a"].mask->hovered == 1u);
    CHECK(global_spaces["b"].mask->selected(2));
    CHECK(global_spaces["b"].mask->count == 1u);

    // Frame 2: Clean promotion passes global_spaces into input_a.key_spaces.
    // Because Frame 1 rolled back cleanly, filter_published_outputs has zero self-conflict
    // and publishes all pick_writes, hover_writes, state_writes, and commands.
    input_a.key_spaces = global_spaces;
    gate.upload_ready = true;
    caliper_ui::UiPanelDrawOutput a2;
    {
        Pool frame_pool;
        std::vector<std::uint8_t> rgba;
        std::string why;
        REQUIRE_MESSAGE(offscreen->render_step(1.0f / 60.0f, nullptr, [&](const ImRect& area) {
            scene_host.set_key_spaces(&input_a.key_spaces);
            a2 = panel_a->draw(
                ImVec2(area.Min.x + 10, area.Min.y + 10),
                ImVec2(area.Min.x + 360, area.Min.y + 300),
                input_a, caliper_ui::sternbild_ui_look());
            scene_host.set_key_spaces(nullptr);
        }, &rgba, &why), why);
    }

    REQUIRE_FALSE(a2.loading);
    REQUIRE(a2.pick_writes.size() == 2);
    CHECK(a2.pick_writes[0].space == "a");
    CHECK_FALSE(a2.pick_writes[0].clear);
    CHECK(a2.pick_writes[0].fields.value("key", -1) == 7);
    CHECK(a2.pick_writes[1].space == "b");
    CHECK(a2.pick_writes[1].clear);

    REQUIRE(a2.hover_writes.size() == 1);
    CHECK(a2.hover_writes[0].space == "a");
    CHECK_FALSE(a2.hover_writes[0].clear);
    REQUIRE(a2.hover_writes[0].pick.has_value());
    REQUIRE(a2.hover_writes[0].pick->key.has_value());
    CHECK(a2.hover_writes[0].pick->key->as_int() == 11);

    REQUIRE(a2.state_writes.size() == 1);
    CHECK(a2.state_writes[0].id == "from_a");
    REQUIRE(a2.commands.size() == 1);
    CHECK(a2.commands[0].name == "run.eval");
    CHECK(a2.commands_queued == 1u);

    offscreen->with_context([&] {
        panel_a->set_scene_provider(nullptr);
        panel_b->set_scene_provider(nullptr);
        panel_a.reset();
        panel_b.reset();
        scene_host.reset();
    });
}

TEST_CASE("key_masks: non-blocking async readback captures, rolls back, restores GPU selection, and enforces capture lifetime (R3-F2)") {
    Pool pool;
    auto* offscreen = canvas();
    if (!offscreen) {
        MESSAGE("Skipping Metal R3-F2 non-blocking KeyMasks test: no Metal device");
        return;
    }
    auto backend = caliper_gfx::make_metal_backend(offscreen->native_device(), offscreen->native_queue());
    REQUIRE(backend != nullptr);

    constexpr std::uint64_t kMaskBytes =
        ((16ull + (caliper_pick::kMaskKeysMax / 32ull) * 4ull + 255ull) / 256ull) * 256ull;

    offscreen->with_context([&] {
        caliper_draw::KeyMasks masks(*backend, caliper_gfx::shaders::kMetalPrograms, /*allow_blocking=*/false);
        auto wait_and_poll = [&](std::uint64_t frame) {
            const auto fence = backend->submit(caliper_gfx::Frame{});
            REQUIRE(fence != 0);
            REQUIRE(backend->wait(fence));
            masks.poll(frame);
        };

        // Initial GPU selection on "a": key 1. Queue async readback so sp->pending is already in flight.
        run_gpu_pick_op(*backend, masks, "a", 32, 3u, 1u);
        auto* sp = masks.ensure("a", 32);
        REQUIRE(sp != nullptr);
        const auto keep = sp->consumer;
        masks.readback(1);
        REQUIRE(sp->pending);
        REQUIRE(masks.pending());

        // Begin frame, mutate GPU selection -> key 5 while sp->pending is still in flight,
        // and capture directly on GPU without waiting for CPU readback.
        REQUIRE(masks.begin_frame());
        run_gpu_pick_op(*backend, masks, "a", 32, 3u, 5u);
        CHECK(masks.mutated_selection_spaces() == std::set<std::string>{"a"});
        // An async readback call while sp->pending is in flight cannot expose key 5 in snapshot.
        masks.readback(2);
        CHECK_FALSE(masks.snapshot("a")->selected(5));

        const auto mem_before_capture = masks.memory_bytes();
        auto capture = masks.capture_selection("a");
        REQUIRE(capture != nullptr);
        CHECK(masks.has_capture(capture));
        CHECK(masks.memory_bytes() == mem_before_capture + kMaskBytes);

        // Roll back frame: GPU buffer restores key 1, stale pending readback is released,
        // and captured buffer remains accounted in memory_bytes() until promoted or discarded.
        masks.finish_frame(false);
        CHECK(masks.mutated_selection_spaces().empty());
        CHECK(masks.has_capture(capture));
        const auto mem_after_rollback = masks.memory_bytes();
        CHECK(mem_after_rollback >= kMaskBytes * 2ull);

        masks.readback(3);
        wait_and_poll(4);
        REQUIRE(masks.snapshot("a") != nullptr);
        CHECK(masks.snapshot("a")->selected(1));
        CHECK_FALSE(masks.snapshot("a")->selected(5));
        CHECK(masks.snapshot("a")->count == 1u);

        // While captured selection waits, run a concurrent GPU hover (op 2 -> key 9) and leave an
        // outdated async readback in flight to verify apply_captured_selection cancels sp->pending
        // and preserves offset 0 hover.
        run_gpu_pick_op(*backend, masks, "a", 32, 2u, 9u);
        masks.readback(5);
        REQUIRE(sp->pending);

        const auto mem_before_apply = masks.memory_bytes();
        REQUIRE(masks.apply_captured_selection("a", capture));
        CHECK_FALSE(masks.has_capture(capture));
        CHECK_FALSE(sp->pending);
        CHECK(masks.memory_bytes() < mem_before_apply);
        // Re-applying a consumed capture is a safe no-op returning false.
        CHECK_FALSE(masks.apply_captured_selection("a", capture));

        masks.readback(6);
        wait_and_poll(7);
        REQUIRE(masks.snapshot("a") != nullptr);
        CHECK(masks.snapshot("a")->selected(5));
        CHECK_FALSE(masks.snapshot("a")->selected(1));
        CHECK(masks.snapshot("a")->count == 1u);
        CHECK(masks.snapshot("a")->hovered == 9u);

        // RAII discard releases captured GPU buffer immediately when the Capture token drops.
        const auto mem_idle = masks.memory_bytes();
        {
            auto discarded = masks.capture_selection("a");
            REQUIRE(discarded != nullptr);
            CHECK(masks.has_capture(discarded));
            CHECK(masks.memory_bytes() == mem_idle + kMaskBytes);
        }
        CHECK(masks.memory_bytes() == mem_idle);

        // Outlive-owner safety and cross-owner rejection: dropping a Capture after its KeyMasks
        // owner is destroyed is a safe no-op with zero use-after-free.
        caliper_draw::KeyMasks::Capture dangling;
        {
            caliper_draw::KeyMasks temp(*backend, caliper_gfx::shaders::kMetalPrograms, /*allow_blocking=*/false);
            run_gpu_pick_op(*backend, temp, "a", 32, 3u, 3u);
            dangling = temp.capture_selection("a");
            REQUIRE(dangling != nullptr);
            CHECK_FALSE(masks.has_capture(dangling));
            CHECK_FALSE(masks.apply_captured_selection("a", dangling));
        }
        CHECK_FALSE(masks.has_capture(dangling));
        CHECK_FALSE(masks.apply_captured_selection("a", dangling));
        dangling.reset();
    });
}

TEST_CASE("ui_scene_host: concurrent CPU hover and GPU hover survive held upload GPU selection promotion (R3-F3)") {
    Pool pool;
    auto* offscreen = canvas();
    if (!offscreen) {
        MESSAGE("Skipping Metal R3-F3 concurrent hover survival test: no Metal device");
        return;
    }
    auto backend = caliper_gfx::make_metal_backend(offscreen->native_device(), offscreen->native_queue());
    REQUIRE(backend != nullptr);
    REQUIRE(offscreen->resize(800, 420));

    caliper_live_views::UiSceneHost scene_host;
    std::shared_ptr<const int> keep_a;
    std::map<std::string, caliper_ui::UiKeySpaceSnapshot> global_spaces;

    offscreen->with_context([&] {
        scene_host.set_backend(backend.get(), caliper_gfx::shaders::kMetalPrograms);
        auto* masks = scene_host.ensure_key_masks();
        REQUIRE(masks != nullptr);
        run_gpu_pick_op(*backend, *masks, "a", 32, 3u, 1u);
        auto* space_a = masks->ensure("a", 32);
        REQUIRE(space_a != nullptr);
        keep_a = space_a->consumer;
        scene_host.merge_key_masks(&global_spaces);
        REQUIRE(global_spaces["a"].mask->selected(1));
    });

    SharedMetalUploadGate gate(*backend, scene_host);
    std::unique_ptr<caliper_ui::UiPanelHost> panel_a;
    offscreen->with_context([&] {
        panel_a = std::make_unique<caliper_ui::UiPanelHost>();
        panel_a->set_scene_provider(&gate);
        panel_a->set_piece("r3f3_a", "r3f3_a", R"luau(
--!strict
return { draw = function(_ctx: UiContext): ()
    if scene.begin("vp_a", 120, 60) then
        scene.finish()
    end
    canvas.begin("candidate", 160, 80)
    canvas.rect_filled(8, 8, 60, 30, 0xFF228844)
    canvas.finish()
    state.set("from_a", 1)
end }
)luau");
    });

    caliper_ui::UiFrameInput input_a;
    input_a.panel_id = "panel_a";
    input_a.bound_sources = {{"texture", "texture", caliper::SourceState::ready, 4}};
    input_a.key_spaces = global_spaces;

    auto draw_panel = [&] {
        Pool frame_pool;
        caliper_ui::UiPanelDrawOutput out_a;
        std::vector<std::uint8_t> rgba;
        std::string why;
        REQUIRE_MESSAGE(offscreen->render_step(1.0f / 60.0f, nullptr, [&](const ImRect& area) {
            scene_host.set_key_spaces(&input_a.key_spaces);
            out_a = panel_a->draw(
                ImVec2(area.Min.x + 10, area.Min.y + 10),
                ImVec2(area.Min.x + 360, area.Min.y + 300),
                input_a, caliper_ui::sternbild_ui_look());
            scene_host.set_key_spaces(nullptr);
        }, &rgba, &why), why);
        return out_a;
    };

    // Subcase A: Concurrent CPU hover (at key 45, also exercising offset 8 capacity growth)
    // updates offset 0 while panel_a's GPU selection capture (key 5) waits in wait_for_sources.
    gate.upload_ready = false;
    gate.mutate_a_on_viewport = true;
    gate.target_key_a = 5;
    const auto wait_a1 = draw_panel();
    REQUIRE(wait_a1.loading);
    offscreen->with_context([&] { scene_host.merge_key_masks(&global_spaces); });
    REQUIRE(global_spaces["a"].mask->selected(1));
    REQUIRE_FALSE(global_spaces["a"].mask->selected(5));

    caliper_ui::UiPickData cpu_hover;
    cpu_hover.space = "a";
    cpu_hover.key = caliper_ui::UiPickKey::from_int(45);
    global_spaces["a"].hovered = cpu_hover;
    global_spaces["a"].hover_seq = 1;
    global_spaces["a"].hover_gpu = false;

    input_a.key_spaces = global_spaces;
    gate.upload_ready = true;
    const auto promote_a1 = draw_panel();
    REQUIRE_FALSE(promote_a1.loading);
    CHECK(promote_a1.state_writes.size() == 1);

    offscreen->with_context([&] { scene_host.merge_key_masks(&global_spaces); });
    REQUIRE(global_spaces["a"].mask != nullptr);
    CHECK(global_spaces["a"].mask->hovered == 45u);
    CHECK(global_spaces["a"].mask->capacity >= 46u);
    CHECK(global_spaces["a"].mask->selected(5));
    CHECK_FALSE(global_spaces["a"].mask->selected(1));
    CHECK(global_spaces["a"].mask->count == 1u);

    // Subcase B: Concurrent GPU hover (operation 2 -> key 12) updates offset 0 without
    // an intervening readback while panel_a's GPU selection capture (key 8) waits.
    input_a.source_revision = 2;
    input_a.key_spaces = global_spaces;
    gate.upload_ready = false;
    gate.mutate_a_on_viewport = true;
    gate.target_key_a = 8;
    const auto wait_a2 = draw_panel();
    REQUIRE(wait_a2.loading);

    offscreen->with_context([&] {
        auto* masks = scene_host.ensure_key_masks();
        REQUIRE(masks != nullptr);
        run_gpu_pick_op(*backend, *masks, "a", 32, 2u, 12u);
    });

    input_a.key_spaces = global_spaces;
    gate.upload_ready = true;
    const auto promote_a2 = draw_panel();
    REQUIRE_FALSE(promote_a2.loading);
    CHECK(promote_a2.state_writes.size() == 1);

    offscreen->with_context([&] { scene_host.merge_key_masks(&global_spaces); });
    REQUIRE(global_spaces["a"].mask != nullptr);
    CHECK(global_spaces["a"].mask->hovered == 12u);
    CHECK(global_spaces["a"].mask->selected(8));
    CHECK_FALSE(global_spaces["a"].mask->selected(5));
    CHECK(global_spaces["a"].mask->count == 1u);

    offscreen->with_context([&] {
        panel_a->set_scene_provider(nullptr);
        panel_a.reset();
        scene_host.reset();
    });
}
#endif
