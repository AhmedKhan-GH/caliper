// The blueprint runtime tests of scene entities: offscreen captures and picks
// (design/instrument-interface.md, Scene Entities, Pick Fields and Data Box).
//
// A scene panel draws a surface with a hole, a loss line on the back wall of its data box and
// points, from resolved arrays given by hand, into the scene view that the panel owns on the
// offscreen canvas's device. The tests check what the entities build, that the wide flat box
// fills the panel's width, that a pick at the pixel of a known cell gives its row and column,
// and that the starting camera of view_camera and of a saved view applies.
// CALIPER_BLUEPRINT_TEST_DUMP=<folder> keeps each picture.
#include <doctest/doctest.h>

#include "../../env_gen.h"
#include "blueprint_runtime/blueprint_entities.h"
#include "blueprint_runtime/blueprint_offscreen.h"
#include "blueprint_runtime/blueprint_runtime.h"
#include "blueprint_runtime/component_kit.h"
#include "ui_piece/ui_imgui_internal.h"
#include "ui_piece/ui_piece_input.h"

#include "export_service.h"
#include <caliper/embed.h>
#if defined(__APPLE__)
#include "gfx/metal_backend.h"
#include "gfx/shaders/generated/programs_metal.h"
#endif
#include "live/live_scene.h"
#include "live/live_views_scene.h"
#include "net/wire.h"
#include "scene/camera.h"

#include "blueprint_test_canvas.h"
#include "blueprint_test_data.h"
#include "blueprint_test_workspace.h"

#include "catalog_providers/catalog_providers.h"

#include <caliper/live.h>
#include <caliper_builder/commands/journal.h>
#include <caliper_builder/session/events.h>
#include <caliper_builder/session/history.h>
#include <caliper_builder/session/run_control.h>
#include <caliper_builder/session/session.h>
#include <caliper_builder/session/values.h>
#include <caliper_builder/programs/pieces.h>

#include "draw/draw_runtime.h"
#include "gfx/recording_backend.h"
#include "../../../../tests/gfx/example_pieces.h"   // the attention arcs piece and its resources
#include "../../../../tests/ui_piece/test_clock.h"

#include <algorithm>
#include <array>
#include <cfloat>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <functional>
#include <limits>
#include <variant>
#include <map>
#include <memory>
#include <cstdlib>
#include <string>
#include <thread>
#include <vector>

using namespace blueprint_test;
using caliper_builder::EntityData;
using caliper_host::EntityScene;
using caliper_host::BlueprintOffscreen;
using caliper_host::BlueprintPanelSource;
using caliper_host::BlueprintLayoutPanel;
using caliper_host::BlueprintRuntime;

namespace {

constexpr int kRows = 128, kCols = 16;

const char* const kBlueprint = R"(caliper_blueprint = 4
[[source]]
id = "act"
catalog = "live:act"
[[source]]
id = "loss"
catalog = "metrics"
[[source]]
id = "marks"
catalog = "live:marks"
[[panel]]
id = "world"
primitive = "scene"
title = "Activation Terrain"
options = { up = "+z" }
[[panel.entity]]
path = "terrain"
draw = "surface"
bind = "act"
options = { colormap = "viridis" }
[[panel.entity]]
path = "loss"
draw = "lines"
bind = { x = "loss.step", z = "loss.value" }
options = { mode = "strip", y = "max", own = ["z"], width_px = 2.0 }
[[panel.entity]]
path = "marks"
draw = "points"
bind = "marks"
options = { colormap = "magma", size_px = 6.0 }
)";

double height_at(int r, int c) {
    if (r >= 84 && r < 96 && c >= 1 && c < 6) return NAN;   // the hole, on the slope that faces the camera
    return 1.2 + 0.8 * std::sin(r / 14.0) * std::cos(c / 3.0) + r / 160.0;
}

// The resolved arrays of the three entities, as the resolver gives them for a panel with entities.
PanelData world_data(int rows = kRows) {
    PanelData d;
    d.panel = "world";
    d.primitive = blueprint::Primitive::scene;
    std::vector<float> h(static_cast<size_t>(rows) * kCols);
    std::vector<float> x(static_cast<size_t>(rows));
    for (int r = 0; r < rows; ++r) {
        x[size_t(r)] = float(r * 16);
        for (int c = 0; c < kCols; ++c) h[size_t(r) * kCols + size_t(c)] = float(height_at(r, c));
    }
    EntityData terrain;
    terrain.path = "terrain";
    terrain.generation = 1;
    terrain.slots = {f32("height", "act", {rows, kCols}, h), f32("x", "act", {rows}, x)};
    // The rows come from a window: their steps travel with the height.
    terrain.slots[0].steps = f32("steps", "act", {rows}, x).tensor;
    std::vector<double> step, loss;
    for (int r = 0; r < rows; ++r) {
        step.push_back(r * 16.0);
        loss.push_back(2.0 * std::exp(-r / 40.0) + 0.2);
    }
    EntityData line;
    line.path = "loss";
    line.generation = 1;
    line.slots = {column("x", "loss.step", step), column("z", "loss.value", loss)};
    std::vector<float> pos, val;
    for (int k = 0; k < 24; ++k) {
        const int r = (k * 37) % rows, c = (k * 5) % kCols;
        const double hh = std::isfinite(height_at(r, c)) ? height_at(r, c) : 1.0;
        pos.insert(pos.end(), {float(r * 16), float(c), float(hh + 0.15)});
        val.push_back(float(k));
    }
    EntityData marks;
    marks.path = "marks";
    marks.generation = 1;
    marks.slots = {f32("positions", "marks", {24, 3}, pos), f32("values", "marks", {24}, val)};
    d.entities = {terrain, line, marks};
    d.generation = 1;
    return d;
}

struct Source : BlueprintPanelSource {
    int rows = kRows;
    uint64_t rev = 1;
    PanelData resolve(const blueprint::Blueprint&, std::string_view) override { return world_data(rows); }
    uint64_t revision() const override { return rev; }
    uint64_t generation(const blueprint::Blueprint&, std::string_view) override { return 1; }
};

struct Events : caliper_builder::EventSink {
    std::vector<caliper_builder::Event> got;
    std::uint64_t push(caliper_builder::Event e) override {
        got.push_back(std::move(e));
        return got.size();
    }
};

// The runtime's scene layer on the canvas's own device and queue.
BlueprintRuntime::SceneLayer canvas_layer(BlueprintOffscreen* c) {
    return [c](std::unique_ptr<caliper_gfx::Backend>* owned, caliper_gfx::Backend** gfx,
               const caliper_gfx::ProgramDesc** programs, std::string* why) {
#if defined(__APPLE__)
        *owned = caliper_gfx::make_metal_backend(c->native_device(), c->native_queue());
        if (!*owned) {
            *why = "no Metal backend";
            return false;
        }
        *gfx = owned->get();
        *programs = caliper_gfx::shaders::kMetalPrograms;
        return true;
#else
        (void)c;
        (void)owned;
        (void)gfx;
        (void)programs;
        *why = "the scene layer of these tests is Metal's";
        return false;
#endif
    };
}

void dump(const Image& img, const char* name) {
    if (const char* dir = std::getenv(caliper_env::kBlueprintTestDump); dir && *dir && !img.px.empty())
        caliper_host::export_write_png_atomic(std::string(dir) + "/" + name, img.px.data(), uint32_t(img.w),
                                              uint32_t(img.h));
}

// Pixels of colour, not grey: the colormapped surface, line and points.
bool colourful(uint32_t p) {
    const int r = p & 0xff, g = (p >> 8) & 0xff, b = (p >> 16) & 0xff;
    return std::abs(r - g) > 24 || std::abs(g - b) > 24 || std::abs(r - b) > 24;
}

}  // namespace

TEST_CASE("entities: a surface with a hole, a line on the back wall and points build in their data box") {
    const blueprint::Blueprint s = parse(kBlueprint);
    const EntityScene scene = caliper_host::build_entity_scene(s.panels[0], world_data());
    REQUIRE(scene.draws.size() == 3);
    const caliper_host::EntityDraw& t = scene.draws[0];
    CHECK(t.path == "blueprint/terrain");
    CHECK_FALSE(t.error);
    CHECK(t.rows == kRows);
    CHECK(t.cols == kCols);
    // Two triangles a cell, without the 12 x 5 vertices of the hole and the cells that touch them.
    int holes = 0;
    for (int r = 0; r + 1 < kRows; ++r)
        for (int c = 0; c + 1 < kCols; ++c)
            holes += !std::isfinite(height_at(r, c)) || !std::isfinite(height_at(r + 1, c)) ||
                     !std::isfinite(height_at(r, c + 1)) || !std::isfinite(height_at(r + 1, c + 1));
    CHECK(t.indices.size() == size_t(((kRows - 1) * (kCols - 1) - holes) * 6));
    // The box: 2,032 steps by 15 tokens by about 2 norm units is a strip; auto keeps every side
    // at least a quarter of the longest, which is 2 scene units.
    CHECK(scene.box.half[0] == doctest::Approx(1.0));
    CHECK(scene.box.half[1] == doctest::Approx(0.25));
    CHECK(scene.box.half[2] == doctest::Approx(0.25));
    CHECK(scene.box.lo[0] == doctest::Approx(0.0));
    CHECK(scene.box.hi[0] == doctest::Approx(2032.0));
    // The loss line stands on the back wall (y = max) and spans the box's height by its own range.
    const caliper_host::EntityDraw& l = scene.draws[1];
    CHECK_FALSE(l.error);
    CHECK(l.strip);
    CHECK(l.depth_offset == 1);
    float zlo = 9, zhi = -9;
    for (size_t i = 0; i < l.positions.size(); i += 3) {
        CHECK(l.positions[i + 1] == doctest::Approx(0.25));
        zlo = std::min(zlo, l.positions[i + 2]);
        zhi = std::max(zhi, l.positions[i + 2]);
    }
    CHECK(zlo == doctest::Approx(-0.25));
    CHECK(zhi == doctest::Approx(0.25));
    CHECK(scene.draws[2].colormap == 1);   // magma
    CHECK(scene.draws[2].size_px == 6.0f);
    // Picks give the documented fields in data units.
    const auto pf = caliper_host::entity_pick_fields(scene, "blueprint/terrain", 20 * kCols + 3);
    REQUIRE(pf);
    CHECK(pf->entity == "terrain");
    CHECK(pf->row == 20);
    CHECK(pf->column == 3);
    CHECK(pf->step == 320);
    REQUIRE(pf->position);
    CHECK((*pf->position)[0] == doctest::Approx(320.0));
    CHECK((*pf->position)[2] == doctest::Approx(height_at(20, 3)).epsilon(1e-6));
    REQUIRE(pf->value);
    const auto lp = caliper_host::entity_pick_fields(scene, "blueprint/loss", 7);
    REQUIRE(lp);
    CHECK(lp->index == 7);
    CHECK((*lp->position)[0] == doctest::Approx(112.0));
    CHECK((*lp->position)[2] == doctest::Approx(2.0 * std::exp(-7 / 40.0) + 0.2).epsilon(1e-6));
    CHECK_FALSE(caliper_host::entity_pick_fields(scene, "blueprint/none", 0));
}

TEST_CASE("entities: a wrong shape or a length that differs shows nothing for that entity") {
    const blueprint::Blueprint s = parse(kBlueprint);
    PanelData d = world_data();
    d.entities[0].slots[0] = f32("height", "act", {kRows * kCols}, std::vector<float>(kRows * kCols, 1.0f));
    d.entities[1].slots[1] = column("z", "loss.value", std::vector<double>(5, 1.0));
    const EntityScene scene = caliper_host::build_entity_scene(s.panels[0], d);
    CHECK(scene.draws[0].error.code == "entity.shape");
    CHECK(scene.draws[1].error.code == "entity.length");
    CHECK_FALSE(scene.draws[2].error);
}

TEST_CASE("entities: the scene panel opens with its wide box framed, and a pick at a cell gives its row and column") {
    BlueprintOffscreen* c = canvas();
    if (!c || !c->native_device()) return;
    Source source;
    Events events;
    const blueprint::Blueprint s = parse(kBlueprint);
    std::unique_ptr<BlueprintRuntime> rt;
    c->with_context([&] { rt = std::make_unique<BlueprintRuntime>(c->textures()); });
    rt->set_scene_layer(canvas_layer(c));
    rt->set_source(&source);
    rt->set_instruments(&events, nullptr);
    rt->set_blueprint(s);
    const int W = 1200, H = 520;
    Image img = render(W, H, [&](const ImRect& area) { rt->draw(area, c->look()); }, 4);
    dump(img, "entities-terrain-framed.png");
    REQUIRE(rt->layout().panels.size() == 1);
    const BlueprintLayoutPanel& lp = rt->layout().panels[0];
    caliper_live_views::SceneView* view = rt->entity_view("world");
    REQUIRE(view != nullptr);
    CHECK(view->notes().empty());
    CHECK(view->counts().entities == 4);   // three entities and the walls of the box
    CHECK(view->box_fit());
    CHECK(view->fitted());
    // The picture covers most of the panel's width: the box is framed, not a strip in its middle.
    // The box and its walls (anything brighter than the ground) span most of the width, and the
    // coloured entities most of that.
    const auto n = img.count(colourful, int(lp.rect.x), int(lp.rect.y), int(lp.rect.right()), int(lp.rect.bottom()));
    REQUIRE(n.n > 2000);
    const int top = int(lp.rect.y) + 30;   // below the panel's title strip
    const uint32_t ground = img.rgb(int(lp.rect.x) + 4, int(lp.rect.bottom()) - 4);
    auto lit = [&](uint32_t p) {
        for (int k = 0; k < 24; k += 8)
            if (std::abs(int((p >> k) & 0xff) - int((ground >> k) & 0xff)) > 20) return true;
        return false;
    };
    int bx0 = W, bx1 = 0, cx0 = W, cx1 = 0, by0 = H, by1 = 0;
    for (int y = top; y < int(lp.rect.bottom()); ++y)
        for (int x = int(lp.rect.x); x < int(lp.rect.right()); ++x) {
            const uint32_t p = img.rgb(x, y);
            if (lit(p)) bx0 = std::min(bx0, x), bx1 = std::max(bx1, x), by0 = std::min(by0, y), by1 = std::max(by1, y);
            if (colourful(p)) cx0 = std::min(cx0, x), cx1 = std::max(cx1, x);
        }
    CHECK(double(bx1 - bx0) > 0.65 * lp.rect.w);
    CHECK(double(by1 - by0) > 0.75 * (lp.rect.bottom() - top));
    CHECK(double(cx1 - cx0) > 0.6 * lp.rect.w);

    // The pixel of cell (row 110, column 1), on the front edge that faces the camera, at the
    // view's camera: a pick there gives that cell.
    const EntityScene& scene = caliper_host::blueprint_scene_content(*rt->entity_scene("world"));
    const caliper_host::EntityDraw& t = scene.draws[0];
    const size_t vi = size_t(110 * kCols + 1);
    const caliper_scene::CameraMatrices cm =
        caliper_scene::camera_matrices(view->effective_camera(), view->tree(), view->width(), view->height());
    REQUIRE(cm.ok);
    double h[4];
    caliper_scene::transform_h(cm.proj * cm.view,
                               {t.positions[vi * 3], t.positions[vi * 3 + 1], t.positions[vi * 3 + 2]}, h);
    const double u = (h[0] / h[3] + 1) * 0.5, v = (1 - h[1] / h[3]) * 0.5;
    REQUIRE(rt->pick_scene("world", float(u), float(v)));
    for (int k = 0; k < 6 && events.got.empty(); ++k)
        render(W, H, [&](const ImRect& area) { rt->draw(area, c->look()); }, 1);
    REQUIRE_FALSE(events.got.empty());
    const nlohmann::json& f = events.got.back().fields;
    CAPTURE(f.dump());
    REQUIRE(f.contains("fields"));
    CHECK(f["fields"]["entity"] == "terrain");
    CHECK(std::abs(f["fields"]["row"].get<int>() - 110) <= 1);
    CHECK(std::abs(f["fields"]["column"].get<int>() - 1) <= 1);
    CHECK(f["fields"]["step"].get<int>() == 16 * f["fields"]["row"].get<int>());
    CHECK(f["fields"].contains("x"));
    CHECK(f["fields"].contains("value"));
    c->with_context([&] { rt.reset(); });
}

TEST_CASE("entities: view_camera and a saved view set the starting camera, and a reset returns to it") {
    BlueprintOffscreen* c = canvas();
    if (!c || !c->native_device()) return;
    Source source;
    std::string text = kBlueprint;
    const std::string opts = R"(options = { up = "+z" })";
    text.replace(text.find(opts), opts.size(),
                 R"(options = { up = "+z", view_camera = "side", views = [{ name = "side", target = [0.0, 0.0, 0.0], distance = 3.2, azimuth = -70.0, elevation = 28.0 }] })");
    const blueprint::Blueprint s = parse(text);
    std::unique_ptr<BlueprintRuntime> rt;
    c->with_context([&] { rt = std::make_unique<BlueprintRuntime>(c->textures()); });
    rt->set_scene_layer(canvas_layer(c));
    rt->set_source(&source);
    rt->set_blueprint(s);
    const Image img = render(900, 520, [&](const ImRect& area) { rt->draw(area, c->look()); }, 4);
    dump(img, "entities-saved-view.png");
    caliper_live_views::SceneView* view = rt->entity_view("world");
    REQUIRE(view != nullptr);
    const auto* o = std::get_if<caliper_scene::Orbit>(&view->camera());
    REQUIRE(o != nullptr);
    CHECK(o->distance == doctest::Approx(3.2));
    CHECK(o->azimuth == doctest::Approx(-70.0 * caliper_scene::kPi / 180.0));
    CHECK(o->elevation == doctest::Approx(28.0 * caliper_scene::kPi / 180.0));
    CHECK(o->up == caliper_scene::Axis::PosZ);
    // The person turns the view; a reset returns to the saved view.
    view->orbit(40.0f, 10.0f);
    CHECK(view->moved());
    view->reset();
    render(900, 520, [&](const ImRect& area) { rt->draw(area, c->look()); }, 2);
    o = std::get_if<caliper_scene::Orbit>(&view->camera());
    REQUIRE(o != nullptr);
    CHECK(o->azimuth == doctest::Approx(-70.0 * caliper_scene::kPi / 180.0));
    CHECK(o->distance == doctest::Approx(3.2));
    c->with_context([&] { rt.reset(); });
}

TEST_CASE("entities: a line that lies on the surface wins by its depth offset, and loses when pushed back") {
    BlueprintOffscreen* c = canvas();
    if (!c || !c->native_device()) return;
    // The ridge of column 8, drawn on the surface itself: x, y and z from the terrain's own data.
    auto ridge_scene = [](int offset) {
        std::string text = kBlueprint;
        const std::string loss = "[[panel.entity]]\npath = \"loss\"";
        text = text.substr(0, text.find(loss));
        text += "[[panel.entity]]\npath = \"ridge\"\ndraw = \"lines\"\nbind = { x = \"loss.step\", y = \"loss.token\", z = "
                "\"loss.value\" }\noptions = { mode = \"strip\", width_px = 3.0, depth_offset = " +
                std::to_string(offset) + " }\n";
        const blueprint::Blueprint s = parse(text);
        PanelData d = world_data();
        std::vector<double> step, token, z;
        for (int r = 0; r < kRows; ++r)
            if (std::isfinite(height_at(r, 8))) {
                step.push_back(r * 16.0);
                token.push_back(8.0);
                z.push_back(height_at(r, 8));
            }
        EntityData ridge;
        ridge.path = "ridge";
        ridge.generation = 1;
        ridge.slots = {column("x", "loss.step", step), column("y", "loss.token", token), column("z", "loss.value", z)};
        d.entities = {d.entities[0], ridge};
        return caliper_host::build_entity_scene(s.panels[0], d);
    };
    auto light = [](uint32_t p) {
        const int r = p & 0xff, g = (p >> 8) & 0xff, b = (p >> 16) & 0xff;
        return r > 190 && g > 190 && b > 190;
    };
    size_t seen[2] = {0, 0};
    const int offsets[2] = {1, -8};
    for (int k = 0; k < 2; ++k) {
        caliper_host::EntityScene scene = ridge_scene(offsets[k]);
        scene.walls = false;
        REQUIRE_FALSE(scene.draws[1].error);
        CHECK(scene.draws[1].depth_offset == offsets[k]);
        std::unique_ptr<caliper_gfx::Backend> gfx;
        caliper_gfx::Backend* backend = nullptr;
        const caliper_gfx::ProgramDesc* programs = nullptr;
        std::string why;
        REQUIRE_MESSAGE(canvas_layer(c)(&gfx, &backend, &programs, &why), why);
        caliper_live_views::SceneView view(*backend, programs);
        REQUIRE_MESSAGE(view.init(&why), why);
        view.set_box_fit(true);
        std::vector<std::string> drawn_paths;
        caliper_host::apply_entity_scene(view, scene, &drawn_paths);
        REQUIRE_MESSAGE(view.render(900, 420, 1.0f, 0xff161616u, &why), why);
        Image img;
        img.w = 900;
        img.h = 420;
        REQUIRE_MESSAGE(view.read_pixels(&img.px, &why), why);
        seen[k] = img.count(light).n;
        if (k == 0) dump(img, "entities-ridge-depth-offset.png");
    }
    MESSAGE("ridge pixels with offset 1: " << seen[0] << ", with offset -8: " << seen[1]);
    CHECK(seen[0] > 400);
    CHECK(seen[0] > 3 * seen[1]);
}

// The entities drawn by the library pieces against the generic draw through the scene view's switch
// (live_scene.h): the surface with its hole and its window's steps by surface@1 over its
// grid, the strip of the loss by path@1, the points by points@1 and the walls of the box by lines@1.
// The pictures agree under the rules of the pieces' match tests (an interior pixel of the pieces'
// IDs within 1 level, as surface@1's match allows, every other pixel within 1 level of a generic
// pixel of its 3 x 3 neighbourhood), and a pick at an interior pixel gives the same entity, item and
// pick fields in both views.
TEST_CASE("entities: the library pieces draw the surface, the path, the points and the walls as generic scene pieces do") {
    BlueprintOffscreen* c = canvas();
    if (!c || !c->native_device()) return;
    const blueprint::Blueprint s = parse(kBlueprint);
    const EntityScene scene = caliper_host::build_entity_scene(s.panels[0], world_data());
    const int W = 640, H = 400;
    struct Drawn {
        std::unique_ptr<caliper_gfx::Backend> gfx;
        caliper_gfx::Backend* backend = nullptr;
        std::unique_ptr<caliper_live_views::SceneView> view;
        Image img;
        std::vector<uint64_t> ids;
    };
    auto draw = [&](bool specialized, Drawn* d) {
        const caliper_gfx::ProgramDesc* programs = nullptr;
        std::string why;
        REQUIRE_MESSAGE(canvas_layer(c)(&d->gfx, &d->backend, &programs, &why), why);
        d->view = std::make_unique<caliper_live_views::SceneView>(*d->backend, programs);
        REQUIRE_MESSAGE(d->view->init(&why), why);
        d->view->set_box_fit(true);
        std::vector<std::string> drawn_paths;
        const std::vector<std::string> paths = {"loss"};
        caliper_host::apply_entity_scene(*d->view, scene, &drawn_paths, &paths);
        if (!specialized) {
            for (auto index : d->view->tree().path_order()) {
                const auto entity = d->view->tree().entity_at(index);
                const auto path = d->view->tree().path(entity);
                for (int part = 1; part <= caliper_scene::kPrimitiveCount; ++part)
                    d->view->set_piece_batch(path, caliper_scene::Primitive(part), nullptr);
            }
        }
        REQUIRE_MESSAGE(d->view->render(W, H, 1.0f, 0xff161616u, &why), why);
        d->img.w = W;
        d->img.h = H;
        REQUIRE_MESSAGE(d->view->read_pixels(&d->img.px, &why), why);
        d->ids.assign(size_t(W) * H, 0);
        if (d->view->id_target()) {
            const caliper_gfx::Readback rb = d->backend->read_texture(d->view->id_target(), 0, 0, W, H);
            std::vector<uint8_t> bytes;
            REQUIRE(rb);
            REQUIRE(d->backend->wait(d->backend->last_use(d->view->id_target())));
            REQUIRE(d->backend->take_readback(rb, &bytes));
            for (size_t i = 0; i < d->ids.size() && i * 8 + 8 <= bytes.size(); ++i) {
                uint32_t pair[2];
                std::memcpy(pair, bytes.data() + i * 8, 8);
                d->ids[i] = pair[0] == 0 ? 0 : (uint64_t(pair[0]) << 32 | pair[1]) + 1;
            }
        }
    };
    Drawn pieces, generic;
    draw(true, &pieces);
    draw(false, &generic);
    const caliper_live_views::SceneShapeCounts counts = pieces.view->shape_counts();
    CHECK(counts.pieces == 4);
    dump(pieces.img, "entities-pieces.png");
    dump(generic.img, "entities-generic.png");

    auto px = [&](const Image& img, int x, int y) {
        uint32_t v;
        std::memcpy(&v, img.px.data() + (size_t(y) * W + x) * 4, 4);
        return v;
    };
    auto gap = [](uint32_t a, uint32_t b) {
        int g = 0;
        for (int k = 0; k < 4; ++k) g = std::max(g, std::abs(int((a >> (8 * k)) & 0xffu) - int((b >> (8 * k)) & 0xffu)));
        return g;
    };
    auto interior = [&](int x, int y, int r) {
        const uint64_t own = pieces.ids[size_t(y) * W + x];
        if (own == 0) return false;
        for (int dy = -r; dy <= r; ++dy)
            for (int dx = -r; dx <= r; ++dx)
                if (pieces.ids[size_t(std::clamp(y + dy, 0, H - 1)) * W + std::clamp(x + dx, 0, W - 1)] != own) return false;
        return true;
    };
    size_t differ = 0, failed = 0, inside = 0;
    int max_in = 0, max_edge = 0;
    std::string first;
    for (int y = 0; y < H; ++y)
        for (int x = 0; x < W; ++x) {
            const uint32_t p = px(pieces.img, x, y), b = px(generic.img, x, y);
            if (p != b) ++differ;
            int g = gap(p, b);
            const bool in = interior(x, y, 1);
            if (in) {
                ++inside;
                max_in = std::max(max_in, g);
            } else {
                for (int dy = -1; dy <= 1; ++dy)
                    for (int dx = -1; dx <= 1; ++dx)
                        g = std::min(g, gap(p, px(generic.img, std::clamp(x + dx, 0, W - 1), std::clamp(y + dy, 0, H - 1))));
                max_edge = std::max(max_edge, g);
            }
            if (g > 1 && failed++ == 0)
                first = "pixel (" + std::to_string(x) + ", " + std::to_string(y) + ") " + (in ? "interior" : "edge") +
                        " gap " + std::to_string(g);
        }
    MESSAGE("entities on pieces: " << differ << " of " << W * H << " pixels differ, " << inside
                                   << " interior pixels with a largest gap of " << max_in << ", largest edge gap "
                                   << max_edge << ", " << failed << " outside the rules");
    CHECK_MESSAGE(failed == 0, first);
    CHECK(inside > 4000);   // the surface's IDs change from vertex to vertex

    // Picks at interior pixels on a grid: the same hit, and the same pick fields of the entity.
    const EntityScene& sc = scene;
    size_t asked = 0, agreed = 0;
    std::string first_pick;
    auto take = [](caliper_gfx::Backend& g, caliper_live_views::SceneView& v, caliper_scene::Hit* hit) {
        caliper_scene::PickResult r = caliper_scene::PickResult::Pending;
        for (int k = 0; k < 10000 && r == caliper_scene::PickResult::Pending; ++k) {
            // The pieces' pick reads the ID target and the depth: each readback is a use of its texture.
            if (v.id_target()) g.wait(g.last_use(v.id_target()));
            if (v.depth_target()) g.wait(g.last_use(v.depth_target()));
            g.poll();
            r = v.poll_pick(hit);
        }
        return r;
    };
    for (int y = 3; y < H; y += 5)
        for (int x = 3; x < W; x += 5) {
            if (!interior(x, y, 1)) continue;
            std::string why;
            caliper_scene::Hit hp, hb;
            REQUIRE(pieces.view->request_pick(x + 0.5f, y + 0.5f, &why));
            const auto rp = take(*pieces.backend, *pieces.view, &hp);
            REQUIRE(generic.view->request_pick(x + 0.5f, y + 0.5f, &why));
            const auto rb = take(*generic.backend, *generic.view, &hb);
            ++asked;
            bool same = rp == caliper_scene::PickResult::Hit && rb == rp;
            if (same) {
                const std::string path = pieces.view->tree().path(hp.entity);
                same = path == generic.view->tree().path(hb.entity) && hp.item == hb.item && hp.primitive == hb.primitive;
                const auto fp = caliper_host::entity_pick_fields(sc, path, hp.item);
                const auto fb = caliper_host::entity_pick_fields(sc, path, hb.item);
                same = same && fp.has_value() == fb.has_value();
            }
            if (same) ++agreed;
            else if (first_pick.empty())
                first_pick = "at (" + std::to_string(x) + ", " + std::to_string(y) + "): pieces " +
                             (rp == caliper_scene::PickResult::Hit
                                  ? pieces.view->tree().path(hp.entity) + " " + std::to_string(hp.item)
                                  : "result " + std::to_string(int(rp))) +
                             ", generic " +
                             (rb == caliper_scene::PickResult::Hit
                                  ? generic.view->tree().path(hb.entity) + " " + std::to_string(hb.item)
                                  : std::string("no hit"));
        }
    MESSAGE("entities on pieces: picks " << agreed << " of " << asked << " agree");
    CHECK(asked > 20);
    CHECK_MESSAGE(agreed == asked, first_pick);
    pieces.view.reset();
    generic.view.reset();
}

TEST_CASE("entities: view_camera angles open the panel at those angles with its box framed") {
    BlueprintOffscreen* c = canvas();
    if (!c || !c->native_device()) return;
    Source source;
    std::string text = kBlueprint;
    const std::string opts = R"(options = { up = "+z" })";
    text.replace(text.find(opts), opts.size(), R"(options = { up = "+z", view_camera = { azimuth = -62.0, elevation = 32.0 } })");
    const blueprint::Blueprint s = parse(text);
    std::unique_ptr<BlueprintRuntime> rt;
    c->with_context([&] { rt = std::make_unique<BlueprintRuntime>(c->textures()); });
    rt->set_scene_layer(canvas_layer(c));
    rt->set_source(&source);
    rt->set_blueprint(s);
    const Image img = render(1000, 520, [&](const ImRect& area) { rt->draw(area, c->look()); }, 4);
    dump(img, "entities-view-camera.png");
    caliper_live_views::SceneView* view = rt->entity_view("world");
    REQUIRE(view != nullptr);
    const auto* o = std::get_if<caliper_scene::Orbit>(&view->camera());
    REQUIRE(o != nullptr);
    CHECK(o->azimuth == doctest::Approx(-62.0 * caliper_scene::kPi / 180.0));
    CHECK(o->elevation == doctest::Approx(32.0 * caliper_scene::kPi / 180.0));
    // The distance and the target come from the box fit: the box fills the picture.
    const caliper_scene::CameraMatrices cm =
        caliper_scene::camera_matrices(view->effective_camera(), view->tree(), view->width(), view->height());
    REQUIRE(cm.ok);
    const caliper_host::EntityBox& box = caliper_host::blueprint_scene_content(*rt->entity_scene("world")).box;
    double x0 = 9, x1 = -9, y0 = 9, y1 = -9;
    for (int k = 0; k < 8; ++k) {
        double h[4];
        caliper_scene::transform_h(cm.proj * cm.view,
                                   {(k & 1) ? box.half[0] : -box.half[0], (k & 2) ? box.half[1] : -box.half[1],
                                    (k & 4) ? box.half[2] : -box.half[2]},
                                   h);
        x0 = std::min(x0, h[0] / h[3]), x1 = std::max(x1, h[0] / h[3]);
        y0 = std::min(y0, h[1] / h[3]), y1 = std::max(y1, h[1] / h[3]);
    }
    CHECK(std::max(x1 - x0, y1 - y0) > 1.8);   // one side spans the picture, within its margin
    CHECK(x1 <= 1.0);
    CHECK(x0 >= -1.0);
    CHECK(y1 <= 1.0);
    CHECK(y0 >= -1.0);
    c->with_context([&] { rt.reset(); });
}

// ---- Programs of pieces in a scene panel (design/programmable-graphics.md, Picking and Text) --------

namespace {

namespace ex = caliper_test_pieces;
namespace cp = caliper_builder::programs;

// The attention arcs piece with its hash, as the blueprint holds it inline.
blueprint::Piece hashed_arcs() {
    blueprint::Piece p = ex::ring_arcs();
    p.hash = cp::piece_hash(p);
    return p;
}

template <typename T>
caliper_draw::ResourceVersion version_of(const char* id, const std::vector<T>& v, std::int64_t step) {
    caliper_draw::ResourceVersion r;
    r.resource = id;
    r.step = step;
    r.count = std::uint32_t(v.size());
    r.bytes = reinterpret_cast<const std::uint8_t*>(v.data());
    r.size = v.size() * sizeof(T);
    return r;
}

template <typename T>
void keep_version(caliper_builder::StepHistory& h, const char* resource, const std::vector<T>& v, std::int64_t step) {
    caliper_builder::ResourceVersion r;
    r.step = step;
    r.count = std::uint32_t(v.size());
    r.stride = std::uint32_t(sizeof(T));
    const auto* b = reinterpret_cast<const std::uint8_t*>(v.data());
    r.bytes = std::make_shared<const std::vector<std::uint8_t>>(b, b + v.size() * sizeof(T));
    h.append_resource("tower_arcs", resource, 4, {}, std::move(r));
}

// One frame of a runtime on the recording backend, which updates the versions it shows.
struct RecordingHost {
    caliper_gfx::RecordingBackend gfx;
    caliper_draw::HostTarget target;
    RecordingHost() {
        caliper_gfx::TextureDesc c;
        c.width = 64;
        c.height = 48;
        c.format = caliper_gfx::Format::RGBA8Unorm;
        c.usage = caliper_gfx::kRenderTarget | caliper_gfx::kSampled;
        target.color = gfx.create_texture(c);
        c.format = caliper_gfx::Format::RG32Uint;
        c.usage = caliper_gfx::kRenderTarget;
        target.id = gfx.create_texture(c);
        c.format = caliper_gfx::Format::Depth32Float;
        target.depth = gfx.create_texture(c);
        target.width = 64;
        target.height = 48;
    }
    void frame(caliper_draw::DrawRuntime& rt) {
        std::vector<caliper_gfx::Frame> frames;
        if (rt.encode(&frames, {}, target))
            for (caliper_gfx::Frame& f : frames) gfx.submit(std::move(f));
    }
};

}  // namespace

TEST_CASE("programs: the item map gives an item's fields and index, and refuses an item past the count or the bytes") {
    RecordingHost h;
    caliper_draw::DrawRuntime rt(h.gfx, true);
    caliper_draw::Instance inst;
    inst.program = "tower_arcs";
    inst.panel = "world";
    const caliper_draw::Verdict v = rt.install(hashed_arcs(), inst, 1u << 24);
    REQUIRE_MESSAGE(v.ok(), std::string(v.code + ": " + v.message));
    const ex::ArcResources res = ex::arc_resources();
    REQUIRE(res.arcs.size() > 2);
    REQUIRE(rt.set_resource(version_of("heads", res.heads, 0)).ok());
    REQUIRE(rt.set_resource(version_of("arcs", res.arcs, 0)).ok());
    REQUIRE(rt.set_resource(version_of("labels", res.labels, 0)).ok());
    CHECK_FALSE(rt.pick(0));   // no frame showed a version yet
    h.frame(rt);
    const std::optional<caliper_draw::PickedItem> p = rt.pick(1);
    REQUIRE(p);
    CHECK(p->program == "tower_arcs");
    CHECK(p->item == 1);
    CHECK(p->step == 0);
    std::map<std::string, double> f(p->fields.begin(), p->fields.end());
    const ex::Arc& a = res.arcs[1];
    CHECK(f.at("layer") == a.layer);
    CHECK(f.at("head") == a.head);
    CHECK(f.at("from_token") == a.from_token);
    CHECK(f.at("to_token") == a.to_token);
    CHECK(f.at("weight") == doctest::Approx(a.weight));
    CHECK(f.at("score") == doctest::Approx(a.score));
    // The first four integer fields of the map, in its order: layer, head and the token pair.
    CHECK(p->index == std::array<std::int32_t, 4>{std::int32_t(a.layer), std::int32_t(a.head),
                                                  std::int32_t(a.from_token), std::int32_t(a.to_token)});
    // An item that a fragment wrote past the valid count, or past what the copy holds.
    CHECK_FALSE(rt.pick(std::uint32_t(res.arcs.size())));
    CHECK_FALSE(rt.pick(0xffffffffu));
    // A version whose count says one element more than its bytes hold is refused, and the copy
    // keeps the version shown; a version of two elements then holds no third.
    std::vector<ex::Arc> fewer(res.arcs.begin(), res.arcs.begin() + 2);
    caliper_draw::ResourceVersion shortv = version_of("arcs", fewer, 1);
    shortv.count = 3;
    CHECK_FALSE(rt.set_resource(shortv).ok());
    h.frame(rt);
    REQUIRE(rt.pick(2));
    CHECK(rt.pick(2)->step == 0);
    REQUIRE(rt.set_resource(version_of("arcs", fewer, 1)).ok());
    h.frame(rt);
    REQUIRE(rt.pick(1));
    CHECK(rt.pick(1)->step == 1);
    CHECK_FALSE(rt.pick(2));
}

TEST_CASE("programs: the text table gives a label at each valid anchor and refuses a string past the table and an anchor that is not finite") {
    RecordingHost h;
    caliper_draw::DrawRuntime rt(h.gfx, true);
    caliper_draw::Instance inst;
    inst.program = "tower_arcs";
    inst.panel = "world";
    const blueprint::Piece piece = hashed_arcs();
    REQUIRE(rt.install(piece, inst, 1u << 24).ok());
    const ex::ArcResources res = ex::arc_resources();
    REQUIRE(rt.set_resource(version_of("heads", res.heads, 0)).ok());
    REQUIRE(rt.set_resource(version_of("arcs", res.arcs, 0)).ok());
    REQUIRE(rt.set_resource(version_of("labels", res.labels, 0)).ok());
    h.frame(rt);
    const std::vector<caliper_draw::Label> all = rt.labels();
    REQUIRE(all.size() == res.labels.size());
    CHECK(all[3].text == piece.draw->text->strings[res.labels[3].string]);
    CHECK(all[3].position[0] == res.labels[3].position[0]);
    std::vector<ex::Label> bad = res.labels;
    bad[0].string = 999;                                   // past the table's strings
    bad[1].position[1] = std::numeric_limits<float>::quiet_NaN();
    bad[2].position[2] = std::numeric_limits<float>::infinity();
    REQUIRE(rt.set_resource(version_of("labels", bad, 1)).ok());
    h.frame(rt);
    const std::vector<caliper_draw::Label> kept = rt.labels();
    CHECK(kept.size() == res.labels.size() - 3);
    for (const caliper_draw::Label& l : kept) CHECK(l.text != "");
}

TEST_CASE("programs: a piece in a scene panel is picked at its pixel, gives its item map's fields, writes a select state and places its labels") {
    BlueprintOffscreen* c = canvas();
    if (!c || !c->native_device()) return;
    Source source;
    Events events;
    std::string text = kBlueprint;
    const std::string opts = "options = { up = \"+z\" }";
    text.replace(text.find(opts), opts.size(),
                 "options = { up = \"+z\", select = { state = \"picked_head\", field = \"head\" } }");
    text += "[[state]]\nid = \"picked_head\"\ntype = \"integer\"\nmin = 0\nmax = 63\n";
    blueprint::Blueprint s = parse(text.c_str());
    const blueprint::Piece piece = hashed_arcs();
    s.pieces.push_back(piece);
    blueprint::Program prog;
    prog.id = "tower_arcs";
    blueprint::PieceRef pin;
    pin.name = piece.name;
    pin.version = piece.version;
    pin.hash = piece.hash;
    pin.from = blueprint::PieceFrom::inline_piece;
    prog.piece = pin;
    prog.panel = "world";
    prog.bind = {{"attn0", "live:blocks.0.attn.weights"}, {"attn1", "live:blocks.1.attn.weights"}};
    s.programs.push_back(prog);
    caliper_builder::StepHistory history;
    history.configure(s);   // the pins of the blueprint's programs, whose resources it keeps
    caliper_builder::ValueStore values;
    values.reset(s);
    const ex::ArcResources res = ex::arc_resources();
    keep_version(history, "heads", res.heads, 0);
    keep_version(history, "arcs", res.arcs, 0);
    keep_version(history, "labels", res.labels, 0);
    std::unique_ptr<BlueprintRuntime> rt;
    c->with_context([&] { rt = std::make_unique<BlueprintRuntime>(c->textures()); });
    rt->set_scene_layer(canvas_layer(c));
    rt->set_source(&source);
    rt->set_instruments(&events, nullptr);
    rt->set_instrument_state(&values, &history);
    rt->set_blueprint(s);
    const int W = 1200, H = 520;
    Image img;
    caliper_live_views::SceneView* view = nullptr;
    for (int k = 0; k < 8; ++k) {
        img = render(W, H, [&](const ImRect& area) { rt->draw(area, c->look()); }, 2);
        view = rt->entity_view("world");
        if (view && !view->draw_runtimes().empty() && !view->draw_runtimes()[0]->labels().empty()) break;
    }
    dump(img, "programs-arcs-labels.png");
    REQUIRE(view != nullptr);
    REQUIRE(view->draw_runtimes().size() == 1);
    const caliper_draw::DrawRuntime* arcs = view->draw_runtimes()[0];
    CAPTURE(arcs->status().error.code);
    CAPTURE(arcs->status().error.message);
    REQUIRE(arcs->status().state == caliper_draw::DrawState::running);
    CHECK(arcs->labels().size() == res.labels.size());

    // A texel of the ID target that holds the program's pick id: its pixel picks an arc.
    caliper_gfx::Backend& gfx = view->backend();
    const caliper_gfx::Readback rb = gfx.read_texture(view->id_target(), 0, 0, view->width(), view->height());
    REQUIRE(rb);
    std::vector<std::uint8_t> ids;
    for (int k = 0; k < 200 && !gfx.take_readback(rb, &ids); ++k) gfx.wait(gfx.last_use(view->id_target()));
    REQUIRE(ids.size() == std::size_t(view->width()) * view->height() * 8);
    int px = -1, py = -1;
    for (std::uint32_t y = 0; y < view->height() && px < 0; y += 3)
        for (std::uint32_t x = 0; x < view->width() && px < 0; x += 3) {
            std::uint32_t texel[2];
            std::memcpy(texel, ids.data() + (std::size_t(y) * view->width() + x) * 8, 8);
            if (texel[0] == arcs->pick_id()) px = int(x), py = int(y);
        }
    REQUIRE(px >= 0);
    events.got.clear();
    REQUIRE(rt->pick_scene("world", (float(px) + 0.5f) / float(view->width()), (float(py) + 0.5f) / float(view->height())));
    const auto pick_event = [&]() -> const caliper_builder::Event* {
        for (const caliper_builder::Event& e : events.got)
            if (e.kind == caliper_builder::EventKind::pick) return &e;
        return nullptr;
    };
    for (int k = 0; k < 8 && !pick_event(); ++k)
        render(W, H, [&](const ImRect& area) { rt->draw(area, c->look()); }, 1);
    REQUIRE(pick_event() != nullptr);
    const nlohmann::json& f = pick_event()->fields;
    CAPTURE(f.dump());
    CHECK(f["program"] == "tower_arcs");
    const std::uint32_t item = f["item"].get<std::uint32_t>();
    REQUIRE(item < res.arcs.size());
    const ex::Arc& a = res.arcs[item];
    CHECK(f["fields"]["layer"] == a.layer);
    CHECK(f["fields"]["head"] == a.head);
    CHECK(f["fields"]["from_token"] == a.from_token);
    CHECK(f["fields"]["to_token"] == a.to_token);
    CHECK(f["index"] == nlohmann::json::array({a.layer, a.head, a.from_token, a.to_token}));
    // What selection.get returns for the panel, and the state that the panel's select wrote.
    const std::optional<caliper_builder::PickFields> last = values.last_pick("world");
    REQUIRE(last);
    const nlohmann::json got = caliper_builder::pick_fields_json(*last);
    CHECK(got["program"] == "tower_arcs");
    CHECK(got["head"] == a.head);
    CHECK(got["fields"]["to_token"] == a.to_token);
    blueprint::Reference state;
    state.kind = blueprint::Reference::Kind::state;
    state.target = "picked_head";
    CHECK(values.value(state) == a.head);
    c->with_context([&] { rt.reset(); });
}

// ---- The programs' pick across views (live_scene.h, SceneView::request_program_pick) ----------
// A panel's pick state outlives the views that it drew: a detach destroys a live scene's view and
// its backend, a new attachment makes another, and a patch that drops the scene binding draws the
// panel's own scene on another backend. Each pick reads the view that the panel draws now, with
// the version that its frame showed.

namespace {

// A source of no data: a scene panel of programs alone reads none.
struct NoData : BlueprintPanelSource {
    PanelData resolve(const blueprint::Blueprint&, std::string_view) override { return PanelData{}; }
    uint64_t revision() const override { return 1; }
    uint64_t generation(const blueprint::Blueprint&, std::string_view) override { return 1; }
};

// One scene panel `world` whose program tower_arcs draws the inline attention arcs: on the live
// scene `model` when `live`, else in the panel's own scene.
blueprint::Blueprint arcs_blueprint(bool live) {
    std::string text = "caliper_blueprint = 4\n[[panel]]\nid = \"world\"\nprimitive = \"scene\"\n";
    if (live) text += "bind = { scene = \"live:model\" }\n";
    blueprint::Blueprint s = parse(text);
    const blueprint::Piece piece = hashed_arcs();
    s.pieces.push_back(piece);
    blueprint::Program prog;
    prog.id = "tower_arcs";
    blueprint::PieceRef pin;
    pin.name = piece.name;
    pin.version = piece.version;
    pin.hash = piece.hash;
    pin.from = blueprint::PieceFrom::inline_piece;
    prog.piece = pin;
    prog.panel = "world";
    prog.bind = {{"attn0", "live:blocks.0.attn.weights"}, {"attn1", "live:blocks.1.attn.weights"}};
    s.programs.push_back(prog);
    return s;
}

// A core with an offscreen canvas and the live scene `model`, as an attachment opens them; a
// close destroys the scene's view and its backend, as a detach does.
struct LiveCore {
    CaliperCore* core = nullptr;
    bool open() {
        CaliperCoreDesc cd{};
        cd.struct_size = sizeof cd;
        cd.renderer = CALIPER_RENDERER_DEFAULT;
        core = caliper_core_create(&cd);
        if (!core) return false;
        CaliperCanvasDesc cv{};
        cv.struct_size = sizeof cv;
        cv.mode = CALIPER_CANVAS_OFFSCREEN;
        cv.width = 64;
        cv.height = 64;
        cv.content_scale = 1.0f;
        if (caliper_core_attach_canvas(core, nullptr, &cv) != 1) return false;
        std::string why;
        const bool ok = caliper_live_views::scene_open(
            core, "model", caliper_net::wire::SceneView{CALIPER_NET_SPACE_3D, "+y", ""}, &why);
        if (!ok) MESSAGE(why);
        return ok && caliper_live_views::scene_view(core, "model") != nullptr;
    }
    void close() {
        if (core) caliper_core_shutdown(core);
        core = nullptr;
    }
    ~LiveCore() { close(); }
};

// The pixel of the view whose ID texel holds `pick_id`, from 0 to 1 across the view.
bool arc_pixel(caliper_live_views::SceneView& view, std::uint32_t pick_id, float* u, float* v) {
    caliper_gfx::Backend& gfx = view.backend();
    if (!view.id_target()) return false;
    const caliper_gfx::Readback rb = gfx.read_texture(view.id_target(), 0, 0, view.width(), view.height());
    if (!rb) return false;
    std::vector<std::uint8_t> ids;
    for (int k = 0; k < 200 && !gfx.take_readback(rb, &ids); ++k) gfx.wait(gfx.last_use(view.id_target()));
    if (ids.size() != std::size_t(view.width()) * view.height() * 8) return false;
    for (std::uint32_t y = 0; y < view.height(); y += 3)
        for (std::uint32_t x = 0; x < view.width(); x += 3) {
            std::uint32_t texel[2];
            std::memcpy(texel, ids.data() + (std::size_t(y) * view.width() + x) * 8, 8);
            if (texel[0] != pick_id) continue;
            *u = (float(x) + 0.5f) / float(view.width());
            *v = (float(y) + 0.5f) / float(view.height());
            return true;
        }
    return false;
}

// The runtime of an arcs blueprint on the canvas, with its history of the arcs at step 0.
struct ArcsPanel {
    BlueprintOffscreen* c;
    NoData source;
    Events events;
    caliper_builder::StepHistory history;
    caliper_builder::ValueStore values;
    std::unique_ptr<BlueprintRuntime> rt;
    ex::ArcResources res = ex::arc_resources();
    ArcsPanel(BlueprintOffscreen* canvas, const blueprint::Blueprint& s, BlueprintRuntime::SceneLayer layer) : c(canvas) {
        history.configure(s);
        values.reset(s);
        publish_step(res.arcs, 0);
        c->with_context([&] { rt = std::make_unique<BlueprintRuntime>(c->textures()); });
        rt->set_scene_layer(std::move(layer));
        rt->set_source(&source);
        rt->set_instruments(&events, nullptr);
        rt->set_instrument_state(&values, &history);
        rt->set_blueprint(s);
    }
    ~ArcsPanel() {
        c->with_context([&] { rt.reset(); });
    }
    void publish_step(const std::vector<ex::Arc>& arcs, std::int64_t step) {
        keep_version(history, "heads", res.heads, step);
        keep_version(history, "arcs", arcs, step);
        keep_version(history, "labels", res.labels, step);
    }
    void draw(int frames = 1) {
        render(1200, 520, [&](const ImRect& area) { rt->draw(area, c->look()); }, frames);
    }
    // Draws until the view of the panel runs its program; that view, or null.
    caliper_live_views::SceneView* running() {
        for (int k = 0; k < 12; ++k) {
            draw(2);
            caliper_live_views::SceneView* v = rt->scene_view_of("world");
            if (v && !v->draw_runtimes().empty() &&
                v->draw_runtimes()[0]->status().state == caliper_draw::DrawState::running)
                return v;
        }
        return nullptr;
    }
    const caliper_builder::Event* pick_event() const {
        for (const caliper_builder::Event& e : events.got)
            if (e.kind == caliper_builder::EventKind::pick) return &e;
        return nullptr;
    }
    // Asks for a pick at an arc's pixel of the view, as a click does, and draws until the pick
    // event; its fields, or null when none came.
    nlohmann::json pick(caliper_live_views::SceneView& view, int frames_before_answer = 0,
                        const std::function<void()>& meanwhile = nullptr) {
        float u = 0, v = 0;
        REQUIRE(arc_pixel(view, view.draw_runtimes()[0]->pick_id(), &u, &v));
        events.got.clear();
        REQUIRE(rt->pick_scene("world", u, v));
        for (int k = 0; k < frames_before_answer; ++k) draw();
        if (meanwhile) meanwhile();
        for (int k = 0; k < 8 && !pick_event(); ++k) draw();
        return pick_event() ? pick_event()->fields : nlohmann::json();
    }
};

double field_of(const nlohmann::json& f, const char* name) {
    return f.contains("fields") && f["fields"].contains(name) ? f["fields"][name].get<double>() : -1.0;
}

}  // namespace

TEST_CASE("programs: a pick after a detach, a new attachment or a patch that drops the scene binding reads the view the panel draws now") {
    BlueprintOffscreen* c = canvas();
    if (!c || !c->native_device()) return;
    auto first = std::make_unique<LiveCore>();
    if (!first->open()) {
        MESSAGE("skipped: no offscreen canvas or scene view for the embed core");
        return;
    }
    CaliperCore* attached = first->core;
    // The panel's own scene makes one texture first on its backend, so that its handles are not
    // those of the live scene's backend: a handle of one backend that reached another would read
    // another texture there.
    BlueprintRuntime::SceneLayer layer = [c](std::unique_ptr<caliper_gfx::Backend>* owned, caliper_gfx::Backend** gfx,
                                        const caliper_gfx::ProgramDesc** programs, std::string* why) {
        if (!canvas_layer(c)(owned, gfx, programs, why)) return false;
        caliper_gfx::TextureDesc d;
        d.width = d.height = 4;
        d.format = caliper_gfx::Format::RGBA8Unorm;
        d.usage = caliper_gfx::kSampled;
        (void)(*gfx)->create_texture(d);
        return true;
    };
    ArcsPanel p(c, arcs_blueprint(true), layer);
    p.rt->set_live_core([&] { return attached; });
    caliper_live_views::SceneView* live = p.running();
    REQUIRE(live != nullptr);
    CHECK(p.pick(*live)["program"] == "tower_arcs");

    // The run detaches and the app attaches to another, while the panel is not drawn: the view
    // and the backend of the first pick are gone.
    first.reset();
    attached = nullptr;
    auto second = std::make_unique<LiveCore>();
    REQUIRE(second->open());
    attached = second->core;
    live = p.running();
    REQUIRE(live != nullptr);
    CHECK(p.pick(*live)["program"] == "tower_arcs");

    // panel.patch drops the scene binding: the panel draws its own scene, on another backend.
    p.rt->set_blueprint(arcs_blueprint(false));
    caliper_live_views::SceneView* own = p.running();
    REQUIRE(own != nullptr);
    CHECK(&own->backend() != &live->backend());
    CHECK(p.pick(*own)["program"] == "tower_arcs");

    // The run detaches while the panel draws its own scene: the live scene's backend goes.
    second.reset();
    attached = nullptr;
    CHECK(p.pick(*own)["program"] == "tower_arcs");

    // A different instrument can use the same panel ID. Before its first draw it has no texture.
    REQUIRE(own->has_target());
    p.rt->clear_blueprint();
    auto next = arcs_blueprint(false);
    next.instrument.title = "Next";
    p.rt->set_blueprint(next);
    p.rt->update();
    auto* fresh = p.rt->scene_view_of("world");
    REQUIRE(fresh != nullptr);
    CHECK_FALSE(fresh->has_target());
}

TEST_CASE("programs: a pick gives the fields of the version its frame showed, and a version at the same step replaces it") {
    BlueprintOffscreen* c = canvas();
    if (!c || !c->native_device()) return;
    ArcsPanel p(c, arcs_blueprint(false), canvas_layer(c));
    caliper_live_views::SceneView* own = p.running();
    REQUIRE(own != nullptr);
    // A newer version arrives after the frame that the pick reads and before the readback answers.
    std::vector<ex::Arc> newer = p.res.arcs;
    for (ex::Arc& a : newer) a.weight += 100.0f;
    nlohmann::json f = p.pick(*own, 1, [&] { p.publish_step(newer, 1); });
    REQUIRE(f.is_object());
    CAPTURE(f.dump());
    REQUIRE(f["item"].get<std::uint32_t>() < p.res.arcs.size());
    CHECK(f["step"] == 0);
    CHECK(field_of(f, "weight") == doctest::Approx(p.res.arcs[f["item"].get<std::uint32_t>()].weight));
    // The next pick reads the newer version, which the frames now show.
    p.draw(2);
    f = p.pick(*own);
    REQUIRE(f.is_object());
    CHECK(f["step"] == 1);
    CHECK(field_of(f, "weight") == doctest::Approx(newer[f["item"].get<std::uint32_t>()].weight));
    // A version that replaces the one shown at the same step, as a fork from that step sends.
    std::vector<ex::Arc> same = p.res.arcs;
    for (ex::Arc& a : same) a.weight += 200.0f;
    keep_version(p.history, "arcs", same, 1);
    p.draw(2);
    f = p.pick(*own);
    REQUIRE(f.is_object());
    CHECK(f["step"] == 1);
    CHECK(field_of(f, "weight") == doctest::Approx(same[f["item"].get<std::uint32_t>()].weight));
}

TEST_CASE("programs: a runtime that goes takes its history back from the program host of the process") {
    BlueprintOffscreen* c = canvas();
    if (!c || !c->native_device()) return;
    const blueprint::Blueprint s = arcs_blueprint(false);
    auto first = std::make_unique<ArcsPanel>(c, s, canvas_layer(c));
    REQUIRE(first->running() != nullptr);
    // The history stays, its runtime goes; a runtime that gave no history then draws nothing of it.
    caliper_builder::StepHistory kept;
    kept.configure(s);
    const ex::ArcResources res = ex::arc_resources();
    keep_version(kept, "heads", res.heads, 0);
    keep_version(kept, "arcs", res.arcs, 0);
    keep_version(kept, "labels", res.labels, 0);
    first->rt->set_instrument_state(&first->values, &kept);
    first.reset();
    NoData source;
    Events events;
    std::unique_ptr<BlueprintRuntime> rt;
    c->with_context([&] { rt = std::make_unique<BlueprintRuntime>(c->textures()); });
    rt->set_scene_layer(canvas_layer(c));
    rt->set_source(&source);
    rt->set_instruments(&events, nullptr);
    rt->set_blueprint(s);
    for (int k = 0; k < 4; ++k) render(1200, 520, [&](const ImRect& area) { rt->draw(area, c->look()); }, 2);
    caliper_live_views::SceneView* view = rt->scene_view_of("world");
    REQUIRE(view != nullptr);
    CHECK(view->draw_runtimes().empty());
    c->with_context([&] { rt.reset(); });
}

// ---- A drag in a panel of programs (live_views_scene.cpp, draw_scene_view_in_rect) --------------
// A drag moves the camera of a scene panel at each frame, and each frame draws the panel's scene and
// its program with the camera of that frame: with no new version, as while the run is paused, and
// with versions that arrive every few frames, as a slow run sends them. The counts and the cameras
// decide; the frame time is measured beside them, against the 60 Hz budget.

namespace {

struct DragFrame {
    std::uint64_t scene = 0, programs = 0;
    std::string camera, drawn;
    caliper_scene::Mat4 program_clip;   // the clip-from-world matrix of the programs' frame
    std::vector<std::uint8_t> pixels;   // the panel's picture, on every 15th frame
    double ms = 0;
};

// The camera in the words of drawn_camera_text(), without the size of the target.
std::string camera_now(const caliper_live_views::SceneView& v) {
    const std::string t = v.camera_text();
    return t.substr(0, t.find(" target_px"));
}

constexpr int kReadBackEvery = 15;   // drag() reads the picture back after every 15th frame

// A left drag across the panel from 25 % to 75 % of its width, one move a frame, and what each frame
// drew. `before` runs before each frame of the drag with its index, from 1. The frames of the drag
// read nothing back, as the app's frames do not.
std::vector<DragFrame> drag(ArcsPanel& p, caliper_live_views::SceneView& view, int moves,
                            const std::function<void(int)>& before = nullptr) {
    float r[4];
    REQUIRE(p.rt->scene_rect("world", r));
    auto input = [&](const std::function<void(ImGuiIO&)>& fn) { p.c->with_context([&] { fn(ImGui::GetIO()); }); };
    auto frame = [&] {
        std::string why;
        REQUIRE_MESSAGE(p.c->render(1, [&](const ImRect& area) { p.rt->draw(area, p.c->look()); }, nullptr, &why),
                        why);
    };
    const float y = r[1] + 0.5f * r[3];
    auto x_at = [&](int k) { return r[0] + (0.25f + 0.5f * float(k) / float(moves)) * r[2]; };
    input([&](ImGuiIO& io) { io.AddMousePosEvent(x_at(0), y); });
    frame();
    input([&](ImGuiIO& io) { io.AddMouseButtonEvent(0, true); });
    frame();
    std::vector<DragFrame> out;
    for (int k = 1; k <= moves; ++k) {
        if (before) before(k);
        input([&](ImGuiIO& io) { io.AddMousePosEvent(x_at(k), y); });
        const auto t0 = std::chrono::steady_clock::now();
        frame();
        DragFrame f;
        f.ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        f.scene = view.cost().frames;
        f.programs = view.program_frames();
        f.camera = camera_now(view);
        f.drawn = view.drawn_camera_text();
        f.program_clip = view.program_clip();
        if (k % kReadBackEvery == 0) {   // a read back after the frame's time was taken
            std::string why;
            REQUIRE_MESSAGE(view.read_pixels(&f.pixels, &why), why);
        }
        out.push_back(f);
    }
    input([&](ImGuiIO& io) { io.AddMouseButtonEvent(0, false); });
    frame();
    input([&](ImGuiIO& io) { io.AddMousePosEvent(-FLT_MAX, -FLT_MAX); });
    frame();
    return out;
}

// Each frame of the drag drew the scene and the program once, with the camera of that frame, which
// the drag moved: the scene's camera and the programs' clip matrix change at every frame.
void check_each_frame(const std::vector<DragFrame>& frames, int moves) {
    REQUIRE(frames.size() == (std::size_t)moves);   // drag() keeps one frame per move
    for (std::size_t i = 1; i < frames.size(); ++i) {
        CAPTURE(i);
        CHECK(frames[i].scene == frames[i - 1].scene + 1);
        CHECK(frames[i].programs == frames[i - 1].programs + 1);
        CHECK(frames[i].drawn == frames[i].camera);
        CHECK(frames[i].camera != frames[i - 1].camera);
        CHECK(std::memcmp(frames[i].program_clip.m, frames[i - 1].program_clip.m, sizeof frames[i].program_clip.m) != 0);
    }
    // The pictures that the GPU drew follow the camera: each one read back differs from the one before.
    const std::vector<std::uint8_t>* last = nullptr;
    int compared = 0;
    for (const DragFrame& f : frames) {
        if (f.pixels.empty()) continue;
        if (last) {
            CHECK(f.pixels.size() == last->size());
            CHECK(f.pixels != *last);
            ++compared;
        }
        last = &f.pixels;
    }
    // drag() reads back every kReadBackEvery-th frame, and each read back but the first is compared.
    CHECK(compared == moves / kReadBackEvery - 1);
}

// Measure and report the 95th-percentile frame time against the 60 Hz frame target.
// This helper prints a warning above the target and does not fail on speed.
// A machine without a usable GPU prints the reason it skips the report.
void check_frame_time(const std::vector<DragFrame>& frames, bool usable_gpu, const char* why_not) {
    if (!usable_gpu) {
        std::printf("p95 frame time skipped: %s\n", why_not);
        return;
    }
    std::vector<double> ms;
    for (const DragFrame& f : frames) ms.push_back(f.ms);
    REQUIRE(!ms.empty());
    std::sort(ms.begin(), ms.end());
    const double p95 = ms[std::min(ms.size() - 1, std::size_t(0.95 * double(ms.size())))];
    CHECK(std::isfinite(p95));
    CHECK(p95 >= 0.0);
    constexpr double kTarget = 1000.0 / 60.0;   // One 60 Hz display frame period is 16.7 ms.
    std::printf("p95 frame time %.1f ms (target %.1f ms)\n", p95, kTarget);
    if (p95 > kTarget) std::printf("warning: the p95 frame time %.1f ms is above its target %.1f ms\n", p95, kTarget);
}

// A hosted runner shares a slower GPU, or has none: its frame times say nothing of a person's machine.
bool usable_gpu(const BlueprintOffscreen* c, const char** why_not) {
    if (!c || !c->native_device()) {
        *why_not = "no Metal device";
        return false;
    }
    if (const char* ci = std::getenv("CI"); ci && *ci && std::strcmp(ci, "false") != 0) {
        *why_not = "a hosted runner (CI is set), whose GPU is shared and several times slower";
        return false;
    }
    return true;
}

}  // namespace

TEST_CASE("programs: a drag in a panel of programs draws each frame with that frame's camera, with no new version") {
    BlueprintOffscreen* c = canvas();
    if (!c || !c->native_device()) {
        std::printf("p95 frame time skipped: no Metal device\n");
        return;
    }
    ArcsPanel p(c, arcs_blueprint(false), canvas_layer(c));
    caliper_live_views::SceneView* view = p.running();
    REQUIRE(view != nullptr);
    const std::vector<DragFrame> frames = drag(p, *view, 90);
    check_each_frame(frames, 90);
    CHECK(view->draw_runtimes()[0]->resource_step("arcs") == 0);
    const char* why_not = "";
    check_frame_time(frames, usable_gpu(c, &why_not), why_not);
}

TEST_CASE("programs: a drag in a panel of programs draws each frame with that frame's camera while versions arrive slowly") {
    BlueprintOffscreen* c = canvas();
    if (!c || !c->native_device()) return;
    ArcsPanel p(c, arcs_blueprint(false), canvas_layer(c));
    caliper_live_views::SceneView* view = p.running();
    REQUIRE(view != nullptr);
    // A version every 20 frames: a third of a second apart at 60 Hz.
    std::vector<ex::Arc> arcs = p.res.arcs;
    std::int64_t step = 0;
    const std::vector<DragFrame> frames = drag(p, *view, 90, [&](int k) {
        if (k % 20 != 0) return;
        for (ex::Arc& a : arcs) a.weight *= 0.99f;
        p.publish_step(arcs, ++step);
    });
    check_each_frame(frames, 90);
    CHECK(step == 4);
    CHECK(view->draw_runtimes()[0]->resource_step("arcs") == step);
}

TEST_CASE("programs: source gate lets resources advance at their own cadence and holds pixels while pending") {
    BlueprintOffscreen* c = canvas();
    if (!c || !c->native_device()) return;
    ArcsPanel p(c, arcs_blueprint(false), canvas_layer(c));
    auto* view = p.running();
    REQUIRE(view != nullptr);
    auto arcs = p.res.arcs;
    for (auto& arc : arcs) arc.weight *= 0.5f;
    // Advancing arcs while heads and labels stay at step 0 updates arcs at its own cadence.
    keep_version(p.history, "arcs", arcs, 1);
    p.draw(2);
    CHECK(view->draw_runtimes()[0]->resource_step("arcs") == 1);
    CHECK(view->draw_runtimes()[0]->resource_step("heads") == 0);
    CHECK(view->draw_runtimes()[0]->resource_step("labels") == 0);

    // Removing a declared resource's publication makes it pending and holds the previous pixels.
    std::vector<std::uint8_t> before, held;
    std::string why;
    REQUIRE_MESSAGE(view->read_pixels(&before, &why), why);
    p.history.clear();
    keep_version(p.history, "heads", p.res.heads, 2);
    keep_version(p.history, "arcs", arcs, 2);
    p.draw(2);
    REQUIRE_MESSAGE(view->read_pixels(&held, &why), why);
    CHECK(held == before);
    CHECK(view->draw_runtimes()[0]->resource_step("arcs") == 1);

    // Publishing the pending resource lets the scene advance to step 2.
    keep_version(p.history, "labels", p.res.labels, 2);
    p.draw(2);
    CHECK(view->draw_runtimes()[0]->resource_step("arcs") == 2);
    CHECK(view->draw_runtimes()[0]->resource_step("labels") == 2);
}

// ---- A camera press in a scene panel (live/camera_drag.h) ----------------------------------------
// The camera follows the pointer from the first point of motion after a press, for the orbit of the
// left button and the pans of the right and middle buttons, so a drag of a point a frame moves the
// camera on its first frame of motion and as far as the pointer went. The release decides the click:
// a press whose pointer stayed within 2 points of it puts the camera back exactly as it was at the
// press and picks the item under the press point, and a drag that went farther stays a drag, also
// when it comes back to its start. A double click's fit stays, a resting finger's jitter leaves no
// drift, a pick in flight survives the next drag, and a control over the picture takes its own press.

namespace {

// The numbers of the view's orbit: target x, y, z, distance, azimuth and elevation.
std::vector<double> orbit_numbers(const caliper_live_views::SceneView& view) {
    const caliper_scene::Orbit* o = std::get_if<caliper_scene::Orbit>(&view.camera());
    if (!o) return {};
    return {o->target[0], o->target[1], o->target[2], o->distance, o->azimuth, o->elevation};
}

double camera_distance(const std::vector<double>& a, const std::vector<double>& b) {
    double d = 0;
    for (std::size_t k = 0; k < a.size() && k < b.size(); ++k) d += (a[k] - b[k]) * (a[k] - b[k]);
    return std::sqrt(d);
}

// Queues input into the canvas's context and draws one frame of the panel, with no read back.
struct PanelInput {
    ArcsPanel& p;
    void operator()(const std::function<void(ImGuiIO&)>& fn) const {
        p.c->with_context([&] { fn(ImGui::GetIO()); });
        std::string why;
        REQUIRE_MESSAGE(p.c->render(1, [&](const ImRect& area) { p.rt->draw(area, p.c->look()); }, nullptr, &why), why);
    }
    void frame() const { (*this)([](ImGuiIO&) {}); }
    void move(float x, float y) const { (*this)([&](ImGuiIO& io) { io.AddMousePosEvent(x, y); }); }
    void button(int b, bool down) const { (*this)([&](ImGuiIO& io) { io.AddMouseButtonEvent(b, down); }); }
    // The pointer leaves, and the frames pass the double-click time, so that the next press is a
    // click of its own.
    void rest() const {
        move(-FLT_MAX, -FLT_MAX);
        for (int k = 0; k < 40; ++k) frame();
    }
};

// Two program items next to each other in the view's ID target: the texel (tx, ty) holds item
// *press, and the texel `reach` texels to its right, or below it when *down, holds another item of
// the program. False when the frame has none.
bool adjacent_items(caliper_live_views::SceneView& view, std::uint32_t pick_id, std::uint32_t reach,
                    std::uint32_t* tx, std::uint32_t* ty, bool* down, std::uint32_t* press) {
    caliper_gfx::Backend& gfx = view.backend();
    if (!view.id_target()) return false;
    const caliper_gfx::Readback rb = gfx.read_texture(view.id_target(), 0, 0, view.width(), view.height());
    if (!rb) return false;
    std::vector<std::uint8_t> ids;
    for (int k = 0; k < 200 && !gfx.take_readback(rb, &ids); ++k) gfx.wait(gfx.last_use(view.id_target()));
    if (ids.size() != std::size_t(view.width()) * view.height() * 8) return false;
    auto texel = [&](std::uint32_t x, std::uint32_t y, std::uint32_t k) {
        std::uint32_t t[2];
        std::memcpy(t, ids.data() + (std::size_t(y) * view.width() + x) * 8, 8);
        return t[k];
    };
    for (const bool vertical : {false, true})
        for (std::uint32_t y = 0; y + (vertical ? reach : 0) < view.height(); ++y)
            for (std::uint32_t x = 0; x + (vertical ? 0 : reach) < view.width(); ++x) {
                const std::uint32_t x1 = vertical ? x : x + reach, y1 = vertical ? y + reach : y;
                if (texel(x, y, 0) != pick_id || texel(x1, y1, 0) != pick_id || texel(x, y, 1) == texel(x1, y1, 1))
                    continue;
                *tx = x;
                *ty = y;
                *down = vertical;
                *press = texel(x, y, 1);
                return true;
            }
    return false;
}

int pick_events(const ArcsPanel& p) {
    int n = 0;
    for (const caliper_builder::Event& e : p.events.got) n += e.kind == caliper_builder::EventKind::pick;
    return n;
}

// The panel's picture rectangle and its centre, in whole points.
struct PanelRect {
    float r[4] = {0, 0, 0, 0};
    float cx = 0, cy = 0;
    explicit PanelRect(ArcsPanel& p) {
        REQUIRE(p.rt->scene_rect("world", r));
        cx = std::round(r[0] + 0.5f * r[2]);
        cy = std::round(r[1] + 0.5f * r[3]);
    }
};

}  // namespace

TEST_CASE("programs: a press and motion in one batch move and draw the camera in that frame") {
    BlueprintOffscreen* c = canvas();
    REQUIRE(c != nullptr);
    ArcsPanel p(c, arcs_blueprint(false), canvas_layer(c));
    caliper_live_views::SceneView* view = p.running();
    REQUIRE(view != nullptr);
    const PanelRect pr(p);
    const PanelInput in{p};
    for (const int button : {0, 1, 2}) {
        CAPTURE(button);
        in.move(pr.cx, pr.cy);
        const auto before = orbit_numbers(*view);
        in([&](ImGuiIO& io) {
            io.AddMouseButtonEvent(button, true);
            io.AddMousePosEvent(pr.cx + 1, pr.cy);
        });
        CHECK(orbit_numbers(*view) != before);
        CHECK(view->drawn_camera_text() == camera_now(*view));
        const auto after = orbit_numbers(*view);
        in.frame();
        CHECK(orbit_numbers(*view) == after);
        in.button(button, false);
        CHECK(orbit_numbers(*view) == before);
        in.rest();
    }
}

TEST_CASE("programs: a press and release in one batch pick the arc under the press") {
    BlueprintOffscreen* c = canvas();
    REQUIRE(c != nullptr);
    ArcsPanel p(c, arcs_blueprint(false), canvas_layer(c));
    caliper_live_views::SceneView* view = p.running();
    REQUIRE(view != nullptr);
    const PanelRect pr(p);
    const PanelInput in{p};
    const float kx = float(view->width()) / pr.r[2], ky = float(view->height()) / pr.r[3];
    std::uint32_t tx = 0, ty = 0, item = 0;
    bool vertical = false;
    REQUIRE(adjacent_items(*view, view->draw_runtimes()[0]->pick_id(), std::uint32_t(std::round(kx)),
                           &tx, &ty, &vertical, &item));
    const float x = pr.r[0] + (float(tx) + 0.5f) / kx;
    const float y = pr.r[1] + (float(ty) + 0.5f) / ky;
    for (const bool wobble : {false, true}) {
        CAPTURE(wobble);
        p.events.got.clear();
        in.move(x, y);
        const auto before = orbit_numbers(*view);
        in([&](ImGuiIO& io) {
            io.AddMouseButtonEvent(0, true);
            if (wobble) io.AddMousePosEvent(x + (vertical ? 0 : 1), y + (vertical ? 1 : 0));
            io.AddMouseButtonEvent(0, false);
        });
        c->with_context([&] {
            CHECK(ImGui::GetIO().MouseClicked[0]);
            const auto* scene = caliper_host::last_drawn_component_host();
            REQUIRE(scene != nullptr);
            caliper_ui::UiPieceContextScope piece(*scene);
            CHECK(ImGui::IsMouseClicked(0));
        });
        CHECK(pick_events(p) == 0);
        CHECK((orbit_numbers(*view) != before) == wobble);
        in.frame();
        c->with_context([&] {
            CHECK(ImGui::GetIO().MouseReleased[0]);
            const auto* scene = caliper_host::last_drawn_component_host();
            REQUIRE(scene != nullptr);
            caliper_ui::UiPieceContextScope piece(*scene);
            CHECK(ImGui::IsMouseReleased(0));
        });
        CHECK(orbit_numbers(*view) == before);
        for (int k = 0; k < 8 && !p.pick_event(); ++k) in.frame();
        REQUIRE(p.pick_event() != nullptr);
        CHECK(pick_events(p) == 1);
        CHECK(p.pick_event()->fields.value("program", std::string()) == "tower_arcs");
        CHECK(p.pick_event()->fields.value("item", std::uint32_t(0xffffffffu)) == item);
        in.rest();
    }
}

TEST_CASE("programs: a slow drag in a scene panel moves the camera on its first frame of motion, by the pointer's "
          "whole way") {
    BlueprintOffscreen* c = canvas();
    if (!c || !c->native_device()) {
        MESSAGE("skipped: no Metal device");
        return;
    }
    ArcsPanel p(c, arcs_blueprint(false), canvas_layer(c));
    caliper_live_views::SceneView* view = p.running();
    REQUIRE(view != nullptr);
    const PanelRect pr(p);
    const PanelInput in{p};
    constexpr int kMoves = 30;
    for (const int button : {0, 1, 2}) {
        CAPTURE(button);
        in.move(pr.cx, pr.cy);
        const caliper_scene::ViewCamera before = view->camera();
        in.button(button, true);
        std::vector<std::vector<double>> cams = {orbit_numbers(*view)};
        REQUIRE(cams[0].size() == 6);
        for (int k = 1; k <= kMoves; ++k) {
            in.move(pr.cx + float(k), pr.cy);
            cams.push_back(orbit_numbers(*view));
        }
        in.button(button, false);
        CHECK(orbit_numbers(*view) == cams.back());   // a drag: the release keeps the camera
        in.rest();
        int first = 0;
        std::vector<double> steps;
        for (int k = 1; k <= kMoves; ++k) {
            const double d = camera_distance(cams[std::size_t(k)], cams[std::size_t(k) - 1]);
            if (d > 0 && !first) first = k;
            if (d > 0) steps.push_back(d);
        }
        MESSAGE("button " << button << ": the camera first moved " << first - 1 << " frames after the first move");
        CHECK(first == 1);
        REQUIRE(steps.size() == std::size_t(kMoves));
        std::vector<double> sorted = steps;
        std::sort(sorted.begin(), sorted.end());
        CHECK(steps[0] <= 3.0 * sorted[sorted.size() / 2]);
        // The same drag as the scene view's own steps: one point at each move.
        const caliper_scene::ViewCamera after = view->camera();
        view->camera() = before;
        for (int k = 0; k < kMoves; ++k) {
            if (button == 0) view->orbit(1.0f, 0.0f);
            else view->pan(1.0f, 0.0f, pr.r[3]);
        }
        const std::vector<double> want = orbit_numbers(*view);
        view->camera() = after;
        REQUIRE(want.size() == 6);
        for (std::size_t k = 0; k < 6; ++k) {
            CAPTURE(k);
            CHECK(cams.back()[k] == doctest::Approx(want[k]).epsilon(1e-6));
        }
    }
}

TEST_CASE("programs: a click in a scene panel with a point of wobble puts the camera back exactly and picks the item "
          "under its press, at its release") {
    BlueprintOffscreen* c = canvas();
    if (!c || !c->native_device()) {
        MESSAGE("skipped: no Metal device");
        return;
    }
    ArcsPanel p(c, arcs_blueprint(false), canvas_layer(c));
    caliper_live_views::SceneView* view = p.running();
    REQUIRE(view != nullptr);
    const PanelRect pr(p);
    const PanelInput in{p};
    // Two arcs next to each other: the press on the one, the wobble of one point onto the other.
    const float kx = float(view->width()) / pr.r[2], ky = float(view->height()) / pr.r[3];
    REQUIRE(std::fabs(kx - std::round(kx)) < 1e-3f);
    std::uint32_t tx = 0, ty = 0, item = 0;
    bool vertical = false;
    REQUIRE(adjacent_items(*view, view->draw_runtimes()[0]->pick_id(), std::uint32_t(std::round(kx)), &tx, &ty,
                           &vertical, &item));
    const float x = pr.r[0] + (float(tx) + 0.5f) / kx, y = pr.r[1] + (float(ty) + 0.5f) / ky;
    const float wx = vertical ? x : x + 1.0f, wy = vertical ? y + 1.0f : y;
    for (const int button : {0, 1, 2}) {
        CAPTURE(button);
        p.events.got.clear();
        in.move(x, y);
        const std::vector<double> cam = orbit_numbers(*view);
        const bool moved = view->moved();
        in.button(button, true);
        in.move(wx, wy);
        CHECK(orbit_numbers(*view) != cam);   // the wobble moved the camera on its first point
        for (int k = 0; k < 5; ++k) in.frame();
        CHECK(pick_events(p) == 0);   // no pick while the button is held
        in.button(button, false);
        CHECK(orbit_numbers(*view) == cam);   // exactly the camera of the press
        CHECK(view->moved() == moved);
        for (int k = 0; k < 8 && !p.pick_event(); ++k) in.frame();
        if (button == 0) {
            REQUIRE(p.pick_event() != nullptr);
            CHECK(p.pick_event()->fields.value("program", std::string()) == "tower_arcs");
            CHECK(p.pick_event()->fields.value("item", std::uint32_t(0xffffffffu)) == item);   // the press's item
        } else {
            CHECK(pick_events(p) == 0);
        }
        CHECK(orbit_numbers(*view) == cam);
        in.rest();
    }
}

TEST_CASE("programs: a drag in a scene panel that goes 30 points out and comes back within a point stays a drag") {
    BlueprintOffscreen* c = canvas();
    if (!c || !c->native_device()) {
        MESSAGE("skipped: no Metal device");
        return;
    }
    ArcsPanel p(c, arcs_blueprint(false), canvas_layer(c));
    caliper_live_views::SceneView* view = p.running();
    REQUIRE(view != nullptr);
    const PanelRect pr(p);
    const PanelInput in{p};
    for (const int button : {0, 1}) {
        CAPTURE(button);
        p.events.got.clear();
        in.move(pr.cx, pr.cy);
        const caliper_scene::ViewCamera before = view->camera();
        const std::vector<double> cam = orbit_numbers(*view);
        in.button(button, true);
        for (int k = 1; k <= 30; ++k) in.move(pr.cx + float(k), pr.cy);
        for (int k = 29; k >= 1; --k) in.move(pr.cx + float(k), pr.cy);
        in.button(button, false);
        for (int k = 0; k < 8; ++k) in.frame();
        CHECK(pick_events(p) == 0);
        const std::vector<double> got = orbit_numbers(*view);
        CHECK(got != cam);   // not put back
        // The camera went 30 points out and 29 back: one point from the press.
        const caliper_scene::ViewCamera after = view->camera();
        view->camera() = before;
        if (button == 0) view->orbit(1.0f, 0.0f);
        else view->pan(1.0f, 0.0f, pr.r[3]);
        const std::vector<double> want = orbit_numbers(*view);
        view->camera() = after;
        for (std::size_t k = 0; k < 6; ++k) {
            CAPTURE(k);
            CHECK(got[k] == doctest::Approx(want[k]).epsilon(1e-6));
        }
        in.rest();
    }
}

TEST_CASE("programs: a double click in a scene panel fits, and the release of its wobbling second press keeps the fit") {
    BlueprintOffscreen* c = canvas();
    if (!c || !c->native_device()) {
        MESSAGE("skipped: no Metal device");
        return;
    }
    ArcsPanel p(c, arcs_blueprint(false), canvas_layer(c));
    caliper_live_views::SceneView* view = p.running();
    REQUIRE(view != nullptr);
    const PanelRect pr(p);
    const PanelInput in{p};
    // A pan away first, so that the fit moves the camera.
    in.move(pr.cx, pr.cy);
    in.button(1, true);
    for (int k = 1; k <= 40; ++k) in.move(pr.cx + float(k), pr.cy);
    in.button(1, false);
    in.rest();
    const caliper_scene::ViewCamera panned = view->camera();
    view->fit();
    const std::vector<double> fitted = orbit_numbers(*view);
    view->camera() = panned;
    REQUIRE(fitted != orbit_numbers(*view));
    // Two clicks within the double-click time; the second press wobbles a point before its release.
    in.move(pr.cx, pr.cy);
    in.button(0, true);
    in.button(0, false);
    in.button(0, true);
    CHECK(orbit_numbers(*view) == fitted);   // the second press fits
    in.move(pr.cx + 1.0f, pr.cy);
    CHECK(orbit_numbers(*view) != fitted);
    in.button(0, false);
    CHECK(orbit_numbers(*view) == fitted);   // its release puts back the fit, not the camera before it
    in.rest();
    CHECK(orbit_numbers(*view) == fitted);
}

TEST_CASE("programs: a resting finger's jitter on a scene panel moves the camera only while it rests, with no drift") {
    BlueprintOffscreen* c = canvas();
    if (!c || !c->native_device()) {
        MESSAGE("skipped: no Metal device");
        return;
    }
    ArcsPanel p(c, arcs_blueprint(false), canvas_layer(c));
    caliper_live_views::SceneView* view = p.running();
    REQUIRE(view != nullptr);
    const PanelRect pr(p);
    const PanelInput in{p};
    in.move(pr.cx, pr.cy);
    const std::vector<double> start = orbit_numbers(*view);
    // A trackpad's sub-point jitter, which never comes back to the press exactly.
    const float jitter[][2] = {{0.25f, 0.0f}, {0.5f, -0.25f}, {0.75f, 0.25f}, {0.25f, 0.5f}, {-0.25f, 0.25f},
                               {-0.5f, -0.5f}, {1.0f, 0.75f}, {0.5f, 1.25f}, {0.75f, 0.5f}, {0.25f, 0.25f}};
    for (const int button : {0, 1, 0, 1, 0}) {
        CAPTURE(button);
        in.move(pr.cx, pr.cy);
        in.button(button, true);
        bool wobbled = false;
        for (int k = 0; k < 20; ++k) {
            in.move(pr.cx + jitter[k % 10][0], pr.cy + jitter[k % 10][1]);
            wobbled = wobbled || orbit_numbers(*view) != start;
        }
        CHECK(wobbled);
        in.button(button, false);
        CHECK(orbit_numbers(*view) == start);
        in.rest();
    }
    CHECK(orbit_numbers(*view) == start);
}

// A change of the camera from outside during a click stays, and the click undoes only its own
// wobble: camera.set.
namespace {
struct EntityPanel {
    BlueprintOffscreen* c;
    Source source;
    Events events;
    std::unique_ptr<BlueprintRuntime> rt;
    explicit EntityPanel(BlueprintOffscreen* canvas) : c(canvas) {
        c->with_context([&] { rt = std::make_unique<BlueprintRuntime>(c->textures()); });
        rt->set_scene_layer(canvas_layer(c));
        rt->set_source(&source);
        rt->set_instruments(&events, nullptr);
        rt->set_blueprint(parse(kBlueprint));
        render(1200, 520, [&](const ImRect& area) { rt->draw(area, c->look()); }, 4);
    }
    ~EntityPanel() {
        c->with_context([&] { rt.reset(); });
    }
    void input(const std::function<void(ImGuiIO&)>& fn) {
        c->with_context([&] { fn(ImGui::GetIO()); });
        std::string why;
        REQUIRE_MESSAGE(c->render(1, [&](const ImRect& area) { rt->draw(area, c->look()); }, nullptr, &why), why);
    }
    void frames(int n) {
        for (int k = 0; k < n; ++k) input([](ImGuiIO&) {});
    }
};
}  // namespace

TEST_CASE("entities: camera.set during a click stays, and the click's wobble after it goes") {
    BlueprintOffscreen* c = canvas();
    if (!c || !c->native_device()) {
        MESSAGE("skipped: no Metal device");
        return;
    }
    EntityPanel p(c);
    caliper_live_views::SceneView* view = p.rt->entity_view("world");
    REQUIRE(view != nullptr);
    float r[4];
    REQUIRE(p.rt->scene_rect("world", r));
    const float cx = std::round(r[0] + 0.5f * r[2]), cy = std::round(r[1] + 0.5f * r[3]);
    const caliper_scene::Orbit* now = std::get_if<caliper_scene::Orbit>(&view->camera());
    REQUIRE(now != nullptr);
    caliper_scene::Orbit set = *now;
    set.azimuth += 0.7;
    set.elevation = 0.3;
    set.distance *= 1.5;
    p.input([&](ImGuiIO& io) { io.AddMousePosEvent(cx, cy); });
    p.input([](ImGuiIO& io) { io.AddMouseButtonEvent(1, true); });
    p.input([&](ImGuiIO& io) { io.AddMousePosEvent(cx + 1.0f, cy); });
    REQUIRE(view->set_orbit(set));   // as camera.set does, between frames
    const std::vector<double> want = orbit_numbers(*view);
    p.input([&](ImGuiIO& io) { io.AddMousePosEvent(cx + 1.0f, cy + 1.0f); });
    CHECK(orbit_numbers(*view) != want);
    p.input([](ImGuiIO& io) { io.AddMouseButtonEvent(1, false); });
    CHECK(orbit_numbers(*view) == want);
    CHECK(view->moved());   // as camera.set leaves it
}

TEST_CASE("programs: a drag that starts while a click's pick is in flight moves the camera from its first point, and "
          "the click's pick still answers with the item under it") {
    BlueprintOffscreen* c = canvas();
    if (!c || !c->native_device()) {
        MESSAGE("skipped: no Metal device");
        return;
    }
    ArcsPanel p(c, arcs_blueprint(false), canvas_layer(c));
    caliper_live_views::SceneView* view = p.running();
    REQUIRE(view != nullptr);
    const PanelRect pr(p);
    const PanelInput in{p};
    const float kx = float(view->width()) / pr.r[2], ky = float(view->height()) / pr.r[3];
    std::uint32_t tx = 0, ty = 0, item = 0;
    bool vertical = false;
    REQUIRE(adjacent_items(*view, view->draw_runtimes()[0]->pick_id(), std::uint32_t(std::round(kx)), &tx, &ty,
                           &vertical, &item));
    const float x = pr.r[0] + (float(tx) + 0.5f) / kx, y = pr.r[1] + (float(ty) + 0.5f) / ky;
    p.events.got.clear();
    in.move(x, y);
    in.button(0, true);
    in.button(0, false);   // the click asks its pick
    bool down = false, pending = false;
    REQUIRE(p.rt->scene_gesture("world", &down, &pending));
    MESSAGE("the click's pick is " << std::string(pending ? "in flight" : "answered") << " when the drag's press comes");
    // The middle button, so that the press is no second click of a double click.
    in.button(2, true);
    REQUIRE(p.rt->scene_gesture("world", &down, &pending));
    MESSAGE("the click's pick is " << std::string(pending ? "in flight" : "answered")
                                   << " when the drag's first move comes");
    const std::vector<double> pressed = orbit_numbers(*view);
    in.move(x + 1.0f, y);
    CHECK(orbit_numbers(*view) != pressed);   // the first point moved the camera
    for (int k = 2; k <= 30; ++k) in.move(x + float(k), y);
    in.button(2, false);
    for (int k = 0; k < 8; ++k) in.frame();
    REQUIRE(pick_events(p) == 1);   // the click's, and none of the drag
    CHECK(p.pick_event()->fields.value("item", std::uint32_t(0xffffffffu)) == item);
    CHECK(orbit_numbers(*view) != pressed);
}

TEST_CASE("programs: a press on a control in a child window over a scene panel's picture moves no camera") {
    BlueprintOffscreen* c = canvas();
    if (!c || !c->native_device()) {
        MESSAGE("skipped: no Metal device");
        return;
    }
    ArcsPanel p(c, arcs_blueprint(false), canvas_layer(c));
    caliper_live_views::SceneView* view = p.running();
    REQUIRE(view != nullptr);
    const PanelRect pr(p);
    const PanelInput in{p};
    // A button over the middle of the picture, in a child window of its own that the page's overlay
    // draws after the panel's content, as the blueprint's controls are drawn.
    bool active = false;
    p.rt->set_overlay([&](const caliper_host::BlueprintPanelFrame& f) {
        if (f.id != "world") return;
        ImGui::SetCursorScreenPos(ImVec2(pr.cx - 40.0f, pr.cy - 20.0f));
        if (ImGui::BeginChild("##overlay.child", ImVec2(80.0f, 40.0f), ImGuiChildFlags_None,
                              ImGuiWindowFlags_NoScrollbar | ImGuiWindowFlags_NoScrollWithMouse)) {
            ImGui::Button("##overlay.control", ImVec2(80.0f, 40.0f));
            active = active || ImGui::IsItemActive();
        }
        ImGui::EndChild();
    });
    in.frame();
    in.move(pr.cx, pr.cy);
    in.frame();
    const std::vector<double> cam = orbit_numbers(*view);
    in.button(0, true);
    for (int k = 1; k <= 30; ++k) in.move(pr.cx + float(k), pr.cy);
    in.button(0, false);
    in.frame();
    CHECK(active);
    CHECK(orbit_numbers(*view) == cam);
    CHECK(pick_events(p) == 0);
    in.rest();
    // Beside the control the picture orbits.
    in.move(pr.cx - 80.0f, pr.cy);
    in.frame();
    in.button(0, true);
    in.move(pr.cx - 79.0f, pr.cy);
    CHECK(orbit_numbers(*view) != cam);
    in.button(0, false);
    in.rest();
    p.rt->set_overlay({});
}

// A 3-D points panel's box, which ImPlot3D turns with a right drag from the first point: a right
// press that wobbles a point puts the turn of its press back at its release, and the page's menu
// rule takes the box for a camera's picture (camera_area); a right drag of 3 points keeps its turn.
namespace {
struct CloudSource : BlueprintPanelSource {
    PanelData resolve(const blueprint::Blueprint&, std::string_view) override {
        std::vector<float> pos;
        for (int i = 0; i < 64; ++i) pos.insert(pos.end(), {float(i % 4), float((i / 4) % 4), float(i / 16)});
        return data({f32("positions", "w", {64, 3}, pos)}, blueprint::Primitive::points);
    }
    uint64_t revision() const override { return 1; }
    uint64_t generation(const blueprint::Blueprint&, std::string_view) override { return 1; }
};
}  // namespace

TEST_CASE("points3d: a right press that wobbles a point puts the box's turn back; a right drag of 3 points keeps it") {
    BlueprintOffscreen* c = canvas();
    if (!c || !c->native_device()) {
        MESSAGE("skipped: no Metal device");
        return;
    }
    CloudSource source;
    const blueprint::Blueprint s = one_panel("[[source]]\nid = \"w\"\ncatalog = \"tensor:w\"",
                                   "primitive = \"points\"\nbind = { positions = \"w\" }");
    std::unique_ptr<BlueprintRuntime> rt;
    c->with_context([&] { rt = std::make_unique<BlueprintRuntime>(c->textures()); });
    rt->set_source(&source);
    rt->set_blueprint(s);
    auto draw = [&](const ImRect& area) { rt->draw(area, c->look()); };
    render(1000, 600, draw, 4);
    auto frame = [&](const std::function<void(ImGuiIO&)>& fn) {
        c->with_context([&] { fn(ImGui::GetIO()); });
        std::string why;
        REQUIRE_MESSAGE(c->render(1, draw, nullptr, &why), why);
    };
    auto turn = [&] {
        std::vector<double> q(4);
        REQUIRE(rt->points_turn("p", q.data()));
        return q;
    };
    REQUIRE(rt->layout().panels.size() == 1);
    const BlueprintLayoutPanel& lp = rt->layout().panels[0];
    const float cx = std::round(lp.rect.x + 0.5f * lp.rect.w), cy = std::round(lp.rect.y + 0.55f * lp.rect.h);
    CHECK(rt->camera_area("p", cx, cy));
    CHECK_FALSE(rt->camera_area("p", lp.rect.x - 10.0f, cy));
    frame([&](ImGuiIO& io) { io.AddMousePosEvent(cx, cy); });
    const std::vector<double> press = turn();
    // A right press that wobbles one point: the box turns on that point, and its release puts the
    // turn of the press back.
    frame([](ImGuiIO& io) { io.AddMouseButtonEvent(1, true); });
    frame([&](ImGuiIO& io) { io.AddMousePosEvent(cx + 1.0f, cy); });
    CHECK(turn() != press);
    frame([](ImGuiIO& io) { io.AddMouseButtonEvent(1, false); });
    CHECK(turn() == press);
    for (int k = 0; k < 40; ++k) frame([](ImGuiIO&) {});
    CHECK(turn() == press);
    // A right drag of 3 points keeps its turn.
    frame([&](ImGuiIO& io) { io.AddMousePosEvent(cx, cy); });
    frame([](ImGuiIO& io) { io.AddMouseButtonEvent(1, true); });
    for (int k = 1; k <= 3; ++k) frame([&](ImGuiIO& io) { io.AddMousePosEvent(cx + float(k), cy); });
    const std::vector<double> turned = turn();
    CHECK(turned != press);
    frame([](ImGuiIO& io) { io.AddMouseButtonEvent(1, false); });
    CHECK(turn() == turned);
    // A double right click starts the box's own animation (a reset, or a turn onto a plane), which
    // its second release keeps: the box does not jump back to the turn before the double click.
    for (int k = 0; k < 40; ++k) frame([](ImGuiIO&) {});
    const std::vector<double> before_double = turn();
    frame([](ImGuiIO& io) { io.AddMouseButtonEvent(1, true); });
    frame([](ImGuiIO& io) { io.AddMouseButtonEvent(1, false); });
    frame([](ImGuiIO& io) { io.AddMouseButtonEvent(1, true); });
    for (int k = 0; k < 30; ++k) frame([](ImGuiIO&) {});   // longer than the animation
    const std::vector<double> animated = turn();
    CHECK(animated != before_double);
    frame([](ImGuiIO& io) { io.AddMouseButtonEvent(1, false); });
    CHECK(turn() == animated);
    for (int k = 0; k < 10; ++k) frame([](ImGuiIO&) {});
    CHECK(turn() == animated);
    c->with_context([&] { rt.reset(); });
}

TEST_CASE("programs: a runtime that goes takes its history back also after another runtime gave the event sink") {
    BlueprintOffscreen* c = canvas();
    if (!c || !c->native_device()) return;
    const blueprint::Blueprint s = arcs_blueprint(false);
    // The history and the values outlive the runtime that gave them, thus a host that still read
    // them would draw the arcs.
    caliper_builder::StepHistory kept;
    kept.configure(s);
    caliper_builder::ValueStore values;
    values.reset(s);
    const ex::ArcResources res = ex::arc_resources();
    keep_version(kept, "heads", res.heads, 0);
    keep_version(kept, "arcs", res.arcs, 0);
    keep_version(kept, "labels", res.labels, 0);
    auto first = std::make_unique<ArcsPanel>(c, s, canvas_layer(c));
    REQUIRE(first->running() != nullptr);
    first->rt->set_instrument_state(&values, &kept);
    // A second runtime gives the host its event sink, and no values or history.
    NoData source;
    Events events;
    std::unique_ptr<BlueprintRuntime> rt;
    c->with_context([&] { rt = std::make_unique<BlueprintRuntime>(c->textures()); });
    rt->set_scene_layer(canvas_layer(c));
    rt->set_source(&source);
    rt->set_instruments(&events, nullptr);
    first.reset();   // the first runtime goes: its history and values leave the host, the sink stays
    rt->set_blueprint(s);
    for (int k = 0; k < 4; ++k) render(1200, 520, [&](const ImRect& area) { rt->draw(area, c->look()); }, 2);
    caliper_live_views::SceneView* view = rt->scene_view_of("world");
    REQUIRE(view != nullptr);
    CHECK(view->draw_runtimes().empty());
    c->with_context([&] { rt.reset(); });
}

namespace {

blueprint::Piece make_inline_ui_piece(std::string name, std::string luau_src) {
    blueprint::Piece p;
    p.name = std::move(name);
    p.version = 1;
    p.description = "Inline UI piece test fixture";
    blueprint::Ui ui_spec;
    ui_spec.frame_ms = 8.0;
    p.ui = ui_spec;
    p.files["ui.luau"] = std::move(luau_src);
    p.hash = caliper_builder::programs::piece_hash(p);
    return p;
}

blueprint::Piece make_gain_draw_piece() {
    blueprint::Piece p;
    p.name = "gain_fill";
    p.version = 1;
    p.description = "Fullscreen color modulated by params.gain";
    blueprint::PieceParam gain;
    gain.name = "gain";
    gain.type = blueprint::ParamType::f32;
    gain.default_value = 0.0;
    gain.min = 0.0;
    gain.max = 1.0;
    p.params.push_back(gain);
    blueprint::Draw draw;
    draw.camera = blueprint::CameraMode::none;
    blueprint::DrawPass pass;
    pass.kind = blueprint::PassKind::render;
    pass.fragment = "fill";
    draw.passes.push_back(pass);
    p.draw = draw;
    p.files["draw.wgsl"] = R"(
@fragment
fn fill(in: CaliperFullscreen) -> @location(0) vec4<f32> {
    let g = clamp(params.gain, 0.0, 1.0);
    return vec4<f32>(g, 0.25, 1.0 - g, 1.0);
}
)";
    p.hash = caliper_builder::programs::piece_hash(p);
    return p;
}

blueprint::Piece make_cursor_draw_piece() {
    blueprint::Piece p;
    p.name = "cursor_fill";
    p.version = 1;
    p.description = "Fullscreen color encoding caliper_view.step and kept resource version";
    blueprint::Resource val;
    val.id = "val";
    val.layout.element = "f32";
    val.count = 4;
    val.publish = true;
    val.keep = 16;
    p.resources.push_back(val);
    blueprint::Derive derive;
    blueprint::DerivePass dpass;
    dpass.entry = "noop";
    dpass.workgroups = {1, 1, 1};
    dpass.writes = {"val"};
    derive.passes.push_back(dpass);
    p.derive = derive;
    blueprint::Draw draw;
    draw.camera = blueprint::CameraMode::none;
    blueprint::DrawPass pass;
    pass.kind = blueprint::PassKind::render;
    pass.fragment = "fill";
    draw.passes.push_back(pass);
    p.draw = draw;
    p.files["derive.wgsl"] = R"(
@compute @workgroup_size(1)
fn noop(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x == 0u) {
        val[0] = 0.0;
    }
}
)";
    p.files["draw.wgsl"] = R"(
@fragment
fn fill(in: CaliperFullscreen) -> @location(0) vec4<f32> {
    let r = clamp(f32(caliper_view.step.x) / 50.0, 0.0, 1.0);
    let g = clamp(val[0], 0.0, 1.0);
    let b = select(0.0, 1.0, caliper_view.step.w != 0u);
    return vec4<f32>(r, g, b, 1.0);
}
)";
    p.hash = caliper_builder::programs::piece_hash(p);
    return p;
}

std::size_t journal_event_count(const caliper_builder::Session& ses) {
    return caliper_builder::read_journal(ses.workspace() + "/journal/commands.jsonl").events.size();
}

caliper_builder::TensorData scalar_f32_tensor(float v) {
    caliper_builder::TensorResult r = caliper_builder::TensorData::allocate(caliper_builder::DType::f32, {1});
    REQUIRE(r.error.ok());
    *reinterpret_cast<float*>(r.tensor.mutable_data()) = v;
    return r.tensor;
}

void keep_f32_resource(caliper_builder::StepHistory& history, const std::string& prog_id,
                       const std::string& resource_id, std::int64_t step, float v0) {
    std::vector<float> vals = {v0, 0.0f, 0.0f, 0.0f};
    auto bytes = std::make_shared<std::vector<std::uint8_t>>(vals.size() * sizeof(float));
    std::memcpy(bytes->data(), vals.data(), bytes->size());
    caliper_builder::ResourceVersion rv;
    rv.step = step;
    rv.count = static_cast<std::uint32_t>(vals.size());
    rv.stride = static_cast<std::uint32_t>(sizeof(float));
    rv.bytes = std::move(bytes);
    history.append_resource(prog_id, resource_id, 16, {}, std::move(rv));
}

struct StubRunControl final : caliper_builder::RunControl {
    caliper_builder::RunState st;
    int pause_calls = 0;
    int set_param_calls = 0;

    StubRunControl() {
        st.attached = true;
        st.state = "running";
        st.step = 10;
        caliper_builder::RunParam lr;
        lr.name = "lr";
        lr.type = "float";
        lr.value = 0.01;
        lr.min = 0.0;
        lr.max = 1.0;
        st.params.push_back(lr);
    }
    caliper_builder::RunState state() override { return st; }
    caliper_builder::Error set_param(const std::string&, const nlohmann::json&) override {
        ++set_param_calls;
        return {};
    }
    caliper_builder::Error run_action(const std::string&) override { return {}; }
    caliper_builder::Error pause(caliper_builder::RunPauseOp, std::int64_t) override {
        ++pause_calls;
        return {};
    }
};

}  // namespace

namespace {

// A run that accepts every evaluation, as a live script does, and keeps the last one it got.
struct EvalRun final : caliper_builder::RunControl {
    caliper_builder::RunState st;
    std::vector<nlohmann::json> asked;
    EvalRun() {
        st.attached = true;
        st.state = "running";
        st.step = 10;
    }
    caliper_builder::RunState state() override { return st; }
    caliper_builder::Error set_param(const std::string&, const nlohmann::json&) override { return {}; }
    caliper_builder::Error run_action(const std::string&) override { return {}; }
    caliper_builder::Error pause(caliper_builder::RunPauseOp, std::int64_t) override { return {}; }
    caliper_builder::CommandOutput interpret(const std::string&, const nlohmann::json& params, std::uint32_t) override {
        asked.push_back(params);
        return caliper_builder::CommandOutput::ok(
            {{"request_id", asked.size()}, {"pending", true}, {"result", nullptr}});
    }
};

class ReplyLiveSource final : public caliper_builder::CatalogDataSource {
public:
    void set(const std::string& id, std::vector<float> values) {
        auto res = caliper_builder::TensorData::allocate(caliper_builder::DType::f32,
                                                         {1, static_cast<std::int64_t>(values.size())});
        REQUIRE(res.error.ok());
        std::memcpy(res.tensor.mutable_data(), values.data(), values.size() * sizeof(float));
        tensors_[id] = std::move(res.tensor);
        ++gen_;
    }
    std::uint64_t generation(const std::string& id) override { return tensors_.count(id) ? gen_ : 0; }
    caliper_builder::ServedData read(const std::string& id, const caliper_builder::ServedRequest&) override {
        caliper_builder::ServedData out;
        if (const auto it = tensors_.find(id); it != tensors_.end()) {
            out.generation = gen_;
            out.tabular = false;
            out.tensor = it->second;
            return out;
        }
        out.error = caliper_builder::Error("resolve.unavailable", "Live source " + id + " is empty.");
        return out;
    }

private:
    std::uint64_t gen_ = 1;
    std::map<std::string, caliper_builder::TensorData> tensors_;
};

}  // namespace

TEST_CASE("a piece's refused command shows in its panel's notice until a later command of the panel succeeds") {
    // The piece asks once for each value of the state "ask": 1 asks for 5,001 rows of scores, 2 for 5 rows,
    // 3 reads a panel that does not exist. It shows the tag of the reply it reads in the state "shown".
    const std::string ui_src = R"luau(
--!strict
local sent = 0
return {
    draw = function(_ctx: UiContext): ()
        local ask = state.get("ask") or 0
        if ask ~= sent then
            sent = ask
            if ask == 1 then
                local dx: { number } = {}
                local dy: { number } = {}
                for i = 1, 50 do dx[i] = i end
                for i = 1, 100 do dy[i] = i end
                cmd.run("run.eval", { shape = { 1, 1, 2, 2 }, values = { 0, 0, 0, 0 }, reply = "scores", tag = 1,
                                      expand = { affine = { dx = dx, dy = dy, angles = { 0 }, fill = 0 } } })
            elseif ask == 2 then
                cmd.run("run.eval", { shape = { 1, 1, 2, 2 }, values = { 0, 0, 0, 0 }, reply = "scores", tag = 7,
                                      expand = { affine = { dx = { 0, 1 }, dy = { 0, 1 }, angles = { 0 }, fill = 0 } } })
            elseif ask == 3 then
                cmd.run("panel.data", { panel = "nowhere" })
            end
        end
        local reply = sources.tensor("reply")
        if reply then
            state.set("shown", reply.values[1])
            ui.text("tag " .. tostring(reply.values[1]))
        else
            ui.text("no reply")
        end
    end,
}
)luau";
    const blueprint::Piece piece = make_inline_ui_piece("eval_asker", ui_src);
    const std::string ws = fresh_dir("piece-command-notice");
    auto opened = caliper_builder::Session::open(ws, {});
    REQUIRE_MESSAGE(opened.error.ok(), opened.error.message);
    std::unique_ptr<caliper_builder::Session> ses = std::move(opened.session);
    EvalRun run;
    ses->set_run_control(&run);
    auto live = std::make_shared<ReplyLiveSource>();
    ses->data_sources().set(caliper_builder::CatalogKind::live, live);

    blueprint::Blueprint bp = parse(R"(caliper_blueprint = 4
[[state]]
id = "ask"
type = "number"
default = 0.0
min = 0.0
max = 10.0

[[state]]
id = "shown"
type = "number"
default = 0.0
min = 0.0
max = 100.0

[[source]]
id = "reply"
catalog = "live:eval.reply"

[[panel]]
id = "eval"
primitive = "ui"
title = "Evaluation"
bind = { reply = "reply" }
)");
    bp.pieces.push_back(piece);
    blueprint::Program prog;
    prog.id = "p_eval";
    prog.panel = "eval";
    prog.piece = blueprint::PieceRef{piece.name, piece.version, piece.hash, blueprint::PieceFrom::inline_piece};
    bp.programs.push_back(prog);
    ok(*ses, "blueprint.new");
    ok(*ses, "blueprint.set_text", {{"text", blueprint::to_toml(bp)}});

    ImGuiContext* ctx = ImGui::CreateContext();
    ImGuiIO& io = ImGui::GetIO();
    io.IniFilename = nullptr;
    io.LogFilename = nullptr;
    io.DisplaySize = ImVec2(1600.0f, 400.0f);
    io.DeltaTime = 1.0f / 60.0f;
    unsigned char* font_px = nullptr;
    int font_w = 0, font_h = 0;
    io.Fonts->GetTexDataAsRGBA32(&font_px, &font_w, &font_h);

    caliper_host::BlueprintTextures textures;
    caliper_host::SessionPanelSource source(*ses);
    BlueprintRuntime rt(textures);
    rt.set_source(&source);
    rt.set_instruments(&ses->events(), ses->run_control());
    rt.set_instrument_state(&ses->values(), &ses->history());
    rt.set_blueprint(ses->open_blueprint()->blueprint);

    // One frame, then the piece's commands go through the queue as the page sends them, and their results
    // come back to the runtime on this thread.
    auto frame = [&] {
        ImGui::NewFrame();
        ImGui::SetNextWindowPos(ImVec2(0.0f, 0.0f));
        ImGui::SetNextWindowSize(ImVec2(1600.0f, 400.0f));
        ImGui::Begin("##notice_test", nullptr, ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_NoSavedSettings);
        rt.draw(ImRect(ImVec2(0.0f, 0.0f), ImVec2(1600.0f, 400.0f)), caliper_host::BlueprintLook{});
        ImGui::End();
        ImGui::Render();
        for (auto& uc : rt.take_ui_commands()) {
            caliper_builder::CommandInvocation inv;
            inv.name = uc.command.name;
            inv.args = uc.command.args;
            inv.origin = caliper_builder::CommandOrigin::agent;
            inv.client = "piece";
            inv.source_panel = uc.panel_id;
            const std::uint64_t generation = rt.blueprint_generation();
            auto result = ses->queue().submit(std::move(inv), caliper_builder::SubmitOptions{false});
            ses->queue().drain();
            rt.note_command_result(uc.panel_id, uc.command.name, result.get(), generation);
        }
    };
    auto set_state = [&](const char* id, double value) {
        ok(*ses, "state.set", {{"id", id}, {"value", value}});
    };
    blueprint::Reference shown;
    shown.kind = blueprint::Reference::Kind::state;
    shown.target = "shown";

    frame();
    frame();
    CHECK(rt.panel_notice("eval").empty());

    // Too many rows: the builder refuses, and the panel says so with both numbers, frame after frame.
    set_state("ask", 1);
    frame();
    frame();
    CHECK(run.asked.empty());
    const std::string refused = "run.eval was refused  This evaluation asks for 5,001 rows. The limit is 4,096.";
    CHECK(rt.panel_notice("eval") == refused);
    frame();
    CHECK(rt.panel_notice("eval") == refused);
    const auto drawn = rt.ui_panel_output("eval");
    REQUIRE(drawn.has_value());
    CHECK_FALSE(drawn->error_card);

    // A valid request succeeds: the notice goes, and the piece draws the reply of tag 7.
    set_state("ask", 2);
    frame();
    REQUIRE(run.asked.size() == 1);
    CHECK(run.asked.back()["tag"] == 7);
    live->set("live:eval.reply", {7.0f, 10.0f, -0.1f, -2.4f});
    frame();
    frame();
    CHECK(rt.panel_notice("eval").empty());
    CHECK(ses->values().value(shown) == doctest::Approx(7.0));

    // Any refused command of the panel shows the same way.
    set_state("ask", 3);
    frame();
    frame();
    CHECK(rt.panel_notice("eval").rfind("panel.data was refused  ", 0) == 0);

    ses->set_run_control(nullptr);
    ImGui::DestroyContext(ctx);
}

TEST_SUITE("gpu") {

TEST_CASE("continuous channel: same-frame state.set reaches WGSL params in both layout orders with zero cards, journal, or undo") {
    BlueprintOffscreen* c = canvas();
    if (!c || !c->native_device()) return;

    const std::string ui_src = R"luau(
--!strict
return {
    draw = function(ctx: UiContext): ()
        if ctx.frame >= 3 and ctx.frame <= 32 then
            local k = ctx.frame - 2
            state.set("gain", k / 30.0)
            -- Out-of-bounds and wrong-type writes must be safely refused without corrupting ValueStore.
            state.set("gain", 99.0)
            state.set("gain", "not_a_number")
        elseif ctx.frame == 33 then
            -- Rewriting the identical value must not spam redundant state events.
            state.set("gain", 1.0)
        end
        local g = state.get("gain")
        ui.text("gain=" .. tostring(g))
    end,
}
)luau";

    const blueprint::Piece ui_piece = make_inline_ui_piece("gain_driver", ui_src);
    const blueprint::Piece draw_piece = make_gain_draw_piece();

    for (bool ui_first : {true, false}) {
        CAPTURE(ui_first);
        const std::string ws = fresh_dir(ui_first ? "channel-state-ui-first" : "channel-state-scene-first");
        auto opened = caliper_builder::Session::open(ws, {});
        REQUIRE_MESSAGE(opened.error.ok(), opened.error.message);
        std::unique_ptr<caliper_builder::Session> ses = std::move(opened.session);

        blueprint::Blueprint bp = parse(std::string(R"(caliper_blueprint = 4
[[state]]
id = "gain"
type = "number"
default = 0.0
min = 0.0
max = 1.0

[[panel]]
id = "ctrl"
primitive = "ui"
title = "Control"

[[panel]]
id = "view"
primitive = "scene"
title = "View"

[layout]
split = "horizontal"
children = )") + (ui_first ? "[\"ctrl\", \"view\"]" : "[\"view\", \"ctrl\"]") + "\n");

        bp.pieces.push_back(ui_piece);
        bp.pieces.push_back(draw_piece);

        blueprint::Program ui_prog;
        ui_prog.id = "p_ctrl";
        ui_prog.panel = "ctrl";
        ui_prog.piece = blueprint::PieceRef{ui_piece.name, ui_piece.version, ui_piece.hash, blueprint::PieceFrom::inline_piece};
        bp.programs.push_back(ui_prog);

        blueprint::Program draw_prog;
        draw_prog.id = "p_view";
        draw_prog.panel = "view";
        draw_prog.piece = blueprint::PieceRef{draw_piece.name, draw_piece.version, draw_piece.hash, blueprint::PieceFrom::inline_piece};
        blueprint::Reference gain_ref;
        gain_ref.kind = blueprint::Reference::Kind::state;
        gain_ref.target = "gain";
        draw_prog.params["gain"] = gain_ref;
        bp.programs.push_back(draw_prog);

        ok(*ses, "blueprint.new");
        ok(*ses, "blueprint.set_text", {{"text", blueprint::to_toml(bp)}});
        const blueprint::Blueprint open_bp = ses->open_blueprint()->blueprint;

        const std::size_t journal_before = journal_event_count(*ses);
        const std::size_t undo_before = ses->registry().history_state(1000).undo.size();

        caliper_host::SessionPanelSource source(*ses);
        std::unique_ptr<BlueprintRuntime> rt;
        c->with_context([&] { rt = std::make_unique<BlueprintRuntime>(c->textures()); });
        rt->set_scene_layer(canvas_layer(c));
        rt->set_source(&source);
        rt->set_instruments(&ses->events(), nullptr);
        rt->set_instrument_state(&ses->values(), &ses->history());
        rt->set_blueprint(open_bp);

        // Two warm-up frames so the scene view initializes and compiles the WGSL piece.
        render(640, 320, [&](const ImRect& area) { rt->draw(area, c->look()); }, 2);
        caliper_live_views::SceneView* view = rt->scene_view_of("view");
        REQUIRE(view != nullptr);
        REQUIRE(view->draw_runtimes().size() == 1);
        REQUIRE_MESSAGE(view->draw_runtimes()[0]->status().state == caliper_draw::DrawState::running,
                        view->draw_runtimes()[0]->status().error.code << ": "
                                                                      << view->draw_runtimes()[0]->status().error.message);

        // 30-frame continuous drag: each frame k = 1..30 writes gain = k / 30.0.
        for (int k = 1; k <= 30; ++k) {
            CAPTURE(k);
            render(640, 320, [&](const ImRect& area) { rt->draw(area, c->look()); }, 1);
            const double expected_gain = static_cast<double>(k) / 30.0;

            const nlohmann::json store_val = ses->values().value(gain_ref);
            REQUIRE(store_val.is_number());
            CHECK(store_val.get<double>() == doctest::Approx(expected_gain).epsilon(1e-6));

            // No un-applied state writes left to submit to CommandQueue.
            CHECK(rt->take_ui_state_writes().empty());

            // Read back the rendered GPU pixels from the exact same frame!
            std::vector<std::uint8_t> rgba;
            std::string why;
            REQUIRE_MESSAGE(view->read_pixels(&rgba, &why), why);
            const std::uint32_t cx = view->width() / 2;
            const std::uint32_t cy = view->height() / 2;
            const std::size_t off = (static_cast<std::size_t>(cy) * view->width() + cx) * 4;
            REQUIRE(off + 3 < rgba.size());
            const int got_r = rgba[off + 0];
            const int got_b = rgba[off + 2];
            const int exp_r = static_cast<int>(std::lround(expected_gain * 255.0));
            const int exp_b = static_cast<int>(std::lround((1.0 - expected_gain) * 255.0));
            CHECK(std::abs(got_r - exp_r) <= 2);
            CHECK(std::abs(got_b - exp_b) <= 2);
        }

        // Frame 33 rewrites the identical gain = 1.0: verify zero redundant state events.
        const std::uint64_t seq_after_drag =
            ses->events().read(0, caliper_builder::EventFilter{{caliper_builder::EventKind::state}, {}}, 1024).cursor;
        render(640, 320, [&](const ImRect& area) { rt->draw(area, c->look()); }, 1);
        const auto noop_state_events =
            ses->events().read(seq_after_drag, caliper_builder::EventFilter{{caliper_builder::EventKind::state}, {}}, 64);
        CHECK(noop_state_events.events.empty());

        CHECK(ses->registry().pending_approvals().empty());
        CHECK(journal_event_count(*ses) == journal_before);
        CHECK(ses->registry().history_state(1000).undo.size() == undo_before);
        c->with_context([&] { rt.reset(); });
    }
}

TEST_CASE("continuous channel: same-frame cursor.set and cursor.step scrub updates history, ValueStore, DrawHost, and sibling panels") {
    BlueprintOffscreen* c = canvas();
    if (!c || !c->native_device()) return;

    // Frame 3..7 scrub across kept steps {10, 20, 30, 40, 50}:
    // frame 3: cursor.set(10) -> step 10, live=false
    // frame 4: cursor.set(30) -> step 30, live=false
    // frame 5: cursor.step(-1) -> step 20, live=false
    // frame 6: cursor.set(40) -> step 40, live=false
    // frame 7: cursor.follow() -> step 50, live=true
    const std::string ui_src = R"luau(
--!strict
return {
    draw = function(ctx: UiContext): ()
        if ctx.frame == 3 then
            cursor.set(10)
        elseif ctx.frame == 4 then
            cursor.set(30)
        elseif ctx.frame == 5 then
            cursor.step(-1)
        elseif ctx.frame == 6 then
            cursor.set(40)
        elseif ctx.frame == 7 then
            cursor.follow()
        elseif ctx.frame == 8 then
            -- Redundant cursor.follow() while already live must emit zero cursor events.
            cursor.follow()
        end
        local c = cursor.get()
        ui.text("step=" .. tostring(c.step))
    end,
}
)luau";

    const blueprint::Piece ui_piece = make_inline_ui_piece("cursor_scrubber", ui_src);
    const blueprint::Piece draw_piece = make_cursor_draw_piece();

    struct Expect {
        std::int64_t step;
        bool live;
    };
    const std::vector<Expect> expected = {
        {10, false},
        {30, false},
        {20, false},
        {40, false},
        {50, true},
    };

    for (bool ui_first : {true, false}) {
        CAPTURE(ui_first);
        const std::string ws = fresh_dir(ui_first ? "channel-cursor-ui-first" : "channel-cursor-scene-first");
        auto opened = caliper_builder::Session::open(ws, {});
        REQUIRE_MESSAGE(opened.error.ok(), opened.error.message);
        std::unique_ptr<caliper_builder::Session> ses = std::move(opened.session);
        caliper_host::CatalogProviders providers = caliper_host::register_catalog_providers(*ses, nullptr, nullptr);
        REQUIRE_MESSAGE(providers.error.ok(), providers.error.message);
        REQUIRE(providers.live);

        const float latest_val = 50.0f;
        caliper_host::LiveCatalog::ViewFrame vf;
        vf.name = "act";
        vf.kind = CALIPER_LIVE_KIND_HEATMAP;
        vf.updates = 1;
        vf.has_payload = true;
        vf.dtype = caliper_builder::DType::f32;
        vf.shape = {1};
        vf.data = reinterpret_cast<const std::uint8_t*>(&latest_val);
        vf.payload_bytes = sizeof(latest_val);
        providers.live->apply(true, "cursor-scrub-test", {vf});

        blueprint::Blueprint bp = parse(std::string(R"(caliper_blueprint = 4
[[source]]
id = "act"
catalog = "live:act"
history = 16

[[panel]]
id = "scrubber"
primitive = "ui"
title = "Scrubber"

[[panel]]
id = "view"
primitive = "scene"
title = "View"

[[panel]]
id = "probe"
primitive = "text"
title = "Probe"
bind = { value = "act" }

[layout]
split = "horizontal"
children = )") + (ui_first ? "[\"scrubber\", \"view\", \"probe\"]" : "[\"probe\", \"view\", \"scrubber\"]") + "\n");

        bp.pieces.push_back(ui_piece);
        bp.pieces.push_back(draw_piece);

        blueprint::Program ui_prog;
        ui_prog.id = "p_scrub";
        ui_prog.panel = "scrubber";
        ui_prog.piece = blueprint::PieceRef{ui_piece.name, ui_piece.version, ui_piece.hash, blueprint::PieceFrom::inline_piece};
        bp.programs.push_back(ui_prog);

        blueprint::Program draw_prog;
        draw_prog.id = "p_view";
        draw_prog.panel = "view";
        draw_prog.piece = blueprint::PieceRef{draw_piece.name, draw_piece.version, draw_piece.hash, blueprint::PieceFrom::inline_piece};
        bp.programs.push_back(draw_prog);

        ok(*ses, "blueprint.new");
        ok(*ses, "blueprint.set_text", {{"text", blueprint::to_toml(bp)}});
        const blueprint::Blueprint open_bp = ses->open_blueprint()->blueprint;

        // Populate both kept source snapshots and kept piece resource versions at steps 10..50.
        for (std::int64_t s : {10, 20, 30, 40, 50}) {
            ses->history().append("live:act", s, scalar_f32_tensor(static_cast<float>(s)));
            keep_f32_resource(ses->history(), "p_view", "val", s, static_cast<float>(s) / 50.0f);
        }
        ses->values().set_cursor(ses->history().cursor());

        const std::size_t journal_before = journal_event_count(*ses);
        const std::size_t undo_before = ses->registry().history_state(1000).undo.size();

        caliper_host::SessionPanelSource source(*ses);
        std::unique_ptr<BlueprintRuntime> rt;
        c->with_context([&] { rt = std::make_unique<BlueprintRuntime>(c->textures()); });
        rt->set_scene_layer(canvas_layer(c));
        rt->set_source(&source);
        rt->set_instruments(&ses->events(), nullptr);
        rt->set_instrument_state(&ses->values(), &ses->history());
        rt->set_blueprint(open_bp);

        // Two warm-up frames at live step 50.
        render(900, 300, [&](const ImRect& area) { rt->draw(area, c->look()); }, 2);
        caliper_live_views::SceneView* view = rt->scene_view_of("view");
        REQUIRE(view != nullptr);
        REQUIRE(view->draw_runtimes().size() == 1);
        REQUIRE_MESSAGE(view->draw_runtimes()[0]->status().state == caliper_draw::DrawState::running,
                        view->draw_runtimes()[0]->status().error.code << ": "
                                                                      << view->draw_runtimes()[0]->status().error.message);

        blueprint::Reference cursor_step_ref;
        cursor_step_ref.kind = blueprint::Reference::Kind::state;
        cursor_step_ref.target = blueprint::kCursorState;
        cursor_step_ref.field = "step";

        for (std::size_t i = 0; i < expected.size(); ++i) {
            const Expect ex = expected[i];
            CAPTURE(i);
            CAPTURE(ex.step);
            CAPTURE(ex.live);
            render(900, 300, [&](const ImRect& area) { rt->draw(area, c->look()); }, 1);

            // 1. StepHistory cursor updated on the exact same frame.
            CHECK(ses->history().cursor().step == ex.step);
            CHECK(ses->history().cursor().live == ex.live);

            // 2. ValueStore cursor state updated on the exact same frame.
            CHECK(ses->values().value(cursor_step_ref) == ex.step);

            // 3. DrawHost kept resource version and caliper_view.step updated on the exact same frame.
            CHECK(view->draw_runtimes()[0]->status().resource_step == ex.step);
            std::vector<std::uint8_t> rgba;
            std::string why;
            REQUIRE_MESSAGE(view->read_pixels(&rgba, &why), why);
            const std::uint32_t cx = view->width() / 2;
            const std::uint32_t cy = view->height() / 2;
            const std::size_t off = (static_cast<std::size_t>(cy) * view->width() + cx) * 4;
            REQUIRE(off + 3 < rgba.size());
            const int exp_ch = static_cast<int>(std::lround((static_cast<double>(ex.step) / 50.0) * 255.0));
            const int exp_live = ex.live ? 255 : 0;
            CHECK(std::abs(static_cast<int>(rgba[off + 0]) - exp_ch) <= 2);  // caliper_view.step.x
            CHECK(std::abs(static_cast<int>(rgba[off + 1]) - exp_ch) <= 2);  // kept resource val[0]
            CHECK(std::abs(static_cast<int>(rgba[off + 2]) - exp_live) <= 2); // caliper_view.step.w (live)

            // 4. Sibling panel ("probe") resolved kept snapshot for ex.step on the exact same frame.
            const caliper_host::PreparedPanel* probe = rt->prepared("probe");
            REQUIRE(probe != nullptr);
            CHECK(probe->text.has_value);
            REQUIRE(probe->text.value_json.is_number());
            CHECK(probe->text.value_json.get<double>() == doctest::Approx(static_cast<double>(ex.step)));
        }

        // Verify 5 cursor events emitted with origin "ui", and frame 8 no-op follow emits 0 more.
        const auto scrub_events =
            ses->events().read(0, caliper_builder::EventFilter{{caliper_builder::EventKind::cursor}, {}}, 64);
        CHECK(scrub_events.events.size() == 5);
        for (const auto& ev : scrub_events.events) CHECK(ev.origin == "ui");
        render(900, 300, [&](const ImRect& area) { rt->draw(area, c->look()); }, 1);
        const auto noop_cursor_events = ses->events().read(
            scrub_events.cursor, caliper_builder::EventFilter{{caliper_builder::EventKind::cursor}, {}}, 64);
        CHECK(noop_cursor_events.events.empty());

        CHECK(ses->registry().pending_approvals().empty());
        CHECK(journal_event_count(*ses) == journal_before);
        CHECK(ses->registry().history_state(1000).undo.size() == undo_before);

        c->with_context([&] { rt.reset(); });
        caliper_host::unregister_catalog_providers(*ses);
    }
}

}  // TEST_SUITE("gpu")

TEST_CASE("continuous channel: cmd.run run.pause and run.set_param from UI piece still queue with agent/piece and trigger review cards") {
    const std::string ui_src = R"luau(
--!strict
return {
    draw = function(ctx: UiContext): ()
        if ctx.frame == 1 then
            state.set("gain", 0.5)
            cmd.run("run.pause", { op = "pause" })
            cmd.run("run.set_param", { name = "lr", value = 0.001 })
        end
        ui.text("cmds")
    end,
}
)luau";

    const blueprint::Piece ui_piece = make_inline_ui_piece("cmd_review_driver", ui_src);
    const std::string ws = fresh_dir("channel-review-cards");
    auto opened = caliper_builder::Session::open(ws, {});
    REQUIRE_MESSAGE(opened.error.ok(), opened.error.message);
    std::unique_ptr<caliper_builder::Session> ses = std::move(opened.session);
    StubRunControl run_ctrl;
    ses->set_run_control(&run_ctrl);

    blueprint::Blueprint bp = parse(R"(caliper_blueprint = 4
[[state]]
id = "gain"
type = "number"
default = 0.0
min = 0.0
max = 1.0

[[panel]]
id = "ctrl"
primitive = "ui"
title = "Control"
)");
    bp.pieces.push_back(ui_piece);
    blueprint::Program ui_prog;
    ui_prog.id = "p_ctrl";
    ui_prog.panel = "ctrl";
    ui_prog.piece = blueprint::PieceRef{ui_piece.name, ui_piece.version, ui_piece.hash, blueprint::PieceFrom::inline_piece};
    bp.programs.push_back(ui_prog);

    ok(*ses, "blueprint.new");
    ok(*ses, "blueprint.set_text", {{"text", blueprint::to_toml(bp)}});
    const blueprint::Blueprint open_bp = ses->open_blueprint()->blueprint;

    // Minimal headless ImGui context for BlueprintRuntime::draw().
    ImGuiContext* ctx = ImGui::CreateContext();
    ImGuiIO& io = ImGui::GetIO();
    io.IniFilename = nullptr;
    io.LogFilename = nullptr;
    io.DisplaySize = ImVec2(640.0f, 360.0f);
    io.DeltaTime = 1.0f / 60.0f;
    unsigned char* font_px = nullptr;
    int font_w = 0, font_h = 0;
    io.Fonts->GetTexDataAsRGBA32(&font_px, &font_w, &font_h);

    caliper_host::BlueprintTextures textures;
    caliper_host::SessionPanelSource source(*ses);
    BlueprintRuntime rt(textures);
    rt.set_source(&source);
    rt.set_instruments(&ses->events(), ses->run_control());
    rt.set_instrument_state(&ses->values(), &ses->history());
    rt.set_blueprint(open_bp);

    ImGui::NewFrame();
    ImGui::SetNextWindowPos(ImVec2(0.0f, 0.0f));
    ImGui::SetNextWindowSize(ImVec2(640.0f, 360.0f));
    ImGui::Begin("##review_test", nullptr, ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_NoSavedSettings);
    rt.draw(ImRect(ImVec2(0.0f, 0.0f), ImVec2(640.0f, 360.0f)), caliper_host::BlueprintLook{});
    ImGui::End();
    ImGui::Render();

    // state.set applied directly during draw(): ValueStore updated, no state writes left for queue.
    blueprint::Reference gain_ref;
    gain_ref.kind = blueprint::Reference::Kind::state;
    gain_ref.target = "gain";
    CHECK(ses->values().value(gain_ref) == doctest::Approx(0.5));
    CHECK(rt.take_ui_state_writes().empty());

    // cmd.run calls stay in take_ui_commands() and route through CommandQueue as agent/piece -> review cards!
    const auto cmds = rt.take_ui_commands();
    REQUIRE(cmds.size() == 2);
    CHECK(cmds[0].command.name == "run.pause");
    CHECK(cmds[1].command.name == "run.set_param");

    for (const auto& uc : cmds) {
        caliper_builder::CommandInvocation inv;
        inv.name = uc.command.name;
        inv.args = uc.command.args;
        inv.origin = caliper_builder::CommandOrigin::agent;
        inv.client = "piece";
        ses->queue().submit(std::move(inv), caliper_builder::SubmitOptions{false});
    }
    ses->queue().drain();

    const auto pending = ses->registry().pending_approvals();
    REQUIRE(pending.size() == 2);
    CHECK(pending[0].invocation.name == "run.pause");
    CHECK(pending[0].invocation.origin == caliper_builder::CommandOrigin::agent);
    CHECK(pending[0].invocation.client == "piece");
    CHECK(pending[1].invocation.name == "run.set_param");
    CHECK(pending[1].invocation.origin == caliper_builder::CommandOrigin::agent);
    CHECK(pending[1].invocation.client == "piece");
    CHECK(run_ctrl.pause_calls == 0);
    CHECK(run_ctrl.set_param_calls == 0);

    ses->set_run_control(nullptr);
    ImGui::DestroyContext(ctx);
}

TEST_CASE("live blueprint runtime: multi-panel page shares display budget, overlaps idle workers, and keeps interactive writes") {
    const std::string writer_src = R"luau(
--!strict
return {
    draw = function(ctx: UiContext): ()
        local g = state.get("gain") :: number
        if ui.button("Bump") then
            state.set("gain", g + 0.25)
        end
        ui.text(string.format("writer 0123456789 frame=%d gain=%.2f", ctx.frame, g))
        if state.get("use_scene") :: boolean then
            if scene.begin("hold", 64, 32) then
                scene.finish()
            end
        end
    end,
}
)luau";
    const std::string reader_src = R"luau(
--!strict
return {
    draw = function(ctx: UiContext): ()
        local g = state.get("gain") :: number
        ui.text(string.format("reader 0123456789 frame=%d gain=%.2f", ctx.frame, g))
        state.set("seen", g)
    end,
}
)luau";

    const std::string ws = fresh_dir("live-multi-panel-budget");
    auto opened = caliper_builder::Session::open(ws, {});
    REQUIRE_MESSAGE(opened.error.ok(), opened.error.message);
    std::unique_ptr<caliper_builder::Session> ses = std::move(opened.session);

    blueprint::Blueprint bp = parse(R"(caliper_blueprint = 4
[[state]]
id = "gain"
type = "number"
default = 0.25
min = 0.0
max = 2.0

[[state]]
id = "seen"
type = "number"
default = 0.0
min = 0.0
max = 2.0

[[state]]
id = "use_scene"
type = "boolean"
default = false

[[panel]]
id = "p0"
primitive = "ui"
title = "Writer"

[[panel]]
id = "p1"
primitive = "ui"
title = "Reader 1"

[[panel]]
id = "p2"
primitive = "ui"
title = "Reader 2"

[[panel]]
id = "p3"
primitive = "ui"
title = "Reader 3"
)");
    const blueprint::Piece writer_piece = make_inline_ui_piece("live_writer_panel", writer_src);
    const blueprint::Piece reader_piece = make_inline_ui_piece("live_reader_panel", reader_src);
    bp.pieces.push_back(writer_piece);
    bp.pieces.push_back(reader_piece);
    for (int i = 0; i < 4; ++i) {
        blueprint::Program prog;
        prog.id = "prog_p" + std::to_string(i);
        prog.panel = "p" + std::to_string(i);
        const blueprint::Piece& piece = (i == 0) ? writer_piece : reader_piece;
        prog.piece = blueprint::PieceRef{piece.name, piece.version, piece.hash, blueprint::PieceFrom::inline_piece};
        bp.programs.push_back(std::move(prog));
    }

    ok(*ses, "blueprint.new");
    ok(*ses, "blueprint.set_text", {{"text", blueprint::to_toml(bp)}});
    const blueprint::Blueprint open_bp = ses->open_blueprint()->blueprint;

    struct ScopedImGuiContexts {
        ImGuiContext* imgui = ImGui::CreateContext();
        ImPlotContext* plot = ImPlot::CreateContext();
        ImPlot3DContext* plot3d = ImPlot3D::CreateContext();

        ~ScopedImGuiContexts() {
            ImPlot3D::DestroyContext(plot3d);
            ImPlot::DestroyContext(plot);
            ImGui::DestroyContext(imgui);
        }
    };
    ScopedLiveWaitClock wait_clock;
    // Declared before BlueprintRuntime so rt destructs before the ImGui contexts on every exit path.
    ScopedImGuiContexts contexts;
    ImGuiIO& io = ImGui::GetIO();
    io.IniFilename = nullptr;
    io.LogFilename = nullptr;
    io.DisplaySize = ImVec2(960.0f, 540.0f);
    io.DeltaTime = 1.0f / 60.0f;
    io.ConfigFlags |= ImGuiConfigFlags_NavEnableKeyboard;
    io.BackendFlags |= ImGuiBackendFlags_RendererHasTextures | ImGuiBackendFlags_RendererHasVtxOffset;

    caliper_host::BlueprintTextures textures;
    caliper_host::SessionPanelSource source(*ses);
    BlueprintRuntime rt(textures, /*live_pieces=*/true);
    rt.set_source(&source);
    rt.set_instruments(&ses->events(), ses->run_control());
    rt.set_instrument_state(&ses->values(), &ses->history());
    rt.set_blueprint(open_bp);

    std::map<std::string, int> reserve_calls;
    rt.set_reserve([&](const caliper_host::BlueprintPanelFrame& frame) -> float {
        ++reserve_calls[frame.id];
        return 0.0f;
    });

    auto draw_frame = [&](ImVec2 mouse = ImVec2(-1.0f, -1.0f), bool set_button = false, bool down = false) {
        reserve_calls.clear();
        if (mouse.x >= 0.0f && mouse.y >= 0.0f) {
            io.AddMousePosEvent(mouse.x, mouse.y);
            if (set_button) io.AddMouseButtonEvent(ImGuiMouseButton_Left, down);
        }
        ImGui::NewFrame();
        ImGui::SetNextWindowPos(ImVec2(0.0f, 0.0f));
        ImGui::SetNextWindowSize(io.DisplaySize);
        ImGui::Begin("##live_multi_panel_test", nullptr,
                     ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_NoSavedSettings);
        rt.draw(ImRect(ImVec2(0.0f, 0.0f), io.DisplaySize), caliper_host::BlueprintLook{});
        ImGui::End();
        ImGui::Render();
        for (auto* texture : ImGui::GetPlatformIO().Textures) {
            if (texture->Status == ImTextureStatus_WantCreate ||
                texture->Status == ImTextureStatus_WantUpdates) {
                texture->SetTexID(reinterpret_cast<ImTextureID>(texture));
                texture->SetStatus(ImTextureStatus_OK);
            } else if (texture->Status == ImTextureStatus_WantDestroy) {
                texture->SetTexID(ImTextureID_Invalid);
                texture->SetStatus(ImTextureStatus_Destroyed);
            }
        }
    };

    auto wait_until = [&](auto pred) {
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
        while (!pred() && std::chrono::steady_clock::now() < deadline) {
            draw_frame();
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        REQUIRE(pred());
    };

    // Warm up until all four live panels have published at least 2 frames and are Idle.
    wait_until([&] {
        for (int i = 0; i < 4; ++i) {
            const std::string id = "p" + std::to_string(i);
            const auto out = rt.ui_panel_output(id);
            const auto* host = rt.ui_panel_host(id);
            if (!out || !out->error.ok() || out->frames < 2 || !host || host->busy() || host->has_ready_live_frame())
                return false;
        }
        return true;
    });

    // 1. Verify multi-panel worker overlap, shared display-frame budget capping, and single reserve_() per panel.
    // A renderer-service request gate keeps p0 deterministically in Generation::Drawing until UiLivePanel::draw
    // polls/awaits it, independent of CPU speed or OS thread scheduling.
    auto set_use_scene = [&](bool enabled) {
        const auto err = ses->values().set_state(
            "use_scene", nlohmann::json(enabled), "test", caliper_builder::CommandOrigin::ui, nullptr);
        REQUIRE_MESSAGE(err.ok(), err.message);
    };
    {
        set_use_scene(true);
        int await_calls = 0;
        double first_budget_ms = 0.0;
        bool siblings_ready_during_p0 = false;
        wait_clock.clock.on_await = [&](std::chrono::steady_clock::duration remaining) {
            ++await_calls;
            first_budget_ms = std::chrono::duration<double, std::milli>(remaining).count();
            const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
            while (std::chrono::steady_clock::now() < deadline) {
                const auto* h1 = rt.ui_panel_host("p1");
                const auto* h2 = rt.ui_panel_host("p2");
                const auto* h3 = rt.ui_panel_host("p3");
                if (h1 && h1->has_ready_live_frame() && h2 && h2->has_ready_live_frame() &&
                    h3 && h3->has_ready_live_frame()) {
                    siblings_ready_during_p0 = true;
                    break;
                }
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
            // Burn the entire 16 ms shared display-frame budget in p0.
            wait_clock.advance(remaining);
            return false;
        };
        draw_frame();
        wait_clock.clock.on_await = nullptr;

        CHECK(await_calls == 1);
        CHECK(first_budget_ms == doctest::Approx(caliper_ui::limits::kQualityFrameMs));
        CHECK(siblings_ready_during_p0);
        CHECK_FALSE(rt.ui_panel_output("p0")->published);
        // Siblings p1..p3 were kicked in parallel before p0 waited and publish on this exact frame
        // even though 0 ms of the shared display budget remained.
        for (int i = 1; i < 4; ++i) {
            const auto out = rt.ui_panel_output("p" + std::to_string(i));
            REQUIRE(out.has_value());
            CHECK(out->published);
        }
        // reserve_() must run at most once per panel per display frame (F9).
        for (int i = 0; i < 4; ++i) CHECK(reserve_calls["p" + std::to_string(i)] == 1);

        // Drain p0 cleanly back to Idle before resetting read scene-gate state.
        wait_until([&] {
            const auto* h0 = rt.ui_panel_host("p0");
            return h0 && !h0->busy() && !h0->has_ready_live_frame();
        });
        set_use_scene(false);
    }

    // 2. Interactive click on p0: verify exact same-frame propagation to siblings (no retry loop).
    const auto p0_out = rt.ui_panel_output("p0");
    REQUIRE(p0_out.has_value());
    ImVec2 bump_center{0.0f, 0.0f};
    bool found_bump = false;
    for (const auto& w : p0_out->widgets) {
        if (w.kind == "button" && w.label == "Bump") {
            bump_center = ImVec2(w.rect[0] + w.rect[2] * 0.5f, w.rect[1] + w.rect[3] * 0.5f);
            found_bump = true;
            break;
        }
    }
    REQUIRE(found_bump);

    blueprint::Reference gain_ref;
    gain_ref.kind = blueprint::Reference::Kind::state;
    gain_ref.target = "gain";
    blueprint::Reference seen_ref;
    seen_ref.kind = blueprint::Reference::Kind::state;
    seen_ref.target = "seen";

    draw_frame(bump_center, /*set_button=*/true, /*down=*/true);
    REQUIRE(rt.ui_panel_output("p0")->published);

    draw_frame(bump_center, /*set_button=*/true, /*down=*/false);
    CHECK(rt.ui_panel_output("p0")->published);
    CHECK(ses->values().value(gain_ref) == doctest::Approx(0.5));
    CHECK(ses->values().value(seen_ref) == doctest::Approx(0.5));

    // 3. Non-text keyboard activation on focused p0 while stationary mouse rests on sibling p1 (F2):
    // keyboard_owner must take priority over passive hover so p0 writes and siblings see it on the same frame.
    REQUIRE(caliper_ui::UiPieceInput::keyboard_owner(*contexts.imgui) == &rt.ui_panel_host("p0")->piece_input());
    const ImRect p1_rect = rt.last_draw_links().panel_rects.at("p1");
    const ImVec2 p1_center((p1_rect.Min.x + p1_rect.Max.x) * 0.5f, (p1_rect.Min.y + p1_rect.Max.y) * 0.5f);
    draw_frame(p1_center, /*set_button=*/false, /*down=*/false);
    draw_frame();  // Stationary mouse over p1 (MouseDelta == 0).

    // Make the navigation cursor visible inside focused p0 using DownArrow, then activate Bump with Space.
    io.AddKeyEvent(ImGuiKey_DownArrow, true);
    draw_frame();
    io.AddKeyEvent(ImGuiKey_DownArrow, false);
    draw_frame();

    io.AddKeyEvent(ImGuiKey_Space, true);
    draw_frame();
    const bool space_on_press = std::abs(ses->values().value(gain_ref).get<double>() - 0.75) < 1e-6;
    if (space_on_press) {
        CHECK(ses->values().value(seen_ref) == doctest::Approx(0.75));
    }
    io.AddKeyEvent(ImGuiKey_Space, false);
    draw_frame();
    CHECK(ses->values().value(gain_ref) == doctest::Approx(0.75));
    CHECK(ses->values().value(seen_ref) == doctest::Approx(0.75));

    // 4. Delayed-write completion (F7): p0 exceeds its budget on the click frame, finishes in the
    // background, and on the next idle frame publishes BEFORE siblings p1..p3 are kicked.
    draw_frame(bump_center, /*set_button=*/true, /*down=*/true);
    REQUIRE(rt.ui_panel_output("p0")->published);
    {
        int await_calls = 0;
        wait_clock.clock.on_await = [&](std::chrono::steady_clock::duration) {
            ++await_calls;
            if (await_calls == 1) {
                // Pause p0 mid-draw (spend 10 ms, leaving 6 ms so p1..p3 still finish and return to Idle).
                wait_clock.advance(10);
                return false;
            }
            return true;
        };
        draw_frame(bump_center, /*set_button=*/true, /*down=*/false);
        wait_clock.clock.on_await = nullptr;
    }
    CHECK_FALSE(rt.ui_panel_output("p0")->published);
    CHECK(ses->values().value(gain_ref) == doctest::Approx(0.75));
    CHECK(ses->values().value(seen_ref) == doctest::Approx(0.75));

    // Wait until p0's worker finishes its delayed click frame in the background while p1..p3 are Idle.
    const auto ready_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (!rt.ui_panel_host("p0")->has_ready_live_frame() && std::chrono::steady_clock::now() < ready_deadline) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    REQUIRE(rt.ui_panel_host("p0")->has_ready_live_frame());
    for (int i = 1; i < 4; ++i) {
        const auto* sibling = rt.ui_panel_host("p" + std::to_string(i));
        REQUIRE(sibling != nullptr);
        CHECK_FALSE(sibling->busy());
        CHECK_FALSE(sibling->has_ready_live_frame());
    }

    // One idle display frame (zero user input): p0 must publish gain=1.0 BEFORE p1..p3 kick,
    // so seen==1.0 propagates on that exact frame with no stale sibling dispatch.
    draw_frame();
    CHECK(rt.ui_panel_output("p0")->published);
    CHECK(ses->values().value(gain_ref) == doctest::Approx(1.0));
    CHECK(ses->values().value(seen_ref) == doctest::Approx(1.0));
    for (int i = 0; i < 4; ++i) {
        const auto out = rt.ui_panel_output("p" + std::to_string(i));
        REQUIRE(out.has_value());
        CHECK(out->error.ok());
    }
}

TEST_CASE("live blueprint runtime: idle text focus yields to hover and overlap, control hover keeps keyboard priority, and ready panels preempt passive hover") {
    const std::string text_panel_src = R"luau(
--!strict
return {
    draw = function(ctx: UiContext): ()
        local cur = state.get("note") :: string
        local next_text, changed = ui.input_text("Note", cur)
        if changed then
            state.set("note", next_text)
        end
        local hovered = state.get("p1_hovered") :: number
        state.set("p0_saw_hover", hovered)
        ui.text(string.format("0123456789 QZ note=%s hover=%d frame=%d", next_text, hovered, ctx.frame))
        if state.get("use_scene") :: boolean then
            if scene.begin("hold", 64, 32) then
                scene.finish()
            end
        end
    end,
}
)luau";
    const std::string hover_panel_src = R"luau(
--!strict
return {
    draw = function(ctx: UiContext): ()
        local clicks = state.get("p1_clicks") :: number
        if ui.button("HoverTarget", 140, 32) then
            clicks += 1
            state.set("p1_clicks", clicks)
        end
        local hovered = if ui.item_hovered() then 1 else 0
        state.set("p1_hovered", hovered)
        local cur = state.get("note") :: string
        state.set("note_seen", cur)
        ui.text(string.format("0123456789 QZ seen=%s clicks=%d hov=%d frame=%d", cur, clicks, hovered, ctx.frame))
    end,
}
)luau";
    const std::string sibling_src = R"luau(
--!strict
return {
    draw = function(ctx: UiContext): ()
        local cur = state.get("note") :: string
        state.set("p2_saw_note", cur)
        ui.text(string.format("0123456789 QZ sib=%s frame=%d", cur, ctx.frame))
    end,
}
)luau";

    const std::string ws = fresh_dir("live-input-priority-r2");
    auto opened = caliper_builder::Session::open(ws, {});
    REQUIRE_MESSAGE(opened.error.ok(), opened.error.message);
    std::unique_ptr<caliper_builder::Session> ses = std::move(opened.session);

    blueprint::Blueprint bp = parse(R"(caliper_blueprint = 4
[[state]]
id = "ctrl_val"
type = "number"
default = 0.5
min = 0.0
max = 1.0

[[state]]
id = "note"
type = "text"
default = ""

[[state]]
id = "note_seen"
type = "text"
default = ""

[[state]]
id = "p2_saw_note"
type = "text"
default = ""

[[state]]
id = "p1_hovered"
type = "integer"
default = 0
min = 0
max = 10

[[state]]
id = "p0_saw_hover"
type = "integer"
default = 0
min = 0
max = 10

[[state]]
id = "p1_clicks"
type = "integer"
default = 0
min = 0
max = 10

[[state]]
id = "use_scene"
type = "boolean"
default = false

[[panel]]
id = "p0"
primitive = "ui"
title = "Editor"

[[panel]]
id = "p1"
primitive = "ui"
title = "Hover"

[[panel]]
id = "p2"
primitive = "ui"
title = "Sibling"

[[control]]
id = "ctrl"
kind = "slider"
title = "Control"
bind = "state:ctrl_val"
options = { min = 0.0, max = 1.0 }
)");
    const blueprint::Piece text_piece = make_inline_ui_piece("live_text_focus_panel", text_panel_src);
    const blueprint::Piece hover_piece = make_inline_ui_piece("live_hover_priority_panel", hover_panel_src);
    const blueprint::Piece sib_piece = make_inline_ui_piece("live_sibling_priority_panel", sibling_src);
    bp.pieces.push_back(text_piece);
    bp.pieces.push_back(hover_piece);
    bp.pieces.push_back(sib_piece);
    const std::array<std::pair<const char*, const blueprint::Piece*>, 3> panel_pieces = {{
        {"p0", &text_piece},
        {"p1", &hover_piece},
        {"p2", &sib_piece},
    }};
    for (const auto& [pid, piece] : panel_pieces) {
        blueprint::Program prog;
        prog.id = std::string("prog_") + pid;
        prog.panel = pid;
        prog.piece = blueprint::PieceRef{piece->name, piece->version, piece->hash, blueprint::PieceFrom::inline_piece};
        bp.programs.push_back(std::move(prog));
    }

    ok(*ses, "blueprint.new");
    ok(*ses, "blueprint.set_text", {{"text", blueprint::to_toml(bp)}});
    const blueprint::Blueprint open_bp = ses->open_blueprint()->blueprint;

    struct ScopedImGuiContexts {
        ImGuiContext* imgui = ImGui::CreateContext();
        ImPlotContext* plot = ImPlot::CreateContext();
        ImPlot3DContext* plot3d = ImPlot3D::CreateContext();

        ~ScopedImGuiContexts() {
            ImPlot3D::DestroyContext(plot3d);
            ImPlot::DestroyContext(plot);
            ImGui::DestroyContext(imgui);
        }
    };
    ScopedLiveWaitClock wait_clock;
    ScopedImGuiContexts contexts;
    ImGuiIO& io = ImGui::GetIO();
    io.IniFilename = nullptr;
    io.LogFilename = nullptr;
    io.DisplaySize = ImVec2(960.0f, 540.0f);
    io.DeltaTime = 1.0f / 60.0f;
    io.ConfigFlags |= ImGuiConfigFlags_NavEnableKeyboard;
    io.BackendFlags |= ImGuiBackendFlags_RendererHasTextures | ImGuiBackendFlags_RendererHasVtxOffset;

    caliper_host::BlueprintTextures textures;
    caliper_host::SessionPanelSource source(*ses);
    BlueprintRuntime rt(textures, /*live_pieces=*/true);
    rt.set_source(&source);
    rt.set_instruments(&ses->events(), ses->run_control());
    rt.set_instrument_state(&ses->values(), &ses->history());
    rt.set_blueprint(open_bp);

    const ImRect bp_area(ImVec2(0.0f, 0.0f), ImVec2(900.0f, 500.0f));
    const ImVec2 outside_pos(930.0f, 520.0f);

    auto draw_frame = [&](ImVec2 mouse = ImVec2(-1.0f, -1.0f), bool set_button = false, bool down = false) {
        if (mouse.x >= 0.0f && mouse.y >= 0.0f) {
            io.AddMousePosEvent(mouse.x, mouse.y);
            if (set_button) io.AddMouseButtonEvent(ImGuiMouseButton_Left, down);
        }
        ImGui::NewFrame();
        ImGui::SetNextWindowPos(ImVec2(0.0f, 0.0f));
        ImGui::SetNextWindowSize(io.DisplaySize);
        ImGui::Begin("##live_r2_priority_test", nullptr,
                     ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_NoSavedSettings);
        rt.draw(bp_area, caliper_host::BlueprintLook{});
        ImGui::End();
        ImGui::Render();
        for (auto* texture : ImGui::GetPlatformIO().Textures) {
            if (texture->Status == ImTextureStatus_WantCreate ||
                texture->Status == ImTextureStatus_WantUpdates) {
                texture->SetTexID(reinterpret_cast<ImTextureID>(texture));
                texture->SetStatus(ImTextureStatus_OK);
            } else if (texture->Status == ImTextureStatus_WantDestroy) {
                texture->SetTexID(ImTextureID_Invalid);
                texture->SetStatus(ImTextureStatus_Destroyed);
            }
        }
    };

    auto wait_until = [&](auto pred) {
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
        while (!pred() && std::chrono::steady_clock::now() < deadline) {
            draw_frame();
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        REQUIRE(pred());
    };

    auto state_ref = [](const char* id) {
        blueprint::Reference ref;
        ref.kind = blueprint::Reference::Kind::state;
        ref.target = id;
        return ref;
    };

    draw_frame(outside_pos, false, false);
    wait_until([&] {
        for (const char* id : {"p0", "p1", "p2"}) {
            const auto out = rt.ui_panel_output(id);
            const auto* host = rt.ui_panel_host(id);
            if (!out || !out->error.ok() || out->frames < 2 || !host || host->busy() || host->has_ready_live_frame())
                return false;
        }
        return rt.last_draw_links().control_rects.count("ctrl") == 1;
    });

    // Locate p0's input_text, p1's HoverTarget button, and ctrl's slider rect.
    const auto p0_out = rt.ui_panel_output("p0");
    REQUIRE(p0_out.has_value());
    REQUIRE_FALSE(p0_out->widgets.empty());
    const auto& field = p0_out->widgets.front().rect;
    const ImVec2 field_pos(field[0] + field[2] * 0.25f, field[1] + field[3] * 0.5f);

    const auto p1_out = rt.ui_panel_output("p1");
    REQUIRE(p1_out.has_value());
    ImVec2 hover_btn(0.0f, 0.0f);
    bool found_hover_btn = false;
    for (const auto& w : p1_out->widgets) {
        if (w.kind == "button" && w.label == "HoverTarget") {
            hover_btn = ImVec2(w.rect[0] + w.rect[2] * 0.5f, w.rect[1] + w.rect[3] * 0.5f);
            found_hover_btn = true;
            break;
        }
    }
    REQUIRE(found_hover_btn);

    const ImRect ctrl_rect = rt.last_draw_links().control_rects.at("ctrl");
    const ImVec2 ctrl_center((ctrl_rect.Min.x + ctrl_rect.Max.x) * 0.5f, (ctrl_rect.Min.y + ctrl_rect.Max.y) * 0.5f);

    // Focus p0's ui.input_text widget via click.
    draw_frame(field_pos, true, true);
    draw_frame(field_pos, true, false);
    draw_frame();
    REQUIRE(caliper_ui::UiPieceInput::keyboard_captured(*contexts.imgui));
    REQUIRE(caliper_ui::UiPieceInput::keyboard_owner(*contexts.imgui) == &rt.ui_panel_host("p0")->piece_input());
    CHECK_FALSE(caliper_ui::UiPieceInput::has_pending_input(*contexts.imgui));

    // A (R2-F1): On an idle frame while p0 holds active text focus, siblings p1 and p2 must still
    // kick in parallel before p0 awaits (zero serial fallback).
    {
        const auto err = ses->values().set_state(
            "use_scene", nlohmann::json(true), "test", caliper_builder::CommandOrigin::ui, nullptr);
        REQUIRE_MESSAGE(err.ok(), err.message);
        int await_calls = 0;
        bool siblings_ready_during_p0 = false;
        wait_clock.clock.on_await = [&](std::chrono::steady_clock::duration remaining) {
            ++await_calls;
            const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
            while (std::chrono::steady_clock::now() < deadline) {
                const auto* h1 = rt.ui_panel_host("p1");
                const auto* h2 = rt.ui_panel_host("p2");
                if (h1 && h1->has_ready_live_frame() && h2 && h2->has_ready_live_frame()) {
                    siblings_ready_during_p0 = true;
                    break;
                }
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
            wait_clock.advance(remaining);
            return false;
        };
        draw_frame();
        wait_clock.clock.on_await = nullptr;

        CHECK(await_calls == 1);
        CHECK(siblings_ready_during_p0);
        CHECK_FALSE(rt.ui_panel_output("p0")->published);
        CHECK(rt.ui_panel_output("p1")->published);
        CHECK(rt.ui_panel_output("p2")->published);
        wait_until([&] {
            const auto* h0 = rt.ui_panel_host("p0");
            return h0 && !h0->busy() && !h0->has_ready_live_frame();
        });
        REQUIRE_MESSAGE(
            ses->values().set_state("use_scene", nlohmann::json(false), "test",
                                    caliper_builder::CommandOrigin::ui, nullptr).ok(),
            "clear use_scene");
    }

    // B (R2-F1): Moving the mouse onto sibling p1 while p0 holds idle text focus must prioritize p1
    // so p1's hover write reaches p0 on the exact same frame.
    REQUIRE(caliper_ui::UiPieceInput::keyboard_captured(*contexts.imgui));
    draw_frame(hover_btn, false, false);
    CHECK(ses->values().value(state_ref("p1_hovered")).get<int>() == 1);
    CHECK(ses->values().value(state_ref("p0_saw_hover")).get<int>() == 1);
    CHECK(caliper_ui::UiPieceInput::keyboard_captured(*contexts.imgui));

    // C (R2-F2): Resting the mouse passively over Pass-0 control leaf `ctrl` must NOT suppress
    // keyboard priority when typing or pressing keys into focused p0.
    draw_frame(ctrl_center, false, false);
    draw_frame();  // Stationary passive hover over control leaf.
    REQUIRE(caliper_ui::UiPieceInput::keyboard_captured(*contexts.imgui));
    REQUIRE(caliper_ui::UiPieceInput::keyboard_owner(*contexts.imgui) == &rt.ui_panel_host("p0")->piece_input());

    io.AddInputCharacter('Q');
    draw_frame();
    CHECK(ses->values().value(state_ref("note")).get<std::string>() == "Q");
    CHECK(ses->values().value(state_ref("note_seen")).get<std::string>() == "Q");
    CHECK(ses->values().value(state_ref("p2_saw_note")).get<std::string>() == "Q");

    // Non-character key (Backspace) while mouse rests passively over `ctrl` also propagates same-frame.
    io.AddKeyEvent(ImGuiKey_Backspace, true);
    draw_frame();
    const bool erased_on_press = ses->values().value(state_ref("note")).get<std::string>().empty();
    if (erased_on_press) {
        CHECK(ses->values().value(state_ref("note_seen")).get<std::string>().empty());
        CHECK(ses->values().value(state_ref("p2_saw_note")).get<std::string>().empty());
    }
    io.AddKeyEvent(ImGuiKey_Backspace, false);
    draw_frame();
    CHECK(ses->values().value(state_ref("note")).get<std::string>().empty());
    CHECK(ses->values().value(state_ref("note_seen")).get<std::string>().empty());
    CHECK(ses->values().value(state_ref("p2_saw_note")).get<std::string>().empty());

    // D (R2-F4): While the mouse rests passively over p1 (idle hover, MouseDelta == 0), a completed
    // delayed write in p0 must partition ahead of passively hovered p1 so p1 sees the write on that frame.
    draw_frame(hover_btn, false, false);
    draw_frame();  // Stationary passive hover over p1 (MouseDelta == 0).
    REQUIRE(caliper_ui::UiPieceInput::keyboard_owner(*contexts.imgui) == &rt.ui_panel_host("p0")->piece_input());
    {
        int await_calls = 0;
        wait_clock.clock.on_await = [&](std::chrono::steady_clock::duration) {
            ++await_calls;
            if (await_calls == 1) {
                wait_clock.advance(10);
                return false;
            }
            return true;
        };
        io.AddInputCharacter('Z');
        draw_frame();
        wait_clock.clock.on_await = nullptr;
    }
    CHECK_FALSE(rt.ui_panel_output("p0")->published);
    CHECK(ses->values().value(state_ref("note")).get<std::string>().empty());
    CHECK(ses->values().value(state_ref("note_seen")).get<std::string>().empty());

    const auto ready_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (!rt.ui_panel_host("p0")->has_ready_live_frame() && std::chrono::steady_clock::now() < ready_deadline) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    REQUIRE(rt.ui_panel_host("p0")->has_ready_live_frame());
    REQUIRE_FALSE(rt.ui_panel_host("p1")->busy());
    REQUIRE_FALSE(rt.ui_panel_host("p1")->has_ready_live_frame());

    // Idle frame with mouse still resting passively over p1: ready p0 must partition to index 0
    // ahead of passively hovered p1, publishing "Z" before p1 and p2 kick.
    draw_frame();
    CHECK(rt.ui_panel_output("p0")->published);
    CHECK(ses->values().value(state_ref("note")).get<std::string>() == "Z");
    CHECK(ses->values().value(state_ref("note_seen")).get<std::string>() == "Z");
    CHECK(ses->values().value(state_ref("p2_saw_note")).get<std::string>() == "Z");

    // E (R2-F2): Single-frame enter + click + leave on p1 ending outside all panels leaves
    // priority_ui_panel empty and drag_hold false, yet defer_first_kick + unrouted MouseButton
    // guard must preserve the click without prematurely kicking p1 before observe().
    draw_frame(outside_pos, false, false);
    draw_frame();
    io.ConfigInputTrickleEventQueue = false;
    io.AddMousePosEvent(hover_btn.x, hover_btn.y);
    io.AddMouseButtonEvent(ImGuiMouseButton_Left, true);
    io.AddMouseButtonEvent(ImGuiMouseButton_Left, false);
    io.AddMousePosEvent(outside_pos.x, outside_pos.y);
    {
        ImGui::NewFrame();
        // Restore trickling after NewFrame() so p1's private context steps press then release cleanly
        // while the host InputEventsTrail holds all four events from the single host frame.
        io.ConfigInputTrickleEventQueue = true;
        CHECK(io.MousePos.x == doctest::Approx(outside_pos.x));
        CHECK(io.MousePos.y == doctest::Approx(outside_pos.y));
        CHECK_FALSE(io.MouseDown[ImGuiMouseButton_Left]);
        CHECK_FALSE(io.MouseClicked[ImGuiMouseButton_Left]);
        CHECK_FALSE(io.MouseReleased[ImGuiMouseButton_Left]);
        CHECK_FALSE(caliper_ui::UiPieceInput::has_pending_keyboard_input(*contexts.imgui));
        CHECK(caliper_ui::UiPieceInput::has_pending_input(*contexts.imgui));
        ImGui::SetNextWindowPos(ImVec2(0.0f, 0.0f));
        ImGui::SetNextWindowSize(io.DisplaySize);
        ImGui::Begin("##live_r2_priority_test", nullptr,
                     ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_NoSavedSettings);
        rt.draw(bp_area, caliper_host::BlueprintLook{});
        ImGui::End();
        ImGui::Render();
        for (auto* texture : ImGui::GetPlatformIO().Textures) {
            if (texture->Status == ImTextureStatus_WantCreate ||
                texture->Status == ImTextureStatus_WantUpdates) {
                texture->SetTexID(reinterpret_cast<ImTextureID>(texture));
                texture->SetStatus(ImTextureStatus_OK);
            } else if (texture->Status == ImTextureStatus_WantDestroy) {
                texture->SetTexID(ImTextureID_Invalid);
                texture->SetStatus(ImTextureStatus_Destroyed);
            }
        }
    }
    if (ses->values().value(state_ref("p1_clicks")).get<int>() == 0) {
        // Private context trickles down and up across two private frames.
        draw_frame();
    }
    CHECK(ses->values().value(state_ref("p1_clicks")).get<int>() == 1);
}

TEST_CASE("live blueprint runtime: queued action batches propagate before sibling kicks and non-UI motion keeps idle focus parallel") {
    const std::string p0_src = R"luau(
--!strict
return {
    draw = function(ctx: UiContext): ()
        local cur = state.get("note") :: string
        local next_text, changed = ui.input_text("Note", cur)
        if changed then
            state.set("note", next_text)
        end
        local p1_clicks = state.get("p1_clicks") :: number
        state.set("p0_saw_p1_clicks", p1_clicks)
        local p1_out = state.get("p1_out_tag") :: number
        state.set("p0_saw_tag", p1_out)
        ui.text(string.format("0123456789 RB note=%s p1c=%d tag=%d frame=%d", next_text, p1_clicks, p1_out, ctx.frame))
        local scene_steps = state.get("p0_scene_steps") :: number
        if scene_steps > 0 then
            if scene.begin("hold_p0", 64, 32) then
                for i = 1, scene_steps do
                    scene.points("pts_" .. tostring(i), {xs = {i}, ys = {i}})
                end
                scene.finish()
            end
        end
    end,
}
)luau";
    const std::string p1_src = R"luau(
--!strict
return {
    draw = function(ctx: UiContext): ()
        local clicks = state.get("p1_clicks") :: number
        if ui.button("BumpP1", 140, 32) then
            clicks += 1
            state.set("p1_clicks", clicks)
        end
        local cur = state.get("note") :: string
        state.set("p1_saw_note", cur)
        local tag = state.get("p1_tag") :: number
        state.set("p1_out_tag", tag)
        ui.text(string.format("0123456789 RB seen=%s clicks=%d tag=%d frame=%d", cur, clicks, tag, ctx.frame))
        if state.get("p1_scene") :: boolean then
            if scene.begin("hold_p1", 64, 32) then
                scene.finish()
            end
        end
    end,
}
)luau";
    const std::string p2_src = R"luau(
--!strict
return {
    draw = function(ctx: UiContext): ()
        local cur = state.get("note") :: string
        state.set("p2_saw_note", cur)
        local p1_clicks = state.get("p1_clicks") :: number
        state.set("p2_saw_p1_clicks", p1_clicks)
        ui.text(string.format("0123456789 RB sib=%s p1c=%d frame=%d", cur, p1_clicks, ctx.frame))
    end,
}
)luau";

    const std::string ws = fresh_dir("live-queued-batches-r4");
    auto opened = caliper_builder::Session::open(ws, {});
    REQUIRE_MESSAGE(opened.error.ok(), opened.error.message);
    std::unique_ptr<caliper_builder::Session> ses = std::move(opened.session);

    blueprint::Blueprint bp = parse(R"(caliper_blueprint = 4
[[state]]
id = "note"
type = "text"
default = ""

[[state]]
id = "p1_saw_note"
type = "text"
default = ""

[[state]]
id = "p2_saw_note"
type = "text"
default = ""

[[state]]
id = "p1_clicks"
type = "integer"
default = 0
min = 0
max = 20

[[state]]
id = "p0_saw_p1_clicks"
type = "integer"
default = 0
min = 0
max = 20

[[state]]
id = "p2_saw_p1_clicks"
type = "integer"
default = 0
min = 0
max = 20

[[state]]
id = "p1_tag"
type = "integer"
default = 0
min = 0
max = 100

[[state]]
id = "p1_out_tag"
type = "integer"
default = 0
min = 0
max = 100

[[state]]
id = "p0_saw_tag"
type = "integer"
default = 0
min = 0
max = 100

[[state]]
id = "p0_scene_steps"
type = "integer"
default = 0
min = 0
max = 10

[[state]]
id = "p1_scene"
type = "boolean"
default = false

[[panel]]
id = "p0"
primitive = "ui"
title = "Editor"

[[panel]]
id = "p1"
primitive = "ui"
title = "Action"

[[panel]]
id = "p2"
primitive = "ui"
title = "Reader"
)");
    const blueprint::Piece p0_piece = make_inline_ui_piece("live_r4_p0", p0_src);
    const blueprint::Piece p1_piece = make_inline_ui_piece("live_r4_p1", p1_src);
    const blueprint::Piece p2_piece = make_inline_ui_piece("live_r4_p2", p2_src);
    bp.pieces.push_back(p0_piece);
    bp.pieces.push_back(p1_piece);
    bp.pieces.push_back(p2_piece);
    const std::array<std::pair<const char*, const blueprint::Piece*>, 3> panel_pieces = {{
        {"p0", &p0_piece},
        {"p1", &p1_piece},
        {"p2", &p2_piece},
    }};
    for (const auto& [pid, piece] : panel_pieces) {
        blueprint::Program prog;
        prog.id = std::string("prog_") + pid;
        prog.panel = pid;
        prog.piece = blueprint::PieceRef{piece->name, piece->version, piece->hash, blueprint::PieceFrom::inline_piece};
        bp.programs.push_back(std::move(prog));
    }

    ok(*ses, "blueprint.new");
    ok(*ses, "blueprint.set_text", {{"text", blueprint::to_toml(bp)}});
    const blueprint::Blueprint open_bp = ses->open_blueprint()->blueprint;

    struct ScopedImGuiContexts {
        ImGuiContext* imgui = ImGui::CreateContext();
        ImPlotContext* plot = ImPlot::CreateContext();
        ImPlot3DContext* plot3d = ImPlot3D::CreateContext();

        ~ScopedImGuiContexts() {
            ImPlot3D::DestroyContext(plot3d);
            ImPlot::DestroyContext(plot);
            ImGui::DestroyContext(imgui);
        }
    };
    ScopedLiveWaitClock wait_clock;
    ScopedImGuiContexts contexts;
    ImGuiIO& io = ImGui::GetIO();
    io.IniFilename = nullptr;
    io.LogFilename = nullptr;
    io.DisplaySize = ImVec2(960.0f, 540.0f);
    io.DeltaTime = 1.0f / 60.0f;
    io.ConfigFlags |= ImGuiConfigFlags_NavEnableKeyboard;
    io.BackendFlags |= ImGuiBackendFlags_RendererHasTextures | ImGuiBackendFlags_RendererHasVtxOffset;

    caliper_host::BlueprintTextures textures;
    caliper_host::SessionPanelSource source(*ses);
    BlueprintRuntime rt(textures, /*live_pieces=*/true);
    rt.set_source(&source);
    rt.set_instruments(&ses->events(), ses->run_control());
    rt.set_instrument_state(&ses->values(), &ses->history());
    rt.set_blueprint(open_bp);

    const ImRect bp_area(ImVec2(0.0f, 0.0f), ImVec2(900.0f, 500.0f));
    const ImVec2 outside_a(915.0f, 515.0f);
    const ImVec2 outside_b(945.0f, 530.0f);

    auto draw_frame = [&](ImVec2 mouse = ImVec2(-1.0f, -1.0f), bool set_button = false, bool down = false,
                          const std::function<void()>& before_draw = nullptr) {
        if (mouse.x >= 0.0f && mouse.y >= 0.0f) {
            io.AddMousePosEvent(mouse.x, mouse.y);
            if (set_button) io.AddMouseButtonEvent(ImGuiMouseButton_Left, down);
        }
        ImGui::NewFrame();
        if (before_draw) before_draw();
        ImGui::SetNextWindowPos(ImVec2(0.0f, 0.0f));
        ImGui::SetNextWindowSize(io.DisplaySize);
        ImGui::Begin("##live_r4_test", nullptr,
                     ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_NoSavedSettings);
        rt.draw(bp_area, caliper_host::BlueprintLook{});
        ImGui::End();
        ImGui::Render();
        for (auto* texture : ImGui::GetPlatformIO().Textures) {
            if (texture->Status == ImTextureStatus_WantCreate ||
                texture->Status == ImTextureStatus_WantUpdates) {
                texture->SetTexID(reinterpret_cast<ImTextureID>(texture));
                texture->SetStatus(ImTextureStatus_OK);
            } else if (texture->Status == ImTextureStatus_WantDestroy) {
                texture->SetTexID(ImTextureID_Invalid);
                texture->SetStatus(ImTextureStatus_Destroyed);
            }
        }
    };

    auto wait_until = [&](auto pred) {
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
        while (!pred() && std::chrono::steady_clock::now() < deadline) {
            draw_frame();
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        REQUIRE(pred());
    };

    auto state_ref = [](const char* id) {
        blueprint::Reference ref;
        ref.kind = blueprint::Reference::Kind::state;
        ref.target = id;
        return ref;
    };

    auto set_state = [&](const char* id, nlohmann::json value) {
        const auto err = ses->values().set_state(
            id, std::move(value), "test", caliper_builder::CommandOrigin::ui, nullptr);
        REQUIRE_MESSAGE(err.ok(), err.message);
    };

    auto prepare_ready_panel = [&](const std::string& target_id, const char* before_target,
                                   const std::function<void()>& enable_scene_gate) {
        enable_scene_gate();
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
        while (std::chrono::steady_clock::now() < deadline) {
            const std::uint64_t before_frames = before_target ? rt.ui_panel_output(before_target)->frames : 0;
            bool paused_target = false;
            wait_clock.clock.on_await = [&](std::chrono::steady_clock::duration) {
                if (paused_target) return true;
                if (before_target && rt.ui_panel_output(before_target)->frames == before_frames) return true;
                paused_target = true;
                wait_clock.advance(2);
                return false;
            };
            draw_frame();
            wait_clock.clock.on_await = nullptr;
            const auto settle_deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(50);
            while (!rt.ui_panel_host(target_id)->has_ready_live_frame() &&
                   std::chrono::steady_clock::now() < settle_deadline) {
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
            if (rt.ui_panel_host(target_id)->has_ready_live_frame()) break;
        }
        REQUIRE(rt.ui_panel_host(target_id)->has_ready_live_frame());
        for (const char* oid : {"p0", "p1", "p2"}) {
            if (target_id == oid) continue;
            const auto* oh = rt.ui_panel_host(oid);
            REQUIRE(oh != nullptr);
            CHECK_FALSE(oh->busy());
            CHECK_FALSE(oh->has_ready_live_frame());
        }
    };

    draw_frame(outside_a, false, false);
    wait_until([&] {
        for (const char* id : {"p0", "p1", "p2"}) {
            const auto out = rt.ui_panel_output(id);
            const auto* host = rt.ui_panel_host(id);
            if (!out || !out->error.ok() || out->frames < 2 || !host || host->busy() || host->has_ready_live_frame())
                return false;
        }
        return true;
    });

    const auto p0_out = rt.ui_panel_output("p0");
    REQUIRE(p0_out.has_value());
    REQUIRE_FALSE(p0_out->widgets.empty());
    const auto& field = p0_out->widgets.front().rect;
    const ImVec2 field_pos(field[0] + field[2] * 0.25f, field[1] + field[3] * 0.5f);

    const auto p1_out = rt.ui_panel_output("p1");
    REQUIRE(p1_out.has_value());
    ImVec2 p1_btn(0.0f, 0.0f);
    bool found_p1_btn = false;
    for (const auto& w : p1_out->widgets) {
        if (w.kind == "button" && w.label == "BumpP1") {
            p1_btn = ImVec2(w.rect[0] + w.rect[2] * 0.5f, w.rect[1] + w.rect[3] * 0.5f);
            found_p1_btn = true;
            break;
        }
    }
    REQUIRE(found_p1_btn);

    // 1 (R3-F1): p0 queues a character during a delayed-publish frame (N). On frame N+1 with zero
    // new host events, p0 must consume its queued batch and propagate the write before siblings kick.
    draw_frame(field_pos, true, true);
    draw_frame(field_pos, true, false);
    draw_frame(outside_a, false, false);
    draw_frame();
    REQUIRE(caliper_ui::UiPieceInput::keyboard_captured(*contexts.imgui));
    REQUIRE(caliper_ui::UiPieceInput::keyboard_owner(*contexts.imgui) == &rt.ui_panel_host("p0")->piece_input());

    prepare_ready_panel("p0", nullptr, [&] { set_state("p0_scene_steps", 1); });

    // Frame N: publish p0's prior ready frame while typing 'R' into p0.
    io.AddInputCharacter('R');
    draw_frame();
    CHECK(rt.ui_panel_output("p0")->published);
    CHECK(ses->values().value(state_ref("note")).get<std::string>().empty());
    CHECK_FALSE(rt.ui_panel_host("p0")->busy());
    CHECK_FALSE(rt.ui_panel_host("p0")->has_ready_live_frame());
    CHECK(rt.ui_panel_host("p0")->piece_input().has_queued_action_batch());
    set_state("p0_scene_steps", 0);

    // Frame N+1 (zero new host events): p0 consumes 'R' and propagates to p1 and p2 on this frame.
    draw_frame(ImVec2(-1.0f, -1.0f), false, false, [&] {
        CHECK(caliper_ui::UiPieceInput::has_pending_keyboard_input(*contexts.imgui));
        CHECK(caliper_ui::UiPieceInput::has_pending_input(*contexts.imgui));
    });
    CHECK(rt.ui_panel_output("p0")->published);
    CHECK(ses->values().value(state_ref("note")).get<std::string>() == "R");
    CHECK(ses->values().value(state_ref("p1_saw_note")).get<std::string>() == "R");
    CHECK(ses->values().value(state_ref("p2_saw_note")).get<std::string>() == "R");

    // 2 (R3-F1): p1 at layout index 1 queues a click release during a delayed-publish frame (N)
    // while the pointer ends outside all panels. On frame N+1 with zero new host events, p1 must
    // run first, consume its queued click, and propagate p1_clicks == 1 to p0 and p2.
    draw_frame(p1_btn, true, true);
    REQUIRE(rt.ui_panel_output("p1")->published);
    prepare_ready_panel("p1", nullptr, [&] { set_state("p1_scene", true); });

    // Frame N: release BumpP1 and move pointer outside all panels in one host frame while p1 publishes.
    io.ConfigInputTrickleEventQueue = false;
    io.AddMouseButtonEvent(ImGuiMouseButton_Left, false);
    io.AddMousePosEvent(outside_a.x, outside_a.y);
    draw_frame(ImVec2(-1.0f, -1.0f), false, false, [&] { io.ConfigInputTrickleEventQueue = true; });
    CHECK(rt.ui_panel_output("p1")->published);
    CHECK(ses->values().value(state_ref("p1_clicks")).get<int>() == 0);
    CHECK_FALSE(rt.ui_panel_host("p1")->busy());
    CHECK_FALSE(rt.ui_panel_host("p1")->has_ready_live_frame());
    CHECK(rt.ui_panel_host("p1")->piece_input().has_queued_action_batch());
    CHECK_FALSE(rt.ui_panel_host("p0")->piece_input().has_queued_action_batch());
    set_state("p1_scene", false);

    // Frame N+1 (zero new host events, mouse outside all panels): p1 consumes its click before p0 and p2 kick.
    draw_frame(ImVec2(-1.0f, -1.0f), false, false, [&] {
        CHECK(io.MousePos.x == doctest::Approx(outside_a.x));
        CHECK(io.MousePos.y == doctest::Approx(outside_a.y));
        CHECK_FALSE(caliper_ui::UiPieceInput::has_pending_keyboard_input(*contexts.imgui));
        CHECK(caliper_ui::UiPieceInput::has_pending_input(*contexts.imgui));
    });
    CHECK(rt.ui_panel_output("p1")->published);
    CHECK(ses->values().value(state_ref("p1_clicks")).get<int>() == 1);
    CHECK(ses->values().value(state_ref("p0_saw_p1_clicks")).get<int>() == 1);
    CHECK(ses->values().value(state_ref("p2_saw_p1_clicks")).get<int>() == 1);

    // 3 (R3-F1 busy guard): A mid-draw busy() slow p0 holding a queued batch (not ready_to_publish)
    // must NOT starve fast idle siblings p1 and p2; once p0 finishes and becomes idle, its queued
    // batch is consumed and propagated on the next frame.
    set_state("note", "");
    draw_frame(field_pos, true, true);
    draw_frame(field_pos, true, false);
    draw_frame(outside_a, false, false);
    draw_frame();
    REQUIRE(caliper_ui::UiPieceInput::keyboard_captured(*contexts.imgui));
    REQUIRE(caliper_ui::UiPieceInput::keyboard_owner(*contexts.imgui) == &rt.ui_panel_host("p0")->piece_input());
    REQUIRE(ses->values().value(state_ref("note")).get<std::string>().empty());

    // Start a 5-request slow draw on p0 and keep p0 in Generation::Drawing across three display frames
    // while retaining wait_left_ budget for Frame N+1's on_await overlap check.
    set_state("p0_scene_steps", 3);
    {
        int await_calls = 0;
        wait_clock.clock.on_await = [&](std::chrono::steady_clock::duration) {
            ++await_calls;
            if (await_calls == 1) {
                wait_clock.advance(4);
                return false;
            }
            return true;
        };
        draw_frame();
        wait_clock.clock.on_await = nullptr;
    }
    REQUIRE(rt.ui_panel_host("p0")->busy());
    REQUIRE_FALSE(rt.ui_panel_host("p0")->has_ready_live_frame());

    // Frame N: queue character 'B' into busy p0 while p0 stays in Generation::Drawing and p1/p2 stay idle.
    {
        int await_calls = 0;
        wait_clock.clock.on_await = [&](std::chrono::steady_clock::duration) {
            ++await_calls;
            if (await_calls == 1) {
                wait_clock.advance(4);
                return false;
            }
            return true;
        };
        io.AddInputCharacter('B');
        draw_frame();
        wait_clock.clock.on_await = nullptr;
    }
    REQUIRE(rt.ui_panel_host("p0")->busy());
    REQUIRE_FALSE(rt.ui_panel_host("p0")->has_ready_live_frame());
    REQUIRE(rt.ui_panel_host("p0")->piece_input().has_queued_action_batch());
    REQUIRE_FALSE(rt.ui_panel_host("p1")->busy());
    REQUIRE_FALSE(rt.ui_panel_host("p2")->busy());

    // Frame N+1 (zero new host events): busy p0 holds a queued batch, yet fast siblings p1 and p2
    // must still kick in parallel before p0 waits and publish on frame N+1.
    {
        int await_calls = 0;
        bool siblings_ready_during_p0 = false;
        wait_clock.clock.on_await = [&](std::chrono::steady_clock::duration remaining) {
            ++await_calls;
            const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
            while (std::chrono::steady_clock::now() < deadline) {
                const auto* h1 = rt.ui_panel_host("p1");
                const auto* h2 = rt.ui_panel_host("p2");
                if (h1 && h1->has_ready_live_frame() && h2 && h2->has_ready_live_frame()) {
                    siblings_ready_during_p0 = true;
                    break;
                }
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
            wait_clock.advance(remaining);
            return false;
        };
        draw_frame();
        wait_clock.clock.on_await = nullptr;

        CHECK(await_calls == 1);
        CHECK(siblings_ready_during_p0);
        CHECK_FALSE(rt.ui_panel_output("p0")->published);
        CHECK(rt.ui_panel_output("p1")->published);
        CHECK(rt.ui_panel_output("p2")->published);
    }

    // Let p0 finish its slow frame cleanly; the queued 'B' remains pending until p0 is idle,
    // then consumes and propagates "B" to p1 and p2 on the next frame.
    wait_until([&] {
        const auto* h0 = rt.ui_panel_host("p0");
        return rt.ui_panel_output("p0")->published && h0 && !h0->busy() && !h0->has_ready_live_frame();
    });
    CHECK(ses->values().value(state_ref("note")).get<std::string>().empty());
    CHECK_FALSE(rt.ui_panel_host("p0")->busy());
    CHECK(rt.ui_panel_host("p0")->piece_input().has_queued_action_batch());
    set_state("p0_scene_steps", 0);

    draw_frame();
    CHECK(rt.ui_panel_output("p0")->published);
    CHECK(ses->values().value(state_ref("note")).get<std::string>() == "B");
    CHECK(ses->values().value(state_ref("p1_saw_note")).get<std::string>() == "B");
    CHECK(ses->values().value(state_ref("p2_saw_note")).get<std::string>() == "B");

    // 4 (R3-F2): While p0 holds idle text focus and the pointer moves across blank margin outside
    // every UI panel (io.MouseDelta != 0), idle panels must still overlap in parallel and ready
    // siblings must still partition to index 0 ahead of idle p0.
    REQUIRE(caliper_ui::UiPieceInput::keyboard_captured(*contexts.imgui));
    REQUIRE(caliper_ui::UiPieceInput::keyboard_owner(*contexts.imgui) == &rt.ui_panel_host("p0")->piece_input());
    REQUIRE_FALSE(caliper_ui::UiPieceInput::has_pending_input(*contexts.imgui));

    // 4a: Parallel worker overlap under non-UI pointer motion.
    set_state("p0_scene_steps", 1);
    {
        int await_calls = 0;
        bool siblings_ready_during_p0 = false;
        wait_clock.clock.on_await = [&](std::chrono::steady_clock::duration remaining) {
            ++await_calls;
            const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
            while (std::chrono::steady_clock::now() < deadline) {
                const auto* h1 = rt.ui_panel_host("p1");
                const auto* h2 = rt.ui_panel_host("p2");
                if (h1 && h1->has_ready_live_frame() && h2 && h2->has_ready_live_frame()) {
                    siblings_ready_during_p0 = true;
                    break;
                }
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
            wait_clock.advance(remaining);
            return false;
        };
        draw_frame(outside_b, false, false, [&] {
            CHECK(io.MouseDelta.x != 0.0f);
            CHECK(io.MouseDelta.y != 0.0f);
            CHECK_FALSE(caliper_ui::UiPieceInput::has_pending_keyboard_input(*contexts.imgui));
        });
        wait_clock.clock.on_await = nullptr;

        CHECK(await_calls == 1);
        CHECK(siblings_ready_during_p0);
        CHECK_FALSE(rt.ui_panel_output("p0")->published);
        CHECK(rt.ui_panel_output("p1")->published);
        CHECK(rt.ui_panel_output("p2")->published);
        wait_until([&] {
            const auto* h0 = rt.ui_panel_host("p0");
            return h0 && !h0->busy() && !h0->has_ready_live_frame();
        });
        set_state("p0_scene_steps", 0);
    }

    // 4b: Ready sibling p1 partitions to index 0 ahead of idle focused p0 under non-UI pointer motion.
    REQUIRE(caliper_ui::UiPieceInput::keyboard_captured(*contexts.imgui));
    REQUIRE(caliper_ui::UiPieceInput::keyboard_owner(*contexts.imgui) == &rt.ui_panel_host("p0")->piece_input());
    set_state("p1_tag", 42);
    prepare_ready_panel("p1", "p0", [&] { set_state("p1_scene", true); });
    CHECK(ses->values().value(state_ref("p1_out_tag")).get<int>() == 0);
    CHECK(ses->values().value(state_ref("p0_saw_tag")).get<int>() == 0);

    draw_frame(outside_a, false, false, [&] {
        CHECK(io.MouseDelta.x != 0.0f);
        CHECK(io.MouseDelta.y != 0.0f);
        CHECK(caliper_ui::UiPieceInput::keyboard_captured(*contexts.imgui));
        CHECK_FALSE(caliper_ui::UiPieceInput::has_pending_keyboard_input(*contexts.imgui));
    });
    CHECK(rt.ui_panel_output("p1")->published);
    CHECK(ses->values().value(state_ref("p1_out_tag")).get<int>() == 42);
    CHECK(ses->values().value(state_ref("p0_saw_tag")).get<int>() == 42);
    set_state("p1_scene", false);
}
