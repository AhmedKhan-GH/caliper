#include "blueprint_runtime/blueprint_runtime.h"
#include "blueprint_test_canvas.h"
#include "blueprint_test_data.h"
#include "export_service.h"
#include "ui/sternbild_theme.h"
#include <caliper_builder/programs/pieces.h>
#include <caliper_builder/session/history.h>
#include <caliper_builder/session/values.h>
#include <doctest/doctest.h>
#include <imgui.h>
#include <stb_image.h>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <sstream>

#if defined(__APPLE__)
#include "gfx/metal_backend.h"
#include "gfx/shaders/generated/programs_metal.h"

namespace {
using namespace caliper_host;
using namespace blueprint_test;
namespace bp = caliper_builder::blueprint;
namespace fs = std::filesystem;

struct LoadingSource final : BlueprintPanelSource {
    caliper_builder::PanelData value;
    std::uint64_t rev = 1;
    caliper_builder::PanelData resolve(const bp::Blueprint&, std::string_view) override { return value; }
    std::uint64_t revision() const override { return rev; }
};

caliper_builder::SlotData color_source(const char* slot, std::int64_t step, bool next) {
    const std::vector<std::uint8_t> rgba = next
        ? std::vector<std::uint8_t>{220, 100, 40, 255, 220, 100, 40, 255, 220, 100, 40, 255, 220, 100, 40, 255}
        : std::vector<std::uint8_t>{40, 150, 190, 255, 40, 150, 190, 255, 40, 150, 190, 255, 40, 150, 190, 255};
    auto out = tensor(slot, slot, caliper_builder::DType::u8, {2, 2, 4}, rgba);
    out.step = step;
    return out;
}

void check_reference(const fs::path& path, const Image& actual, bool update) {
    // The gallery format specifies 960 by 600 pixels in tests/gallery/manifest.json.
    if (update) {
        std::string why;
        REQUIRE_MESSAGE(export_write_png_atomic(path.string(), actual.px.data(), 960, 600, &why), why);
    }
    int w = 0, h = 0, channels = 0;
    auto* pixels = stbi_load(path.string().c_str(), &w, &h, &channels, 4);
    REQUIRE(pixels != nullptr);
    REQUIRE(w == 960);
    REQUIRE(h == 600);
    std::size_t different = 0;
    for (std::size_t i = 0; i < actual.px.size(); i += 4) {
        bool mismatch = false;
        for (std::size_t c = 0; c < 3; ++c)
            mismatch |= actual.px[i + c] != pixels[i + c];
        different += mismatch;
    }
    stbi_image_free(pixels);
    // The stored gallery contract sets tolerance_ratio to 0.005 in manifest.json.
    CHECK(double(different) / (960 * 600) <= 0.005);
}
}  // namespace

TEST_CASE("gallery loading gate: complete frames through source arrival and live swap" * doctest::test_suite("gpu_nightly")) {
    auto* c = canvas();
    REQUIRE(c != nullptr);
    REQUIRE(c->resize(960, 600));
    const fs::path dir = fs::path(CALIPER_GALLERY_DIR) / "loading_gate";
    std::ifstream file(dir / "loading_gate.blueprint.toml");
    std::ostringstream text;
    text << file.rdbuf();
    auto blueprint = parse(text.str());
    const auto hash = caliper_builder::programs::piece_hash(blueprint.pieces.front());
    const bool update = std::getenv("CALIPER_TEST_UPDATE_GALLERY") != nullptr;
    if (update) {
        blueprint.programs.front().piece->hash = hash;
        std::ofstream updated(dir / "loading_gate.blueprint.toml");
        updated << bp::to_toml(blueprint);
    }
    REQUIRE(blueprint.programs.front().piece->hash == hash);
    LoadingSource source;
    source.value = data({color_source("left", 1, false)}, bp::Primitive::ui, "main");
    source.value.sources = {{"left", "left", caliper::SourceState::ready, 1},
                            {"right", "right", caliper::SourceState::pending, {}}};
    std::unique_ptr<BlueprintRuntime> runtime;
    c->with_context([&] {
        runtime = std::make_unique<BlueprintRuntime>(c->textures());
        runtime->set_source(&source);
        runtime->set_blueprint(blueprint);
        ImGui::GetIO().AddFocusEvent(true);
        ImGui::GetIO().AddMousePosEvent(-100, -100);
        ImGui::GetIO().AddMouseButtonEvent(0, false);
        ImGui::GetIO().AddMouseButtonEvent(1, false);
        ImGui::GetIO().AddMouseButtonEvent(2, false);
        runtime->set_scene_layer([c](std::unique_ptr<caliper_gfx::Backend>* owned,
            caliper_gfx::Backend** gfx, const caliper_gfx::ProgramDesc** programs, std::string*) {
            *owned = caliper_gfx::make_metal_backend(c->native_device(), c->native_queue());
            *gfx = owned->get();
            *programs = caliper_gfx::shaders::kMetalPrograms;
            return *gfx != nullptr;
        });
    });
    auto frame = [&](bool allow_mixed = false) {
        Image image{960, 600, {}};
        std::string why;
        REQUIRE_MESSAGE(c->render_step(1.0f / 60, nullptr,
            [&](const ImRect& area) { runtime->draw(area, c->look()); }, &image.px, &why), why);
        const auto output = runtime->ui_panel_output("main");
        REQUIRE(output.has_value());
        REQUIRE_MESSAGE(output->error.ok(), output->error.message);
        CHECK_FALSE(output->partial_frame);
        const auto old_pixels = image.count(near(0xffbe9628u)).n;
        const auto new_pixels = image.count(near(0xff2864dcu)).n;
        // The saved complete frames contain 392,048 pixels of one source color and none of the other.
        if (!allow_mixed) CHECK((old_pixels == 0 || new_pixels == 0));
        return image;
    };
    auto complete_frame = [&](bool allow_mixed = false) {
        // The project test policy permits a ten-second hang guard for a missing upload acknowledgment.
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
        Image image;
        do {
            image = frame(allow_mixed);
            REQUIRE(std::chrono::steady_clock::now() < deadline);
        } while (runtime->ui_panel_output("main")->loading);
        return image;
    };
    auto loading = frame();
    // The page cover stays until every visible panel has shown a complete frame in this run.
    runtime->note_complete_frame();
    CHECK_FALSE(runtime->first_complete());
    CHECK(runtime->ui_panel_output("main")->source_gate.ready == 1);
    CHECK(loading.count(near(0xffbe9628u)).n == 0);
    check_reference(dir / "loading.png", loading, update);
    source.value.slots.push_back(color_source("right", 1, false));
    source.value.sources[1] = {"right", "right", caliper::SourceState::ready, 1};
    ++source.rev;
    const Image before = complete_frame();
    runtime->note_complete_frame();
    CHECK(runtime->first_complete());
    const auto first_step = source.value;
    // Each complete reference contains the fixture's source color; the PNG comparison checks its full extent.
    CHECK(before.count(near(0xffbe9628u)).n > 0);
    source.value.slots = {color_source("left", 2, true)};
    source.value.sources = {{"left", "left", caliper::SourceState::ready, 2},
                            {"right", "right", caliper::SourceState::pending, {}}};
    ++source.rev;
    const auto held = frame();
    CHECK(runtime->ui_panel_output("main")->kept_last_good_frame);
    // A newer live step that is still arriving is the normal flow: the held frame stays unmarked.
    CHECK_FALSE(runtime->ui_panel_output("main")->held_mark);
    CHECK(held.px == before.px);
    check_reference(dir / "live_held.png", held, update);
    // Own cadence: left@2 and right@1 complete without waiting for right@2.
    source.value.slots = {color_source("left", 2, true), color_source("right", 1, false)};
    source.value.sources = {{"left", "left", caliper::SourceState::ready, 2},
                            {"right", "right", caliper::SourceState::ready, 1}};
    ++source.rev;
    const Image own_cadence = complete_frame(true);
    CHECK(own_cadence.count(near(0xff2864dcu)).n > 0);
    CHECK(own_cadence.count(near(0xffbe9628u)).n > 0);
    CHECK(runtime->ui_panel_output("main")->shown_step == 2);
    source.value.slots[1] = color_source("right", 2, true);
    source.value.sources[1].step = 2;
    ++source.rev;
    // While right@2 uploads, the held previous frame is the mixed own_cadence frame.
    const Image swapped = complete_frame(true);
    CHECK(swapped.count(near(0xff2864dcu)).n > 0);
    CHECK(swapped.count(near(0xffbe9628u)).n == 0);
    CHECK(runtime->ui_panel_output("main")->shown_step == 2);
    check_reference(dir / "live_swap.png", swapped, update);
    const auto latest_step = source.value;
    // A placed cursor asks for step 1 while the panel keeps its complete step 2 frame.
    caliper_builder::StepHistory placed;
    caliper_builder::ValueStore placed_values;
    const auto marker = f32("marker", "live:left", {1}, std::vector<float>{0.0f}).tensor;
    // The history keeps steps 1 and 2 of the left source, so the cursor can hold step 1.
    auto kept_blueprint = blueprint;
    kept_blueprint.sources.front().history = 8;
    placed.configure(kept_blueprint);
    placed.append_view("live:left", 1, marker);
    placed.append_view("live:left", 2, marker);
    caliper_builder::CursorState at_one;
    at_one.step = 1;
    at_one.live = false;
    placed.set_cursor(at_one);
    runtime->set_instrument_state(&placed_values, &placed);
    source.value = first_step;
    source.value.sources[1].state = caliper::SourceState::pending;
    source.value.sources[1].step.reset();
    ++source.rev;
    const auto backward_held = frame();
    CHECK(runtime->ui_panel_output("main")->kept_last_good_frame);
    // The kept step 2 frame carries its held mark from the first held frame; the graph stays whole.
    CHECK(runtime->ui_panel_output("main")->held_mark);
    CHECK(runtime->ui_panel_output("main")->shown_step == 2);
    CHECK(backward_held.count(near(sternbild::col::status_wait)).n > 0);
    CHECK(swapped.count(near(sternbild::col::status_wait)).n == 0);
    CHECK(backward_held.count(near(0xff2864dcu)).n == swapped.count(near(0xff2864dcu)).n);
    // The cursor follows the run again and the step 2 data completes.
    runtime->set_instrument_state(nullptr, nullptr);
    source.value = latest_step;
    ++source.rev;
    const Image current_again = complete_frame();
    // The plate goes in the frame in which the panel shows the requested step again.
    CHECK_FALSE(runtime->ui_panel_output("main")->held_mark);
    CHECK(current_again.count(near(sternbild::col::status_wait)).n == 0);
    std::vector<caliper_builder::PanelData> retained{first_step, source.value};
    // The installed Stable Diffusion demo uses 51 PNDM evaluations.
    for (std::int64_t step = 3; step <= 51; ++step) {
        source.value.slots = {color_source("left", step, step % 2 == 0), color_source("right", step, step % 2 == 0)};
        for (auto& binding : source.value.sources) binding.step = step;
        ++source.rev;
        complete_frame();
        retained.push_back(source.value);
    }
    auto scrub = [&](std::int64_t step) {
        CAPTURE(step);
        source.value = retained.at(static_cast<std::size_t>(step - 1));
        ++source.rev;
        const auto image = frame();
        const auto output = runtime->ui_panel_output("main");
        CHECK_FALSE(output->loading);
        CHECK_FALSE(output->kept_last_good_frame);
        CHECK(output->shown_step == step);
        CHECK(image.count(near(step % 2 == 0 ? 0xff2864dcu : 0xffbe9628u)).n > 0);
    };
    for (std::int64_t step = 51; step >= 1; --step) scrub(step);
    for (std::int64_t step = 1; step <= 51; ++step) scrub(step);
    // Another run replaces the input: the panel drops the old run's frame and starts from the loading surface.
    caliper_builder::StepHistory runs;
    caliper_builder::ValueStore values;
    runs.select_run("run-a");
    runtime->set_instrument_state(&values, &runs);
    const Image run_a = complete_frame();
    CHECK(run_a.count(near(0xffbe9628u)).n > 0);
    runs.select_run("run-b");
    source.value.sources[1].state = caliper::SourceState::pending;
    source.value.sources[1].step.reset();
    ++source.rev;
    const Image switched = frame();
    // Another run starts again from the page cover.
    CHECK_FALSE(runtime->first_complete());
    CHECK(runtime->ui_panel_output("main")->loading);
    CHECK_FALSE(runtime->ui_panel_output("main")->kept_last_good_frame);
    CHECK_FALSE(runtime->ui_panel_output("main")->held_mark);
    CHECK(switched.count(near(0xffbe9628u)).n == 0);
    CHECK(switched.count(near(0xff2864dcu)).n == 0);
    runtime->set_instrument_state(nullptr, nullptr);
    source.value.slots.pop_back();
    source.value.sources[1].state = caliper::SourceState::unavailable;
    ++source.rev;
    const auto empty = frame();
    CHECK(runtime->ui_panel_output("main")->empty_state);
    CHECK(empty.count(near(0xff2864dcu)).n == 0);
    check_reference(dir / "empty.png", empty, update);
    c->with_context([&] { runtime.reset(); });
}
#endif
