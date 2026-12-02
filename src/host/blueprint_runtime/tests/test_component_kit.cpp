#include "blueprint_runtime/blueprint_live_host.h"
#include "blueprint_runtime/blueprint_offscreen.h"
#include "blueprint_runtime/component_kit.h"

#include "blueprint_test_canvas.h"

#include <caliper_builder/blueprint/format.h>
#include <caliper_builder/session/piece_commands.h>
#include <caliper_builder/session/values.h>

#include <doctest/doctest.h>

#include <imgui_internal.h>

#include <cmath>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace cb = caliper_builder;
namespace blueprint = caliper_builder::blueprint;
using nlohmann::json;

namespace {

struct HeadlessUi {
    ImGuiContext* ctx = nullptr;
    HeadlessUi() {
        ctx = ImGui::CreateContext();
        ImGui::SetCurrentContext(ctx);
        ImGuiIO& io = ImGui::GetIO();
        io.IniFilename = nullptr;
        io.LogFilename = nullptr;
        io.BackendFlags |= ImGuiBackendFlags_RendererHasTextures;
        io.DisplaySize = ImVec2(640, 200);
        io.DeltaTime = 1.0f / 60.0f;
        frame([] {});
    }
    ~HeadlessUi() { ImGui::DestroyContext(ctx); }

    void frame(const std::function<void()>& inside) {
        ImGui::SetCurrentContext(ctx);
        ImGui::NewFrame();
        ImGui::SetNextWindowPos(ImVec2(0, 0));
        ImGui::SetNextWindowSize(ImVec2(640, 200));
        ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(0, 0));
        ImGui::Begin("##kit_test", nullptr, ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_NoSavedSettings);
        inside();
        ImGui::End();
        ImGui::PopStyleVar();
        ImGui::Render();
    }
};

struct EventRecorder final : cb::EventSink {
    std::vector<cb::Event> events;
    std::uint64_t push(cb::Event e) override {
        events.push_back(std::move(e));
        return events.size();
    }
};

std::string read_text_file(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    REQUIRE_MESSAGE(in.good(), "failed to open " << path);
    std::ostringstream ss;
    ss << in.rdbuf();
    return ss.str();
}

}  // namespace

TEST_CASE("component kit: panel and control naming covers every primitive and control kind") {
    CHECK(caliper_host::panel_component_name(blueprint::Primitive::series) == "panel_series");
    CHECK(caliper_host::panel_component_name(blueprint::Primitive::heatmap) == "panel_heatmap");
    CHECK(caliper_host::panel_component_name(blueprint::Primitive::points) == "panel_points");
    CHECK(caliper_host::panel_component_name(blueprint::Primitive::histogram) == "panel_histogram");
    CHECK(caliper_host::panel_component_name(blueprint::Primitive::table) == "panel_table");
    CHECK(caliper_host::panel_component_name(blueprint::Primitive::image) == "panel_image");
    CHECK(caliper_host::panel_component_name(blueprint::Primitive::text) == "panel_text");
    CHECK(caliper_host::panel_component_name(blueprint::Primitive::scene) == "panel_scene");
    CHECK(caliper_host::panel_component_name(blueprint::Primitive::ui) == "");

    CHECK(caliper_host::control_component_name(blueprint::ControlKind::slider) == "control_slider");
    CHECK(caliper_host::control_component_name(blueprint::ControlKind::button) == "control_button");
    CHECK(caliper_host::control_component_name(blueprint::ControlKind::range) == "control_range");
    CHECK(caliper_host::control_component_name(blueprint::ControlKind::toggle) == "control_toggle");
    CHECK(caliper_host::control_component_name(blueprint::ControlKind::picker) == "control_picker");
    CHECK(caliper_host::control_component_name(blueprint::ControlKind::text) == "control_text");
    CHECK(caliper_host::control_component_name(blueprint::ControlKind::segmented) == "control_segmented");
    CHECK(caliper_host::control_component_name(blueprint::ControlKind::readout) == "control_readout");
    CHECK(caliper_host::control_component_name(blueprint::ControlKind::transport) == "control_transport");
}

TEST_CASE("component kit: find_library_ui_component resolves and caches control_slider@1") {
    const caliper_host::LibraryUiComponent* a = caliper_host::find_library_ui_component("control_slider");
    const caliper_host::LibraryUiComponent* b = caliper_host::find_library_ui_component("control_slider", 1);
    REQUIRE(a != nullptr);
    CHECK(a == b);
    CHECK(a->name == "control_slider");
    CHECK(a->version == 1u);
    CHECK(a->hash.rfind("sha256:", 0) == 0);
    CHECK(a->frame_ms == doctest::Approx(4.0));
    CHECK(!a->ui_source.empty());

    CHECK(caliper_host::find_library_ui_component("control_slider", 0) == nullptr);
    CHECK(caliper_host::find_library_ui_component("control_nonexistent", 1) == nullptr);
    CHECK(caliper_host::find_library_ui_component("") == nullptr);
}

TEST_CASE("component kit: token-only verifier rejects non-token styles and passes every built-in kit component") {
    // Rejects theme.rgba(), 0x hex literals, numeric font sizes, and display font refs.
    {
        const auto r = caliper_host::check_component_tokens("local c = theme.rgba(255, 0, 0, 255)\n");
        CHECK_FALSE(r.ok());
        REQUIRE(!r.violations.empty());
        CHECK(r.violations[0].code == "component.raw_rgba");
    }
    {
        const auto r = caliper_host::check_component_tokens("local c = theme[\"rgba\"](255, 0, 0)\n");
        CHECK_FALSE(r.ok());
        REQUIRE(!r.violations.empty());
        CHECK(r.violations[0].code == "component.raw_rgba");
    }
    {
        const auto r = caliper_host::check_component_tokens("local col = 0xff112233\n");
        CHECK_FALSE(r.ok());
        REQUIRE(!r.violations.empty());
        CHECK(r.violations[0].code == "component.hex_color");
    }
    {
        const auto r = caliper_host::check_component_tokens("canvas.text(0, 0, \"hi\", theme.text, { size = 14 })\n");
        CHECK_FALSE(r.ok());
        REQUIRE(!r.violations.empty());
        CHECK(r.violations[0].code == "component.literal_font_size");
    }
    {
        const auto r = caliper_host::check_component_tokens("local d = theme.display\n");
        CHECK_FALSE(r.ok());
        REQUIRE(!r.violations.empty());
        CHECK(r.violations[0].code == "component.display_font");
    }
    {
        const auto r = caliper_host::check_component_tokens("local opts = { font = \"Sternbild Display\" }\n");
        CHECK_FALSE(r.ok());
        REQUIRE(!r.violations.empty());
        CHECK(r.violations[0].code == "component.display_font");
    }

    // Ignores comments and valid Sternbild tokens.
    {
        const auto r = caliper_host::check_component_tokens(
            "-- theme.rgba(1, 2, 3) 0xdeadbeef size = 12 theme.display\n"
            "--[[ 0x1234 size = 16 ]]\n"
            "canvas.text(0, 0, \"ok\", theme.secondary, { size = theme.small_size })\n");
        CHECK(r.ok());
    }

    // Every built-in panel_* and control_* library component passes token-only verification.
    const cb::PieceLibrary& lib = cb::PieceLibrary::builtin();
    int kit_components_checked = 0;
    for (const blueprint::Piece& piece : lib.pieces()) {
        const bool is_kit = piece.name.rfind("panel_", 0) == 0 || piece.name.rfind("control_", 0) == 0;
        if (!is_kit) continue;
        CAPTURE(piece.name);
        REQUIRE(piece.ui.has_value());
        const auto it = piece.files.find("ui.luau");
        REQUIRE(it != piece.files.end());
        const auto check = caliper_host::check_component_tokens(it->second);
        CHECK_MESSAGE(check.ok(),
                      (check.violations.empty() ? std::string() : check.violations[0].code + ": " + check.violations[0].message));
        ++kit_components_checked;
    }
    CHECK(kit_components_checked >= 1);
}

TEST_CASE("component kit: host cache persists across frames and collects stale entries") {
    HeadlessUi ui;
    const caliper_host::LibraryUiComponent* comp = caliper_host::find_library_ui_component("control_slider");
    REQUIRE(comp != nullptr);

    caliper_ui::UiPanelHost* h1 = nullptr;
    caliper_ui::UiPanelHost* h2 = nullptr;
    ImGuiID id_a = 0;
    ImGuiID id_b = 0;
    ui.frame([&] {
        id_a = ImGui::GetID("slider_a");
        id_b = ImGui::GetID("slider_b");
        h1 = caliper_host::acquire_component_host(id_a, *comp, "control:a");
        caliper_host::acquire_component_host(id_b, *comp, "control:b");
        CHECK(caliper_host::component_host_count() == 2u);
    });
    REQUIRE(h1 != nullptr);

    ui.frame([&] {
        h2 = caliper_host::acquire_component_host(id_a, *comp, "control:a");
        CHECK(h2 == h1);
    });

    // Advance several frames touching only id_a; id_b becomes stale and is evicted.
    for (int i = 0; i < 6; ++i) {
        ui.frame([&] { caliper_host::acquire_component_host(id_a, *comp, "control:a"); });
    }
    ui.frame([&] {
        const std::size_t evicted = caliper_host::collect_component_hosts(/*max_idle_frames=*/3);
        CHECK(evicted == 1u);
        CHECK(caliper_host::component_host_count() == 1u);
    });
}

TEST_CASE("component kit: control_slider@1 renders standalone without props") {
    HeadlessUi ui;
    const caliper_host::LibraryUiComponent* comp = caliper_host::find_library_ui_component("control_slider");
    REQUIRE(comp != nullptr);

    caliper_host::BlueprintLook look;
    caliper_ui::UiPanelDrawOutput out;
    ui.frame([&] {
        const ImGuiID id = ImGui::GetID("standalone_slider");
        caliper_ui::UiPanelHost* host = caliper_host::acquire_component_host(id, *comp, "standalone:slider");
        REQUIRE(host != nullptr);
        caliper_ui::UiFrameInput input;
        input.panel_id = "standalone";
        input.width = 400.0f;
        input.height = 30.0f;
        input.flush_padding = true;
        out = host->draw(ImVec2(0, 0), ImVec2(400, 30), input, caliper_host::component_ui_look(look));
    });
    CHECK(out.error.ok());
    CHECK_FALSE(out.error_card);
    CHECK(out.clipped_text.empty());
    CHECK(out.overlapping_text.empty());
}

TEST_CASE("component kit: state-bound slider updates ValueStore live during multi-frame drag and emits once on release") {
    HeadlessUi ui;
    EventRecorder rec;

    blueprint::Blueprint bp;
    bp.version = blueprint::kFormatVersion;
    blueprint::StateVar gain;
    gain.id = "gain";
    gain.type = blueprint::StateType::number;
    gain.min = 0.0;
    gain.max = 10.0;
    gain.default_value = 2.0;
    bp.states.push_back(gain);

    blueprint::Control slider;
    slider.id = "gain_ctrl";
    slider.kind = blueprint::ControlKind::slider;
    slider.bind = "state:gain";
    slider.title = "Gain";
    bp.controls.push_back(slider);

    cb::ValueStore values;
    values.reset(bp);
    caliper_host::BlueprintLiveHost host{&rec, nullptr, &values, nullptr, &bp};
    const caliper_host::BlueprintLook look;
    const ImRect row(0, 0, 400, 30);

    auto draw = [&] { return caliper_host::draw_blueprint_control(slider, row, look, host); };

    // Settle one frame, then drag across multiple frames from mid-right to far-right.
    ui.frame([&] { CHECK_FALSE(draw()); });
    CHECK(values.control_value("gain_ctrl").get<double>() == doctest::Approx(2.0));

    ImGuiIO& io = ImGui::GetIO();
    io.AddMousePosEvent(260, 15);
    ui.frame([&] { draw(); });
    io.AddMouseButtonEvent(0, true);
    ui.frame([&] { CHECK(draw()); });
    const double mid = values.control_value("gain_ctrl").get<double>();
    CHECK(mid > 3.0);
    CHECK(rec.events.empty());

    io.AddMousePosEvent(380, 15);
    ui.frame([&] { CHECK(draw()); });
    const double high = values.control_value("gain_ctrl").get<double>();
    CHECK(high > mid);
    CHECK(rec.events.empty());

    io.AddMouseButtonEvent(0, false);
    ui.frame([&] { draw(); });
    ui.frame([&] { draw(); });

    int control_events = 0;
    int state_events = 0;
    double prev_recorded = -1.0;
    for (const cb::Event& e : rec.events) {
        if (e.kind == cb::EventKind::control) ++control_events;
        if (e.kind == cb::EventKind::state) {
            ++state_events;
            prev_recorded = e.fields["previous"].get<double>();
        }
    }
    CHECK(control_events == 1);
    CHECK(state_events == 1);
    CHECK(prev_recorded == doctest::Approx(2.0));
}

TEST_CASE("component kit: slider shows tooltips for truncated titles and disabled reasons") {
    HeadlessUi ui;
    caliper_host::BlueprintLiveHost host;
    const caliper_host::BlueprintLook look;
    const ImRect row(0, 0, 400, 30);

    const auto tooltip_active = [] {
        ImGuiWindow* w = ImGui::FindWindowByName("##Tooltip_00");
        return w != nullptr && w->Active;
    };

    blueprint::Control detached;
    detached.id = "detached";
    detached.kind = blueprint::ControlKind::slider;
    detached.bind = "param:missing_param";
    detached.title = "An Extremely Long Slider Title That Exceeds Thirty Five Percent Of The Row Width";

    auto hover = [&](float x) {
        bool shown = false;
        ImGui::GetIO().AddMousePosEvent(x, 15);
        ui.frame([&] { caliper_host::draw_blueprint_control(detached, row, look, host); });
        ui.frame([&] {
            caliper_host::draw_blueprint_control(detached, row, look, host);
            shown = tooltip_active();
        });
        return shown;
    };

    // Hover over truncated title on left -> full-title tooltip.
    CHECK(hover(24));
    // Hover over disabled slider on right -> disabled reason tooltip.
    CHECK(hover(300));

    // Short title on an enabled slider shows no tooltip over title.
    blueprint::Control short_ctrl;
    short_ctrl.id = "short";
    short_ctrl.kind = blueprint::ControlKind::slider;
    short_ctrl.bind = "value";
    short_ctrl.title = "Gain";
    auto hover_short = [&](float x) {
        bool shown = false;
        ImGui::GetIO().AddMousePosEvent(x, 15);
        ui.frame([&] { caliper_host::draw_blueprint_control(short_ctrl, row, look, host); });
        ui.frame([&] {
            caliper_host::draw_blueprint_control(short_ctrl, row, look, host);
            shown = tooltip_active();
        });
        return shown;
    };
    CHECK_FALSE(hover_short(12));
}

TEST_SUITE("gpu") {
TEST_CASE("component kit: blueprint.check validates slider_showcase and saved instruments blueprints") {
    caliper_host::BlueprintOffscreen* canvas = blueprint_test::canvas();
    if (!canvas) return;

    caliper_host::OffscreenPanelRenderer renderer(canvas);

    // 1. Slider showcase fixture.
    {
        const std::string toml =
            read_text_file(std::string(CALIPER_TEST_FIXTURES) + "/component_kit/slider_showcase.blueprint.toml");
        const blueprint::ParseResult parsed = blueprint::parse_toml(toml);
        REQUIRE_MESSAGE(parsed.ok(), (parsed.diagnostics.empty() ? std::string() : parsed.diagnostics[0].message));

        const caliper_host::BlueprintCheckResult res = renderer.check_blueprint(parsed.blueprint, {}, 960, 480);
        REQUIRE_MESSAGE(res.ok(), res.error);
        CHECK_MESSAGE(res.runtime_errors.empty(),
                      (res.runtime_errors.empty() ? std::string() : res.runtime_errors[0]));
        CHECK_MESSAGE(res.clipped_text.empty(),
                      (res.clipped_text.empty() ? std::string() : res.clipped_text[0]));
        CHECK_MESSAGE(res.overlapping_text.empty(),
                      (res.overlapping_text.empty() ? std::string() : res.overlapping_text[0]));
        REQUIRE(res.controls.size() == parsed.blueprint.controls.size());

        int sliders_checked = 0;
        double max_slider_ms = 0.0;
        for (const caliper_host::ControlCheckResult& cr : res.controls) {
            CAPTURE(cr.id);
            CHECK(cr.runtime_error.empty());
            CHECK(cr.clipped_text.empty());
            CHECK(cr.overlapping_text.empty());
            if (cr.kind == "slider") {
                ++sliders_checked;
                CHECK(cr.frame_ms <= 4.0);
                if (cr.frame_ms > max_slider_ms) max_slider_ms = cr.frame_ms;
                MESSAGE("control_slider@1 [", cr.id, "] ", cr.width, "x", cr.height, " frame_ms=", cr.frame_ms);
            }
        }
        CHECK(sliders_checked == 6);
        MESSAGE("control_slider@1 max frame_ms=", max_slider_ms);
    }

    // 2. Saved instruments.blueprint.toml fixture (contains slider + other controls).
    {
        const std::string toml =
            read_text_file(std::string(CALIPER_BLUEPRINT_FIXTURES) + "/instruments.blueprint.toml");
        const blueprint::ParseResult parsed = blueprint::parse_toml(toml);
        REQUIRE_MESSAGE(parsed.ok(), (parsed.diagnostics.empty() ? std::string() : parsed.diagnostics[0].message));

        const caliper_host::BlueprintCheckResult res = renderer.check_blueprint(parsed.blueprint, {}, 960, 640);
        REQUIRE_MESSAGE(res.ok(), res.error);
        CHECK_MESSAGE(res.runtime_errors.empty(),
                      (res.runtime_errors.empty() ? std::string() : res.runtime_errors[0]));
        CHECK_MESSAGE(res.clipped_text.empty(),
                      (res.clipped_text.empty() ? std::string() : res.clipped_text[0]));
        CHECK_MESSAGE(res.overlapping_text.empty(),
                      (res.overlapping_text.empty() ? std::string() : res.overlapping_text[0]));
        bool saw_slider = false;
        for (const caliper_host::ControlCheckResult& cr : res.controls) {
            if (cr.kind == "slider") {
                saw_slider = true;
                CHECK(cr.frame_ms <= 4.0);
                CHECK(cr.runtime_error.empty());
            }
        }
        CHECK(saw_slider);
    }
}
}  // TEST_SUITE("gpu")
