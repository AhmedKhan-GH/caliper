#include "blueprint_runtime/blueprint_live_host.h"
#include "blueprint_runtime/blueprint_offscreen.h"
#include "blueprint_runtime/component_kit.h"
#include "ui_piece/ui_imgui_internal.h"

#include "blueprint_test_canvas.h"
#include "../../../../tests/ui_piece/test_tooltip_output.h"

#include <caliper_builder/blueprint/format.h>
#include <caliper_builder/blueprint/validate.h>
#include <caliper_builder/session/piece_commands.h>
#include <caliper_builder/session/values.h>

#include <doctest/doctest.h>

#include <imgui_internal.h>
#include <implot.h>
#include <implot3d.h>

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

namespace cb = caliper_builder;
namespace blueprint = caliper_builder::blueprint;
using nlohmann::json;

namespace {

struct HeadlessUi {
    ImGuiContext* ctx = nullptr;
    ImPlotContext* plot = nullptr;
    explicit HeadlessUi(float height = 200) {
        ctx = ImGui::CreateContext();
        ImGui::SetCurrentContext(ctx);
        plot = ImPlot::CreateContext();
        ImPlot::SetCurrentContext(plot);
        ImGuiIO& io = ImGui::GetIO();
        io.IniFilename = nullptr;
        io.LogFilename = nullptr;
        io.BackendFlags |= ImGuiBackendFlags_RendererHasTextures | ImGuiBackendFlags_RendererHasVtxOffset;
        io.DisplaySize = ImVec2(640, height);
        io.DeltaTime = 1.0f / 60.0f;
        frame([] {});
    }
    ~HeadlessUi() {
        ImPlot::DestroyContext(plot);
        ImGui::DestroyContext(ctx);
    }

    void frame(const std::function<void()>& inside) {
        ImGui::SetCurrentContext(ctx);
        ImPlot::SetCurrentContext(plot);
        ImGui::NewFrame();
        ImGui::SetNextWindowPos(ImVec2(0, 0));
        ImGui::SetNextWindowSize(ImGui::GetIO().DisplaySize);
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

TEST_CASE("component kit: panel and control naming covers every frozen primitive and active control kind") {
    CHECK(blueprint::kFrozenPanelPrimitives.size() == 8u);
    CHECK(caliper_host::panel_component_name(blueprint::Primitive::series) == "panel_series");
    CHECK(caliper_host::panel_component_name(blueprint::Primitive::heatmap) == "panel_heatmap");
    CHECK(caliper_host::panel_component_name(blueprint::Primitive::points) == "panel_points");
    CHECK(caliper_host::panel_component_name(blueprint::Primitive::histogram) == "panel_histogram");
    CHECK(caliper_host::panel_component_name(blueprint::Primitive::table) == "panel_table");
    CHECK(caliper_host::panel_component_name(blueprint::Primitive::image) == "panel_image");
    CHECK(caliper_host::panel_component_name(blueprint::Primitive::text) == "panel_text");
    CHECK(caliper_host::panel_component_name(blueprint::Primitive::scene) == "panel_scene");
    CHECK(caliper_host::panel_component_name(blueprint::Primitive::ui) == "");

    for (blueprint::Primitive prim : blueprint::kFrozenPanelPrimitives) {
        CHECK(!caliper_host::panel_component_name(prim).empty());
    }

    CHECK(caliper_host::control_component_name(blueprint::ControlKind::slider) == "control_slider");
    CHECK(caliper_host::control_component_name(blueprint::ControlKind::button) == "control_button");
    CHECK(caliper_host::control_component_name(blueprint::ControlKind::transport) == "control_transport");
}

TEST_CASE("component kit: find_library_ui_component resolves and caches all eleven stock panel and control components") {
    for (const char* name : {"control_slider", "control_button", "control_transport",
                             "panel_series", "panel_heatmap", "panel_points", "panel_histogram",
                             "panel_table", "panel_image", "panel_text", "panel_scene"}) {
        CAPTURE(name);
        const caliper_host::LibraryUiComponent* a = caliper_host::find_library_ui_component(name);
        const caliper_host::LibraryUiComponent* b = caliper_host::find_library_ui_component(name, 1);
        REQUIRE(a != nullptr);
        CHECK(a == b);
        CHECK(a->name == name);
        CHECK(a->version == 1u);
        CHECK(a->hash.rfind("sha256:", 0) == 0);
        CHECK(a->frame_ms > 0.0);
        CHECK(!a->ui_source.empty());
    }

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
    CHECK(kit_components_checked == 11);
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

TEST_CASE("component kit: all eleven stock control and panel components render standalone without props") {
    HeadlessUi ui;
    caliper_host::BlueprintLook look;
    for (const char* name : {"control_slider", "control_button", "control_transport",
                             "panel_series", "panel_heatmap", "panel_points", "panel_histogram",
                             "panel_table", "panel_image", "panel_text", "panel_scene"}) {
        CAPTURE(name);
        const bool is_ctrl = std::string_view(name).rfind("control_", 0) == 0;
        const float w = is_ctrl ? 560.0f : 420.0f;
        const float h = is_ctrl ? 30.0f : 180.0f;
        const caliper_host::LibraryUiComponent* comp = caliper_host::find_library_ui_component(name);
        REQUIRE(comp != nullptr);
        caliper_ui::UiPanelDrawOutput out;
        ui.frame([&] {
            const ImGuiID id = ImGui::GetID(name);
            caliper_ui::UiPanelHost* host = caliper_host::acquire_component_host(id, *comp, std::string("standalone:") + name);
            REQUIRE(host != nullptr);
            caliper_ui::UiFrameInput input;
            input.panel_id = "standalone";
            input.width = w;
            input.height = h;
            input.flush_padding = true;
            input.control_chrome = is_ctrl;
            out = host->draw(ImVec2(0, 0), ImVec2(w, h), input, caliper_host::component_ui_look(look));
        });
        CHECK_MESSAGE(out.error.ok(), out.error.message);
        CHECK_FALSE(out.error_card);
        CHECK(out.clipped_text.empty());
        CHECK(out.overlapping_text.empty());
    }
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

    const auto tooltip_state = [] {
        auto* host = caliper_host::last_drawn_component_host();
        REQUIRE(host != nullptr);
        caliper_ui::UiPieceContextScope piece(*host);
        ImGuiWindow* w = ImGui::FindWindowByName("##Tooltip_00");
        const bool active = w != nullptr && w->Active;
        return std::pair{active, active && !w->Hidden && !w->DrawList->IdxBuffer.empty()};
    };

    blueprint::Control detached;
    detached.id = "detached";
    detached.kind = blueprint::ControlKind::slider;
    detached.bind = "param:missing_param";
    detached.title = "An Extremely Long Slider Title That Exceeds Thirty Five Percent Of The Row Width";

    auto hover = [&](float x) {
        std::pair<bool, bool> tooltip;
        ImGui::GetIO().AddMousePosEvent(x, 15);
        ui.frame([&] { caliper_host::draw_blueprint_control(detached, row, look, host); });
        ui.frame([&] {
            caliper_host::draw_blueprint_control(detached, row, look, host);
            tooltip = tooltip_state();
        });
        const auto& lists = ImGui::GetDrawData()->CmdLists;
        const bool replayed = std::any_of(lists.begin(), lists.end(), caliper_test::tooltip_paints);
        CHECK(replayed == tooltip.second);
        CHECK(replayed);
        return tooltip.first;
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
        std::pair<bool, bool> tooltip;
        ImGui::GetIO().AddMousePosEvent(x, 15);
        ui.frame([&] { caliper_host::draw_blueprint_control(short_ctrl, row, look, host); });
        ui.frame([&] {
            caliper_host::draw_blueprint_control(short_ctrl, row, look, host);
            tooltip = tooltip_state();
        });
        const auto& lists = ImGui::GetDrawData()->CmdLists;
        const bool replayed = std::any_of(lists.begin(), lists.end(), caliper_test::tooltip_paints);
        CHECK(replayed == tooltip.second);
        CHECK_FALSE(replayed);
        return tooltip.first;
    };
    CHECK_FALSE(hover_short(12));
}

TEST_CASE("component kit: stock 3-D points use the normalized box without a scene backend and refit new data") {
    HeadlessUi ui(400);
    caliper_host::BlueprintPanelView view;
    caliper_host::BlueprintTextures textures;
    caliper_host::BlueprintLook look;
    view.data.id = "points3d";
    view.data.primitive = blueprint::Primitive::points;
    view.show_title = false;
    view.data.points.three_d = true;
    auto cloud = [&](float offset, float extent) {
        auto& p = view.data.points;
        p.x.clear(); p.y.clear(); p.z.clear();
        for (int i = 0; i < 8; ++i) {
            p.x.push_back(offset + (i & 1 ? extent : 0));
            p.y.push_back(offset + (i & 2 ? extent * 2 : 0));
            p.z.push_back(offset + (i & 4 ? extent * 3 : 0));
        }
        ++view.version;
        view.fit_frames = 2;
    };
    caliper_host::BlueprintPanelFrame frame;
    auto draw = [&] {
        frame = caliper_host::draw_blueprint_panel(view, ImRect(0, 0, 640, 400), look, textures);
        const auto output = caliper_host::last_drawn_component_output();
        REQUIRE(output.has_value());
        REQUIRE_MESSAGE(output->error.ok(), output->error.message);
    };
    auto vertices = [&] {
        std::vector<ImVec2> points;
        for (auto* list : ImGui::GetDrawData()->CmdLists)
            for (const auto& vertex : list->VtxBuffer)
                if (vertex.col == look.flat_point) points.push_back(vertex.pos);
        return points;
    };
    cloud(0, 1);
    for (int i = 0; i < 3; ++i) ui.frame(draw);
    const auto before = vertices();
    REQUIRE(before.size() == 32);  // Eight square markers, each with four corners.
    for (std::size_t i = 0; i < before.size(); i += 4) {
        float x0 = before[i].x, x1 = x0, y0 = before[i].y, y1 = y0;
        for (int k = 1; k < 4; ++k) {
            x0 = std::min(x0, before[i + k].x); x1 = std::max(x1, before[i + k].x);
            y0 = std::min(y0, before[i + k].y); y1 = std::max(y1, before[i + k].y);
        }
        CHECK(x1 - x0 == doctest::Approx(y1 - y0).epsilon(0.0001));
        for (int k = 0; k < 4; ++k) {
            CHECK((before[i + k].x == x0 || before[i + k].x == x1));
            CHECK((before[i + k].y == y0 || before[i + k].y == y1));
        }
    }
    // The prior App/Web view uses ImPlot3D's initial quaternion and 84% box fill.
    auto rotate = [](double x, double y, double z) {
        const double qx = -0.513269, qy = -0.212596, qz = -0.318184, w = 0.76819;
        const double ux = qy * z - qz * y, uy = qz * x - qx * z, uz = qx * y - qy * x;
        return ImVec2(static_cast<float>(x + 2 * (w * ux + qy * uz - qz * uy)),
                      static_cast<float>(y + 2 * (w * uy + qz * ux - qx * uz)));
    };
    float mx = 0, my = 0;
    for (int i = 0; i < 8; ++i) {
        const auto q = rotate(i & 1 ? 0.5 : -0.5, i & 2 ? 0.5 : -0.5, i & 4 ? 0.5 : -0.5);
        mx = std::max(mx, std::abs(q.x)); my = std::max(my, std::abs(q.y));
    }
    const float want = std::min(0.84f * frame.content.GetWidth() / (2 * mx),
                                0.84f * frame.content.GetHeight() / (2 * my));
    // The native reference also retains ImPlot3D's inset around the normalized box.
    const ImVec2 padding = ImPlot3DStyle().PlotPadding;
    const float scale = want * std::min(frame.content.GetWidth() - 2 * padding.x,
                                        frame.content.GetHeight() - 2 * padding.y) /
                                std::min(frame.content.GetWidth(), frame.content.GetHeight());
    for (int i = 0; i < 8; ++i) {
        const double h = 0.5 / 1.04;
        const auto q = rotate(i & 1 ? h : -h, i & 2 ? h : -h, i & 4 ? h : -h);
        const ImVec2 want(frame.content.GetCenter().x + q.x * scale, frame.content.GetCenter().y - q.y * scale);
        bool found = false;
        for (std::size_t j = 0; j < before.size(); j += 4) {
            ImVec2 center(0, 0);
            for (int k = 0; k < 4; ++k) { center.x += before[j + k].x / 4; center.y += before[j + k].y / 4; }
            if (std::abs(center.x - want.x) < 0.5 && std::abs(center.y - want.y) < 0.5) found = true;
        }
        CHECK(found);
    }
    cloud(1000, 40);
    for (int i = 0; i < 3; ++i) ui.frame(draw);
    const auto after = vertices();
    REQUIRE(after.size() == before.size());
    for (std::size_t i = 0; i < before.size(); ++i) {
        CHECK(after[i].x == doctest::Approx(before[i].x).epsilon(0.0001));
        CHECK(after[i].y == doctest::Approx(before[i].y).epsilon(0.0001));
    }
}

TEST_CASE("component kit: stock series preserves sixty-four full-length lines") {
    HeadlessUi ui;
    caliper_host::BlueprintPanelView view;
    caliper_host::BlueprintTextures textures;
    caliper_host::BlueprintLook look;
    view.data.id = "full_series";
    view.data.primitive = blueprint::Primitive::series;
    for (int i = 0; i < 64; ++i) {
        caliper_host::SeriesLine line;
        line.name = "line_" + std::to_string(i);
        for (int j = 0; j < 8192; ++j) {
            line.x.push_back(j);
            line.y.push_back(i + std::sin(j * 0.01));
        }
        view.data.series.lines.push_back(std::move(line));
    }
    for (int frame = 0; frame < 3; ++frame) ui.frame([&] {
        caliper_host::draw_blueprint_panel(view, ImRect(0, 0, 640, 200), look, textures);
        const auto output = caliper_host::last_drawn_component_output();
        REQUIRE(output.has_value());
        REQUIRE_MESSAGE(output->error.ok(), output->error.message);
        CHECK(output->memory_bytes < caliper_ui::limits::kMemoryBytesMax);
        CHECK(output->steps_used < caliper_ui::limits::kStepsMax);
    });
}

TEST_CASE("component kit: stock plots dispatch shift selections and clear clicks") {
    const auto verify = [](blueprint::Primitive primitive, bool expand_on_click) {
        CAPTURE(static_cast<int>(primitive));
        CAPTURE(expand_on_click);
        HeadlessUi ui;
        caliper_host::BlueprintPanelView view;
        caliper_host::BlueprintSelection selection;
        caliper_host::BlueprintTextures textures;
        caliper_host::BlueprintLook look;
        view.data.id = "selection";
        view.data.primitive = primitive;
        view.show_title = false;
        view.selection = &selection;
        if (primitive == blueprint::Primitive::series) {
            caliper_host::SeriesLine line;
            line.name = "line";
            line.x = {0, 1, 2};
            line.y = {0, 1, 2};
            view.data.series.lines.push_back(line);
        } else {
            view.data.points.x = {0, 1, 2};
            view.data.points.y = {0, 1, 2};
        }
        float panel_width = expand_on_click ? 480.0f : 640.0f;
        ImRect content;
        auto draw = [&] {
            content = caliper_host::draw_blueprint_panel(view, ImRect(0, 0, panel_width, 200), look, textures).content;
            const auto output = caliper_host::last_drawn_component_output();
            REQUIRE(output.has_value());
            REQUIRE_MESSAGE(output->error.ok(), output->error.message);
        };
        ui.frame(draw);
        ui.frame(draw);
        auto& io = ImGui::GetIO();
        io.AddMousePosEvent(180, 80);
        io.AddKeyEvent(ImGuiMod_Shift, true);
        ui.frame(draw);
        io.AddMouseButtonEvent(0, true);
        ui.frame(draw);
        io.AddMousePosEvent(400, 130);
        ui.frame(draw);
        io.AddMouseButtonEvent(0, false);
        ui.frame(draw);
        ui.frame(draw);
        CHECK(selection.panel == view.data.id);
        CHECK(selection.x1 > selection.x0);
        CHECK(selection.kind == (primitive == blueprint::Primitive::series
            ? caliper_host::BlueprintSelection::Kind::range : caliper_host::BlueprintSelection::Kind::points));
        if (primitive == blueprint::Primitive::points) CHECK(selection.y1 > selection.y0);
        // A separate shift-click clears the selection through the same dispatcher.
        for (int i = 0; i < 25; ++i) ui.frame(draw);
        const ImVec2 expanded_point(550, 130);
        if (expand_on_click) {
            REQUIRE_FALSE(content.Contains(expanded_point));
            io.AddMousePosEvent(expanded_point.x, expanded_point.y);
            ui.frame(draw);
            panel_width = 640.0f;
        }
        io.AddMouseButtonEvent(0, true);
        ui.frame(draw);
        if (expand_on_click) REQUIRE(content.Contains(expanded_point));
        io.AddMouseButtonEvent(0, false);
        ui.frame(draw);
        CHECK(selection.empty());
    };
    for (const auto primitive : {blueprint::Primitive::series, blueprint::Primitive::points}) {
        verify(primitive, false);
        verify(primitive, true);
    }
}

TEST_CASE("component kit: heatmap and image child windows keep cell tooltips") {
    for (const auto primitive : {blueprint::Primitive::heatmap, blueprint::Primitive::image}) {
        CAPTURE(static_cast<int>(primitive));
        HeadlessUi ui;
        caliper_host::BlueprintPanelView view;
        caliper_host::BlueprintTextures textures;
        caliper_host::BlueprintLook look;
        view.data.id = "grid";
        view.data.primitive = primitive;
        view.show_title = false;
        auto& grid = view.data.grid;
        grid.rows = grid.cols = grid.source_rows = grid.source_cols = 2;
        grid.values = {1, 2, 3, 4};
        grid.vmin = 1;
        grid.vmax = 4;
        grid.rgba.assign(16, 255);
        auto draw = [&] {
            caliper_host::draw_blueprint_panel(view, ImRect(0, 0, 640, 200), look, textures);
        };
        ui.frame(draw);
        ImGui::GetIO().AddMousePosEvent(320, 80);
        ui.frame(draw);
        ui.frame(draw);
        {
            auto* host = caliper_host::last_drawn_component_host();
            REQUIRE(host != nullptr);
            caliper_ui::UiPieceContextScope piece(*host);
            auto* tooltip = ImGui::FindWindowByName("##Tooltip_00");
            REQUIRE(tooltip != nullptr);
            CHECK(tooltip->Active);
        }
        const auto& lists = ImGui::GetDrawData()->CmdLists;
        CHECK(std::any_of(lists.begin(), lists.end(), caliper_test::tooltip_paints));
    }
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
        CHECK(res.peak_heap_bytes > 0);
        REQUIRE(res.guard_usage.count("widgets") == 1);
        CHECK(res.guard_usage.at("widgets").used > 0);
        REQUIRE(res.panels.size() == 2);
        for (const auto& panel : res.panels) {
            CHECK_MESSAGE(panel.peak_heap_bytes > 0, panel.id);
            CHECK_MESSAGE(!panel.guard_usage.empty(), panel.id);
        }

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

TEST_CASE("component kit: every saved blueprint across examples, tests, and docs loads, validates, and passes blueprint.check") {
    caliper_host::BlueprintOffscreen* canvas = blueprint_test::canvas();
    if (!canvas) return;

    namespace fs = std::filesystem;
    std::vector<fs::path> files;
    const std::vector<fs::path> roots = {
        fs::path(CALIPER_BLUEPRINT_FIXTURES),
        fs::path(CALIPER_TEST_FIXTURES),
        fs::path(CALIPER_GALLERY_DIR),
        fs::path(CALIPER_EXAMPLES_DIR),
        fs::path(CALIPER_EXAMPLES_DIR).parent_path() / "docs",
        fs::path(CALIPER_TEST_FIXTURES).parent_path() / "draw_parity" / "dashboard",
    };
    for (const fs::path& root : roots) {
        if (!fs::exists(root)) continue;
        for (const auto& entry : fs::recursive_directory_iterator(root)) {
            if (!entry.is_regular_file()) continue;
            const std::string name = entry.path().filename().string();
            const bool is_bp = (name.size() > 15 && name.compare(name.size() - 15, 15, ".blueprint.toml") == 0) ||
                               name == "blueprint.toml";
            if (is_bp) files.push_back(entry.path());
        }
    }
    std::sort(files.begin(), files.end());
    files.erase(std::unique(files.begin(), files.end()), files.end());
    REQUIRE(files.size() >= 15u);

    caliper_host::OffscreenPanelRenderer renderer(canvas);
    int checked = 0;
    for (const fs::path& path : files) {
        CAPTURE(path.string());
        const std::string toml = read_text_file(path.string());
        const blueprint::ParseResult parsed = blueprint::parse_toml(toml);
        REQUIRE_MESSAGE(parsed.ok(),
                        path.filename().string() << ": " <<
                            (parsed.diagnostics.empty() ? std::string() : parsed.diagnostics[0].message));

        const blueprint::ValidationReport report = blueprint::validate(parsed.blueprint);
        bool has_error = false;
        std::string first_err;
        for (const blueprint::Diagnostic& d : report.diagnostics) {
            if (d.severity == blueprint::Severity::error) {
                has_error = true;
                first_err = d.code + ": " + d.message;
                break;
            }
        }
        CHECK_MESSAGE(!has_error, path.filename().string() << " validate error: " << first_err);

        // Locate nearest ancestor holding a pieces/ directory so workspace pins resolve cleanly.
        std::string ws;
        for (fs::path cur = path.parent_path(); !cur.empty() && cur != cur.parent_path(); cur = cur.parent_path()) {
            if (fs::is_directory(cur / "pieces")) {
                ws = cur.string();
                break;
            }
        }
        caliper_host::set_program_workspace(ws.empty() ? std::function<std::string()>{} : [ws]() { return ws; });

        const caliper_host::BlueprintCheckResult res = renderer.check_blueprint(parsed.blueprint, {}, 1280, 720);
        CHECK_MESSAGE(res.ok(), path.filename().string() << ": " << res.error);
        CHECK_MESSAGE(res.runtime_errors.empty(),
                      path.filename().string() << ": " <<
                          (res.runtime_errors.empty() ? std::string() : res.runtime_errors[0]));
        ++checked;
    }
    caliper_host::set_program_workspace({});
    MESSAGE("Validated and checked ", checked, " saved blueprints");
    CHECK(checked >= 15);
}
}  // TEST_SUITE("gpu")
