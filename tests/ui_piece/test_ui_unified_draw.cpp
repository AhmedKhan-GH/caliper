#include <doctest/doctest.h>

#include "caliper_codes.gen.h"
#include "ui_piece/ui_imgui.h"
#include "ui_piece/ui_imgui_internal.h"
#include "ui_piece/ui_vm.h"

#include <imgui.h>
#include <imgui_internal.h>
#include <implot.h>

#include <cmath>
#include <cstdint>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {

struct HeadlessImGui {
    ImGuiContext* imgui = nullptr;
    ImPlotContext* implot = nullptr;

    HeadlessImGui() {
        imgui = ImGui::CreateContext();
        implot = ImPlot::CreateContext();
        ImGuiIO& io = ImGui::GetIO();
        io.IniFilename = nullptr;
        io.LogFilename = nullptr;
        io.DisplaySize = ImVec2(960.0f, 640.0f);
        io.DeltaTime = 1.0f / 60.0f;
        io.ConfigErrorRecoveryEnableAssert = false;
        io.ConfigErrorRecoveryEnableTooltip = false;
        io.ConfigErrorRecoveryEnableDebugLog = false;

        unsigned char* pixels = nullptr;
        int w = 0;
        int h = 0;
        io.Fonts->GetTexDataAsRGBA32(&pixels, &w, &h);
        io.Fonts->SetTexID(static_cast<ImTextureID>(1));
        io.AddFocusEvent(true);
    }

    ~HeadlessImGui() {
        if (ImGui::GetCurrentContext() && ImGui::GetCurrentContext()->WithinFrameScope)
            ImGui::EndFrame();
        ImPlot::DestroyContext(implot);
        ImGui::DestroyContext(imgui);
    }

    void new_frame() { ImGui::NewFrame(); }
    void end_frame() { ImGui::EndFrame(); }
};

struct ImGuiErrorCounter {
    int count = 0;
    std::string first_message;

    ImGuiErrorCounter() {
        ImGuiContext& g = *ImGui::GetCurrentContext();
        g.ErrorCallback = [](ImGuiContext*, void* user, const char* msg) {
            auto* self = static_cast<ImGuiErrorCounter*>(user);
            if (self->count++ == 0)
                self->first_message = msg ? msg : "";
        };
        g.ErrorCallbackUserData = this;
    }

    ~ImGuiErrorCounter() {
        if (ImGuiContext* g = ImGui::GetCurrentContext()) {
            g->ErrorCallback = nullptr;
            g->ErrorCallbackUserData = nullptr;
        }
    }
};

// Lightweight headless backend with deterministic plot and world transforms
// and recorded vector commands for coordinate-mapping assertions.
class UnifiedRecordingBackend : public caliper_ui::UiBackend {
public:
    struct RecordedPoint {
        float x = 0.0f;
        float y = 0.0f;
    };

    struct RecordedOp {
        std::string kind;
        std::vector<RecordedPoint> pts;
        float rx = 0.0f;
        float ry = 0.0f;
        std::string id;
    };

    std::vector<RecordedOp> ops;
    std::string next_hit;
    caliper_ui::UiCanvasInput next_canvas_input;
    bool tilt_world = false;

    void text(std::string_view /*content*/, bool /*muted*/, bool /*mono*/) override {}
    bool button(std::string_view /*label*/, float /*width*/, float /*height*/) override { return false; }
    std::pair<double, bool> slider(std::string_view /*label*/, double value, double /*min_v*/, double /*max_v*/) override {
        return {value, false};
    }
    std::pair<bool, bool> checkbox(std::string_view /*label*/, bool value) override { return {value, false}; }

    bool plot_begin(std::string_view /*title*/, const caliper_ui::UiPlotOptions& /*opts*/) override {
        return true;
    }
    void plot_line(std::string_view /*label*/, const double* /*xs*/, const double* /*ys*/, std::size_t /*count*/) override {}
    void plot_finish() override {}

    // Plot data (x, y) -> screen (100 + 20*x, 200 - 10*y),
    // plot inner origin at screen (100, 50) -> local (20*x, 150 - 10*y).
    std::pair<float, float> plot_to_pixels(double x, double y) override {
        return {static_cast<float>(100.0 + 20.0 * x), static_cast<float>(200.0 - 10.0 * y)};
    }

    std::pair<float, float> plot_to_local_pixels(double x, double y) override {
        return {static_cast<float>(20.0 * x), static_cast<float>(150.0 - 10.0 * y)};
    }

    bool scene_begin(
        std::string_view /*id*/,
        float /*w*/,
        float /*h*/,
        const caliper_ui::UiSceneOpts& /*opts*/) override {
        return true;
    }

    // World (x, y, z) -> viewport-local (50 + 10*x + 2*z, 80 - 10*y + 4*z),
    // or tilted when tilt_world is true to exercise the 3-D quad fallback.
    std::pair<float, float> scene_world_to_pixels(double x, double y, double z) const override {
        if (tilt_world) {
            return {
                static_cast<float>(50.0 + 10.0 * x + 3.0 * y + 2.0 * z),
                static_cast<float>(80.0 - 10.0 * y + 2.0 * x + 4.0 * z)};
        }
        return {
            static_cast<float>(50.0 + 10.0 * x + 2.0 * z),
            static_cast<float>(80.0 - 10.0 * y + 4.0 * z)};
    }

    caliper_ui::UiCanvasInput canvas_input() const override { return next_canvas_input; }
    std::string canvas_hit() const override { return next_hit; }

    void canvas_begin_path() override {
        ops.push_back(RecordedOp{"begin_path", {}, 0.0f, 0.0f, ""});
    }

    bool canvas_move_to(float x, float y, std::string* /*error_out*/) override {
        ops.push_back(RecordedOp{"move_to", {{x, y}}, 0.0f, 0.0f, ""});
        return true;
    }

    bool canvas_line_to(float x, float y, std::string* /*error_out*/) override {
        ops.push_back(RecordedOp{"line_to", {{x, y}}, 0.0f, 0.0f, ""});
        return true;
    }

    bool canvas_cubic_to(
        float c1x, float c1y, float c2x, float c2y, float x, float y, std::string* /*error_out*/) override {
        ops.push_back(RecordedOp{"cubic_to", {{c1x, c1y}, {c2x, c2y}, {x, y}}, 0.0f, 0.0f, ""});
        return true;
    }

    void canvas_close_path() override {
        ops.push_back(RecordedOp{"close_path", {}, 0.0f, 0.0f, ""});
    }

    bool canvas_fill(
        std::uint32_t /*color*/,
        const caliper_ui::UiCanvasFillOptions& opts,
        std::string* /*error_out*/) override {
        ops.push_back(RecordedOp{"fill", {}, 0.0f, 0.0f, opts.id});
        return true;
    }

    bool canvas_stroke(
        std::uint32_t /*color*/,
        float /*thickness*/,
        const caliper_ui::UiCanvasStrokeOptions& opts,
        std::string* /*error_out*/) override {
        ops.push_back(RecordedOp{"stroke", {}, 0.0f, 0.0f, opts.id});
        return true;
    }

    bool canvas_polygon(
        const std::pair<float, float>* pts,
        std::size_t count,
        std::uint32_t /*color*/,
        const caliper_ui::UiCanvasFillOptions& opts,
        std::string* /*error_out*/) override {
        RecordedOp op;
        op.kind = "polygon";
        op.id = opts.id;
        for (std::size_t i = 0; i < count; ++i)
            op.pts.push_back({pts[i].first, pts[i].second});
        ops.push_back(std::move(op));
        return true;
    }

    bool canvas_rect_filled_ex(
        float x,
        float y,
        float w,
        float h,
        std::uint32_t /*color*/,
        const caliper_ui::UiCanvasFillOptions& opts,
        bool /*has_opts*/,
        std::string* /*error_out*/) override {
        ops.push_back(RecordedOp{"rect_filled", {{x, y}, {x + w, y + h}}, w, h, opts.id});
        return true;
    }

    bool canvas_circle_filled_ex(
        float cx,
        float cy,
        float r,
        std::uint32_t /*color*/,
        const caliper_ui::UiCanvasFillOptions& opts,
        bool /*has_opts*/,
        std::string* /*error_out*/) override {
        ops.push_back(RecordedOp{"circle_filled", {{cx, cy}}, r, r, opts.id});
        return true;
    }

    bool canvas_ellipse_filled(
        float cx,
        float cy,
        float rx,
        float ry,
        std::uint32_t /*color*/,
        const caliper_ui::UiCanvasFillOptions& opts,
        std::string* /*error_out*/) override {
        ops.push_back(RecordedOp{"ellipse_filled", {{cx, cy}}, rx, ry, opts.id});
        return true;
    }
};

nlohmann::json find_write(const caliper_ui::UiFrameResult& res, std::string_view key) {
    for (auto it = res.state_writes.rbegin(); it != res.state_writes.rend(); ++it) {
        if (it->id == key)
            return it->value;
    }
    return nullptr;
}

struct FrameRunResult {
    caliper_ui::UiFrameResult frame;
    std::vector<caliper_ui::UiWidgetRect> widgets;
};

FrameRunResult run_imgui_frame(
    HeadlessImGui& ui,
    caliper_ui::UiVm& vm,
    caliper_ui::UiFrameInput& input,
    const caliper_ui::UiLookColors& look,
    ImVec2 mouse_pos,
    bool mouse_down,
    bool mouse_clicked_frame = false) {
    ImGuiIO& io = ImGui::GetIO();
    io.AddMousePosEvent(mouse_pos.x, mouse_pos.y);
    io.AddMouseButtonEvent(0, mouse_down);
    (void)mouse_clicked_frame;

    ui.new_frame();
    ImGui::SetNextWindowPos(ImVec2(0.0f, 0.0f));
    ImGui::SetNextWindowSize(ImVec2(960.0f, 640.0f));
    ImGui::Begin("UnifiedDrawTest");
    std::vector<caliper_ui::UiWidgetRect> widgets;
    caliper_ui::ImGuiUiBackend backend(look, ImVec2(0.0f, 0.0f), ImVec2(960.0f, 640.0f), widgets);
    const caliper_ui::UiFrameResult res = vm.frame(input, backend);
    ImGui::End();
    ui.end_frame();
    return FrameRunResult{res, std::move(widgets)};
}

}  // namespace

TEST_CASE("unified_draw: strict Luau types for CoordSpace, space helpers, per-call space/z, and 3-D path args") {
    const std::string valid_src = R"luau(
--!strict
return {
    draw = function(_ctx: UiContext): ()
        local sp: CoordSpace = "pixels"
        canvas.begin("c", 120, 80)
        canvas.set_space(sp)
        local cur: CoordSpace = canvas.get_space()
        canvas.with_space(cur, function(): ()
            canvas.begin_path()
            canvas.move_to(10, 10)
            canvas.cubic_to(20, 0, 40, 20, 50, 10)
            canvas.close_path()
            canvas.fill(theme.accent, { id = "m", space = "pixels", screen_space = true })
            canvas.stroke(theme.line, 1.5, { space = "pixels" })
        end)
        canvas.finish()

        if plot.begin("P", { x_min = 0, x_max = 10, y_min = 0, y_max = 10, height = 160 }) then
            canvas.set_space("plot")
            canvas.circle_filled(5, 5, 0.5, theme.accent, { id = "dot" })
            canvas.circle_filled(5, 5, 6, theme.line, { space = "plot", screen_space = true })
            canvas.text(5, 5, "pt", theme.text, { space = "plot", align_x = 0.5 })
            plot.finish()
        end

        if scene.begin("S", 200, 160, { camera = "pan_zoom" }) then
            canvas.with_space("world", function(): ()
                canvas.begin_path()
                canvas.move_to(0, 0, 0.5)
                canvas.line_to(1, 0, 0.5)
                canvas.quad_to(0.5, 1, 0, 1, 0.5, 0.5)
                canvas.cubic_to(0.2, 0.8, 0.8, 0.8, 0, 0, 0.5, 0.5, 0.5)
                canvas.arc(0, 0, 0.25, 0, 3.14, false, 0.5)
                canvas.close_path()
                canvas.fill(theme.accent, { id = "w", space = "world", z = 0.5 })
                canvas.stroke(theme.line, 1.5, { space = "world", z = 0.5 })
                canvas.polygon({ { 0, 0, 0.1 }, { 1, 0, 0.2 }, { 0.5, 1, 0.3 } }, theme.accent)
            end)
            scene.finish()
        end
    end,
}
)luau";

    const caliper_ui::UiCheckResult ok_res = caliper_ui::check_and_compile_ui_piece(valid_src);
    CHECK_MESSAGE(ok_res.ok(), ok_res.diagnostic.code << ": " << ok_res.diagnostic.message);

    const std::string bad_space_src = R"luau(
--!strict
return {
    draw = function(_ctx: UiContext): ()
        canvas.begin("c", 100, 100)
        canvas.set_space("clip_space")
        canvas.finish()
    end,
}
)luau";
    const caliper_ui::UiCheckResult bad_res = caliper_ui::check_and_compile_ui_piece(bad_space_src);
    CHECK_FALSE(bad_res.ok());
    CHECK(bad_res.diagnostic.code == caliper_codes::kPieceUiTypeError);
}

TEST_CASE("unified_draw: scope guards, space validation, and with_space restoration") {
    SUBCASE("canvas.begin, reserve, and finish are refused inside scene.begin") {
        const char* stmts[] = {
            "canvas.begin(\"nested\", 40, 40)",
            "canvas.reserve(\"nested\", 40, 40)",
            "canvas.finish()",
        };
        for (const char* stmt : stmts) {
            CAPTURE(stmt);
            const std::string src =
                "--!strict\nreturn {\n    draw = function(_ctx: UiContext): ()\n"
                "        if scene.begin(\"S\", 160, 120) then\n            " +
                std::string(stmt) +
                "\n            scene.finish()\n        end\n    end,\n}\n";
            caliper_ui::UiVm vm;
            REQUIRE_MESSAGE(vm.load(src), vm.diagnostic().code << ": " << vm.diagnostic().message);
            UnifiedRecordingBackend backend;
            caliper_ui::UiFrameInput in;
            const auto res = vm.frame(in, backend);
            CHECK_FALSE(res.ok());
            CHECK(res.error.code == caliper_codes::kProgramUiError);
            CHECK(res.error.message.find("inside scene.begin/scene.finish") != std::string::npos);
        }
    }

    SUBCASE("plot space is refused outside plot and world space is refused outside scene") {
        struct BadSpaceCase {
            const char* name;
            const char* body;
            const char* expected;
        };
        const BadSpaceCase cases[] = {
            {"plot_in_canvas_set",
             "canvas.begin(\"c\", 100, 100); canvas.set_space(\"plot\"); canvas.finish()",
             "plot.begin/plot.finish"},
            {"plot_in_canvas_opt",
             "canvas.begin(\"c\", 100, 100); canvas.circle_filled(10, 10, 4, theme.accent, { space = \"plot\" }); canvas.finish()",
             "plot.begin/plot.finish"},
            {"world_in_canvas_set",
             "canvas.begin(\"c\", 100, 100); canvas.set_space(\"world\"); canvas.finish()",
             "scene.begin/scene.finish"},
            {"world_in_plot_opt",
             "if plot.begin(\"P\") then canvas.circle_filled(1, 1, 1, theme.accent, { space = \"world\" }); plot.finish() end",
             "scene.begin/scene.finish"},
            {"plot_in_scene_set",
             "if scene.begin(\"S\", 100, 100) then canvas.set_space(\"plot\"); scene.finish() end",
             "plot.begin/plot.finish"},
            {"ui_image_non_pixels",
             "ui.image(\"img\", { 0, 1, 1, 0 }, 2, 2, { space = \"plot\" })",
             "'pixels'"},
        };
        for (const BadSpaceCase& tc : cases) {
            CAPTURE(tc.name);
            const std::string src =
                "--!strict\nreturn {\n    draw = function(_ctx: UiContext): ()\n        " +
                std::string(tc.body) + "\n    end,\n}\n";
            caliper_ui::UiVm vm;
            REQUIRE_MESSAGE(vm.load(src), vm.diagnostic().code << ": " << vm.diagnostic().message);
            UnifiedRecordingBackend backend;
            caliper_ui::UiFrameInput in;
            const auto res = vm.frame(in, backend);
            CHECK_FALSE(res.ok());
            CHECK(res.error.code == caliper_codes::kProgramUiError);
            CHECK_MESSAGE(
                res.error.message.find(tc.expected) != std::string::npos,
                "actual: " << res.error.message);
        }
    }

    SUBCASE("with_space restores space on normal exit and after pcall error, and scope finish resets to pixels") {
        const std::string src = R"luau(
--!strict
return {
    draw = function(_ctx: UiContext): ()
        if plot.begin("P") then
            state.set("s0", canvas.get_space())
            canvas.with_space("plot", function(): ()
                state.set("s1", canvas.get_space())
                canvas.with_space("pixels", function(): ()
                    state.set("s2", canvas.get_space())
                end)
                state.set("s3", canvas.get_space())
            end)
            state.set("s4", canvas.get_space())

            local ok = pcall(function(): ()
                canvas.with_space("plot", function(): ()
                    error("boom")
                end)
            end)
            state.set("pcall_ok", ok)
            state.set("s5", canvas.get_space())
            canvas.set_space("plot")
            plot.finish()
        end

        canvas.begin("c", 100, 100)
        state.set("s6", canvas.get_space())
        canvas.finish()
    end,
}
)luau";
        caliper_ui::UiVm vm;
        REQUIRE_MESSAGE(vm.load(src), vm.diagnostic().code << ": " << vm.diagnostic().message);
        UnifiedRecordingBackend backend;
        caliper_ui::UiFrameInput in;
        const auto res = vm.frame(in, backend);
        REQUIRE_MESSAGE(res.ok(), res.error.code << ": " << res.error.message);
        CHECK(find_write(res, "s0").get<std::string>() == "pixels");
        CHECK(find_write(res, "s1").get<std::string>() == "plot");
        CHECK(find_write(res, "s2").get<std::string>() == "pixels");
        CHECK(find_write(res, "s3").get<std::string>() == "plot");
        CHECK(find_write(res, "s4").get<std::string>() == "pixels");
        CHECK(find_write(res, "pcall_ok").get<bool>() == false);
        CHECK(find_write(res, "s5").get<std::string>() == "pixels");
        CHECK(find_write(res, "s6").get<std::string>() == "pixels");
    }
}

TEST_CASE("unified_draw: coordinate mapping, path re-materialization, 3-D vertices, and screen_space radii") {
    const std::string src = R"luau(
--!strict
return {
    draw = function(_ctx: UiContext): ()
        if plot.begin("P") then
            -- Build path while default space is "pixels", then fill with per-call space="plot"
            -- and follow with stroke() reusing the materialized "plot" path.
            canvas.begin_path()
            canvas.move_to(1, 2)
            canvas.cubic_to(2, 4, 3, 4, 4, 2)
            canvas.close_path()
            canvas.fill(theme.accent, { id = "bezier_plot", space = "plot" })
            canvas.stroke(theme.line, 2.0)

            -- Plot-space circle maps data radius to anisotropic ellipse (rx=20*r, ry=10*r);
            -- screen_space=true keeps pixel radius r=7.
            canvas.circle_filled(2, 3, 1.5, theme.accent, { space = "plot" })
            canvas.circle_filled(2, 3, 7, theme.line, { space = "plot", screen_space = true })
            plot.finish()
        end

        if scene.begin("S", 200, 160) then
            -- 3-D world polygon with per-vertex z and default opts.z on 2-D pairs.
            canvas.polygon(
                { { 1, 2, 3 }, { 2, 0, -1 }, { 0, 1 } },
                theme.accent,
                { id = "poly_world", space = "world", z = 2.0 })
            -- World-space rect_filled maps all 4 corners through world_to_pixels.
            canvas.rect_filled(0, 0, 2, 1, theme.line, { id = "rect_world", space = "world", z = 1.0 })
            scene.finish()
        end
    end,
}
)luau";

    caliper_ui::UiVm vm;
    REQUIRE_MESSAGE(vm.load(src), vm.diagnostic().code << ": " << vm.diagnostic().message);
    UnifiedRecordingBackend backend;
    caliper_ui::UiFrameInput in;
    const auto res = vm.frame(in, backend);
    REQUIRE_MESSAGE(res.ok(), res.error.code << ": " << res.error.message);

    // Find the re-materialized plot path (the second begin_path before fill("bezier_plot")).
    int fill_idx = -1;
    int stroke_idx = -1;
    int ellipse_idx = -1;
    int screen_circle_idx = -1;
    int poly_world_idx = -1;
    int rect_world_idx = -1;
    for (int i = 0; i < static_cast<int>(backend.ops.size()); ++i) {
        const auto& op = backend.ops[static_cast<std::size_t>(i)];
        if (op.kind == "fill" && op.id == "bezier_plot")
            fill_idx = i;
        else if (op.kind == "stroke" && fill_idx >= 0 && stroke_idx < 0)
            stroke_idx = i;
        else if (op.kind == "ellipse_filled")
            ellipse_idx = i;
        else if (op.kind == "circle_filled")
            screen_circle_idx = i;
        else if (op.kind == "polygon" && op.id == "poly_world")
            poly_world_idx = i;
        else if (op.kind == "rect_filled" && op.id == "rect_world")
            rect_world_idx = i;
    }

    REQUIRE(fill_idx >= 4);
    // Re-materialized commands right before fill: begin_path, move_to(1,2), cubic_to(...), close_path
    const auto& move_op = backend.ops[static_cast<std::size_t>(fill_idx - 3)];
    const auto& cubic_op = backend.ops[static_cast<std::size_t>(fill_idx - 2)];
    REQUIRE(move_op.kind == "move_to");
    REQUIRE(move_op.pts.size() == 1);
    // plot_to_local_pixels(1, 2) = (20, 130)
    CHECK(move_op.pts[0].x == doctest::Approx(20.0f));
    CHECK(move_op.pts[0].y == doctest::Approx(130.0f));
    REQUIRE(cubic_op.kind == "cubic_to");
    REQUIRE(cubic_op.pts.size() == 3);
    // (2,4)->(40,110), (3,4)->(60,110), (4,2)->(80,130)
    CHECK(cubic_op.pts[0].x == doctest::Approx(40.0f));
    CHECK(cubic_op.pts[0].y == doctest::Approx(110.0f));
    CHECK(cubic_op.pts[2].x == doctest::Approx(80.0f));
    CHECK(cubic_op.pts[2].y == doctest::Approx(130.0f));
    // Stroke right after fill should NOT emit another begin_path (reuses materialized plot path).
    REQUIRE(stroke_idx == fill_idx + 1);

    // Plot-space circle (2, 3, r=1.5) -> local center (40, 120), rx=30, ry=15.
    REQUIRE(ellipse_idx >= 0);
    CHECK(backend.ops[static_cast<std::size_t>(ellipse_idx)].pts[0].x == doctest::Approx(40.0f));
    CHECK(backend.ops[static_cast<std::size_t>(ellipse_idx)].pts[0].y == doctest::Approx(120.0f));
    CHECK(backend.ops[static_cast<std::size_t>(ellipse_idx)].rx == doctest::Approx(30.0f));
    CHECK(backend.ops[static_cast<std::size_t>(ellipse_idx)].ry == doctest::Approx(15.0f));

    // Screen-space circle (2, 3, r=7) -> local center (40, 120), pixel radius 7.
    REQUIRE(screen_circle_idx >= 0);
    CHECK(backend.ops[static_cast<std::size_t>(screen_circle_idx)].pts[0].x == doctest::Approx(40.0f));
    CHECK(backend.ops[static_cast<std::size_t>(screen_circle_idx)].pts[0].y == doctest::Approx(120.0f));
    CHECK(backend.ops[static_cast<std::size_t>(screen_circle_idx)].rx == doctest::Approx(7.0f));

    // 3-D world polygon: (1,2,3)->(66,72), (2,0,-1)->(68,76), (0,1,z=2)->(54,78).
    REQUIRE(poly_world_idx >= 0);
    const auto& poly = backend.ops[static_cast<std::size_t>(poly_world_idx)];
    REQUIRE(poly.pts.size() == 3);
    CHECK(poly.pts[0].x == doctest::Approx(66.0f));
    CHECK(poly.pts[0].y == doctest::Approx(72.0f));
    CHECK(poly.pts[1].x == doctest::Approx(68.0f));
    CHECK(poly.pts[1].y == doctest::Approx(76.0f));
    CHECK(poly.pts[2].x == doctest::Approx(54.0f));
    CHECK(poly.pts[2].y == doctest::Approx(78.0f));

    // Axis-aligned world-space rect_filled maps (0,0,1)->(52,84) and (2,1,1)->(72,74)
    // to rect (52, 74, w=20, h=10).
    REQUIRE(rect_world_idx >= 0);
    const auto& rbox = backend.ops[static_cast<std::size_t>(rect_world_idx)];
    REQUIRE(rbox.pts.size() == 2);
    CHECK(rbox.pts[0].x == doctest::Approx(52.0f));
    CHECK(rbox.pts[0].y == doctest::Approx(74.0f));
    CHECK(rbox.rx == doctest::Approx(20.0f));
    CHECK(rbox.ry == doctest::Approx(10.0f));

    // Tilted 3-D world view falls back to a 4-vertex polygon quad.
    backend.ops.clear();
    backend.tilt_world = true;
    const auto res_tilted = vm.frame(in, backend);
    REQUIRE_MESSAGE(res_tilted.ok(), res_tilted.error.code << ": " << res_tilted.error.message);
    int tilted_quad_idx = -1;
    for (int i = 0; i < static_cast<int>(backend.ops.size()); ++i) {
        if (backend.ops[static_cast<std::size_t>(i)].kind == "polygon" &&
            backend.ops[static_cast<std::size_t>(i)].id == "rect_world") {
            tilted_quad_idx = i;
        }
    }
    REQUIRE(tilted_quad_idx >= 0);
    CHECK(backend.ops[static_cast<std::size_t>(tilted_quad_idx)].pts.size() == 4);
}

TEST_CASE("unified_draw: ImGuiUiBackend hit-testing, input, local_pointer, and aliases in plot and scene") {
    HeadlessImGui ui;
    ImGuiErrorCounter errors;
    const caliper_ui::UiLookColors look = caliper_ui::sternbild_ui_look();

    const std::string src = R"luau(
--!strict
local function draw_bezier_mark(
    cx: number,
    cy: number,
    rx: number,
    ry: number,
    space: CoordSpace,
    id: string
): ()
    canvas.begin_path()
    canvas.move_to(cx - rx, cy)
    canvas.cubic_to(cx - rx, cy + ry * 1.4, cx + rx, cy + ry * 1.4, cx + rx, cy)
    canvas.cubic_to(cx + rx, cy - ry * 1.4, cx - rx, cy - ry * 1.4, cx - rx, cy)
    canvas.close_path()
    canvas.fill(theme.accent, { id = id, space = space })
    canvas.stroke(theme.line, 2.0, { space = space })
end

return {
    draw = function(_ctx: UiContext): ()
        if plot.begin("UnifiedPlot", { x_min = 0, x_max = 10, y_min = 0, y_max = 10, width = 360, height = 220, legend = false }) then
            -- Interleave plot series, plot.draw_* alias, and canvas.* in plot space.
            plot.line("ref", { 0, 10 }, { 0, 10 })
            plot.draw_line(0, 5, 10, 5, theme.rule, 1.0)
            draw_bezier_mark(5.0, 5.0, 2.0, 2.0, "plot", "bezier_mark")
            canvas.text(5.0, 8.5, "plot mark", theme.text, { space = "plot", align_x = 0.5 })

            local px, py = plot.plot_to_pixels(5.0, 5.0)
            local hit = canvas.hit()
            local inp = canvas.input()
            local lp = canvas.local_pointer()
            state.set("plot_nums", {
                px,
                py,
                lp.x,
                lp.y,
                if inp.hovered then 1 else 0,
                if inp.pressed then 1 else 0,
                if inp.clicked then 1 else 0,
                if lp.hovered then 1 else 0,
            })
            state.set("plot_hits", (hit or "") .. "|" .. (inp.hit or ""))
            plot.finish()
        end

        if scene.begin("UnifiedScene", 360, 220, { camera = "pan_zoom", center_x = 0, center_y = 0, half_height = 2.0 }) then
            -- Interleave scene.draw_* alias and canvas.* in world space.
            scene.draw_line(8, 8, 40, 8, theme.rule, 1.0)
            draw_bezier_mark(0.0, 0.0, 0.7, 0.7, "world", "bezier_mark")
            canvas.with_space("world", function(): ()
                canvas.circle_filled(1.5, 0.0, 5.0, theme.line, { screen_space = true })
            end)

            local r = scene.rect()
            local wx, wy = scene.world_to_pixels(0.0, 0.0, 0.0)
            local hit = canvas.hit()
            local inp = canvas.input()
            local lp = canvas.local_pointer()
            state.set("scene_nums", {
                r.x + wx,
                r.y + wy,
                wx,
                wy,
                lp.x,
                lp.y,
                if inp.hovered then 1 else 0,
                if inp.pressed then 1 else 0,
                if inp.clicked then 1 else 0,
                if lp.hovered then 1 else 0,
            })
            state.set("scene_hits", (hit or "") .. "|" .. (inp.hit or ""))
            scene.finish()
        end
    end,
}
)luau";

    caliper_ui::UiVm vm;
    REQUIRE_MESSAGE(vm.load(src), vm.diagnostic().code << ": " << vm.diagnostic().message);
    caliper_ui::UiFrameInput in;

    // Frame 1: warm up layout and discover screen coordinates of both marks.
    const auto f1 = run_imgui_frame(ui, vm, in, look, ImVec2(5.0f, 5.0f), false);
    REQUIRE_MESSAGE(f1.frame.ok(), f1.frame.error.code << ": " << f1.frame.error.message);
    const auto pn1 = find_write(f1.frame, "plot_nums");
    const auto sn1 = find_write(f1.frame, "scene_nums");
    const float plot_tx = static_cast<float>(pn1.at(0).get<double>());
    const float plot_ty = static_cast<float>(pn1.at(1).get<double>());
    const float scene_tx = static_cast<float>(sn1.at(0).get<double>());
    const float scene_ty = static_cast<float>(sn1.at(1).get<double>());
    const float scene_lx = static_cast<float>(sn1.at(2).get<double>());
    const float scene_ly = static_cast<float>(sn1.at(3).get<double>());
    CHECK(find_write(f1.frame, "plot_hits").get<std::string>() == "|");
    CHECK(find_write(f1.frame, "scene_hits").get<std::string>() == "|");

    // Frame 2: hover over the Bezier mark in the plot.
    const auto f2 = run_imgui_frame(ui, vm, in, look, ImVec2(plot_tx, plot_ty), false);
    REQUIRE_MESSAGE(f2.frame.ok(), f2.frame.error.code << ": " << f2.frame.error.message);
    const auto pn2 = find_write(f2.frame, "plot_nums");
    CHECK(find_write(f2.frame, "plot_hits").get<std::string>() == "bezier_mark|");
    CHECK(pn2.at(4).get<double>() == doctest::Approx(1.0));
    CHECK(pn2.at(7).get<double>() == doctest::Approx(1.0));
    CHECK(find_write(f2.frame, "scene_hits").get<std::string>() == "|");
    CHECK(vm.last_canvas_hit("plot:UnifiedPlot") == "bezier_mark");
    CHECK(vm.last_canvas_hit("scene:UnifiedScene").empty());

    // Frame 3: press left mouse button on the plot mark (and verify cached hit from frame 2).
    const auto f3 = run_imgui_frame(ui, vm, in, look, ImVec2(plot_tx, plot_ty), true);
    REQUIRE_MESSAGE(f3.frame.ok(), f3.frame.error.code << ": " << f3.frame.error.message);
    const auto pn3 = find_write(f3.frame, "plot_nums");
    CHECK(find_write(f3.frame, "plot_hits").get<std::string>() == "bezier_mark|bezier_mark");
    CHECK(pn3.at(5).get<double>() == doctest::Approx(1.0));

    // Frame 4: release left mouse button on the plot mark -> clicked == true.
    const auto f4 = run_imgui_frame(ui, vm, in, look, ImVec2(plot_tx, plot_ty), false);
    REQUIRE_MESSAGE(f4.frame.ok(), f4.frame.error.code << ": " << f4.frame.error.message);
    const auto pn4 = find_write(f4.frame, "plot_nums");
    CHECK(find_write(f4.frame, "plot_hits").get<std::string>() == "bezier_mark|bezier_mark");
    CHECK(pn4.at(6).get<double>() == doctest::Approx(1.0));

    // Frame 5: hover over the Bezier mark in the scene.
    const auto f5 = run_imgui_frame(ui, vm, in, look, ImVec2(scene_tx, scene_ty), false);
    REQUIRE_MESSAGE(f5.frame.ok(), f5.frame.error.code << ": " << f5.frame.error.message);
    const auto sn5 = find_write(f5.frame, "scene_nums");
    CHECK(find_write(f5.frame, "plot_hits").get<std::string>() == "|bezier_mark");
    CHECK(find_write(f5.frame, "scene_hits").get<std::string>() == "bezier_mark|");
    CHECK(sn5.at(6).get<double>() == doctest::Approx(1.0));
    CHECK(sn5.at(9).get<double>() == doctest::Approx(1.0));
    CHECK(sn5.at(4).get<double>() == doctest::Approx(scene_lx).epsilon(1.0));
    CHECK(sn5.at(5).get<double>() == doctest::Approx(scene_ly).epsilon(1.0));
    CHECK(vm.last_canvas_hit("plot:UnifiedPlot").empty());
    CHECK(vm.last_canvas_hit("scene:UnifiedScene") == "bezier_mark");

    // Frame 6: press and release on the scene mark -> clicked == true.
    const auto f6 = run_imgui_frame(ui, vm, in, look, ImVec2(scene_tx, scene_ty), true);
    REQUIRE_MESSAGE(f6.frame.ok(), f6.frame.error.code << ": " << f6.frame.error.message);
    const auto sn6 = find_write(f6.frame, "scene_nums");
    CHECK(find_write(f6.frame, "scene_hits").get<std::string>() == "bezier_mark|bezier_mark");
    CHECK(sn6.at(7).get<double>() == doctest::Approx(1.0));

    const auto f7 = run_imgui_frame(ui, vm, in, look, ImVec2(scene_tx, scene_ty), false);
    REQUIRE_MESSAGE(f7.frame.ok(), f7.frame.error.code << ": " << f7.frame.error.message);
    const auto sn7 = find_write(f7.frame, "scene_nums");
    CHECK(find_write(f7.frame, "scene_hits").get<std::string>() == "bezier_mark|bezier_mark");
    CHECK(sn7.at(8).get<double>() == doctest::Approx(1.0));

    CHECK_MESSAGE(errors.count == 0, "ImGui error: " << errors.first_message);
}

TEST_CASE("unified_draw: ui_lint recognizes canvas geometry in plot/scene and treats space helpers as state") {
    SUBCASE("canvas vector draw inside plot sets has_custom_geometry and avoids stock chart stack warning") {
        const std::string src = R"luau(
--!strict
return {
    draw = function(_ctx: UiContext): ()
        if plot.begin("P1", { x_min = 0, x_max = 1, y_min = 0, y_max = 1 }) then
            canvas.begin_path()
            canvas.move_to(0.1, 0.2)
            canvas.cubic_to(0.3, 0.8, 0.7, 0.8, 0.9, 0.2)
            canvas.close_path()
            canvas.fill(theme.accent, { id = "m", space = "plot" })
            plot.finish()
        end
        if plot.begin("P2", { x_min = 0, x_max = 1, y_min = 0, y_max = 1 }) then
            plot.line("s", { 0, 1 }, { 0, 1 })
            plot.finish()
        end
    end,
}
)luau";
        const caliper_ui::UiPieceAnalysis a = caliper_ui::analyze_ui_piece(src);
        CHECK(a.has_visual_output);
        CHECK(a.has_geometric_view);
        CHECK(a.has_custom_geometry);
        for (const auto& f : a.lint) {
            CHECK(f.code != caliper_codes::kPieceUiLintStockChartStack);
        }
    }

    SUBCASE("set_space, get_space, and with_space alone do not count as custom geometry") {
        const std::string src = R"luau(
--!strict
return {
    draw = function(_ctx: UiContext): ()
        if plot.begin("P1", { x_min = 0, x_max = 1, y_min = 0, y_max = 1 }) then
            canvas.set_space("plot")
            local _sp = canvas.get_space()
            canvas.with_space("pixels", function(): () end)
            plot.line("s", { 0, 1 }, { 0, 1 })
            plot.finish()
        end
    end,
}
)luau";
        const caliper_ui::UiPieceAnalysis a = caliper_ui::analyze_ui_piece(src);
        CHECK(a.has_visual_output);
        CHECK(a.has_geometric_view);
        CHECK_FALSE(a.has_custom_geometry);
    }

    SUBCASE("canvas.with_space world inside scene satisfies scene coord transform check") {
        const std::string src = R"luau(
--!strict
return {
    draw = function(_ctx: UiContext): ()
        if scene.begin("S", 240, 180, { camera = "pan_zoom" }) then
            canvas.with_space("world", function(): ()
                canvas.circle_filled(0, 0, 0.3, theme.accent, { id = "w" })
            end)
            scene.finish()
        end
    end,
}
)luau";
        const caliper_ui::UiPieceAnalysis a = caliper_ui::analyze_ui_piece(src);
        CHECK(a.has_visual_output);
        CHECK(a.has_custom_geometry);
        CHECK(a.lint.empty());
    }
}
