#include <doctest/doctest.h>

#include "ui_piece/ui_vector.h"

#include <imgui.h>
#include <imgui_internal.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

namespace {

constexpr float kPi = 3.14159265358979323846f;
constexpr float kHalfPi = 1.57079632679489661923f;
constexpr float kQuarterPi = 0.78539816339744830962f;

struct HeadlessVectorImGui {
    ImGuiContext* ctx = nullptr;

    explicit HeadlessVectorImGui(bool allow_vtx_offset = true) {
        ctx = ImGui::CreateContext();
        ImGuiIO& io = ImGui::GetIO();
        io.IniFilename = nullptr;
        io.LogFilename = nullptr;
        io.DisplaySize = ImVec2(1280.0f, 720.0f);
        io.DeltaTime = 1.0f / 60.0f;
        io.ConfigErrorRecoveryEnableAssert = false;
        io.ConfigErrorRecoveryEnableTooltip = false;
        io.ConfigErrorRecoveryEnableDebugLog = false;
        if (allow_vtx_offset)
            io.BackendFlags |= ImGuiBackendFlags_RendererHasVtxOffset;

        unsigned char* pixels = nullptr;
        int w = 0;
        int h = 0;
        io.Fonts->GetTexDataAsRGBA32(&pixels, &w, &h);
        io.Fonts->SetTexID(static_cast<ImTextureID>(1));
    }

    ~HeadlessVectorImGui() {
        if (ImGui::GetCurrentContext() && ImGui::GetCurrentContext()->WithinFrameScope)
            ImGui::EndFrame();
        ImGui::DestroyContext(ctx);
    }

    ImDrawList* begin_window() {
        ImGui::NewFrame();
        ImGui::SetNextWindowPos(ImVec2(0.0f, 0.0f));
        ImGui::SetNextWindowSize(ImVec2(1280.0f, 720.0f));
        ImGui::Begin("##vector_test", nullptr,
            ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_NoSavedSettings);
        return ImGui::GetWindowDrawList();
    }

    void end_window() {
        ImGui::End();
        ImGui::EndFrame();
    }
};

double emitted_triangle_area(
    const ImDrawList* dl,
    int vtx_start,
    int idx_start,
    bool opaque_only = true) {
    double total = 0.0;
    const int idx_end = dl->IdxBuffer.Size;
    // Find base vtx offset for the last command (single-batch helper for geometry tests).
    const unsigned int vtx_off = dl->CmdBuffer.Size > 0 ? dl->CmdBuffer.back().VtxOffset : 0u;
    for (int i = idx_start; i + 2 < idx_end; i += 3) {
        const int i0 = static_cast<int>(vtx_off + dl->IdxBuffer[i]);
        const int i1 = static_cast<int>(vtx_off + dl->IdxBuffer[i + 1]);
        const int i2 = static_cast<int>(vtx_off + dl->IdxBuffer[i + 2]);
        if (i0 < vtx_start || i1 < vtx_start || i2 < vtx_start)
            continue;
        const ImDrawVert& v0 = dl->VtxBuffer[i0];
        const ImDrawVert& v1 = dl->VtxBuffer[i1];
        const ImDrawVert& v2 = dl->VtxBuffer[i2];
        if (opaque_only) {
            if (((v0.col >> 24) & 0xFFu) == 0 ||
                ((v1.col >> 24) & 0xFFu) == 0 ||
                ((v2.col >> 24) & 0xFFu) == 0) {
                continue;
            }
        }
        const double ax = static_cast<double>(v1.pos.x) - v0.pos.x;
        const double ay = static_cast<double>(v1.pos.y) - v0.pos.y;
        const double bx = static_cast<double>(v2.pos.x) - v0.pos.x;
        const double by = static_cast<double>(v2.pos.y) - v0.pos.y;
        total += 0.5 * std::fabs(ax * by - ay * bx);
    }
    return total;
}

struct Bounds2D {
    float min_x = std::numeric_limits<float>::infinity();
    float min_y = std::numeric_limits<float>::infinity();
    float max_x = -std::numeric_limits<float>::infinity();
    float max_y = -std::numeric_limits<float>::infinity();
    int count = 0;
};

Bounds2D emitted_vertex_bounds(const ImDrawList* dl, int vtx_start) {
    Bounds2D b;
    for (int i = vtx_start; i < dl->VtxBuffer.Size; ++i) {
        const ImVec2 p = dl->VtxBuffer[i].pos;
        b.min_x = std::min(b.min_x, p.x);
        b.min_y = std::min(b.min_y, p.y);
        b.max_x = std::max(b.max_x, p.x);
        b.max_y = std::max(b.max_y, p.y);
        ++b.count;
    }
    return b;
}

}  // namespace

TEST_CASE("ui_vector: Affine2D stack, singular safety, depth overflow, and local_pointer mapping") {
    caliper_ui::VectorSurface surface;
    caliper_ui::VectorPointerScreen ptr;
    ptr.hovered = true;
    ptr.active = true;
    ptr.down = true;
    ptr.pressed = false;
    ptr.released = false;
    ptr.clicked = false;
    ptr.double_clicked = true;
    // Origin = (10, 20), translate(100, 50) -> screen origin = (110, 70)
    // rotate(pi/2): (x, y) -> (-y, x)
    // scale(2, 4): (lx, ly) -> (2*lx, 4*ly) -> rotated (-4*ly, 2*lx) -> screen (110 - 4*ly, 70 + 2*lx)
    // Choose local current = (5, 3) -> screen = (110 - 12, 70 + 10) = (98, 80)
    // Choose local prev    = (4, 1) -> screen = (110 - 4, 70 + 8) = (106, 78) -> screen_delta = (-8, 2)
    // Choose local press   = (1, 2) -> screen = (110 - 8, 70 + 2) = (102, 72)
    ptr.screen_pos = ImVec2(98.0f, 80.0f);
    ptr.screen_delta = ImVec2(-8.0f, 2.0f);
    ptr.screen_press_origin = ImVec2(102.0f, 72.0f);

    surface.begin(nullptr, ImVec2(0.0f, 0.0f), ImVec2(500.0f, 500.0f), ImVec2(10.0f, 20.0f), ptr);

    CHECK(surface.transform_depth() == 0);
    CHECK_FALSE(surface.pop_transform());
    CHECK(surface.has_error());
    surface.clear_error();

    REQUIRE(surface.push_transform());
    surface.translate(100.0f, 50.0f);
    surface.rotate(kHalfPi);
    surface.scale(2.0f, 4.0f);

    const ImVec2 sp = surface.to_screen(5.0f, 3.0f);
    CHECK(sp.x == doctest::Approx(98.0f).epsilon(1e-4f));
    CHECK(sp.y == doctest::Approx(80.0f).epsilon(1e-4f));

    const ImVec2 lp = surface.to_local(98.0f, 80.0f);
    CHECK(lp.x == doctest::Approx(5.0f).epsilon(1e-4f));
    CHECK(lp.y == doctest::Approx(3.0f).epsilon(1e-4f));

    const caliper_ui::VectorLocalPointer lptr = surface.local_pointer();
    CHECK(lptr.x == doctest::Approx(5.0f).epsilon(1e-4f));
    CHECK(lptr.y == doctest::Approx(3.0f).epsilon(1e-4f));
    CHECK(lptr.dx == doctest::Approx(1.0f).epsilon(1e-4f));
    CHECK(lptr.dy == doctest::Approx(2.0f).epsilon(1e-4f));
    CHECK(lptr.origin_x == doctest::Approx(1.0f).epsilon(1e-4f));
    CHECK(lptr.origin_y == doctest::Approx(2.0f).epsilon(1e-4f));
    CHECK(lptr.drag_x == doctest::Approx(4.0f).epsilon(1e-4f));
    CHECK(lptr.drag_y == doctest::Approx(1.0f).epsilon(1e-4f));
    CHECK(lptr.hovered);
    CHECK(lptr.active);
    CHECK(lptr.down);
    CHECK(lptr.dragging);
    CHECK_FALSE(lptr.pressed);
    CHECK_FALSE(lptr.released);
    CHECK(lptr.double_clicked);

    // Singular scale (0, 0) must never produce NaN/Inf.
    REQUIRE(surface.push_transform());
    surface.scale(0.0f, 0.0f);
    caliper_ui::Affine2D inv;
    CHECK_FALSE(surface.current_transform().invert(&inv));
    const ImVec2 singular_local = surface.to_local(98.0f, 80.0f);
    CHECK(singular_local.x == 0.0f);
    CHECK(singular_local.y == 0.0f);
    const caliper_ui::VectorLocalPointer singular_ptr = surface.local_pointer();
    CHECK(std::isfinite(singular_ptr.x));
    CHECK(std::isfinite(singular_ptr.y));
    CHECK(std::isfinite(singular_ptr.dx));
    CHECK(std::isfinite(singular_ptr.dy));
    REQUIRE(surface.pop_transform());

    // reset_transform restores root origin matrix while preserving stack depth.
    surface.reset_transform();
    CHECK(surface.transform_depth() == 1);
    const ImVec2 reset_sp = surface.to_screen(5.0f, 3.0f);
    CHECK(reset_sp.x == doctest::Approx(15.0f).epsilon(1e-4f));
    CHECK(reset_sp.y == doctest::Approx(23.0f).epsilon(1e-4f));
    REQUIRE(surface.pop_transform());
    CHECK(surface.transform_depth() == 0);

    // Push up to kVectorTransformDepthMax (64) succeeds; 65th fails cleanly.
    for (std::size_t i = 0; i < caliper_ui::vector_limits::kVectorTransformDepthMax; ++i) {
        REQUIRE(surface.push_transform());
    }
    CHECK(surface.transform_depth() == caliper_ui::vector_limits::kVectorTransformDepthMax);
    CHECK_FALSE(surface.push_transform());
    CHECK(surface.has_error());
    CHECK_FALSE(surface.last_error().empty());

    surface.finish();
}

TEST_CASE("ui_vector: concave star, L-shape, and multi-contour donut triangulation and hit-testing") {
    HeadlessVectorImGui env(true);

    // 5-point concave star centered at (100, 100), outer R = 50, inner r = 20.
    std::vector<ImVec2> star;
    constexpr float kOuterR = 50.0f;
    constexpr float kInnerR = 20.0f;
    for (int i = 0; i < 10; ++i) {
        const float r = (i % 2 == 0) ? kOuterR : kInnerR;
        const float a = -kHalfPi + static_cast<float>(i) * (kPi / 5.0f);
        star.emplace_back(100.0f + r * std::cos(a), 100.0f + r * std::sin(a));
    }
    // Exact star area = 5 * outer_r * inner_r * sin(pi / 5).
    const double expected_star_area = 5.0 * kOuterR * kInnerR * std::sin(static_cast<double>(kPi) / 5.0);

    {
        ImDrawList* dl = env.begin_window();
        caliper_ui::VectorSurface surface;
        caliper_ui::VectorPointerScreen ptr;
        ptr.screen_pos = ImVec2(100.0f, 100.0f);  // Center inside star.
        surface.begin(dl, ImVec2(0, 0), ImVec2(400, 400), ImVec2(0, 0), ptr);

        const int v0 = dl->VtxBuffer.Size;
        const int i0 = dl->IdxBuffer.Size;
        caliper_ui::FillOptions opts;
        opts.id = "star";
        opts.anti_aliased = false;
        CHECK(surface.polygon_filled(star, IM_COL32(255, 200, 80, 255), opts));
        const double area = emitted_triangle_area(dl, v0, i0);
        CHECK(area == doctest::Approx(expected_star_area).epsilon(1e-2));
        CHECK(surface.finish() == "star");
        env.end_window();
    }

    // Concave notch between top tip (-90 deg) and upper-right tip (-18 deg) at angle -54 deg, radius 35:
    // strictly outside the star despite being inside the convex hull!
    {
        caliper_ui::VectorSurface surface;
        caliper_ui::VectorPointerScreen ptr;
        const float notch_a = -kHalfPi + (kPi / 5.0f);
        ptr.screen_pos = ImVec2(100.0f + 35.0f * std::cos(notch_a), 100.0f + 35.0f * std::sin(notch_a));
        surface.begin(nullptr, ImVec2(0, 0), ImVec2(400, 400), ImVec2(0, 0), ptr);
        caliper_ui::FillOptions opts;
        opts.id = "star";
        CHECK_FALSE(surface.polygon_filled(star, IM_COL32(255, 200, 80, 255), opts));
        CHECK(surface.finish().empty());
    }

    // L-shape concave polygon: 100x100 minus 60x60 top-right cutout = area 6400.
    const std::vector<ImVec2> l_shape = {
        ImVec2(0.0f, 0.0f),
        ImVec2(40.0f, 0.0f),
        ImVec2(40.0f, 60.0f),
        ImVec2(100.0f, 60.0f),
        ImVec2(100.0f, 100.0f),
        ImVec2(0.0f, 100.0f),
    };
    {
        ImDrawList* dl = env.begin_window();
        caliper_ui::VectorSurface surface;
        caliper_ui::VectorPointerScreen ptr;
        ptr.screen_pos = ImVec2(70.0f, 30.0f);  // Inside cutout (outside L-shape).
        surface.begin(dl, ImVec2(0, 0), ImVec2(400, 400), ImVec2(0, 0), ptr);

        const int v0 = dl->VtxBuffer.Size;
        const int i0 = dl->IdxBuffer.Size;
        caliper_ui::FillOptions opts;
        opts.id = "l_shape";
        opts.anti_aliased = false;
        CHECK_FALSE(surface.polygon_filled(l_shape, IM_COL32(100, 200, 255, 255), opts));
        CHECK(emitted_triangle_area(dl, v0, i0) == doctest::Approx(6400.0).epsilon(1e-2));
        surface.finish();
        env.end_window();
    }

    // Multi-contour donut: outer square [0, 100]^2 (area 10000), inner square [30, 70]^2 (area 1600).
    // Expected ring area = 8400.
    auto build_donut = [](caliper_ui::VectorSurface& s, bool reverse_hole) {
        s.begin_path();
        // Outer CW in screen coords
        s.move_to(0.0f, 0.0f);
        s.line_to(100.0f, 0.0f);
        s.line_to(100.0f, 100.0f);
        s.line_to(0.0f, 100.0f);
        s.close_path();
        if (reverse_hole) {
            // Inner CCW in screen coords (opposite winding)
            s.move_to(30.0f, 30.0f);
            s.line_to(30.0f, 70.0f);
            s.line_to(70.0f, 70.0f);
            s.line_to(70.0f, 30.0f);
            s.close_path();
        } else {
            // Inner CW in screen coords (same winding)
            s.move_to(30.0f, 30.0f);
            s.line_to(70.0f, 30.0f);
            s.line_to(70.0f, 70.0f);
            s.line_to(30.0f, 70.0f);
            s.close_path();
        }
    };

    // Case A: EvenOdd with same-winding hole -> cuts out hole, area = 8400, hole misses, ring hits!
    {
        ImDrawList* dl = env.begin_window();
        caliper_ui::VectorSurface surface;
        caliper_ui::VectorPointerScreen ptr;
        ptr.screen_pos = ImVec2(50.0f, 50.0f);  // Center of hole.
        surface.begin(dl, ImVec2(0, 0), ImVec2(400, 400), ImVec2(0, 0), ptr);

        build_donut(surface, /*reverse_hole=*/false);
        const int v0 = dl->VtxBuffer.Size;
        const int i0 = dl->IdxBuffer.Size;
        caliper_ui::FillOptions opts;
        opts.rule = caliper_ui::FillRule::EvenOdd;
        opts.id = "donut_eo";
        opts.anti_aliased = false;
        CHECK_FALSE(surface.fill(IM_COL32(255, 128, 64, 255), opts));
        CHECK(emitted_triangle_area(dl, v0, i0) == doctest::Approx(8400.0).epsilon(1e-2));

        // Reuse the EXACT same path for stroke() without rebuilding!
        CHECK(surface.path_subpath_count() == 2);
        const std::size_t verts_before_stroke = surface.vertices_emitted();
        surface.stroke(IM_COL32(255, 255, 255, 255), 2.0f);
        CHECK(surface.vertices_emitted() > verts_before_stroke);
        surface.finish();
        env.end_window();
    }

    // Verify ring body hits under EvenOdd.
    {
        caliper_ui::VectorSurface surface;
        caliper_ui::VectorPointerScreen ptr;
        ptr.screen_pos = ImVec2(15.0f, 50.0f);  // Inside ring wall.
        surface.begin(nullptr, ImVec2(0, 0), ImVec2(400, 400), ImVec2(0, 0), ptr);
        build_donut(surface, /*reverse_hole=*/false);
        caliper_ui::FillOptions opts;
        opts.rule = caliper_ui::FillRule::EvenOdd;
        opts.id = "donut_eo";
        CHECK(surface.fill(IM_COL32(255, 128, 64, 255), opts));
        CHECK(surface.finish() == "donut_eo");
    }

    // Case B: NonZero with opposite-winding hole -> cuts out hole, area = 8400, hole misses!
    {
        ImDrawList* dl = env.begin_window();
        caliper_ui::VectorSurface surface;
        caliper_ui::VectorPointerScreen ptr;
        ptr.screen_pos = ImVec2(50.0f, 50.0f);  // Center of hole.
        surface.begin(dl, ImVec2(0, 0), ImVec2(400, 400), ImVec2(0, 0), ptr);

        build_donut(surface, /*reverse_hole=*/true);
        const int v0 = dl->VtxBuffer.Size;
        const int i0 = dl->IdxBuffer.Size;
        caliper_ui::FillOptions opts;
        opts.rule = caliper_ui::FillRule::NonZero;
        opts.id = "donut_nz";
        opts.anti_aliased = false;
        CHECK_FALSE(surface.fill(IM_COL32(64, 255, 128, 255), opts));
        CHECK(emitted_triangle_area(dl, v0, i0) == doctest::Approx(8400.0).epsilon(1e-2));
        surface.finish();
        env.end_window();
    }

    // Case C: NonZero with same-winding inner contour -> solid 10000 area, center HITS!
    {
        ImDrawList* dl = env.begin_window();
        caliper_ui::VectorSurface surface;
        caliper_ui::VectorPointerScreen ptr;
        ptr.screen_pos = ImVec2(50.0f, 50.0f);
        surface.begin(dl, ImVec2(0, 0), ImVec2(400, 400), ImVec2(0, 0), ptr);

        build_donut(surface, /*reverse_hole=*/false);
        const int v0 = dl->VtxBuffer.Size;
        const int i0 = dl->IdxBuffer.Size;
        caliper_ui::FillOptions opts;
        opts.rule = caliper_ui::FillRule::NonZero;
        opts.id = "solid_nz";
        opts.anti_aliased = false;
        CHECK(surface.fill(IM_COL32(64, 255, 128, 255), opts));
        CHECK(emitted_triangle_area(dl, v0, i0) == doctest::Approx(10000.0).epsilon(1e-2));
        surface.finish();
        env.end_window();
    }

    // Case D: Two side-by-side holes inside one outer square + bullseye nested island.
    {
        ImDrawList* dl = env.begin_window();
        caliper_ui::VectorSurface surface;
        caliper_ui::VectorPointerScreen ptr;
        ptr.screen_pos = ImVec2(25.0f, 50.0f);  // Inside left hole -> miss!
        surface.begin(dl, ImVec2(0, 0), ImVec2(400, 400), ImVec2(0, 0), ptr);

        surface.begin_path();
        // Outer [0, 100]^2 (area 10000)
        surface.move_to(0.0f, 0.0f);
        surface.line_to(100.0f, 0.0f);
        surface.line_to(100.0f, 100.0f);
        surface.line_to(0.0f, 100.0f);
        surface.close_path();
        // Left hole [10, 40] x [20, 80] (area 1800)
        surface.move_to(10.0f, 20.0f);
        surface.line_to(40.0f, 20.0f);
        surface.line_to(40.0f, 80.0f);
        surface.line_to(10.0f, 80.0f);
        surface.close_path();
        // Right hole [60, 90] x [20, 80] (area 1800)
        surface.move_to(60.0f, 20.0f);
        surface.line_to(90.0f, 20.0f);
        surface.line_to(90.0f, 80.0f);
        surface.line_to(60.0f, 80.0f);
        surface.close_path();

        const int v0 = dl->VtxBuffer.Size;
        const int i0 = dl->IdxBuffer.Size;
        caliper_ui::FillOptions opts;
        opts.rule = caliper_ui::FillRule::EvenOdd;
        opts.id = "two_holes";
        opts.anti_aliased = false;
        CHECK_FALSE(surface.fill(IM_COL32(255, 255, 255, 255), opts));
        CHECK(emitted_triangle_area(dl, v0, i0) == doctest::Approx(6400.0).epsilon(1e-2));
        surface.finish();
        env.end_window();
    }

    // Bullseye: outer [0, 100]^2 (10000), hole [20, 80]^2 (-3600), inner island [35, 65]^2 (+900) = 7300.
    {
        ImDrawList* dl = env.begin_window();
        caliper_ui::VectorSurface surface;
        caliper_ui::VectorPointerScreen ptr;
        ptr.screen_pos = ImVec2(50.0f, 50.0f);  // Inside inner island -> hit!
        surface.begin(dl, ImVec2(0, 0), ImVec2(400, 400), ImVec2(0, 0), ptr);

        surface.begin_path();
        surface.move_to(0.0f, 0.0f);
        surface.line_to(100.0f, 0.0f);
        surface.line_to(100.0f, 100.0f);
        surface.line_to(0.0f, 100.0f);
        surface.close_path();
        surface.move_to(20.0f, 20.0f);
        surface.line_to(20.0f, 80.0f);
        surface.line_to(80.0f, 80.0f);
        surface.line_to(80.0f, 20.0f);
        surface.close_path();
        surface.move_to(35.0f, 35.0f);
        surface.line_to(65.0f, 35.0f);
        surface.line_to(65.0f, 65.0f);
        surface.line_to(35.0f, 65.0f);
        surface.close_path();

        const int v0 = dl->VtxBuffer.Size;
        const int i0 = dl->IdxBuffer.Size;
        caliper_ui::FillOptions opts;
        opts.rule = caliper_ui::FillRule::NonZero;
        opts.id = "bullseye";
        opts.anti_aliased = false;
        CHECK(surface.fill(IM_COL32(255, 255, 255, 255), opts));
        CHECK(emitted_triangle_area(dl, v0, i0) == doctest::Approx(7300.0).epsilon(1e-2));
        surface.finish();
        env.end_window();
    }
}

TEST_CASE("ui_vector: quadratic and cubic Bezier flatness, curved hit-testing, and non-uniform scaled arcs") {
    HeadlessVectorImGui env(true);

    // Quadratic arch: (0, 200) -> control (100, 0) -> (200, 200).
    // Exact apex at t = 0.5 is (100, 100).
    {
        caliper_ui::VectorSurface surface;
        caliper_ui::VectorPointerScreen ptr;
        ptr.screen_pos = ImVec2(100.0f, 100.0f);  // Directly on curve apex.
        surface.begin(nullptr, ImVec2(0, 0), ImVec2(400, 400), ImVec2(0, 0), ptr);
        surface.begin_path();
        REQUIRE(surface.move_to(0.0f, 200.0f));
        REQUIRE(surface.quad_to(100.0f, 0.0f, 200.0f, 200.0f));
        CHECK(surface.path_point_count() >= 16);

        caliper_ui::StrokeOptions s_opts;
        s_opts.id = "quad_arch";
        CHECK(surface.stroke(IM_COL32(255, 255, 255, 255), 4.0f, s_opts));
        CHECK(surface.finish() == "quad_arch");
    }
    {
        caliper_ui::VectorSurface surface;
        caliper_ui::VectorPointerScreen ptr;
        ptr.screen_pos = ImVec2(100.0f, 160.0f);  // Empty interior under the arch.
        surface.begin(nullptr, ImVec2(0, 0), ImVec2(400, 400), ImVec2(0, 0), ptr);
        caliper_ui::StrokeOptions s_opts;
        s_opts.id = "quad_arch";
        CHECK_FALSE(surface.bezier_quad(
            0.0f, 200.0f, 100.0f, 0.0f, 200.0f, 200.0f,
            IM_COL32(255, 255, 255, 255), 4.0f, s_opts));
        CHECK(surface.finish().empty());
    }

    // Cubic arch: (0, 200), c1=(0, 0), c2=(200, 0), p3=(200, 200).
    // Exact apex at t = 0.5 is (100, 50). Verify flatness <= 0.35 px and hit on apex vs miss inside.
    {
        ImDrawList* dl = env.begin_window();
        caliper_ui::VectorSurface surface;
        caliper_ui::VectorPointerScreen ptr;
        ptr.screen_pos = ImVec2(100.0f, 50.0f);  // On cubic apex.
        surface.begin(dl, ImVec2(0, 0), ImVec2(400, 400), ImVec2(0, 0), ptr);

        const int v0 = dl->VtxBuffer.Size;
        caliper_ui::StrokeOptions s_opts;
        s_opts.id = "cubic_arch";
        s_opts.anti_aliased = false;
        CHECK(surface.bezier_cubic(
            0.0f, 200.0f, 0.0f, 0.0f, 200.0f, 0.0f, 200.0f, 200.0f,
            IM_COL32(255, 255, 255, 255), 2.0f, s_opts));

        const Bounds2D b = emitted_vertex_bounds(dl, v0);
        // Top of 2 px stroke at y=50 should be within [48.65, 49.35] (half_w=1, flatness<=0.35).
        CHECK(b.min_y >= 48.5f);
        CHECK(b.min_y <= 49.4f);
        CHECK(surface.finish() == "cubic_arch");
        env.end_window();
    }
    {
        caliper_ui::VectorSurface surface;
        caliper_ui::VectorPointerScreen ptr;
        ptr.screen_pos = ImVec2(100.0f, 150.0f);  // Inside the cubic arch.
        surface.begin(nullptr, ImVec2(0, 0), ImVec2(400, 400), ImVec2(0, 0), ptr);
        caliper_ui::StrokeOptions s_opts;
        s_opts.id = "cubic_arch";
        CHECK_FALSE(surface.bezier_cubic(
            0.0f, 200.0f, 0.0f, 0.0f, 200.0f, 0.0f, 200.0f, 200.0f,
            IM_COL32(255, 255, 255, 255), 4.0f, s_opts));
        CHECK(surface.finish().empty());
    }

    // Non-uniform scale(2, 1) with arc_to must produce a true transformed ellipse (rx = 100, ry = 50).
    {
        ImDrawList* dl = env.begin_window();
        caliper_ui::VectorSurface surface;
        caliper_ui::VectorPointerScreen ptr;
        surface.begin(dl, ImVec2(0, 0), ImVec2(500, 500), ImVec2(0, 0), ptr);
        surface.translate(200.0f, 200.0f);
        surface.scale(2.0f, 1.0f);
        surface.begin_path();
        REQUIRE(surface.arc_to(0.0f, 0.0f, 50.0f, 0.0f, 2.0f * kPi, false));
        surface.close_path();

        const int v0 = dl->VtxBuffer.Size;
        caliper_ui::FillOptions f_opts;
        f_opts.anti_aliased = false;
        surface.fill(IM_COL32(80, 180, 255, 255), f_opts);
        const Bounds2D b = emitted_vertex_bounds(dl, v0);
        CHECK(b.min_x == doctest::Approx(100.0f).epsilon(0.5f));
        CHECK(b.max_x == doctest::Approx(300.0f).epsilon(0.5f));
        CHECK(b.min_y == doctest::Approx(150.0f).epsilon(0.5f));
        CHECK(b.max_y == doctest::Approx(250.0f).epsilon(0.5f));
        surface.finish();
        env.end_window();
    }
}

TEST_CASE("ui_vector: stroke joins (Miter, acute fallback to Bevel, Round) and caps (Butt, Square, Round)") {
    HeadlessVectorImGui env(true);

    // 1. Caps on horizontal segment (20, 50) -> (80, 50), width = 10 (half_w = 5), AA off for exact bounds.
    auto check_cap = [&](caliper_ui::LineCap cap, float exp_min_x, float exp_max_x,
                         ImVec2 probe, bool exp_hit) {
        ImDrawList* dl = env.begin_window();
        caliper_ui::VectorSurface surface;
        caliper_ui::VectorPointerScreen ptr;
        ptr.screen_pos = probe;
        surface.begin(dl, ImVec2(0, 0), ImVec2(200, 200), ImVec2(0, 0), ptr);

        const int v0 = dl->VtxBuffer.Size;
        caliper_ui::StrokeOptions opts;
        opts.cap = cap;
        opts.anti_aliased = false;
        opts.id = "seg";
        const bool hit = surface.line(20.0f, 50.0f, 80.0f, 50.0f, IM_COL32(255, 255, 255, 255), 10.0f, opts);
        const Bounds2D b = emitted_vertex_bounds(dl, v0);
        CHECK(b.min_x == doctest::Approx(exp_min_x).epsilon(0.1f));
        CHECK(b.max_x == doctest::Approx(exp_max_x).epsilon(0.1f));
        CHECK(b.min_y == doctest::Approx(45.0f).epsilon(0.1f));
        CHECK(b.max_y == doctest::Approx(55.0f).epsilon(0.1f));
        CHECK(hit == exp_hit);
        surface.finish();
        env.end_window();
    };

    // Butt stops flush at [20, 80]: (83, 50) misses.
    check_cap(caliper_ui::LineCap::Butt, 20.0f, 80.0f, ImVec2(83.0f, 50.0f), false);
    // Square extends half_w = 5 to [15, 85]: corner (84, 54) hits!
    check_cap(caliper_ui::LineCap::Square, 15.0f, 85.0f, ImVec2(84.0f, 54.0f), true);
    // Round extends half_w = 5 to [15, 85]: centerline (84, 50) hits, corner (84, 54) (dist=5.66 > 5) misses!
    check_cap(caliper_ui::LineCap::Round, 15.0f, 85.0f, ImVec2(84.0f, 50.0f), true);
    check_cap(caliper_ui::LineCap::Round, 15.0f, 85.0f, ImVec2(84.0f, 54.0f), false);

    // 2. 90-degree bend (20, 50) -> (100, 50) -> (100, 130), width = 10 (half_w = 5):
    // Outer corner at (100, 50): Miter extends to (105, 45); Round/Bevel stay <= radius 5 from (100, 50).
    const std::vector<ImVec2> corner90 = {
        ImVec2(20.0f, 50.0f),
        ImVec2(100.0f, 50.0f),
        ImVec2(100.0f, 130.0f),
    };
    {
        // Miter hits outer miter corner (104.2, 45.8) (dist from (100,50) = 5.94 > 5).
        ImDrawList* dl = env.begin_window();
        caliper_ui::VectorSurface surface;
        caliper_ui::VectorPointerScreen ptr;
        ptr.screen_pos = ImVec2(104.2f, 45.8f);
        surface.begin(dl, ImVec2(0, 0), ImVec2(300, 300), ImVec2(0, 0), ptr);
        const int v0 = dl->VtxBuffer.Size;
        caliper_ui::StrokeOptions opts;
        opts.join = caliper_ui::LineJoin::Miter;
        opts.anti_aliased = false;
        opts.id = "miter90";
        CHECK(surface.polyline_stroked(corner90, false, IM_COL32(255, 255, 255, 255), 10.0f, opts));
        const Bounds2D b = emitted_vertex_bounds(dl, v0);
        CHECK(b.max_x == doctest::Approx(105.0f).epsilon(0.1f));
        CHECK(b.min_y == doctest::Approx(45.0f).epsilon(0.1f));
        surface.finish();
        env.end_window();
    }
    {
        // Round join misses (104.2, 45.8) (dist 5.94 > 5) but hits (103.0, 47.0) (dist 4.24 <= 5).
        caliper_ui::VectorSurface surface;
        caliper_ui::VectorPointerScreen ptr;
        ptr.screen_pos = ImVec2(104.2f, 45.8f);
        surface.begin(nullptr, ImVec2(0, 0), ImVec2(300, 300), ImVec2(0, 0), ptr);
        caliper_ui::StrokeOptions opts;
        opts.join = caliper_ui::LineJoin::Round;
        opts.id = "round90";
        CHECK_FALSE(surface.polyline_stroked(corner90, false, IM_COL32(255, 255, 255, 255), 10.0f, opts));
        surface.finish();

        ptr.screen_pos = ImVec2(103.0f, 47.0f);
        surface.begin(nullptr, ImVec2(0, 0), ImVec2(300, 300), ImVec2(0, 0), ptr);
        CHECK(surface.polyline_stroked(corner90, false, IM_COL32(255, 255, 255, 255), 10.0f, opts));
        surface.finish();
    }
    {
        // Bevel join cuts off the diagonal (100,45)-(105,50): (103.0, 47.0) lies outside bevel!
        caliper_ui::VectorSurface surface;
        caliper_ui::VectorPointerScreen ptr;
        ptr.screen_pos = ImVec2(103.0f, 47.0f);
        surface.begin(nullptr, ImVec2(0, 0), ImVec2(300, 300), ImVec2(0, 0), ptr);
        caliper_ui::StrokeOptions opts;
        opts.join = caliper_ui::LineJoin::Bevel;
        opts.id = "bevel90";
        CHECK_FALSE(surface.polyline_stroked(corner90, false, IM_COL32(255, 255, 255, 255), 10.0f, opts));
        surface.finish();
    }

    // 3. Acute spike fallback: 10-degree hairpin bend -> miter_ratio ≈ 11.47 > miter_limit (4.0) -> falls back to Bevel!
    {
        ImDrawList* dl = env.begin_window();
        caliper_ui::VectorSurface surface;
        caliper_ui::VectorPointerScreen ptr;
        surface.begin(dl, ImVec2(0, 0), ImVec2(400, 400), ImVec2(0, 0), ptr);
        const std::vector<ImVec2> acute = {
            ImVec2(20.0f, 100.0f),
            ImVec2(200.0f, 100.0f),
            ImVec2(20.0f, 130.0f),
        };
        const int v0 = dl->VtxBuffer.Size;
        caliper_ui::StrokeOptions opts;
        opts.join = caliper_ui::LineJoin::Miter;
        opts.miter_limit = 4.0f;
        opts.anti_aliased = false;
        surface.polyline_stroked(acute, false, IM_COL32(255, 255, 255, 255), 10.0f, opts);
        const Bounds2D b = emitted_vertex_bounds(dl, v0);
        // Without fallback, miter spike would exceed x = 250; bevel fallback keeps max_x <= 206!
        CHECK(b.max_x <= 206.0f);
        surface.finish();
        env.end_window();
    }

    // 4. Sub-pixel stroke (width = 0.25) scales alpha proportionally and clamps geometry width to 1.0 px.
    {
        ImDrawList* dl = env.begin_window();
        caliper_ui::VectorSurface surface;
        caliper_ui::VectorPointerScreen ptr;
        surface.begin(dl, ImVec2(0, 0), ImVec2(200, 200), ImVec2(0, 0), ptr);
        const int v0 = dl->VtxBuffer.Size;
        caliper_ui::StrokeOptions opts;
        opts.anti_aliased = false;
        surface.line(20.0f, 50.0f, 80.0f, 50.0f, IM_COL32(255, 255, 255, 255), 0.25f, opts);
        const Bounds2D b = emitted_vertex_bounds(dl, v0);
        CHECK((b.max_y - b.min_y) == doctest::Approx(1.0f).epsilon(0.05f));
        REQUIRE(dl->VtxBuffer.Size > v0);
        const unsigned int alpha = (dl->VtxBuffer[v0].col >> 24) & 0xFFu;
        CHECK(alpha >= 60u);
        CHECK(alpha <= 68u);
        surface.finish();
        env.end_window();
    }
}

TEST_CASE("ui_vector: high-primitive scaling (>250k vertices) with 16-bit ImDrawIdx VtxOffset splitting and 65537 cap") {
    static_assert(sizeof(ImDrawIdx) == 2, "ImDrawIdx must remain 16-bit for ABI compatibility");

    HeadlessVectorImGui env(true);
    ImDrawList* dl = env.begin_window();
    REQUIRE((dl->Flags & ImDrawListFlags_AllowVtxOffset) != 0);

    caliper_ui::VectorSurface surface;
    caliper_ui::VectorPointerScreen ptr;
    surface.begin(dl, ImVec2(0, 0), ImVec2(1280, 720), ImVec2(0, 0), ptr);

    const int base_vtx = dl->VtxBuffer.Size;

    // Emit 32,768 anti-aliased rectangles (~12+ vertices each -> > 390,000 vertices).
    caliper_ui::FillOptions opts;
    opts.anti_aliased = true;
    for (int i = 0; i < 32768; ++i) {
        const float x = static_cast<float>((i % 256) * 4);
        const float y = static_cast<float>((i / 256) * 4);
        surface.rect_filled(x, y, 3.0f, 3.0f, IM_COL32(180, 200, 255, 255), opts);
    }
    CHECK_FALSE(surface.has_error());
    CHECK(surface.primitives_emitted() == 32768);
    CHECK(surface.vertices_emitted() > 250000);
    CHECK((dl->VtxBuffer.Size - base_vtx) > 250000);

    // Verify CmdBuffer split VtxOffset across multiple commands with zero 16-bit wraparound.
    std::vector<unsigned int> distinct_vtx_offsets;
    for (int c = 0; c < dl->CmdBuffer.Size; ++c) {
        const ImDrawCmd& cmd = dl->CmdBuffer[c];
        if (cmd.ElemCount == 0)
            continue;
        if (distinct_vtx_offsets.empty() || distinct_vtx_offsets.back() != cmd.VtxOffset)
            distinct_vtx_offsets.push_back(cmd.VtxOffset);

        REQUIRE(cmd.VtxOffset < static_cast<unsigned int>(dl->VtxBuffer.Size));
        const unsigned int max_valid_local =
            static_cast<unsigned int>(dl->VtxBuffer.Size) - cmd.VtxOffset;
        REQUIRE(cmd.IdxOffset + cmd.ElemCount <= static_cast<unsigned int>(dl->IdxBuffer.Size));

        unsigned int cmd_max_idx = 0;
        for (unsigned int k = 0; k < cmd.ElemCount; ++k) {
            const unsigned int idx = dl->IdxBuffer[static_cast<int>(cmd.IdxOffset + k)];
            CHECK(idx < max_valid_local);
            if (idx > cmd_max_idx)
                cmd_max_idx = idx;
        }
        CHECK(cmd_max_idx < 65536u);
    }
    CHECK(distinct_vtx_offsets.size() >= 4);
    for (std::size_t i = 1; i < distinct_vtx_offsets.size(); ++i)
        CHECK(distinct_vtx_offsets[i] > distinct_vtx_offsets[i - 1]);

    // Continue to exact cap kVectorPrimitivesMax (65,536).
    opts.anti_aliased = false;
    for (std::size_t i = 32768; i < caliper_ui::vector_limits::kVectorPrimitivesMax; ++i) {
        surface.rect_filled(1.0f, 1.0f, 2.0f, 2.0f, IM_COL32(255, 255, 255, 255), opts);
    }
    CHECK_FALSE(surface.has_error());
    CHECK(surface.primitives_emitted() == caliper_ui::vector_limits::kVectorPrimitivesMax);

    // 65,537th primitive must fail cleanly without emitting vertices or incrementing counts.
    const std::size_t verts_at_cap = surface.vertices_emitted();
    const std::size_t tris_at_cap = surface.triangles_emitted();
    const int dl_vtx_at_cap = dl->VtxBuffer.Size;
    CHECK_FALSE(surface.rect_filled(1.0f, 1.0f, 2.0f, 2.0f, IM_COL32(255, 0, 0, 255), opts));
    CHECK(surface.has_error());
    CHECK_FALSE(surface.last_error().empty());
    CHECK(surface.primitives_emitted() == caliper_ui::vector_limits::kVectorPrimitivesMax);
    CHECK(surface.vertices_emitted() == verts_at_cap);
    CHECK(surface.triangles_emitted() == tris_at_cap);
    CHECK(dl->VtxBuffer.Size == dl_vtx_at_cap);

    surface.finish();
    env.end_window();
}

TEST_CASE("ui_vector: transformed and centered text bounds, multi-line layout, and rotated hit-testing") {
    HeadlessVectorImGui env(true);

    // Measure single-line and multi-line text.
    ImVec2 single_size(0.0f, 0.0f);
    ImVec2 multi_size(0.0f, 0.0f);
    {
        ImDrawList* dl = env.begin_window();
        caliper_ui::VectorSurface surface;
        caliper_ui::VectorPointerScreen ptr;
        surface.begin(dl, ImVec2(0, 0), ImVec2(600, 400), ImVec2(0, 0), ptr);

        caliper_ui::TextOptions topts;
        topts.font_size = 20.0f;
        single_size = surface.measure_text("VECTOR LABEL", topts);
        multi_size = surface.measure_text("LINE 1\nVECTOR LABEL", topts);
        CHECK(single_size.x > 60.0f);
        CHECK(single_size.y == doctest::Approx(20.0f).epsilon(0.1f));
        CHECK(multi_size.x == doctest::Approx(single_size.x).epsilon(0.1f));
        CHECK(multi_size.y == doctest::Approx(40.0f).epsilon(0.1f));

        // Draw centered at (250, 200) rotated 45 degrees.
        surface.translate(250.0f, 200.0f);
        surface.rotate(kQuarterPi);
        const int v0 = dl->VtxBuffer.Size;
        topts.align_x = 0.5f;
        topts.align_y = 0.5f;
        topts.id = "rot_label";
        surface.draw_text(0.0f, 0.0f, "VECTOR LABEL", IM_COL32(255, 255, 255, 255), topts);

        const Bounds2D b = emitted_vertex_bounds(dl, v0);
        REQUIRE(b.count >= 4 * 11);  // At least 11 visible glyphs in "VECTOR LABEL".
        const float cx = 0.5f * (b.min_x + b.max_x);
        const float cy = 0.5f * (b.min_y + b.max_y);
        CHECK(cx == doctest::Approx(250.0f).epsilon(3.0f));
        CHECK(cy == doctest::Approx(200.0f).epsilon(3.0f));
        // For 45-degree rotation of a wide label, horizontal and vertical spans are nearly equal (~ (w+h)/sqrt(2)).
        const float span_x = b.max_x - b.min_x;
        const float span_y = b.max_y - b.min_y;
        CHECK(span_x > single_size.x * 0.6f);
        CHECK(span_y > single_size.x * 0.6f);

        surface.finish();
        env.end_window();
    }

    // Rotated bounding-box hit-testing:
    // Point along rotated +X axis (local (0.35 * w, 0)) -> screen (250 + d, 200 + d) HITS!
    // Point perpendicular at (local (0, -0.35 * w)) -> screen (250 + d, 200 - d) MISSES (outside height h=20)!
    const float offset_along = 0.35f * single_size.x;
    const float diag = offset_along * std::cos(kQuarterPi);
    {
        ImDrawList* dl = env.begin_window();
        caliper_ui::VectorSurface surface;
        caliper_ui::VectorPointerScreen ptr;
        ptr.screen_pos = ImVec2(250.0f + diag, 200.0f + diag);
        surface.begin(dl, ImVec2(0, 0), ImVec2(600, 400), ImVec2(0, 0), ptr);
        surface.translate(250.0f, 200.0f);
        surface.rotate(kQuarterPi);
        caliper_ui::TextOptions topts;
        topts.font_size = 20.0f;
        topts.align_x = 0.5f;
        topts.align_y = 0.5f;
        topts.id = "rot_label";
        CHECK(surface.draw_text(0.0f, 0.0f, "VECTOR LABEL", IM_COL32(255, 255, 255, 255), topts));
        CHECK(surface.finish() == "rot_label");
        env.end_window();
    }
    {
        ImDrawList* dl = env.begin_window();
        caliper_ui::VectorSurface surface;
        caliper_ui::VectorPointerScreen ptr;
        ptr.screen_pos = ImVec2(250.0f + diag, 200.0f - diag);
        surface.begin(dl, ImVec2(0, 0), ImVec2(600, 400), ImVec2(0, 0), ptr);
        surface.translate(250.0f, 200.0f);
        surface.rotate(kQuarterPi);
        caliper_ui::TextOptions topts;
        topts.font_size = 20.0f;
        topts.align_x = 0.5f;
        topts.align_y = 0.5f;
        topts.id = "rot_label";
        CHECK_FALSE(surface.draw_text(0.0f, 0.0f, "VECTOR LABEL", IM_COL32(255, 255, 255, 255), topts));
        CHECK(surface.finish().empty());
        env.end_window();
    }
}

TEST_CASE("ui_vector: painter's-order overlapping hit-testing, clip exclusion, and idempotent unwind()") {
    HeadlessVectorImGui env(true);

    // 1. Overlapping rects: "top" drawn after "bottom" wins at overlap point (60, 60).
    {
        caliper_ui::VectorSurface surface;
        caliper_ui::VectorPointerScreen ptr;
        ptr.screen_pos = ImVec2(60.0f, 60.0f);
        surface.begin(nullptr, ImVec2(0, 0), ImVec2(200, 200), ImVec2(0, 0), ptr);

        caliper_ui::FillOptions bottom_opts;
        bottom_opts.id = "bottom";
        CHECK(surface.rect_filled(10.0f, 10.0f, 80.0f, 80.0f, IM_COL32(255, 0, 0, 255), bottom_opts));
        CHECK(surface.live_hit_id() == "bottom");

        caliper_ui::FillOptions top_opts;
        top_opts.id = "top";
        CHECK(surface.rect_filled(40.0f, 40.0f, 80.0f, 80.0f, IM_COL32(0, 255, 0, 255), top_opts));
        CHECK(surface.live_hit_id() == "top");
        CHECK(surface.finish() == "top");
    }

    // 2. Pointer outside clip_rect does NOT hit a shape drawn at the pointer's coordinates.
    {
        caliper_ui::VectorSurface surface;
        caliper_ui::VectorPointerScreen ptr;
        ptr.screen_pos = ImVec2(150.0f, 150.0f);  // Outside [0, 100]^2 clip rect!
        surface.begin(nullptr, ImVec2(0, 0), ImVec2(100, 100), ImVec2(0, 0), ptr);
        CHECK_FALSE(surface.pointer_inside_clip());

        caliper_ui::FillOptions opts;
        opts.id = "clipped_out";
        CHECK_FALSE(surface.rect_filled(120.0f, 120.0f, 60.0f, 60.0f, IM_COL32(255, 255, 0, 255), opts));
        CHECK(surface.finish().empty());
    }

    // 3. unwind() safely restores ImDrawList clip stack, clears nested transforms/paths, and is idempotent.
    {
        ImDrawList* dl = env.begin_window();
        const int clip_depth_before = dl->_ClipRectStack.Size;

        caliper_ui::VectorSurface surface;
        caliper_ui::VectorPointerScreen ptr;
        surface.begin(dl, ImVec2(10, 10), ImVec2(300, 200), ImVec2(10, 10), ptr);
        CHECK(dl->_ClipRectStack.Size == clip_depth_before + 1);
        REQUIRE(surface.push_transform());
        surface.translate(25.0f, 25.0f);
        REQUIRE(surface.push_transform());
        surface.begin_path();
        surface.move_to(0.0f, 0.0f);
        surface.line_to(10.0f, 10.0f);

        // Simulate mid-frame fault recovery via unwind() called twice.
        surface.unwind();
        CHECK_FALSE(surface.active());
        CHECK(dl->_ClipRectStack.Size == clip_depth_before);
        CHECK(surface.transform_depth() == 0);
        CHECK(surface.path_subpath_count() == 0);

        surface.unwind();
        CHECK(dl->_ClipRectStack.Size == clip_depth_before);
        env.end_window();
    }

    // 4. Convenience shapes (rounded_rect, circle, ellipse), hit_padding, screen_space_width, and path limits.
    {
        ImDrawList* dl = env.begin_window();
        caliper_ui::VectorSurface surface;
        caliper_ui::VectorPointerScreen ptr;
        ptr.screen_pos = ImVec2(102.5f, 50.0f);  // 2.5 px right of [0, 100] rect.
        surface.begin(dl, ImVec2(0, 0), ImVec2(400, 400), ImVec2(0, 0), ptr);

        caliper_ui::FillOptions fopts;
        fopts.id = "rrect";
        fopts.hit_padding = 0.0f;
        CHECK_FALSE(surface.rounded_rect_filled(0.0f, 0.0f, 100.0f, 100.0f, 12.0f, IM_COL32(255, 255, 255, 255), fopts));
        fopts.hit_padding = 4.0f;
        CHECK(surface.rounded_rect_filled(0.0f, 0.0f, 100.0f, 100.0f, 12.0f, IM_COL32(255, 255, 255, 255), fopts));

        // Verify screen_space_width vs scaled stroke width under scale(4, 4).
        surface.push_transform();
        surface.scale(4.0f, 4.0f);
        const int v_scaled = dl->VtxBuffer.Size;
        caliper_ui::StrokeOptions sopts;
        sopts.anti_aliased = false;
        sopts.screen_space_width = false;
        surface.line(10.0f, 20.0f, 30.0f, 20.0f, IM_COL32(255, 255, 255, 255), 2.0f, sopts);
        const Bounds2D b_scaled = emitted_vertex_bounds(dl, v_scaled);
        CHECK((b_scaled.max_y - b_scaled.min_y) == doctest::Approx(8.0f).epsilon(0.1f));

        const int v_screen = dl->VtxBuffer.Size;
        sopts.screen_space_width = true;
        surface.line(10.0f, 40.0f, 30.0f, 40.0f, IM_COL32(255, 255, 255, 255), 2.0f, sopts);
        const Bounds2D b_screen = emitted_vertex_bounds(dl, v_screen);
        CHECK((b_screen.max_y - b_screen.min_y) == doctest::Approx(2.0f).epsilon(0.1f));
        surface.pop_transform();

        // Exercise circle, ellipse, and rounded_rect_stroked.
        surface.circle_filled(200.0f, 200.0f, 25.0f, IM_COL32(200, 120, 255, 255));
        surface.circle_stroked(200.0f, 200.0f, 25.0f, IM_COL32(255, 255, 255, 255), 2.0f);
        surface.ellipse_filled(300.0f, 200.0f, 30.0f, 15.0f, IM_COL32(120, 255, 200, 255));
        surface.ellipse_stroked(300.0f, 200.0f, 30.0f, 15.0f, IM_COL32(255, 255, 255, 255), 2.0f);
        surface.rounded_rect_stroked(10.0f, 10.0f, 60.0f, 40.0f, 8.0f, IM_COL32(255, 255, 255, 255), 2.0f);

        // Verify subpath cap (256) and path point cap (16384) fail cleanly.
        surface.begin_path();
        for (std::size_t i = 0; i < caliper_ui::vector_limits::kVectorSubpathsMax; ++i)
            REQUIRE(surface.move_to(static_cast<float>(i), 0.0f));
        CHECK_FALSE(surface.move_to(999.0f, 0.0f));
        CHECK(surface.has_error());
        surface.clear_error();

        surface.begin_path();
        REQUIRE(surface.move_to(0.0f, 0.0f));
        for (std::size_t i = 1; i < caliper_ui::vector_limits::kVectorPathPointsMax; ++i)
            REQUIRE(surface.line_to(static_cast<float>(i), 1.0f));
        CHECK_FALSE(surface.line_to(99999.0f, 1.0f));
        CHECK(surface.has_error());

        surface.finish();
        env.end_window();
    }
}
