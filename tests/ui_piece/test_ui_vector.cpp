#include <doctest/doctest.h>

#include "ui_piece/ui_vector.h"

#include <imgui.h>
#include <imgui_internal.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#define CHECK_NEAR(actual, expected, abs_tol) \
    CHECK(std::fabs(static_cast<double>(actual) - static_cast<double>(expected)) <= static_cast<double>(abs_tol))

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

bool all_emitted_vertices_finite(const ImDrawList* dl, int vtx_start) {
    for (int i = vtx_start; i < dl->VtxBuffer.Size; ++i) {
        const ImVec2 p = dl->VtxBuffer[i].pos;
        if (!std::isfinite(p.x) || !std::isfinite(p.y))
            return false;
    }
    return true;
}

bool any_emitted_triangle_contains(
    const ImDrawList* dl,
    int vtx_start,
    int idx_start,
    ImVec2 probe) {
    const int idx_end = dl->IdxBuffer.Size;
    const unsigned int vtx_off = dl->CmdBuffer.Size > 0 ? dl->CmdBuffer.back().VtxOffset : 0u;
    auto cross = [](ImVec2 a, ImVec2 b, ImVec2 c) -> double {
        return (static_cast<double>(b.x) - a.x) * (static_cast<double>(c.y) - a.y) -
               (static_cast<double>(b.y) - a.y) * (static_cast<double>(c.x) - a.x);
    };
    for (int i = idx_start; i + 2 < idx_end; i += 3) {
        const int i0 = static_cast<int>(vtx_off + dl->IdxBuffer[i]);
        const int i1 = static_cast<int>(vtx_off + dl->IdxBuffer[i + 1]);
        const int i2 = static_cast<int>(vtx_off + dl->IdxBuffer[i + 2]);
        if (i0 < vtx_start || i1 < vtx_start || i2 < vtx_start)
            continue;
        const ImVec2 a = dl->VtxBuffer[i0].pos;
        const ImVec2 b = dl->VtxBuffer[i1].pos;
        const ImVec2 c = dl->VtxBuffer[i2].pos;
        const double c1 = cross(a, b, probe);
        const double c2 = cross(b, c, probe);
        const double c3 = cross(c, a, probe);
        const bool all_pos = (c1 >= -1e-6 && c2 >= -1e-6 && c3 >= -1e-6);
        const bool all_neg = (c1 <= 1e-6 && c2 <= 1e-6 && c3 <= 1e-6);
        if (all_pos || all_neg)
            return true;
    }
    return false;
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
    CHECK_NEAR(sp.x, 98.0f, 1e-4f);
    CHECK_NEAR(sp.y, 80.0f, 1e-4f);

    const ImVec2 lp = surface.to_local(98.0f, 80.0f);
    CHECK_NEAR(lp.x, 5.0f, 1e-4f);
    CHECK_NEAR(lp.y, 3.0f, 1e-4f);

    const caliper_ui::VectorLocalPointer lptr = surface.local_pointer();
    CHECK_NEAR(lptr.x, 5.0f, 1e-4f);
    CHECK_NEAR(lptr.y, 3.0f, 1e-4f);
    CHECK_NEAR(lptr.dx, 1.0f, 1e-4f);
    CHECK_NEAR(lptr.dy, 2.0f, 1e-4f);
    CHECK_NEAR(lptr.origin_x, 1.0f, 1e-4f);
    CHECK_NEAR(lptr.origin_y, 2.0f, 1e-4f);
    CHECK_NEAR(lptr.drag_x, 4.0f, 1e-4f);
    CHECK_NEAR(lptr.drag_y, 1.0f, 1e-4f);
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
    CHECK_NEAR(reset_sp.x, 15.0f, 1e-4f);
    CHECK_NEAR(reset_sp.y, 23.0f, 1e-4f);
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
        CHECK_NEAR(b.min_x, 100.0f, 0.5f);
        CHECK_NEAR(b.max_x, 300.0f, 0.5f);
        CHECK_NEAR(b.min_y, 150.0f, 0.5f);
        CHECK_NEAR(b.max_y, 250.0f, 0.5f);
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
        const float cap_tol = (cap == caliper_ui::LineCap::Round) ? 0.35f : 0.05f;
        CHECK_NEAR(b.min_x, exp_min_x, cap_tol);
        CHECK_NEAR(b.max_x, exp_max_x, cap_tol);
        CHECK_NEAR(b.min_y, 45.0f, cap_tol);
        CHECK_NEAR(b.max_y, 55.0f, cap_tol);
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
        CHECK_NEAR(b.max_x, 105.0f, 0.1f);
        CHECK_NEAR(b.min_y, 45.0f, 0.1f);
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
        CHECK_NEAR(b.max_y - b.min_y, 1.0f, 0.05f);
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
        CHECK_NEAR(single_size.y, 20.0f, 0.1f);
        CHECK_NEAR(multi_size.x, single_size.x, 0.1f);
        CHECK_NEAR(multi_size.y, 40.0f, 0.1f);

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
        CHECK_NEAR(cx, 250.0f, 3.0f);
        CHECK_NEAR(cy, 200.0f, 3.0f);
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
        CHECK_NEAR(b_scaled.max_y - b_scaled.min_y, 8.0f, 0.1f);

        const int v_screen = dl->VtxBuffer.Size;
        sopts.screen_space_width = true;
        surface.line(10.0f, 40.0f, 30.0f, 40.0f, IM_COL32(255, 255, 255, 255), 2.0f, sopts);
        const Bounds2D b_screen = emitted_vertex_bounds(dl, v_screen);
        CHECK_NEAR(b_screen.max_y - b_screen.min_y, 2.0f, 0.1f);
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

TEST_CASE("ui_vector: degenerate, NaN/Inf, huge-coord, collinear, thin rect, pentagram, and touching-hole fills") {
    HeadlessVectorImGui env(true);
    const float nan_f = std::numeric_limits<float>::quiet_NaN();
    const float inf_f = std::numeric_limits<float>::infinity();

    // 1. Degenerate, NaN/Inf, all-collinear, duplicate-only, and huge-coordinate contours.
    {
        ImDrawList* dl = env.begin_window();
        caliper_ui::VectorSurface surface;
        caliper_ui::VectorPointerScreen ptr;
        surface.begin(dl, ImVec2(0, 0), ImVec2(400, 400), ImVec2(0, 0), ptr);

        // Degenerate 0, 1, 2-point polygons fail cleanly and burn zero primitive quota.
        const std::vector<ImVec2> two_pts = {ImVec2(0, 0), ImVec2(10, 0)};
        CHECK_FALSE(surface.polygon_filled(nullptr, 0, IM_COL32(255, 255, 255, 255)));
        CHECK_FALSE(surface.polygon_filled(two_pts, IM_COL32(255, 255, 255, 255)));
        CHECK(surface.primitives_emitted() == 0);
        CHECK(surface.triangles_emitted() == 0);

        // NaN and Inf vertices are rejected cleanly without emitting vertices or burning quota.
        const std::vector<ImVec2> nan_poly = {
            ImVec2(0, 0), ImVec2(nan_f, 0), ImVec2(10, 10),
        };
        const std::vector<ImVec2> inf_poly = {
            ImVec2(0, 0), ImVec2(inf_f, 0), ImVec2(10, 10),
        };
        CHECK_FALSE(surface.polygon_filled(nan_poly, IM_COL32(255, 255, 255, 255)));
        CHECK(surface.has_error());
        surface.clear_error();
        CHECK_FALSE(surface.polygon_filled(inf_poly, IM_COL32(255, 255, 255, 255)));
        CHECK(surface.has_error());
        surface.clear_error();
        CHECK(surface.primitives_emitted() == 0);
        CHECK(surface.vertices_emitted() == 0);

        // All-collinear and duplicate-only contours produce zero triangles.
        const std::vector<ImVec2> collinear_poly = {
            ImVec2(0, 10), ImVec2(25, 10), ImVec2(60, 10), ImVec2(100, 10),
        };
        const std::vector<ImVec2> dup_only_poly = {
            ImVec2(12, 12), ImVec2(12, 12), ImVec2(12, 12), ImVec2(12, 12),
        };
        surface.polygon_filled(collinear_poly, IM_COL32(255, 255, 255, 255));
        surface.polygon_filled(dup_only_poly, IM_COL32(255, 255, 255, 255));
        CHECK(surface.triangles_emitted() == 0);

        // Huge finite coordinates must never yield NaN/Inf vertices or NaN area bypass.
        const int v_huge = dl->VtxBuffer.Size;
        const std::vector<ImVec2> huge_square = {
            ImVec2(-2e38f, -2e38f),
            ImVec2(2e38f, -2e38f),
            ImVec2(2e38f, 2e38f),
            ImVec2(-2e38f, 2e38f),
        };
        caliper_ui::FillOptions aa_opts;
        aa_opts.anti_aliased = true;
        surface.polygon_filled(huge_square, IM_COL32(255, 255, 255, 255), aa_opts);
        CHECK(all_emitted_vertices_finite(dl, v_huge));

        // Collinear interior points and consecutive duplicates on a valid [0,100]^2 square.
        const int v_dup = dl->VtxBuffer.Size;
        const int i_dup = dl->IdxBuffer.Size;
        const std::vector<ImVec2> noisy_square = {
            ImVec2(0, 0), ImVec2(0, 0), ImVec2(30, 0), ImVec2(70, 0),
            ImVec2(100, 0), ImVec2(100, 0), ImVec2(100, 50),
            ImVec2(100, 100), ImVec2(50, 100), ImVec2(0, 100), ImVec2(0, 40),
        };
        caliper_ui::FillOptions no_aa;
        no_aa.anti_aliased = false;
        surface.polygon_filled(noisy_square, IM_COL32(255, 255, 255, 255), no_aa);
        CHECK(emitted_triangle_area(dl, v_dup, i_dup) == doctest::Approx(10000.0).epsilon(1e-2));

        // Thin valid rectangle 1e-4 x 10000 must stay 4 vertices and fill cleanly with area 1.0.
        const int v_thin = dl->VtxBuffer.Size;
        const int i_thin = dl->IdxBuffer.Size;
        const std::size_t tris_before_thin = surface.triangles_emitted();
        surface.rect_filled(0.0f, 0.0f, 1e-4f, 10000.0f, IM_COL32(255, 255, 255, 255), no_aa);
        CHECK(surface.triangles_emitted() - tris_before_thin == 2);
        CHECK(emitted_triangle_area(dl, v_thin, i_thin) == doctest::Approx(1.0).epsilon(1e-3));
        CHECK(all_emitted_vertices_finite(dl, v_thin));

        const int v_thin_aa = dl->VtxBuffer.Size;
        const int i_thin_aa = dl->IdxBuffer.Size;
        surface.rect_filled(0.0f, 0.0f, 1e-4f, 10000.0f, IM_COL32(255, 255, 255, 255), aa_opts);
        CHECK(emitted_triangle_area(dl, v_thin_aa, i_thin_aa, true) == doctest::Approx(1.0).epsilon(1e-3));
        CHECK(all_emitted_vertices_finite(dl, v_thin_aa));

        surface.finish();
        env.end_window();
    }

    // 2. Self-intersecting 5-pointed pentagram (total exterior turn = 4*pi) must bypass convex fan.
    {
        std::vector<ImVec2> pentagram;
        for (int k = 0; k < 5; ++k) {
            const float a = -kHalfPi + static_cast<float>(k) * (4.0f * kPi / 5.0f);
            pentagram.emplace_back(100.0f + 50.0f * std::cos(a), 100.0f + 50.0f * std::sin(a));
        }
        ImDrawList* dl = env.begin_window();
        caliper_ui::VectorSurface surface;
        caliper_ui::VectorPointerScreen ptr;
        ptr.screen_pos = ImVec2(100.0f, 100.0f);  // Center has winding number 2.
        surface.begin(dl, ImVec2(0, 0), ImVec2(300, 300), ImVec2(0, 0), ptr);

        const int v0 = dl->VtxBuffer.Size;
        const int i0 = dl->IdxBuffer.Size;
        caliper_ui::FillOptions eo_opts;
        eo_opts.rule = caliper_ui::FillRule::EvenOdd;
        eo_opts.anti_aliased = false;
        eo_opts.id = "pentagram_eo";
        CHECK_FALSE(surface.polygon_filled(pentagram, IM_COL32(255, 200, 80, 255), eo_opts));
        CHECK(surface.triangles_emitted() > 0);
        CHECK(all_emitted_vertices_finite(dl, v0));

        // Convex fan emits every triangle anchored at pentagram[0]; verify ear clipper ran instead.
        const unsigned int vtx_off = dl->CmdBuffer.back().VtxOffset;
        bool all_share_v0 = true;
        for (int i = i0; i + 2 < dl->IdxBuffer.Size; i += 3) {
            const ImVec2 p0 = dl->VtxBuffer[static_cast<int>(vtx_off + dl->IdxBuffer[i])].pos;
            const ImVec2 p1 = dl->VtxBuffer[static_cast<int>(vtx_off + dl->IdxBuffer[i + 1])].pos;
            const ImVec2 p2 = dl->VtxBuffer[static_cast<int>(vtx_off + dl->IdxBuffer[i + 2])].pos;
            auto eq = [](ImVec2 a, ImVec2 b) {
                const float dx = a.x - b.x;
                const float dy = a.y - b.y;
                return dx * dx + dy * dy <= 1e-4f;
            };
            if (!eq(p0, pentagram[0]) && !eq(p1, pentagram[0]) && !eq(p2, pentagram[0]))
                all_share_v0 = false;
        }
        CHECK_FALSE(all_share_v0);

        caliper_ui::FillOptions nz_opts;
        nz_opts.rule = caliper_ui::FillRule::NonZero;
        nz_opts.anti_aliased = false;
        nz_opts.id = "pentagram_nz";
        CHECK(surface.polygon_filled(pentagram, IM_COL32(255, 200, 80, 255), nz_opts));
        CHECK(surface.finish() == "pentagram_nz");
        env.end_window();
    }

    // 3. Vertex-touching hole (pts[0] == outer vertex (0,0)), rightmost-vertex-touching hole,
    //    rightmost-edge-touching hole, bridge-duplicate ear safety, and equal-area contours.
    {
        // Hole touches outer vertex (0, 0) at hole.pts[0]; hole area = 2000 -> fill area = 8000.
        ImDrawList* dl = env.begin_window();
        caliper_ui::VectorSurface surface;
        caliper_ui::VectorPointerScreen ptr;
        ptr.screen_pos = ImVec2(35.0f, 35.0f);  // Inside hole -> miss.
        surface.begin(dl, ImVec2(0, 0), ImVec2(300, 300), ImVec2(0, 0), ptr);

        surface.begin_path();
        surface.move_to(0.0f, 0.0f);
        surface.line_to(100.0f, 0.0f);
        surface.line_to(100.0f, 100.0f);
        surface.line_to(0.0f, 100.0f);
        surface.close_path();
        surface.move_to(0.0f, 0.0f);
        surface.line_to(30.0f, 70.0f);
        surface.line_to(70.0f, 30.0f);
        surface.close_path();

        const int v0 = dl->VtxBuffer.Size;
        const int i0 = dl->IdxBuffer.Size;
        caliper_ui::FillOptions opts;
        opts.rule = caliper_ui::FillRule::EvenOdd;
        opts.anti_aliased = false;
        opts.id = "touch_origin";
        CHECK_FALSE(surface.fill(IM_COL32(255, 255, 255, 255), opts));
        CHECK(emitted_triangle_area(dl, v0, i0) == doctest::Approx(8000.0).epsilon(1e-2));
        CHECK_FALSE(any_emitted_triangle_contains(dl, v0, i0, ImVec2(35.0f, 35.0f)));
        surface.finish();
        env.end_window();
    }
    {
        // Hole touches (0, 0) with deep diagonal (60,80)-(80,60): area = 1400 -> fill area = 8600.
        // Guards same_a / same_c bridge-duplicate ear rejection so no diagonal cuts across the hole.
        ImDrawList* dl = env.begin_window();
        caliper_ui::VectorSurface surface;
        caliper_ui::VectorPointerScreen ptr;
        surface.begin(dl, ImVec2(0, 0), ImVec2(300, 300), ImVec2(0, 0), ptr);

        surface.begin_path();
        surface.move_to(0.0f, 0.0f);
        surface.line_to(100.0f, 0.0f);
        surface.line_to(100.0f, 100.0f);
        surface.line_to(0.0f, 100.0f);
        surface.close_path();
        surface.move_to(0.0f, 0.0f);
        surface.line_to(60.0f, 80.0f);
        surface.line_to(80.0f, 60.0f);
        surface.close_path();

        const int v0 = dl->VtxBuffer.Size;
        const int i0 = dl->IdxBuffer.Size;
        caliper_ui::FillOptions opts;
        opts.rule = caliper_ui::FillRule::EvenOdd;
        opts.anti_aliased = false;
        surface.fill(IM_COL32(255, 255, 255, 255), opts);
        CHECK(emitted_triangle_area(dl, v0, i0) == doctest::Approx(8600.0).epsilon(1e-2));
        CHECK_FALSE(any_emitted_triangle_contains(dl, v0, i0, ImVec2(45.0f, 45.0f)));
        surface.finish();
        env.end_window();
    }
    {
        // Hole touches rightmost outer vertex (100, 0) (area 1300 -> 8700) and rightmost edge (100, 50) (area 2400 -> 7600).
        ImDrawList* dl = env.begin_window();
        caliper_ui::VectorSurface surface;
        caliper_ui::VectorPointerScreen ptr;
        surface.begin(dl, ImVec2(0, 0), ImVec2(300, 300), ImVec2(0, 0), ptr);

        surface.begin_path();
        surface.move_to(0.0f, 0.0f);
        surface.line_to(100.0f, 0.0f);
        surface.line_to(100.0f, 100.0f);
        surface.line_to(0.0f, 100.0f);
        surface.close_path();
        surface.move_to(100.0f, 0.0f);
        surface.line_to(50.0f, 20.0f);
        surface.line_to(80.0f, 60.0f);
        surface.close_path();

        const int v0 = dl->VtxBuffer.Size;
        const int i0 = dl->IdxBuffer.Size;
        caliper_ui::FillOptions opts;
        opts.rule = caliper_ui::FillRule::EvenOdd;
        opts.anti_aliased = false;
        surface.fill(IM_COL32(255, 255, 255, 255), opts);
        CHECK(emitted_triangle_area(dl, v0, i0) == doctest::Approx(8700.0).epsilon(1e-2));
        CHECK_FALSE(any_emitted_triangle_contains(dl, v0, i0, ImVec2(80.0f, 25.0f)));

        surface.begin_path();
        surface.move_to(0.0f, 0.0f);
        surface.line_to(100.0f, 0.0f);
        surface.line_to(100.0f, 100.0f);
        surface.line_to(0.0f, 100.0f);
        surface.close_path();
        surface.move_to(100.0f, 50.0f);
        surface.line_to(50.0f, 20.0f);
        surface.line_to(20.0f, 50.0f);
        surface.line_to(50.0f, 80.0f);
        surface.close_path();

        const int v1 = dl->VtxBuffer.Size;
        const int i1 = dl->IdxBuffer.Size;
        surface.fill(IM_COL32(255, 255, 255, 255), opts);
        CHECK(emitted_triangle_area(dl, v1, i1) == doctest::Approx(7600.0).epsilon(1e-2));
        CHECK_FALSE(any_emitted_triangle_contains(dl, v1, i1, ImVec2(50.0f, 50.0f)));

        // Equal-area identical squares: EvenOdd cancels to 0 area, NonZero same-winding fills 10000.
        surface.begin_path();
        for (int rep = 0; rep < 2; ++rep) {
            surface.move_to(0.0f, 0.0f);
            surface.line_to(100.0f, 0.0f);
            surface.line_to(100.0f, 100.0f);
            surface.line_to(0.0f, 100.0f);
            surface.close_path();
        }
        const int v2 = dl->VtxBuffer.Size;
        const int i2 = dl->IdxBuffer.Size;
        surface.fill(IM_COL32(255, 255, 255, 255), opts);
        CHECK(emitted_triangle_area(dl, v2, i2) == doctest::Approx(0.0).epsilon(1e-2));

        opts.rule = caliper_ui::FillRule::NonZero;
        const int v3 = dl->VtxBuffer.Size;
        const int i3 = dl->IdxBuffer.Size;
        surface.fill(IM_COL32(255, 255, 255, 255), opts);
        CHECK(emitted_triangle_area(dl, v3, i3) == doctest::Approx(10000.0).epsilon(1e-2));

        surface.finish();
        env.end_window();
    }
}

TEST_CASE("ui_vector: 180-deg hairpins, single-point/coincident strokes, no-op quota preservation, and 1e6 scaled arcs") {
    HeadlessVectorImGui env(true);
    const float nan_f = std::numeric_limits<float>::quiet_NaN();
    const float inf_f = std::numeric_limits<float>::infinity();

    // 1. 180-degree hairpins across Miter, Bevel, and Round joins (AA off and on).
    const std::vector<ImVec2> hairpin = {
        ImVec2(20.0f, 50.0f),
        ImVec2(100.0f, 50.0f),
        ImVec2(20.0f, 50.0f),
    };
    for (caliper_ui::LineJoin join : {
             caliper_ui::LineJoin::Miter,
             caliper_ui::LineJoin::Bevel,
             caliper_ui::LineJoin::Round}) {
        for (bool aa : {false, true}) {
            ImDrawList* dl = env.begin_window();
            caliper_ui::VectorSurface surface;
            caliper_ui::VectorPointerScreen ptr;
            surface.begin(dl, ImVec2(0, 0), ImVec2(300, 200), ImVec2(0, 0), ptr);
            const int v0 = dl->VtxBuffer.Size;
            caliper_ui::StrokeOptions sopts;
            sopts.join = join;
            sopts.cap = caliper_ui::LineCap::Butt;
            sopts.anti_aliased = aa;
            surface.polyline_stroked(hairpin, false, IM_COL32(255, 255, 255, 255), 10.0f, sopts);
            CHECK(all_emitted_vertices_finite(dl, v0));
            const Bounds2D b = emitted_vertex_bounds(dl, v0);
            CHECK(b.count > 0);
            CHECK(b.min_x >= 18.0f);
            CHECK(b.max_x <= 107.0f);
            CHECK(b.min_y >= 43.0f);
            CHECK(b.max_y <= 57.0f);
            if (!aa && join == caliper_ui::LineJoin::Round)
                CHECK_NEAR(b.max_x, 105.0f, 0.35f);
            surface.finish();
            env.end_window();
        }
    }

    // 2. Single-point subpaths and coincident stroke points across Butt/Round/Square caps.
    {
        auto test_single_point = [&](caliper_ui::LineCap cap, ImVec2 probe,
                                     bool exp_hit, bool exp_emits) {
            ImDrawList* dl = env.begin_window();
            caliper_ui::VectorSurface surface;
            caliper_ui::VectorPointerScreen ptr;
            ptr.screen_pos = probe;
            surface.begin(dl, ImVec2(0, 0), ImVec2(200, 200), ImVec2(0, 0), ptr);
            const int v0 = dl->VtxBuffer.Size;
            caliper_ui::StrokeOptions sopts;
            sopts.cap = cap;
            sopts.anti_aliased = false;
            sopts.id = "dot";
            const std::vector<ImVec2> single_pt = {ImVec2(50.0f, 50.0f)};
            const bool hit = surface.polyline_stroked(
                single_pt, false, IM_COL32(255, 255, 255, 255), 10.0f, sopts);
            CHECK(hit == exp_hit);
            CHECK(all_emitted_vertices_finite(dl, v0));
            if (exp_emits) {
                const Bounds2D b = emitted_vertex_bounds(dl, v0);
                const float dot_tol = (cap == caliper_ui::LineCap::Round) ? 0.35f : 0.05f;
                CHECK(b.count > 0);
                CHECK_NEAR(b.min_x, 45.0f, dot_tol);
                CHECK_NEAR(b.max_x, 55.0f, dot_tol);
                CHECK_NEAR(b.min_y, 45.0f, dot_tol);
                CHECK_NEAR(b.max_y, 55.0f, dot_tol);
            } else {
                CHECK(dl->VtxBuffer.Size == v0);
            }
            surface.finish();
            env.end_window();
        };

        test_single_point(caliper_ui::LineCap::Butt, ImVec2(50.0f, 50.0f), false, false);
        test_single_point(caliper_ui::LineCap::Round, ImVec2(53.0f, 50.0f), true, true);
        test_single_point(caliper_ui::LineCap::Round, ImVec2(54.5f, 54.5f), false, true);
        test_single_point(caliper_ui::LineCap::Square, ImVec2(54.5f, 54.5f), true, true);
        test_single_point(caliper_ui::LineCap::Square, ImVec2(56.0f, 50.0f), false, true);

        // Coincident points collapse cleanly to a single point or clean segment without NaN.
        ImDrawList* dl = env.begin_window();
        caliper_ui::VectorSurface surface;
        caliper_ui::VectorPointerScreen ptr;
        surface.begin(dl, ImVec2(0, 0), ImVec2(200, 200), ImVec2(0, 0), ptr);
        const std::vector<ImVec2> dup_seg = {
            ImVec2(20.0f, 50.0f), ImVec2(20.0f, 50.0f),
            ImVec2(80.0f, 50.0f), ImVec2(80.0f, 50.0f),
        };
        const int v0 = dl->VtxBuffer.Size;
        caliper_ui::StrokeOptions sopts;
        sopts.cap = caliper_ui::LineCap::Butt;
        sopts.anti_aliased = false;
        surface.polyline_stroked(dup_seg, false, IM_COL32(255, 255, 255, 255), 10.0f, sopts);
        CHECK(all_emitted_vertices_finite(dl, v0));
        const Bounds2D b = emitted_vertex_bounds(dl, v0);
        CHECK_NEAR(b.min_x, 20.0f, 0.1f);
        CHECK_NEAR(b.max_x, 80.0f, 0.1f);
        CHECK_NEAR(b.min_y, 45.0f, 0.1f);
        CHECK_NEAR(b.max_y, 55.0f, 0.1f);
        surface.finish();
        env.end_window();
    }

    // 3. Rejected no-ops (empty path, width <= 0, NaN/Inf width, singular scale) do not burn quota.
    {
        caliper_ui::VectorSurface surface;
        caliper_ui::VectorPointerScreen ptr;
        surface.begin(nullptr, ImVec2(0, 0), ImVec2(200, 200), ImVec2(0, 0), ptr);

        CHECK_FALSE(surface.fill(IM_COL32(255, 255, 255, 255)));
        CHECK_FALSE(surface.stroke(IM_COL32(255, 255, 255, 255), 2.0f));
        CHECK(surface.primitives_emitted() == 0);

        surface.begin_path();
        REQUIRE(surface.move_to(10.0f, 10.0f));
        REQUIRE(surface.line_to(90.0f, 10.0f));
        CHECK_FALSE(surface.stroke(IM_COL32(255, 255, 255, 255), 0.0f));
        CHECK_FALSE(surface.stroke(IM_COL32(255, 255, 255, 255), -3.0f));
        CHECK_FALSE(surface.stroke(IM_COL32(255, 255, 255, 255), nan_f));
        CHECK_FALSE(surface.stroke(IM_COL32(255, 255, 255, 255), inf_f));
        CHECK_FALSE(surface.stroke(IM_COL32(255, 255, 255, 255), -inf_f));
        CHECK(surface.primitives_emitted() == 0);

        REQUIRE(surface.push_transform());
        surface.scale(0.0f, 0.0f);
        CHECK_FALSE(surface.stroke(IM_COL32(255, 255, 255, 255), 2.0f));
        CHECK(surface.primitives_emitted() == 0);
        REQUIRE(surface.pop_transform());

        // Valid stroke increments primitive quota by 1.
        surface.stroke(IM_COL32(255, 255, 255, 255), 2.0f);
        CHECK(surface.primitives_emitted() == 1);
        surface.finish();
    }

    // 4. Huge scaled radii under scale(1e6, 1e6) preserve double-precision arc and round tessellation.
    {
        ImDrawList* dl = env.begin_window();
        caliper_ui::VectorSurface surface;
        caliper_ui::VectorPointerScreen ptr;
        surface.begin(dl, ImVec2(0, 0), ImVec2(1280, 720), ImVec2(0, 0), ptr);
        surface.scale(1e6f, 1e6f);

        surface.begin_path();
        REQUIRE(surface.arc_to(0.0f, 0.0f, 50.0f, 0.0f, 2.0f * kPi, false));
        // Double-precision flatness reaches the 512-step cap instead of float32 fallback of 8 steps.
        CHECK(surface.path_point_count() >= 512);

        const int v0 = dl->VtxBuffer.Size;
        const std::size_t tris_before_cap = surface.triangles_emitted();
        caliper_ui::StrokeOptions sopts;
        sopts.cap = caliper_ui::LineCap::Round;
        sopts.join = caliper_ui::LineJoin::Round;
        sopts.anti_aliased = false;
        const std::vector<ImVec2> corner = {
            ImVec2(0.0f, 0.0f), ImVec2(10.0f, 0.0f), ImVec2(10.0f, 10.0f),
        };
        surface.polyline_stroked(corner, false, IM_COL32(255, 255, 255, 255), 2.0f, sopts);
        // Two 64-step semicircle caps + one 64-step round join + 2 segment quads > 190 triangles.
        CHECK(surface.triangles_emitted() - tris_before_cap >= 190);
        CHECK(all_emitted_vertices_finite(dl, v0));

        surface.finish();
        env.end_window();
    }
}

TEST_CASE("ui_vector: batching without AllowVtxOffset clamps safely below 65536 and exact 49152 boundary") {
    static_assert(sizeof(ImDrawIdx) == 2, "ImDrawIdx must remain 16-bit");

    // 1. HeadlessVectorImGui(false): AllowVtxOffset clear -> clamps cleanly at <= 65535 vertices.
    {
        HeadlessVectorImGui env(false);
        ImDrawList* dl = env.begin_window();
        REQUIRE((dl->Flags & ImDrawListFlags_AllowVtxOffset) == 0);

        caliper_ui::VectorSurface surface;
        caliper_ui::VectorPointerScreen ptr;
        surface.begin(dl, ImVec2(0, 0), ImVec2(1280, 720), ImVec2(0, 0), ptr);

        const int vtx_before = dl->VtxBuffer.Size;
        caliper_ui::FillOptions opts;
        opts.anti_aliased = false;
        // 20,000 non-AA rects = 80,000 attempted vertices (> 65,535).
        for (int i = 0; i < 20000; ++i) {
            surface.rect_filled(10.0f, 10.0f, 4.0f, 4.0f, IM_COL32(200, 220, 255, 255), opts);
        }
        CHECK_FALSE(surface.has_error());
        CHECK(dl->_VtxCurrentIdx <= 65535u);
        CHECK(dl->VtxBuffer.Size <= 65535);
        CHECK(dl->VtxBuffer.Size >= 65000);
        CHECK(surface.vertices_emitted() == static_cast<std::size_t>(dl->VtxBuffer.Size - vtx_before));

        for (int c = 0; c < dl->CmdBuffer.Size; ++c) {
            const ImDrawCmd& cmd = dl->CmdBuffer[c];
            CHECK(cmd.VtxOffset == 0u);
            REQUIRE(cmd.IdxOffset + cmd.ElemCount <= static_cast<unsigned int>(dl->IdxBuffer.Size));
            for (unsigned int k = 0; k < cmd.ElemCount; ++k) {
                const unsigned int idx = dl->IdxBuffer[static_cast<int>(cmd.IdxOffset + k)];
                CHECK(idx < static_cast<unsigned int>(dl->VtxBuffer.Size));
                CHECK(idx < 65536u);
            }
        }
        surface.finish();
        env.end_window();
    }

    // 2. Exact kBatchVerticesMax (49,152) and mid-primitive 49,152 -> 49,348 split with AllowVtxOffset.
    {
        HeadlessVectorImGui env(true);
        ImDrawList* dl = env.begin_window();
        caliper_ui::VectorSurface surface;
        caliper_ui::VectorPointerScreen ptr;
        surface.begin(dl, ImVec2(0, 0), ImVec2(1280, 720), ImVec2(0, 0), ptr);

        caliper_ui::StrokeOptions sopts;
        sopts.cap = caliper_ui::LineCap::Round;
        sopts.anti_aliased = false;

        // 256 single-point round dots at radius 2000 -> 256 * 64 tris = 16,384 tris = 49,152 verts exact.
        surface.begin_path();
        for (std::size_t i = 0; i < caliper_ui::vector_limits::kVectorSubpathsMax; ++i)
            REQUIRE(surface.move_to(static_cast<float>(i), 10.0f));
        const int v0 = dl->VtxBuffer.Size;
        surface.stroke(IM_COL32(255, 255, 255, 255), 4000.0f, sopts);
        CHECK(surface.vertices_emitted() == 49152);
        CHECK(surface.triangles_emitted() == 16384);
        CHECK(dl->VtxBuffer.Size - v0 == 49152);

        // 255 dots (48,960 verts) + 1 segment with two 64-step caps (192 + 192 + 4) crosses 49,152 mid-call.
        surface.begin_path();
        for (std::size_t i = 0; i < 255; ++i)
            REQUIRE(surface.move_to(static_cast<float>(i), 20.0f));
        REQUIRE(surface.move_to(300.0f, 20.0f));
        REQUIRE(surface.line_to(350.0f, 20.0f));
        const std::size_t verts_before = surface.vertices_emitted();
        const std::size_t tris_before = surface.triangles_emitted();
        const int v1 = dl->VtxBuffer.Size;
        surface.stroke(IM_COL32(255, 255, 255, 255), 4000.0f, sopts);
        CHECK(surface.vertices_emitted() - verts_before == 49348);
        CHECK(surface.triangles_emitted() - tris_before == 16450);
        CHECK(dl->VtxBuffer.Size - v1 == 49348);

        for (int c = 0; c < dl->CmdBuffer.Size; ++c) {
            const ImDrawCmd& cmd = dl->CmdBuffer[c];
            if (cmd.ElemCount == 0)
                continue;
            REQUIRE(cmd.VtxOffset < static_cast<unsigned int>(dl->VtxBuffer.Size));
            const unsigned int local_limit = static_cast<unsigned int>(dl->VtxBuffer.Size) - cmd.VtxOffset;
            for (unsigned int k = 0; k < cmd.ElemCount; ++k) {
                const unsigned int idx = dl->IdxBuffer[static_cast<int>(cmd.IdxOffset + k)];
                CHECK(idx < local_limit);
                CHECK(idx < 65536u);
            }
        }
        surface.finish();
        env.end_window();
    }
}

TEST_CASE("ui_vector: text null context/font, empty quota, non-finite align, non-NUL slices, and UTF-8 / ImWchar") {
    const float nan_f = std::numeric_limits<float>::quiet_NaN();
    const float inf_f = std::numeric_limits<float>::infinity();

    // 1. Null ImGui context and null ImFont* work safely with fallback metrics and hit-testing.
    REQUIRE(ImGui::GetCurrentContext() == nullptr);
    {
        caliper_ui::VectorSurface surface;
        caliper_ui::VectorPointerScreen ptr;
        ptr.screen_pos = ImVec2(20.0f, 25.0f);
        surface.begin(nullptr, ImVec2(0, 0), ImVec2(200, 200), ImVec2(0, 0), ptr);

        caliper_ui::TextOptions topts;
        topts.font = nullptr;
        topts.font_size = 16.0f;
        const ImVec2 sz = surface.measure_text("Hello", topts);
        CHECK(std::isfinite(sz.x));
        CHECK(std::isfinite(sz.y));
        CHECK_NEAR(sz.x, 5.0f * 16.0f * 0.6f, 1e-3f);
        CHECK_NEAR(sz.y, 16.0f, 1e-3f);
        CHECK(surface.measure_text("", topts).x == 0.0f);
        CHECK(surface.measure_text("", topts).y == 0.0f);

        topts.id = "null_ctx_txt";
        CHECK_FALSE(surface.draw_text(10.0f, 20.0f, "", IM_COL32(255, 255, 255, 255), topts));
        CHECK_FALSE(surface.draw_text(nan_f, 20.0f, "Hello", IM_COL32(255, 255, 255, 255), topts));
        CHECK(surface.primitives_emitted() == 0);

        CHECK(surface.draw_text(10.0f, 20.0f, "Hello", IM_COL32(255, 255, 255, 255), topts));
        CHECK(surface.primitives_emitted() == 1);
        CHECK(surface.finish() == "null_ctx_txt");
    }

    // 2. Active ImGui context: empty string quota, non-finite align, non-NUL slices, and UTF-8 / 16-bit ImWchar.
    HeadlessVectorImGui env(true);
    {
        ImDrawList* dl = env.begin_window();
        caliper_ui::VectorSurface surface;
        caliper_ui::VectorPointerScreen ptr;
        ptr.screen_pos = ImVec2(30.0f, 28.0f);
        surface.begin(dl, ImVec2(0, 0), ImVec2(400, 300), ImVec2(0, 0), ptr);

        caliper_ui::TextOptions empty_opts;
        empty_opts.font = nullptr;
        empty_opts.font_size = 18.0f;
        empty_opts.id = "empty_txt";
        CHECK_FALSE(surface.draw_text(20.0f, 20.0f, "", IM_COL32(255, 255, 255, 255), empty_opts));
        CHECK(surface.primitives_emitted() == 0);

        // Baseline align (0, 0) vs non-finite align_x / align_y (NaN, +Inf, -Inf) must match cleanly.
        caliper_ui::TextOptions base_opts;
        base_opts.font_size = 18.0f;
        base_opts.align_x = 0.0f;
        base_opts.align_y = 0.0f;
        base_opts.id = "aligned_txt";
        const int v_base = dl->VtxBuffer.Size;
        CHECK(surface.draw_text(20.0f, 20.0f, "ABC", IM_COL32(255, 255, 255, 255), base_opts));
        const Bounds2D b_base = emitted_vertex_bounds(dl, v_base);
        CHECK(b_base.count == 12);

        for (float bad : {nan_f, inf_f, -inf_f}) {
            caliper_ui::TextOptions bad_opts = base_opts;
            bad_opts.align_x = bad;
            bad_opts.align_y = bad;
            const int v_bad = dl->VtxBuffer.Size;
            CHECK(surface.draw_text(20.0f, 20.0f, "ABC", IM_COL32(255, 255, 255, 255), bad_opts));
            CHECK(all_emitted_vertices_finite(dl, v_bad));
            const Bounds2D b_bad = emitted_vertex_bounds(dl, v_bad);
            CHECK(b_bad.count == b_base.count);
            CHECK_NEAR(b_bad.min_x, b_base.min_x, 1e-3f);
            CHECK_NEAR(b_bad.min_y, b_base.min_y, 1e-3f);
            CHECK_NEAR(b_bad.max_x, b_base.max_x, 1e-3f);
            CHECK_NEAR(b_bad.max_y, b_base.max_y, 1e-3f);
        }

        // Non-NUL-terminated string_view slice must not read past slice length.
        const std::vector<char> raw_chars = {'A', 'B', 'C', 'Z', 'Z', 'Z'};
        const std::string_view slice(raw_chars.data(), 3);
        const std::vector<char> exact_chars = {'A', 'B', 'C'};
        const std::string_view exact_sv(exact_chars.data(), exact_chars.size());
        const ImVec2 sz_abc = surface.measure_text("ABC", base_opts);
        const ImVec2 sz_slice = surface.measure_text(slice, base_opts);
        const ImVec2 sz_exact = surface.measure_text(exact_sv, base_opts);
        const ImVec2 sz_full = surface.measure_text(
            std::string_view(raw_chars.data(), raw_chars.size()), base_opts);
        CHECK_NEAR(sz_slice.x, sz_abc.x, 1e-3f);
        CHECK_NEAR(sz_exact.x, sz_abc.x, 1e-3f);
        CHECK(sz_slice.x < sz_full.x);

        const int v_slice = dl->VtxBuffer.Size;
        surface.draw_text(20.0f, 20.0f, slice, IM_COL32(255, 255, 255, 255), base_opts);
        const Bounds2D b_slice = emitted_vertex_bounds(dl, v_slice);
        CHECK(b_slice.count == b_base.count);
        CHECK_NEAR(b_slice.max_x, b_base.max_x, 1e-3f);

        // Invalid, truncated, and 4-byte UTF-8 sequences must stay finite and map > 0xFFFF to U+FFFD on 16-bit ImWchar.
        const std::string_view utf8_cases[] = {
            std::string_view("\xC3", 1),                // truncated 2-byte
            std::string_view("\xE2\x82", 2),            // truncated 3-byte
            std::string_view("\xF0\x9F\x98", 3),        // truncated 4-byte
            std::string_view("\x80\xBF", 2),            // stray continuations
            std::string_view("\xC0\xAF", 2),            // overlong
            std::string_view("\xED\xA0\x80", 3),        // UTF-16 surrogate
            std::string_view("\xFF", 1),                // invalid lead byte
            std::string_view("\xF0\x9F\x98\x80", 4),    // U+1F600 (4-byte UTF-8)
        };
        for (std::string_view sample : utf8_cases) {
            const ImVec2 m = surface.measure_text(sample, base_opts);
            CHECK(std::isfinite(m.x));
            CHECK(std::isfinite(m.y));
            CHECK(m.x > 0.0f);
            const int v_utf = dl->VtxBuffer.Size;
            surface.draw_text(20.0f, 60.0f, sample, IM_COL32(255, 255, 255, 255), base_opts);
            CHECK(all_emitted_vertices_finite(dl, v_utf));
        }

        if constexpr (sizeof(ImWchar) == 2) {
            // U+10041 ("\xF0\x90\x81\x81") has low 16 bits == 'A' (0x0041); must map to U+FFFD, not 'A'.
            const std::string_view cp_10041("\xF0\x90\x81\x81", 4);
            const std::string_view cp_emoji("\xF0\x9F\x98\x80", 4);
            const std::string_view cp_fffd("\xEF\xBF\xBD", 3);
            const ImVec2 m_10041 = surface.measure_text(cp_10041, base_opts);
            const ImVec2 m_emoji = surface.measure_text(cp_emoji, base_opts);
            const ImVec2 m_fffd = surface.measure_text(cp_fffd, base_opts);
            CHECK_NEAR(m_10041.x, m_fffd.x, 1e-3f);
            CHECK_NEAR(m_emoji.x, m_fffd.x, 1e-3f);

            const int v_a = dl->VtxBuffer.Size;
            surface.draw_text(20.0f, 100.0f, "A", IM_COL32(255, 255, 255, 255), base_opts);
            const int v_fffd = dl->VtxBuffer.Size;
            surface.draw_text(20.0f, 100.0f, cp_fffd, IM_COL32(255, 255, 255, 255), base_opts);
            const int v_supp = dl->VtxBuffer.Size;
            surface.draw_text(20.0f, 100.0f, cp_10041, IM_COL32(255, 255, 255, 255), base_opts);
            REQUIRE(dl->VtxBuffer.Size >= v_supp + 4);
            REQUIRE(v_fffd >= v_a + 4);
            REQUIRE(v_supp >= v_fffd + 4);
            CHECK_NEAR(dl->VtxBuffer[v_supp].uv.x, dl->VtxBuffer[v_fffd].uv.x, 1e-5f);
            CHECK_NEAR(dl->VtxBuffer[v_supp].uv.y, dl->VtxBuffer[v_fffd].uv.y, 1e-5f);
            const bool uv_matches_a =
                std::fabs(dl->VtxBuffer[v_supp].uv.x - dl->VtxBuffer[v_a].uv.x) < 1e-5f &&
                std::fabs(dl->VtxBuffer[v_supp].uv.y - dl->VtxBuffer[v_a].uv.y) < 1e-5f;
            CHECK_FALSE(uv_matches_a);
        }

        surface.finish();
        env.end_window();
    }
}

TEST_CASE("ui_vector: hit_padding sanitization, hit_enabled=false, inverted clip bounds, and padded stroke caps/joins") {
    const float nan_f = std::numeric_limits<float>::quiet_NaN();
    const float inf_f = std::numeric_limits<float>::infinity();

    // 1. Non-finite and negative hit_padding sanitize to 0.0f (including miter_limit=1.0f with +Inf).
    for (float bad_pad : {nan_f, inf_f, -inf_f, -5.0f}) {
        // Outside shape by 3 px: misses when bad_pad sanitizes to 0.
        {
            caliper_ui::VectorSurface surface;
            caliper_ui::VectorPointerScreen ptr;
            ptr.screen_pos = ImVec2(83.0f, 50.0f);
            surface.begin(nullptr, ImVec2(0, 0), ImVec2(200, 200), ImVec2(0, 0), ptr);

            caliper_ui::FillOptions fopts;
            fopts.id = "box";
            fopts.hit_padding = bad_pad;
            CHECK_FALSE(surface.rect_filled(20.0f, 20.0f, 60.0f, 60.0f, IM_COL32(255, 255, 255, 255), fopts));

            caliper_ui::StrokeOptions sopts;
            sopts.id = "seg";
            sopts.join = caliper_ui::LineJoin::Miter;
            sopts.cap = caliper_ui::LineCap::Butt;
            sopts.miter_limit = 1.0f;
            sopts.hit_padding = bad_pad;
            CHECK_FALSE(surface.line(20.0f, 50.0f, 80.0f, 50.0f, IM_COL32(255, 255, 255, 255), 10.0f, sopts));
            CHECK(surface.finish().empty());
        }
        // Inside shape: still hits cleanly even with bad_pad.
        {
            caliper_ui::VectorSurface surface;
            caliper_ui::VectorPointerScreen ptr;
            ptr.screen_pos = ImVec2(50.0f, 50.0f);
            surface.begin(nullptr, ImVec2(0, 0), ImVec2(200, 200), ImVec2(0, 0), ptr);

            caliper_ui::FillOptions fopts;
            fopts.id = "box";
            fopts.hit_padding = bad_pad;
            CHECK(surface.rect_filled(20.0f, 20.0f, 60.0f, 60.0f, IM_COL32(255, 255, 255, 255), fopts));

            caliper_ui::StrokeOptions sopts;
            sopts.id = "seg";
            sopts.join = caliper_ui::LineJoin::Miter;
            sopts.miter_limit = 1.0f;
            sopts.hit_padding = bad_pad;
            CHECK(surface.line(20.0f, 50.0f, 80.0f, 50.0f, IM_COL32(255, 255, 255, 255), 10.0f, sopts));
            CHECK(surface.finish() == "seg");
        }
    }

    // 2. hit_enabled = false suppresses all fill, stroke, and text hits.
    {
        caliper_ui::VectorSurface surface;
        caliper_ui::VectorPointerScreen ptr;
        ptr.screen_pos = ImVec2(50.0f, 50.0f);
        ptr.hit_enabled = false;
        surface.begin(nullptr, ImVec2(0, 0), ImVec2(200, 200), ImVec2(0, 0), ptr);
        CHECK_FALSE(surface.pointer_inside_clip());

        caliper_ui::FillOptions fopts;
        fopts.id = "rect";
        CHECK_FALSE(surface.rect_filled(20.0f, 20.0f, 60.0f, 60.0f, IM_COL32(255, 255, 255, 255), fopts));
        caliper_ui::StrokeOptions sopts;
        sopts.id = "line";
        CHECK_FALSE(surface.line(20.0f, 50.0f, 80.0f, 50.0f, IM_COL32(255, 255, 255, 255), 10.0f, sopts));
        caliper_ui::TextOptions topts;
        topts.id = "txt";
        CHECK_FALSE(surface.draw_text(40.0f, 45.0f, "HIT", IM_COL32(255, 255, 255, 255), topts));
        CHECK(surface.finish().empty());
    }

    // 3. Inverted and zero-area clip bounds disable hits and unwind cleanly on a live ImDrawList.
    {
        HeadlessVectorImGui env(true);
        const std::pair<ImVec2, ImVec2> bad_clips[] = {
            {ImVec2(100.0f, 0.0f), ImVec2(0.0f, 100.0f)},
            {ImVec2(0.0f, 100.0f), ImVec2(100.0f, 0.0f)},
            {ImVec2(50.0f, 50.0f), ImVec2(50.0f, 50.0f)},
        };
        for (const auto& [cmin, cmax] : bad_clips) {
            ImDrawList* dl = env.begin_window();
            const int clip_depth = dl->_ClipRectStack.Size;
            caliper_ui::VectorSurface surface;
            caliper_ui::VectorPointerScreen ptr;
            ptr.screen_pos = ImVec2(50.0f, 50.0f);
            surface.begin(dl, cmin, cmax, ImVec2(0, 0), ptr);
            CHECK_FALSE(surface.pointer_inside_clip());

            caliper_ui::FillOptions fopts;
            fopts.id = "rect";
            CHECK_FALSE(surface.rect_filled(0.0f, 0.0f, 100.0f, 100.0f, IM_COL32(255, 255, 255, 255), fopts));
            CHECK(surface.finish().empty());
            CHECK(dl->_ClipRectStack.Size == clip_depth);
            env.end_window();
        }
    }

    // 4. Padded Butt, Square, and Round stroke caps + padded Bevel join (open and closed).
    auto probe_cap = [](caliper_ui::LineCap cap, float pad, ImVec2 pos) -> bool {
        caliper_ui::VectorSurface surface;
        caliper_ui::VectorPointerScreen ptr;
        ptr.screen_pos = pos;
        surface.begin(nullptr, ImVec2(0, 0), ImVec2(200, 200), ImVec2(0, 0), ptr);
        caliper_ui::StrokeOptions sopts;
        sopts.cap = cap;
        sopts.hit_padding = pad;
        sopts.id = "cap";
        const bool hit = surface.line(20.0f, 50.0f, 80.0f, 50.0f, IM_COL32(255, 255, 255, 255), 10.0f, sopts);
        surface.finish();
        return hit;
    };

    // Butt cap with pad=4 around [20,80] x [45,55]: (83,50) hits, (85,50) misses, far corner (83,58) misses.
    CHECK(probe_cap(caliper_ui::LineCap::Butt, 4.0f, ImVec2(83.0f, 50.0f)));
    CHECK_FALSE(probe_cap(caliper_ui::LineCap::Butt, 4.0f, ImVec2(85.0f, 50.0f)));
    CHECK_FALSE(probe_cap(caliper_ui::LineCap::Butt, 4.0f, ImVec2(83.0f, 58.0f)));

    // Square cap with pad=4 (r=9): extends to x=89, y in [41,59]: corner (88,58) hits, (90,50) misses.
    CHECK(probe_cap(caliper_ui::LineCap::Square, 4.0f, ImVec2(88.0f, 58.0f)));
    CHECK_FALSE(probe_cap(caliper_ui::LineCap::Square, 4.0f, ImVec2(90.0f, 50.0f)));

    // Round cap with pad=4 (r=9): (88,50) (dist=8<=9) hits, corner (87,57) (dist=9.9>9) misses.
    CHECK(probe_cap(caliper_ui::LineCap::Round, 4.0f, ImVec2(88.0f, 50.0f)));
    CHECK_FALSE(probe_cap(caliper_ui::LineCap::Round, 4.0f, ImVec2(87.0f, 57.0f)));

    // Padded Bevel join on 90-deg corner (20,50)->(100,50)->(100,130), width=10 (bevel (100,45)-(105,50)).
    const std::vector<ImVec2> corner90 = {
        ImVec2(20.0f, 50.0f),
        ImVec2(100.0f, 50.0f),
        ImVec2(100.0f, 130.0f),
    };
    const std::vector<ImVec2> closed_box = {
        ImVec2(20.0f, 50.0f),
        ImVec2(100.0f, 50.0f),
        ImVec2(100.0f, 130.0f),
        ImVec2(20.0f, 130.0f),
    };
    auto probe_bevel = [](const std::vector<ImVec2>& pts, bool closed, float pad, ImVec2 pos) -> bool {
        caliper_ui::VectorSurface surface;
        caliper_ui::VectorPointerScreen ptr;
        ptr.screen_pos = pos;
        surface.begin(nullptr, ImVec2(0, 0), ImVec2(200, 200), ImVec2(0, 0), ptr);
        caliper_ui::StrokeOptions sopts;
        sopts.join = caliper_ui::LineJoin::Bevel;
        sopts.cap = caliper_ui::LineCap::Butt;
        sopts.hit_padding = pad;
        sopts.id = "bevel";
        const bool hit = surface.polyline_stroked(pts, closed, IM_COL32(255, 255, 255, 255), 10.0f, sopts);
        surface.finish();
        return hit;
    };
    // (103.5, 46.5) is 1.414 px outside bevel diagonal: misses at pad=0, hits at pad=3.
    CHECK_FALSE(probe_bevel(corner90, false, 0.0f, ImVec2(103.5f, 46.5f)));
    CHECK(probe_bevel(corner90, false, 3.0f, ImVec2(103.5f, 46.5f)));
    // Miter tip (105, 45) is 3.535 px outside bevel diagonal: still misses at pad=3.
    CHECK_FALSE(probe_bevel(corner90, false, 3.0f, ImVec2(105.0f, 45.0f)));
    // Same behavior for closed Bevel contour.
    CHECK_FALSE(probe_bevel(closed_box, true, 0.0f, ImVec2(103.5f, 46.5f)));
    CHECK(probe_bevel(closed_box, true, 3.0f, ImVec2(103.5f, 46.5f)));
    CHECK_FALSE(probe_bevel(closed_box, true, 3.0f, ImVec2(105.0f, 45.0f)));
}

TEST_CASE("ui_vector: VectorCheckpoint and rewind_to rollback of ImDrawList, stacks, paths, and live_hit_id") {
    HeadlessVectorImGui env(true);

    // 1. Mid-frame checkpoint rolls back flushed geometry (including VtxOffset splits),
    //    unbalanced clip/texture pushes, transforms, paths, telemetry, and live_hit_id_.
    {
        ImDrawList* dl = env.begin_window();
        const int base_clip_depth = dl->_ClipRectStack.Size;
        const int base_tex_depth = dl->_TextureStack.Size;

        caliper_ui::VectorSurface surface;
        caliper_ui::VectorPointerScreen ptr;
        ptr.screen_pos = ImVec2(50.0f, 50.0f);
        surface.begin(dl, ImVec2(0, 0), ImVec2(800, 600), ImVec2(10, 20), ptr);

        caliper_ui::FillOptions before_opts;
        before_opts.id = "before";
        before_opts.anti_aliased = false;
        CHECK(surface.rect_filled(0.0f, 0.0f, 100.0f, 100.0f, IM_COL32(255, 255, 255, 255), before_opts));
        CHECK(surface.live_hit_id() == "before");

        REQUIRE(surface.push_transform());
        surface.translate(15.0f, 25.0f);
        surface.begin_path();
        REQUIRE(surface.move_to(0.0f, 0.0f));
        REQUIRE(surface.line_to(20.0f, 0.0f));

        const caliper_ui::VectorCheckpoint cp = surface.checkpoint();
        const int cp_vtx = dl->VtxBuffer.Size;
        const int cp_idx = dl->IdxBuffer.Size;
        const int cp_cmd = dl->CmdBuffer.Size;
        const unsigned int cp_tail_elems = dl->CmdBuffer.back().ElemCount;
        const unsigned int cp_vtx_cur = dl->_VtxCurrentIdx;
        const int cp_clips = dl->_ClipRectStack.Size;
        const int cp_texs = dl->_TextureStack.Size;
        const std::size_t cp_prims = surface.primitives_emitted();
        const std::size_t cp_verts = surface.vertices_emitted();
        const std::size_t cp_tris = surface.triangles_emitted();
        const ImVec2 cp_probe_screen = surface.to_screen(1.0f, 2.0f);

        // Emit > 70,000 vertices after checkpoint to trigger VtxBuffer reallocation and VtxOffset split.
        REQUIRE(surface.push_transform());
        surface.scale(2.0f, 3.0f);
        caliper_ui::FillOptions after_opts;
        after_opts.id = "after";
        after_opts.anti_aliased = true;
        for (int i = 0; i < 6000; ++i)
            surface.rect_filled(0.0f, 0.0f, 30.0f, 30.0f, IM_COL32(100, 180, 255, 255), after_opts);
        CHECK(dl->VtxBuffer.Size > cp_vtx + 65536);
        CHECK(dl->CmdBuffer.Size > cp_cmd);
        CHECK(surface.live_hit_id() == "after");

        // Mutate path, inject an error, and push unbalanced clip and texture entries onto dl.
        surface.begin_path();
        REQUIRE(surface.move_to(5.0f, 5.0f));
        REQUIRE(surface.line_to(10.0f, 10.0f));
        REQUIRE(surface.line_to(15.0f, 5.0f));
        CHECK_FALSE(surface.move_to(std::numeric_limits<float>::quiet_NaN(), 0.0f));
        CHECK(surface.has_error());
        dl->PushClipRect(ImVec2(5, 5), ImVec2(50, 50), true);
        dl->PushTexture(ImTextureRef(static_cast<ImTextureID>(77)));
        CHECK(dl->_ClipRectStack.Size == cp_clips + 1);
        CHECK(dl->_TextureStack.Size == cp_texs + 1);

        // Rewind everything cleanly to cp.
        surface.rewind_to(cp);
        CHECK(surface.active());
        CHECK(dl->VtxBuffer.Size == cp_vtx);
        CHECK(dl->IdxBuffer.Size == cp_idx);
        CHECK(dl->CmdBuffer.Size == cp_cmd);
        CHECK(dl->CmdBuffer.back().ElemCount == cp_tail_elems);
        CHECK(dl->_VtxCurrentIdx == cp_vtx_cur);
        CHECK(dl->_ClipRectStack.Size == cp_clips);
        CHECK(dl->_TextureStack.Size == cp_texs);
        if (dl->VtxBuffer.Data != nullptr) {
            CHECK(dl->_VtxWritePtr == dl->VtxBuffer.Data + dl->VtxBuffer.Size);
        }
        if (dl->IdxBuffer.Data != nullptr) {
            CHECK(dl->_IdxWritePtr == dl->IdxBuffer.Data + dl->IdxBuffer.Size);
        }
        CHECK(surface.live_hit_id() == "before");
        CHECK(surface.primitives_emitted() == cp_prims);
        CHECK(surface.vertices_emitted() == cp_verts);
        CHECK(surface.triangles_emitted() == cp_tris);
        CHECK(surface.transform_depth() == 1);
        CHECK(surface.path_subpath_count() == 1);
        CHECK(surface.path_point_count() == 2);
        CHECK_FALSE(surface.has_error());
        const ImVec2 restored_screen = surface.to_screen(1.0f, 2.0f);
        CHECK_NEAR(restored_screen.x, cp_probe_screen.x, 1e-4f);
        CHECK_NEAR(restored_screen.y, cp_probe_screen.y, 1e-4f);

        // Subsequent drawing after rewind_to appends cleanly with valid indices.
        caliper_ui::FillOptions rec_opts;
        rec_opts.id = "recovered";
        rec_opts.anti_aliased = false;
        CHECK(surface.rect_filled(0.0f, 0.0f, 100.0f, 100.0f, IM_COL32(80, 220, 120, 255), rec_opts));
        for (int c = 0; c < dl->CmdBuffer.Size; ++c) {
            const ImDrawCmd& cmd = dl->CmdBuffer[c];
            REQUIRE(cmd.IdxOffset + cmd.ElemCount <= static_cast<unsigned int>(dl->IdxBuffer.Size));
            if (cmd.ElemCount == 0)
                continue;
            const unsigned int local_limit = static_cast<unsigned int>(dl->VtxBuffer.Size) - cmd.VtxOffset;
            for (unsigned int k = 0; k < cmd.ElemCount; ++k)
                CHECK(dl->IdxBuffer[static_cast<int>(cmd.IdxOffset + k)] < local_limit);
        }
        CHECK(surface.finish() == "recovered");
        CHECK(surface.live_hit_id().empty());
        CHECK(dl->_ClipRectStack.Size == base_clip_depth);
        CHECK(dl->_TextureStack.Size == base_tex_depth);
        env.end_window();
    }

    // 2. External clip pop before unwind() does not underflow _ClipRectStack, and unwind() clears live_hit_id_.
    {
        ImDrawList* dl = env.begin_window();
        const int base_clip_depth = dl->_ClipRectStack.Size;
        caliper_ui::VectorSurface surface;
        caliper_ui::VectorPointerScreen ptr;
        ptr.screen_pos = ImVec2(30.0f, 30.0f);
        surface.begin(dl, ImVec2(0, 0), ImVec2(200, 200), ImVec2(0, 0), ptr);
        caliper_ui::FillOptions fopts;
        fopts.id = "hit_before_unwind";
        CHECK(surface.rect_filled(0.0f, 0.0f, 100.0f, 100.0f, IM_COL32(255, 255, 255, 255), fopts));
        CHECK(surface.live_hit_id() == "hit_before_unwind");

        // Simulate host UiCheckpoint popping the clip stack before VectorSurface::unwind().
        dl->PopClipRect();
        CHECK(dl->_ClipRectStack.Size == base_clip_depth);
        surface.unwind();
        CHECK_FALSE(surface.active());
        CHECK(surface.live_hit_id().empty());
        CHECK(dl->_ClipRectStack.Size == base_clip_depth);
        env.end_window();
    }

    // 3. Checkpoint taken before begin() rolls back the entire frame when rewound.
    {
        ImDrawList* dl = env.begin_window();
        const int vtx_before = dl->VtxBuffer.Size;
        const int idx_before = dl->IdxBuffer.Size;
        const int clip_before = dl->_ClipRectStack.Size;
        caliper_ui::VectorSurface surface;
        const caliper_ui::VectorCheckpoint pre_cp = surface.checkpoint();
        caliper_ui::VectorPointerScreen ptr;
        ptr.screen_pos = ImVec2(25.0f, 25.0f);
        surface.begin(dl, ImVec2(0, 0), ImVec2(200, 200), ImVec2(0, 0), ptr);
        caliper_ui::FillOptions fopts;
        fopts.id = "rolled_back";
        CHECK(surface.rect_filled(0.0f, 0.0f, 80.0f, 80.0f, IM_COL32(255, 255, 255, 255), fopts));
        CHECK(dl->VtxBuffer.Size > vtx_before);

        surface.rewind_to(pre_cp);
        CHECK_FALSE(surface.active());
        CHECK(dl->VtxBuffer.Size == vtx_before);
        CHECK(dl->IdxBuffer.Size == idx_before);
        CHECK(dl->_ClipRectStack.Size == clip_before);
        CHECK(surface.live_hit_id().empty());
        CHECK(surface.primitives_emitted() == 0);
        env.end_window();
    }
}

TEST_CASE("ui_vector: transform overflow, huge stroke/miter, collinear stroke hits, extreme arcs/beziers, and begin sanitization") {
    HeadlessVectorImGui env(true);
    const float nan_f = std::numeric_limits<float>::quiet_NaN();
    const float inf_f = std::numeric_limits<float>::infinity();

    // 1. Chained transform overflow (scale(1e25, 1e25) x2, rotate, scale(0, 0), draw_text, stroke)
    //    and Affine2D::scale_metric() float overflow guard.
    {
        caliper_ui::Affine2D huge_m{3.4e38f, 3.4e38f, 3.4e38f, 3.4e38f, 0.0f, 0.0f};
        const float sm = huge_m.scale_metric();
        CHECK(std::isfinite(sm));
        CHECK(sm == 0.0f);

        ImDrawList* dl = env.begin_window();
        caliper_ui::VectorSurface surface;
        caliper_ui::VectorPointerScreen ptr;
        surface.begin(dl, ImVec2(0, 0), ImVec2(600, 400), ImVec2(0, 0), ptr);

        surface.scale(1e25f, 1e25f);
        CHECK_FALSE(surface.has_error());
        CHECK_NEAR(surface.current_transform().a, 1e25f, 1e19f);

        // Second scale(1e25, 1e25) would overflow to +Inf -> must leave matrix unchanged and record error.
        surface.scale(1e25f, 1e25f);
        CHECK(surface.has_error());
        CHECK(std::isfinite(surface.current_transform().a));
        CHECK(std::isfinite(surface.current_transform().d));
        CHECK_NEAR(surface.current_transform().a, 1e25f, 1e19f);
        surface.clear_error();

        // Subsequent rotate and zero scale stay 100% finite (no Inf * 0 NaN).
        surface.rotate(0.5f);
        CHECK(std::isfinite(surface.current_transform().a));
        CHECK(std::isfinite(surface.current_transform().b));
        CHECK(std::isfinite(surface.current_transform().c));
        CHECK(std::isfinite(surface.current_transform().d));
        surface.scale(0.0f, 0.0f);
        CHECK(std::isfinite(surface.current_transform().a));
        CHECK(std::isfinite(surface.current_transform().d));

        // Large finite scale(1e30, 1e30) with stroke and draw_text emits zero non-finite vertices.
        surface.reset_transform();
        surface.scale(1e30f, 1e30f);
        const int v0 = dl->VtxBuffer.Size;
        surface.line(10.0f, 10.0f, 50.0f, 10.0f, IM_COL32(255, 255, 255, 255), 2.0f);
        surface.draw_text(10.0f, 10.0f, "BIG", IM_COL32(255, 255, 255, 255));
        CHECK(all_emitted_vertices_finite(dl, v0));

        surface.finish();
        env.end_window();
    }

    // 2. Large-width miter stroke (width = 2e38f), huge_square stroke, and huge hit_padding (MINOR-1).
    {
        ImDrawList* dl = env.begin_window();
        caliper_ui::VectorSurface surface;
        caliper_ui::VectorPointerScreen ptr;
        ptr.screen_pos = ImVec2(100.0f, 50.0f);
        surface.begin(dl, ImVec2(0, 0), ImVec2(400, 400), ImVec2(0, 0), ptr);

        const int v0 = dl->VtxBuffer.Size;
        const std::vector<ImVec2> bend = {
            ImVec2(20.0f, 50.0f),
            ImVec2(100.0f, 50.0f),
            ImVec2(100.0f, 130.0f),
        };
        caliper_ui::StrokeOptions sopts;
        sopts.join = caliper_ui::LineJoin::Miter;
        sopts.miter_limit = 4.0f;
        sopts.id = "huge_miter";
        for (bool aa : {false, true}) {
            sopts.anti_aliased = aa;
            surface.polyline_stroked(bend, false, IM_COL32(255, 255, 255, 255), 2e38f, sopts);
        }
        CHECK(all_emitted_vertices_finite(dl, v0));

        // Large width + large hit_padding with miter_limit == 1.0f must stay finite in hit_test_stroke.
        sopts.miter_limit = 1.0f;
        sopts.hit_padding = 2e38f;
        CHECK(surface.polyline_stroked(bend, false, IM_COL32(255, 255, 255, 255), 3e38f, sopts));
        CHECK(all_emitted_vertices_finite(dl, v0));

        // huge_square (+/- 2e38f) stroked with width = 1e37f across joins and caps.
        const std::vector<ImVec2> huge_square = {
            ImVec2(-2e38f, -2e38f),
            ImVec2(2e38f, -2e38f),
            ImVec2(2e38f, 2e38f),
            ImVec2(-2e38f, 2e38f),
        };
        for (caliper_ui::LineJoin j : {
                 caliper_ui::LineJoin::Miter,
                 caliper_ui::LineJoin::Bevel,
                 caliper_ui::LineJoin::Round}) {
            for (caliper_ui::LineCap c : {
                     caliper_ui::LineCap::Butt,
                     caliper_ui::LineCap::Square,
                     caliper_ui::LineCap::Round}) {
                caliper_ui::StrokeOptions hs_opts;
                hs_opts.join = j;
                hs_opts.cap = c;
                hs_opts.anti_aliased = true;
                surface.polyline_stroked(huge_square, false, IM_COL32(255, 255, 255, 255), 1e37f, hs_opts);
            }
        }
        CHECK(all_emitted_vertices_finite(dl, v0));
        surface.finish();
        env.end_window();
    }

    // 3. Hollow stroked polygon with collinear edge midpoint & 180-degree hairpin empty-space hit tests.
    {
        const std::vector<ImVec2> hollow_rect = {
            ImVec2(0.0f, 0.0f),
            ImVec2(50.0f, 0.0f),  // Straight collinear midpoint on top edge.
            ImVec2(100.0f, 0.0f),
            ImVec2(100.0f, 100.0f),
            ImVec2(0.0f, 100.0f),
        };
        for (caliper_ui::LineJoin join : {
                 caliper_ui::LineJoin::Miter,
                 caliper_ui::LineJoin::Bevel,
                 caliper_ui::LineJoin::Round}) {
            // Empty center (50, 50) directly below collinear vertex (50, 0) must MISS.
            {
                caliper_ui::VectorSurface surface;
                caliper_ui::VectorPointerScreen ptr;
                ptr.screen_pos = ImVec2(50.0f, 50.0f);
                surface.begin(nullptr, ImVec2(0, 0), ImVec2(200, 200), ImVec2(0, 0), ptr);
                caliper_ui::StrokeOptions sopts;
                sopts.join = join;
                sopts.id = "hollow";
                CHECK_FALSE(surface.polyline_stroked(hollow_rect, true, IM_COL32(255, 255, 255, 255), 4.0f, sopts));
                surface.finish();
            }
            // Point on the edge at (50, 0) must HIT.
            {
                caliper_ui::VectorSurface surface;
                caliper_ui::VectorPointerScreen ptr;
                ptr.screen_pos = ImVec2(50.0f, 0.0f);
                surface.begin(nullptr, ImVec2(0, 0), ImVec2(200, 200), ImVec2(0, 0), ptr);
                caliper_ui::StrokeOptions sopts;
                sopts.join = join;
                sopts.id = "hollow";
                CHECK(surface.polyline_stroked(hollow_rect, true, IM_COL32(255, 255, 255, 255), 4.0f, sopts));
                surface.finish();
            }
        }

        // 180-degree hairpin: points along normal line x = 100 far outside stroke must MISS.
        const std::vector<ImVec2> hairpin = {
            ImVec2(20.0f, 50.0f),
            ImVec2(100.0f, 50.0f),
            ImVec2(20.0f, 50.0f),
        };
        for (caliper_ui::LineJoin join : {
                 caliper_ui::LineJoin::Miter,
                 caliper_ui::LineJoin::Bevel,
                 caliper_ui::LineJoin::Round}) {
            caliper_ui::VectorSurface surface;
            caliper_ui::VectorPointerScreen ptr;
            ptr.screen_pos = ImVec2(100.0f, 100.0f);
            surface.begin(nullptr, ImVec2(0, 0), ImVec2(200, 200), ImVec2(0, 0), ptr);
            caliper_ui::StrokeOptions sopts;
            sopts.join = join;
            sopts.id = "hairpin";
            CHECK_FALSE(surface.polyline_stroked(hairpin, false, IM_COL32(255, 255, 255, 255), 10.0f, sopts));
            surface.finish();
        }

        // Concave outer with a reflex vertex at (20, 50) strictly left of hole's rightmost vertex (60, 50)
        // on the same horizontal line y = 50: hole bridging must ignore the left reflex vertex.
        {
            ImDrawList* dl = env.begin_window();
            caliper_ui::VectorSurface surface;
            caliper_ui::VectorPointerScreen ptr;
            ptr.screen_pos = ImVec2(50.0f, 50.0f);  // Inside hole -> miss.
            surface.begin(dl, ImVec2(0, 0), ImVec2(200, 200), ImVec2(0, 0), ptr);

            surface.begin_path();
            // Outer C-like contour: [0,100]^2 with left indentation (0,30)->(20,50)->(0,70), area = 10000 - 400 = 9600.
            surface.move_to(0.0f, 0.0f);
            surface.line_to(100.0f, 0.0f);
            surface.line_to(100.0f, 100.0f);
            surface.line_to(0.0f, 100.0f);
            surface.line_to(0.0f, 70.0f);
            surface.line_to(20.0f, 50.0f);  // Reflex vertex strictly left of M = (60, 50) on y = 50.
            surface.line_to(0.0f, 30.0f);
            surface.close_path();
            // Hole diamond centered at (50, 50) with rightmost vertex M = (60, 50), area = 200.
            surface.move_to(60.0f, 50.0f);
            surface.line_to(50.0f, 40.0f);
            surface.line_to(40.0f, 50.0f);
            surface.line_to(50.0f, 60.0f);
            surface.close_path();

            const int v0 = dl->VtxBuffer.Size;
            const int i0 = dl->IdxBuffer.Size;
            caliper_ui::FillOptions fopts;
            fopts.rule = caliper_ui::FillRule::EvenOdd;
            fopts.anti_aliased = false;
            fopts.id = "concave_hole";
            CHECK_FALSE(surface.fill(IM_COL32(255, 255, 255, 255), fopts));
            CHECK_NEAR(emitted_triangle_area(dl, v0, i0), 9400.0, 1.0);
            CHECK_FALSE(any_emitted_triangle_contains(dl, v0, i0, ImVec2(50.0f, 50.0f)));
            surface.finish();
            env.end_window();
        }
    }

    // 4. Extreme arc_to angles (-3e38f..3e38f both directions) and huge-coordinate Bezier flattening.
    {
        ImDrawList* dl = env.begin_window();
        caliper_ui::VectorSurface surface;
        caliper_ui::VectorPointerScreen ptr;
        surface.begin(dl, ImVec2(0, 0), ImVec2(400, 400), ImVec2(0, 0), ptr);

        const int v0 = dl->VtxBuffer.Size;
        for (bool ccw : {false, true}) {
            surface.begin_path();
            CHECK(surface.arc_to(100.0f, 100.0f, 30.0f, -3e38f, 3e38f, ccw));
            CHECK_FALSE(surface.has_error());
            CHECK(surface.path_point_count() >= 8);
            surface.stroke(IM_COL32(255, 255, 255, 255), 2.0f);

            surface.begin_path();
            CHECK(surface.arc_to(100.0f, 100.0f, 30.0f, 3e38f, -3e38f, ccw));
            CHECK_FALSE(surface.has_error());
            CHECK(surface.path_point_count() >= 8);
            surface.stroke(IM_COL32(255, 255, 255, 255), 2.0f);
        }

        // Huge-coordinate Bezier flattening stays finite and collinear huge curve does not over-subdivide.
        surface.begin_path();
        REQUIRE(surface.move_to(2e38f, 2e38f));
        CHECK(surface.quad_to(2e38f, 2e38f, 2e38f, 2e38f));
        CHECK(surface.path_point_count() == 2);

        surface.begin_path();
        REQUIRE(surface.move_to(-2e38f, 2e38f));
        CHECK(surface.quad_to(0.0f, -2e38f, 2e38f, 2e38f));
        CHECK_FALSE(surface.has_error());
        surface.stroke(IM_COL32(255, 255, 255, 255), 2.0f);

        CHECK_FALSE(surface.bezier_cubic(
            -2e38f, 2e38f, -1e38f, -2e38f, 1e38f, -2e38f, 2e38f, 2e38f,
            IM_COL32(255, 255, 255, 255), 2.0f));
        CHECK_FALSE(surface.has_error());
        CHECK(all_emitted_vertices_finite(dl, v0));
        surface.finish();
        env.end_window();
    }

    // 5. begin() with NaN/Inf clip bounds or origin, and rect_*/rounded_rect_* x + w overflow.
    {
        ImDrawList* dl = env.begin_window();
        const int clip_depth = dl->_ClipRectStack.Size;
        caliper_ui::VectorSurface surface;
        caliper_ui::VectorPointerScreen ptr;
        ptr.screen_pos = ImVec2(10.0f, 10.0f);
        surface.begin(dl, ImVec2(nan_f, 0.0f), ImVec2(100.0f, inf_f), ImVec2(inf_f, nan_f), ptr);
        CHECK_FALSE(surface.pointer_inside_clip());
        CHECK(std::isfinite(surface.current_transform().tx));
        CHECK(std::isfinite(surface.current_transform().ty));
        const ImVec4 pushed_clip = dl->_ClipRectStack.back();
        CHECK(std::isfinite(pushed_clip.x));
        CHECK(std::isfinite(pushed_clip.y));
        CHECK(std::isfinite(pushed_clip.z));
        CHECK(std::isfinite(pushed_clip.w));

        const int v0 = dl->VtxBuffer.Size;
        CHECK_FALSE(surface.rect_filled(3e38f, 0.0f, 2e38f, 10.0f, IM_COL32(255, 255, 255, 255)));
        CHECK_FALSE(surface.rect_stroked(3e38f, 0.0f, 2e38f, 10.0f, IM_COL32(255, 255, 255, 255), 2.0f));
        CHECK_FALSE(surface.rounded_rect_filled(3e38f, 0.0f, 2e38f, 10.0f, 4.0f, IM_COL32(255, 255, 255, 255)));
        CHECK_FALSE(surface.rounded_rect_stroked(3e38f, 0.0f, 2e38f, 10.0f, 4.0f, IM_COL32(255, 255, 255, 255), 2.0f));
        CHECK(surface.primitives_emitted() == 0);
        CHECK(dl->VtxBuffer.Size == v0);

        surface.finish();
        CHECK(dl->_ClipRectStack.Size == clip_depth);
        env.end_window();
    }
}

TEST_CASE("ui_vector: custom font texture, long-text batching, huge font_size, path curve edge cases, 16384-vertex fill budget, and quota guards") {
    const float nan_f = std::numeric_limits<float>::quiet_NaN();
    const float inf_f = std::numeric_limits<float>::infinity();

    // 1. draw_text with custom font atlas texture, crossing kBatchVerticesMax (with and without AllowVtxOffset),
    //    huge font_size/align, and 1-byte truncated 3/4-byte UTF-8 lead bytes.
    {
        HeadlessVectorImGui env(true);
        ImDrawList* dl = env.begin_window();
        caliper_ui::VectorSurface surface;
        caliper_ui::VectorPointerScreen ptr;
        surface.begin(dl, ImVec2(0, 0), ImVec2(1280, 720), ImVec2(0, 0), ptr);

        ImFontAtlas custom_atlas;
        ImFont* custom_font = custom_atlas.AddFontDefault();
        unsigned char* pixels = nullptr;
        int w = 0;
        int h = 0;
        custom_atlas.GetTexDataAsRGBA32(&pixels, &w, &h);
        custom_atlas.SetTexID(static_cast<ImTextureID>(42));

        const int tex_depth_before = dl->_TextureStack.Size;
        const int cmd_before = dl->CmdBuffer.Size;
        caliper_ui::TextOptions custom_opts;
        custom_opts.font = custom_font;
        custom_opts.font_size = 16.0f;
        surface.draw_text(20.0f, 20.0f, "CUSTOM", IM_COL32(255, 255, 255, 255), custom_opts);
        CHECK(dl->_TextureStack.Size == tex_depth_before);
        bool saw_custom_tex = false;
        for (int c = cmd_before - 1; c < dl->CmdBuffer.Size; ++c) {
            if (c >= 0 && dl->CmdBuffer[c].ElemCount > 0 &&
                dl->CmdBuffer[c].GetTexID() == static_cast<ImTextureID>(42)) {
                saw_custom_tex = true;
            }
        }
        CHECK(saw_custom_tex);

        // Long text (14,000 glyphs -> 56,000 vertices > kBatchVerticesMax = 49,152) with AllowVtxOffset.
        const std::string long_text(14000, 'A');
        const int v_long = dl->VtxBuffer.Size;
        caliper_ui::TextOptions long_opts;
        long_opts.font_size = 13.0f;
        surface.draw_text(0.0f, 40.0f, long_text, IM_COL32(255, 255, 255, 255), long_opts);
        CHECK(dl->VtxBuffer.Size - v_long == 56000);
        CHECK(all_emitted_vertices_finite(dl, v_long));
        for (int c = 0; c < dl->CmdBuffer.Size; ++c) {
            const ImDrawCmd& cmd = dl->CmdBuffer[c];
            if (cmd.ElemCount == 0)
                continue;
            const unsigned int local_limit = static_cast<unsigned int>(dl->VtxBuffer.Size) - cmd.VtxOffset;
            for (unsigned int k = 0; k < cmd.ElemCount; ++k) {
                const unsigned int idx = dl->IdxBuffer[static_cast<int>(cmd.IdxOffset + k)];
                CHECK(idx < local_limit);
                CHECK(idx < 65536u);
            }
        }

        // Huge font_size and huge align_x emit zero non-finite vertices and leave texture stack balanced.
        const int v_huge = dl->VtxBuffer.Size;
        caliper_ui::TextOptions huge_opts;
        huge_opts.font_size = 1e38f;
        surface.draw_text(10.0f, 10.0f, "HUGE", IM_COL32(255, 255, 255, 255), huge_opts);
        caliper_ui::TextOptions huge_align_opts;
        huge_align_opts.font_size = 20.0f;
        huge_align_opts.align_x = 1e38f;
        huge_align_opts.align_y = 1e38f;
        surface.draw_text(10.0f, 10.0f, "ALIGN", IM_COL32(255, 255, 255, 255), huge_align_opts);
        CHECK(all_emitted_vertices_finite(dl, v_huge));
        CHECK(dl->_TextureStack.Size == tex_depth_before);

        // 1-byte truncated 3-byte and 4-byte UTF-8 leads (tests safe end - p bounds).
        for (std::string_view bad : {std::string_view("\xE2", 1), std::string_view("\xF0", 1)}) {
            const ImVec2 m = surface.measure_text(bad, long_opts);
            CHECK(std::isfinite(m.x));
            CHECK(std::isfinite(m.y));
            surface.draw_text(10.0f, 100.0f, bad, IM_COL32(255, 255, 255, 255), long_opts);
        }
        CHECK(all_emitted_vertices_finite(dl, v_huge));

        surface.finish();
        env.end_window();
    }

    // Long text crossing kBatchVerticesMax without AllowVtxOffset clamps safely below 65,536.
    {
        HeadlessVectorImGui env(false);
        ImDrawList* dl = env.begin_window();
        REQUIRE((dl->Flags & ImDrawListFlags_AllowVtxOffset) == 0);
        caliper_ui::VectorSurface surface;
        caliper_ui::VectorPointerScreen ptr;
        surface.begin(dl, ImVec2(0, 0), ImVec2(1280, 720), ImVec2(0, 0), ptr);

        const std::string very_long_text(18000, 'A');  // 72,000 attempted vertices.
        caliper_ui::TextOptions topts;
        topts.font_size = 13.0f;
        surface.draw_text(0.0f, 20.0f, very_long_text, IM_COL32(255, 255, 255, 255), topts);
        CHECK(dl->VtxBuffer.Size <= 65535);
        CHECK(dl->_VtxCurrentIdx <= 65535u);
        for (int c = 0; c < dl->CmdBuffer.Size; ++c) {
            const ImDrawCmd& cmd = dl->CmdBuffer[c];
            CHECK(cmd.VtxOffset == 0u);
            for (unsigned int k = 0; k < cmd.ElemCount; ++k) {
                const unsigned int idx = dl->IdxBuffer[static_cast<int>(cmd.IdxOffset + k)];
                CHECK(idx < static_cast<unsigned int>(dl->VtxBuffer.Size));
                CHECK(idx < 65536u);
            }
        }
        surface.finish();
        env.end_window();
    }

    // 2. quad_to / cubic_to / arc_to on empty path, after close_path(), transform overflow, and mid-curve point cap.
    {
        caliper_ui::VectorSurface surface;
        caliper_ui::VectorPointerScreen ptr;
        surface.begin(nullptr, ImVec2(0, 0), ImVec2(400, 400), ImVec2(0, 0), ptr);

        // On empty path.
        surface.begin_path();
        CHECK(surface.quad_to(10.0f, 20.0f, 50.0f, 20.0f));
        CHECK(surface.path_subpath_count() == 1);
        CHECK(surface.path_point_count() == 2);

        surface.begin_path();
        CHECK(surface.cubic_to(10.0f, 20.0f, 30.0f, 0.0f, 50.0f, 20.0f));
        CHECK(surface.path_subpath_count() == 1);
        CHECK(surface.path_point_count() >= 2);

        surface.begin_path();
        CHECK(surface.arc_to(50.0f, 50.0f, 20.0f, 0.0f, kHalfPi, false));
        CHECK(surface.path_subpath_count() == 1);
        CHECK(surface.path_point_count() >= 2);

        // After close_path(): starts a new subpath cleanly.
        surface.begin_path();
        REQUIRE(surface.move_to(0.0f, 0.0f));
        REQUIRE(surface.line_to(20.0f, 0.0f));
        REQUIRE(surface.line_to(20.0f, 20.0f));
        REQUIRE(surface.close_path());
        CHECK(surface.quad_to(40.0f, 0.0f, 60.0f, 20.0f));
        CHECK(surface.path_subpath_count() == 2);
        REQUIRE(surface.close_path());
        CHECK(surface.cubic_to(10.0f, 30.0f, 30.0f, 30.0f, 40.0f, 0.0f));
        CHECK(surface.path_subpath_count() == 3);
        REQUIRE(surface.close_path());
        CHECK(surface.arc_to(100.0f, 100.0f, 15.0f, 0.0f, kHalfPi, false));
        CHECK(surface.path_subpath_count() == 4);

        // Overflowing transformed control points in quad_to/cubic_to leave subpaths_ unchanged.
        REQUIRE(surface.push_transform());
        surface.scale(1e20f, 1e20f);
        const std::size_t subs_before = surface.path_subpath_count();
        const std::size_t pts_before = surface.path_point_count();
        CHECK_FALSE(surface.quad_to(1e25f, 0.0f, 1.0f, 1.0f));
        CHECK(surface.has_error());
        CHECK(surface.path_subpath_count() == subs_before);
        CHECK(surface.path_point_count() == pts_before);
        surface.clear_error();
        CHECK_FALSE(surface.cubic_to(1.0f, 1.0f, 1e25f, 0.0f, 2.0f, 2.0f));
        CHECK(surface.has_error());
        CHECK(surface.path_subpath_count() == subs_before);
        CHECK(surface.path_point_count() == pts_before);
        surface.clear_error();
        REQUIRE(surface.pop_transform());

        // Hitting kVectorPathPointsMax mid-curve fails cleanly without exceeding cap.
        auto test_curve_cap = [&](auto&& fn) {
            surface.clear_error();
            surface.begin_path();
            REQUIRE(surface.move_to(0.0f, 0.0f));
            for (std::size_t i = 1; i < caliper_ui::vector_limits::kVectorPathPointsMax - 3; ++i)
                REQUIRE(surface.line_to(static_cast<float>(i % 100), static_cast<float>(i / 100)));
            CHECK_FALSE(fn());
            CHECK(surface.has_error());
            CHECK(surface.path_point_count() <= caliper_ui::vector_limits::kVectorPathPointsMax);
        };
        test_curve_cap([&]() { return surface.quad_to(200.0f, -200.0f, 400.0f, 200.0f); });
        test_curve_cap([&]() { return surface.cubic_to(0.0f, -300.0f, 400.0f, 300.0f, 400.0f, 0.0f); });
        test_curve_cap([&]() { return surface.arc_to(100.0f, 100.0f, 100.0f, 0.0f, 2.0f * kPi, false); });

        surface.finish();
    }

    // 3. Bounded-time triangulation on a 16,384-vertex self-intersecting polygon (< 100 ms).
    {
        HeadlessVectorImGui env(true);
        ImDrawList* dl = env.begin_window();
        caliper_ui::VectorSurface surface;
        caliper_ui::VectorPointerScreen ptr;
        surface.begin(dl, ImVec2(0, 0), ImVec2(800, 600), ImVec2(0, 0), ptr);

        constexpr std::size_t kN = caliper_ui::vector_limits::kVectorPathPointsMax;
        std::vector<ImVec2> adversarial;
        adversarial.reserve(kN);
        for (std::size_t i = 0; i < kN; ++i) {
            // Multi-winding self-intersecting star with thousands of reflex vertices.
            const double angle = (static_cast<double>(i) * 23.0 * 2.0 * static_cast<double>(kPi)) /
                                 static_cast<double>(kN);
            const double r = (i % 2 == 0) ? 200.0 : 40.0;
            adversarial.emplace_back(
                static_cast<float>(300.0 + r * std::cos(angle)),
                static_cast<float>(300.0 + r * std::sin(angle)));
        }

        const int v0 = dl->VtxBuffer.Size;
        caliper_ui::FillOptions fopts;
        fopts.anti_aliased = false;
        const auto t0 = std::chrono::steady_clock::now();
        surface.polygon_filled(adversarial, IM_COL32(255, 180, 80, 255), fopts);
        const auto t1 = std::chrono::steady_clock::now();
        const double elapsed_ms =
            std::chrono::duration<double, std::milli>(t1 - t0).count();
        CHECK(elapsed_ms < 100.0);
        CHECK(surface.triangles_emitted() > 0);
        CHECK(all_emitted_vertices_finite(dl, v0));

        surface.finish();
        env.end_window();
    }

    // 4. emit_fill 1-point and 2-point quota checks + *_stroked / bezier_* invalid width checks.
    {
        caliper_ui::VectorSurface surface;
        caliper_ui::VectorPointerScreen ptr;
        ptr.screen_pos = ImVec2(50.0f, 12.0f);
        surface.begin(nullptr, ImVec2(0, 0), ImVec2(200, 200), ImVec2(0, 0), ptr);

        // 1-point subpath fill burns zero quota (even with hit_padding > 0).
        surface.begin_path();
        REQUIRE(surface.move_to(50.0f, 10.0f));
        caliper_ui::FillOptions fopts;
        fopts.id = "pt1";
        fopts.hit_padding = 0.0f;
        CHECK_FALSE(surface.fill(IM_COL32(255, 255, 255, 255), fopts));
        fopts.hit_padding = 5.0f;
        CHECK_FALSE(surface.fill(IM_COL32(255, 255, 255, 255), fopts));
        CHECK(surface.primitives_emitted() == 0);

        // 2-point subpath fill with hit_padding == 0 burns zero quota; with hit_padding > 0 hits and consumes 1.
        REQUIRE(surface.line_to(90.0f, 10.0f));
        fopts.id = "pt2";
        fopts.hit_padding = 0.0f;
        CHECK_FALSE(surface.fill(IM_COL32(255, 255, 255, 255), fopts));
        CHECK(surface.primitives_emitted() == 0);
        fopts.hit_padding = 5.0f;
        CHECK(surface.fill(IM_COL32(255, 255, 255, 255), fopts));
        CHECK(surface.primitives_emitted() == 1);
        CHECK(surface.triangles_emitted() == 0);

        // Invalid stroke widths reject early without burning quota or emitting vertices.
        const std::size_t prims_before = surface.primitives_emitted();
        for (float bad_w : {0.0f, -2.0f, nan_f, inf_f, -inf_f}) {
            CHECK_FALSE(surface.rect_stroked(0, 0, 50, 50, IM_COL32(255, 255, 255, 255), bad_w));
            CHECK_FALSE(surface.rounded_rect_stroked(0, 0, 50, 50, 8.0f, IM_COL32(255, 255, 255, 255), bad_w));
            CHECK_FALSE(surface.ellipse_stroked(50, 50, 20, 10, IM_COL32(255, 255, 255, 255), bad_w));
            CHECK_FALSE(surface.bezier_cubic(0, 0, 10, 20, 30, 20, 40, 0, IM_COL32(255, 255, 255, 255), bad_w));
            CHECK_FALSE(surface.bezier_quad(0, 0, 20, 30, 40, 0, IM_COL32(255, 255, 255, 255), bad_w));
        }
        CHECK(surface.primitives_emitted() == prims_before);
        CHECK(surface.vertices_emitted() == 0);
        surface.finish();
    }
}

TEST_CASE("ui_vector: flush submits buffered triangles while preserving active surface, clip rect, and transforms") {
    HeadlessVectorImGui env;
    ImDrawList* dl = env.begin_window();
    REQUIRE(dl != nullptr);
    const int clip_base = dl->_ClipRectStack.Size;

    caliper_ui::VectorSurface surface;
    caliper_ui::VectorPointerScreen ptr;
    surface.begin(dl, ImVec2(0.0f, 0.0f), ImVec2(200.0f, 160.0f), ImVec2(10.0f, 20.0f), ptr);
    REQUIRE(surface.push_transform());
    surface.translate(5.0f, 7.0f);
    surface.scale(2.0f, 2.0f);

    const int vtx_before = dl->VtxBuffer.Size;
    (void)surface.rect_filled(0.0f, 0.0f, 20.0f, 10.0f, IM_COL32(40, 120, 200, 255));
    CHECK_FALSE(surface.has_error());

    surface.flush();
    CHECK(surface.active());
    CHECK(surface.transform_depth() == 1);
    CHECK(dl->_ClipRectStack.Size == clip_base + 1);
    CHECK(dl->VtxBuffer.Size > vtx_before);

    // Calling flush again with an empty batch is a no-op that preserves state.
    const int vtx_after_flush = dl->VtxBuffer.Size;
    surface.flush();
    CHECK(surface.active());
    CHECK(dl->VtxBuffer.Size == vtx_after_flush);

    // Subsequent draw after flush still uses preserved transform and submits cleanly on finish.
    const ImVec2 pt = surface.to_screen(3.0f, 4.0f);
    CHECK(pt.x == doctest::Approx(10.0f + 5.0f + 6.0f));
    CHECK(pt.y == doctest::Approx(20.0f + 7.0f + 8.0f));
    (void)surface.rect_filled(10.0f, 10.0f, 15.0f, 15.0f, IM_COL32(220, 90, 40, 255));
    CHECK_FALSE(surface.has_error());
    surface.finish();
    CHECK_FALSE(surface.active());
    CHECK(dl->_ClipRectStack.Size == clip_base);
    CHECK(dl->VtxBuffer.Size > vtx_after_flush);

    env.end_window();
}
