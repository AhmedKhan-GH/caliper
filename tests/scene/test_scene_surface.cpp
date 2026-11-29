// The scene tests of the surface primitive and the depth offset
// (design/instrument-interface.md, Draw Kinds and Depth Offset).
#include <doctest/doctest.h>

#include "scene/scene.h"

#include "scene/camera.h"
#include "scene_fixtures.h"

#include <algorithm>
#include <cfloat>
#include <cmath>

using namespace caliper_scene;
using namespace scene_fixtures;

namespace {

Aabb box_of(double x, double y, double z, double cx = 0, double cy = 0, double cz = 0) {
    Aabb b;
    b.add({cx - x / 2, cy - y / 2, cz - z / 2});
    b.add({cx + x / 2, cy + y / 2, cz + z / 2});
    return b;
}

// The largest |x/w| and |y/w| over the eight corners of `b` seen by the orbit.
struct Extent {
    double x = 0, y = 0;                         // the largest |x| and |y| in normalised device units
    double x0 = 1e300, x1 = -1e300, y0 = 1e300, y1 = -1e300;   // the picture's extent
};
Extent corner_extent(const Orbit& o, const Aabb& b, double aspect) {
    const Mat4 vp = orbit_projection(o, b, aspect) * orbit_view(o);
    Extent e;
    for (int k = 0; k < 8; ++k) {
        const Vec3 p{(k & 1) ? b.hi[0] : b.lo[0], (k & 2) ? b.hi[1] : b.lo[1], (k & 4) ? b.hi[2] : b.lo[2]};
        double h[4];
        transform_h(vp, p, h);
        REQUIRE(h[3] > 0);
        e.x = std::max(e.x, std::fabs(h[0] / h[3]));
        e.y = std::max(e.y, std::fabs(h[1] / h[3]));
        e.x0 = std::min(e.x0, h[0] / h[3]);
        e.x1 = std::max(e.x1, h[0] / h[3]);
        e.y0 = std::min(e.y0, h[1] / h[3]);
        e.y1 = std::max(e.y1, h[1] / h[3]);
    }
    return e;
}

Orbit z_up_orbit() {
    Orbit o;
    o.up = Axis::PosZ;
    return o;
}

}  // namespace

TEST_CASE("surface: the box fit keeps all eight corners inside the margin, touches it and centres the box") {
    const Aabb boxes[] = {box_of(2, 2, 2, 1, -2, 3), box_of(4, 1, 0.25)};
    // fit_box runs at most 6 passes stopping when |mx| < 1e-4 && |my| < 1e-4
    // (src/host/scene/camera.cpp:256,281), where e.x0 + e.x1 = 2 * mx and e.y0 + e.y1 = 2 * my.
    constexpr double kFitStopCenter = 2.0 * 1e-4;
    // The wide flat box at aspect 2.0 hits the 6-pass cap at deterministic 2 * my.
    constexpr double kFlatAspect2ResidualY = 0.0010460351679758562;
    constexpr double kTol = 64.0 * DBL_EPSILON;
    for (int bi = 0; bi < 2; ++bi) {
        const Aabb& box = boxes[bi];
        for (double aspect : {1.0, 2.0}) {
            ViewCamera v = z_up_orbit();
            const Orbit before = std::get<Orbit>(v);
            fit_box(v, box, aspect);
            const Orbit& o = std::get<Orbit>(v);
            CHECK(o.azimuth == before.azimuth);
            CHECK(o.elevation == before.elevation);
            CHECK(o.up == before.up);
            // The target stays within the box's bounding sphere, moved only to centre its picture.
            const Vec3 c = box.center();
            const Vec3 t{o.target[0], o.target[1], o.target[2]};
            CHECK(length(t - c) <= box.radius());
            const Extent e = corner_extent(o, box, aspect);
            CHECK(std::fabs(e.x0 + e.x1) < kFitStopCenter + kTol);
            if (bi == 1 && aspect == 2.0) {
                CHECK(std::fabs(e.y0 + e.y1) <= kFlatAspect2ResidualY + kTol);
            } else {
                CHECK(std::fabs(e.y0 + e.y1) < kFitStopCenter + kTol);
            }
            const double limit = 1.0 / kBoxFitMargin;
            // IEEE 754 float64 projection round-off against 1 / kBoxFitMargin.
            CHECK(e.x <= limit + kTol * limit);
            CHECK(e.y <= limit + kTol * limit);
            CHECK((std::fabs(e.x - limit) <= kTol * limit || std::fabs(e.y - limit) <= kTol * limit));
        }
    }
}

TEST_CASE("surface: the box fit of a cube works for the other up axes too") {
    const Aabb box = box_of(2, 3, 1);
    constexpr double kTol = 64.0 * DBL_EPSILON;
    const double limit = 1.0 / kBoxFitMargin;
    for (Axis up : {Axis::PosX, Axis::PosY, Axis::PosZ}) {
        ViewCamera v = Orbit{};
        std::get<Orbit>(v).up = up;
        fit_box(v, box, 1.5);
        const Extent e = corner_extent(std::get<Orbit>(v), box, 1.5);
        // IEEE 754 float64 projection round-off against 1 / kBoxFitMargin.
        CHECK(e.x <= limit + kTol * limit);
        CHECK(e.y <= limit + kTol * limit);
    }
}

TEST_CASE("surface: the box fit of a wide flat box is nearer than the sphere fit") {
    const Aabb box = box_of(4, 1, 0.25);
    ViewCamera boxed = z_up_orbit(), sphere = z_up_orbit();
    fit_box(boxed, box, 2.0);
    fit(sphere, box, 2.0);
    const Orbit& ob = std::get<Orbit>(boxed);
    const Orbit& os = std::get<Orbit>(sphere);
    CHECK(ob.distance < os.distance);
    // The share of the picture's width the projected box covers.
    auto width_share = [&](const Orbit& o) {
        const Mat4 vp = orbit_projection(o, box, 2.0) * orbit_view(o);
        double lo = 1e9, hi = -1e9;
        for (int k = 0; k < 8; ++k) {
            const Vec3 p{(k & 1) ? box.hi[0] : box.lo[0], (k & 2) ? box.hi[1] : box.lo[1],
                         (k & 4) ? box.hi[2] : box.lo[2]};
            double h[4];
            transform_h(vp, p, h);
            lo = std::min(lo, h[0] / h[3]);
            hi = std::max(hi, h[0] / h[3]);
        }
        return (hi - lo) / 2.0;
    };
    const double wb = width_share(ob), ws = width_share(os);
    CHECK(wb > ws);
    const double limit = 1.0 / kBoxFitMargin;
    // IEEE 754 float64 projection round-off against 1 / kBoxFitMargin.
    CHECK(wb <= limit + 64.0 * DBL_EPSILON * limit);
}

TEST_CASE("surface: aabb_contains takes tolerance, an invalid inner and an invalid outer") {
    const Aabb outer = box_of(2, 2, 2);   // extent 2
    CHECK(aabb_contains(outer, box_of(1, 1, 1), 0.0));
    CHECK(aabb_contains(outer, outer, 0.0));
    CHECK_FALSE(aabb_contains(outer, box_of(2.5, 1, 1), 0.0));
    // A 0.2 overshoot on one side is 10 percent of the larger extent.
    const Aabb over = box_of(2.2, 2, 2, 0.1);   // hi.x 1.2, lo.x -1.0
    CHECK_FALSE(aabb_contains(outer, over, 0.1 - 1e-3));
    CHECK(aabb_contains(outer, over, 0.1 + 1e-3));
    Aabb none;
    CHECK(aabb_contains(outer, none, 0.0));
    CHECK(aabb_contains(none, none, 0.0));
    CHECK_FALSE(aabb_contains(none, outer, 1.0));
}

TEST_CASE("surface: starting_camera with box_fit fills the target and distance from fit_box") {
    SceneTree t;
    t.set_up(Axis::PosZ);
    Batch b = points3(4);
    b.bounds.add({-2, -0.5, -0.125});
    b.bounds.add({2, 0.5, 0.125});
    REQUIRE(t.set_batch(t.ensure("flat"), b));
    t.update();
    const double aspect = 2.0;
    ViewCamera expected = Orbit{};
    std::get<Orbit>(expected).up = Axis::PosZ;
    fit_box(expected, t.scene_bounds(), aspect);
    const Orbit& eo = std::get<Orbit>(expected);

    const StartResult r = starting_camera(StartingCamera{}, t, aspect, true);
    REQUIRE(std::holds_alternative<Orbit>(r.camera));
    const Orbit& o = std::get<Orbit>(r.camera);
    CHECK(r.complete);
    CHECK(o.distance == eo.distance);
    for (int i = 0; i < 3; ++i) CHECK(o.target[i] == eo.target[i]);
    CHECK(o.up == Axis::PosZ);
    // The sphere fit is farther.
    const StartResult s = starting_camera(StartingCamera{}, t, aspect, false);
    CHECK(std::get<Orbit>(s.camera).distance > o.distance);

    // A given distance and angles are kept; the target still comes from the fit at those angles.
    StartingCamera given;
    given.form = StartingCamera::Form::Orbit;
    given.distance = 7.5;
    given.azimuth_deg = 30;
    const StartResult g = starting_camera(given, t, aspect, true);
    const Orbit& go = std::get<Orbit>(g.camera);
    CHECK(go.distance == 7.5);
    CHECK(go.azimuth == 30.0 * kPi / 180.0);
    ViewCamera at30 = Orbit{};
    std::get<Orbit>(at30).up = Axis::PosZ;
    std::get<Orbit>(at30).azimuth = 30.0 * kPi / 180.0;
    fit_box(at30, t.scene_bounds(), aspect);
    for (int i = 0; i < 3; ++i) CHECK(go.target[i] == std::get<Orbit>(at30).target[i]);
}
