// The Live UMAP instrument (examples/mnist/modules/live_umap) opened by path and driven end to end: the blueprint resolves
// its pinned piece and module through the runtime, synthetic probe tensors feed it, and a replayed drag pins a drawn point.
#include "exemplar_test_support.h"

#if CALIPER_HAVE_WASM_MODULES

#include <array>
#include <queue>

using namespace exemplar_test;

namespace {

struct Rgba {
    int w = 0, h = 0;
    std::vector<uint8_t> px;
    std::array<int, 3> at(int x, int y) const {
        const uint8_t* p = &px[(static_cast<std::size_t>(y) * w + x) * 4];
        return {p[0], p[1], p[2]};
    }
};

Rgba decode_step(const json& step) {
    Rgba img;
    REQUIRE(decode_png_rgba(decode_base64(step["png_base64"].get<std::string>()), &img.w, &img.h, &img.px));
    return img;
}

int channel_distance(const std::array<int, 3>& a, const std::array<int, 3>& b) {
    return std::max({std::abs(a[0] - b[0]), std::abs(a[1] - b[1]), std::abs(a[2] - b[2])});
}

// The common colour of a region, which is the canvas ground.
std::array<int, 3> ground_color(const Rgba& img, int x0, int y0, int x1, int y1) {
    std::map<int, int> votes;
    for (int y = y0; y < y1; ++y)
        for (int x = x0; x < x1; ++x) {
            const auto c = img.at(x, y);
            ++votes[(c[0] << 16) | (c[1] << 8) | c[2]];
        }
    int best = 0, best_n = -1;
    for (const auto& [key, n] : votes)
        if (n > best_n) best = key, best_n = n;
    return {(best >> 16) & 255, (best >> 8) & 255, best & 255};
}

struct Dot {
    double x = 0, y = 0;
};

// Connected groups of lit pixels of at least `min_area` px and at most `max_across` px across. The 512 points overlap in
// their clusters, so the test finds the point under the pointer from the pin ring instead of from a single dot.
std::vector<Dot> blobs(const Rgba& img, int x0, int y0, int x1, int y1, int min_area, int max_across) {
    const auto ground = ground_color(img, x0, y0, x1, y1);
    const int w = x1 - x0, h = y1 - y0;
    std::vector<uint8_t> seen(static_cast<std::size_t>(w) * h, 0);
    auto lit = [&](int x, int y) { return channel_distance(img.at(x, y), ground) > 40; };
    std::vector<Dot> dots;
    for (int y = y0; y < y1; ++y)
        for (int x = x0; x < x1; ++x) {
            if (seen[static_cast<std::size_t>(y - y0) * w + (x - x0)] || !lit(x, y)) continue;
            std::queue<std::pair<int, int>> q;
            q.push({x, y});
            seen[static_cast<std::size_t>(y - y0) * w + (x - x0)] = 1;
            int minx = x, maxx = x, miny = y, maxy = y, area = 0;
            double sx = 0, sy = 0;
            while (!q.empty()) {
                const auto [cx, cy] = q.front();
                q.pop();
                ++area;
                sx += cx, sy += cy;
                minx = std::min(minx, cx), maxx = std::max(maxx, cx);
                miny = std::min(miny, cy), maxy = std::max(maxy, cy);
                const int nx[4] = {cx + 1, cx - 1, cx, cx}, ny[4] = {cy, cy, cy + 1, cy - 1};
                for (int k = 0; k < 4; ++k) {
                    if (nx[k] < x0 || nx[k] >= x1 || ny[k] < y0 || ny[k] >= y1) continue;
                    auto& s = seen[static_cast<std::size_t>(ny[k] - y0) * w + (nx[k] - x0)];
                    if (s || !lit(nx[k], ny[k])) continue;
                    s = 1;
                    q.push({nx[k], ny[k]});
                }
            }
            const int bw = maxx - minx + 1, bh = maxy - miny + 1;
            if (bw <= max_across && bh <= max_across && area >= min_area && area >= 0.5 * bw * bh)
                dots.push_back({sx / area, sy / area});
        }
    return dots;
}

// The pixels near the accent colour inside a window, with their centroid.
struct Ring {
    int n = 0;
    double cx = 0, cy = 0;
};
Ring accent_pixels(const Rgba& img, ImU32 accent, double ox, double oy, int half, const Rgba* base = nullptr) {
    const std::array<int, 3> want = {static_cast<int>(accent & 255), static_cast<int>((accent >> 8) & 255),
                                     static_cast<int>((accent >> 16) & 255)};
    Ring r;
    for (int y = std::max(0, static_cast<int>(oy) - half); y < std::min(img.h, static_cast<int>(oy) + half); ++y)
        for (int x = std::max(0, static_cast<int>(ox) - half); x < std::min(img.w, static_cast<int>(ox) + half); ++x)
            if (channel_distance(img.at(x, y), want) <= 40 && !(base && channel_distance(base->at(x, y), want) <= 40)) {
                ++r.n;
                r.cx += x;
                r.cy += y;
            }
    if (r.n) r.cx /= r.n, r.cy /= r.n;
    return r;
}

// Ten clusters of 512 probe digits in 10 dimensions: a cluster's own axis at 4 and uniform noise of +-1.
std::vector<float> clustered_logits() {
    std::vector<float> v(512 * 10);
    std::uint32_t seed = 12345;
    auto rnd = [&] {
        seed = (seed * 1103515245u + 12345u) % 2147483648u;
        return static_cast<float>(seed) / 2147483648.0f;
    };
    for (int i = 0; i < 512; ++i)
        for (int k = 0; k < 10; ++k) v[static_cast<std::size_t>(i * 10 + k)] = (k == i % 10 ? 4.0f : 0.0f) + rnd() * 2.0f - 1.0f;
    return v;
}

constexpr int kW = 960, kH = 600;
constexpr int kRegionX0 = 20, kRegionY0 = 45, kRegionX1 = kW - 20, kRegionY1 = kH - 50;

json wait_steps() {
    // 128 frames at 5 epochs a frame finish the 500-epoch schedule, so the layout stands still afterwards.
    json g = json::array();
    for (int i = 0; i < 4; ++i) g.push_back({{"op", "wait"}, {"frames", 32}});
    return g;
}

}  // namespace

TEST_SUITE("gpu") {

TEST_CASE("live_umap: the instrument opened by path draws a layout and pins a dragged point, and Escape restores it") {
    BlueprintOffscreen* c = canvas();
    if (!c) return;

    const fs::path src = fs::path(CALIPER_EXAMPLES_DIR) / "mnist" / "modules" / "live_umap";
    const std::string ws = fresh_dir("live_umap_instrument");
    copy_pieces_dir(src, ws);
    fs::copy_file(src / "live_umap.blueprint.toml", fs::path(ws) / "live_umap.blueprint.toml");
    REQUIRE(fs::exists(fs::path(ws) / "pieces" / "live_umap" / "1" / "modules" / "umap.wasm"));

    auto session = open_test_session(ws);
    auto& s = *session;
    auto live = std::make_shared<SyntheticMnistLiveSource>();
    std::vector<float> labels(512);
    for (int i = 0; i < 512; ++i) labels[static_cast<std::size_t>(i)] = static_cast<float>(i % 10);
    live->set_tensor("live:probe.class_separation.logits", make_f32_tensor({512, 10}, clustered_logits()));
    live->set_tensor("live:probe.class_separation.labels", make_f32_tensor({1, 512}, labels));
    s.data_sources().set(caliper_builder::CatalogKind::live, live);

    // The blueprint opens by its path in the workspace. Its program pins live_umap@1 by hash, and the runtime path
    // that checks the hash and loads the module runs for every frame below, so a stale pin or a missing module
    // shows as a runtime error.
    const json opened = invoke_ok(s, "blueprint.open", {{"path", "live_umap.blueprint.toml"}});
    // The live catalog is a test source that declares no shapes, so its two unresolved_source notes are expected.
    for (const json& w : opened["warnings"]) CHECK(w["code"] == "blueprint.unresolved_source");

    auto host = std::make_shared<ReplaySessionHost>(c, &s, ws);
    s.set_host(host);
    const ImU32 accent = c->look().accent;

    auto check_clean = [&](const json& result) {
        INFO("runtime=" << result["runtime_errors"].dump() << " lint=" << result["lint"].dump()
             << " missing=" << result["missing_sources"].dump() << " empty=" << result["empty_sources"].dump()
             << " nan=" << result["nan_values"].dump());
        CHECK(result["ok"] == true);
        CHECK(result["runtime_errors"].empty());
        CHECK(result["lint"].empty());
        CHECK(result["missing_sources"].empty());
        CHECK(result["empty_sources"].empty());
        CHECK(result["nan_values"].empty());
    };

    // The layout alone: find drawn points.
    const json discovery = invoke_ok(s, "blueprint.check", {{"width", kW}, {"height", kH}, {"gestures", wait_steps()}});
    check_clean(discovery);
    REQUIRE(discovery["replay"].size() == 4);
    const Rgba layout = decode_step(discovery["replay"][3]);
    REQUIRE(layout.w == kW);
    REQUIRE(layout.h == kH);
    const std::vector<Dot> dots = blobs(layout, kRegionX0, kRegionY0, kRegionX1, kRegionY1, 150, 40);
    // A point left away from its cluster is a lone dot of 7 px. The layout has none.
    auto lone_dots = [](const Rgba& img) { return blobs(img, kRegionX0, kRegionY0, kRegionX1, kRegionY1, 20, 9).size(); };
    CHECK(lone_dots(layout) == 0);
    INFO("clusters=" << dots.size());
    REQUIRE(dots.size() >= 8);
    // The ring is told from the layout by pixels that are accent coloured only after the press.

    // The press lands on the middle of the cluster farthest from the middle of the panel, so the point under the pointer
    // is one of that cluster. The pointer then moves 60 px toward the middle.
    Dot from = dots[0];
    const double mid_x = kW / 2.0, mid_y = (kRegionY0 + kRegionY1) / 2.0;
    for (const Dot& d : dots)
        if (std::hypot(d.x - mid_x, d.y - mid_y) > std::hypot(from.x - mid_x, from.y - mid_y)) from = d;
    const double len = std::hypot(mid_x - from.x, mid_y - from.y);
    const Dot to{from.x + (mid_x - from.x) / len * 60.0, from.y + (mid_y - from.y) / len * 60.0};
    const Dot to2{to.x + 25, to.y - 15};

    // The zero-jump drag keeps the offset between the point and the pointer, so the ring is expected at the point's
    // place at the press plus the pointer's travel. The place at the press is read from the ring of the press frame.
    auto expect_ring = [&](const Rgba& img, const Dot& want, const char* what) {
        const Ring r = accent_pixels(img, accent, want.x, want.y, 16, &layout);
        INFO(what << ": ring n=" << r.n << " at " << r.cx << "," << r.cy << " want " << want.x << "," << want.y);
        CHECK(r.n >= 20);
        CHECK(std::hypot(r.cx - want.x, r.cy - want.y) < 2.5);
    };
    auto press_ring = [&](const Rgba& img) {
        const Ring r = accent_pixels(img, accent, from.x, from.y, 24, &layout);
        CHECK(r.n >= 20);
        return Dot{r.cx, r.cy};
    };

    SUBCASE("a dragged point is drawn under the pointer in the frame of each move, and stays where it is released") {
        json gestures = wait_steps();
        gestures.push_back({{"op", "down"}, {"x", from.x}, {"y", from.y}});
        gestures.push_back({{"op", "move"}, {"x", to.x}, {"y", to.y}});
        gestures.push_back({{"op", "move"}, {"x", to2.x}, {"y", to2.y}});
        gestures.push_back({{"op", "up"}, {"x", to2.x}, {"y", to2.y}});
        const json result = invoke_ok(s, "blueprint.check", {{"width", kW}, {"height", kH}, {"gestures", gestures}});
        check_clean(result);
        REQUIRE(result["replay"].size() == gestures.size());

        // The same data gives the same layout, so the clusters found above are where the drag finds them.
        CHECK(image_diff_ratio(layout.px, decode_step(result["replay"][3]).px, 4) < 0.001);

        const Dot handle = press_ring(decode_step(result["replay"][4]));
        expect_ring(decode_step(result["replay"][5]), {handle.x + (to.x - from.x), handle.y + (to.y - from.y)}, "move 1");
        expect_ring(decode_step(result["replay"][6]), {handle.x + (to2.x - from.x), handle.y + (to2.y - from.y)}, "move 2");
        CHECK(accent_pixels(decode_step(result["replay"][5]), accent, handle.x, handle.y, 6).n < 5);

        // After the release the pin ring is gone. The layout then relaxes and its bounds follow, so the point's pixel
        // place is no longer the pointer's.
        const Rgba released = decode_step(result["replay"][7]);
        CHECK(accent_pixels(released, accent, mid_x, mid_y, 400, &layout).n < 5);
    }

    SUBCASE("Escape returns the pinned point to the origin of the drag") {
        json gestures = wait_steps();
        gestures.push_back({{"op", "down"}, {"x", from.x}, {"y", from.y}});
        gestures.push_back({{"op", "move"}, {"x", to.x}, {"y", to.y}});
        gestures.push_back({{"op", "key"}, {"key", "Escape"}});
        gestures.push_back({{"op", "up"}, {"x", to.x}, {"y", to.y}});
        const json result = invoke_ok(s, "blueprint.check", {{"width", kW}, {"height", kH}, {"gestures", gestures}});
        check_clean(result);
        REQUIRE(result["replay"].size() == gestures.size());
        CHECK(image_diff_ratio(layout.px, decode_step(result["replay"][3]).px, 4) < 0.001);

        const Dot handle = press_ring(decode_step(result["replay"][4]));
        expect_ring(decode_step(result["replay"][5]), {handle.x + (to.x - from.x), handle.y + (to.y - from.y)}, "move");
        // Escape ends the drag in that frame: the ring is gone, no point is under the pointer any more, and the point is
        // back in its cluster, so no lone dot remains.
        const Rgba escaped = decode_step(result["replay"][6]);
        const Dot target{handle.x + (to.x - from.x), handle.y + (to.y - from.y)};
        CHECK(accent_pixels(escaped, accent, mid_x, mid_y, 400, &layout).n < 5);
        const auto ground = ground_color(escaped, kRegionX0, kRegionY0, kRegionX1, kRegionY1);
        CHECK(channel_distance(escaped.at(static_cast<int>(std::lround(target.x)), static_cast<int>(std::lround(target.y))), ground) < 10);
        CHECK(lone_dots(escaped) == 0);
    }

    s.set_host(nullptr);
    s.close();
}

}  // TEST_SUITE("gpu")

#endif  // CALIPER_HAVE_WASM_MODULES
