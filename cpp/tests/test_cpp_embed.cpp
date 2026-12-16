// test_cpp_embed.cpp: tests for Caliper::Embed (cpp/include/caliper/embed.hpp).
//
// Covers:
//   1. C ABI version preservation, PNG encoder RFC 1950/1951/2083 roundtrip,
//      Core RAII lifecycle, callbacks, and single-core refusal gates.
//   2. Offscreen rendering of all live view kinds, hello-world instrument load,
//      input/resize helpers, pause/remove, and PNG export verification.
//   3. End-to-end Caliper::Caliper -> Caliper::Embed live streaming over Wire
//      Protocol v3 (serve -> attach_url) and local shared memory (open_local ->
//      attach_session) on macOS.
//   4. Hidden native window mode (CALIPER_CANVAS_WINDOW on macOS) with CPU and
//      zero-copy MTLBuffer views and zero visible screen footprint.
#ifndef _CRT_SECURE_NO_WARNINGS
#  define _CRT_SECURE_NO_WARNINGS
#endif
#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest/doctest.h>
#include "../../tests/test_notice.h"

#include <caliper/embed.hpp>
#include <caliper/services/metrics_v1.h>

#if defined(__APPLE__)
#  include "test_hidden_window_mac.h"
#  include "test_metal_buf.h"
#  include <unistd.h>
#endif

#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace fs = std::filesystem;

namespace {

bool require_gpu_env() {
    const char* v = std::getenv("CALIPER_REQUIRE_GPU");
    return v != nullptr && std::strcmp(v, "1") == 0;
}

bool handle_no_gpu(const std::string& reason) {
    if (require_gpu_env()) {
        FAIL("CALIPER_REQUIRE_GPU=1 but " << reason);
        return false;
    }
    std::cout << "GPU test skipped: " << reason << "\n";
    return true;
}

fs::path fresh_scratch_dir(const std::string& name) {
    const fs::path dir = fs::path(CALIPER_CPP_TEST_SCRATCH_DIR) / name;
    std::error_code ec;
    fs::remove_all(dir, ec);
    fs::create_directories(dir, ec);
    return dir;
}

uint32_t read_be32(const uint8_t* p) {
    return (static_cast<uint32_t>(p[0]) << 24) | (static_cast<uint32_t>(p[1]) << 16) |
           (static_cast<uint32_t>(p[2]) << 8) | static_cast<uint32_t>(p[3]);
}

int count_bright_pixels(const caliper::embed::RgbaImage& img) {
    int n = 0;
    for (size_t i = 0; i + 3u < img.pixels.size(); i += 4u) {
        uint8_t m = img.pixels[i];
        if (img.pixels[i + 1u] > m) m = img.pixels[i + 1u];
        if (img.pixels[i + 2u] > m) m = img.pixels[i + 2u];
        if (m > 80u) ++n;
    }
    return n;
}

bool has_nonzero_rgb(const caliper::embed::RgbaImage& img) {
    for (size_t i = 0; i + 3u < img.pixels.size(); i += 4u) {
        if (img.pixels[i] != 0u || img.pixels[i + 1u] != 0u || img.pixels[i + 2u] != 0u) return true;
    }
    return false;
}

// Strict parser for PNG files encoded with uncompressed (stored) deflate blocks
// and filter type 0 (None). Verifies 8-byte PNG signature, chunk CRC32s, IHDR
// dimensions/format, zlib header checksum, stored deflate LEN/NLEN integrity,
// Adler32 checksum, and optionally returns decoded RGBA8 pixels.
bool verify_png_bytes(const std::vector<uint8_t>& bytes, int expect_w, int expect_h,
                      std::vector<uint8_t>* out_rgba = nullptr) {
    static const uint8_t kSig[8] = {0x89u, 0x50u, 0x4Eu, 0x47u, 0x0Du, 0x0Au, 0x1Au, 0x0Au};
    if (bytes.size() < 8u + 25u + 12u) return false;
    if (std::memcmp(bytes.data(), kSig, 8u) != 0) return false;

    size_t pos = 8u;
    bool seen_ihdr = false;
    bool seen_iend = false;
    std::vector<uint8_t> zlib_data;

    while (pos + 12u <= bytes.size()) {
        const uint32_t len = read_be32(bytes.data() + pos);
        const char* type = reinterpret_cast<const char*>(bytes.data() + pos + 4u);
        pos += 8u;
        if (pos + static_cast<size_t>(len) + 4u > bytes.size()) return false;
        const uint8_t* payload = bytes.data() + pos;
        const uint32_t got_crc = read_be32(payload + len);
        uint32_t expect_crc = caliper::embed::detail::crc32_update(
            0u, reinterpret_cast<const uint8_t*>(type), 4u);
        if (len > 0u) {
            expect_crc = caliper::embed::detail::crc32_update(expect_crc, payload, len);
        }
        if (got_crc != expect_crc) return false;

        if (std::memcmp(type, "IHDR", 4u) == 0) {
            if (seen_ihdr || len != 13u) return false;
            const int w = static_cast<int>(read_be32(payload));
            const int h = static_cast<int>(read_be32(payload + 4u));
            if (w != expect_w || h != expect_h) return false;
            if (payload[8] != 8u || payload[9] != 6u || payload[10] != 0u || payload[11] != 0u ||
                payload[12] != 0u) {
                return false;
            }
            seen_ihdr = true;
        } else if (std::memcmp(type, "IDAT", 4u) == 0) {
            if (!seen_ihdr || seen_iend) return false;
            zlib_data.insert(zlib_data.end(), payload, payload + len);
        } else if (std::memcmp(type, "IEND", 4u) == 0) {
            if (len != 0u || got_crc != 0xAE426082u) return false;
            seen_iend = true;
        }
        pos += static_cast<size_t>(len) + 4u;
    }
    if (!seen_ihdr || !seen_iend || pos != bytes.size()) return false;
    if (zlib_data.size() < 6u) return false;

    // Zlib header check (CMF/FLG)
    const uint16_t hdr = (static_cast<uint16_t>(zlib_data[0]) << 8) | zlib_data[1];
    if ((zlib_data[0] & 0x0Fu) != 8u || (hdr % 31u) != 0u) return false;

    // Decode stored deflate blocks
    std::vector<uint8_t> raw;
    size_t zpos = 2u;
    const size_t zend = zlib_data.size() - 4u;
    bool saw_final = false;
    while (zpos < zend) {
        if (zpos + 5u > zend) return false;
        const uint8_t bheader = zlib_data[zpos];
        const bool is_final = (bheader & 0x01u) != 0u;
        const uint8_t btype = (bheader >> 1) & 0x03u;
        if (btype != 0u) return false;
        const uint16_t blen = static_cast<uint16_t>(zlib_data[zpos + 1u]) |
                              (static_cast<uint16_t>(zlib_data[zpos + 2u]) << 8);
        const uint16_t bnlen = static_cast<uint16_t>(zlib_data[zpos + 3u]) |
                               (static_cast<uint16_t>(zlib_data[zpos + 4u]) << 8);
        if (static_cast<uint16_t>(~blen) != bnlen) return false;
        zpos += 5u;
        if (zpos + blen > zend) return false;
        raw.insert(raw.end(), zlib_data.data() + zpos, zlib_data.data() + zpos + blen);
        zpos += blen;
        if (is_final) {
            saw_final = true;
            break;
        }
    }
    if (!saw_final || zpos != zend) return false;

    const uint32_t got_adler = read_be32(zlib_data.data() + zend);
    const uint32_t expect_adler = caliper::embed::detail::adler32(raw.data(), raw.size());
    if (got_adler != expect_adler) return false;

    const size_t row_bytes = static_cast<size_t>(expect_w) * 4u;
    if (raw.size() != static_cast<size_t>(expect_h) * (1u + row_bytes)) return false;
    if (out_rgba != nullptr) {
        out_rgba->clear();
        out_rgba->reserve(static_cast<size_t>(expect_h) * row_bytes);
    }
    for (int y = 0; y < expect_h; ++y) {
        const size_t off = static_cast<size_t>(y) * (1u + row_bytes);
        if (raw[off] != 0u) return false;
        if (out_rgba != nullptr) {
            out_rgba->insert(out_rgba->end(), raw.data() + off + 1u, raw.data() + off + 1u + row_bytes);
        }
    }
    return true;
}

std::vector<uint8_t> read_file_bytes(const fs::path& p) {
    std::ifstream in(p, std::ios::binary);
    if (!in) return {};
    return std::vector<uint8_t>(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
}

std::vector<float> make_ramp_f32(int w, int h, float lo = 0.0f, float hi = 1.0f) {
    std::vector<float> out(static_cast<size_t>(w) * static_cast<size_t>(h), 0.0f);
    const float denom = (w * h > 1) ? static_cast<float>(w * h - 1) : 1.0f;
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            const float t = static_cast<float>(y * w + x) / denom;
            out[static_cast<size_t>(y) * static_cast<size_t>(w) + static_cast<size_t>(x)] =
                lo + t * (hi - lo);
        }
    }
    return out;
}

}  // namespace

TEST_CASE("embed/abi: version, colormap_lut, PNG writer roundtrip, and Core lifecycle gates") {
    // 1. C ABI version preservation
    CHECK(caliper_embed_api_version() == static_cast<uint32_t>(CALIPER_EMBED_VERSION));
    CHECK(caliper::embed::api_version() == static_cast<uint32_t>(CALIPER_EMBED_VERSION));

    std::array<uint32_t, 256> lut{};
    CHECK(caliper::embed::colormap_lut(0, lut));
    CHECK((lut[0] >> 24) == 0xFFu);
    CHECK_FALSE(caliper::embed::colormap_lut(16, lut));
    CHECK_FALSE(caliper::embed::colormap_lut(-1, lut));

    // 2. Self-contained PNG encoder (multi-block stored deflate + strided rows)
    const fs::path scratch = fresh_scratch_dir("embed_png_unit");
    {
        // 200 x 100 x 4 = 80,000 bytes -> spans 2 stored deflate blocks (> 65535 bytes)
        const int W = 200;
        const int H = 100;
        const int stride = W * 4 + 16;  // extra padding per row
        std::vector<uint8_t> strided(static_cast<size_t>(H) * static_cast<size_t>(stride), 0xCCu);
        std::vector<uint8_t> tight(static_cast<size_t>(W) * static_cast<size_t>(H) * 4u, 0u);
        for (int y = 0; y < H; ++y) {
            for (int x = 0; x < W; ++x) {
                const uint8_t px[4] = {
                    static_cast<uint8_t>((x * 3 + y) & 0xFF),
                    static_cast<uint8_t>((x + y * 5) & 0xFF),
                    static_cast<uint8_t>((x ^ y) & 0xFF),
                    255u,
                };
                std::memcpy(strided.data() + static_cast<size_t>(y) * static_cast<size_t>(stride) +
                                static_cast<size_t>(x) * 4u,
                            px, 4u);
                std::memcpy(tight.data() + (static_cast<size_t>(y) * static_cast<size_t>(W) +
                                            static_cast<size_t>(x)) *
                                               4u,
                            px, 4u);
            }
        }
        const fs::path png_path = scratch / "strided.png";
        REQUIRE(caliper::embed::write_png(png_path.string(), strided.data(), W, H, stride));
        const std::vector<uint8_t> encoded = read_file_bytes(png_path);
        std::vector<uint8_t> decoded;
        REQUIRE(verify_png_bytes(encoded, W, H, &decoded));
        CHECK(decoded == tight);

        // RgbaImage::save_png roundtrip
        caliper::embed::RgbaImage img_obj;
        img_obj.width = W;
        img_obj.height = H;
        img_obj.pixels = tight;
        CHECK_FALSE(img_obj.empty());
        CHECK(img_obj.pixel_count() == static_cast<size_t>(W) * static_cast<size_t>(H));
        const fs::path img_png = scratch / "rgba_image.png";
        REQUIRE(img_obj.save_png(img_png.string()));
        std::vector<uint8_t> decoded2;
        REQUIRE(verify_png_bytes(read_file_bytes(img_png), W, H, &decoded2));
        CHECK(decoded2 == tight);

        // Invalid inputs fail cleanly
        caliper::embed::RgbaImage empty_img;
        CHECK(empty_img.empty());
        CHECK_FALSE(empty_img.save_png((scratch / "empty.png").string()));
        CHECK_FALSE(caliper::embed::write_png((scratch / "bad.png").string(), nullptr, 4, 4));
        CHECK_FALSE(caliper::embed::write_png((scratch / "bad.png").string(), tight.data(), 0, 4));
        CHECK_FALSE(caliper::embed::write_png((scratch / "bad.png").string(), tight.data(), W, H, W * 4 - 1));
    }

    // 3. Core RAII lifecycle, callbacks, move semantics, and one-core-per-process refusal
    {
        std::mutex log_mu;
        std::vector<std::string> logs;

        caliper::embed::CoreOptions opts;
        opts.data_dir = (scratch / "core_data").string();
        opts.on_log = [&](int, const char* msg) {
            std::lock_guard<std::mutex> lk(log_mu);
            logs.emplace_back(msg ? msg : "");
        };

        // Unsupported platform renderer refuses cleanly via try_create
        {
            caliper::embed::CoreOptions bad_renderer = opts;
#if defined(__APPLE__)
            bad_renderer.renderer = CALIPER_RENDERER_VULKAN;
#else
            bad_renderer.renderer = CALIPER_RENDERER_METAL;
#endif
            CHECK_FALSE(caliper::embed::Core::try_create(bad_renderer).has_value());
        }

        caliper::embed::Core core(opts);
        REQUIRE(static_cast<bool>(core));
        REQUIRE(core.raw() != nullptr);

        // Second core in same process is refused cleanly
        CHECK_FALSE(caliper::embed::Core::try_create(opts).has_value());
        CHECK_THROWS_AS(([&]() { caliper::embed::Core dup(opts); }()), std::runtime_error);

        // Move construction and move assignment preserve ownership & heap callback state
        caliper::embed::Core moved(std::move(core));
        CHECK_FALSE(static_cast<bool>(core));
        CHECK(core.view_count() == 0);
        CHECK(core.live_view_count() == 0);
        CHECK(core.poll() == -1);
        REQUIRE(static_cast<bool>(moved));

        core = std::move(moved);
        CHECK_FALSE(static_cast<bool>(moved));
        REQUIRE(static_cast<bool>(core));

        // Service vending works before canvas attach
        CHECK(core.get_service(CALIPER_METRICS_V1) != nullptr);
        CHECK(core.get_service("does.not.exist.v1") == nullptr);

        // Attaching an inactive Session fails honestly
        caliper::Session idle_session;
        CHECK_FALSE(core.attach(idle_session));
        CHECK_FALSE(core.last_error().empty());

        // Unsupported tensor dtype and unknown colormap name fail cleanly with last_error()
        std::vector<uint32_t> u32_vals(4, 1u);
        const auto u32_tv = caliper::TensorView::from_cpu(u32_vals.data(), caliper::DType::U32, {2, 2});
        CHECK_FALSE(core.view_tensor("bad_dt", u32_tv));
        CHECK_FALSE(core.last_error().empty());

        std::vector<float> f32_vals(4, 0.5f);
        caliper::embed::EmbedViewOptions bad_cmap;
        bad_cmap.cmap = "not_a_real_colormap";
        CHECK_FALSE(core.view_tensor("bad_cm", caliper::TensorView::from_vector(f32_vals, {2, 2}), bad_cmap));
        CHECK_FALSE(core.last_error().empty());

        // Callback captured core diagnostics ("renderer: ...")
        {
            std::lock_guard<std::mutex> lk(log_mu);
            bool saw_renderer = false;
            for (const auto& line : logs) {
                if (line.find("renderer:") != std::string::npos) saw_renderer = true;
            }
            CHECK(saw_renderer);
        }

        core.shutdown();
        core.shutdown();  // idempotent
        CHECK_FALSE(static_cast<bool>(core));

        // After shutdown, a fresh Core can be created again
        auto second = caliper::embed::Core::try_create(opts);
        REQUIRE(second.has_value());
        CHECK(second->raw() != nullptr);
    }
}

TEST_CASE("embed/offscreen: all live view kinds, hello-world instrument, resize, and PNG export") {
    const fs::path scratch = fresh_scratch_dir("embed_offscreen");

    caliper::embed::CoreOptions opts;
    opts.data_dir = (scratch / "data").string();
#ifdef CALIPER_TEST_INSTRUMENTS_DIR
    opts.instruments_dir = CALIPER_TEST_INSTRUMENTS_DIR;
#endif

    caliper::embed::Core core(opts);
    const int W = 640;
    const int H = 480;
    if (!core.attach_offscreen(W, H, 1.0f)) {
        handle_no_gpu("offscreen attach failed: " + core.last_error());
        return;
    }
    REQUIRE(core.canvas_attached());
    REQUIRE(core.is_offscreen());
    CHECK(core.canvas_width() == W);
    CHECK(core.canvas_height() == H);

    // Clear frame before adding views has zero bright pixels
    core.frame();
    const caliper::embed::RgbaImage clear_img = core.read_pixels();
    REQUIRE_FALSE(clear_img.empty());
    CHECK(clear_img.width == W);
    CHECK(clear_img.height == H);
    CHECK(count_bright_pixels(clear_img) == 0);

    // 1. Heatmap (2-D f32, auto-range over [-2, 4])
    const int hm_w = 64, hm_h = 48;
    std::vector<float> hm_data = make_ramp_f32(hm_w, hm_h, -2.0f, 4.0f);
    caliper::embed::LiveApplyOptions hm_opts;
    hm_opts.cmap = "viridis";
    hm_opts.seq = 1;
    hm_opts.step = 10;
    REQUIRE_MESSAGE(
        core.show_heatmap("hm", caliper::TensorView::from_vector(hm_data, {hm_h, hm_w}), hm_opts),
        core.last_error());

    auto hm_info = core.live_view_info("hm");
    REQUIRE(hm_info.has_value());
    CHECK(hm_info->kind == CALIPER_LIVE_KIND_HEATMAP);
    CHECK(hm_info->width == hm_w);
    CHECK(hm_info->height == hm_h);
    CHECK(hm_info->step == 10);
    const caliper::embed::RgbaImage hm_px = core.live_view_readback("hm");
    REQUIRE_FALSE(hm_px.empty());
    CHECK(hm_px.width == hm_w);
    CHECK(hm_px.height == hm_h);
    CHECK(has_nonzero_rgb(hm_px));

    // 2. Image (3-D u8 RGBA)
    const int img_w = 32, img_h = 24;
    std::vector<uint8_t> rgba(static_cast<size_t>(img_w) * static_cast<size_t>(img_h) * 4u, 0u);
    for (size_t i = 0; i < rgba.size(); i += 4u) {
        rgba[i + 0u] = static_cast<uint8_t>((i / 4u) & 0xFFu);
        rgba[i + 1u] = static_cast<uint8_t>(((i / 4u) * 3u) & 0xFFu);
        rgba[i + 2u] = 200u;
        rgba[i + 3u] = 255u;
    }
    REQUIRE_MESSAGE(
        core.show_image("img", caliper::TensorView::from_vector(rgba, {img_h, img_w, 4})),
        core.last_error());
    const caliper::embed::RgbaImage img_px = core.live_view_readback("img");
    REQUIRE_FALSE(img_px.empty());
    CHECK(img_px.pixels == rgba);

    // 3. Series (1-D f32) + ring wrap check
    std::vector<float> series_vals = {1.5f, 0.75f, 0.5f, 0.25f};
    REQUIRE_MESSAGE(core.show_series("loss", caliper::TensorView::from_vector(series_vals)),
                    core.last_error());
    const std::vector<float> got_series = core.live_view_values("loss");
    REQUIRE(got_series.size() == series_vals.size());
    for (size_t i = 0; i < series_vals.size(); ++i) {
        CHECK(got_series[i] == doctest::Approx(series_vals[i]));
    }
    // Wrapped ring of capacity 4 with total=6: oldest-first indices are [2, 3, 0, 1]
    REQUIRE(core.show_series("loss", caliper::TensorView::from_vector(series_vals), 6u));
    const std::vector<float> wrapped = core.live_view_values("loss");
    REQUIRE(wrapped.size() == 4u);
    CHECK(wrapped[0] == doctest::Approx(0.5f));
    CHECK(wrapped[1] == doctest::Approx(0.25f));
    CHECK(wrapped[2] == doctest::Approx(1.5f));
    CHECK(wrapped[3] == doctest::Approx(0.75f));

    // 4. Histogram (1-D f32 bins over [-1, 1])
    std::vector<float> bins = {2.0f, 7.0f, 11.0f, 4.0f};
    REQUIRE_MESSAGE(
        core.show_histogram("hist", caliper::TensorView::from_vector(bins), -1.0f, 1.0f),
        core.last_error());
    const std::vector<float> got_bins = core.live_view_values("hist");
    REQUIRE(got_bins.size() == bins.size());
    for (size_t i = 0; i < bins.size(); ++i) {
        CHECK(got_bins[i] == doctest::Approx(bins[i]));
    }

    // 5. Points (Metal renderer on macOS; honest refusal on Vulkan/Windows)
    const int n_pts = 64;
    std::vector<float> xyz(static_cast<size_t>(n_pts) * 3u, 0.0f);
    std::vector<float> labels(static_cast<size_t>(n_pts), 0.0f);
    for (int i = 0; i < n_pts; ++i) {
        const float t = static_cast<float>(i) / static_cast<float>(n_pts);
        xyz[static_cast<size_t>(i) * 3u + 0u] = std::cos(t * 6.283185f);
        xyz[static_cast<size_t>(i) * 3u + 1u] = t * 2.0f - 1.0f;
        xyz[static_cast<size_t>(i) * 3u + 2u] = std::sin(t * 6.283185f);
        labels[static_cast<size_t>(i)] = static_cast<float>(i % 4);
    }
    caliper::embed::LivePointsOptions pts_opts;
    pts_opts.points_dims = 3;
    pts_opts.label_count = 4;
#if defined(__APPLE__)
    REQUIRE_MESSAGE(
        core.show_points("pts", caliper::TensorView::from_vector(xyz, {n_pts, 3}),
                         caliper::TensorView::from_vector(labels, {n_pts}), pts_opts),
        core.last_error());
    CHECK(core.live_view_count() == 5);
#else
    CHECK_FALSE(core.show_points("pts", caliper::TensorView::from_vector(xyz, {n_pts, 3}),
                                 caliper::TensorView::from_vector(labels, {n_pts}), pts_opts));
    CHECK_FALSE(core.last_error().empty());
    CHECK(core.live_view_count() == 4);
#endif

#ifdef CALIPER_TEST_INSTRUMENTS_DIR
    REQUIRE_MESSAGE(core.load_instrument("ai.caliperapp.hello-world"), core.last_error());
#endif

    // Input helpers do not fault
    core.focus(true);
    core.mouse_move(120.0f, 80.0f);
    core.mouse_button(0, true, 120.0f, 80.0f);
    core.mouse_button(0, false, 120.0f, 80.0f);
    core.mouse_scroll(0.0f, 1.0f);
    core.key(0, false, CALIPER_MOD_SHIFT);
    core.text('a');

    // Render and export PNG
    const fs::path png_path = scratch / "offscreen_all_views.png";
    REQUIRE_MESSAGE(core.render_png(png_path.string(), 4), core.last_error());

    const std::vector<uint8_t> png_bytes = read_file_bytes(png_path);
    std::vector<uint8_t> decoded_rgba;
    REQUIRE(verify_png_bytes(png_bytes, W, H, &decoded_rgba));

    const caliper::embed::RgbaImage rendered = core.read_pixels();
    REQUIRE_FALSE(rendered.empty());
    CHECK(decoded_rgba == rendered.pixels);
    CHECK(rendered.pixels != clear_img.pixels);
    CHECK(count_bright_pixels(rendered) > 0);

#if defined(__APPLE__)
    // Points render target exists after frames and reads back non-empty
    auto pts_info = core.live_view_info("pts");
    REQUIRE(pts_info.has_value());
    CHECK(pts_info->width > 0);
    CHECK(pts_info->height > 0);
    CHECK(pts_info->count == n_pts);
    CHECK(core.live_view_read_done("pts"));
    const caliper::embed::RgbaImage pts_px = core.live_view_readback("pts");
    REQUIRE_FALSE(pts_px.empty());
    CHECK(has_nonzero_rgb(pts_px));

    // 2-D CPU points auto-padding ((N, 2) -> (N, 3)) with continuous aux colormap
    std::vector<float> xy2d = {0.0f, 0.0f, 1.0f, 0.0f, 0.5f, 1.0f, -0.5f, 0.5f};
    std::vector<float> aux_vals = {0.0f, 0.33f, 0.66f, 1.0f};
    caliper::embed::LivePointsOptions pts2d_opts;
    pts2d_opts.cmap = "plasma";
    REQUIRE_MESSAGE(
        core.show_points("pts2d", caliper::TensorView::from_vector(xy2d, {4, 2}),
                         caliper::TensorView::from_vector(aux_vals, {4}), pts2d_opts),
        core.last_error());
    core.pump_frames(2);
    auto pts2d_info = core.live_view_info("pts2d");
    REQUIRE(pts2d_info.has_value());
    CHECK(pts2d_info->count == 4);
    CHECK(core.remove_live_view("pts2d"));
#endif

    // Direct embed v1.2 view_tensor + view_count + remove_view
    std::vector<float> plain_hm = make_ramp_f32(16, 16, 0.0f, 1.0f);
    const int views_before = core.view_count();
    REQUIRE(core.view_tensor("plain_view", caliper::TensorView::from_vector(plain_hm, {16, 16})));
    CHECK(core.view_count() == views_before + 1);
    CHECK(core.remove_view("plain_view"));
    CHECK(core.view_count() == views_before);

    // Pause flag & view removal
    CHECK_FALSE(core.paused());
    core.set_paused(true);
    CHECK(core.paused());
    core.set_paused(false);
    CHECK_FALSE(core.paused());

    const int before_remove = core.live_view_count();
    CHECK(core.remove_live_view("hm"));
    CHECK(core.live_view_count() == before_remove - 1);

    // Resize preserves HiDPI scale by default and invalidates offscreen readback
    // until frame() renders at the resized dimensions.
    core.resize(640, 480, 2.0f);
    CHECK(core.content_scale() == doctest::Approx(2.0f));
    core.frame();

    // Height-growing resize (640x480 -> 320x960) preserves HiDPI scale and refuses
    // read_pixels() before frame() rather than overflowing the previous frame buffer.
    core.resize(320, 960);
    CHECK(core.content_scale() == doctest::Approx(2.0f));
    CHECK(core.canvas_width() == 320);
    CHECK(core.canvas_height() == 960);

    const caliper::embed::RgbaImage pre_tall = core.read_pixels();
    CHECK(pre_tall.empty());
    CHECK_FALSE(core.last_error().empty());

    core.frame();
    const caliper::embed::RgbaImage tall = core.read_pixels();
    REQUIRE_FALSE(tall.empty());
    CHECK(tall.width == 320);
    CHECK(tall.height == 960);
    CHECK(tall.pixels.size() == static_cast<size_t>(320) * 960u * 4u);

    // Shrinking resize (320x960 -> 320x240) likewise refuses read_pixels() before
    // frame() and returns valid pixels at the shrunk dimensions after frame().
    core.resize(320, 240, 1.0f);
    CHECK(core.content_scale() == doctest::Approx(1.0f));
    CHECK(core.canvas_width() == 320);
    CHECK(core.canvas_height() == 240);

    const caliper::embed::RgbaImage pre_shrink = core.read_pixels();
    CHECK(pre_shrink.empty());
    CHECK_FALSE(core.last_error().empty());

    core.frame();
    const caliper::embed::RgbaImage shrunk = core.read_pixels();
    REQUIRE_FALSE(shrunk.empty());
    CHECK(shrunk.width == 320);
    CHECK(shrunk.height == 240);
    CHECK(shrunk.pixels.size() == static_cast<size_t>(320) * 240u * 4u);

    // Negative shape dimensions and stride overflow are rejected cleanly
    std::vector<float> dummy(4, 1.0f);
    CHECK_FALSE(core.view_tensor("neg_dim", caliper::TensorView::from_cpu(dummy.data(), caliper::DType::F32, {-2, 2})));
    CHECK_FALSE(core.last_error().empty());

    core.unload_instrument();
}

#if defined(__APPLE__)

TEST_CASE("embed/live-net: Caliper::Caliper serve() -> Caliper::Embed attach(session) over wire v3") {
    const fs::path scratch = fresh_scratch_dir("embed_live_net");

    caliper::Session sess;
    caliper::ServeOptions sopt;
    sopt.port = 0;
    sopt.script = "embed_net_e2e";
    sopt.control = true;
    sess.serve(sopt);
    REQUIRE(sess.serving());

    // Publish heatmap + series + 3.2 scene boxes
    const int hm_w = 32, hm_h = 24;
    std::vector<float> hm = make_ramp_f32(hm_w, hm_h, 0.0f, 10.0f);
    caliper::ShowOptions show_opts;
    show_opts.cmap = "magma";
    show_opts.rate_hz = 0.0;
    REQUIRE(sess.show(caliper::TensorView::from_vector(hm, {hm_h, hm_w}), "weights", show_opts));

    REQUIRE(sess.series(2.0, "loss"));
    REQUIRE(sess.series(1.0, "loss"));
    REQUIRE(sess.series(0.5, "loss"));
    REQUIRE(sess.series(0.25, "loss"));

    caliper::Scene sc = sess.scene("boxes_scene", true);
    std::vector<float> centers = {0.0f, 0.0f, 0.0f, 2.0f, 0.5f, -1.0f};
    std::vector<float> half_sizes = {0.5f, 0.5f, 0.5f, 0.4f, 0.4f, 0.4f};
    caliper::SceneBoxesOptions box_opts;
    box_opts.color = std::array<uint8_t, 4>{255u, 140u, 32u, 255u};
    box_opts.fill = true;
    box_opts.rate_hz = 0.0;
    REQUIRE(sc.boxes("boxes", caliper::TensorView::from_vector(centers, {2, 3}),
                     caliper::TensorView::from_vector(half_sizes, {2, 3}), box_opts));

    caliper::embed::CoreOptions core_opts;
    core_opts.data_dir = (scratch / "data").string();
    caliper::embed::Core core(core_opts);
    if (!core.attach_offscreen(640, 480, 1.0f)) {
        handle_no_gpu("offscreen attach failed (live-net): " + core.last_error());
        sess.close();
        return;
    }

    REQUIRE_MESSAGE(core.attach(sess), core.last_error());
    REQUIRE(core.live_attached());

    // Pump frames until heatmap, series, and scene arrive over loopback WebSocket
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    bool arrived = false;
    while (std::chrono::steady_clock::now() < deadline) {
        core.frame();
        const int n_views = core.live_view_count();
        const auto loss_vals = core.live_view_values("loss");
        const auto hm_info = core.live_view_info("weights");
        const auto sc_info = core.live_view_info("boxes_scene");
        if (n_views >= 3 && loss_vals.size() >= 4u && hm_info.has_value() && hm_info->width == hm_w &&
            sc_info.has_value() && sc_info->width > 0) {
            arrived = true;
            break;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    REQUIRE(arrived);
    CHECK(core.live_view_count() >= 3);

    const CaliperLiveStatus st = core.live_status();
    CHECK(st.attached == 1);
    CHECK(st.client_alive == 1);
    CHECK(st.views >= 3);

    const std::vector<float> loss = core.live_view_values("loss");
    REQUIRE(loss.size() == 4u);
    CHECK(loss[0] == doctest::Approx(2.0f));
    CHECK(loss[1] == doctest::Approx(1.0f));
    CHECK(loss[2] == doctest::Approx(0.5f));
    CHECK(loss[3] == doctest::Approx(0.25f));

    const caliper::embed::RgbaImage hm_px = core.live_view_readback("weights");
    REQUIRE_FALSE(hm_px.empty());
    CHECK(hm_px.width == hm_w);
    CHECK(hm_px.height == hm_h);
    CHECK(has_nonzero_rgb(hm_px));

    // Verify 3.2 scene view rendered into its target
    core.pump_frames(2);
    const caliper::embed::RgbaImage scene_px = core.live_view_readback("boxes_scene");
    REQUIRE_FALSE(scene_px.empty());
    CHECK(scene_px.width > 0);
    CHECK(scene_px.height > 0);

    // Resetting the live status window succeeds
    const CaliperLiveStatus st_reset = core.live_status(true);
    CHECK(st_reset.attached == 1);

    core.pump_frames(3);
    const caliper::embed::RgbaImage canvas = core.read_pixels();
    REQUIRE_FALSE(canvas.empty());
    CHECK(count_bright_pixels(canvas) > 0);

    const fs::path png_path = scratch / "live_net.png";
    REQUIRE(core.render_png(png_path.string(), 2));
    CHECK(verify_png_bytes(read_file_bytes(png_path), 640, 480));

    core.detach();
    CHECK_FALSE(core.live_attached());
    sess.close();
}

TEST_CASE("embed/live-shm: Caliper::Caliper open_local() -> Caliper::Embed attach(session) on macOS") {
    const fs::path scratch = fresh_scratch_dir("embed_live_shm");

    caliper::Session sess;
    caliper::LocalOptions lo;
    lo.session = "cpp-emb-" + std::to_string(static_cast<int>(getpid()));
    lo.script = "embed_shm_e2e";
    lo.data_dir = (scratch / "sess_data").string();
    lo.write_session_file = true;
    sess.open_local(lo);
    REQUIRE(sess.local_open());

    const int hm_w = 24, hm_h = 16;
    std::vector<float> hm = make_ramp_f32(hm_w, hm_h, -1.0f, 1.0f);
    caliper::ShowOptions show_opts;
    show_opts.cmap = "viridis";
    show_opts.rate_hz = 0.0;
    REQUIRE(sess.show(caliper::TensorView::from_vector(hm, {hm_h, hm_w}), "shm_hm", show_opts));
    REQUIRE(sess.series(4.0, "shm_loss"));
    REQUIRE(sess.series(2.0, "shm_loss"));
    REQUIRE(sess.series(1.0, "shm_loss"));

    caliper::embed::CoreOptions core_opts;
    core_opts.data_dir = (scratch / "core_data").string();
    caliper::embed::Core core(core_opts);
    if (!core.attach_offscreen(480, 360, 1.0f)) {
        handle_no_gpu("offscreen attach failed (live-shm): " + core.last_error());
        sess.close_local();
        return;
    }

    REQUIRE_MESSAGE(core.attach(sess), core.last_error());
    REQUIRE(core.live_attached());

    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(3);
    bool arrived = false;
    while (std::chrono::steady_clock::now() < deadline) {
        core.frame();
        const auto loss = core.live_view_values("shm_loss");
        const auto hm_info = core.live_view_info("shm_hm");
        if (core.live_view_count() >= 2 && loss.size() == 3u && hm_info.has_value() &&
            hm_info->width == hm_w && hm_info->height == hm_h) {
            arrived = true;
            break;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    REQUIRE(arrived);

    const std::vector<float> loss = core.live_view_values("shm_loss");
    REQUIRE(loss.size() == 3u);
    CHECK(loss[0] == doctest::Approx(4.0f));
    CHECK(loss[1] == doctest::Approx(2.0f));
    CHECK(loss[2] == doctest::Approx(1.0f));

    const caliper::embed::RgbaImage hm_px = core.live_view_readback("shm_hm");
    REQUIRE_FALSE(hm_px.empty());
    CHECK(hm_px.width == hm_w);
    CHECK(hm_px.height == hm_h);
    CHECK(has_nonzero_rgb(hm_px));

    core.pump_frames(3);
    const caliper::embed::RgbaImage canvas = core.read_pixels();
    REQUIRE_FALSE(canvas.empty());
    CHECK(count_bright_pixels(canvas) > 0);

    core.detach();
    CHECK_FALSE(core.live_attached());

    // Also verify attach_pid + explicit poll() against the same local session file
    REQUIRE_MESSAGE(core.attach_pid(static_cast<int32_t>(getpid()), (scratch / "sess_data").string()),
                    core.last_error());
    REQUIRE(core.live_attached());
    int updated = 0;
    for (int i = 0; i < 10; ++i) {
        const int r = core.poll();
        if (r > 0) updated += r;
        if (core.live_view_count() >= 2) break;
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    CHECK(updated >= 2);
    CHECK(core.live_view_count() >= 2);
    core.detach();
    CHECK_FALSE(core.live_attached());
    sess.close_local();
}

TEST_CASE("embed/window-hidden: CALIPER_CANVAS_WINDOW on hidden NSWindow with CPU and zero-copy MTLBuffer") {
    if (!caliper_test::metal_available()) {
        handle_no_gpu("no Metal device");
        return;
    }

    const fs::path scratch = fresh_scratch_dir("embed_hidden_window");

    // Declare window BEFORE Core so Core shuts down before NSView is destroyed.
    caliper_test::HiddenWindowMac win(480, 320);
    REQUIRE(win.native_view() != nullptr);
    REQUIRE(win.is_prohibited_and_invisible());

    caliper::embed::CoreOptions core_opts;
    core_opts.data_dir = (scratch / "data").string();
    caliper::embed::Core core(core_opts);
    if (!core.attach_window(win.native_view(), 480, 320, 1.0f)) {
        handle_no_gpu("window attach failed: " + core.last_error());
        return;
    }
    REQUIRE(core.canvas_attached());
    CHECK_FALSE(core.is_offscreen());
    CHECK(core.read_pixels().empty());  // offscreen-only canvas readback returns empty on window mode

    const int W = 48;
    const int H = 32;
    const std::vector<float> ramp = make_ramp_f32(W, H, 0.0f, 1.0f);
    const size_t data_bytes = ramp.size() * sizeof(float);

    // 1. CPU tensor via view_tensor
    caliper::embed::EmbedViewOptions vopts;
    vopts.cmap = "viridis";
    vopts.vmin = 0.0f;
    vopts.vmax = 1.0f;
    vopts.wait_gpu = true;
    const auto cpu_tv = caliper::TensorView::from_vector(ramp, {H, W});
    REQUIRE_MESSAGE(core.view_tensor("win_cpu_view", cpu_tv, vopts), core.last_error());

    // 2. Zero-copy MTLBuffer at nonzero byte offset (64) via view_tensor
    const size_t offset1 = 64u;
    std::vector<uint8_t> blob1(offset1 + data_bytes, 0xABu);
    std::memcpy(blob1.data() + offset1, ramp.data(), data_bytes);
    auto mtl_buf1 = caliper_test::make_metal_buffer(blob1.data(), blob1.size());
    REQUIRE(mtl_buf1.mtl_buffer != nullptr);
    const auto mtl_tv1 = caliper::TensorView::from_metal(
        mtl_buf1.mtl_buffer, offset1, caliper::DType::F32, {H, W}, {}, mtl_buf1.owner);
    REQUIRE_MESSAGE(core.view_tensor("win_mtl_view", mtl_tv1, vopts), core.last_error());

    // 3. CPU heatmap via show_heatmap
    caliper::embed::LiveApplyOptions lopts;
    lopts.cmap = "magma";
    lopts.vmin = 0.0f;
    lopts.vmax = 1.0f;
    lopts.wait_gpu = true;
    REQUIRE_MESSAGE(core.show_heatmap("win_cpu_live", cpu_tv, lopts), core.last_error());

    // 4. Zero-copy MTLBuffer at nonzero byte offset (128) via show_heatmap
    const size_t offset2 = 128u;
    std::vector<uint8_t> blob2(offset2 + data_bytes, 0xCDu);
    std::memcpy(blob2.data() + offset2, ramp.data(), data_bytes);
    auto mtl_buf2 = caliper_test::make_metal_buffer(blob2.data(), blob2.size());
    REQUIRE(mtl_buf2.mtl_buffer != nullptr);
    const auto mtl_tv2 = caliper::TensorView::from_metal(
        mtl_buf2.mtl_buffer, offset2, caliper::DType::F32, {H, W}, {}, mtl_buf2.owner);
    REQUIRE_MESSAGE(core.show_heatmap("win_mtl_live", mtl_tv2, lopts), core.last_error());

    // Pump frames on the hidden native window canvas
    core.pump_frames(3);
    CHECK(win.is_prohibited_and_invisible());

    // Verify view_info and view_readback (CPU vs zero-copy MTLBuffer byte-identical)
    auto cpu_vi = core.view_info("win_cpu_view");
    auto mtl_vi = core.view_info("win_mtl_view");
    REQUIRE(cpu_vi.has_value());
    REQUIRE(mtl_vi.has_value());
    CHECK(cpu_vi->width == W);
    CHECK(cpu_vi->height == H);
    CHECK(cpu_vi->imported == 0);
    CHECK(mtl_vi->width == W);
    CHECK(mtl_vi->height == H);
    CHECK(mtl_vi->imported == 1);
    CHECK(std::string(mtl_vi->path) == "compute-imported");

    const caliper::embed::RgbaImage cpu_px = core.view_readback("win_cpu_view");
    const caliper::embed::RgbaImage mtl_px = core.view_readback("win_mtl_view");
    REQUIRE_FALSE(cpu_px.empty());
    REQUIRE_FALSE(mtl_px.empty());
    CHECK(cpu_px.width == W);
    CHECK(cpu_px.height == H);
    CHECK(has_nonzero_rgb(cpu_px));
    CHECK(mtl_px.pixels == cpu_px.pixels);

    // Verify live_view_info and live_view_readback (CPU vs zero-copy MTLBuffer byte-identical)
    auto cpu_li = core.live_view_info("win_cpu_live");
    auto mtl_li = core.live_view_info("win_mtl_live");
    REQUIRE(cpu_li.has_value());
    REQUIRE(mtl_li.has_value());
    CHECK(cpu_li->width == W);
    CHECK(cpu_li->height == H);
    CHECK(cpu_li->imported == 0);
    CHECK(mtl_li->width == W);
    CHECK(mtl_li->height == H);
    CHECK(mtl_li->imported == 1);
    CHECK(std::string(mtl_li->path) == "compute-imported");

    const caliper::embed::RgbaImage cpu_lpx = core.live_view_readback("win_cpu_live");
    const caliper::embed::RgbaImage mtl_lpx = core.live_view_readback("win_mtl_live");
    REQUIRE_FALSE(cpu_lpx.empty());
    REQUIRE_FALSE(mtl_lpx.empty());
    CHECK(cpu_lpx.width == W);
    CHECK(cpu_lpx.height == H);
    CHECK(has_nonzero_rgb(cpu_lpx));
    CHECK(mtl_lpx.pixels == cpu_lpx.pixels);

    CHECK(win.is_prohibited_and_invisible());
}

#endif  // __APPLE__
