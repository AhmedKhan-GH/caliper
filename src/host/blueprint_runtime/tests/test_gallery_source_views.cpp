// GPU gallery, picking, and 60 Hz benchmark tests for direct source-bound views (PR 2A, M15).
#include "blueprint_runtime/blueprint_offscreen.h"
#include "blueprint_runtime/blueprint_runtime.h"

#include "blueprint_test_canvas.h"
#include "blueprint_test_data.h"
#include "export_service.h"
#include "live/ui_scene_host.h"

#if defined(__APPLE__)
#include "gfx/metal_backend.h"
#include "gfx/shaders/generated/programs_metal.h"
extern "C" void* objc_autoreleasePoolPush(void);
extern "C" void objc_autoreleasePoolPop(void* pool);
#endif

#include <caliper_builder/blueprint/format.h>
#include <caliper_builder/blueprint/validate.h>
#include <caliper_builder/programs/pieces.h>
#include <caliper_builder/session/history.h>
#include <caliper_builder/session/piece_commands.h>
#include <caliper_builder/session/values.h>

#include <doctest/doctest.h>
#include <imgui.h>
#include <stb_image.h>

#include <algorithm>
#include <cfloat>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

using namespace caliper_host;
using namespace blueprint_test;
namespace blueprint = caliper_builder::blueprint;
namespace pg = caliper_builder::programs;
namespace fs = std::filesystem;

#if defined(__APPLE__)
namespace {

struct ScopedAutoreleasePool {
    void* pool = nullptr;
    ScopedAutoreleasePool() : pool(objc_autoreleasePoolPush()) {}
    ~ScopedAutoreleasePool() {
        if (pool) objc_autoreleasePoolPop(pool);
    }
    ScopedAutoreleasePool(const ScopedAutoreleasePool&) = delete;
    ScopedAutoreleasePool& operator=(const ScopedAutoreleasePool&) = delete;
};

constexpr int kGalleryW = 960;
constexpr int kGalleryH = 600;
constexpr std::size_t kMaxGalleryPngBytes = 200u * 1024u;
constexpr double kGalleryDiffTol = 0.005;
constexpr double kSixtyHzMs = 1000.0 / 60.0;
constexpr std::size_t kMaxLuauPeakBytes = 2u * 1024u * 1024u;

bool update_gallery_mode() {
    const char* env = std::getenv("CALIPER_TEST_UPDATE_GALLERY");
    return env && env[0] == '1';
}

std::string read_text_file(const fs::path& p) {
    std::ifstream in(p, std::ios::binary);
    std::ostringstream ss;
    ss << in.rdbuf();
    return ss.str();
}

void write_binary_file(const fs::path& p, const std::string& bytes) {
    std::error_code ec;
    fs::create_directories(p.parent_path(), ec);
    std::ofstream out(p, std::ios::binary | std::ios::trunc);
    REQUIRE_MESSAGE(out.good(), "failed to open " << p.string());
    out.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
    REQUIRE_MESSAGE(out.good(), "failed to write " << p.string());
}

bool decode_png_rgba(const std::string& png_bytes, int* out_w, int* out_h, std::vector<uint8_t>* out_rgba) {
    int w = 0, h = 0, comp = 0;
    unsigned char* px = stbi_load_from_memory(
        reinterpret_cast<const stbi_uc*>(png_bytes.data()),
        static_cast<int>(png_bytes.size()),
        &w,
        &h,
        &comp,
        4);
    if (!px) return false;
    *out_w = w;
    *out_h = h;
    out_rgba->assign(px, px + static_cast<std::size_t>(w) * static_cast<std::size_t>(h) * 4u);
    stbi_image_free(px);
    return true;
}

double image_diff_ratio(const std::vector<uint8_t>& a, const std::vector<uint8_t>& b, int channel_tol = 4) {
    if (a.size() != b.size() || a.empty()) return 1.0;
    const std::size_t n_px = a.size() / 4u;
    std::size_t diff = 0;
    for (std::size_t i = 0; i < n_px; ++i) {
        const std::size_t idx = i * 4u;
        const int dr = std::abs(static_cast<int>(a[idx + 0]) - static_cast<int>(b[idx + 0]));
        const int dg = std::abs(static_cast<int>(a[idx + 1]) - static_cast<int>(b[idx + 1]));
        const int db = std::abs(static_cast<int>(a[idx + 2]) - static_cast<int>(b[idx + 2]));
        if (dr > channel_tol || dg > channel_tol || db > channel_tol) ++diff;
    }
    return static_cast<double>(diff) / static_cast<double>(n_px);
}

void attach_metal(BlueprintRuntime& rt, BlueprintOffscreen* c) {
    rt.set_scene_layer([dev = c->native_device(), q = c->native_queue()](
                           std::unique_ptr<caliper_gfx::Backend>* owned,
                           caliper_gfx::Backend** gfx,
                           const caliper_gfx::ProgramDesc** programs,
                           std::string* err) {
        *owned = caliper_gfx::make_metal_backend(dev, q);
        if (!*owned) {
            if (err) *err = "no Metal backend";
            return false;
        }
        *gfx = owned->get();
        *programs = caliper_gfx::shaders::kMetalPrograms;
        return true;
    });
}

class FixedPanelSource final : public BlueprintPanelSource {
public:
    std::map<std::string, PanelData> panels;
    uint64_t rev = 1;

    PanelData resolve(const blueprint::Blueprint& bp, std::string_view panel_id) override {
        const auto it = panels.find(std::string(panel_id));
        if (it != panels.end()) return it->second;
        PanelData empty;
        empty.panel = std::string(panel_id);
        if (const blueprint::Panel* p = bp.find_panel(panel_id)) empty.primitive = p->primitive;
        return empty;
    }

    uint64_t revision() const override { return rev; }
};

// Rich deterministic 1024x1024 multi-scale ReLU activation tensor with seamless spiral and Gabor peaks.
std::vector<float> make_activation_1024() {
    constexpr int kSide = 1024;
    std::vector<float> vals(static_cast<std::size_t>(kSide) * static_cast<std::size_t>(kSide));
    const float inv = 1.0f / static_cast<float>(kSide - 1);
    constexpr float kTwoPi = 6.28318530718f;
    for (int r = 0; r < kSide; ++r) {
        const float y = static_cast<float>(r) * inv * 2.0f - 1.0f;
        for (int c = 0; c < kSide; ++c) {
            const float x = static_cast<float>(c) * inv * 2.0f - 1.0f;
            const float dx0 = x - 0.04f;
            const float dy0 = y + 0.02f;
            const float r0 = std::hypot(dx0, dy0);
            const float r1 = std::hypot(x + 0.44f, y - 0.36f);
            const float r2 = std::hypot(x - 0.44f, y - 0.38f);
            const float r3 = std::hypot(x + 0.38f, y + 0.42f);
            const float env0 = std::exp(-r0 * r0 * 13.5f);
            const float env1 = std::exp(-r1 * r1 * 26.0f);
            const float env2 = std::exp(-r2 * r2 * 26.0f);
            const float env3 = std::exp(-r3 * r3 * 28.0f);
            // Integer angular harmonic (1.0 * atan2) keeps the spiral seamless with zero branch cut.
            const float wave =
                0.95f * env0 * (0.55f + 0.45f * std::cos(kTwoPi * r0 * 6.0f + std::atan2(dy0, dx0))) +
                0.78f * env1 * std::max(0.0f, std::cos(kTwoPi * (x * 4.5f + y * 3.5f))) +
                0.82f * env2 * (0.5f + 0.5f * std::cos(kTwoPi * r2 * 8.5f)) +
                0.72f * env3 * std::max(0.0f, std::cos(kTwoPi * (x * 5.0f - y * 4.0f)));
            // ReLU threshold produces authentic dark zero-activation baseline around bright peaks.
            const float relu = std::max(0.0f, (wave - 0.22f) / 0.78f);
            // Quantize to 16 crisp activation levels for clean topographic readability and compact PNGs.
            const float q = std::floor(std::clamp(relu, 0.0f, 1.0f) * 16.0f + 0.5f) / 16.0f;
            vals[static_cast<std::size_t>(r) * static_cast<std::size_t>(kSide) + static_cast<std::size_t>(c)] = q;
        }
    }
    return vals;
}

// Structured 1,000,000-point 3-D harmonic torus-ribbon manifold: (1000000, 4) float32 [x, y, z, color_scalar].
std::vector<float> make_manifold_1m() {
    constexpr int kNu = 1000;
    constexpr int kNv = 1000;
    constexpr std::size_t kTotal = static_cast<std::size_t>(kNu) * static_cast<std::size_t>(kNv);
    std::vector<float> pts(kTotal * 4u);
    constexpr float kTwoPi = 6.28318530718f;
    const float inv_u = kTwoPi / static_cast<float>(kNu);
    const float inv_v = kTwoPi / static_cast<float>(kNv);

    for (int iu = 0; iu < kNu; ++iu) {
        const float u = static_cast<float>(iu) * inv_u;
        const float cu = std::cos(u);
        const float su = std::sin(u);
        const float c3u = std::cos(3.0f * u);
        const float s3u = std::sin(3.0f * u);
        const float c2u = std::cos(2.0f * u);
        const float s2u = std::sin(2.0f * u);
        const float major = 0.72f + 0.16f * c3u;
        const float lift = 0.24f * s3u;
        const float twist = 1.5f * u;
        for (int iv = 0; iv < kNv; ++iv) {
            const float v = static_cast<float>(iv) * inv_v;
            const float r_minor = 0.22f + 0.08f * std::cos(2.0f * v + twist);
            const float cv = std::cos(v + 0.5f * s2u);
            const float sv = std::sin(v + 0.5f * c2u);
            const float radial = major + r_minor * cv;
            const float x = radial * cu;
            const float y = lift + r_minor * sv + 0.06f * std::sin(4.0f * u - 2.0f * v);
            const float z = radial * su;
            const float scalar = std::clamp(
                0.5f + 0.34f * std::sin(u + 0.5f * v) + 0.16f * std::cos(3.0f * u - v),
                0.0f,
                1.0f);
            const std::size_t off = (static_cast<std::size_t>(iu) * static_cast<std::size_t>(kNv) +
                                     static_cast<std::size_t>(iv)) * 4u;
            pts[off + 0] = x;
            pts[off + 1] = y;
            pts[off + 2] = z;
            pts[off + 3] = scalar;
        }
    }
    return pts;
}

double percentile(std::vector<double> xs, double p) {
    if (xs.empty()) return 0.0;
    std::sort(xs.begin(), xs.end());
    const double idx = std::clamp(p, 0.0, 1.0) * static_cast<double>(xs.size() - 1);
    const std::size_t lo = static_cast<std::size_t>(std::floor(idx));
    const std::size_t hi = std::min(xs.size() - 1, lo + 1);
    const double frac = idx - static_cast<double>(lo);
    return xs[lo] * (1.0 - frac) + xs[hi] * frac;
}

std::size_t count_distinct_colors(const std::vector<uint8_t>& rgba) {
    // Quantize to 5 bits/channel so rich colormapped output has hundreds of distinct buckets.
    std::vector<uint8_t> seen(32768u, 0u);
    std::size_t distinct = 0;
    const std::size_t n = rgba.size() / 4u;
    for (std::size_t i = 0; i < n; i += 4u) {
        const std::size_t key =
            (static_cast<std::size_t>(rgba[i * 4 + 0] >> 3) << 10) |
            (static_cast<std::size_t>(rgba[i * 4 + 1] >> 3) << 5) |
            static_cast<std::size_t>(rgba[i * 4 + 2] >> 3);
        if (!seen[key]) {
            seen[key] = 1u;
            ++distinct;
        }
    }
    return distinct;
}

blueprint::Piece make_inline_ui_piece(std::string name, std::string luau_src) {
    blueprint::Piece p;
    p.name = std::move(name);
    p.version = 1;
    p.ui = blueprint::Ui{8.0};
    p.files["ui.luau"] = std::move(luau_src);
    p.hash = pg::piece_hash(p);
    return p;
}

blueprint::StateVar make_number_state(std::string id, double initial = 0.0) {
    blueprint::StateVar s;
    s.id = std::move(id);
    s.type = blueprint::StateType::number;
    s.default_value = initial;
    return s;
}

blueprint::StateVar make_string_state(std::string id, std::string initial = "") {
    blueprint::StateVar s;
    s.id = std::move(id);
    s.type = blueprint::StateType::text;
    s.default_value = std::move(initial);
    return s;
}

double read_state_num(const caliper_builder::ValueStore& values, const std::string& id, double fallback = 0.0) {
    blueprint::Reference ref;
    ref.kind = blueprint::Reference::Kind::state;
    ref.target = id;
    const nlohmann::json v = values.value(ref);
    return v.is_number() ? v.get<double>() : fallback;
}

std::string read_state_str(const caliper_builder::ValueStore& values, const std::string& id) {
    blueprint::Reference ref;
    ref.kind = blueprint::Reference::Kind::state;
    ref.target = id;
    const nlohmann::json v = values.value(ref);
    return v.is_string() ? v.get<std::string>() : std::string();
}

void set_state_num(caliper_builder::ValueStore& values, const std::string& id, double v) {
    const caliper_builder::Error err =
        values.set_state(id, nlohmann::json(v), "test", caliper_builder::CommandOrigin::ui, nullptr);
    REQUIRE_MESSAGE(err.ok(), err.message);
}

void check_or_update_gallery_png(const fs::path& ref_path, const std::vector<uint8_t>& rgba, int w, int h) {
    std::string png;
    REQUIRE(export_encode_png(rgba.data(), static_cast<uint32_t>(w), static_cast<uint32_t>(h), &png));
    CHECK_MESSAGE(
        png.size() < kMaxGalleryPngBytes,
        ref_path.filename().string() << " PNG size " << png.size() << " bytes exceeds 200 KB cap");
    if (update_gallery_mode()) {
        write_binary_file(ref_path, png);
        MESSAGE("Wrote gallery PNG " << ref_path.filename().string() << " (" << png.size() << " bytes)");
        return;
    }
    REQUIRE_MESSAGE(fs::exists(ref_path), "missing reference gallery PNG: " << ref_path.string());
    const std::string ref_bytes = read_text_file(ref_path);
    int rw = 0, rh = 0;
    std::vector<uint8_t> ref_rgba;
    REQUIRE(decode_png_rgba(ref_bytes, &rw, &rh, &ref_rgba));
    REQUIRE(rw == w);
    REQUIRE(rh == h);
    const double diff = image_diff_ratio(rgba, ref_rgba);
    CHECK_MESSAGE(diff <= kGalleryDiffTol, ref_path.filename().string() << " diff ratio " << diff);
}

}  // namespace

TEST_SUITE("gpu") {

static void activation_gallery(bool benchmark) {
    BlueprintOffscreen* c = canvas();
    if (!c) return;
    REQUIRE(c->resize(kGalleryW, kGalleryH));

    const fs::path ws = fs::path(CALIPER_GALLERY_DIR) / "source_views";
    const fs::path bp_path = ws / "activation_1024.blueprint.toml";
    const fs::path png_path = ws / "activation_1024.png";

    const auto parsed = blueprint::parse_toml(read_text_file(bp_path));
    REQUIRE_MESSAGE(parsed.ok(), (parsed.diagnostics.empty() ? "" : parsed.diagnostics[0].message));
    const blueprint::Blueprint& bp = parsed.blueprint;
    const auto val = blueprint::validate(bp);
    REQUIRE_MESSAGE(val.ok(), (val.diagnostics.empty() ? "" : val.diagnostics[0].message));

    // Verify workspace piece hash matches manifest and blueprint pin.
    REQUIRE(bp.programs.size() == 1);
    REQUIRE(bp.programs[0].piece.has_value());
    const auto fp = caliper_builder::resolve_blueprint_pin(
        caliper_builder::PieceLibrary::builtin(), ws.string(), bp, *bp.programs[0].piece);
    REQUIRE_MESSAGE(!fp.error, fp.error.message);
    const std::string actual_hash = pg::piece_hash(fp.piece);
    if (update_gallery_mode()) {
        MESSAGE("activation_1024 piece_hash = " << actual_hash);
    }
    REQUIRE_MESSAGE(
        actual_hash == bp.programs[0].piece->hash,
        "activation_1024 hash mismatch: actual=" << actual_hash << " pinned=" << bp.programs[0].piece->hash);

    const std::vector<float> act = make_activation_1024();
    FixedPanelSource source;
    source.panels["activation_stage"] = data(
        {f32("conv_map", "conv_map", {1024, 1024}, act)},
        blueprint::Primitive::ui,
        "activation_stage");

    caliper_builder::ValueStore values;
    values.reset(bp);
    caliper_builder::StepHistory history;

    std::unique_ptr<BlueprintRuntime> rt;
    c->with_context([&] {
        rt = std::make_unique<BlueprintRuntime>(c->textures());
        rt->set_isolated(ws.string());
        rt->set_instrument_state(&values, &history);
        rt->set_source(&source);
        attach_metal(*rt, c);
        rt->set_blueprint(bp);
    });

    // Render gallery showcase image after warm-up frames.
    std::vector<uint8_t> rgba;
    std::string why;
    for (int f = 0; f < 4; ++f) {
        ScopedAutoreleasePool pool;
        REQUIRE_MESSAGE(
            c->render_step(
                1.0f / 60.0f,
                [f](ImGuiIO& io) {
                    if (f == 0) {
                        io.AddFocusEvent(true);
                        io.AddMousePosEvent(-FLT_MAX, -FLT_MAX);
                    }
                },
                [&](const ImRect& area) { rt->draw(area, c->look()); },
                (f == 3) ? &rgba : nullptr,
                &why),
            why);
    }

    const auto out0 = rt->ui_panel_output("activation_stage");
    REQUIRE(out0.has_value());
    REQUIRE_MESSAGE(out0->error.ok(), out0->error.message);
    CHECK(out0->missing_sources.empty());
    CHECK(out0->clipped_text.empty());
    CHECK(out0->overlapping_text.empty());
    CHECK(out0->peak_memory_bytes < kMaxLuauPeakBytes);
    CHECK(count_distinct_colors(rgba) >= 80);

    check_or_update_gallery_png(png_path, rgba, kGalleryW, kGalleryH);

    // Exercise range changes for 60 frames. Measure frame time only in the optional benchmark.
    std::vector<double> frame_ms;
    frame_ms.reserve(60);
    std::size_t max_luau_peak = out0->peak_memory_bytes;
    for (int f = 0; f < 60; ++f) {
        ScopedAutoreleasePool pool;
        const double t = static_cast<double>(f) / 59.0;
        set_state_num(values, "vmin", 0.25 * t);
        set_state_num(values, "vmax", 1.0 - 0.25 * t);

        const auto t0 = benchmark ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        REQUIRE_MESSAGE(
            c->render_step(
                1.0f / 60.0f,
                nullptr,
                [&](const ImRect& area) { rt->draw(area, c->look()); },
                nullptr,
                &why),
            why);
        if (benchmark) {
            frame_ms.push_back(std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - t0).count());
        }

        const auto out = rt->ui_panel_output("activation_stage");
        REQUIRE(out.has_value());
        REQUIRE_MESSAGE(out->error.ok(), out->error.message);
        max_luau_peak = std::max(max_luau_peak, out->peak_memory_bytes);
    }

    if (benchmark) {
        const double med = percentile(frame_ms, 0.50);
        const double p95 = percentile(frame_ms, 0.95);
        MESSAGE("BENCH activation_1024 (60 frames range scrub): median=" << med << " ms, p95=" << p95
                << " ms, 60 Hz target=" << kSixtyHzMs << " ms, luau_peak_bytes=" << max_luau_peak);
    }
    CHECK(max_luau_peak < kMaxLuauPeakBytes);

    c->with_context([&] { rt.reset(); });
}

static void points_gallery(bool benchmark) {
    BlueprintOffscreen* c = canvas();
    if (!c) return;
    REQUIRE(c->resize(kGalleryW, kGalleryH));

    const fs::path ws = fs::path(CALIPER_GALLERY_DIR) / "source_views";
    const fs::path bp_path = ws / "points_1m.blueprint.toml";
    const fs::path png_path = ws / "points_1m.png";

    const auto parsed = blueprint::parse_toml(read_text_file(bp_path));
    REQUIRE_MESSAGE(parsed.ok(), (parsed.diagnostics.empty() ? "" : parsed.diagnostics[0].message));
    const blueprint::Blueprint& bp = parsed.blueprint;
    const auto val = blueprint::validate(bp);
    REQUIRE_MESSAGE(val.ok(), (val.diagnostics.empty() ? "" : val.diagnostics[0].message));

    REQUIRE(bp.programs.size() == 1);
    REQUIRE(bp.programs[0].piece.has_value());
    const auto fp = caliper_builder::resolve_blueprint_pin(
        caliper_builder::PieceLibrary::builtin(), ws.string(), bp, *bp.programs[0].piece);
    REQUIRE_MESSAGE(!fp.error, fp.error.message);
    const std::string actual_hash = pg::piece_hash(fp.piece);
    if (update_gallery_mode()) {
        MESSAGE("points_1m piece_hash = " << actual_hash);
    }
    REQUIRE_MESSAGE(
        actual_hash == bp.programs[0].piece->hash,
        "points_1m hash mismatch: actual=" << actual_hash << " pinned=" << bp.programs[0].piece->hash);

    const std::vector<float> manifold = make_manifold_1m();
    FixedPanelSource source;
    source.panels["manifold_stage"] = data(
        {f32("manifold", "manifold", {1000000, 4}, manifold)},
        blueprint::Primitive::ui,
        "manifold_stage");

    caliper_builder::ValueStore values;
    values.reset(bp);
    caliper_builder::StepHistory history;

    std::unique_ptr<BlueprintRuntime> rt;
    c->with_context([&] {
        rt = std::make_unique<BlueprintRuntime>(c->textures());
        rt->set_isolated(ws.string());
        rt->set_instrument_state(&values, &history);
        rt->set_source(&source);
        attach_metal(*rt, c);
        rt->set_blueprint(bp);
    });

    // Warm-up frames (Frame 1 uploads the 1,000,000 points to Metal; frames 2-4 render steady state).
    std::vector<uint8_t> rgba;
    std::string why;
    for (int f = 0; f < 4; ++f) {
        ScopedAutoreleasePool pool;
        REQUIRE_MESSAGE(
            c->render_step(
                1.0f / 60.0f,
                [f](ImGuiIO& io) {
                    if (f == 0) {
                        io.AddFocusEvent(true);
                        io.AddMousePosEvent(-FLT_MAX, -FLT_MAX);
                    }
                },
                [&](const ImRect& area) { rt->draw(area, c->look()); },
                (f == 3) ? &rgba : nullptr,
                &why),
            why);
    }

    const auto out0 = rt->ui_panel_output("manifold_stage");
    REQUIRE(out0.has_value());
    REQUIRE_MESSAGE(out0->error.ok(), out0->error.message);
    CHECK(out0->missing_sources.empty());
    CHECK(out0->clipped_text.empty());
    CHECK(out0->overlapping_text.empty());
    CHECK(out0->peak_memory_bytes < kMaxLuauPeakBytes);
    CHECK(count_distinct_colors(rgba) >= 80);

    check_or_update_gallery_png(png_path, rgba, kGalleryW, kGalleryH);

    // Exercise camera changes for 60 frames. Measure frame time only in the optional benchmark.
    std::vector<double> frame_ms;
    frame_ms.reserve(60);
    std::size_t max_luau_peak = out0->peak_memory_bytes;
    for (int f = 0; f < 60; ++f) {
        ScopedAutoreleasePool pool;
        set_state_num(values, "azimuth", 34.0 + 2.0 * static_cast<double>(f + 1));

        const auto t0 = benchmark ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        REQUIRE_MESSAGE(
            c->render_step(
                1.0f / 60.0f,
                nullptr,
                [&](const ImRect& area) { rt->draw(area, c->look()); },
                nullptr,
                &why),
            why);
        if (benchmark) {
            frame_ms.push_back(std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - t0).count());
        }

        const auto out = rt->ui_panel_output("manifold_stage");
        REQUIRE(out.has_value());
        REQUIRE_MESSAGE(out->error.ok(), out->error.message);
        max_luau_peak = std::max(max_luau_peak, out->peak_memory_bytes);
    }

    if (benchmark) {
        const double med = percentile(frame_ms, 0.50);
        const double p95 = percentile(frame_ms, 0.95);
        MESSAGE("BENCH points_1m (60 frames 3-D orbit): median=" << med << " ms, p95=" << p95
                << " ms, 60 Hz target=" << kSixtyHzMs << " ms, luau_peak_bytes=" << max_luau_peak);
    }
    CHECK(max_luau_peak < kMaxLuauPeakBytes);

    c->with_context([&] { rt.reset(); });
}

TEST_CASE("gallery source views: 1024x1024 activation map renders via GPU shader colormap") {
    activation_gallery(false);
}

TEST_CASE("gallery source views: 1,000,000-point 3-D manifold renders via GPU points@1") {
    points_gallery(false);
}

TEST_CASE("gallery source benchmark: 1024x1024 activation map" * doctest::skip()) {
    activation_gallery(true);
}

TEST_CASE("gallery source benchmark: 1,000,000-point 3-D manifold" * doctest::skip()) {
    points_gallery(true);
}

TEST_CASE("gallery source views: GPU click picking returns source row and texel keys") {
    BlueprintOffscreen* c = canvas();
    if (!c) return;
    REQUIRE(c->resize(640, 400));

    const std::string src = R"luau(
--!strict
return {
    draw = function(ctx: UiContext): ()
        ui.row(function()
            if scene.begin("vp", 280, 280, {
                center_x = 0.0,
                center_y = 0.0,
                half_height = 1.0,
                y_down = false,
                interactive = false,
            }) then
                scene.points("cloud", {
                    source = "probe_cloud",
                    x = 1,
                    y = 2,
                    color_col = 3,
                    colormap = "turbo",
                    vmin = 0.0,
                    vmax = 1.0,
                    size = 32.0,
                })
                local r = scene.rect()
                local px2, py2 = scene.world_to_pixels(0.0, 0.0)
                if ctx.frame == 1 then
                    state.set("pt_click_x", r.x + px2)
                    state.set("pt_click_y", r.y + py2)
                end
                local inp = scene.finish()
                if inp.pick then
                    state.set("pt_entity", inp.pick.entity or "")
                    state.set("pt_space", inp.pick.space or "")
                    state.set("pt_index", inp.pick.index or -1)
                    state.set("pt_row", inp.pick.row or -1)
                end
            end

            local img = ui.image("act_pick", "probe_img", {
                width = 256,
                height = 256,
                colormap = "viridis",
                min = 0.0,
                max = 255.0,
                border = true,
            })
            if img.pick then
                state.set("img_entity", img.pick.entity or "")
                state.set("img_space", img.pick.space or "")
                state.set("img_index", img.pick.index or -1)
                state.set("img_tx", img.tex_x or -1)
                state.set("img_ty", img.tex_y or -1)
                state.set("img_val", img.pick.value or -1)
            end
        end)
    end,
}
)luau";

    blueprint::Piece piece = make_inline_ui_piece("source_pick_probe", src);
    blueprint::Blueprint bp;
    bp.version = blueprint::kFormatVersion;
    blueprint::Panel panel;
    panel.id = "main";
    panel.primitive = blueprint::Primitive::ui;
    blueprint::SlotValue cloud_sv;
    cloud_sv.bindings = {"probe_cloud"};
    panel.bind["probe_cloud"] = cloud_sv;
    blueprint::SlotValue img_sv;
    img_sv.bindings = {"probe_img"};
    panel.bind["probe_img"] = img_sv;
    bp.panels.push_back(panel);
    bp.states.push_back(make_number_state("pt_click_x", 0.0));
    bp.states.push_back(make_number_state("pt_click_y", 0.0));
    bp.states.push_back(make_string_state("pt_entity", ""));
    bp.states.push_back(make_string_state("pt_space", ""));
    bp.states.push_back(make_number_state("pt_index", -1.0));
    bp.states.push_back(make_number_state("pt_row", -1.0));
    bp.states.push_back(make_string_state("img_entity", ""));
    bp.states.push_back(make_string_state("img_space", ""));
    bp.states.push_back(make_number_state("img_index", -1.0));
    bp.states.push_back(make_number_state("img_tx", -1.0));
    bp.states.push_back(make_number_state("img_ty", -1.0));
    bp.states.push_back(make_number_state("img_val", -1.0));
    bp.pieces.push_back(piece);
    blueprint::Program prog;
    prog.id = "ui_prog";
    prog.panel = "main";
    prog.piece = blueprint::PieceRef{piece.name, piece.version, piece.hash, blueprint::PieceFrom::inline_piece};
    bp.programs.push_back(prog);

    // Row 2 sits at (0.0, 0.0) so clicking the viewport center hits row 2!
    const std::vector<float> cloud = {
        -0.75f, -0.75f, 0.1f,
         0.75f, -0.75f, 0.4f,
         0.00f,  0.00f, 0.8f,
         0.75f,  0.75f, 1.0f,
    };
    std::vector<float> img16(16u * 16u);
    for (int r = 0; r < 16; ++r) {
        for (int col = 0; col < 16; ++col) {
            img16[static_cast<std::size_t>(r * 16 + col)] = static_cast<float>(r * 16 + col);
        }
    }

    FixedPanelSource source;
    source.panels["main"] = data(
        {
            f32("probe_cloud", "probe_cloud", {4, 3}, cloud),
            f32("probe_img", "probe_img", {16, 16}, img16),
        },
        blueprint::Primitive::ui,
        "main");

    caliper_builder::ValueStore values;
    values.reset(bp);
    caliper_builder::StepHistory history;

    std::unique_ptr<BlueprintRuntime> rt;
    c->with_context([&] {
        rt = std::make_unique<BlueprintRuntime>(c->textures());
        rt->set_instrument_state(&values, &history);
        rt->set_source(&source);
        attach_metal(*rt, c);
        rt->set_blueprint(bp);
    });

    std::string why;
    std::vector<uint8_t> rgba;
    for (int f = 0; f < 2; ++f) {
        ScopedAutoreleasePool pool;
        REQUIRE_MESSAGE(
            c->render_step(
                1.0f / 60.0f,
                nullptr,
                [&](const ImRect& area) { rt->draw(area, c->look()); },
                (f == 1) ? &rgba : nullptr,
                &why),
            why);
    }
    CHECK(count_distinct_colors(rgba) >= 40);

    // Locate image widget and point 2 screen coordinates.
    const float pt_x = static_cast<float>(read_state_num(values, "pt_click_x"));
    const float pt_y = static_cast<float>(read_state_num(values, "pt_click_y"));
    REQUIRE(pt_x > 10.0f);
    REQUIRE(pt_y > 10.0f);

    float img_click_x = 0.0f, img_click_y = 0.0f;
    const auto out1 = rt->ui_panel_output("main");
    REQUIRE(out1.has_value());
    REQUIRE_MESSAGE(out1->error.ok(), out1->error.message);
    CHECK(out1->missing_sources.empty());
    for (const auto& w : out1->widgets) {
        if (w.kind == "image" && w.label == "act_pick") {
            // Aim at center of texel (tx = 5, ty = 7) in 256x256 (16 px per texel).
            img_click_x = w.rect[0] + 5.5f * 16.0f;
            img_click_y = w.rect[1] + 7.5f * 16.0f;
        }
    }
    REQUIRE(img_click_x > 10.0f);

    // Click row 2 in the GPU scene viewport and poll until GPU pick readback arrives.
    {
        ScopedAutoreleasePool pool;
        REQUIRE_MESSAGE(
            c->render_step(
                1.0f / 60.0f,
                [&](ImGuiIO& io) {
                    io.AddMousePosEvent(pt_x, pt_y);
                    io.AddMouseButtonEvent(ImGuiMouseButton_Left, true);
                },
                [&](const ImRect& area) { rt->draw(area, c->look()); },
                nullptr,
                &why),
            why);
    }
    for (int f = 0; f < 6; ++f) {
        ScopedAutoreleasePool pool;
        REQUIRE_MESSAGE(
            c->render_step(
                1.0f / 60.0f,
                [&](ImGuiIO& io) {
                    io.AddMousePosEvent(pt_x, pt_y);
                    if (f == 0) io.AddMouseButtonEvent(ImGuiMouseButton_Left, false);
                },
                [&](const ImRect& area) { rt->draw(area, c->look()); },
                nullptr,
                &why),
            why);
        if (read_state_num(values, "pt_index", -1.0) >= 0.0) break;
    }

    CHECK(read_state_str(values, "pt_entity") == "probe_cloud");
    CHECK(read_state_str(values, "pt_space") == "probe_cloud");
    CHECK(read_state_num(values, "pt_index", -1.0) == doctest::Approx(2.0));
    CHECK(read_state_num(values, "pt_row", -1.0) == doctest::Approx(2.0));

    // Click texel (5, 7) in source-bound GPU ui.image.
    {
        ScopedAutoreleasePool pool;
        REQUIRE_MESSAGE(
            c->render_step(
                1.0f / 60.0f,
                [&](ImGuiIO& io) {
                    io.AddMousePosEvent(img_click_x, img_click_y);
                    io.AddMouseButtonEvent(ImGuiMouseButton_Left, true);
                },
                [&](const ImRect& area) { rt->draw(area, c->look()); },
                nullptr,
                &why),
            why);
    }
    {
        ScopedAutoreleasePool pool;
        REQUIRE_MESSAGE(
            c->render_step(
                1.0f / 60.0f,
                [&](ImGuiIO& io) {
                    io.AddMousePosEvent(img_click_x, img_click_y);
                    io.AddMouseButtonEvent(ImGuiMouseButton_Left, false);
                },
                [&](const ImRect& area) { rt->draw(area, c->look()); },
                nullptr,
                &why),
            why);
    }

    CHECK(read_state_str(values, "img_entity") == "probe_img");
    CHECK(read_state_str(values, "img_space") == "probe_img");
    CHECK(read_state_num(values, "img_tx", -1.0) == doctest::Approx(5.0));
    CHECK(read_state_num(values, "img_ty", -1.0) == doctest::Approx(7.0));
    CHECK(read_state_num(values, "img_index", -1.0) == doctest::Approx(7.0 * 16.0 + 5.0));
    CHECK(read_state_num(values, "img_val", -1.0) == doctest::Approx(7.0 * 16.0 + 5.0));

    c->with_context([&] { rt.reset(); });
}

TEST_CASE("gallery source views: scene.points defaults omitted x/y and scene.lines renders colormapped segments") {
    BlueprintOffscreen* c = canvas();
    if (!c) return;
    REQUIRE(c->resize(640, 360));

    const std::string src = R"luau(
--!strict
return {
    draw = function(ctx: UiContext): ()
        ui.row(function()
            if scene.begin("pts_default_vp", 280, 280, {
                center_x = 0.0,
                center_y = 0.0,
                half_height = 1.0,
                y_down = false,
                interactive = false,
            }) then
                scene.points("pts", {
                    source = "pts_default",
                    color_col = 3,
                    colormap = "turbo",
                    size = 28.0,
                })
                local r = scene.rect()
                local px2, py2 = scene.world_to_pixels(0.0, 0.0)
                if ctx.frame == 1 then
                    state.set("pt_x", r.x + px2)
                    state.set("pt_y", r.y + py2)
                end
                local inp = scene.finish()
                if inp.pick then
                    state.set("pt_index", inp.pick.index or -1)
                    state.set("pt_space", inp.pick.space or "")
                end
            end

            if scene.begin("lines_vp", 280, 280, {
                center_x = 0.0,
                center_y = 0.0,
                half_height = 1.0,
                y_down = false,
                interactive = false,
            }) then
                scene.lines("segs", {
                    source = "line_segs",
                    color_col = 3,
                    colormap = "turbo",
                    vmin = 0.0,
                    vmax = 1.0,
                    width = 8.0,
                })
                scene.lines("strip", {
                    source = "line_strip",
                    color_col = 3,
                    colormap = "plasma",
                    strip = true,
                    width = 6.0,
                })
                scene.finish()
            end
        end)
    end,
}
)luau";

    blueprint::Piece piece = make_inline_ui_piece("source_lines_and_defaults_probe", src);
    blueprint::Blueprint bp;
    bp.version = blueprint::kFormatVersion;
    blueprint::Panel panel;
    panel.id = "main";
    panel.primitive = blueprint::Primitive::ui;
    for (const char* slot : {"pts_default", "line_segs", "line_strip"}) {
        blueprint::SlotValue sv;
        sv.bindings = {slot};
        panel.bind[slot] = sv;
    }
    bp.panels.push_back(panel);
    bp.states.push_back(make_number_state("pt_x", 0.0));
    bp.states.push_back(make_number_state("pt_y", 0.0));
    bp.states.push_back(make_number_state("pt_index", -1.0));
    bp.states.push_back(make_string_state("pt_space", ""));
    bp.pieces.push_back(piece);
    blueprint::Program prog;
    prog.id = "ui_prog";
    prog.panel = "main";
    prog.piece = blueprint::PieceRef{piece.name, piece.version, piece.hash, blueprint::PieceFrom::inline_piece};
    bp.programs.push_back(prog);

    // Row 1 sits at (0.0, 0.0) using default x=1, y=2 columns.
    const std::vector<float> pts_default = {
        -0.65f, -0.65f, 0.1f,
         0.00f,  0.00f, 0.5f,
         0.65f,  0.65f, 0.9f,
    };

    // 16 colorful segments spanning [-0.8, 0.8] with values ramping 0..1 across turbo.
    std::vector<float> line_segs;
    line_segs.reserve(16u * 2u * 3u);
    for (int i = 0; i < 16; ++i) {
        const float t = static_cast<float>(i) / 15.0f;
        const float y = -0.8f + 1.6f * t;
        line_segs.push_back(-0.8f);
        line_segs.push_back(y);
        line_segs.push_back(t * 0.5f);
        line_segs.push_back(0.8f);
        line_segs.push_back(y);
        line_segs.push_back(0.5f + t * 0.5f);
    }

    // Sinusoidal colormapped strip with automatic vmin/vmax.
    std::vector<float> line_strip;
    line_strip.reserve(32u * 3u);
    for (int i = 0; i < 32; ++i) {
        const float t = static_cast<float>(i) / 31.0f;
        line_strip.push_back(-0.8f + 1.6f * t);
        line_strip.push_back(0.5f * std::sin(t * 6.2831853f));
        line_strip.push_back(10.0f + 90.0f * t);
    }

    FixedPanelSource source;
    source.panels["main"] = data(
        {
            f32("pts_default", "pts_default", {3, 3}, pts_default),
            f32("line_segs", "line_segs", {32, 3}, line_segs),
            f32("line_strip", "line_strip", {32, 3}, line_strip),
        },
        blueprint::Primitive::ui,
        "main");

    caliper_builder::ValueStore values;
    values.reset(bp);
    caliper_builder::StepHistory history;

    std::unique_ptr<BlueprintRuntime> rt;
    c->with_context([&] {
        rt = std::make_unique<BlueprintRuntime>(c->textures());
        rt->set_instrument_state(&values, &history);
        rt->set_source(&source);
        attach_metal(*rt, c);
        rt->set_blueprint(bp);
    });

    std::string why;
    std::vector<uint8_t> rgba;
    for (int f = 0; f < 3; ++f) {
        ScopedAutoreleasePool pool;
        REQUIRE_MESSAGE(
            c->render_step(
                1.0f / 60.0f,
                nullptr,
                [&](const ImRect& area) { rt->draw(area, c->look()); },
                (f == 2) ? &rgba : nullptr,
                &why),
            why);
    }

    const auto out = rt->ui_panel_output("main");
    REQUIRE(out.has_value());
    REQUIRE_MESSAGE(out->error.ok(), out->error.message);
    CHECK(out->missing_sources.empty());

    // Split rendered frame horizontally: right half holds the source-bound scene.lines viewport.
    std::vector<uint8_t> right_half;
    right_half.reserve(rgba.size() / 2u);
    for (int y = 0; y < 360; ++y) {
        const std::size_t row_off = static_cast<std::size_t>(y) * 640u * 4u + 300u * 4u;
        right_half.insert(right_half.end(), rgba.begin() + row_off, rgba.begin() + row_off + 320u * 4u);
    }
    CHECK(count_distinct_colors(right_half) >= 24);

    // Click row 1 in the left scene.points viewport (rendered with omitted x/y -> defaults 1, 2).
    const float pt_x = static_cast<float>(read_state_num(values, "pt_x"));
    const float pt_y = static_cast<float>(read_state_num(values, "pt_y"));
    REQUIRE(pt_x > 10.0f);
    REQUIRE(pt_y > 10.0f);
    {
        ScopedAutoreleasePool pool;
        REQUIRE_MESSAGE(
            c->render_step(
                1.0f / 60.0f,
                [&](ImGuiIO& io) {
                    io.AddMousePosEvent(pt_x, pt_y);
                    io.AddMouseButtonEvent(ImGuiMouseButton_Left, true);
                },
                [&](const ImRect& area) { rt->draw(area, c->look()); },
                nullptr,
                &why),
            why);
    }
    for (int f = 0; f < 6; ++f) {
        ScopedAutoreleasePool pool;
        REQUIRE_MESSAGE(
            c->render_step(
                1.0f / 60.0f,
                [&](ImGuiIO& io) {
                    io.AddMousePosEvent(pt_x, pt_y);
                    if (f == 0) io.AddMouseButtonEvent(ImGuiMouseButton_Left, false);
                },
                [&](const ImRect& area) { rt->draw(area, c->look()); },
                nullptr,
                &why),
            why);
        if (read_state_num(values, "pt_index", -1.0) >= 0.0) break;
    }
    CHECK(read_state_str(values, "pt_space") == "pts_default");
    CHECK(read_state_num(values, "pt_index", -1.0) == doctest::Approx(1.0));

    c->with_context([&] { rt.reset(); });
}

TEST_CASE("gallery source views: >32 source textures in one frame and mid-frame resize avoid GPU UAF") {
    BlueprintOffscreen* c = canvas();
    if (!c) return;
    REQUIRE(c->resize(640, 480));

    // Draw 36 distinct source images in a single frame (exceeding kMaxCachedSourceTextures = 32)
    // and reuse one widget key with two different source shapes in the same frame.
    const std::string src = R"luau(
--!strict
return {
    draw = function(ctx: UiContext): ()
        local phase = ctx.frame % 2
        for i = 1, 36 do
            if ((i - 1) % 6) ~= 0 then
                ui.same_line()
            end
            local slot = if (i + phase) % 2 == 0 then "tex_a" else "tex_b"
            ui.image("tile_" .. tostring(i), slot, { width = 40, height = 40, colormap = "viridis" })
        end
        -- Reuse the same widget id with two different source dimensions in the same frame.
        ui.image("reused_id", "tex_a", { width = 40, height = 40, colormap = "magma" })
        ui.same_line()
        ui.image("reused_id", "tex_b", { width = 40, height = 40, colormap = "plasma" })
    end,
}
)luau";

    blueprint::Piece piece = make_inline_ui_piece("source_tex_evict_probe", src);
    blueprint::Blueprint bp;
    bp.version = blueprint::kFormatVersion;
    blueprint::Panel panel;
    panel.id = "main";
    panel.primitive = blueprint::Primitive::ui;
    for (const char* slot : {"tex_a", "tex_b"}) {
        blueprint::SlotValue sv;
        sv.bindings = {slot};
        panel.bind[slot] = sv;
    }
    bp.panels.push_back(panel);
    bp.pieces.push_back(piece);
    blueprint::Program prog;
    prog.id = "ui_prog";
    prog.panel = "main";
    prog.piece = blueprint::PieceRef{piece.name, piece.version, piece.hash, blueprint::PieceFrom::inline_piece};
    bp.programs.push_back(prog);

    std::vector<float> tex_a(16u * 16u);
    for (std::size_t i = 0; i < tex_a.size(); ++i)
        tex_a[i] = static_cast<float>(i) / static_cast<float>(tex_a.size() - 1u);
    std::vector<float> tex_b(24u * 20u);
    for (std::size_t i = 0; i < tex_b.size(); ++i)
        tex_b[i] = 1.0f - static_cast<float>(i) / static_cast<float>(tex_b.size() - 1u);

    FixedPanelSource source;
    source.panels["main"] = data(
        {
            f32("tex_a", "tex_a", {16, 16}, tex_a),
            f32("tex_b", "tex_b", {20, 24}, tex_b),
        },
        blueprint::Primitive::ui,
        "main");

    caliper_builder::ValueStore values;
    values.reset(bp);
    caliper_builder::StepHistory history;

    std::unique_ptr<BlueprintRuntime> rt;
    c->with_context([&] {
        rt = std::make_unique<BlueprintRuntime>(c->textures());
        rt->set_instrument_state(&values, &history);
        rt->set_source(&source);
        attach_metal(*rt, c);
        rt->set_blueprint(bp);
    });

    std::string why;
    std::vector<uint8_t> rgba;
    for (int f = 0; f < 4; ++f) {
        ScopedAutoreleasePool pool;
        REQUIRE_MESSAGE(
            c->render_step(
                1.0f / 60.0f,
                nullptr,
                [&](const ImRect& area) { rt->draw(area, c->look()); },
                (f == 3) ? &rgba : nullptr,
                &why),
            why);
        const auto out = rt->ui_panel_output("main");
        REQUIRE(out.has_value());
        REQUIRE_MESSAGE(out->error.ok(), out->error.message);
    }
    CHECK(count_distinct_colors(rgba) >= 40);

    c->with_context([&] { rt.reset(); });
}

TEST_CASE("gallery source views: saved-frame texture lease survives cache eviction pressure") {
    BlueprintOffscreen* c = canvas();
    if (!c) return;
    REQUIRE(c->resize(128, 128));
    ScopedAutoreleasePool pool;
    auto gfx = caliper_gfx::make_metal_backend(c->native_device(), c->native_queue());
    REQUIRE(gfx != nullptr);
    caliper_live_views::UiSceneHost host;
    host.set_backend(gfx.get(), caliper_gfx::shaders::kMetalPrograms);
    const std::vector<std::uint8_t> pixels = {
        255, 0, 0, 255, 255, 0, 0, 255,
        255, 0, 0, 255, 255, 0, 0, 255};
    caliper_ui::UiSourceImageRequest req;
    req.source.source_id = "red";
    req.source.serial = 1;
    req.source.dtype = caliper_ui::UiRawDType::u8;
    req.source.shape = {2, 2, 4};
    req.source.data = pixels.data();
    req.source.byte_len = pixels.size();
    std::vector<std::uint8_t> blue(4u * 4u * 4u, 0);
    for (std::size_t i = 0; i < blue.size(); i += 4) blue[i + 2] = blue[i + 3] = 255;
    bool resize_saved = false;
    SUBCASE("Capacity Eviction") {}
    SUBCASE("Texture Replacement") { resize_saved = true; }
    caliper_ui::UiSceneProvider::ResolvedTexture saved;
    std::weak_ptr<const void> lease;
    std::string why;
    std::vector<std::uint8_t> rgba;
    for (int frame = 0; frame < 4; ++frame) {
        REQUIRE_MESSAGE(c->render_step(1.0f / 60.0f, nullptr, [&](const ImRect& area) {
            if (frame == 0) {
                saved = host.resolve_source_texture("panel", "saved", req);
                REQUIRE(saved.ok());
                lease = saved.cache_lease;
                if (resize_saved) {
                    auto larger = req;
                    larger.source.shape = {4, 4, 4};
                    larger.source.data = blue.data();
                    larger.source.byte_len = blue.size();
                    larger.source.serial = 2;
                    const auto replacement = host.resolve_source_texture("panel", "saved", larger);
                    REQUIRE(replacement.ok());
                    CHECK(replacement.tex_id != saved.tex_id);
                }
            } else {
                if (frame == 2) saved.cache_lease.reset();
                for (int i = 0; i < 40; ++i) {
                    const auto temp = host.resolve_source_texture(
                        "pressure", std::to_string(frame * 40 + i), req);
                    REQUIRE(temp.ok());
                }
                if (frame == 1) {
                    if (!resize_saved) {
                        const auto cached = host.resolve_source_texture("panel", "saved", req);
                        CHECK(cached.tex_id == saved.tex_id);
                    }
                    CHECK_FALSE(lease.expired());
                } else if (frame == 3) {
                    CHECK(lease.expired());
                }
            }
            if (frame < 2)
                ImGui::GetWindowDrawList()->AddImage(saved.tex_id, area.Min,
                    ImVec2(area.Min.x + 64, area.Min.y + 64));
        }, frame == 1 ? &rgba : nullptr, &why), why);
    }
    std::size_t red_pixels = 0;
    for (std::size_t i = 0; i + 3 < rgba.size(); i += 4)
        if (rgba[i] > 240 && rgba[i + 1] < 10 && rgba[i + 2] < 10) ++red_pixels;
    CHECK(red_pixels >= 3000);
}

}  // TEST_SUITE("gpu")
#endif
