// Gallery verification tests for aligned field rows, token-styled ImPlot, and the
// six host-loaded furniture modules across empty, NaN, constant, and oversized data.
#include "blueprint_runtime/blueprint_offscreen.h"
#include "blueprint_runtime/blueprint_runtime.h"

#include "blueprint_test_canvas.h"
#include "blueprint_test_workspace.h"
#include "env_gen.h"
#include "export_service.h"

#if defined(__APPLE__)
#include "gfx/metal_backend.h"
#include "gfx/shaders/generated/programs_metal.h"
#endif

#include <caliper_builder/blueprint/format.h>
#include <caliper_builder/programs/pieces.h>
#include <caliper_builder/session/piece_commands.h>
#include <caliper_builder/session/session.h>
#include <caliper_builder/session/values.h>

#include <doctest/doctest.h>
#include <imgui.h>
#include <stb_image.h>

#include <algorithm>
#include <array>
#include <cfloat>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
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
using nlohmann::json;

namespace {

std::string read_text_file(const fs::path& p) {
    std::ifstream in(p, std::ios::binary);
    REQUIRE_MESSAGE(in.good(), "failed to open " << p.string());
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
        reinterpret_cast<const stbi_uc*>(png_bytes.data()), static_cast<int>(png_bytes.size()), &w, &h, &comp, 4);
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

caliper_builder::TensorData make_f32_tensor(const std::vector<int64_t>& shape, const std::vector<float>& vals) {
    auto res = caliper_builder::TensorData::allocate(caliper_builder::DType::f32, shape);
    REQUIRE_MESSAGE(res.error.ok(), res.error.message);
    REQUIRE(res.tensor.nbytes() == vals.size() * sizeof(float));
    if (!vals.empty()) std::memcpy(res.tensor.mutable_data(), vals.data(), res.tensor.nbytes());
    return std::move(res.tensor);
}

class FurnitureLiveSource final : public caliper_builder::CatalogDataSource {
public:
    void set_tensor(const std::string& id, caliper_builder::TensorData t) {
        tensors_[id] = std::move(t);
        ++gen_;
    }
    void clear() {
        tensors_.clear();
        ++gen_;
    }
    std::uint64_t generation(const std::string& id) override { return tensors_.count(id) ? gen_ : 0; }
    caliper_builder::ServedData read(const std::string& id, const caliper_builder::ServedRequest&) override {
        caliper_builder::ServedData out;
        if (const auto it = tensors_.find(id); it != tensors_.end()) {
            out.generation = gen_;
            out.tabular = false;
            out.tensor = it->second;
            return out;
        }
        out.error = caliper_builder::Error("resolve.unavailable", "Live source " + id + " is empty.");
        return out;
    }

private:
    std::uint64_t gen_ = 1;
    std::map<std::string, caliper_builder::TensorData> tensors_;
};

class FurnitureSessionHost final : public caliper_builder::SessionHost {
public:
    FurnitureSessionHost(BlueprintOffscreen* canvas, caliper_builder::Session* session, std::string workspace)
        : renderer_(canvas), session_(session), workspace_(std::move(workspace)) {}

    caliper_builder::CommandOutput app_info() override { return fail(); }
    caliper_builder::CommandOutput app_instruments() override { return fail(); }
    caliper_builder::CommandOutput app_launch(const std::string&) override { return fail(); }
    caliper_builder::CommandOutput capture_frame() override { return fail(); }

    caliper_builder::CommandOutput render_panel(const blueprint::Blueprint& bp,
                                                const caliper_builder::PanelData& data, int width,
                                                int height) override {
        sync();
        return panel_render_output(renderer_.render_panel(bp, data, width, height));
    }

    caliper_builder::CommandOutput check_blueprint(const blueprint::Blueprint& bp,
                                                   const std::vector<caliper_builder::PanelData>& panel_data,
                                                   int width, int height) override {
        return check_blueprint(bp, panel_data, width, height, caliper_builder::BlueprintCheckOptions{});
    }

    caliper_builder::CommandOutput check_blueprint(const blueprint::Blueprint& bp,
                                                   const std::vector<caliper_builder::PanelData>& panel_data,
                                                   int width, int height,
                                                   const caliper_builder::BlueprintCheckOptions& options) override {
        sync();
        return blueprint_check_output(renderer_.check_blueprint(bp, panel_data, width, height, options));
    }

private:
    void sync() {
        renderer_.set_workspace(workspace_);
        if (session_) renderer_.set_instrument_state(&session_->values(), &session_->history());
    }
    static caliper_builder::CommandOutput fail() {
        return caliper_builder::CommandOutput::fail(caliper_builder::Error("command.not_bound", "unused in test"));
    }
    OffscreenPanelRenderer renderer_;
    caliper_builder::Session* session_ = nullptr;
    std::string workspace_;
};

json invoke_ok(caliper_builder::Session& s, const std::string& cmd, const json& args = json::object()) {
    caliper_builder::CommandInvocation inv;
    inv.name = cmd;
    inv.args = args;
    inv.origin = caliper_builder::CommandOrigin::ui;
    const caliper_builder::CommandResult r = s.invoke(std::move(inv));
    REQUIRE_MESSAGE(r.ok, cmd << " failed: " << r.error.code << ": " << r.error.message << " (" << r.error.where << ")");
    return r.result;
}

std::unique_ptr<caliper_builder::Session> open_test_session(const std::string& ws_dir) {
    caliper_builder::SessionOptions opts;
    opts.registry.check_results = true;
    auto opened = caliper_builder::Session::open(ws_dir, opts);
    REQUIRE_MESSAGE(opened.error.ok(), opened.error.message);
    return std::move(opened.session);
}

void copy_pieces_dir(const fs::path& src_root, const fs::path& dst_ws) {
    const fs::path src = src_root / "pieces";
    const fs::path dst = dst_ws / "pieces";
    std::error_code ec;
    fs::create_directories(dst, ec);
    fs::copy(src, dst, fs::copy_options::recursive | fs::copy_options::overwrite_existing, ec);
    REQUIRE_MESSAGE(!ec, "copy pieces failed: " << ec.message());
}

#if defined(__APPLE__)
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
#endif

std::string render_blueprint_png(BlueprintOffscreen* c, caliper_builder::Session& s, const std::string& workspace,
                                 const blueprint::Blueprint& bp, int width, int height) {
    REQUIRE(c->resize(width, height));
    SessionPanelSource src(s);
    std::unique_ptr<BlueprintRuntime> rt;
    c->with_context([&] {
        rt = std::make_unique<BlueprintRuntime>(c->textures());
        rt->set_isolated(workspace);
        rt->set_instrument_state(&s.values(), &s.history());
        rt->set_source(&src);
#if defined(__APPLE__)
        if (c->native_device()) attach_metal(*rt, c);
#endif
        rt->set_blueprint(bp);
    });
    std::vector<uint8_t> rgba;
    std::string why;
    for (int f = 0; f < 4; ++f) {
        REQUIRE_MESSAGE(
            c->render_step(
                1.0f / 60.0f,
                [f](ImGuiIO& io) {
                    if (f == 0) {
                        io.AddFocusEvent(true);
                        io.AddMouseButtonEvent(0, false);
                        io.AddMouseButtonEvent(1, false);
                        io.AddMouseButtonEvent(2, false);
                        io.AddMousePosEvent(-FLT_MAX, -FLT_MAX);
                    }
                },
                [&](const ImRect& area) { rt->draw(area, c->look()); },
                (f == 3) ? &rgba : nullptr, &why),
            why);
    }
    c->with_context([&] { rt.reset(); });
    std::string png;
    REQUIRE(export_encode_png(rgba.data(), static_cast<uint32_t>(width), static_cast<uint32_t>(height), &png));
    return png;
}

void verify_or_update_furniture_png(const fs::path& ref_path, const std::string& actual_png, int expected_w,
                                    int expected_h, bool update_mode) {
    int aw = 0, ah = 0;
    std::vector<uint8_t> actual_rgba;
    REQUIRE_MESSAGE(decode_png_rgba(actual_png, &aw, &ah, &actual_rgba), "failed to decode rendered PNG");
    CHECK(aw == expected_w);
    CHECK(ah == expected_h);
    CHECK_MESSAGE(actual_png.size() < 150u * 1024u,
                  ref_path.filename().string() << " PNG size " << actual_png.size() << " exceeds 150 KB cap");

    if (update_mode) {
        write_binary_file(ref_path, actual_png);
        std::fprintf(stderr, "[FURNITURE GALLERY] wrote %s (%zu bytes, %dx%d)\n", ref_path.string().c_str(),
                     actual_png.size(), aw, ah);
        return;
    }

    REQUIRE_MESSAGE(fs::exists(ref_path), "missing furniture reference PNG: " << ref_path.string());
    const std::string ref_bytes = read_text_file(ref_path);
    int rw = 0, rh = 0;
    std::vector<uint8_t> ref_rgba;
    REQUIRE_MESSAGE(decode_png_rgba(ref_bytes, &rw, &rh, &ref_rgba), "failed to decode reference PNG");
    REQUIRE(rw == expected_w);
    REQUIRE(rh == expected_h);
    const double diff = image_diff_ratio(ref_rgba, actual_rgba, 4);
    INFO("furniture_gallery=" << ref_path.string() << " diff_ratio=" << diff);
    CHECK(diff <= 0.005);
}

void seed_fixture_sources(FurnitureLiveSource& live, const std::string& mode) {
    live.clear();
    if (mode == "empty") {
        // Leave eval.tensor and eval.scores absent / empty so empty bad-data states trigger.
        return;
    }
    if (mode == "nan") {
        const float qnan = std::numeric_limits<float>::quiet_NaN();
        std::vector<float> grid(36, 0.0f);
        for (int r = 0; r < 6; ++r) {
            for (int c = 0; c < 6; ++c) {
                const int idx = r * 6 + c;
                if ((r + c) % 4 == 1) {
                    grid[static_cast<std::size_t>(idx)] = qnan;
                } else {
                    grid[static_cast<std::size_t>(idx)] = static_cast<float>(r * 0.4 - c * 0.25);
                }
            }
        }
        live.set_tensor("live:eval.tensor", make_f32_tensor({6, 6}, grid));
        live.set_tensor("live:eval.scores", make_f32_tensor({6}, {qnan, 0.58f, 0.24f, qnan, 0.12f, 0.06f}));
        return;
    }
    if (mode == "constant") {
        live.set_tensor("live:eval.tensor", make_f32_tensor({6, 6}, std::vector<float>(36, 3.25f)));
        live.set_tensor("live:eval.scores", make_f32_tensor({4}, {0.25f, 0.25f, 0.25f, 0.25f}));
        return;
    }
    // oversized
    std::vector<float> big_grid(96 * 96, 0.0f);
    for (int r = 0; r < 96; ++r) {
        for (int c = 0; c < 96; ++c) {
            const float rx = (static_cast<float>(c) - 47.5f) / 36.0f;
            const float ry = (static_cast<float>(r) - 47.5f) / 36.0f;
            const float rad = std::sqrt(rx * rx + ry * ry);
            big_grid[static_cast<std::size_t>(r * 96 + c)] =
                std::cos(rad * 4.5f) * std::exp(-rad * 0.65f) * 1.0e5f;
        }
    }
    live.set_tensor("live:eval.tensor", make_f32_tensor({96, 96}, big_grid));

    std::vector<float> scores(200, -1.5f);
    for (int i = 0; i < 200; ++i) {
        scores[static_cast<std::size_t>(i)] = std::sin(static_cast<float>(i) * 0.37f) * 1.4f - 0.8f;
    }
    scores[16] = 4.2f;
    scores[42] = 3.1f;
    scores[88] = 2.6f;
    scores[119] = 2.1f;
    scores[5] = 1.7f;
    scores[144] = 1.3f;
    live.set_tensor("live:eval.scores", make_f32_tensor({200}, scores));
}

}  // namespace

TEST_SUITE("gpu") {

TEST_CASE("gallery_furniture: four bad-data fixtures render cleanly at 960x600 and match reference PNGs") {
    BlueprintOffscreen* c = canvas();
    if (!c) return;

    const char* upd_env = std::getenv(caliper_env::kTestUpdateGallery);
    const bool update_mode = (upd_env != nullptr && std::string(upd_env) == "1");

    const fs::path furn_dir = fs::path(CALIPER_GALLERY_DIR) / "furniture";
    const std::string ws = fresh_dir("gallery_furniture");
    copy_pieces_dir(furn_dir, ws);

    if (update_mode) {
        blueprint::Blueprint empty_bp;
        for (const char* pname : {"furniture_controls", "furniture_stage"}) {
            const auto fp = caliper_builder::find_piece(
                caliper_builder::PieceLibrary::builtin(), ws, empty_bp,
                blueprint::PieceFrom::workspace, pname, 1);
            if (!fp.error) {
                std::fprintf(stderr, "[FURNITURE GALLERY] piece %s@1 hash = %s\n", pname,
                             pg::piece_hash(fp.piece).c_str());
            } else {
                std::fprintf(stderr, "[FURNITURE GALLERY] piece %s@1 error = %s: %s\n", pname,
                             fp.error.code.c_str(), fp.error.message.c_str());
            }
        }
    }

    auto sp = open_test_session(ws);
    auto& s = *sp;
    auto live = std::make_shared<FurnitureLiveSource>();
    s.data_sources().set(caliper_builder::CatalogKind::live, live);
    auto host = std::make_shared<FurnitureSessionHost>(c, &s, ws);
    s.set_host(host);

    struct FixtureSpec {
        const char* mode;
        const char* bp_file;
        const char* ref_png;
    };
    const std::array<FixtureSpec, 4> fixtures = {{
        {"empty", "empty.blueprint.toml", "reference_empty.png"},
        {"nan", "nan_data.blueprint.toml", "reference_nan.png"},
        {"constant", "constant_data.blueprint.toml", "reference_constant.png"},
        {"oversized", "oversized_data.blueprint.toml", "reference_oversized.png"},
    }};

    std::vector<std::vector<uint8_t>> rendered_rgbas;
    for (const FixtureSpec& fx : fixtures) {
        CAPTURE(fx.mode);
        seed_fixture_sources(*live, fx.mode);

        const std::string bp_toml = read_text_file(furn_dir / fx.bp_file);
        REQUIRE(invoke_ok(s, "blueprint.new", {{"title", "Furniture Gallery"}}).contains("text"));
        REQUIRE(invoke_ok(s, "blueprint.set_text", {{"text", bp_toml}}).contains("diff"));

        const json check_res = invoke_ok(s, "blueprint.check", {{"width", 960}, {"height", 600}});
        INFO("mode=" << fx.mode << " runtime_errors=" << check_res["runtime_errors"].dump()
                     << " clipped=" << check_res["clipped_text"].dump()
                     << " overlap=" << check_res["overlapping_text"].dump()
                     << " lint=" << check_res["lint"].dump());
        CHECK(check_res["runtime_errors"].empty());
        CHECK(check_res["clipped_text"].empty());
        CHECK(check_res["overlapping_text"].empty());
        CHECK(check_res["lint"].empty());

        const auto open_bp = s.open_blueprint();
        REQUIRE(open_bp.has_value());
        const std::string png = render_blueprint_png(c, s, ws, open_bp->blueprint, 960, 600);
        verify_or_update_furniture_png(furn_dir / fx.ref_png, png, 960, 600, update_mode);

        int w = 0, h = 0;
        std::vector<uint8_t> rgba;
        REQUIRE(decode_png_rgba(png, &w, &h, &rgba));
        rendered_rgbas.push_back(std::move(rgba));
    }

    // Verify each of the four bad-data fixtures produces a distinct rendered picture.
    REQUIRE(rendered_rgbas.size() == 4u);
    for (std::size_t i = 0; i < rendered_rgbas.size(); ++i) {
        for (std::size_t j = i + 1; j < rendered_rgbas.size(); ++j) {
            CAPTURE(i);
            CAPTURE(j);
            CHECK(image_diff_ratio(rendered_rgbas[i], rendered_rgbas[j], 4) > 0.01);
        }
    }

    s.set_host(nullptr);
    s.close();
}

}  // TEST_SUITE("gpu")
