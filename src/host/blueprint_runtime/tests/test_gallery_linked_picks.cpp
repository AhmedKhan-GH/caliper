// Linked key spaces, zero-script source linking, and same-frame hover/selection GPU replay tests (PR 5, M15).
#include "blueprint_runtime/blueprint_offscreen.h"
#include "blueprint_runtime/blueprint_runtime.h"

#include "blueprint_test_canvas.h"
#include "blueprint_test_workspace.h"
#include "env_gen.h"

#if defined(__APPLE__)
#include "gfx/metal_backend.h"
#include "gfx/shaders/generated/programs_metal.h"
#endif

#include <caliper_builder/blueprint/format.h>
#include <caliper_builder/programs/pieces.h>
#include <caliper_builder/session/history.h>
#include <caliper_builder/session/piece_commands.h>
#include <caliper_builder/session/session.h>
#include <caliper_builder/session/values.h>

#include <doctest/doctest.h>
#include <imgui.h>
#include <stb_image.h>

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <sstream>
#include <string>
#include <thread>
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

std::string decode_base64(const std::string& in) {
    auto val = [](char c) -> int {
        if (c >= 'A' && c <= 'Z') return c - 'A';
        if (c >= 'a' && c <= 'z') return c - 'a' + 26;
        if (c >= '0' && c <= '9') return c - '0' + 52;
        if (c == '+') return 62;
        if (c == '/') return 63;
        return -1;
    };
    std::string out;
    uint32_t buf = 0;
    int bits = 0;
    for (char c : in) {
        const int v = val(c);
        if (v < 0) continue;
        buf = (buf << 6) | static_cast<uint32_t>(v);
        bits += 6;
        if (bits >= 8) {
            bits -= 8;
            out += static_cast<char>((buf >> bits) & 0xffu);
        }
    }
    return out;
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

bool contains_str(const json& arr, const std::string& want) {
    if (!arr.is_array()) return false;
    for (const auto& el : arr) {
        if (el.is_string() && el.get_ref<const std::string&>() == want) return true;
    }
    return false;
}

caliper_builder::TensorData make_f32_tensor(const std::vector<int64_t>& shape, const std::vector<float>& vals) {
    auto res = caliper_builder::TensorData::allocate(caliper_builder::DType::f32, shape);
    REQUIRE_MESSAGE(res.error.ok(), res.error.message);
    REQUIRE(res.tensor.nbytes() == vals.size() * sizeof(float));
    if (!vals.empty()) std::memcpy(res.tensor.mutable_data(), vals.data(), res.tensor.nbytes());
    return std::move(res.tensor);
}

// 16 well-separated 3-D probe points: [x, y, z, color_scalar].
// Row 7 sits cleanly at (0.0, 0.0, 0.12) while the other 15 points form a spacious tilted spiral.
std::vector<float> make_probe_points_16() {
    std::vector<float> pts(16u * 4u, 0.0f);
    constexpr float kTwoPi = 6.28318530718f;
    for (int i = 0; i < 16; ++i) {
        const float u = static_cast<float>(i) / 15.0f;
        float x = 0.0f, y = 0.0f, z = 0.0f;
        if (i == 7) {
            x = 0.0f;
            y = 0.0f;
            z = 0.12f;
        } else {
            const float angle = kTwoPi * (static_cast<float>(i) / 15.0f) + 0.25f;
            const float ring = (i % 2 == 0) ? 0.82f : 0.56f;
            x = ring * std::cos(angle);
            y = ring * std::sin(angle);
            z = -0.62f + 1.24f * u;
        }
        pts[static_cast<std::size_t>(i * 4 + 0)] = x;
        pts[static_cast<std::size_t>(i * 4 + 1)] = y;
        pts[static_cast<std::size_t>(i * 4 + 2)] = z;
        pts[static_cast<std::size_t>(i * 4 + 3)] = u;
    }
    return pts;
}

class SyntheticLiveSource final : public caliper_builder::CatalogDataSource {
public:
    void set_tensor(const std::string& id, caliper_builder::TensorData t) {
        tensors_[id] = std::move(t);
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
        out.error = caliper_builder::Error("resolve.unavailable", "Live source " + id + " is not populated.");
        return out;
    }

private:
    std::uint64_t gen_ = 1;
    std::map<std::string, caliper_builder::TensorData> tensors_;
};

class LinkedReplaySessionHost final : public caliper_builder::SessionHost {
public:
    LinkedReplaySessionHost(BlueprintOffscreen* canvas, caliper_builder::Session* session, std::string workspace)
        : renderer_(canvas), session_(session), workspace_(std::move(workspace)) {}

    caliper_builder::CommandOutput app_info() override { return fail(); }
    caliper_builder::CommandOutput app_instruments() override { return fail(); }
    caliper_builder::CommandOutput app_launch(const std::string&) override { return fail(); }
    caliper_builder::CommandOutput capture_frame() override { return fail(); }

    caliper_builder::CommandOutput render_panel(
        const blueprint::Blueprint& bp,
        const caliper_builder::PanelData& data,
        int width,
        int height) override {
        sync();
        return panel_render_output(renderer_.render_panel(bp, data, width, height));
    }

    caliper_builder::CommandOutput check_blueprint(
        const blueprint::Blueprint& bp,
        const std::vector<caliper_builder::PanelData>& panel_data,
        int width,
        int height) override {
        return check_blueprint(bp, panel_data, width, height, caliper_builder::BlueprintCheckOptions{});
    }

    caliper_builder::CommandOutput check_blueprint(
        const blueprint::Blueprint& bp,
        const std::vector<caliper_builder::PanelData>& panel_data,
        int width,
        int height,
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

void copy_pieces_dir(const fs::path& src_root, const fs::path& dst_ws) {
    const fs::path src = src_root / "pieces";
    const fs::path dst = dst_ws / "pieces";
    std::error_code ec;
    fs::create_directories(dst, ec);
    fs::copy(src, dst, fs::copy_options::recursive | fs::copy_options::overwrite_existing, ec);
    REQUIRE_MESSAGE(!ec, "copy pieces failed: " << ec.message());
}

blueprint::Piece make_inline_ui_piece(std::string name, std::string luau_src) {
    blueprint::Piece p;
    p.name = std::move(name);
    p.version = 1;
    p.ui = blueprint::Ui{16.0};
    p.files["ui.luau"] = std::move(luau_src);
    p.hash = pg::piece_hash(p);
    return p;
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

}  // namespace

TEST_SUITE("gpu") {

TEST_CASE("gallery: linked_picks same-frame hover on canvas tile updates 3-D scene and bumps version") {
    BlueprintOffscreen* c = canvas();
    if (!c) return;

    const char* upd_env = std::getenv(caliper_env::kTestUpdateGallery);
    const bool update_mode = (upd_env != nullptr && std::string(upd_env) == "1");

    const fs::path lp_dir = fs::path(CALIPER_GALLERY_DIR) / "linked_picks";
    const std::string ws = fresh_dir("gallery_linked_picks");
    copy_pieces_dir(lp_dir, ws);

    if (update_mode) {
        blueprint::Blueprint empty_bp;
        for (const char* pname : {"tile_grid", "projection_scene"}) {
            const auto fp = caliper_builder::find_piece(
                caliper_builder::PieceLibrary::builtin(),
                ws,
                empty_bp,
                blueprint::PieceFrom::workspace,
                pname,
                1);
            if (!fp.error) {
                std::fprintf(stderr, "[GALLERY] piece %s@1 hash = %s\n", pname, pg::piece_hash(fp.piece).c_str());
            } else {
                std::fprintf(
                    stderr,
                    "[GALLERY] piece %s@1 error = %s: %s\n",
                    pname,
                    fp.error.code.c_str(),
                    fp.error.message.c_str());
            }
        }
    }

    caliper_builder::SessionOptions opts;
    opts.registry.check_results = true;
    auto opened = caliper_builder::Session::open(ws, opts);
    REQUIRE_MESSAGE(opened.error.ok(), opened.error.message);
    auto& s = *opened.session;

    auto live = std::make_shared<SyntheticLiveSource>();
    live->set_tensor("live:probe_points", make_f32_tensor({16, 4}, make_probe_points_16()));
    s.data_sources().set(caliper_builder::CatalogKind::live, live);

    auto host = std::make_shared<LinkedReplaySessionHost>(c, &s, ws);
    s.set_host(host);

    const std::string bp_toml = read_text_file(lp_dir / "linked_picks.blueprint.toml");
    const json gestures = json::parse(read_text_file(lp_dir / "gestures.json"));
    REQUIRE(invoke_ok(s, "blueprint.new", {{"title", "Linked Key Spaces"}}).contains("text"));
    REQUIRE(invoke_ok(s, "blueprint.set_text", {{"text", bp_toml}}).contains("diff"));

    // Plan Check 1: Single "move" step onto canvas tile row 7 updates projection_scene on that exact frame!
    const json res = invoke_ok(s, "blueprint.check", {{"width", 960}, {"height", 600}, {"gestures", gestures}});
    INFO("linked_picks_lint=" << res["lint"].dump());
    CHECK(res["ok"] == true);
    CHECK(res["lint"].empty());
    REQUIRE(res["replay"].size() == 2);

    // Step 0: baseline idle frame.
    CHECK(res["replay"][0]["op"] == "wait");
    CHECK(res["replay"][0]["linked_changed"] == true);

    // Step 1: single "move" onto tile row 7 -> BOTH panels update on that exact same frame!
    CHECK(res["replay"][1]["op"] == "move");
    CHECK(res["replay"][1]["mutated_links"] == true);
    CHECK(res["replay"][1]["linked_changed"] == true);
    CHECK(contains_str(res["replay"][1]["changed_panels"], "tile_grid"));
    CHECK(contains_str(res["replay"][1]["changed_panels"], "projection_scene"));

    const std::string baseline_png = decode_base64(res["replay"][0]["png_base64"].get<std::string>());
    const std::string hovered_png = decode_base64(res["replay"][1]["png_base64"].get<std::string>());

    int bw = 0, bh = 0, hw = 0, hh = 0;
    std::vector<uint8_t> base_rgba, hov_rgba;
    REQUIRE(decode_png_rgba(baseline_png, &bw, &bh, &base_rgba));
    REQUIRE(decode_png_rgba(hovered_png, &hw, &hh, &hov_rgba));
    CHECK(bw == 960);
    CHECK(bh == 600);
    CHECK(hw == 960);
    CHECK(hh == 600);
    CHECK(image_diff_ratio(base_rgba, hov_rgba, 4) > 0.001);

    CHECK_MESSAGE(baseline_png.size() < 150u * 1024u, "baseline.png exceeds 150 KB: " << baseline_png.size());
    CHECK_MESSAGE(hovered_png.size() < 150u * 1024u, "hovered.png exceeds 150 KB: " << hovered_png.size());

    auto verify_png = [&](const fs::path& ref_path, const std::string& actual_png, const std::vector<uint8_t>& actual_rgba) {
        if (update_mode) {
            write_binary_file(ref_path, actual_png);
            std::fprintf(stderr, "[GALLERY] wrote %s (%zu bytes, 960x600)\n", ref_path.string().c_str(), actual_png.size());
            return;
        }
        REQUIRE_MESSAGE(fs::exists(ref_path), "missing gallery reference PNG: " << ref_path.string());
        const std::string ref_bytes = read_text_file(ref_path);
        CHECK(ref_bytes.size() < 150u * 1024u);
        int rw = 0, rh = 0;
        std::vector<uint8_t> ref_rgba;
        REQUIRE(decode_png_rgba(ref_bytes, &rw, &rh, &ref_rgba));
        REQUIRE(rw == 960);
        REQUIRE(rh == 600);
        const double diff = image_diff_ratio(ref_rgba, actual_rgba, 4);
        INFO("gallery=" << ref_path.string() << " diff_ratio=" << diff);
        CHECK(diff <= 0.005);
    };
    verify_png(lp_dir / "baseline.png", baseline_png, base_rgba);
    verify_png(lp_dir / "hovered.png", hovered_png, hov_rgba);

    // Direct BlueprintRuntime check confirming picks.hovered().version increments from 0 -> 1 on the exact move frame
    // and from 1 -> 2 on hover-leave!
    const auto open_bp = s.open_blueprint();
    REQUIRE(open_bp.has_value());
    REQUIRE(c->resize(960, 600));
    SessionPanelSource src(s);
    std::unique_ptr<BlueprintRuntime> rt;
    c->with_context([&] {
        rt = std::make_unique<BlueprintRuntime>(c->textures());
        rt->set_isolated(ws);
        rt->set_instrument_state(&s.values(), &s.history());
        rt->set_source(&src);
#if defined(__APPLE__)
        if (c->native_device()) attach_metal(*rt, c);
#endif
        rt->set_blueprint(open_bp->blueprint);
    });
    std::string why;
    auto draw_rt = [&](const ImRect& area) { rt->draw(area, c->look()); };
    for (int f = 0; f < 3; ++f) {
        REQUIRE_MESSAGE(
            c->render_step(
                1.0f / 60.0f,
                [f](ImGuiIO& io) {
                    if (f == 0) {
                        io.AddFocusEvent(true);
                        io.AddMouseButtonEvent(0, false);
                        io.AddMousePosEvent(-FLT_MAX, -FLT_MAX);
                    }
                },
                draw_rt, nullptr, &why),
            why);
    }
    CHECK(rt->picks_version() == 0);
    const auto tile_rect_it = rt->last_draw_links().panel_content_rects.find("tile_grid");
    REQUIRE(tile_rect_it != rt->last_draw_links().panel_content_rects.end());
    const ImRect tr = tile_rect_it->second;
    const float tx = tr.Min.x + 0.86f * tr.GetWidth();
    const float ty = tr.Min.y + 0.355f * tr.GetHeight();

    REQUIRE_MESSAGE(
        c->render_step(1.0f / 60.0f, [tx, ty](ImGuiIO& io) { io.AddMousePosEvent(tx, ty); }, draw_rt, nullptr, &why),
        why);
    CHECK(rt->picks_version() == 1);
    const auto ks_after_hover = rt->key_space_versions();
    REQUIRE(ks_after_hover.count("probe") == 1);
    CHECK(ks_after_hover.at("probe") == 1);
    const auto tile_out = rt->ui_panel_output("tile_grid");
    REQUIRE(tile_out.has_value());
    REQUIRE(!tile_out->hover_writes.empty());
    CHECK(tile_out->hover_writes.back().space == "probe");
    REQUIRE(tile_out->hover_writes.back().pick.has_value());
    CHECK(tile_out->hover_writes.back().pick->key == caliper_ui::UiPickKey::from_int(7));
    CHECK(tile_out->hover_writes.back().pick->version == 1);

    // Moving outside panels clears implicit hover and bumps version to 2 on that exact same frame.
    REQUIRE_MESSAGE(
        c->render_step(
            1.0f / 60.0f,
            [](ImGuiIO& io) { io.AddMousePosEvent(-FLT_MAX, -FLT_MAX); },
            draw_rt, nullptr, &why),
        why);
    CHECK(rt->picks_version() == 2);
    CHECK(rt->key_space_versions().at("probe") == 2);

    c->with_context([&] { rt.reset(); });
    s.set_host(nullptr);
    s.close();
}

TEST_CASE("linked_picks: zero-script source linking across plot.scatter and scene.points (and auto_highlight=false)") {
    BlueprintOffscreen* c = canvas();
    if (!c) return;

    auto run_zero_script_case = [&](bool scene_auto_highlight) {
        const std::string ws = fresh_dir(scene_auto_highlight ? "zero_script_hl_on" : "zero_script_hl_off");
        caliper_builder::SessionOptions opts;
        opts.registry.check_results = true;
        auto opened = caliper_builder::Session::open(ws, opts);
        REQUIRE_MESSAGE(opened.error.ok(), opened.error.message);
        auto& s = *opened.session;

        auto live = std::make_shared<SyntheticLiveSource>();
        live->set_tensor("live:probe_points", make_f32_tensor({16, 4}, make_probe_points_16()));
        s.data_sources().set(caliper_builder::CatalogKind::live, live);

        auto host = std::make_shared<LinkedReplaySessionHost>(c, &s, ws);
        s.set_host(host);

        // ZERO picks.* calls in either panel! Only shared source = "probe".
        const std::string scatter_luau = R"luau(
--!strict
return {
    draw = function(_ctx: UiContext): ()
        local aw, ah = ui.avail_size()
        if plot.begin("##probe_scatter", {
            width = math.max(120, aw),
            height = math.max(120, ah),
            x_min = -1.0,
            x_max = 1.0,
            y_min = -1.0,
            y_max = 1.0,
            legend = false,
        }) then
            plot.scatter("probe_pts", "probe", { x = 1, y = 2, marker_size = 8, selectable = true })
            plot.finish()
        end
    end,
}
)luau";

        const std::string scene_luau = std::string(R"luau(
--!strict
return {
    draw = function(_ctx: UiContext): ()
        local aw, ah = ui.avail_size()
        if scene.begin("proj", math.max(120, aw), math.max(120, ah), {
            camera = "orbit",
            azimuth = 36.0,
            elevation = 24.0,
            distance = 3.1,
            target = { 0.0, 0.0, 0.0 },
            lock_view = true,
            axes = true,
            labels = false,
        }) then
            scene.points("probe_pts", {
                source = "probe",
                x = 1,
                y = 2,
                z = 3,
                color_col = 4,
                colormap = "viridis",
                vmin = 0.0,
                vmax = 1.0,
                size = 18.0,
                auto_highlight = )luau") + (scene_auto_highlight ? "true" : "false") + R"luau(,
            })
            scene.finish()
        end
    end,
}
)luau";

        // Confirm neither script references picks.* at all!
        CHECK(scatter_luau.find("picks.") == std::string::npos);
        CHECK(scene_luau.find("picks.") == std::string::npos);

        blueprint::Piece p_scatter = make_inline_ui_piece("zero_scatter", scatter_luau);
        blueprint::Piece p_scene = make_inline_ui_piece("zero_scene", scene_luau);

        blueprint::Blueprint bp;
        bp.version = blueprint::kFormatVersion;
        bp.instrument.title = "Zero-Script Source Link";

        blueprint::Source src_def;
        src_def.id = "probe";
        src_def.catalog = "live:probe_points";
        bp.sources.push_back(src_def);

        blueprint::Panel p1;
        p1.id = "scatter_panel";
        p1.primitive = blueprint::Primitive::ui;
        p1.title = "Scatter View";
        p1.bind["probe"].bindings = {"probe"};
        bp.panels.push_back(p1);

        blueprint::Panel p2;
        p2.id = "scene_panel";
        p2.primitive = blueprint::Primitive::ui;
        p2.title = "Scene View";
        p2.bind["probe"].bindings = {"probe"};
        bp.panels.push_back(p2);

        bp.pieces.push_back(p_scatter);
        bp.pieces.push_back(p_scene);

        blueprint::Program prog1;
        prog1.id = "scatter_ui";
        prog1.panel = "scatter_panel";
        prog1.piece = blueprint::PieceRef{p_scatter.name, p_scatter.version, p_scatter.hash, blueprint::PieceFrom::inline_piece};
        bp.programs.push_back(prog1);

        blueprint::Program prog2;
        prog2.id = "scene_ui";
        prog2.panel = "scene_panel";
        prog2.piece = blueprint::PieceRef{p_scene.name, p_scene.version, p_scene.hash, blueprint::PieceFrom::inline_piece};
        bp.programs.push_back(prog2);

        blueprint::LayoutNode root;
        root.kind = blueprint::LayoutNode::Kind::split;
        root.split = blueprint::SplitDirection::horizontal;
        root.shares = {50.0, 50.0};
        root.children = {blueprint::LayoutNode::of_panel("scatter_panel"), blueprint::LayoutNode::of_panel("scene_panel")};
        bp.layout = std::move(root);

        REQUIRE(invoke_ok(s, "blueprint.new", {{"title", "Zero-Script Source Link"}}).contains("text"));
        REQUIRE(invoke_ok(s, "blueprint.set_text", {{"text", blueprint::to_toml(bp)}}).contains("diff"));

        // Row 7 is at data (0, 0), which maps near center of the [-1, 1] x [-1, 1] plot (accounting for left y-axis ticks).
        // First locate its exact screen coordinates via a quick 1-frame runtime pass so click/hover hits dead-center.
        const auto open_bp = s.open_blueprint();
        REQUIRE(open_bp.has_value());
        REQUIRE(c->resize(960, 600));
        SessionPanelSource panel_src(s);
        float target_x = 240.0f;
        float target_y = 300.0f;
        {
            std::unique_ptr<BlueprintRuntime> rt;
            c->with_context([&] {
                rt = std::make_unique<BlueprintRuntime>(c->textures());
                rt->set_isolated(ws);
                rt->set_instrument_state(&s.values(), &s.history());
                rt->set_source(&panel_src);
#if defined(__APPLE__)
                if (c->native_device()) attach_metal(*rt, c);
#endif
                rt->set_blueprint(open_bp->blueprint);
            });
            std::string why;
            for (int f = 0; f < 2; ++f) {
                REQUIRE(c->render_step(
                    1.0f / 60.0f,
                    [](ImGuiIO& io) { io.AddMousePosEvent(-FLT_MAX, -FLT_MAX); },
                    [&](const ImRect& area) { rt->draw(area, c->look()); },
                    nullptr, &why));
            }
            const auto it = rt->last_draw_links().panel_content_rects.find("scatter_panel");
            REQUIRE(it != rt->last_draw_links().panel_content_rects.end());
            const ImRect sr = it->second;
            // Search a tight band around center of scatter_panel for row 7's exact pixel center.
            bool found_pt = false;
            for (float fy = 0.44f; fy <= 0.56f && !found_pt; fy += 0.02f) {
                for (float fx = 0.46f; fx <= 0.62f && !found_pt; fx += 0.02f) {
                    const float px = sr.Min.x + fx * sr.GetWidth();
                    const float py = sr.Min.y + fy * sr.GetHeight();
                    REQUIRE(c->render_step(
                        1.0f / 60.0f,
                        [px, py](ImGuiIO& io) { io.AddMousePosEvent(px, py); },
                        [&](const ImRect& area) { rt->draw(area, c->look()); },
                        nullptr, &why));
                    const auto uo = rt->ui_panel_output("scatter_panel");
                    if (uo && !uo->hover_writes.empty() && uo->hover_writes.back().pick &&
                        uo->hover_writes.back().pick->key == caliper_ui::UiPickKey::from_int(7)) {
                        target_x = px;
                        target_y = py;
                        found_pt = true;
                    }
                }
            }
            REQUIRE_MESSAGE(found_pt, "failed to locate row 7 inside zero-script scatter_panel");
            c->with_context([&] { rt.reset(); });
        }

        const json gestures = json::array({
            {{"op", "wait"}, {"frames", 1}},
            {{"op", "move"}, {"x", target_x}, {"y", target_y}, {"expect_linked_change", scene_auto_highlight}},
            {{"op", "click"}, {"x", target_x}, {"y", target_y}, {"expect_linked_change", scene_auto_highlight}},
        });

        const json res = invoke_ok(s, "blueprint.check", {{"width", 960}, {"height", 600}, {"gestures", gestures}});
        INFO("zero_script_lint (auto_hl=" << scene_auto_highlight << ")=" << res["lint"].dump());
        CHECK(res["ok"] == true);
        CHECK(res["lint"].empty());
        REQUIRE(res["replay"].size() == 3);

        // Step 1: zero-script same-frame hover.
        CHECK(res["replay"][1]["op"] == "move");
        CHECK(res["replay"][1]["mutated_links"] == true);
        CHECK(res["replay"][1]["linked_changed"] == true);
        CHECK(contains_str(res["replay"][1]["changed_panels"], "scatter_panel"));
        if (scene_auto_highlight) {
            CHECK(contains_str(res["replay"][1]["changed_panels"], "scene_panel"));
        } else {
            CHECK_FALSE(contains_str(res["replay"][1]["changed_panels"], "scene_panel"));
        }

        // Step 2: zero-script same-frame click selection upgrade (accent + parchment double ring).
        CHECK(res["replay"][2]["op"] == "click");
        CHECK(res["replay"][2]["mutated_links"] == true);
        CHECK(res["replay"][2]["linked_changed"] == true);
        CHECK(contains_str(res["replay"][2]["changed_panels"], "scatter_panel"));
        if (scene_auto_highlight) {
            CHECK(contains_str(res["replay"][2]["changed_panels"], "scene_panel"));
        } else {
            CHECK_FALSE(contains_str(res["replay"][2]["changed_panels"], "scene_panel"));
        }

        s.set_host(nullptr);
        s.close();
    };

    run_zero_script_case(/*scene_auto_highlight=*/true);
    run_zero_script_case(/*scene_auto_highlight=*/false);
}

TEST_CASE("linked_picks: hover-leave, Mark A->empty/Mark B, named-space clear, and overlapping marks in BlueprintRuntime") {
    BlueprintOffscreen* c = canvas();
    if (!c) return;

    const std::string ws = fresh_dir("linked_picks_review_regressions");
    caliper_builder::SessionOptions opts;
    opts.registry.check_results = true;
    auto opened = caliper_builder::Session::open(ws, opts);
    REQUIRE_MESSAGE(opened.error.ok(), opened.error.message);
    auto& s = *opened.session;

    const std::string panel_a_luau = R"luau(
--!strict
return {
    draw = function(_ctx: UiContext): ()
        local aw, ah = ui.avail_size()
        local cw = math.max(120, aw)
        local ch = math.max(120, ah)
        canvas.begin("marks_a", cw, ch)
        canvas.rect_filled(0, 0, cw, ch, theme.ground)
        canvas.rect_filled(20, 40, 80, 80, theme.plate, { key = "a", key_space = "probe", auto_highlight = true, selectable = true })
        canvas.rect_filled(220, 40, 80, 80, theme.plate, { key = "b", key_space = "probe", auto_highlight = true, selectable = true })
        -- Two overlapping marks in a separate space for stationary coalescing verification.
        canvas.rect_filled(20, 200, 80, 80, theme.plate, { key = "under", key_space = "overlap", auto_highlight = true, selectable = false })
        canvas.rect_filled(20, 200, 80, 80, theme.deep, { key = "top", key_space = "overlap", auto_highlight = true, selectable = false })
        canvas.finish()

        local h_sp = picks.hovered("probe")
        local h_any = picks.hovered()
        local s_sp = picks.selection("probe")
        local s_pa = picks.selection("panel_a")
        local s_any = picks.selection()
        state.set("a_hov_sp", (h_sp and typeof(h_sp.key) == "string") and h_sp.key or "nil")
        state.set("a_hov_any", (h_any and typeof(h_any.key) == "string") and h_any.key or "nil")
        state.set("a_sel_sp", (s_sp and typeof(s_sp.key) == "string") and s_sp.key or "nil")
        state.set("a_sel_pa", (s_pa and typeof(s_pa.key) == "string") and s_pa.key or "nil")
        state.set("a_sel_any", (s_any and typeof(s_any.key) == "string") and s_any.key or "nil")
    end,
}
)luau";

    const std::string panel_b_luau = R"luau(
--!strict
return {
    draw = function(_ctx: UiContext): ()
        if state.get("do_clear") == true then
            picks.select({ clear = true, space = "probe" })
            state.set("do_clear", false)
        end
        local h_sp = picks.hovered("probe")
        local h_any = picks.hovered()
        local s_sp = picks.selection("probe")
        local s_pa = picks.selection("panel_a")
        local s_any = picks.selection()
        state.set("b_hov_sp", (h_sp and typeof(h_sp.key) == "string") and h_sp.key or "nil")
        state.set("b_hov_any", (h_any and typeof(h_any.key) == "string") and h_any.key or "nil")
        state.set("b_sel_sp", (s_sp and typeof(s_sp.key) == "string") and s_sp.key or "nil")
        state.set("b_sel_pa", (s_pa and typeof(s_pa.key) == "string") and s_pa.key or "nil")
        state.set("b_sel_any", (s_any and typeof(s_any.key) == "string") and s_any.key or "nil")
        ui.text_mono(string.format("h=%s s=%s", (h_sp and tostring(h_sp.key) or "nil"), (s_sp and tostring(s_sp.key) or "nil")))
    end,
}
)luau";

    blueprint::Piece pa = make_inline_ui_piece("panel_a_piece", panel_a_luau);
    blueprint::Piece pb = make_inline_ui_piece("panel_b_piece", panel_b_luau);

    blueprint::Blueprint bp;
    bp.version = blueprint::kFormatVersion;
    bp.instrument.title = "Review Regression Runtime";

    auto add_str_state = [&](const char* id) {
        blueprint::StateVar sv;
        sv.id = id;
        sv.type = blueprint::StateType::text;
        sv.default_value = std::string("init");
        bp.states.push_back(sv);
    };
    for (const char* sid : {"a_hov_sp", "a_hov_any", "a_sel_sp", "a_sel_pa", "a_sel_any",
                            "b_hov_sp", "b_hov_any", "b_sel_sp", "b_sel_pa", "b_sel_any"}) {
        add_str_state(sid);
    }
    {
        blueprint::StateVar sv;
        sv.id = "do_clear";
        sv.type = blueprint::StateType::boolean;
        sv.default_value = false;
        bp.states.push_back(sv);
    }

    blueprint::Panel p1;
    p1.id = "panel_a";
    p1.primitive = blueprint::Primitive::ui;
    p1.title = "Panel A";
    bp.panels.push_back(p1);

    blueprint::Panel p2;
    p2.id = "panel_b";
    p2.primitive = blueprint::Primitive::ui;
    p2.title = "Panel B";
    bp.panels.push_back(p2);

    bp.pieces.push_back(pa);
    bp.pieces.push_back(pb);

    blueprint::Program prog1;
    prog1.id = "prog_a";
    prog1.panel = "panel_a";
    prog1.piece = blueprint::PieceRef{pa.name, pa.version, pa.hash, blueprint::PieceFrom::inline_piece};
    bp.programs.push_back(prog1);

    blueprint::Program prog2;
    prog2.id = "prog_b";
    prog2.panel = "panel_b";
    prog2.piece = blueprint::PieceRef{pb.name, pb.version, pb.hash, blueprint::PieceFrom::inline_piece};
    bp.programs.push_back(prog2);

    blueprint::LayoutNode root;
    root.kind = blueprint::LayoutNode::Kind::split;
    root.split = blueprint::SplitDirection::horizontal;
    root.shares = {60.0, 40.0};
    root.children = {blueprint::LayoutNode::of_panel("panel_a"), blueprint::LayoutNode::of_panel("panel_b")};
    bp.layout = std::move(root);

    REQUIRE(invoke_ok(s, "blueprint.new", {{"title", "Review Regression Runtime"}}).contains("text"));
    REQUIRE(invoke_ok(s, "blueprint.set_text", {{"text", blueprint::to_toml(bp)}}).contains("diff"));
    const auto open_bp = s.open_blueprint();
    REQUIRE(open_bp.has_value());

    constexpr int W = 800;
    constexpr int H = 480;
    REQUIRE(c->resize(W, H));
    SessionPanelSource panel_src(s);
    std::unique_ptr<BlueprintRuntime> rt;
    c->with_context([&] {
        rt = std::make_unique<BlueprintRuntime>(c->textures());
        rt->set_isolated(ws);
        rt->set_instrument_state(&s.values(), &s.history());
        rt->set_source(&panel_src);
#if defined(__APPLE__)
        if (c->native_device()) attach_metal(*rt, c);
#endif
        rt->set_blueprint(open_bp->blueprint);
    });

    auto read_st = [&](const char* id) -> std::string {
        blueprint::Reference ref;
        ref.kind = blueprint::Reference::Kind::state;
        ref.target = id;
        const json v = s.values().value(ref);
        return v.is_string() ? v.get<std::string>() : std::string();
    };
    auto rect_diff = [&](const std::vector<uint8_t>& a, const std::vector<uint8_t>& b, const ImRect& r) -> double {
        const int x0 = std::clamp(static_cast<int>(std::floor(r.Min.x)), 0, W);
        const int y0 = std::clamp(static_cast<int>(std::floor(r.Min.y)), 0, H);
        const int x1 = std::clamp(static_cast<int>(std::ceil(r.Max.x)), 0, W);
        const int y1 = std::clamp(static_cast<int>(std::ceil(r.Max.y)), 0, H);
        std::size_t tot = 0, diff = 0;
        for (int y = y0; y < y1; ++y) {
            for (int x = x0; x < x1; ++x) {
                ++tot;
                const std::size_t idx = (static_cast<std::size_t>(y) * W + x) * 4u;
                if (std::abs(int(a[idx]) - int(b[idx])) > 4 ||
                    std::abs(int(a[idx + 1]) - int(b[idx + 1])) > 4 ||
                    std::abs(int(a[idx + 2]) - int(b[idx + 2])) > 4) {
                    ++diff;
                }
            }
        }
        return tot ? static_cast<double>(diff) / static_cast<double>(tot) : 0.0;
    };

    std::string why;
    auto draw_rt = [&](const ImRect& area) { rt->draw(area, c->look()); };
    std::vector<uint8_t> idle_rgba, cur_rgba;

    // Warmup idle frames.
    for (int f = 0; f < 3; ++f) {
        REQUIRE_MESSAGE(
            c->render_step(1.0f / 60.0f, [](ImGuiIO& io) {
                io.AddFocusEvent(true);
                io.AddMouseButtonEvent(0, false);
                io.AddMousePosEvent(-FLT_MAX, -FLT_MAX);
            }, draw_rt, &idle_rgba, &why),
            why);
    }

    const auto rect_it = rt->last_draw_links().panel_content_rects.find("panel_a");
    REQUIRE(rect_it != rt->last_draw_links().panel_content_rects.end());
    const ImRect pa_rect = rect_it->second;
    const ImRect mark_a_rect(ImVec2(pa_rect.Min.x + 12.0f, pa_rect.Min.y + 32.0f),
                             ImVec2(pa_rect.Min.x + 108.0f, pa_rect.Min.y + 128.0f));
    const ImRect mark_b_rect(ImVec2(pa_rect.Min.x + 212.0f, pa_rect.Min.y + 32.0f),
                             ImVec2(pa_rect.Min.x + 308.0f, pa_rect.Min.y + 128.0f));

    const float ax = pa_rect.Min.x + 60.0f, ay = pa_rect.Min.y + 80.0f;
    const float empty_x = pa_rect.Min.x + 160.0f, empty_y = pa_rect.Min.y + 80.0f;
    const float bx = pa_rect.Min.x + 260.0f, by = pa_rect.Min.y + 80.0f;
    const float ox = pa_rect.Min.x + 60.0f, oy = pa_rect.Min.y + 240.0f;

    // 1. Hover Mark A -> Mark A highlights and both panels see "a".
    REQUIRE(c->render_step(1.0f / 60.0f, [ax, ay](ImGuiIO& io) { io.AddMousePosEvent(ax, ay); }, draw_rt, &cur_rgba, &why));
    CHECK(read_st("a_hov_sp") == "a");
    CHECK(read_st("b_hov_sp") == "a");
    CHECK(rect_diff(idle_rgba, cur_rgba, mark_a_rect) > 0.01);
    CHECK(rect_diff(idle_rgba, cur_rgba, mark_b_rect) == 0.0);

    // 2. BLOCKER 2: Move Mark A -> empty space INSIDE panel_a -> Mark A clears & picks.hovered() == nil on THAT EXACT FRAME!
    REQUIRE(c->render_step(1.0f / 60.0f, [empty_x, empty_y](ImGuiIO& io) { io.AddMousePosEvent(empty_x, empty_y); }, draw_rt, &cur_rgba, &why));
    CHECK(read_st("a_hov_sp") == "nil");
    CHECK(read_st("a_hov_any") == "nil");
    CHECK(read_st("b_hov_sp") == "nil");
    CHECK(read_st("b_hov_any") == "nil");
    CHECK(rect_diff(idle_rgba, cur_rgba, mark_a_rect) == 0.0);

    // 3. Hover Mark A again, then move directly Mark A -> Mark B -> ONLY Mark B highlights on THAT EXACT FRAME!
    REQUIRE(c->render_step(1.0f / 60.0f, [ax, ay](ImGuiIO& io) { io.AddMousePosEvent(ax, ay); }, draw_rt, &cur_rgba, &why));
    CHECK(read_st("a_hov_sp") == "a");
    REQUIRE(c->render_step(1.0f / 60.0f, [bx, by](ImGuiIO& io) { io.AddMousePosEvent(bx, by); }, draw_rt, &cur_rgba, &why));
    CHECK(read_st("a_hov_sp") == "b");
    CHECK(read_st("b_hov_sp") == "b");
    CHECK(rect_diff(idle_rgba, cur_rgba, mark_a_rect) == 0.0);
    CHECK(rect_diff(idle_rgba, cur_rgba, mark_b_rect) > 0.01);

    // 4. BLOCKER 1: Hover-leave outside panel_a -> BOTH panel_a and panel_b see nil on THAT EXACT FRAME!
    REQUIRE(c->render_step(1.0f / 60.0f, [](ImGuiIO& io) { io.AddMousePosEvent(-FLT_MAX, -FLT_MAX); }, draw_rt, &cur_rgba, &why));
    CHECK(read_st("a_hov_sp") == "nil");
    CHECK(read_st("a_hov_any") == "nil");
    CHECK(read_st("b_hov_sp") == "nil");
    CHECK(read_st("b_hov_any") == "nil");
    CHECK(rect_diff(idle_rgba, cur_rgba, mark_b_rect) == 0.0);

    // 5. BLOCKER 1: Click Mark A in panel_a, then panel_b clears named space "probe" ->
    //    ValueStore pick for panel_a clears and BOTH panels read selection("probe") == nil on that exact frame!
    REQUIRE(c->render_step(1.0f / 60.0f, [ax, ay](ImGuiIO& io) { io.AddMousePosEvent(ax, ay); }, draw_rt, nullptr, &why));
    REQUIRE(c->render_step(1.0f / 60.0f, [](ImGuiIO& io) { io.AddMouseButtonEvent(0, true); }, draw_rt, nullptr, &why));
    REQUIRE(c->render_step(1.0f / 60.0f, [](ImGuiIO& io) { io.AddMouseButtonEvent(0, false); }, draw_rt, nullptr, &why));
    CHECK(read_st("a_sel_sp") == "a");
    CHECK(read_st("b_sel_sp") == "a");
    CHECK(s.values().last_pick("panel_a").has_value());

    // Move pointer outside panel_a and trigger panel_b to clear named space "probe".
    REQUIRE(s.values().set_state("do_clear", true, "test", caliper_builder::CommandOrigin::ui, nullptr).ok());
    REQUIRE(c->render_step(1.0f / 60.0f, [](ImGuiIO& io) { io.AddMousePosEvent(-FLT_MAX, -FLT_MAX); }, draw_rt, nullptr, &why));
    CHECK_FALSE(s.values().last_pick("panel_a").has_value());
    CHECK(read_st("b_sel_sp") == "nil");
    CHECK(read_st("b_sel_pa") == "nil");
    CHECK(read_st("b_sel_any") == "nil");
    // Next frame confirms panel_a also reads nil with zero stale ValueStore resurrection.
    REQUIRE(c->render_step(1.0f / 60.0f, nullptr, draw_rt, nullptr, &why));
    CHECK(read_st("a_sel_sp") == "nil");
    CHECK(read_st("a_sel_pa") == "nil");
    CHECK(read_st("a_sel_any") == "nil");

    // 6. MAJOR 3: Two overlapping marks under stationary pointer across 3 frames -> version increments once!
    const std::uint64_t ver_before_overlap = rt->picks_version();
    REQUIRE(c->render_step(1.0f / 60.0f, [ox, oy](ImGuiIO& io) { io.AddMousePosEvent(ox, oy); }, draw_rt, nullptr, &why));
    const std::uint64_t ver_ov_1 = rt->picks_version();
    const std::uint64_t sp_ov_1 = rt->key_space_versions().at("overlap");
    CHECK(ver_ov_1 == ver_before_overlap + 1);
    CHECK(sp_ov_1 == 1);
    for (int f = 2; f <= 3; ++f) {
        REQUIRE(c->render_step(1.0f / 60.0f, nullptr, draw_rt, nullptr, &why));
        CHECK(rt->picks_version() == ver_ov_1);
        CHECK(rt->key_space_versions().at("overlap") == 1);
    }

    c->with_context([&] { rt.reset(); });
    s.close();
}

TEST_CASE("linked_picks: non-strip scene.lines hover and highlight alignment (segment keys, vertex keys, and source rows)") {
    BlueprintOffscreen* c = canvas();
    if (!c) return;

    const std::string ws = fresh_dir("linked_picks_nonstrip_lines");
    caliper_builder::SessionOptions opts;
    opts.registry.check_results = true;
    auto opened = caliper_builder::Session::open(ws, opts);
    REQUIRE_MESSAGE(opened.error.ok(), opened.error.message);
    auto& s = *opened.session;

    // 4 rows forming 2 separated horizontal segments in [-1, 1] x [-1, 1]:
    // Segment 0 (rows 0, 1): y = +0.5, x from -0.7 to +0.7
    // Segment 1 (rows 2, 3): y = -0.5, x from -0.7 to +0.7
    const std::vector<float> seg_pts = {
        -0.7f,  0.5f,
         0.7f,  0.5f,
        -0.7f, -0.5f,
         0.7f, -0.5f,
    };
    auto live = std::make_shared<SyntheticLiveSource>();
    live->set_tensor("live:seg_lines", make_f32_tensor({4, 2}, seg_pts));
    s.data_sources().set(caliper_builder::CatalogKind::live, live);

    const std::string luau = R"luau(
--!strict
return {
    draw = function(_ctx: UiContext): ()
        local mode = state.get("mode")
        local ext_key = state.get("ext_key")
        if typeof(ext_key) == "number" and ext_key >= 0 then
            picks.hover({ key = ext_key, space = "lines_src" })
        elseif ext_key == -2 then
            picks.hover({ clear = true, space = "lines_src" })
        end
        local aw, ah = ui.avail_size()
        if scene.begin("vp", math.max(120, aw), math.max(120, ah), {
            camera = "pan_zoom",
            lock_view = true,
            axes = false,
            labels = false,
        }) then
            if mode == "seg_keys" then
                scene.lines("segs", {
                    xs = { -0.7, 0.7, -0.7, 0.7 },
                    ys = { 0.5, 0.5, -0.5, -0.5 },
                    strip = false,
                    width = 4.0,
                    key_space = "seg_space",
                    keys = { "seg0", "seg1" },
                })
            elseif mode == "vtx_keys" then
                scene.lines("segs", {
                    xs = { -0.7, 0.7, -0.7, 0.7 },
                    ys = { 0.5, 0.5, -0.5, -0.5 },
                    strip = false,
                    width = 4.0,
                    key_space = "vtx_space",
                    keys = { "v0", "v1", "v2", "v3" },
                })
            else
                scene.lines("segs", {
                    source = "lines_src",
                    x = 1,
                    y = 2,
                    strip = false,
                    width = 4.0,
                })
            end
            local r = scene.rect()
            local bx, by = scene.world_to_pixels(0.0, -0.5)
            state.set("seg1_x", r.x + bx)
            state.set("seg1_y", r.y + by)
            scene.finish()
        end
    end,
}
)luau";

    blueprint::Piece piece = make_inline_ui_piece("nonstrip_piece", luau);
    blueprint::Blueprint bp;
    bp.version = blueprint::kFormatVersion;
    bp.instrument.title = "Non-Strip Scene Lines";

    blueprint::Source src_def;
    src_def.id = "lines_src";
    src_def.catalog = "live:seg_lines";
    bp.sources.push_back(src_def);

    {
        blueprint::StateVar sv;
        sv.id = "mode";
        sv.type = blueprint::StateType::text;
        sv.default_value = std::string("seg_keys");
        bp.states.push_back(sv);
    }
    {
        blueprint::StateVar sv;
        sv.id = "ext_key";
        sv.type = blueprint::StateType::number;
        sv.default_value = -1.0;
        bp.states.push_back(sv);
    }
    for (const char* sid : {"seg1_x", "seg1_y"}) {
        blueprint::StateVar sv;
        sv.id = sid;
        sv.type = blueprint::StateType::number;
        sv.default_value = 0.0;
        bp.states.push_back(sv);
    }

    blueprint::Panel p1;
    p1.id = "scene_panel";
    p1.primitive = blueprint::Primitive::ui;
    p1.title = "Lines";
    p1.bind["lines_src"].bindings = {"lines_src"};
    bp.panels.push_back(p1);

    bp.pieces.push_back(piece);
    blueprint::Program prog;
    prog.id = "lines_ui";
    prog.panel = "scene_panel";
    prog.piece = blueprint::PieceRef{piece.name, piece.version, piece.hash, blueprint::PieceFrom::inline_piece};
    bp.programs.push_back(prog);
    bp.layout = blueprint::LayoutNode::of_panel("scene_panel");

    REQUIRE(invoke_ok(s, "blueprint.new", {{"title", "Non-Strip Scene Lines"}}).contains("text"));
    REQUIRE(invoke_ok(s, "blueprint.set_text", {{"text", blueprint::to_toml(bp)}}).contains("diff"));
    const auto open_bp = s.open_blueprint();
    REQUIRE(open_bp.has_value());

    constexpr int W = 480;
    constexpr int H = 480;
    REQUIRE(c->resize(W, H));
    SessionPanelSource panel_src(s);
    std::unique_ptr<BlueprintRuntime> rt;
    c->with_context([&] {
        rt = std::make_unique<BlueprintRuntime>(c->textures());
        rt->set_isolated(ws);
        rt->set_instrument_state(&s.values(), &s.history());
        rt->set_source(&panel_src);
#if defined(__APPLE__)
        if (c->native_device()) attach_metal(*rt, c);
#endif
        rt->set_blueprint(open_bp->blueprint);
    });

    auto band_diff = [&](const std::vector<uint8_t>& a, const std::vector<uint8_t>& b,
                         float fy0, float fy1, const ImRect& cr) -> double {
        const int x0 = std::clamp(static_cast<int>(cr.Min.x), 0, W);
        const int x1 = std::clamp(static_cast<int>(cr.Max.x), 0, W);
        const int y0 = std::clamp(static_cast<int>(cr.Min.y + fy0 * cr.GetHeight()), 0, H);
        const int y1 = std::clamp(static_cast<int>(cr.Min.y + fy1 * cr.GetHeight()), 0, H);
        std::size_t tot = 0, diff = 0;
        for (int y = y0; y < y1; ++y) {
            for (int x = x0; x < x1; ++x) {
                ++tot;
                const std::size_t idx = (static_cast<std::size_t>(y) * W + x) * 4u;
                if (std::abs(int(a[idx]) - int(b[idx])) > 4 ||
                    std::abs(int(a[idx + 1]) - int(b[idx + 1])) > 4 ||
                    std::abs(int(a[idx + 2]) - int(b[idx + 2])) > 4) {
                    ++diff;
                }
            }
        }
        return tot ? static_cast<double>(diff) / static_cast<double>(tot) : 0.0;
    };

    std::string why;
    auto draw_rt = [&](const ImRect& area) { rt->draw(area, c->look()); };
    std::vector<uint8_t> idle_rgba, hov_rgba;

    for (int f = 0; f < 3; ++f) {
        REQUIRE(c->render_step(1.0f / 60.0f, [](ImGuiIO& io) {
            io.AddFocusEvent(true);
            io.AddMousePosEvent(-FLT_MAX, -FLT_MAX);
        }, draw_rt, &idle_rgba, &why));
    }
    const auto cr_it = rt->last_draw_links().panel_content_rects.find("scene_panel");
    REQUIRE(cr_it != rt->last_draw_links().panel_content_rects.end());
    const ImRect cr = cr_it->second;
    {
        const auto uo = rt->ui_panel_output("scene_panel");
        REQUIRE(uo.has_value());
        REQUIRE_MESSAGE(uo->error.ok(), uo->error.code << ": " << uo->error.message);
    }
    auto read_num_st = [&](const char* id) -> float {
        blueprint::Reference ref;
        ref.kind = blueprint::Reference::Kind::state;
        ref.target = id;
        const json v = s.values().value(ref);
        return v.is_number() ? static_cast<float>(v.get<double>()) : 0.0f;
    };
    const float mid_x = read_num_st("seg1_x");
    const float bot_y = read_num_st("seg1_y");

    // 1. Per-segment keys (N/2): hover bottom segment -> key = "seg1", bottom half highlights, top half unchanged!
    REQUIRE(c->render_step(1.0f / 60.0f, [mid_x, bot_y](ImGuiIO& io) { io.AddMousePosEvent(mid_x, bot_y); },
                           draw_rt, &hov_rgba, &why));
    {
        const auto uo = rt->ui_panel_output("scene_panel");
        REQUIRE(uo.has_value());
        REQUIRE_MESSAGE(uo->error.ok(), uo->error.code << ": " << uo->error.message);
        REQUIRE(!uo->hover_writes.empty());
        REQUIRE(uo->hover_writes.back().pick.has_value());
        CHECK(uo->hover_writes.back().pick->key == caliper_ui::UiPickKey::from_string("seg1"));
        CHECK(uo->hover_writes.back().pick->index == std::optional<std::int64_t>(1));
    }
    CHECK(band_diff(idle_rgba, hov_rgba, 0.55f, 0.95f, cr) > 0.002);
    CHECK(band_diff(idle_rgba, hov_rgba, 0.05f, 0.45f, cr) == 0.0);

    // 2. Per-vertex keys (N): hover bottom segment -> key = "v2", index = 2, bottom half highlights, top half unchanged!
    REQUIRE(s.values().set_state("mode", std::string("vtx_keys"), "test", caliper_builder::CommandOrigin::ui, nullptr).ok());
    REQUIRE(c->render_step(1.0f / 60.0f, [](ImGuiIO& io) { io.AddMousePosEvent(-FLT_MAX, -FLT_MAX); },
                           draw_rt, &idle_rgba, &why));
    REQUIRE(c->render_step(1.0f / 60.0f, [mid_x, bot_y](ImGuiIO& io) { io.AddMousePosEvent(mid_x, bot_y); },
                           draw_rt, &hov_rgba, &why));
    {
        const auto uo = rt->ui_panel_output("scene_panel");
        REQUIRE(uo.has_value());
        REQUIRE(!uo->hover_writes.empty());
        REQUIRE(uo->hover_writes.back().pick.has_value());
        CHECK(uo->hover_writes.back().pick->key == caliper_ui::UiPickKey::from_string("v2"));
        CHECK(uo->hover_writes.back().pick->index == std::optional<std::int64_t>(2));
    }
    CHECK(band_diff(idle_rgba, hov_rgba, 0.55f, 0.95f, cr) > 0.002);
    CHECK(band_diff(idle_rgba, hov_rgba, 0.05f, 0.45f, cr) == 0.0);

    // 3. Source-bound strip=false: row 1 highlights top segment (0,1) NOT bottom segment (2,3);
    //    row 3 highlights bottom segment (2,3) cleanly without out-of-range fallback circles!
    REQUIRE(s.values().set_state("mode", std::string("source"), "test", caliper_builder::CommandOrigin::ui, nullptr).ok());
    REQUIRE(s.values().set_state("ext_key", -2.0, "test", caliper_builder::CommandOrigin::ui, nullptr).ok());
    REQUIRE(c->render_step(1.0f / 60.0f, [](ImGuiIO& io) { io.AddMousePosEvent(-FLT_MAX, -FLT_MAX); },
                           draw_rt, &idle_rgba, &why));

    REQUIRE(s.values().set_state("ext_key", 1.0, "test", caliper_builder::CommandOrigin::ui, nullptr).ok());
    REQUIRE(c->render_step(1.0f / 60.0f, nullptr, draw_rt, &hov_rgba, &why));
    CHECK(band_diff(idle_rgba, hov_rgba, 0.05f, 0.45f, cr) > 0.002);
    CHECK(band_diff(idle_rgba, hov_rgba, 0.55f, 0.95f, cr) == 0.0);

    REQUIRE(s.values().set_state("ext_key", 3.0, "test", caliper_builder::CommandOrigin::ui, nullptr).ok());
    REQUIRE(c->render_step(1.0f / 60.0f, nullptr, draw_rt, &hov_rgba, &why));
    CHECK(band_diff(idle_rgba, hov_rgba, 0.55f, 0.95f, cr) > 0.002);
    CHECK(band_diff(idle_rgba, hov_rgba, 0.05f, 0.45f, cr) == 0.0);

    c->with_context([&] { rt.reset(); });
    s.close();
}

TEST_CASE("linked_picks: blueprint.check avoids false lint_broken_link on hover-only + selection-only siblings and no-op clears") {
    BlueprintOffscreen* c = canvas();
    if (!c) return;

    const std::string ws = fresh_dir("linked_picks_scoped_deps");
    caliper_builder::SessionOptions opts;
    opts.registry.check_results = true;
    auto opened = caliper_builder::Session::open(ws, opts);
    REQUIRE_MESSAGE(opened.error.ok(), opened.error.message);
    auto& s = *opened.session;

    auto host = std::make_shared<LinkedReplaySessionHost>(c, &s, ws);
    s.set_host(host);

    const std::string writer_luau = R"luau(
--!strict
return {
    draw = function(_ctx: UiContext): ()
        -- No-op clears on an unpopulated space must not mark it mutated.
        picks.hover({ clear = true, space = "never_used" })
        picks.select({ clear = true, space = "never_used" })
        local aw, ah = ui.avail_size()
        local inp = canvas.begin("writer", math.max(120, aw), math.max(120, ah))
        canvas.rect_filled(0, 0, math.max(120, aw), math.max(120, ah), theme.ground)
        canvas.rect_filled(30, 30, 120, 120, theme.plate, {
            key = 1,
            key_space = "space_a",
            auto_highlight = true,
            selectable = true,
        })
        if inp.down then
            canvas.circle_filled(inp.x, inp.y, 2.0, theme.focus)
        end
        canvas.finish()
    end,
}
)luau";

    const std::string sel_only_luau = R"luau(
--!strict
return {
    draw = function(_ctx: UiContext): ()
        local sel = picks.selection("space_a")
        local sel_any = picks.selection()
        local aw, ah = ui.avail_size()
        canvas.begin("sel_view", math.max(100, aw), math.max(100, ah))
        local bg = (sel ~= nil or sel_any ~= nil) and theme.accent or theme.ground
        canvas.rect_filled(0, 0, math.max(100, aw), math.max(100, ah), bg)
        canvas.finish()
    end,
}
)luau";

    const std::string other_space_luau = R"luau(
--!strict
return {
    draw = function(_ctx: UiContext): ()
        local h = picks.hovered("space_b")
        local sel = picks.selection("space_b")
        local aw, ah = ui.avail_size()
        canvas.begin("other_view", math.max(100, aw), math.max(100, ah))
        local bg = (h ~= nil or sel ~= nil) and theme.accent or theme.ground
        canvas.rect_filled(0, 0, math.max(100, aw), math.max(100, ah), bg)
        canvas.finish()
    end,
}
)luau";

    blueprint::Piece p_writer = make_inline_ui_piece("writer_p", writer_luau);
    blueprint::Piece p_sel = make_inline_ui_piece("sel_only_p", sel_only_luau);
    blueprint::Piece p_other = make_inline_ui_piece("other_space_p", other_space_luau);

    blueprint::Blueprint bp;
    bp.version = blueprint::kFormatVersion;
    bp.instrument.title = "Scoped Hover vs Selection Dependencies";

    for (const auto& [id, title] : std::vector<std::pair<const char*, const char*>>{
             {"writer_panel", "Writer"},
             {"sel_only_panel", "Selection Only"},
             {"other_space_panel", "Space B Only"},
         }) {
        blueprint::Panel p;
        p.id = id;
        p.primitive = blueprint::Primitive::ui;
        p.title = title;
        bp.panels.push_back(p);
    }
    bp.pieces.push_back(p_writer);
    bp.pieces.push_back(p_sel);
    bp.pieces.push_back(p_other);

    auto add_prog = [&](const char* pid, const char* panel, const blueprint::Piece& pc) {
        blueprint::Program pr;
        pr.id = pid;
        pr.panel = panel;
        pr.piece = blueprint::PieceRef{pc.name, pc.version, pc.hash, blueprint::PieceFrom::inline_piece};
        bp.programs.push_back(pr);
    };
    add_prog("writer_ui", "writer_panel", p_writer);
    add_prog("sel_ui", "sel_only_panel", p_sel);
    add_prog("other_ui", "other_space_panel", p_other);

    blueprint::LayoutNode root;
    root.kind = blueprint::LayoutNode::Kind::split;
    root.split = blueprint::SplitDirection::horizontal;
    root.shares = {34.0, 33.0, 33.0};
    root.children = {
        blueprint::LayoutNode::of_panel("writer_panel"),
        blueprint::LayoutNode::of_panel("sel_only_panel"),
        blueprint::LayoutNode::of_panel("other_space_panel"),
    };
    bp.layout = std::move(root);

    REQUIRE(invoke_ok(s, "blueprint.new", {{"title", "Scoped Hover vs Selection Dependencies"}}).contains("text"));
    REQUIRE(invoke_ok(s, "blueprint.set_text", {{"text", blueprint::to_toml(bp)}}).contains("diff"));

    // Step 0: wait (no-op clears on "never_used" must NOT mutate links).
    // Step 1: move onto mark in writer_panel -> hover-only in space_a -> ZERO false broken link on sel_only_panel or other_space_panel!
    // Step 2: click mark in writer_panel -> selection in space_a -> sel_only_panel updates, other_space_panel NOT flagged!
    const json gestures = json::array({
        {{"op", "wait"}, {"frames", 1}},
        {{"op", "move"}, {"panel", "writer_panel"}, {"fx", 0.35}, {"fy", 0.35}},
        {{"op", "click"}, {"panel", "writer_panel"}, {"fx", 0.35}, {"fy", 0.35}},
    });

    const json res = invoke_ok(s, "blueprint.check", {{"width", 900}, {"height", 420}, {"gestures", gestures}});
    INFO("scoped_deps_lint=" << res["lint"].dump());
    CHECK(res["ok"] == true);
    CHECK(res["lint"].empty());
    REQUIRE(res["replay"].size() == 3);
    CHECK(res["replay"][0]["mutated_links"] == false);
    CHECK(res["replay"][1]["mutated_links"] == true);
    CHECK(res["replay"][1]["linked_changed"] == true);
    CHECK(res["replay"][2]["mutated_links"] == true);
    CHECK(res["replay"][2]["linked_changed"] == true);
    CHECK(contains_str(res["replay"][2]["changed_panels"], "sel_only_panel"));
    CHECK_FALSE(contains_str(res["replay"][2]["changed_panels"], "other_space_panel"));

    s.set_host(nullptr);
    s.close();
}

TEST_CASE("linked_picks: GPU fallback respects selectable above the immediate pick cap") {
    BlueprintOffscreen* c = canvas();
    if (!c) return;

    const std::string ws = fresh_dir("linked_picks_gpu_fallback");
    auto opened = caliper_builder::Session::open(ws, {});
    REQUIRE_MESSAGE(opened.error.ok(), opened.error.message);
    auto& session = *opened.session;
    std::vector<float> points(65537u * 2u, 10.0f);
    points[0] = points[1] = 0.0f;
    auto live = std::make_shared<SyntheticLiveSource>();
    live->set_tensor("live:fallback_points", make_f32_tensor({65537, 2}, points));
    session.data_sources().set(caliper_builder::CatalogKind::live, live);

    const std::string src = R"luau(
--!strict
return {
    draw = function(_ctx: UiContext): ()
        if scene.begin("vp", 320, 320, {
            center_x = 0, center_y = 0, half_height = 1,
            interactive = false, axes = false, labels = false,
        }) then
            scene.points("dots", {
                source = "dots", x = 1, y = 2, size = 28,
                key_space = "dots", selectable = state.get("enabled") == 1,
            })
            local r = scene.rect()
            local x, y = scene.world_to_pixels(0, 0)
            state.set("click_x", r.x + x)
            state.set("click_y", r.y + y)
            local input = scene.finish()
            if input.pick then state.set("clicked", 1) end
            if input.hover_pick then state.set("hovered", 1) end
        end
    end,
}
)luau";
    blueprint::Blueprint bp;
    bp.version = blueprint::kFormatVersion;
    blueprint::Panel panel;
    panel.id = "main";
    panel.primitive = blueprint::Primitive::ui;
    panel.bind["dots"].bindings = {"dots"};
    bp.panels.push_back(panel);
    blueprint::Source source;
    source.id = "dots";
    source.catalog = "live:fallback_points";
    bp.sources.push_back(source);
    for (const char* id : {"enabled", "click_x", "click_y", "clicked", "hovered"}) {
        blueprint::StateVar state;
        state.id = id;
        state.type = blueprint::StateType::number;
        state.default_value = 0.0;
        bp.states.push_back(state);
    }
    const auto piece = make_inline_ui_piece("fallback_selectable", src);
    bp.pieces.push_back(piece);
    blueprint::Program program;
    program.id = "ui";
    program.panel = "main";
    program.piece = blueprint::PieceRef{piece.name, piece.version, piece.hash, blueprint::PieceFrom::inline_piece};
    bp.programs.push_back(program);
    invoke_ok(session, "blueprint.new", {{"title", "GPU Pick Fallback"}});
    invoke_ok(session, "blueprint.set_text", {{"text", blueprint::to_toml(bp)}});
    auto& values = session.values();
    SessionPanelSource panel_source(session);
    std::unique_ptr<BlueprintRuntime> rt;
    c->with_context([&] {
        rt = std::make_unique<BlueprintRuntime>(c->textures());
        rt->set_instrument_state(&values, nullptr);
        rt->set_isolated(ws);
        rt->set_source(&panel_source);
#if defined(__APPLE__)
        attach_metal(*rt, c);
#endif
        rt->set_blueprint(bp);
        ImGui::GetIO().AddMousePosEvent(-100, -100);
        ImGui::GetIO().AddMouseButtonEvent(ImGuiMouseButton_Left, false);
    });
    REQUIRE(c->resize(420, 420));
    auto read_state_num = [](const caliper_builder::ValueStore& store, const char* id) {
        blueprint::Reference ref;
        ref.kind = blueprint::Reference::Kind::state;
        ref.target = id;
        return store.value(ref).get<double>();
    };
    auto frame = [&] {
        std::vector<uint8_t> rgba;
        std::string why;
        REQUIRE_MESSAGE(c->render_step(1.0f / 60.0f, nullptr,
            [&](const ImRect& area) { rt->draw(area, c->look()); }, &rgba, &why), why);
        const auto out = rt->ui_panel_output("main");
        REQUIRE(out.has_value());
        REQUIRE_MESSAGE(out->error.ok(), out->error.code << ": " << out->error.message);
    };
    frame();
    frame();
    REQUIRE_FALSE(rt->ui_panel_output("main")->loading);
    const float x = static_cast<float>(read_state_num(values, "click_x"));
    const float y = static_cast<float>(read_state_num(values, "click_y"));
    c->with_context([&] { ImGui::GetIO().AddMousePosEvent(x, y); });
    for (int i = 0; i < 8; ++i) {
        frame();
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    CHECK(read_state_num(values, "hovered") == 1.0);
    for (int enabled : {0, 1}) {
        REQUIRE(values.set_state("enabled", double(enabled), "test", caliper_builder::CommandOrigin::ui, nullptr).ok());
        frame();
        c->with_context([&] { ImGui::GetIO().AddMouseButtonEvent(ImGuiMouseButton_Left, true); });
        frame();
        c->with_context([&] { ImGui::GetIO().AddMouseButtonEvent(ImGuiMouseButton_Left, false); });
        for (int i = 0; i < 8; ++i) {
            frame();
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
        CHECK(read_state_num(values, "clicked") == double(enabled));
    }
    c->with_context([&] { rt.reset(); });
    session.close();
}

TEST_CASE("linked_picks: guard recovery preserves picks after a scene preview") {
    BlueprintOffscreen* c = canvas();
    if (!c) return;
    const std::string ws = fresh_dir("linked_picks_recovery");
    auto opened = caliper_builder::Session::open(ws, {});
    REQUIRE_MESSAGE(opened.error.ok(), opened.error.message);
    auto& session = *opened.session;
    const auto piece = make_inline_ui_piece("pick_recovery", R"luau(
--!strict
return { draw = function(_ctx: UiContext): ()
    local fail = state_typed.bool("fail", false)
    picks.select({key = if fail then 2 else 1, space = "probe"})
    canvas.begin("marks", 100, 100)
    canvas.rect_filled(10, 10, 70, 70, theme.line, {key = 1, key_space = "probe"})
    canvas.finish()
    if fail then picks.hover({key = 2, space = "probe"}) end
    if scene.begin("scene", 100, 100, {interactive = false, axes = false, labels = false}) then
        scene.finish()
    end
    if fail then picks.select({keys = table.create(4097, 2), space = "probe"}) end
end }
)luau");
    blueprint::Blueprint bp;
    bp.version = blueprint::kFormatVersion;
    blueprint::Panel panel;
    panel.id = "main";
    panel.primitive = blueprint::Primitive::ui;
    bp.panels.push_back(panel);
    blueprint::StateVar fail;
    fail.id = "fail";
    fail.type = blueprint::StateType::boolean;
    fail.default_value = false;
    bp.states.push_back(fail);
    bp.pieces.push_back(piece);
    blueprint::Program program;
    program.id = "ui";
    program.panel = "main";
    program.piece = blueprint::PieceRef{piece.name, piece.version, piece.hash, blueprint::PieceFrom::inline_piece};
    bp.programs.push_back(program);
    invoke_ok(session, "blueprint.new", {{"title", "Pick Recovery"}});
    invoke_ok(session, "blueprint.set_text", {{"text", blueprint::to_toml(bp)}});
    auto& values = session.values();
    std::unique_ptr<BlueprintRuntime> rt;
    c->with_context([&] {
        rt = std::make_unique<BlueprintRuntime>(c->textures());
        rt->set_isolated(ws);
        rt->set_instrument_state(&values, nullptr);
#if defined(__APPLE__)
        attach_metal(*rt, c);
#endif
        rt->set_blueprint(bp);
        ImGui::GetIO().AddMousePosEvent(-100, -100);
        ImGui::GetIO().AddMouseButtonEvent(ImGuiMouseButton_Left, false);
    });
    REQUIRE(c->resize(420, 420));
    auto frame = [&] {
        std::string why;
        REQUIRE_MESSAGE(c->render_step(1.0f / 60.0f, nullptr,
            [&](const ImRect& area) { rt->draw(area, c->look()); }, nullptr, &why), why);
    };
    frame();
    frame();
    const ImRect content = rt->last_draw_links().panel_content_rects.at("main");
    c->with_context([&] { ImGui::GetIO().AddMousePosEvent(content.Min.x + 40, content.Min.y + 40); });
    frame();
    const auto good = rt->ui_panel_output("main");
    REQUIRE(good.has_value());
    REQUIRE_MESSAGE(good->error.ok(), good->error.message);
    REQUIRE(good->hover_pick.has_value());
    CHECK(good->hover_pick->key == caliper_ui::UiPickKey::from_int(1));
    const auto version = rt->picks_version();
    const auto spaces = rt->key_space_versions();
    blueprint::Reference selection;
    selection.kind = blueprint::Reference::Kind::selection;
    selection.target = "main";
    const auto selection_version = values.version(selection);
    REQUIRE(values.set_state("fail", true, "test", caliper_builder::CommandOrigin::ui, nullptr).ok());
    frame();
    const auto failed = rt->ui_panel_output("main");
    REQUIRE(failed.has_value());
    CHECK(failed->kept_last_good_frame);
    CHECK_FALSE(failed->error_card);
    CHECK(rt->picks_version() == version);
    CHECK(rt->key_space_versions() == spaces);
    REQUIRE(values.last_pick("main").has_value());
    CHECK(values.last_pick("main")->index == 1);
    CHECK(values.version(selection) == selection_version);
    REQUIRE(values.set_state("fail", false, "test", caliper_builder::CommandOrigin::ui, nullptr).ok());
    frame();
    const auto recovered = rt->ui_panel_output("main");
    REQUIRE(recovered.has_value());
    CHECK_MESSAGE(recovered->error.ok(), recovered->error.message);
    CHECK(recovered->recovered_after_gc);
    CHECK(rt->picks_version() == version);
    CHECK(rt->key_space_versions() == spaces);
    c->with_context([&] { rt.reset(); });
    session.close();
}

}  // TEST_SUITE("gpu")
