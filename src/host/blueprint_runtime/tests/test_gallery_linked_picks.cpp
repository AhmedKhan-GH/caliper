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
#include <cstdio>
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

}  // TEST_SUITE("gpu")
