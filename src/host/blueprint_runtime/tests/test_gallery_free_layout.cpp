// Multi-size gallery and gesture replay tests for ui.area free fractional layout (PR 7, M15).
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

#include <doctest/doctest.h>
#include <imgui.h>
#include <stb_image.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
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

class FreeLayoutHost final : public caliper_builder::SessionHost {
public:
    FreeLayoutHost(BlueprintOffscreen* canvas, caliper_builder::Session* session, std::string workspace)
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

void verify_or_update_gallery_png(const fs::path& ref_path, const std::string& actual_png, int expected_w,
                                  int expected_h, bool update_mode) {
    int aw = 0, ah = 0;
    std::vector<uint8_t> actual_rgba;
    REQUIRE_MESSAGE(decode_png_rgba(actual_png, &aw, &ah, &actual_rgba), "failed to decode rendered PNG");
    CHECK(aw == expected_w);
    CHECK(ah == expected_h);
    CHECK_MESSAGE(actual_png.size() <= 250u * 1024u,
                  ref_path.filename().string() << " PNG size " << actual_png.size() << " exceeds 250 KiB cap");

    if (update_mode) {
        write_binary_file(ref_path, actual_png);
        std::fprintf(stderr, "[GALLERY] wrote %s (%zu bytes, %dx%d)\n", ref_path.string().c_str(), actual_png.size(),
                     aw, ah);
        return;
    }

    REQUIRE_MESSAGE(fs::exists(ref_path), "missing gallery reference PNG: " << ref_path.string());
    const std::string ref_bytes = read_text_file(ref_path);
    int rw = 0, rh = 0;
    std::vector<uint8_t> ref_rgba;
    REQUIRE_MESSAGE(decode_png_rgba(ref_bytes, &rw, &rh, &ref_rgba), "failed to decode reference PNG");
    REQUIRE(rw == expected_w);
    REQUIRE(rh == expected_h);
    const double diff = image_diff_ratio(ref_rgba, actual_rgba, 4);
    INFO("gallery=" << ref_path.string() << " diff_ratio=" << diff);
    CHECK(diff <= 0.005);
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

}  // namespace

TEST_SUITE("gpu") {

TEST_CASE("free_layout: multi-size gallery matches references at 960x600 and 1440x900 with zero text faults") {
    BlueprintOffscreen* c = canvas();
    if (!c) return;

    const char* upd_env = std::getenv(caliper_env::kTestUpdateGallery);
    const bool update_mode = (upd_env != nullptr && std::string(upd_env) == "1");

    const fs::path fl_dir = fs::path(CALIPER_GALLERY_DIR) / "free_layout";
    const std::string ws = fresh_dir("gallery_free_layout");
    copy_pieces_dir(fl_dir, ws);

    if (update_mode) {
        blueprint::Blueprint empty_bp;
        const auto fp = caliper_builder::find_piece(
            caliper_builder::PieceLibrary::builtin(), ws, empty_bp,
            blueprint::PieceFrom::workspace, "inset_scene_over_canvas", 1);
        if (!fp.error) {
            std::fprintf(stderr, "[GALLERY] piece inset_scene_over_canvas@1 hash = %s\n",
                         pg::piece_hash(fp.piece).c_str());
        } else {
            std::fprintf(stderr, "[GALLERY] piece inset_scene_over_canvas@1 error = %s: %s\n",
                         fp.error.code.c_str(), fp.error.message.c_str());
        }
    }

    auto sp = open_test_session(ws);
    auto& s = *sp;
    auto host = std::make_shared<FreeLayoutHost>(c, &s, ws);
    s.set_host(host);

    const std::string bp_toml = read_text_file(fl_dir / "free_layout.blueprint.toml");
    REQUIRE(invoke_ok(s, "blueprint.new", {{"title", "Free Layout"}}).contains("text"));
    REQUIRE(invoke_ok(s, "blueprint.set_text", {{"text", bp_toml}}).contains("diff"));

    struct SizeSpec {
        int width;
        int height;
        const char* ref_file;
    };
    const SizeSpec sizes[] = {
        {960, 600, "reference_960x600.png"},
        {1440, 900, "reference_1440x900.png"},
    };

    for (const SizeSpec& sz : sizes) {
        CAPTURE(sz.width);
        CAPTURE(sz.height);
        const json gestures = json::array({
            {{"op", "wait"}, {"frames", 2}},
        });
        const json res = invoke_ok(
            s, "blueprint.check", {{"width", sz.width}, {"height", sz.height}, {"gestures", gestures}});
        INFO("lint=" << res["lint"].dump());
        INFO("runtime_errors=" << res["runtime_errors"].dump());
        INFO("clipped_text=" << res["clipped_text"].dump());
        INFO("overlapping_text=" << res["overlapping_text"].dump());
        CHECK(res["ok"] == true);
        CHECK(res["lint"].empty());
        CHECK(res["runtime_errors"].empty());
        CHECK(res["clipped_text"].empty());
        CHECK(res["overlapping_text"].empty());
        REQUIRE(res["replay"].size() == 1);

        const std::string png = decode_base64(res["replay"][0]["png_base64"].get<std::string>());
        verify_or_update_gallery_png(fl_dir / sz.ref_file, png, sz.width, sz.height, update_mode);
    }

    s.set_host(nullptr);
    s.close();
}

TEST_CASE("free_layout: gesture replay clicks hit inset area while blocking canvas and hit canvas outside inset") {
    BlueprintOffscreen* c = canvas();
    if (!c) return;

    const fs::path fl_dir = fs::path(CALIPER_GALLERY_DIR) / "free_layout";
    const std::string ws = fresh_dir("gallery_free_layout_replay");
    copy_pieces_dir(fl_dir, ws);

    // Build a two-panel blueprint pairing inset_scene_over_canvas@1 with a linked sibling readout
    // that renders distinct high-contrast bands for selected_zone and inset_mode.
    const std::string readout_luau = R"luau(
--!strict
return {
    draw = function(_ctx: UiContext): ()
        local raw_zone = state.get("selected_zone")
        local zone = if type(raw_zone) == "string" then raw_zone else "zone_a"
        local raw_mode = state.get("inset_mode")
        local mode = if type(raw_mode) == "number" and raw_mode >= 0.5 then 1 else 0

        local aw, ah = ui.avail_size()
        local cw = math.max(120.0, aw)
        local ch = math.max(120.0, ah)
        canvas.begin("linked_readout", cw, ch)
        canvas.rect_filled(0, 0, cw, ch, theme.ground)

        -- Distinct zone band color and position; zone_under_inset flashes warning if ever leaked!
        local z_col = theme.series_color(1)
        local z_y = 64.0
        if zone == "zone_b" then
            z_col = theme.series_color(2)
            z_y = 128.0
        elseif zone == "zone_c" then
            z_col = theme.series_color(3)
            z_y = 192.0
        elseif zone == "zone_under_inset" then
            z_col = theme.status_error
            z_y = 256.0
        end
        canvas.rect_filled(16.0, z_y, cw - 32.0, 44.0, z_col)

        -- Distinct mode indicator band at bottom
        local m_col = if mode == 1 then theme.accent else theme.plate
        canvas.rect_filled(16.0, ch - 76.0, cw - 32.0, 52.0, m_col)
        canvas.rect(16.0, ch - 76.0, cw - 32.0, 52.0, theme.rule, 1.0)

        canvas.text(16.0, 14.0, "Zone: " .. zone, theme.text, { mono = true })
        canvas.text(16.0, 36.0, string.format("Inset Mode: %d", mode), theme.secondary, { mono = true })
        canvas.finish()
    end,
}
)luau";

    const std::string stage_src = read_text_file(fl_dir / "pieces/inset_scene_over_canvas/1/ui.luau");
    blueprint::Piece p_stage = make_inline_ui_piece("inset_stage_inline", stage_src);
    blueprint::Piece p_readout = make_inline_ui_piece("linked_readout_inline", readout_luau);

    blueprint::Blueprint bp;
    bp.version = blueprint::kFormatVersion;
    bp.instrument.title = "Free Layout Linked Replay";

    blueprint::StateVar st_zone;
    st_zone.id = "selected_zone";
    st_zone.type = blueprint::StateType::text;
    st_zone.default_value = "zone_a";
    bp.states.push_back(st_zone);

    blueprint::StateVar st_mode;
    st_mode.id = "inset_mode";
    st_mode.type = blueprint::StateType::number;
    st_mode.default_value = 0.0;
    bp.states.push_back(st_mode);

    blueprint::Panel p1;
    p1.id = "stage";
    p1.primitive = blueprint::Primitive::ui;
    p1.title = "Inset Stage";
    bp.panels.push_back(p1);

    blueprint::Panel p2;
    p2.id = "readout";
    p2.primitive = blueprint::Primitive::ui;
    p2.title = "Linked Readout";
    bp.panels.push_back(p2);

    bp.pieces.push_back(p_stage);
    bp.pieces.push_back(p_readout);

    blueprint::Program pr1;
    pr1.id = "stage_ui";
    pr1.panel = "stage";
    pr1.piece = blueprint::PieceRef{p_stage.name, p_stage.version, p_stage.hash, blueprint::PieceFrom::inline_piece};
    bp.programs.push_back(pr1);

    blueprint::Program pr2;
    pr2.id = "readout_ui";
    pr2.panel = "readout";
    pr2.piece = blueprint::PieceRef{p_readout.name, p_readout.version, p_readout.hash, blueprint::PieceFrom::inline_piece};
    bp.programs.push_back(pr2);

    blueprint::LayoutNode root;
    root.kind = blueprint::LayoutNode::Kind::split;
    root.split = blueprint::SplitDirection::horizontal;
    root.shares = {75.0, 25.0};
    root.children = {
        blueprint::LayoutNode::of_panel("stage"),
        blueprint::LayoutNode::of_panel("readout"),
    };
    bp.layout = std::move(root);

    const std::string toml = blueprint::to_toml(bp);

    auto sp = open_test_session(ws);
    auto& s = *sp;
    auto host = std::make_shared<FreeLayoutHost>(c, &s, ws);
    s.set_host(host);

    // Step 0: warmup frame.
    // Step 1: click inside inset_scene (fx=0.76, fy=0.28) directly over canvas "zone_under_inset".
    //         Must hit inset_scene (toggling inset_mode -> 1) and update linked readout on same frame,
    //         while blocking underlying canvas ("zone_under_inset" must NOT be selected).
    // Step 2: click outside inset areas on canvas Cluster B (fx=0.17, fy=0.72).
    //         Must hit underlying canvas ("zone_b") and update linked readout on same frame.
    const json gestures = json::array({
        {{"op", "wait"}, {"frames", 2}},
        {{"op", "click"}, {"panel", "stage"}, {"fx", 0.76}, {"fy", 0.28}, {"expect_linked_change", true}},
        {{"op", "click"}, {"panel", "stage"}, {"fx", 0.17}, {"fy", 0.72}, {"expect_linked_change", true}},
    });

    const json res = invoke_ok(
        s, "blueprint.check", {{"text", toml}, {"width", 1120}, {"height", 640}, {"gestures", gestures}});
    INFO("lint=" << res["lint"].dump());
    INFO("runtime_errors=" << res["runtime_errors"].dump());
    INFO("clipped_text=" << res["clipped_text"].dump());
    INFO("overlapping_text=" << res["overlapping_text"].dump());
    CHECK(res["ok"] == true);
    CHECK(res["lint"].empty());
    CHECK(res["runtime_errors"].empty());
    CHECK(res["clipped_text"].empty());
    CHECK(res["overlapping_text"].empty());

    REQUIRE(res["replay"].size() == 3);
    // Step 1: inset_scene click
    CHECK(res["replay"][1]["op"] == "click");
    CHECK(res["replay"][1]["mutated_links"] == true);
    CHECK(res["replay"][1]["linked_changed"] == true);
    CHECK(contains_str(res["replay"][1]["changed_panels"], "stage"));
    CHECK(contains_str(res["replay"][1]["changed_panels"], "readout"));

    // Step 2: background canvas click outside insets
    CHECK(res["replay"][2]["op"] == "click");
    CHECK(res["replay"][2]["mutated_links"] == true);
    CHECK(res["replay"][2]["linked_changed"] == true);
    CHECK(contains_str(res["replay"][2]["changed_panels"], "stage"));
    CHECK(contains_str(res["replay"][2]["changed_panels"], "readout"));

    // Verify all three frames differ visually and that step 1 did NOT select zone_under_inset (which paints
    // the readout panel's lower-middle band at y=256 in status_error color instead of keeping zone_a at y=64).
    int w0 = 0, h0 = 0, w1 = 0, h1 = 0, w2 = 0, h2 = 0;
    std::vector<uint8_t> rgba0, rgba1, rgba2;
    REQUIRE(decode_png_rgba(decode_base64(res["replay"][0]["png_base64"].get<std::string>()), &w0, &h0, &rgba0));
    REQUIRE(decode_png_rgba(decode_base64(res["replay"][1]["png_base64"].get<std::string>()), &w1, &h1, &rgba1));
    REQUIRE(decode_png_rgba(decode_base64(res["replay"][2]["png_base64"].get<std::string>()), &w2, &h2, &rgba2));
    CHECK(image_diff_ratio(rgba0, rgba1, 4) > 0.005);
    CHECK(image_diff_ratio(rgba1, rgba2, 4) > 0.005);

    // Sample pixel inside readout's zone_under_inset error band (panel x ~ 75%..100% -> x = 980, y ~ 295)
    // vs zone_a band (x = 980, y ~ 110) in step 1: zone_a band stays unchanged between step 0 and step 1!
    auto sample_changed = [&](const std::vector<uint8_t>& a, const std::vector<uint8_t>& b, int x, int y) {
        const std::size_t idx = (static_cast<std::size_t>(y) * static_cast<std::size_t>(w0) +
                                 static_cast<std::size_t>(x)) * 4u;
        return std::abs(static_cast<int>(a[idx + 0]) - static_cast<int>(b[idx + 0])) > 10 ||
               std::abs(static_cast<int>(a[idx + 1]) - static_cast<int>(b[idx + 1])) > 10 ||
               std::abs(static_cast<int>(a[idx + 2]) - static_cast<int>(b[idx + 2])) > 10;
    };
    // After step 1 (inset click): readout bottom mode band changed, readout zone_under_inset band did NOT light up.
    CHECK(sample_changed(rgba0, rgba1, 980, 580));
    CHECK_FALSE(sample_changed(rgba0, rgba1, 980, 305));
    // After step 2 (canvas Cluster B click): readout zone_b band changed!
    CHECK(sample_changed(rgba1, rgba2, 980, 175));

    s.set_host(nullptr);
    s.close();
}

}  // TEST_SUITE("gpu")
