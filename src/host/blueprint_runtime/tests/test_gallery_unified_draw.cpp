// Unified drawing surface gallery and gesture-replay verification tests (PR 3, M15).
#include "blueprint_runtime/blueprint_offscreen.h"
#include "blueprint_runtime/blueprint_runtime.h"

#include "blueprint_test_canvas.h"
#include "blueprint_test_workspace.h"
#include "env_gen.h"

#include <caliper_builder/blueprint/format.h>
#include <caliper_builder/programs/pieces.h>
#include <caliper_builder/session/piece_commands.h>
#include <caliper_builder/session/session.h>

#include <doctest/doctest.h>
#include <stb_image.h>

#include <cmath>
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

class UnifiedReplaySessionHost final : public caliper_builder::SessionHost {
public:
    UnifiedReplaySessionHost(BlueprintOffscreen* canvas, caliper_builder::Session* session, std::string workspace)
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

}  // namespace

TEST_SUITE("gpu") {

TEST_CASE("gallery: unified_drawing Bezier mark hits in canvas, plot, and scene and matches reference PNG") {
    BlueprintOffscreen* c = canvas();
    if (!c) return;

    const char* upd_env = std::getenv(caliper_env::kTestUpdateGallery);
    const bool update_mode = (upd_env != nullptr && std::string(upd_env) == "1");

    const fs::path ud_dir = fs::path(CALIPER_GALLERY_DIR) / "unified_drawing";
    const std::string ws = fresh_dir("gallery_unified_drawing");
    copy_pieces_dir(ud_dir, ws);

    if (update_mode) {
        blueprint::Blueprint empty_bp;
        for (const char* pname : {"unified_bezier", "unified_readout"}) {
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
    auto host = std::make_shared<UnifiedReplaySessionHost>(c, &s, ws);
    s.set_host(host);

    const std::string bp_toml = read_text_file(ud_dir / "unified_drawing.blueprint.toml");
    const json gestures = json::parse(read_text_file(ud_dir / "gestures.json"));
    REQUIRE(invoke_ok(s, "blueprint.new", {{"title", "Unified Drawing Surface"}}).contains("text"));
    REQUIRE(invoke_ok(s, "blueprint.set_text", {{"text", bp_toml}}).contains("diff"));

    const json res = invoke_ok(s, "blueprint.check", {{"width", 960}, {"height", 600}, {"gestures", gestures}});
    INFO("unified_drawing_lint=" << res["lint"].dump());
    CHECK(res["ok"] == true);
    CHECK(res["lint"].empty());
    REQUIRE(res["replay"].size() == 4);

    // Step 0: initial idle frame.
    CHECK(res["replay"][0]["op"] == "wait");
    CHECK(res["replay"][0]["linked_changed"] == true);

    // Steps 1..3: click over bezier_mark in canvas, plot, and scene respectively;
    // each must trigger canvas.hit() == "bezier_mark" and update the linked readout on the same frame.
    std::vector<std::vector<uint8_t>> step_rgba(4);
    std::string final_png;
    for (int i = 0; i < 4; ++i) {
        const std::string png = decode_base64(res["replay"][static_cast<std::size_t>(i)]["png_base64"].get<std::string>());
        int w = 0, h = 0;
        REQUIRE(decode_png_rgba(png, &w, &h, &step_rgba[static_cast<std::size_t>(i)]));
        CHECK(w == 960);
        CHECK(h == 600);
        if (i > 0) {
            CAPTURE(i);
            CHECK(res["replay"][static_cast<std::size_t>(i)]["op"] == "click");
            CHECK(res["replay"][static_cast<std::size_t>(i)]["mutated_links"] == true);
            CHECK(res["replay"][static_cast<std::size_t>(i)]["linked_changed"] == true);
            CHECK(contains_str(res["replay"][static_cast<std::size_t>(i)]["changed_panels"], "surfaces"));
            CHECK(contains_str(res["replay"][static_cast<std::size_t>(i)]["changed_panels"], "readout"));
            CHECK(image_diff_ratio(
                      step_rgba[static_cast<std::size_t>(i - 1)],
                      step_rgba[static_cast<std::size_t>(i)],
                      4) > 0.002);
        }
        if (i == 3)
            final_png = png;
    }

    // Verify stored reference PNG (< 150 KB, 960x600, within 0.5% pixel diff).
    CHECK_MESSAGE(final_png.size() < 150u * 1024u, "reference.png size " << final_png.size() << " exceeds 150 KB cap");
    const fs::path ref_path = ud_dir / "reference.png";
    if (update_mode) {
        write_binary_file(ref_path, final_png);
        std::fprintf(stderr, "[GALLERY] wrote %s (%zu bytes, 960x600)\n", ref_path.string().c_str(), final_png.size());
    } else {
        REQUIRE_MESSAGE(fs::exists(ref_path), "missing gallery reference PNG: " << ref_path.string());
        const std::string ref_bytes = read_text_file(ref_path);
        CHECK(ref_bytes.size() < 150u * 1024u);
        int rw = 0, rh = 0;
        std::vector<uint8_t> ref_rgba;
        REQUIRE(decode_png_rgba(ref_bytes, &rw, &rh, &ref_rgba));
        REQUIRE(rw == 960);
        REQUIRE(rh == 600);
        const double diff = image_diff_ratio(ref_rgba, step_rgba[3], 4);
        INFO("gallery=" << ref_path.string() << " diff_ratio=" << diff);
        CHECK(diff <= 0.005);
    }

    s.set_host(nullptr);
    s.close();
}

}  // TEST_SUITE("gpu")
