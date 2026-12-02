// Host motion (anim) determinism, settle replay, and gallery tests (PR 6, M15).
#include "blueprint_runtime/blueprint_offscreen.h"
#include "blueprint_runtime/blueprint_runtime.h"

#include "blueprint_test_canvas.h"
#include "blueprint_test_workspace.h"
#include "env_gen.h"

#include <caliper_builder/blueprint/format.h>
#include <caliper_builder/programs/pieces.h>
#include <caliper_builder/session/history.h>
#include <caliper_builder/session/piece_commands.h>
#include <caliper_builder/session/session.h>
#include <caliper_builder/session/values.h>

#include <doctest/doctest.h>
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
#include <utility>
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

class MotionSessionHost final : public caliper_builder::SessionHost {
public:
    MotionSessionHost(BlueprintOffscreen* canvas, caliper_builder::Session* session, std::string workspace)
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

void verify_or_update_motion_png(const fs::path& ref_path, const std::string& actual_png, int expect_w, int expect_h,
                                 bool update_mode) {
    CHECK_MESSAGE(actual_png.size() < 150u * 1024u,
                  ref_path.filename().string() << " PNG size " << actual_png.size() << " exceeded 150 KiB");
    if (update_mode) {
        write_binary_file(ref_path, actual_png);
        return;
    }
    REQUIRE_MESSAGE(fs::is_regular_file(ref_path), "missing motion gallery PNG: " << ref_path.string());
    const std::string ref_png = read_text_file(ref_path);
    int rw = 0, rh = 0, aw = 0, ah = 0;
    std::vector<uint8_t> ref_rgba, act_rgba;
    REQUIRE(decode_png_rgba(ref_png, &rw, &rh, &ref_rgba));
    REQUIRE(decode_png_rgba(actual_png, &aw, &ah, &act_rgba));
    CHECK(rw == expect_w);
    CHECK(rh == expect_h);
    CHECK(aw == expect_w);
    CHECK(ah == expect_h);
    const double ratio = image_diff_ratio(ref_rgba, act_rgba, 4);
    CHECK_MESSAGE(ratio <= 0.005, ref_path.filename().string() << " diff ratio " << ratio << " > 0.005");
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

TEST_CASE("motion: gallery showcase replay is byte-for-byte deterministic across two runs and matches references") {
    BlueprintOffscreen* c = canvas();
    if (!c) return;

    const char* upd_env = std::getenv(caliper_env::kTestUpdateGallery);
    const bool update_mode = (upd_env != nullptr && std::string(upd_env) == "1");

    const fs::path motion_dir = fs::path(CALIPER_GALLERY_DIR) / "motion";
    const std::string ws = fresh_dir("gallery_motion");
    copy_pieces_dir(motion_dir, ws);

    if (update_mode) {
        blueprint::Blueprint empty_bp;
        const auto fp = caliper_builder::find_piece(
            caliper_builder::PieceLibrary::builtin(), ws, empty_bp,
            blueprint::PieceFrom::workspace, "motion_tiles", 1);
        if (!fp.error) {
            std::fprintf(stderr, "[GALLERY] piece motion_tiles@1 hash = %s\n", pg::piece_hash(fp.piece).c_str());
        } else {
            std::fprintf(stderr, "[GALLERY] piece motion_tiles@1 error = %s: %s\n",
                         fp.error.code.c_str(), fp.error.message.c_str());
        }
    }

    auto sp = open_test_session(ws);
    auto& s = *sp;
    auto host = std::make_shared<MotionSessionHost>(c, &s, ws);
    s.set_host(host);

    const std::string bp_toml = read_text_file(motion_dir / "motion.blueprint.toml");
    const json gestures = json::parse(read_text_file(motion_dir / "gestures.json"));
    REQUIRE(invoke_ok(s, "blueprint.new", {{"title", "Host Motion Tiles"}}).contains("text"));
    REQUIRE(invoke_ok(s, "blueprint.set_text", {{"text", bp_toml}}).contains("diff"));

    // Run 1 and Run 2 with identical scripted gestures and fixed dt = 1/60.
    const json run1 = invoke_ok(s, "blueprint.check", {{"width", 960}, {"height", 600}, {"gestures", gestures}});
    const json run2 = invoke_ok(s, "blueprint.check", {{"width", 960}, {"height", 600}, {"gestures", gestures}});

    INFO("motion_gallery_lint=" << run1["lint"].dump());
    CHECK(run1["ok"] == true);
    CHECK(run2["ok"] == true);
    CHECK(run1["lint"].empty());
    CHECK(run2["lint"].empty());

    REQUIRE(run1["replay"].size() == 3);
    REQUIRE(run2["replay"].size() == 3);

    // Step 0: click begins transition (unsettled).
    CHECK(run1["replay"][0]["op"] == "click");
    CHECK(run1["replay"][0]["anim_settled"] == false);
    // Step 1: mid-flight wait after 6 frames (unsettled).
    CHECK(run1["replay"][1]["op"] == "wait");
    CHECK(run1["replay"][1]["anim_settled"] == false);
    // Step 2: settle advances at fixed dt until every UI panel settles.
    CHECK(run1["replay"][2]["op"] == "settle");
    CHECK(run1["replay"][2]["anim_settled"] == true);

    // Determinism proof: every frame's PNG bytes across Run 1 and Run 2 are 100% byte-for-byte identical.
    for (std::size_t i = 0; i < 3; ++i) {
        CHECK(run1["replay"][i]["op"] == run2["replay"][i]["op"]);
        CHECK(run1["replay"][i]["anim_settled"] == run2["replay"][i]["anim_settled"]);
        CHECK(run1["replay"][i]["changed_panels"] == run2["replay"][i]["changed_panels"]);
        const std::string png1 = decode_base64(run1["replay"][i]["png_base64"].get<std::string>());
        const std::string png2 = decode_base64(run2["replay"][i]["png_base64"].get<std::string>());
        REQUIRE_FALSE(png1.empty());
        CHECK_MESSAGE(png1 == png2, "Replay step " << i << " PNG bytes differed between Run 1 and Run 2");
    }

    const std::string click_png = decode_base64(run1["replay"][0]["png_base64"].get<std::string>());
    const std::string mid_png = decode_base64(run1["replay"][1]["png_base64"].get<std::string>());
    const std::string settled_png = decode_base64(run1["replay"][2]["png_base64"].get<std::string>());

    verify_or_update_motion_png(motion_dir / "mid_flight.png", mid_png, 960, 600, update_mode);
    verify_or_update_motion_png(motion_dir / "settled.png", settled_png, 960, 600, update_mode);

    // Mid-flight and settled frames must differ visually, and click vs mid-flight must differ visually.
    int cw = 0, ch = 0, mw = 0, mh = 0, sw = 0, sh = 0;
    std::vector<uint8_t> c_rgba, m_rgba, s_rgba;
    REQUIRE(decode_png_rgba(click_png, &cw, &ch, &c_rgba));
    REQUIRE(decode_png_rgba(mid_png, &mw, &mh, &m_rgba));
    REQUIRE(decode_png_rgba(settled_png, &sw, &sh, &s_rgba));
    CHECK(image_diff_ratio(c_rgba, m_rgba, 4) > 0.01);
    CHECK(image_diff_ratio(m_rgba, s_rgba, 4) > 0.01);

    s.set_host(nullptr);
    s.close();
}

TEST_CASE("motion: linked sibling panel animates on click frame and obeys settle frame cap") {
    BlueprintOffscreen* c = canvas();
    if (!c) return;

    const std::string ws = fresh_dir("motion_linked_settle");
    auto sp = open_test_session(ws);
    auto& s = *sp;
    auto host = std::make_shared<MotionSessionHost>(c, &s, ws);
    s.set_host(host);

    const std::string driver_luau = R"luau(
--!strict
return {
    draw = function(_ctx: UiContext): ()
        local raw = state.get("target_pos")
        local active = raw == true
        local aw, ah = ui.avail_size()
        local cw = math.max(120.0, aw)
        local ch = math.max(120.0, ah)
        canvas.begin("drv", cw, ch)
        canvas.rect_filled(0.0, 0.0, cw, ch, theme.deep)
        local lp = canvas.local_pointer()
        if lp.clicked then
            active = not active
            state.set("target_pos", active)
        end
        local col = if active then theme.accent else theme.plate
        canvas.rounded_rect_filled(20.0, 40.0, cw - 40.0, ch - 80.0, 6.0, col)
        canvas.text(28.0, 14.0, if active then "State: Active" else "State: Idle", theme.text, { mono = true })
        canvas.finish()
    end,
}
)luau";

    const std::string follower_luau = R"luau(
--!strict
return {
    draw = function(_ctx: UiContext): ()
        local raw = state.get("target_pos")
        local active = raw == true
        local aw, ah = ui.avail_size()
        local cw = math.max(120.0, aw)
        local ch = math.max(120.0, ah)
        canvas.begin("flw", cw, ch)
        canvas.rect_filled(0.0, 0.0, cw, ch, theme.ground)
        local tx = if active then (cw - 48.0) else 48.0
        local ty = if active then (ch - 56.0) else 64.0
        local px, py = anim.vec2("marker", tx, ty, { duration = 0.5, curve = "out_cubic" })
        canvas.line(48.0, 64.0, cw - 48.0, ch - 56.0, theme.rule, 2.0)
        canvas.circle_filled(px, py, 16.0, theme.accent)
        canvas.text(16.0, 14.0, if anim.settled() then "Settled" else "Moving", theme.text, { mono = true })
        canvas.finish()
    end,
}
)luau";

    blueprint::Piece p_drv = make_inline_ui_piece("motion_driver", driver_luau);
    blueprint::Piece p_flw = make_inline_ui_piece("motion_follower", follower_luau);

    blueprint::Blueprint bp;
    bp.version = blueprint::kFormatVersion;
    bp.instrument.title = "Linked Motion Check";

    blueprint::StateVar sv;
    sv.id = "target_pos";
    sv.type = blueprint::StateType::boolean;
    sv.default_value = false;
    bp.states.push_back(sv);

    blueprint::Panel pd;
    pd.id = "driver";
    pd.primitive = blueprint::Primitive::ui;
    pd.title = "Motion Driver";
    bp.panels.push_back(pd);

    blueprint::Panel pf;
    pf.id = "follower";
    pf.primitive = blueprint::Primitive::ui;
    pf.title = "Motion Follower";
    bp.panels.push_back(pf);

    bp.pieces.push_back(p_drv);
    bp.pieces.push_back(p_flw);

    blueprint::Program prog_d;
    prog_d.id = "driver_ui";
    prog_d.panel = "driver";
    prog_d.piece = blueprint::PieceRef{p_drv.name, p_drv.version, p_drv.hash, blueprint::PieceFrom::inline_piece};
    bp.programs.push_back(prog_d);

    blueprint::Program prog_f;
    prog_f.id = "follower_ui";
    prog_f.panel = "follower";
    prog_f.piece = blueprint::PieceRef{p_flw.name, p_flw.version, p_flw.hash, blueprint::PieceFrom::inline_piece};
    bp.programs.push_back(prog_f);

    blueprint::LayoutNode root;
    root.kind = blueprint::LayoutNode::Kind::split;
    root.split = blueprint::SplitDirection::horizontal;
    root.shares = {40.0, 60.0};
    root.children = {
        blueprint::LayoutNode::of_panel("driver"),
        blueprint::LayoutNode::of_panel("follower"),
    };
    bp.layout = std::move(root);

    const std::string toml = blueprint::to_toml(bp);
    // Duration is 0.5 s (= 30 frames at 1/60):
    //   step 0: click -> follower starts animating on the same frame (linked_changed = true, anim_settled = false)
    //   step 1: settle with frames = 5 -> capped early, still moving (anim_settled = false)
    //   step 2: settle with frames = 60 -> completes settling (anim_settled = true)
    //   step 3: settle again -> already settled (anim_settled = true, PNG identical to step 2)
    const json gestures = json::array({
        {{"op", "click"}, {"panel", "driver"}, {"fx", 0.5}, {"fy", 0.5}, {"dt", 1.0 / 60.0}, {"expect_linked_change", true}},
        {{"op", "settle"}, {"frames", 5}, {"dt", 1.0 / 60.0}},
        {{"op", "settle"}, {"frames", 60}, {"dt", 1.0 / 60.0}},
        {{"op", "settle"}, {"frames", 60}, {"dt", 1.0 / 60.0}},
    });

    const json r1 = invoke_ok(s, "blueprint.check", {{"text", toml}, {"width", 760}, {"height", 420}, {"gestures", gestures}});
    const json r2 = invoke_ok(s, "blueprint.check", {{"text", toml}, {"width", 760}, {"height", 420}, {"gestures", gestures}});

    INFO("linked_motion_lint=" << r1["lint"].dump());
    CHECK(r1["ok"] == true);
    CHECK(r1["lint"].empty());
    REQUIRE(r1["replay"].size() == 4);
    CHECK(r1["replay"][0]["mutated_links"] == true);
    CHECK(r1["replay"][0]["linked_changed"] == true);
    CHECK(r1["replay"][0]["anim_settled"] == false);
    CHECK(r1["replay"][1]["anim_settled"] == false);
    CHECK(r1["replay"][2]["anim_settled"] == true);
    CHECK(r1["replay"][3]["anim_settled"] == true);

    // Once settled, another settle step produces zero pixel delta.
    CHECK(r1["replay"][2]["png_base64"] == r1["replay"][3]["png_base64"]);
    CHECK(r1["replay"][3]["changed_panels"].empty());

    // Exact byte-for-byte determinism across both runs.
    for (std::size_t i = 0; i < 4; ++i) {
        CHECK(decode_base64(r1["replay"][i]["png_base64"].get<std::string>()) ==
              decode_base64(r2["replay"][i]["png_base64"].get<std::string>()));
    }

    s.set_host(nullptr);
    s.close();
}

TEST_CASE("motion: settle steps at least one frame when ui.button after anim.value mutates state") {
    BlueprintOffscreen* c = canvas();
    if (!c) return;

    const std::string ws = fresh_dir("motion_post_button_settle");
    auto sp = open_test_session(ws);
    auto& s = *sp;
    auto host = std::make_shared<MotionSessionHost>(c, &s, ws);
    s.set_host(host);

    const std::string stage_luau = R"luau(
--!strict
return {
    draw = function(_ctx: UiContext): ()
        local active = state.get("post_btn") == true
        local target = if active then 1.0 else 0.0
        local progress = anim.value("bar", target, { duration = 0.25, curve = "linear" })

        local aw, ah = ui.avail_size()
        local cw = math.max(120.0, aw)
        local btn_h = 64.0
        local ch = math.max(120.0, ah - btn_h - 16.0)

        canvas.begin("post_btn_canvas", cw, ch)
        local lp = canvas.local_pointer()
        canvas.rect_filled(0.0, 0.0, cw, ch, theme.ground)
        canvas.rect(0.0, 0.0, cw, ch, if lp.hovered then theme.accent else theme.rule, 1.0)
        local fill_w = math.max(8.0, (cw - 32.0) * progress)
        canvas.rounded_rect_filled(16.0, 32.0, fill_w, ch - 64.0, 6.0, theme.accent)
        canvas.text(16.0, 10.0, string.format("progress=%.2f", progress), theme.text, { mono = true })
        canvas.finish()

        if ui.button(if active then "Reset Bar" else "Fill Bar", cw, btn_h) then
            state.set("post_btn", not active)
        end
    end,
}
)luau";

    blueprint::Piece p_stage = make_inline_ui_piece("motion_post_button", stage_luau);

    blueprint::Blueprint bp;
    bp.version = blueprint::kFormatVersion;
    bp.instrument.title = "Post-Button Motion Settle";

    blueprint::StateVar sv;
    sv.id = "post_btn";
    sv.type = blueprint::StateType::boolean;
    sv.default_value = false;
    bp.states.push_back(sv);

    blueprint::Panel ps;
    ps.id = "stage";
    ps.primitive = blueprint::Primitive::ui;
    ps.title = "Motion Stage";
    bp.panels.push_back(ps);

    bp.pieces.push_back(p_stage);

    blueprint::Program prog;
    prog.id = "stage_ui";
    prog.panel = "stage";
    prog.piece = blueprint::PieceRef{p_stage.name, p_stage.version, p_stage.hash, blueprint::PieceFrom::inline_piece};
    bp.programs.push_back(prog);

    bp.layout = blueprint::LayoutNode::of_panel("stage");

    const std::string toml = blueprint::to_toml(bp);
    // Duration is 0.25 s (= 15 frames at 1/60):
    //   step 0: click button below anim.value -> state mutates AFTER anim.value, so click ends anim_settled = true
    //   step 1: settle (frames = 3) -> frame 0 observes new target -> mid-flight (anim_settled = false)
    //   step 2: settle (frames = 60) -> finishes settling at target = 1.0 (anim_settled = true)
    //   step 3: click button again -> state mutates back to false AFTER anim.value (anim_settled = true)
    //   step 4: single settle (frames = 60) -> frame 0 observes target = 0.0 and settles to completion (anim_settled = true)
    const json gestures = json::array({
        {{"op", "click"}, {"panel", "stage"}, {"fx", 0.5}, {"fy", 0.88}, {"dt", 1.0 / 60.0}},
        {{"op", "settle"}, {"frames", 3}, {"dt", 1.0 / 60.0}},
        {{"op", "settle"}, {"frames", 60}, {"dt", 1.0 / 60.0}},
        {{"op", "click"}, {"panel", "stage"}, {"fx", 0.5}, {"fy", 0.88}, {"dt", 1.0 / 60.0}},
        {{"op", "settle"}, {"frames", 60}, {"dt", 1.0 / 60.0}},
    });

    const json r1 = invoke_ok(s, "blueprint.check", {{"text", toml}, {"width", 640}, {"height", 400}, {"gestures", gestures}});
    const json r2 = invoke_ok(s, "blueprint.check", {{"text", toml}, {"width", 640}, {"height", 400}, {"gestures", gestures}});

    INFO("post_button_lint=" << r1["lint"].dump());
    CHECK(r1["ok"] == true);
    CHECK(r1["lint"].empty());
    REQUIRE(r1["replay"].size() == 5);

    CHECK(r1["replay"][0]["mutated_links"] == true);
    CHECK(r1["replay"][0]["anim_settled"] == true);
    CHECK(r1["replay"][1]["anim_settled"] == false);
    CHECK_FALSE(r1["replay"][1]["changed_panels"].empty());
    CHECK(r1["replay"][2]["anim_settled"] == true);
    CHECK_FALSE(r1["replay"][2]["changed_panels"].empty());
    CHECK(r1["replay"][3]["mutated_links"] == true);
    CHECK(r1["replay"][3]["anim_settled"] == true);
    CHECK(r1["replay"][4]["anim_settled"] == true);
    CHECK_FALSE(r1["replay"][4]["changed_panels"].empty());

    int w = 0, h = 0;
    std::vector<uint8_t> rgba0, rgba1, rgba2, rgba3, rgba4;
    REQUIRE(decode_png_rgba(decode_base64(r1["replay"][0]["png_base64"].get<std::string>()), &w, &h, &rgba0));
    REQUIRE(decode_png_rgba(decode_base64(r1["replay"][1]["png_base64"].get<std::string>()), &w, &h, &rgba1));
    REQUIRE(decode_png_rgba(decode_base64(r1["replay"][2]["png_base64"].get<std::string>()), &w, &h, &rgba2));
    REQUIRE(decode_png_rgba(decode_base64(r1["replay"][3]["png_base64"].get<std::string>()), &w, &h, &rgba3));
    REQUIRE(decode_png_rgba(decode_base64(r1["replay"][4]["png_base64"].get<std::string>()), &w, &h, &rgba4));
    CHECK(image_diff_ratio(rgba0, rgba1, 4) > 0.02);
    CHECK(image_diff_ratio(rgba1, rgba2, 4) > 0.05);
    CHECK(image_diff_ratio(rgba3, rgba4, 4) > 0.05);

    for (std::size_t i = 0; i < 5; ++i) {
        CHECK(decode_base64(r1["replay"][i]["png_base64"].get<std::string>()) ==
              decode_base64(r2["replay"][i]["png_base64"].get<std::string>()));
    }

    s.set_host(nullptr);
    s.close();
}

}  // TEST_SUITE("gpu")
