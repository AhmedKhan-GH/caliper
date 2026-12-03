// Host gestures gallery and offscreen GPU replay tests (PR 4, M15).
#include "blueprint_runtime/blueprint_offscreen.h"
#include "blueprint_runtime/blueprint_runtime.h"
#include "live/ui_scene_host.h"
#include "ui_piece/ui_imgui_internal.h"
#include "ui_piece/ui_vm.h"

#include <imgui.h>
#include <imgui_internal.h>
#include <implot.h>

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

class GestureReplaySessionHost final : public caliper_builder::SessionHost {
public:
    GestureReplaySessionHost(BlueprintOffscreen* canvas, caliper_builder::Session* session, std::string workspace)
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

void verify_or_update_png(
    const fs::path& ref_path,
    const std::string& actual_png,
    const std::vector<uint8_t>& actual_rgba,
    bool update_mode) {
    CHECK_MESSAGE(actual_png.size() < 150u * 1024u, ref_path.filename().string() << " size " << actual_png.size() << " >= 150 KB");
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
}

}  // namespace

TEST_SUITE("gpu") {

TEST_CASE("gallery: host_gestures replays path drag, plot brush, and scene lasso with same-frame linked readout") {
    BlueprintOffscreen* c = canvas();
    if (!c) return;

    const char* upd_env = std::getenv(caliper_env::kTestUpdateGallery);
    const bool update_mode = (upd_env != nullptr && std::string(upd_env) == "1");

    const fs::path hg_dir = fs::path(CALIPER_GALLERY_DIR) / "host_gestures";
    const std::string ws = fresh_dir("gallery_host_gestures");
    copy_pieces_dir(hg_dir, ws);

    if (update_mode) {
        blueprint::Blueprint empty_bp;
        for (const char* pname : {"host_gestures_stage", "host_gestures_readout"}) {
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
    auto host = std::make_shared<GestureReplaySessionHost>(c, &s, ws);
    s.set_host(host);

    const std::string bp_toml = read_text_file(hg_dir / "host_gestures.blueprint.toml");
    const json gestures = json::parse(read_text_file(hg_dir / "gestures.json"));
    REQUIRE(invoke_ok(s, "blueprint.new", {{"title", "Host Gestures Showcase"}}).contains("text"));
    REQUIRE(invoke_ok(s, "blueprint.set_text", {{"text", bp_toml}}).contains("diff"));

    const json res = invoke_ok(s, "blueprint.check", {{"width", 960}, {"height", 600}, {"gestures", gestures}});
    INFO("host_gestures_lint=" << res["lint"].dump());
    CHECK(res["ok"] == true);
    CHECK(res["lint"].empty());
    REQUIRE(res["replay"].size() == 10);

    std::vector<std::string> step_png(10);
    std::vector<std::vector<uint8_t>> step_rgba(10);
    for (std::size_t i = 0; i < 10; ++i) {
        step_png[i] = decode_base64(res["replay"][i]["png_base64"].get<std::string>());
        int w = 0, h = 0;
        REQUIRE(decode_png_rgba(step_png[i], &w, &h, &step_rgba[i]));
        CHECK(w == 960);
        CHECK(h == 600);
    }

    // Step 0: baseline idle.
    CHECK(res["replay"][0]["op"] == "wait");
    CHECK(res["replay"][0]["linked_changed"] == true);

    // Step 1: constrained polyline path drag in canvas -> updates path_t and linked readout same-frame.
    CHECK(res["replay"][1]["op"] == "drag");
    CHECK(res["replay"][1]["mutated_links"] == true);
    CHECK(res["replay"][1]["linked_changed"] == true);
    CHECK(contains_str(res["replay"][1]["changed_panels"], "stage"));
    CHECK(contains_str(res["replay"][1]["changed_panels"], "readout"));
    CHECK(image_diff_ratio(step_rgba[0], step_rgba[1], 4) > 0.002);

    // Step 2: plot brush over upper-right cluster -> updates plot_keys and linked readout same-frame.
    CHECK(res["replay"][2]["op"] == "drag");
    CHECK(res["replay"][2]["mutated_links"] == true);
    CHECK(res["replay"][2]["linked_changed"] == true);
    CHECK(contains_str(res["replay"][2]["changed_panels"], "stage"));
    CHECK(contains_str(res["replay"][2]["changed_panels"], "readout"));
    CHECK(image_diff_ratio(step_rgba[1], step_rgba[2], 4) > 0.002);

    // Step 5 (3rd vertex of scene lasso): same-frame polygon selection updates linked readout!
    CHECK(res["replay"][5]["op"] == "move");
    CHECK(res["replay"][5]["mutated_links"] == true);
    CHECK(res["replay"][5]["linked_changed"] == true);
    CHECK(contains_str(res["replay"][5]["changed_panels"], "stage"));
    CHECK(contains_str(res["replay"][5]["changed_panels"], "readout"));

    // Step 9 (6-vertex lasso release): visibly differs from plot_brush state.
    CHECK(res["replay"][9]["op"] == "up");
    CHECK(res["replay"][9]["linked_changed"] == true);
    CHECK(image_diff_ratio(step_rgba[2], step_rgba[9], 4) > 0.002);

    verify_or_update_png(hg_dir / "baseline.png", step_png[0], step_rgba[0], update_mode);
    verify_or_update_png(hg_dir / "path_drag.png", step_png[1], step_rgba[1], update_mode);
    verify_or_update_png(hg_dir / "plot_brush.png", step_png[2], step_rgba[2], update_mode);
    verify_or_update_png(hg_dir / "scene_lasso.png", step_png[9], step_rgba[9], update_mode);

    s.set_host(nullptr);
    s.close();
}

TEST_CASE("gallery: host_gestures Escape cancellation snaps drag back and out-of-bounds drag stays captured") {
    BlueprintOffscreen* c = canvas();
    if (!c) return;

    const fs::path hg_dir = fs::path(CALIPER_GALLERY_DIR) / "host_gestures";
    const std::string ws = fresh_dir("gallery_host_gestures_cancel");
    copy_pieces_dir(hg_dir, ws);

    caliper_builder::SessionOptions opts;
    opts.registry.check_results = true;
    auto opened = caliper_builder::Session::open(ws, opts);
    REQUIRE_MESSAGE(opened.error.ok(), opened.error.message);
    auto& s = *opened.session;
    auto host = std::make_shared<GestureReplaySessionHost>(c, &s, ws);
    s.set_host(host);

    const std::string bp_toml = read_text_file(hg_dir / "host_gestures.blueprint.toml");
    REQUIRE(invoke_ok(s, "blueprint.new", {{"title", "Host Gestures Cancel"}}).contains("text"));
    REQUIRE(invoke_ok(s, "blueprint.set_text", {{"text", bp_toml}}).contains("diff"));

    // 1) Press path handle at t=0.125, drag to right side (t ~ 0.875), press Escape -> snaps straight back to 0.125!
    // 2) Release mouse, then drag far outside panel bounds (to_fx = 0.99, to_fy = 0.02) -> stays captured and clamps to t=1.0!
    const json gestures = json::array({
        {{"op", "wait"}, {"frames", 1}},
        {{"op", "down"}, {"panel", "stage"}, {"fx", 0.082}, {"fy", 0.644}},
        {{"op", "move"}, {"panel", "stage"}, {"fx", 0.252}, {"fy", 0.452}, {"expect_linked_change", true}},
        {{"op", "key"}, {"key", "Escape"}, {"expect_linked_change", true}},
        {{"op", "up"}, {"panel", "stage"}, {"fx", 0.252}, {"fy", 0.452}},
        {{"op", "drag"}, {"panel", "stage"}, {"fx", 0.082}, {"fy", 0.644}, {"fx2", 0.98}, {"fy2", 0.02}, {"frames", 6}, {"expect_linked_change", true}},
    });

    const json res = invoke_ok(s, "blueprint.check", {{"width", 960}, {"height", 600}, {"gestures", gestures}});
    CHECK(res["ok"] == true);
    CHECK(res["lint"].empty());
    REQUIRE(res["replay"].size() == 6);

    // Step 2 moved handle, Step 3 Escape cancelled it back to baseline!
    CHECK(res["replay"][2]["mutated_links"] == true);
    CHECK(res["replay"][2]["linked_changed"] == true);
    CHECK(res["replay"][3]["mutated_links"] == true);
    CHECK(res["replay"][3]["linked_changed"] == true);

    std::vector<uint8_t> rgba0, rgba2, rgba3;
    int w = 0, h = 0;
    REQUIRE(decode_png_rgba(decode_base64(res["replay"][0]["png_base64"].get<std::string>()), &w, &h, &rgba0));
    REQUIRE(decode_png_rgba(decode_base64(res["replay"][2]["png_base64"].get<std::string>()), &w, &h, &rgba2));
    REQUIRE(decode_png_rgba(decode_base64(res["replay"][3]["png_base64"].get<std::string>()), &w, &h, &rgba3));
    CHECK(image_diff_ratio(rgba0, rgba2, 4) > 0.002);

    // Step 5 dragged far out of bounds across the panel and stayed captured to update both stage and readout!
    CHECK(res["replay"][5]["mutated_links"] == true);
    CHECK(res["replay"][5]["linked_changed"] == true);
    CHECK(contains_str(res["replay"][5]["changed_panels"], "stage"));
    CHECK(contains_str(res["replay"][5]["changed_panels"], "readout"));
    std::vector<uint8_t> rgba5;
    REQUIRE(decode_png_rgba(decode_base64(res["replay"][5]["png_base64"].get<std::string>()), &w, &h, &rgba5));
    CHECK(image_diff_ratio(rgba3, rgba5, 4) > 0.002);

    s.set_host(nullptr);
    s.close();
}

}  // TEST_SUITE("gpu")

TEST_CASE("ui_scene_host: abort_viewport clears active staged UiRegionGesture on mid-lasso Luau error") {
    ImGuiContext* imgui = ImGui::CreateContext();
    ImPlotContext* implot = ImPlot::CreateContext();
    ImGuiIO& io = ImGui::GetIO();
    io.IniFilename = nullptr;
    io.LogFilename = nullptr;
    io.DisplaySize = ImVec2(640.0f, 480.0f);
    io.DeltaTime = 1.0f / 60.0f;
    io.ConfigErrorRecoveryEnableAssert = false;
    io.ConfigInputTrickleEventQueue = false;
    unsigned char* font_pixels = nullptr;
    int fw = 0;
    int fh = 0;
    io.Fonts->GetTexDataAsRGBA32(&font_pixels, &fw, &fh);
    io.Fonts->SetTexID(static_cast<ImTextureID>(1));
    io.AddFocusEvent(true);

    caliper_live_views::UiSceneHost scene_host;
    caliper_ui::UiVm vm;
    constexpr const char* kSrc = R"(--!strict
return {
    draw = function(_ctx: UiContext): ()
        if scene.begin("vp", 300, 200, { interactive = true }) then
            local _keys, ls = canvas.lasso("l")
            state.set("lactive", ls.active)
            if state.get("fail") == true then
                error("mid-lasso abort boom")
            end
            scene.finish()
        end
    end,
}
)";
    REQUIRE(vm.load(kSrc));
    nlohmann::json states = {{"fail", false}};
    bool prev_down = false;

    auto step = [&](float mx, float my, bool down) {
        io.AddMousePosEvent(mx, my);
        if (down != prev_down) {
            io.AddMouseButtonEvent(ImGuiMouseButton_Left, down);
            prev_down = down;
        }
        ImGui::NewFrame();
        ImGui::SetNextWindowPos(ImVec2(0.0f, 0.0f), ImGuiCond_Always);
        ImGui::SetNextWindowSize(ImVec2(600.0f, 400.0f), ImGuiCond_Always);
        ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(0.0f, 0.0f));
        ImGui::Begin("##scene_host_abort_test", nullptr, ImGuiWindowFlags_NoDecoration);
        caliper_ui::UiLookColors look;
        std::vector<caliper_ui::UiWidgetRect> widgets;
        caliper_ui::ImGuiUiBackend backend(
            look, ImVec2(0.0f, 0.0f), ImVec2(600.0f, 400.0f), widgets, "test_panel", &scene_host);
        caliper_ui::UiFrameInput input;
        input.panel_id = "test_panel";
        input.width = 600.0f;
        input.height = 400.0f;
        input.states = states;
        caliper_ui::UiFrameResult r = vm.frame(input, backend);
        for (const auto& sw : r.state_writes)
            states[sw.id] = sw.value;
        ImGui::End();
        ImGui::PopStyleVar();
        ImGui::Render();
        return r;
    };

    // Frame 0: idle. Frame 1: start lasso -> active staged gesture exists on UiSceneHost.
    REQUIRE(step(40.0f, 40.0f, false).ok());
    CHECK_FALSE(vm.has_active_gesture_capture());
    REQUIRE(step(40.0f, 40.0f, true).ok());
    REQUIRE(states["lactive"].get<bool>() == true);
    CHECK(vm.has_active_gesture_capture());
    {
        const auto g = scene_host.viewport_region_gesture("test_panel", "vp");
        REQUIRE(g.has_value());
        CHECK(g->active == true);
    }

    // Frame 2: throw mid-lasso before scene.finish() -> abort_viewport() clears active staged gesture
    // and UiVm error unwind cancels active gesture capture!
    states["fail"] = true;
    const auto err_res = step(120.0f, 80.0f, true);
    CHECK_FALSE(err_res.ok());
    CHECK_FALSE(vm.has_active_gesture_capture());
    {
        const auto g = scene_host.viewport_region_gesture("test_panel", "vp");
        CHECK_FALSE(g.has_value());
    }

    // Frame 3: reload clean VM on the same UiSceneHost while left button stays held -> stays inactive.
    states["fail"] = false;
    REQUIRE(vm.load(kSrc));
    REQUIRE(step(160.0f, 120.0f, true).ok());
    CHECK(states["lactive"].get<bool>() == false);
    {
        const auto g = scene_host.viewport_region_gesture("test_panel", "vp");
        CHECK_FALSE(g.has_value());
    }

    scene_host.reset();
    ImPlot::DestroyContext(implot);
    ImGui::DestroyContext(imgui);
}
