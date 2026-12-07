// caliper-blueprint-shot as a process: a workspace with a Parquet file and a
// safetensors file, the dashboard of dashboard.blueprint.toml built through
// commands and saved as an instrument, then drawn by the harness into a PNG.
#include <stb_image.h>

#include "blueprint_runtime/blueprint_prepare.h"
#include "ui/sternbild_theme.h"

#include "blueprint_test_canvas.h"
#include "blueprint_test_workspace.h"

#include <caliper_builder/acp/subprocess.h>
#include <caliper_builder/programs/pieces.h>
#include <caliper_builder/session/piece_commands.h>

#include <doctest/doctest.h>

#include <cstdlib>
#include <filesystem>
#include <fstream>

using namespace caliper_host;
using namespace blueprint_test;
using nlohmann::json;

namespace {

caliper_builder::acp::RunResult run_shot(const std::vector<std::string>& args) {
    caliper_builder::acp::SpawnOptions o;
    o.argv = {CALIPER_BLUEPRINT_SHOT_EXE};
    o.argv.insert(o.argv.end(), args.begin(), args.end());
    caliper_builder::acp::RunLimits lim;
    lim.timeout_ms = 120000;
    return caliper_builder::acp::run_process(o, lim);
}

Image load(const std::string& path) {
    Image img;
    int ch = 0;
    unsigned char* px = stbi_load(path.c_str(), &img.w, &img.h, &ch, 4);
    REQUIRE_MESSAGE(px, path);
    img.px.assign(px, px + (size_t)img.w * img.h * 4);
    stbi_image_free(px);
    return img;
}

void write_text_file(const fs::path& path, const std::string& content) {
    fs::create_directories(path.parent_path());
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    REQUIRE_MESSAGE(out.good(), path.string());
    out << content;
}

std::string find_caliper_exe() {
    std::error_code ec;
    if (const char* env = std::getenv("CALIPER_TEST_CALIPER_EXE"); env && *env) {
        if (fs::is_regular_file(env, ec)) return env;
    }
    fs::path dir = fs::path(CALIPER_BLUEPRINT_SHOT_EXE).parent_path();
    const char* exe_name =
#ifdef _WIN32
        "caliper.exe";
#else
        "caliper";
#endif
    for (int depth = 0; depth < 6 && !dir.empty(); ++depth) {
        const fs::path candidate = dir / exe_name;
        if (fs::is_regular_file(candidate, ec)) return candidate.string();
        dir = dir.parent_path();
    }
    return {};
}

caliper_builder::acp::RunResult run_caliper_shot(const std::string& caliper_exe, const std::vector<std::string>& args,
                                                 const std::string& data_dir) {
    caliper_builder::acp::SpawnOptions o;
    o.argv = {caliper_exe};
    o.argv.insert(o.argv.end(), args.begin(), args.end());
    o.env_remove = {"CALIPER_WORKSPACE"};
    o.env = {{"CALIPER_DATA_DIR", data_dir}, {"CALIPER_AGENT_OFFLINE", "1"}};
    caliper_builder::acp::RunLimits lim;
    lim.timeout_ms = 120000;
    return caliper_builder::acp::run_process(o, lim);
}

}  // namespace

TEST_CASE("caliper-blueprint-shot: the command line's refusals") {
    auto r = run_shot({});
    CHECK(r.status.exited);
    CHECK(r.status.code == 2);
    CHECK(r.err.find("give either --instrument") != std::string::npos);
    r = run_shot({"--instrument", "x"});
    CHECK(r.status.code == 2);
    r = run_shot({"--blueprint", "x.toml", "--size", "10x10"});
    CHECK(r.status.code == 2);
    const std::string root = fresh_dir("shot-refusals");
    r = run_shot({"--workspace", root, "--instrument", "missing", "--out", root + "/x.png"});
    CHECK(r.status.code == 1);
    CHECK(r.err.find("no instrument missing") != std::string::npos);
    r = run_shot({"--blueprint", root + "/none.blueprint.toml", "--out", root + "/nowhere/x.png"});
    CHECK(r.status.code == 1);
}

TEST_SUITE("gpu") {

TEST_CASE("caliper-blueprint-shot: the dashboard over Parquet and safetensors, built through commands, saved and drawn") {
    if (!canvas()) return;
    const std::string root = fresh_dir("shot-dashboard");
    const std::string ws = root + "/workspace";
    {
        auto s = dashboard_workspace(ws, root);
        CHECK(s->open_blueprint()->blueprint == dashboard_fixture());
        ok(*s, "instrument.save", {{"id", "run42-dashboard"}});
        s->close();
    }
    const std::string out = root + "/dashboard.png";
    const auto r = run_shot({"--workspace", ws, "--instrument", "run42-dashboard", "--size", "960x600", "--out", out});
    INFO(r.err);
    REQUIRE(r.status.success());
    CHECK(r.out.find("Run 42 at 960x600") != std::string::npos);
    const Image img = load(out);
    CHECK(img.w == 960);
    CHECK(img.h == 600);
    // The heatmap in magma, both lines in their key colours, and the table's
    // text.
    const uint32_t* lut = blueprint_colormap_lut(kCmapMagma);
    CHECK(img.count(near(lut[255], 1)).n > 50);
    CHECK(img.count(near(blueprint_palette_color(0), 30)).n > 100);
    CHECK(img.count(near(blueprint_palette_color(1), 30)).n > 100);
    CHECK(img.count(bright, 0, 400, 960, 600).n > 200);
    // The workspace is read, not changed: no command ran.
    CHECK(read_text(ws + "/journal/commands.jsonl").find("panel.render") == std::string::npos);

    // A blueprint file with no workspace draws each panel's state.
    const std::string bare = root + "/bare.png";
    const auto b = run_shot({"--blueprint", std::string(CALIPER_BLUEPRINT_FIXTURES) + "/dashboard.blueprint.toml", "--size", "640x400",
                             "--out", bare});
    INFO(b.err);
    REQUIRE(b.status.success());
    CHECK(b.out.find("No data source") != std::string::npos);
    const Image empty = load(bare);
    CHECK(empty.count(near(lut[255], 1)).n == 0);
}

TEST_CASE("caliper-blueprint-shot and caliper shot render workspace UI pieces without piece.bad_path") {
    if (!canvas()) return;
    const std::string root = fresh_dir("shot-workspace-ui-piece");
    const fs::path ws = fs::path(root) / "workspace";
    fs::create_directories(ws);

    constexpr const char* kPieceToml =
        "name = \"shot_badge\"\n"
        "version = 1\n"
        "description = \"Workspace UI piece regression fixture.\"\n"
        "\n"
        "[ui]\n"
        "frame_ms = 4.0\n";
    constexpr const char* kPieceLuau =
        "--!strict\n"
        "local function draw(_ctx: UiContext): ()\n"
        "    ui.text(\"Workspace UI piece rendered\")\n"
        "    local r = canvas.reserve(\"badge\", 240, 120)\n"
        "    canvas.rect_filled(r.x, r.y, 240, 120, theme.rgba(40, 200, 120, 255))\n"
        "end\n"
        "return { draw = draw }\n";

    write_text_file(ws / "pieces" / "shot_badge" / "1" / "piece.toml", kPieceToml);
    write_text_file(ws / "pieces" / "shot_badge" / "1" / "ui.luau", kPieceLuau);

    const caliper_builder::FoundPiece found = caliper_builder::find_piece(
        caliper_builder::PieceLibrary::builtin(), ws.string(), caliper_builder::blueprint::Blueprint{},
        caliper_builder::blueprint::PieceFrom::workspace, "shot_badge", 1);
    REQUIRE_MESSAGE(found.error.ok(), found.error.code << ": " << found.error.message);
    const std::string hash = caliper_builder::programs::piece_hash(found.piece);

    const std::string bp_toml =
        "caliper_blueprint = 4\n"
        "\n"
        "[instrument]\n"
        "title = \"Workspace UI Shot\"\n"
        "\n"
        "[[panel]]\n"
        "id = \"badge\"\n"
        "primitive = \"ui\"\n"
        "title = \"Workspace Badge\"\n"
        "\n"
        "[[program]]\n"
        "id = \"badge_ui\"\n"
        "title = \"Workspace Badge\"\n"
        "piece = { name = \"shot_badge\", version = 1, from = \"workspace\", hash = \"" +
        hash +
        "\" }\n"
        "panel = \"badge\"\n"
        "\n"
        "[layout]\n"
        "panel = \"badge\"\n";

    {
        auto opened = caliper_builder::Session::open(ws.string());
        REQUIRE_MESSAGE(opened.error.ok(), opened.error.message);
        auto& s = *opened.session;
        ok(s, "blueprint.new");
        ok(s, "blueprint.set_text", {{"text", bp_toml}});
        ok(s, "instrument.save", {{"id", "ws-ui-shot"}});
        s.close();
    }

    // External blueprint-based instrument with sibling pieces/ directory (like tests/fixtures/mnist_dashboard).
    const fs::path ext_root = fs::path(root) / "ext_instruments";
    const fs::path ext_dir = ext_root / "ext_ui_shot";
    write_text_file(ext_dir / "ext_ui_shot.caliper.toml",
                    "[instrument]\n"
                    "id = \"local.ext-ui-shot\"\n"
                    "name = \"External UI Shot\"\n"
                    "version = \"0.1.0\"\n"
                    "kind = \"blueprint\"\n"
                    "summary = \"Workspace UI piece shot regression fixture.\"\n"
                    "blueprint = \"ext_ui_shot.blueprint.toml\"\n");
    write_text_file(ext_dir / "ext_ui_shot.blueprint.toml", bp_toml);
    write_text_file(ext_dir / "pieces" / "shot_badge" / "1" / "piece.toml", kPieceToml);
    write_text_file(ext_dir / "pieces" / "shot_badge" / "1" / "ui.luau", kPieceLuau);

    const ImU32 badge_col = IM_COL32(40, 200, 120, 255);
    const auto check_ui_png = [&](const std::string& png_path) {
        const Image img = load(png_path);
        CHECK(img.w == 640);
        CHECK(img.h == 400);
        // No UI error card (piece.bad_path / status_error bar or border).
        CHECK(img.count(near(sternbild::col::status_error, 4)).n == 0);
        // The Luau UI piece drew its 240x120 green canvas badge and text.
        CHECK(img.count(near(badge_col, 4)).n > 5000);
        CHECK(img.count(bright).n > 100);
    };

    // 1. caliper-blueprint-shot over a workspace instrument.
    const std::string bp_ws_png = root + "/blueprint-shot-ws.png";
    const auto bp_ws =
        run_shot({"--workspace", ws.string(), "--instrument", "ws-ui-shot", "--size", "640x400", "--out", bp_ws_png});
    INFO(bp_ws.err);
    REQUIRE(bp_ws.status.success());
    check_ui_png(bp_ws_png);

    // 2. caliper-blueprint-shot over a standalone blueprint file with sibling pieces/.
    const std::string bp_ext_png = root + "/blueprint-shot-ext.png";
    const auto bp_ext = run_shot(
        {"--blueprint", (ext_dir / "ext_ui_shot.blueprint.toml").string(), "--size", "640x400", "--out", bp_ext_png});
    INFO(bp_ext.err);
    REQUIRE(bp_ext.status.success());
    check_ui_png(bp_ext_png);

    // 3. caliper shot over both a workspace instrument and an external blueprint instrument.
    const std::string caliper_exe = find_caliper_exe();
    if (caliper_exe.empty()) {
        MESSAGE("caliper executable not found beside build tree; skipping caliper shot checks");
        return;
    }

    const std::string cli_ws_png = root + "/caliper-shot-ws.png";
    const fs::path cli_ws_data = fs::path(root) / "caliper-data-ws";
    fs::create_directories(cli_ws_data);
    const auto cli_ws = run_caliper_shot(
        caliper_exe,
        {"shot", "--workspace", ws.string(), "--launch", "ws-ui-shot", "--size", "640x400", "--frames", "10", "--out",
         cli_ws_png},
        cli_ws_data.string());
    INFO(cli_ws.out << "\n" << cli_ws.err);
    REQUIRE(cli_ws.status.success());
    check_ui_png(cli_ws_png);

    const std::string cli_ext_png = root + "/caliper-shot-ext.png";
    const fs::path cli_ext_data = fs::path(root) / "caliper-data-ext";
    fs::create_directories(cli_ext_data);
    const auto cli_ext = run_caliper_shot(
        caliper_exe,
        {"shot", "--instruments", ext_root.string(), "--launch", "local.ext-ui-shot", "--size", "640x400", "--frames",
         "10", "--out", cli_ext_png},
        cli_ext_data.string());
    INFO(cli_ext.out << "\n" << cli_ext.err);
    REQUIRE(cli_ext.status.success());
    check_ui_png(cli_ext_png);
}

TEST_CASE("caliper-blueprint-shot renders signal_gain_explorer, mnist_dashboard fixtures and mnist class_separation demo cleanly") {
    if (!canvas()) return;
    const std::string root = fresh_dir("shot-ui-piece-blueprints");

    const std::string fixture_bp =
        std::string(CALIPER_TEST_FIXTURES) + "/signal_gain_explorer/signal_gain_explorer.blueprint.toml";
    const std::string fixture_png = root + "/signal-gain-explorer.png";
    const auto fix_res = run_shot({"--blueprint", fixture_bp, "--size", "960x600", "--out", fixture_png});
    INFO(fix_res.err);
    REQUIRE(fix_res.status.success());
    const Image fix_img = load(fixture_png);
    CHECK(fix_img.w == 960);
    CHECK(fix_img.h == 600);
    CHECK(fix_img.count(near(sternbild::col::status_error, 4)).n == 0);
    CHECK(fix_img.count(bright).n > 200);

    const std::string dashboard_bp =
        std::string(CALIPER_TEST_FIXTURES) + "/mnist_dashboard/mnist_dashboard.blueprint.toml";
    const std::string dashboard_png = root + "/mnist-dashboard.png";
    const auto dash_res = run_shot({"--blueprint", dashboard_bp, "--size", "1280x800", "--out", dashboard_png});
    INFO(dash_res.err);
    REQUIRE(dash_res.status.success());
    const Image dash_img = load(dashboard_png);
    CHECK(dash_img.w == 1280);
    CHECK(dash_img.h == 800);
    CHECK(dash_img.count(near(sternbild::col::status_error, 4)).n == 0);
    CHECK(dash_img.count(bright).n > 200);

    // Copy the examples/mnist workspace assets into a temp directory so Session::open
    // does not write workspace.duckdb or journal/ into the repository tree.
    const fs::path mnist_src = fs::path(CALIPER_EXAMPLES_DIR) / "mnist";
    const fs::path mnist_ws = fs::path(root) / "mnist-demo";
    REQUIRE(fs::is_regular_file(mnist_src / "demo.toml"));
    REQUIRE(fs::is_regular_file(mnist_src / "mnist.py"));
    fs::create_directories(mnist_ws);
    fs::copy_file(mnist_src / "demo.toml", mnist_ws / "demo.toml", fs::copy_options::overwrite_existing);
    fs::copy_file(mnist_src / "mnist.py", mnist_ws / "mnist.py", fs::copy_options::overwrite_existing);
    fs::copy(mnist_src / "instruments", mnist_ws / "instruments", fs::copy_options::recursive);
    fs::copy(mnist_src / "pieces", mnist_ws / "pieces", fs::copy_options::recursive);

    const std::string class_separation_png = root + "/mnist-class-separation.png";
    const auto gt_res =
        run_shot({"--workspace", mnist_ws.string(), "--instrument", "class_separation", "--size", "1280x800", "--out", class_separation_png});
    INFO(gt_res.err);
    REQUIRE(gt_res.status.success());
    CHECK(gt_res.out.find("1280x800") != std::string::npos);
    const Image gt_img = load(class_separation_png);
    CHECK(gt_img.w == 1280);
    CHECK(gt_img.h == 800);
    CHECK(gt_img.count(near(sternbild::col::status_error, 4)).n == 0);
    CHECK(gt_img.count(bright).n > 200);
}

#if defined(__APPLE__)
TEST_CASE("caliper-blueprint-shot renders UI piece GPU scene.begin + scene.points + overlay") {
    if (!canvas()) return;
    const std::string root = fresh_dir("shot-ui-scene-view");
    const fs::path ws = fs::path(root) / "workspace";
    fs::create_directories(ws);

    constexpr const char* kPieceToml =
        "name = \"shot_gpu_scene\"\n"
        "version = 1\n"
        "description = \"UI piece with GPU scene.begin viewport.\"\n"
        "\n"
        "[ui]\n"
        "frame_ms = 4.0\n";
    constexpr const char* kPieceLuau =
        "--!strict\n"
        "local function draw(_ctx: UiContext): ()\n"
        "    if scene.begin(\"vp\", 320, 320, { center_x = 0.0, center_y = 0.0, half_height = 1.0, y_down = false, interactive = false }) then\n"
        "        scene.points(\"dots\", {\n"
        "            xs = { 0.0 },\n"
        "            ys = { 0.0 },\n"
        "            color = theme.rgba(240, 30, 30, 255),\n"
        "            size = 44.0,\n"
        "        })\n"
        "        local px, py = scene.world_to_pixels(0.5, 0.5)\n"
        "        scene.draw_circle_filled(px, py, 16.0, theme.rgba(30, 230, 70, 255))\n"
        "        scene.finish()\n"
        "    end\n"
        "end\n"
        "return { draw = draw }\n";

    write_text_file(ws / "pieces" / "shot_gpu_scene" / "1" / "piece.toml", kPieceToml);
    write_text_file(ws / "pieces" / "shot_gpu_scene" / "1" / "ui.luau", kPieceLuau);

    const caliper_builder::FoundPiece found = caliper_builder::find_piece(
        caliper_builder::PieceLibrary::builtin(), ws.string(), caliper_builder::blueprint::Blueprint{},
        caliper_builder::blueprint::PieceFrom::workspace, "shot_gpu_scene", 1);
    REQUIRE_MESSAGE(found.error.ok(), found.error.code << ": " << found.error.message);
    const std::string hash = caliper_builder::programs::piece_hash(found.piece);

    const std::string bp_toml =
        "caliper_blueprint = 4\n"
        "\n"
        "[instrument]\n"
        "title = \"UI Scene Shot\"\n"
        "\n"
        "[[panel]]\n"
        "id = \"main\"\n"
        "primitive = \"ui\"\n"
        "title = \"GPU View\"\n"
        "\n"
        "[[program]]\n"
        "id = \"gpu_ui\"\n"
        "title = \"GPU View\"\n"
        "piece = { name = \"shot_gpu_scene\", version = 1, from = \"workspace\", hash = \"" +
        hash +
        "\" }\n"
        "panel = \"main\"\n"
        "\n"
        "[layout]\n"
        "panel = \"main\"\n";

    const fs::path bp_file = ws / "ui_scene.blueprint.toml";
    write_text_file(bp_file, bp_toml);

    const std::string out_png = root + "/ui-scene.png";
    const auto r = run_shot({"--blueprint", bp_file.string(), "--size", "480x420", "--frames", "2", "--out", out_png});
    INFO(r.err);
    REQUIRE(r.status.success());

    const Image img = load(out_png);
    CHECK(img.w == 480);
    CHECK(img.h == 420);
    CHECK(img.count(near(sternbild::col::status_error, 4)).n == 0);
    const auto red = img.count([](uint32_t rgb) {
        const int r = int(rgb & 0xff), g = int((rgb >> 8) & 0xff), b = int((rgb >> 16) & 0xff);
        return r > 180 && g < 80 && b < 80;
    });
    const auto green = img.count([](uint32_t rgb) {
        const int r = int(rgb & 0xff), g = int((rgb >> 8) & 0xff), b = int((rgb >> 16) & 0xff);
        return g > 170 && r < 90 && b < 110;
    });
    CHECK(red.n > 300);
    CHECK(green.n > 300);
}
#endif

}  // TEST_SUITE("gpu")
