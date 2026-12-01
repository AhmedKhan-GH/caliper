// Unit and headless UI tests for built-in demo discovery, workspace
// materialization, and start-screen missing-feature offer / launch flow.
#include <doctest/doctest.h>

#include "app_paths.h"
#include "demo_workspace.h"
#include "pages/landing_screen.h"
#include "ui/sternbild_fonts.h"
#include "ui/sternbild_theme.h"

#include <imgui.h>
#include <imgui_internal.h>

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <functional>
#include <sstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using caliper_host::BuiltInDemo;
using caliper_host::discover_builtin_demos;
using caliper_host::is_valid_demo_id;
using caliper_host::materialize_demo_workspace;

namespace {

fs::path fresh_temp_dir(const std::string& name) {
    const fs::path base = fs::temp_directory_path() / "caliper_demo_workspace_tests" / name;
    std::error_code ec;
    fs::remove_all(base, ec);
    fs::create_directories(base);
    return base;
}

void write_text_file(const fs::path& path, const std::string& text) {
    fs::create_directories(path.parent_path());
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    REQUIRE(out.good());
    out << text;
    out.close();
    REQUIRE(out.good());
}

std::string read_text_file(const fs::path& path) {
    std::ifstream in(path, std::ios::binary);
    REQUIRE(in.good());
    std::ostringstream ss;
    ss << in.rdbuf();
    return ss.str();
}

void require_regular_non_symlink(const fs::path& path) {
    std::error_code ec;
    const fs::file_status st = fs::symlink_status(path, ec);
    REQUIRE_FALSE(ec);
    CHECK_FALSE(fs::is_symlink(st));
    CHECK(fs::is_regular_file(st));
}

struct HeadlessLandingUi {
    ImGuiContext* ctx = nullptr;
    static constexpr float kWidth = 1440.0f;
    static constexpr float kHeight = 900.0f;

    HeadlessLandingUi() {
        ctx = ImGui::CreateContext();
        ImGuiIO& io = ImGui::GetIO();
        io.IniFilename = nullptr;
        io.LogFilename = nullptr;
        io.ConfigFlags |= ImGuiConfigFlags_DockingEnable;
        io.BackendFlags |= ImGuiBackendFlags_RendererHasTextures;
        io.DisplaySize = ImVec2(kWidth, kHeight);
        io.DeltaTime = 1.0f / 60.0f;
        sternbild::FontPaths fonts = sternbild::default_font_paths();
        fonts.display_font.clear();
        sternbild::load_fonts(fonts);
        sternbild::apply_style();
    }

    ~HeadlessLandingUi() {
        ImGui::DestroyContext(ctx);
    }

    void frame(const std::function<void()>& draw_fn) {
        ImGui::NewFrame();
        draw_fn();
        ImGui::Render();
        for (ImTextureData* tex : ImGui::GetPlatformIO().Textures) {
            if (tex->Status == ImTextureStatus_WantCreate ||
                tex->Status == ImTextureStatus_WantUpdates) {
                tex->SetTexID(static_cast<ImTextureID>(1));
                tex->SetStatus(ImTextureStatus_OK);
            } else if (tex->Status == ImTextureStatus_WantDestroy) {
                tex->SetTexID(ImTextureID_Invalid);
                tex->SetStatus(ImTextureStatus_Destroyed);
            }
        }
    }

    void click_center(const float rect[4], const std::function<void()>& draw_fn) {
        ImGuiIO& io = ImGui::GetIO();
        const float cx = rect[0] + rect[2] * 0.5f;
        const float cy = rect[1] + rect[3] * 0.5f;
        io.AddMousePosEvent(cx, cy);
        frame(draw_fn);
        io.AddMouseButtonEvent(0, true);
        frame(draw_fn);
        io.AddMouseButtonEvent(0, false);
        frame(draw_fn);
    }

    void double_click_center(const float rect[4], const std::function<void()>& draw_fn) {
        ImGuiIO& io = ImGui::GetIO();
        const float cx = rect[0] + rect[2] * 0.5f;
        const float cy = rect[1] + rect[3] * 0.5f;
        io.AddMousePosEvent(cx, cy);
        frame(draw_fn);
        io.AddMouseButtonEvent(0, true);
        frame(draw_fn);
        io.AddMouseButtonEvent(0, false);
        frame(draw_fn);
        io.AddMouseButtonEvent(0, true);
        frame(draw_fn);
        io.AddMouseButtonEvent(0, false);
        frame(draw_fn);
    }
};

BuiltInDemo make_sample_demo() {
    BuiltInDemo d;
    d.id = "mnist";
    d.title = "MNIST";
    d.summary = "Handwritten digit training and live inspection on the published PyTorch MNIST network.";
    d.default_instrument = "grand_tour";
    d.python_features = {"examples"};
    d.run_script = "mnist.py";
    d.run_args = {"--mode", "app", "--steps", "400"};
    d.part_names = {"Grand Tour"};
    return d;
}

}  // namespace

TEST_CASE("demo workspace: is_valid_demo_id accepts safe ids and rejects unsafe ones") {
    CHECK(is_valid_demo_id("mnist"));
    CHECK(is_valid_demo_id("grand_tour-2"));
    CHECK_FALSE(is_valid_demo_id(""));
    CHECK_FALSE(is_valid_demo_id("MNIST"));
    CHECK_FALSE(is_valid_demo_id("../escape"));
    CHECK_FALSE(is_valid_demo_id("a/b"));
    CHECK_FALSE(is_valid_demo_id("with space"));
}

TEST_CASE("demo workspace: discover_builtin_demos reads repo examples/mnist") {
    const fs::path repo_examples = fs::path(CALIPER_TEST_SOURCE_ROOT) / "examples";
    const std::vector<BuiltInDemo> demos = discover_builtin_demos(repo_examples.string());

    auto it = std::find_if(demos.begin(), demos.end(), [](const BuiltInDemo& d) {
        return d.id == "mnist";
    });
    REQUIRE(it != demos.end());
    CHECK(it->id == "mnist");
    CHECK(it->title == "MNIST");
    CHECK_FALSE(it->summary.empty());
    CHECK(it->python_features == std::vector<std::string>{"examples"});
    CHECK(it->default_instrument == "grand_tour");
    REQUIRE_FALSE(it->part_names.empty());
    CHECK(it->part_names.front() == "Grand Tour");
    CHECK(std::find(it->part_names.begin(), it->part_names.end(), "Grand Tour") != it->part_names.end());
    CHECK(it->run_script == "mnist.py");
    CHECK_FALSE(it->run_args.empty());

    // Walking up from the test binary inside the build directory finds <repo>/examples.
    const std::string discovered_root = caliper::shipped_examples_dir();
    REQUIRE_FALSE(discovered_root.empty());
    std::error_code ec;
    CHECK(fs::equivalent(fs::path(discovered_root), repo_examples, ec));
    CHECK_FALSE(ec);
}

TEST_CASE("demo workspace: discover_builtin_demos orders default instrument first and skips invalid manifests") {
    const fs::path root = fresh_temp_dir("discover_synthetic");
    write_text_file(root / "alpha" / "demo.toml",
                    "caliper_demo = 1\n"
                    "id = \"alpha\"\n"
                    "title = \"Alpha\"\n"
                    "default_instrument = \"zeta\"\n");
    write_text_file(root / "alpha" / "instruments" / "beta" / "beta.caliper.toml",
                    "[instrument]\nid = \"local.beta\"\nname = \"Beta View\"\n");
    write_text_file(root / "alpha" / "instruments" / "zeta" / "zeta.caliper.toml",
                    "[instrument]\nid = \"local.zeta\"\nname = \"Zeta Primary\"\n");
    write_text_file(root / "bad_version" / "demo.toml",
                    "caliper_demo = 2\nid = \"bad\"\ntitle = \"Bad\"\n");
    write_text_file(root / "bad_id" / "demo.toml",
                    "caliper_demo = 1\nid = \"../bad\"\ntitle = \"Bad\"\n");

    const std::vector<BuiltInDemo> demos = discover_builtin_demos(root.string());
    REQUIRE(demos.size() == 1);
    CHECK(demos[0].id == "alpha");
    REQUIRE(demos[0].part_names.size() == 2);
    CHECK(demos[0].part_names[0] == "Zeta Primary");
    CHECK(demos[0].part_names[1] == "Beta View");

    std::error_code ec;
    fs::remove_all(root, ec);
}

TEST_CASE("demo workspace: materialize_demo_workspace copies regular files and preserves user files") {
    const fs::path repo_examples = fs::path(CALIPER_TEST_SOURCE_ROOT) / "examples";
    const std::vector<BuiltInDemo> demos = discover_builtin_demos(repo_examples.string());
    auto it = std::find_if(demos.begin(), demos.end(), [](const BuiltInDemo& d) {
        return d.id == "mnist";
    });
    REQUIRE(it != demos.end());

    const fs::path demos_root = fresh_temp_dir("materialize_mnist");
    std::string workspace_str;
    std::string err;
    REQUIRE(materialize_demo_workspace(*it, demos_root.string(), &workspace_str, &err));
    CHECK(err.empty());

    const fs::path ws(workspace_str);
    CHECK(ws == (demos_root / "mnist" / "workspace").lexically_normal());
    require_regular_non_symlink(ws / "demo.toml");
    require_regular_non_symlink(ws / "mnist.py");
    require_regular_non_symlink(ws / "instruments" / "grand_tour" / "grand_tour.caliper.toml");
    require_regular_non_symlink(ws / "instruments" / "grand_tour" / "grand_tour.blueprint.toml");

    // Verify pieces/ contents were copied as regular non-symlink files.
    const fs::path pieces_dir = ws / "pieces";
    REQUIRE(fs::is_directory(pieces_dir));
    int piece_files = 0;
    for (const auto& entry : fs::recursive_directory_iterator(pieces_dir)) {
        std::error_code ec;
        const fs::file_status st = fs::symlink_status(entry.path(), ec);
        REQUIRE_FALSE(ec);
        CHECK_FALSE(fs::is_symlink(st));
        if (fs::is_regular_file(st)) ++piece_files;
    }
    CHECK(piece_files > 0);

    // Modify a bundled file and add an extra user file, then re-materialize:
    // bundled files update cleanly while user files remain intact.
    const std::string original_manifest = read_text_file(ws / "demo.toml");
    write_text_file(ws / "demo.toml", "# stale bundled copy\n");
    write_text_file(ws / "user_notes.txt", "keep my notes\n");

    std::string workspace_str_2;
    REQUIRE(materialize_demo_workspace(*it, demos_root.string(), &workspace_str_2, &err));
    CHECK(workspace_str_2 == workspace_str);
    CHECK(read_text_file(ws / "demo.toml") == original_manifest);
    CHECK(read_text_file(ws / "user_notes.txt") == "keep my notes\n");

    std::error_code ec;
    fs::remove_all(demos_root, ec);
}

TEST_CASE("demo workspace: materialize_demo_workspace skips symbolic links inside demo source") {
    const fs::path root = fresh_temp_dir("materialize_symlink");
    const fs::path src = root / "src_demo";
    const fs::path outside = root / "secret.txt";
    write_text_file(outside, "do not copy\n");
    write_text_file(src / "demo.toml", "caliper_demo = 1\nid = \"sym\"\ntitle = \"Sym\"\n");
    write_text_file(src / "pieces" / "ok" / "1" / "piece.toml", "name = \"ok\"\n");

    std::error_code sym_ec;
    fs::create_symlink(outside, src / "pieces" / "ok" / "1" / "link.txt", sym_ec);

    const std::vector<BuiltInDemo> demos = discover_builtin_demos(root.string());
    REQUIRE(demos.size() == 1);

    std::string ws_out;
    std::string err;
    REQUIRE(materialize_demo_workspace(demos[0], (root / "demos").string(), &ws_out, &err));
    require_regular_non_symlink(fs::path(ws_out) / "pieces" / "ok" / "1" / "piece.toml");
    if (!sym_ec) {
        CHECK_FALSE(fs::exists(fs::path(ws_out) / "pieces" / "ok" / "1" / "link.txt"));
    }

    std::error_code ec;
    fs::remove_all(root, ec);
}

TEST_CASE("landing screen: missing examples feature offers install and blocks launch") {
    HeadlessLandingUi ui;
    LandingScreen landing;

    std::vector<std::string> launched;
    std::vector<std::string> installed;

    LandingScreen::Context ctx;
    ctx.renderer_name = "metal";
    LandingScreen::DemoEntry entry;
    entry.demo = make_sample_demo();
    entry.missing_features = {"examples"};
    entry.can_install = true;
    ctx.demos = {entry};
    ctx.launch_demo = [&](const std::string& id) { launched.push_back(id); };
    ctx.install_feature = [&](const std::string& feat) { installed.push_back(feat); };

    auto draw = [&] { landing.draw(ctx); };
    for (int i = 0; i < 3; ++i) ui.frame(draw);

    REQUIRE(landing.demo_rows() == std::vector<std::string>{"mnist"});

    float row_rect[4] = {};
    REQUIRE(landing.item_rect("demo:mnist", row_rect));
    CHECK(row_rect[2] > 0.0f);
    CHECK(row_rect[3] > 0.0f);

    // Click the demo row to select it and verify Inspector missing-feature text.
    ui.click_center(row_rect, draw);
    CHECK(landing.selected_demo() == "mnist");
    CHECK(landing.inspector_requires_text().find("examples") != std::string::npos);
    CHECK(landing.inspector_requires_text().find("caliper setup examples") != std::string::npos);

    // Double-clicking while missing examples logs guidance and does NOT launch.
    ui.double_click_center(row_rect, draw);
    CHECK(launched.empty());
    CHECK(landing.last_activity_detail().find("caliper setup examples") != std::string::npos);

    // Clicking the Inspector primary button ("Install Examples") invokes install_feature.
    float btn_rect[4] = {};
    REQUIRE(landing.item_rect("inspector:primary", btn_rect));
    CHECK(btn_rect[2] > 0.0f);
    CHECK(btn_rect[3] > 0.0f);
    ui.click_center(btn_rect, draw);
    CHECK(installed == std::vector<std::string>{"examples"});
    CHECK(launched.empty());

    // When automatic install is unavailable, clicking the disabled button does nothing.
    installed.clear();
    ctx.demos[0].can_install = false;
    ui.frame(draw);
    REQUIRE(landing.item_rect("inspector:primary", btn_rect));
    ui.click_center(btn_rect, draw);
    CHECK(installed.empty());
    CHECK(launched.empty());
}

TEST_CASE("landing screen: ready built-in demo launches on Launch click and double-click") {
    HeadlessLandingUi ui;
    LandingScreen landing;

    std::vector<std::string> launched;
    std::vector<std::string> installed;

    LandingScreen::Context ctx;
    ctx.renderer_name = "metal";
    LandingScreen::DemoEntry entry;
    entry.demo = make_sample_demo();
    entry.missing_features.clear();
    entry.can_install = false;
    ctx.demos = {entry};
    ctx.launch_demo = [&](const std::string& id) { launched.push_back(id); };
    ctx.install_feature = [&](const std::string& feat) { installed.push_back(feat); };

    auto draw = [&] { landing.draw(ctx); };
    for (int i = 0; i < 3; ++i) ui.frame(draw);

    float row_rect[4] = {};
    REQUIRE(landing.item_rect("demo:mnist", row_rect));
    ui.click_center(row_rect, draw);
    CHECK(landing.selected_demo() == "mnist");
    CHECK(landing.inspector_requires_text().empty());

    // Clicking Launch in Inspector triggers launch_demo("mnist").
    float btn_rect[4] = {};
    REQUIRE(landing.item_rect("inspector:primary", btn_rect));
    ui.click_center(btn_rect, draw);
    CHECK(launched == std::vector<std::string>{"mnist"});
    CHECK(installed.empty());

    // Double-clicking the demo row also triggers launch_demo("mnist").
    launched.clear();
    ui.double_click_center(row_rect, draw);
    CHECK(launched == std::vector<std::string>{"mnist"});
}
