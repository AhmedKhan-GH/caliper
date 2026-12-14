// Unit and headless UI tests for built-in demo discovery, workspace
// materialization, and start-screen missing-feature offer / launch flow.
#include <doctest/doctest.h>

#include "app_paths.h"
#include "../builder/workspace_files.h"
#include "builder/demo_files.h"
#include "demo_workspace.h"
#include "instrument_loader.h"
#include "net/json.h"
#include "sha256.h"
#include "headless_landing_ui.h"
#include "pages/landing_screen.h"
#include "ui/sternbild_fonts.h"
#include "ui/sternbild_theme.h"

#include <imgui.h>
#include <imgui_internal.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <future>
#include <filesystem>
#include <fstream>
#include <functional>
#include <map>
#include <set>
#include <sstream>
#include <string>
#include <vector>
#ifdef _WIN32
#include <process.h>
#else
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace fs = std::filesystem;
using caliper_host::BuiltInDemo;
using caliper_host::discover_builtin_demos;
using caliper_host::is_valid_demo_id;
using caliper_host::materialize_demo_workspace;

namespace {

struct TempDir {
    fs::path path;

    explicit TempDir(const std::string& name) {
        static std::atomic<unsigned long long> seq{0};
#ifdef _WIN32
        const unsigned long pid = static_cast<unsigned long>(_getpid());
#else
        const unsigned long pid = static_cast<unsigned long>(getpid());
#endif
        const unsigned long long n = ++seq;
        path = fs::temp_directory_path() /
               ("caliper_demo_workspace_tests_" + std::to_string(pid) + "_" + std::to_string(n) + "_" + name);
        std::error_code ec;
        fs::remove_all(path, ec);
        fs::create_directories(path);
    }

    TempDir(const TempDir&) = delete;
    TempDir& operator=(const TempDir&) = delete;

    ~TempDir() {
        if (path.empty()) return;
        std::error_code ec;
        if (fs::exists(path, ec) && !ec) {
            for (const auto& entry : fs::recursive_directory_iterator(
                     path, fs::directory_options::skip_permission_denied, ec)) {
                std::error_code st_ec;
                const fs::file_status st = fs::symlink_status(entry.path(), st_ec);
                if (!st_ec && !fs::is_symlink(st)) {
                    std::error_code perm_ec;
                    fs::permissions(entry.path(), fs::perms::owner_write, fs::perm_options::add, perm_ec);
                }
            }
        }
        ec.clear();
        fs::remove_all(path, ec);
    }
};

void set_readonly_0444(const fs::path& p) {
    std::error_code ec;
    fs::permissions(p,
                    fs::perms::owner_read | fs::perms::group_read | fs::perms::others_read,
                    fs::perm_options::replace,
                    ec);
    REQUIRE_FALSE(ec);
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

void check_bundled_digest(const fs::path& workspace, const std::string& rel) {
    const auto text = read_text_file(workspace / ".caliper-bundled-files.json");
    caliper_net::Json files;
    std::string error;
    REQUIRE(caliper_net::Json::parse(text.data(), text.size(), &files, &error));
    const auto bytes = read_text_file(workspace / rel);
    REQUIRE(files.find(rel));
    CHECK(files.find(rel)->as_string() == caliper_host::sha256_hex(bytes.data(), bytes.size()));
    CHECK_FALSE(files.has("user_notes.txt"));
}

BuiltInDemo make_sample_demo() {
    BuiltInDemo d;
    d.id = "mnist";
    d.title = "MNIST";
    d.summary = "Handwritten digit training and live inspection on the published PyTorch MNIST network.";
    d.default_instrument = "class_separation";
    d.python_features = {"examples"};
    d.run_script = "mnist.py";
    d.run_args = {"--mode", "app", "--steps", "400"};
    d.part_names = {"Class Separation"};
    return d;
}

}  // namespace

TEST_CASE("demo workspace: is_valid_demo_id accepts safe ids and rejects unsafe ones") {
    CHECK(is_valid_demo_id("mnist"));
    CHECK(is_valid_demo_id("class_separation-2"));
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
    CHECK(it->default_instrument == "class_separation");
    REQUIRE(it->part_names.size() == 5u);
    CHECK(it->part_names.front() == "Class Separation");
    CHECK(it->part_ids == std::vector<std::string>{"class_separation", "decision_boundary", "digit_occlusion", "spatial_robustness", "stroke_evidence"});
    CHECK(it->part_names == std::vector<std::string>{"Class Separation", "Decision Boundary", "Digit Occlusion", "Spatial Robustness", "Stroke Evidence"});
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
    TempDir tmp("discover_synthetic");
    const fs::path& root = tmp.path;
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
}

TEST_CASE("demo workspace: a default instrument that has no folder leaves the tabs in the order of their names") {
    // An edited demo.toml of an older app still names grand_tour, which no bundle has since the rename.
    TempDir tmp("discover_missing_default");
    write_text_file(tmp.path / "alpha" / "demo.toml",
                    "caliper_demo = 1\nid = \"alpha\"\ntitle = \"Alpha\"\ndefault_instrument = \"grand_tour\"\n");
    write_text_file(tmp.path / "alpha" / "instruments" / "class_separation" / "class_separation.caliper.toml",
                    "[instrument]\nname = \"Class Separation\"\n");
    write_text_file(tmp.path / "alpha" / "instruments" / "stroke_evidence" / "stroke_evidence.caliper.toml",
                    "[instrument]\nname = \"Stroke Evidence\"\n");
    const std::vector<BuiltInDemo> demos = discover_builtin_demos(tmp.path.string());
    REQUIRE(demos.size() == 1);
    CHECK(demos[0].default_instrument == "grand_tour");
    CHECK(demos[0].part_ids == std::vector<std::string>{"class_separation", "stroke_evidence"});
    // The launch opens the first tab, not the missing name.
    CHECK(demo_start_instrument(demos[0]) == "class_separation");
    BuiltInDemo named = demos[0];
    named.default_instrument = "stroke_evidence";
    named.part_ids = {"stroke_evidence", "class_separation"};
    CHECK(demo_start_instrument(named) == "stroke_evidence");
}

TEST_CASE("demo workspace: materialize_demo_workspace copies regular files and preserves user files") {
    const fs::path repo_examples = fs::path(CALIPER_TEST_SOURCE_ROOT) / "examples";
    const std::vector<BuiltInDemo> demos = discover_builtin_demos(repo_examples.string());
    auto it = std::find_if(demos.begin(), demos.end(), [](const BuiltInDemo& d) {
        return d.id == "mnist";
    });
    REQUIRE(it != demos.end());

    TempDir tmp("materialize_mnist");
    const fs::path& demos_root = tmp.path;
    std::string workspace_str;
    std::string err;
    REQUIRE(materialize_demo_workspace(*it, demos_root.string(), &workspace_str, &err));
    CHECK(err.empty());

    const fs::path ws(workspace_str);
    CHECK(ws == (demos_root / "mnist" / "workspace").lexically_normal());
    require_regular_non_symlink(ws / "demo.toml");
    require_regular_non_symlink(ws / "mnist.py");
    require_regular_non_symlink(ws / "instruments" / "class_separation" / "class_separation.caliper.toml");
    require_regular_non_symlink(ws / "instruments" / "class_separation" / "class_separation.blueprint.toml");
    require_regular_non_symlink(ws / "instruments" / "stroke_evidence" / "stroke_evidence.caliper.toml");
    require_regular_non_symlink(ws / "instruments" / "stroke_evidence" / "stroke_evidence.blueprint.toml");
    // Instrument id stroke_evidence and workspace piece stroke_evidence coexist without collision.
    require_regular_non_symlink(ws / "pieces" / "stroke_evidence" / "1" / "piece.toml");
    require_regular_non_symlink(ws / "pieces" / "stroke_evidence" / "1" / "ui.luau");
    require_regular_non_symlink(ws / "instruments" / "decision_boundary" / "decision_boundary.caliper.toml");
    require_regular_non_symlink(ws / "instruments" / "decision_boundary" / "decision_boundary.blueprint.toml");

    for (const std::string name : {"digit_occlusion", "spatial_robustness"}) {
        require_regular_non_symlink(ws / "instruments" / name / (name + ".caliper.toml"));
        require_regular_non_symlink(ws / "instruments" / name / (name + ".blueprint.toml"));
    }

    // Verify all 13 workspace pieces were copied as regular non-symlink files.
    const fs::path pieces_dir = ws / "pieces";
    REQUIRE(fs::is_directory(pieces_dir));
    int piece_dirs = 0;
    for (const auto& entry : fs::directory_iterator(pieces_dir)) {
        if (entry.is_directory()) ++piece_dirs;
    }
    CHECK(piece_dirs == 13);
    int piece_files = 0;
    for (const auto& entry : fs::recursive_directory_iterator(pieces_dir)) {
        std::error_code ec;
        const fs::file_status st = fs::symlink_status(entry.path(), ec);
        REQUIRE_FALSE(ec);
        CHECK_FALSE(fs::is_symlink(st));
        if (fs::is_regular_file(st)) ++piece_files;
    }
    CHECK(piece_files >= 20);

    write_text_file(ws / "demo.toml", "# local manifest\n");
    write_text_file(ws / "user_notes.txt", "keep my notes\n");

    std::string workspace_str_2;
    std::vector<std::string> skipped;
    REQUIRE(materialize_demo_workspace(*it, demos_root.string(), &workspace_str_2, &err,
                                       [&](const std::string& path) { skipped.push_back(path); }));
    CHECK(workspace_str_2 == workspace_str);
    CHECK(skipped == std::vector<std::string>{"demo.toml"});
    CHECK(read_text_file(ws / "demo.toml") == "# local manifest\n");
    check_bundled_digest(ws, "instruments/class_separation/class_separation.blueprint.toml");
    check_bundled_digest(ws, "mnist.py");
    CHECK(read_text_file(ws / "user_notes.txt") == "keep my notes\n");
}

TEST_CASE("demo workspace: an update replaces bundled files and records their digests in a legacy workspace") {
    TempDir tmp("legacy_workspace");
    const fs::path src = tmp.path / "bundle";
    const fs::path demos_root = tmp.path / "demos";
    BuiltInDemo demo;
    demo.id = "legacy";
    demo.source_dir = src.string();
    const fs::path ws = demos_root / demo.id / "workspace";
    const char* instrument = "instruments/view/view.caliper.toml";
    write_text_file(src / "demo.toml", "caliper_demo = 1\nid = \"legacy\"\n");
    write_text_file(src / instrument, "[instrument]\nname = \"New View\"\n");
    write_text_file(src / "run.py", "print('new')\n");
    write_text_file(ws / "demo.toml", "# old demo\n");
    write_text_file(ws / instrument, "[instrument]\nname = \"Old View\"\n");
    write_text_file(ws / "user_notes.txt", "my notes\n");

    std::string err;
    REQUIRE_MESSAGE(materialize_demo_workspace(demo, demos_root.string(), nullptr, &err), err);
    for (const char* rel : {"demo.toml", instrument, "run.py"}) {
        CHECK(read_text_file(ws / rel) == read_text_file(src / rel));
        check_bundled_digest(ws, rel);
    }
    CHECK(read_text_file(ws / "user_notes.txt") == "my notes\n");
}

namespace {

// Two bundles of one demo: the second one no longer has the Morph instrument or its piece version.
struct RetireFixture {
    TempDir tmp;
    fs::path first, second, demos_root, ws;
    BuiltInDemo demo;
    std::vector<std::string> skipped;
    std::vector<std::pair<std::string, std::string>> notes;

    explicit RetireFixture(const std::string& name) : tmp(name) {
        first = tmp.path / "bundle-1";
        second = tmp.path / "bundle-2";
        demos_root = tmp.path / "demos";
        demo.id = "cut";
        ws = demos_root / demo.id / "workspace";
        for (const auto& bundle : {first, second}) {
            write_text_file(bundle / "demo.toml", "caliper_demo = 1\nid = \"cut\"\n");
            write_text_file(bundle / "instruments/keep/keep.caliper.toml", "[instrument]\nname = \"Keep\"\n");
            write_text_file(bundle / "instruments/keep/keep.blueprint.toml", "caliper_blueprint = 4\n# keep\n");
        }
        write_text_file(first / "instruments/morph/morph.caliper.toml", "[instrument]\nname = \"Morph\"\n");
        write_text_file(first / "instruments/morph/morph.blueprint.toml", "caliper_blueprint = 4\n# morph\n");
        write_text_file(first / "pieces/morph_mix/1/morph_mix.piece.toml", "name = \"morph_mix\"\nversion = 1\n");
    }

    bool publish(const fs::path& bundle) {
        demo.source_dir = bundle.string();
        std::string err;
        const bool done = materialize_demo_workspace(
            demo, demos_root.string(), nullptr, &err, [&](const std::string& path) { skipped.push_back(path); },
            [&](const std::string& event, const std::string& detail) { notes.emplace_back(event, detail); });
        INFO(err);
        return done;
    }

};

std::map<std::string, std::string> folder_bytes(const fs::path& folder) {
    std::map<std::string, std::string> files;
    for (const auto& entry : fs::recursive_directory_iterator(folder))
        if (entry.is_regular_file() && entry.path().filename() != ".caliper-files.lock")
            files[entry.path().lexically_relative(folder).generic_string()] = read_text_file(entry.path());
    return files;
}

std::map<std::string, std::string> bundled_list(const fs::path& workspace) {
    const auto text = read_text_file(workspace / ".caliper-bundled-files.json");
    caliper_net::Json list;
    std::string error;
    REQUIRE(caliper_net::Json::parse(text.data(), text.size(), &list, &error));
    std::map<std::string, std::string> files;
    for (const auto& [name, digest] : list.members()) files[name] = digest.as_string();
    return files;
}

bool lists_folder(const std::map<std::string, std::string>& list, const std::string& folder) {
    return std::any_of(list.begin(), list.end(), [&](const auto& item) { return item.first.rfind(folder + "/", 0) == 0; });
}

std::set<std::string> removed_ids(const fs::path& workspace) {
    const auto text = read_text_file(workspace / ".caliper-bundled-files.json");
    caliper_net::Json list;
    REQUIRE(caliper_net::Json::parse(text.data(), text.size(), &list, nullptr));
    std::set<std::string> ids;
    for (const auto& [name, value] : list.members())
        if (name.rfind(".caliper-removed/", 0) == 0) {
            CHECK(value.as_string() == caliper_host::sha256_hex(name.data() + 17, name.size() - 17));
            ids.insert(name.substr(17));
        }
    return ids;
}

using Notes = std::vector<std::pair<std::string, std::string>>;

}  // namespace

TEST_CASE("demo update: an unchanged instrument that left the bundle is deleted, and nothing else is added") {
    RetireFixture f("delete_unchanged");
    REQUIRE(f.publish(f.first));
    const auto keep = folder_bytes(f.ws / "instruments/keep");
    REQUIRE(f.publish(f.second));
    CHECK_FALSE(fs::exists(f.ws / "instruments/morph"));
    CHECK_FALSE(fs::exists(f.ws / "instruments/.staging/caliper-removing-morph"));
    CHECK_FALSE(fs::exists(f.ws / "instruments/.staging"));   // an update never leaves its staging folder behind
    CHECK(folder_bytes(f.ws / "instruments/keep") == keep);
    CHECK(removed_ids(f.ws) == std::set<std::string>{"morph"});
    CHECK_FALSE(lists_folder(bundled_list(f.ws), "instruments/morph"));
    CHECK(f.notes == Notes{{"demo instrument deleted", "instruments/morph"}});
    for (const auto& entry : fs::directory_iterator(f.ws / "instruments"))
        CHECK(entry.path().filename() != "morph");
}

namespace {

// The rename of Grand Tour: the first bundle has `grand_tour`, the second one has `class_separation` instead.
struct RenameFixture : RetireFixture {
    explicit RenameFixture(const std::string& name) : RetireFixture(name) {
        write_text_file(first / "instruments/grand_tour/grand_tour.caliper.toml", "[instrument]\nname = \"Grand Tour\"\n");
        write_text_file(first / "instruments/grand_tour/grand_tour.blueprint.toml", "caliper_blueprint = 4\n# tour\n");
        write_text_file(second / "instruments/class_separation/class_separation.caliper.toml",
                        "[instrument]\nname = \"Class Separation\"\n");
        write_text_file(second / "instruments/class_separation/class_separation.blueprint.toml",
                        "caliper_blueprint = 4\n# separation\n");
    }
};

}  // namespace

TEST_CASE("demo update: an unchanged grand_tour is deleted and class_separation is published") {
    RenameFixture f("rename_unchanged");
    REQUIRE(f.publish(f.first));
    REQUIRE(fs::exists(f.ws / "instruments/grand_tour/grand_tour.blueprint.toml"));
    REQUIRE(f.publish(f.second));
    CHECK_FALSE(fs::exists(f.ws / "instruments/grand_tour"));
    CHECK_FALSE(fs::exists(f.ws / "instruments/.staging"));
    CHECK(read_text_file(f.ws / "instruments/class_separation/class_separation.blueprint.toml") ==
          "caliper_blueprint = 4\n# separation\n");
    CHECK(removed_ids(f.ws).count("grand_tour") == 1);
    CHECK(lists_folder(bundled_list(f.ws), "instruments/class_separation"));
    CHECK_FALSE(lists_folder(bundled_list(f.ws), "instruments/grand_tour"));
}

TEST_CASE("demo update: an edited grand_tour stays as the person's own and class_separation is published") {
    RenameFixture f("rename_edited");
    REQUIRE(f.publish(f.first));
    write_text_file(f.ws / "instruments/grand_tour/grand_tour.blueprint.toml", "caliper_blueprint = 4\n# my tour\n");
    REQUIRE(f.publish(f.second));
    CHECK(read_text_file(f.ws / "instruments/grand_tour/grand_tour.blueprint.toml") == "caliper_blueprint = 4\n# my tour\n");
    CHECK_FALSE(lists_folder(bundled_list(f.ws), "instruments/grand_tour"));
    CHECK(removed_ids(f.ws).count("grand_tour") == 0);
    CHECK(fs::exists(f.ws / "instruments/class_separation/class_separation.blueprint.toml"));
    CHECK(lists_folder(bundled_list(f.ws), "instruments/class_separation"));
}

namespace {

// The rename of Draw: the first bundle has `draw`, the second one has `stroke_evidence` instead.
struct StrokeEvidenceRenameFixture : RetireFixture {
    explicit StrokeEvidenceRenameFixture(const std::string& name) : RetireFixture(name) {
        write_text_file(first / "instruments/draw/draw.caliper.toml", "[instrument]\nname = \"Draw\"\n");
        write_text_file(first / "instruments/draw/draw.blueprint.toml", "caliper_blueprint = 4\n# draw\n");
        write_text_file(second / "instruments/stroke_evidence/stroke_evidence.caliper.toml",
                        "[instrument]\nname = \"Stroke Evidence\"\n");
        write_text_file(second / "instruments/stroke_evidence/stroke_evidence.blueprint.toml",
                        "caliper_blueprint = 4\n# stroke evidence\n");
    }
};

}  // namespace

TEST_CASE("demo update: an unchanged draw is deleted and stroke_evidence is published") {
    StrokeEvidenceRenameFixture f("rename_draw_unchanged");
    REQUIRE(f.publish(f.first));
    REQUIRE(fs::exists(f.ws / "instruments/draw/draw.blueprint.toml"));
    REQUIRE(f.publish(f.second));
    CHECK_FALSE(fs::exists(f.ws / "instruments/draw"));
    CHECK_FALSE(fs::exists(f.ws / "instruments/.staging"));
    CHECK(read_text_file(f.ws / "instruments/stroke_evidence/stroke_evidence.blueprint.toml") ==
          "caliper_blueprint = 4\n# stroke evidence\n");
    CHECK(removed_ids(f.ws).count("draw") == 1);
    CHECK(lists_folder(bundled_list(f.ws), "instruments/stroke_evidence"));
    CHECK_FALSE(lists_folder(bundled_list(f.ws), "instruments/draw"));
}

TEST_CASE("demo update: an edited draw stays as the person's own and stroke_evidence is published") {
    StrokeEvidenceRenameFixture f("rename_draw_edited");
    REQUIRE(f.publish(f.first));
    write_text_file(f.ws / "instruments/draw/draw.blueprint.toml", "caliper_blueprint = 4\n# my draw\n");
    REQUIRE(f.publish(f.second));
    CHECK(read_text_file(f.ws / "instruments/draw/draw.blueprint.toml") == "caliper_blueprint = 4\n# my draw\n");
    CHECK_FALSE(lists_folder(bundled_list(f.ws), "instruments/draw"));
    CHECK(removed_ids(f.ws).count("draw") == 0);
    CHECK(fs::exists(f.ws / "instruments/stroke_evidence/stroke_evidence.blueprint.toml"));
    CHECK(lists_folder(bundled_list(f.ws), "instruments/stroke_evidence"));
}

// Spatial Invariance became Spatial Robustness: the instrument ID and its folder follow the display name.
static void write_rename_bundles(RetireFixture& f) {
    write_text_file(f.first / "instruments/spatial_invariance/spatial_invariance.caliper.toml",
                    "[instrument]\nid = \"ai.caliperapp.spatial-invariance\"\nname = \"Spatial Invariance\"\n");
    write_text_file(f.first / "instruments/spatial_invariance/spatial_invariance.blueprint.toml", "caliper_blueprint = 4\n# invariance\n");
    write_text_file(f.second / "instruments/spatial_robustness/spatial_robustness.caliper.toml",
                    "[instrument]\nid = \"ai.caliperapp.spatial-robustness\"\nname = \"Spatial Robustness\"\n");
    write_text_file(f.second / "instruments/spatial_robustness/spatial_robustness.blueprint.toml", "caliper_blueprint = 4\n# robustness\n");
}

TEST_CASE("demo update: the unchanged Spatial Invariance folder is deleted and Spatial Robustness is published") {
    RetireFixture f("rename_sr_unchanged");
    write_rename_bundles(f);
    REQUIRE(f.publish(f.first));
    REQUIRE(fs::exists(f.ws / "instruments/spatial_invariance"));
    REQUIRE(f.publish(f.second));
    CHECK_FALSE(fs::exists(f.ws / "instruments/spatial_invariance"));
    CHECK(fs::exists(f.ws / "instruments/spatial_robustness/spatial_robustness.blueprint.toml"));
    CHECK(removed_ids(f.ws).count("spatial_invariance") == 1);
}

TEST_CASE("demo update: an edited Spatial Invariance folder stays as the person's instrument and Spatial Robustness is published") {
    RetireFixture f("rename_sr_edited");
    write_rename_bundles(f);
    REQUIRE(f.publish(f.first));
    write_text_file(f.ws / "instruments/spatial_invariance/spatial_invariance.blueprint.toml", "caliper_blueprint = 4\n# my invariance\n");
    const auto before = folder_bytes(f.ws / "instruments/spatial_invariance");
    REQUIRE(f.publish(f.second));
    CHECK(folder_bytes(f.ws / "instruments/spatial_invariance") == before);
    CHECK(fs::exists(f.ws / "instruments/spatial_robustness/spatial_robustness.blueprint.toml"));
    CHECK(removed_ids(f.ws).count("spatial_invariance") == 0);
}

// Morph became Decision Boundary: the instrument ID and its folder follow the display name.
static void write_decision_boundary_rename_bundles(RetireFixture& f) {
    write_text_file(f.first / "instruments/morph/morph.caliper.toml",
                    "[instrument]\nid = \"ai.caliperapp.morph\"\nname = \"Morph\"\n");
    write_text_file(f.first / "instruments/morph/morph.blueprint.toml", "caliper_blueprint = 4\n# morph\n");
    write_text_file(f.second / "instruments/decision_boundary/decision_boundary.caliper.toml",
                    "[instrument]\nid = \"ai.caliperapp.decision-boundary\"\nname = \"Decision Boundary\"\n");
    write_text_file(f.second / "instruments/decision_boundary/decision_boundary.blueprint.toml",
                    "caliper_blueprint = 4\n# decision boundary\n");
}

TEST_CASE("demo update: the unchanged Morph folder is deleted and Decision Boundary is published") {
    RetireFixture f("rename_db_unchanged");
    write_decision_boundary_rename_bundles(f);
    REQUIRE(f.publish(f.first));
    REQUIRE(fs::exists(f.ws / "instruments/morph"));
    REQUIRE(f.publish(f.second));
    CHECK_FALSE(fs::exists(f.ws / "instruments/morph"));
    CHECK_FALSE(fs::exists(f.ws / "instruments/.staging"));
    CHECK(fs::exists(f.ws / "instruments/decision_boundary/decision_boundary.blueprint.toml"));
    CHECK(removed_ids(f.ws).count("morph") == 1);
    CHECK(lists_folder(bundled_list(f.ws), "instruments/decision_boundary"));
    CHECK_FALSE(lists_folder(bundled_list(f.ws), "instruments/morph"));
}

TEST_CASE("demo update: an edited Morph folder stays as the person's instrument and Decision Boundary is published") {
    RetireFixture f("rename_db_edited");
    write_decision_boundary_rename_bundles(f);
    REQUIRE(f.publish(f.first));
    write_text_file(f.ws / "instruments/morph/morph.blueprint.toml", "caliper_blueprint = 4\n# my morph\n");
    const auto before = folder_bytes(f.ws / "instruments/morph");
    REQUIRE(f.publish(f.second));
    CHECK(folder_bytes(f.ws / "instruments/morph") == before);
    CHECK(fs::exists(f.ws / "instruments/decision_boundary/decision_boundary.blueprint.toml"));
    CHECK(removed_ids(f.ws).count("morph") == 0);
    CHECK(lists_folder(bundled_list(f.ws), "instruments/decision_boundary"));
    CHECK_FALSE(lists_folder(bundled_list(f.ws), "instruments/morph"));
}

TEST_CASE("demo update: an instrument with one edited file stays in place as the person's instrument") {
    RetireFixture f("retire_edited");
    REQUIRE(f.publish(f.first));
    write_text_file(f.ws / "instruments/morph/morph.blueprint.toml", "caliper_blueprint = 4\n# my morph\n");
    const auto before = folder_bytes(f.ws / "instruments/morph");
    REQUIRE(f.publish(f.second));
    CHECK(folder_bytes(f.ws / "instruments/morph") == before);
    CHECK_FALSE(lists_folder(bundled_list(f.ws), "instruments/morph"));
    CHECK_FALSE(fs::exists(f.ws / "instruments/.staging/caliper-removing-morph"));
    CHECK_FALSE(fs::exists(f.ws / "instruments/.staging"));   // an update that deletes nothing leaves none either
    CHECK(removed_ids(f.ws).empty());
    CHECK(f.notes == Notes{{"demo instrument kept", "instruments/morph"}});
}

TEST_CASE("demo update: an instrument with one extra file stays in place") {
    RetireFixture f("retire_extra");
    REQUIRE(f.publish(f.first));
    write_text_file(f.ws / "instruments/morph/notes.txt", "my notes\n");
    const auto before = folder_bytes(f.ws / "instruments/morph");
    REQUIRE(f.publish(f.second));
    CHECK(folder_bytes(f.ws / "instruments/morph") == before);
    CHECK_FALSE(fs::exists(f.ws / "instruments/.staging/caliper-removing-morph"));
    CHECK(removed_ids(f.ws).empty());
    CHECK(f.notes == Notes{{"demo instrument kept", "instruments/morph"}});
}

TEST_CASE("demo update: a folder with only a file browser's system files added is still deleted") {
    RetireFixture f("retire_system_files");
    REQUIRE(f.publish(f.first));
    for (const char* name : {".DS_Store", "Thumbs.db", "desktop.ini"})
        write_text_file(f.ws / "instruments/morph" / name, "view settings\n");
    const auto before = folder_bytes(f.ws / "instruments/morph");
    REQUIRE(f.publish(f.second));
    CHECK_FALSE(fs::exists(f.ws / "instruments/morph"));
    CHECK(f.notes == Notes{{"demo instrument deleted", "instruments/morph"}});
}

TEST_CASE("demo update: a saved copy of an instrument that left the bundle stays in place") {
    RetireFixture f("retire_copy");
    REQUIRE(f.publish(f.first));
    write_text_file(f.ws / "instruments/my_morph/my_morph.caliper.toml",
                    "[instrument]\nid = \"local.my-morph\"\nname = \"My Morph\"\n");
    write_text_file(f.ws / "instruments/my_morph/my_morph.blueprint.toml", "caliper_blueprint = 4\n# morph\n");
    const auto before = folder_bytes(f.ws / "instruments/my_morph");
    REQUIRE(f.publish(f.second));
    CHECK(folder_bytes(f.ws / "instruments/my_morph") == before);
    CHECK_FALSE(removed_ids(f.ws).count("my_morph"));
}

TEST_CASE("demo update: a piece version that left the bundle stays in place") {
    RetireFixture f("retire_piece");
    REQUIRE(f.publish(f.first));
    const auto before = folder_bytes(f.ws / "pieces");
    REQUIRE(f.publish(f.second));
    CHECK(folder_bytes(f.ws / "pieces") == before);
    CHECK(removed_ids(f.ws) == std::set<std::string>{"morph"});
}

TEST_CASE("demo update: a second publish of the same bundle changes nothing more") {
    RetireFixture f("retire_again");
    REQUIRE(f.publish(f.first));
    REQUIRE(f.publish(f.second));
    const auto before = folder_bytes(f.ws);
    f.notes.clear();
    REQUIRE(f.publish(f.second));
    CHECK(folder_bytes(f.ws) == before);
    CHECK(f.notes.empty());
    CHECK(f.skipped.empty());
}

TEST_CASE("demo update: a workspace without a bundled file list deletes nothing") {
    RetireFixture f("retire_legacy");
    REQUIRE(f.publish(f.first));
    fs::remove(f.ws / ".caliper-bundled-files.json");
    const auto before = folder_bytes(f.ws / "instruments/morph");
    REQUIRE(f.publish(f.second));
    CHECK(folder_bytes(f.ws / "instruments/morph") == before);
    CHECK_FALSE(fs::exists(f.ws / "instruments/.staging/caliper-removing-morph"));
    CHECK(f.notes.empty());
}

#ifndef _WIN32
TEST_CASE("demo update: a move that fails leaves the instrument whole in place and its entries in the list for a retry") {
    RetireFixture f("delete_failed_move");
    REQUIRE(f.publish(f.first));
    const auto listed = bundled_list(f.ws);
    const auto before = folder_bytes(f.ws / "instruments/morph");
    const auto staging = f.ws / "instruments/.staging";
    fs::create_directories(staging);
    fs::permissions(staging, fs::perms::owner_read | fs::perms::owner_exec, fs::perm_options::replace);
    REQUIRE(f.publish(f.second));
    // The update removes its empty staging folder when it ends, also after a move that failed.
    CHECK_FALSE(fs::exists(staging));
    CHECK(folder_bytes(f.ws / "instruments/morph") == before);
    REQUIRE(f.notes.size() == 1);
    CHECK(f.notes[0].first == "demo delete failed");
    CHECK(removed_ids(f.ws).empty());
    const auto after = bundled_list(f.ws);
    for (const auto& [name, digest] : listed)
        if (name.rfind("instruments/morph/", 0) == 0) CHECK(after.at(name) == digest);
    f.notes.clear();
    REQUIRE(f.publish(f.second));
    CHECK_FALSE(fs::exists(f.ws / "instruments/morph"));
    CHECK(f.notes == Notes{{"demo instrument deleted", "instruments/morph"}});
}

TEST_CASE("demo update: a delete that stops early leaves no instrument folder, and the next update removes the rest") {
    RetireFixture f("delete_partial");
    write_text_file(f.first / "instruments/morph/data/rows.txt", "rows\n");
    REQUIRE(f.publish(f.first));
    const auto data = f.ws / "instruments/morph/data";
    fs::permissions(data, fs::perms::owner_read | fs::perms::owner_exec, fs::perm_options::replace);
    REQUIRE(f.publish(f.second));
    fs::permissions(f.ws / "instruments/.staging/caliper-removing-morph/data", fs::perms::owner_all, fs::perm_options::replace);
    CHECK_FALSE(fs::exists(f.ws / "instruments/morph"));
    CHECK(f.notes.size() == 1);
    CHECK(f.notes[0].first == "demo delete incomplete");
    CHECK(removed_ids(f.ws) == std::set<std::string>{"morph"});
    CHECK(lists_folder(bundled_list(f.ws), "instruments/morph"));  // the entries stay until the delete has finished
    REQUIRE(f.publish(f.second));
    CHECK_FALSE(fs::exists(f.ws / "instruments/.staging/caliper-removing-morph"));
    CHECK_FALSE(lists_folder(bundled_list(f.ws), "instruments/morph"));
    CHECK(removed_ids(f.ws) == std::set<std::string>{"morph"});
}

TEST_CASE("demo update: a link or an unreadable file inside the folder keeps the whole instrument") {
    for (const bool link : {true, false}) {
        RetireFixture f(link ? "delete_link" : "delete_unreadable");
        REQUIRE(f.publish(f.first));
        const auto file = f.ws / "instruments/morph/morph.blueprint.toml";
        const auto bytes = read_text_file(file);
        if (link) {
            fs::remove(file);
            fs::create_symlink(f.tmp.path / "elsewhere.toml", file);
        } else {
            fs::permissions(file, fs::perms::none, fs::perm_options::replace);
        }
        REQUIRE(f.publish(f.second));
        if (!link) fs::permissions(file, fs::perms::owner_all, fs::perm_options::replace);
        CHECK(fs::is_directory(f.ws / "instruments/morph"));
        CHECK(fs::is_symlink(file) == link);
        if (!link) CHECK(read_text_file(file) == bytes);
        CHECK(f.notes == Notes{{"demo instrument kept", "instruments/morph"}});
        CHECK(removed_ids(f.ws).empty());
    }
}
#endif

namespace {
// The list rule of every build before the removed-instrument members: each member is a relative path with a
// 64 digit hex digest, and an instrument that the list names comes from a member below instruments/.
bool old_reader_accepts(const std::string& text, std::set<std::string>& instruments) {
    caliper_net::Json list;
    if (!caliper_net::Json::parse(text.data(), text.size(), &list, nullptr) || !list.is_object()) return false;
    for (const auto& [name, value] : list.members()) {
        if (!value.is_string()) return false;
        const auto& digest = value.as_string();
        if (digest.size() != 64 || digest.find_first_not_of("0123456789abcdef") != std::string::npos) return false;
        if (name.empty() || name.find('\\') != std::string::npos) return false;
        const fs::path rel(name);
        if (rel.has_root_path()) return false;
        for (const auto& part : rel)
            if (part.empty() || part == "." || part == "..") return false;
        auto part = rel.begin();
        if (*part == "instruments" && ++part != rel.end()) instruments.insert(part->string());
    }
    return true;
}

// Puts the Morph folder of a published first bundle into the staging folder, as a crashed update leaves it.
void stage_morph(RetireFixture& f) {
    fs::create_directories(f.ws / "instruments/.staging");
    fs::rename(f.ws / "instruments/morph", f.ws / "instruments/.staging/caliper-removing-morph");
}
}  // namespace

TEST_CASE("demo update: a list with a removed instrument is accepted by the rule of the older readers, which see no instrument in it") {
    RetireFixture f("delete_old_reader");
    REQUIRE(f.publish(f.first));
    REQUIRE(f.publish(f.second));
    REQUIRE(removed_ids(f.ws) == std::set<std::string>{"morph"});
    std::set<std::string> instruments;
    CHECK(old_reader_accepts(read_text_file(f.ws / ".caliper-bundled-files.json"), instruments));
    CHECK(instruments == std::set<std::string>{"keep"});
}

TEST_CASE("demo update: a changed folder that waits in staging moves back and is not deleted") {
    RetireFixture f("delete_staged_changed");
    REQUIRE(f.publish(f.first));
    write_text_file(f.ws / "instruments/morph/morph.blueprint.toml", "caliper_blueprint = 4\n# my morph\n");
    const auto edited = folder_bytes(f.ws / "instruments/morph");
    stage_morph(f);  // the crash fell between the rename and the second check
    REQUIRE(f.publish(f.second));
    CHECK(folder_bytes(f.ws / "instruments/morph") == edited);
    CHECK_FALSE(fs::exists(f.ws / "instruments/.staging/caliper-removing-morph"));
    CHECK(removed_ids(f.ws).empty());
    CHECK_FALSE(lists_folder(bundled_list(f.ws), "instruments/morph"));
    CHECK(f.notes == Notes{{"demo instrument kept", "instruments/morph"}});
}

TEST_CASE("demo update: an unchanged folder that waits in staging is deleted at the next update") {
    RetireFixture f("delete_staged_unchanged");
    REQUIRE(f.publish(f.first));
    stage_morph(f);
    REQUIRE(f.publish(f.second));
    CHECK_FALSE(fs::exists(f.ws / "instruments/morph"));
    CHECK_FALSE(fs::exists(f.ws / "instruments/.staging/caliper-removing-morph"));
    CHECK(removed_ids(f.ws) == std::set<std::string>{"morph"});
}

bool staging_clear(const RetireFixture& f) {
    const auto staging = f.ws / "instruments/.staging";
    if (!fs::exists(staging)) return true;
    return std::none_of(fs::directory_iterator(staging), fs::directory_iterator(), [](const auto& entry) {
        return entry.path().filename().string().rfind("caliper-removing-", 0) == 0;
    });
}

TEST_CASE("app start: a leftover in staging with matching digests is deleted") {
    RetireFixture f("start_matching");
    REQUIRE(f.publish(f.first));
    stage_morph(f);
    caliper_host::resolve_demo_removals(f.ws, {}, [&](const std::string& event, const std::string& detail) { f.notes.emplace_back(event, detail); });
    CHECK_FALSE(fs::exists(f.ws / "instruments/morph"));
    CHECK(staging_clear(f));
    CHECK(f.notes == Notes{{"demo instrument deleted", "instruments/morph"}});
}

TEST_CASE("app start: a leftover in staging with a changed file moves back byte for byte") {
    RetireFixture f("start_changed");
    REQUIRE(f.publish(f.first));
    write_text_file(f.ws / "instruments/morph/morph.blueprint.toml", "caliper_blueprint = 4\n# my morph\n");
    const auto edited = folder_bytes(f.ws / "instruments/morph");
    stage_morph(f);
    caliper_host::resolve_demo_removals(f.ws, {});
    CHECK(folder_bytes(f.ws / "instruments/morph") == edited);
    CHECK(staging_clear(f));
}

TEST_CASE("app start: a leftover in staging that the list does not name moves back") {
    RetireFixture f("start_no_list");
    REQUIRE(f.publish(f.first));
    const auto bytes = folder_bytes(f.ws / "instruments/morph");
    stage_morph(f);
    fs::remove(f.ws / ".caliper-bundled-files.json");
    caliper_host::resolve_demo_removals(f.ws, {});
    CHECK(folder_bytes(f.ws / "instruments/morph") == bytes);
    CHECK(staging_clear(f));
}

TEST_CASE("app start: a changed leftover stays whole in staging when instruments/<id> exists, and a matching one is deleted") {
    for (const bool changed : {true, false}) {
        RetireFixture f(changed ? "start_blocked_changed" : "start_blocked_matching");
        REQUIRE(f.publish(f.first));
        if (changed) write_text_file(f.ws / "instruments/morph/morph.blueprint.toml", "caliper_blueprint = 4\n# my morph\n");
        const auto staged_bytes = folder_bytes(f.ws / "instruments/morph");
        stage_morph(f);
        write_text_file(f.ws / "instruments/morph/morph.caliper.toml", "[instrument]\nname = \"New\"\n");
        const auto new_bytes = folder_bytes(f.ws / "instruments/morph");
        caliper_host::resolve_demo_removals(f.ws, {});
        CHECK(folder_bytes(f.ws / "instruments/morph") == new_bytes);
        if (changed) CHECK(folder_bytes(f.ws / "instruments/.staging/caliper-removing-morph") == staged_bytes);
        else CHECK(staging_clear(f));
    }
}

namespace {
std::map<std::string, std::string> listed_morph(const RetireFixture& f) {
    std::map<std::string, std::string> listed;
    for (const auto& [name, digest] : bundled_list(f.ws))
        if (name.rfind("instruments/morph/", 0) == 0) listed.emplace(name, digest);
    return listed;
}
}  // namespace

TEST_CASE("app start: a file added to a staged folder after the check survives, and the folder moves back as the person's") {
    RetireFixture f("start_added_after_check");
    REQUIRE(f.publish(f.first));
    stage_morph(f);
    const auto listed = listed_morph(f);
    REQUIRE(caliper_host::staged_unchanged(f.ws, {}, "morph", listed));
    write_text_file(f.ws / "instruments/.staging/caliper-removing-morph/notes.txt", "my notes\n");
    std::error_code ec;
    CHECK(caliper_host::delete_staged(f.ws, {}, "morph", listed, ec) == caliper_host::Settle::returned);
    CHECK(folder_bytes(f.ws / "instruments/morph") == std::map<std::string, std::string>{{"notes.txt", "my notes\n"}});
    CHECK(staging_clear(f));
}

TEST_CASE("app start: a listed file changed after the check survives, and the folder moves back as the person's") {
    RetireFixture f("start_changed_after_check");
    REQUIRE(f.publish(f.first));
    stage_morph(f);
    const auto listed = listed_morph(f);
    REQUIRE(caliper_host::staged_unchanged(f.ws, {}, "morph", listed));
    write_text_file(f.ws / "instruments/.staging/caliper-removing-morph/morph.blueprint.toml", "caliper_blueprint = 4\n# mine\n");
    std::error_code ec;
    CHECK(caliper_host::delete_staged(f.ws, {}, "morph", listed, ec) == caliper_host::Settle::returned);
    CHECK(folder_bytes(f.ws / "instruments/morph") ==
          std::map<std::string, std::string>{{"morph.blueprint.toml", "caliper_blueprint = 4\n# mine\n"}});
    CHECK(staging_clear(f));
}

TEST_CASE("app start: a busy workspace lock makes the resolver return at once, and a later round resolves the leftover") {
    RetireFixture f("start_lock_busy");
    REQUIRE(f.publish(f.first));
    stage_morph(f);
    CHECK(caliper_host::has_staged_removals(f.ws, {}));
    std::future<void> round;  // declared first, so that it is joined after the lock is released
    {
        std::error_code ec;
        caliper_workspace::WorkspaceLock held(f.ws, ec);
        REQUIRE_FALSE(ec);
        round = std::async(std::launch::async, [&] { caliper_host::resolve_demo_removals(f.ws, {}); });
        REQUIRE(round.wait_for(std::chrono::seconds(10)) == std::future_status::ready);
        CHECK(fs::exists(f.ws / "instruments/.staging/caliper-removing-morph"));
    }
    caliper_host::resolve_demo_removals(f.ws, {});
    CHECK(staging_clear(f));
    CHECK_FALSE(caliper_host::has_staged_removals(f.ws, {}));
    CHECK_FALSE(fs::exists(f.ws / "instruments/morph"));
}

TEST_CASE("demo update: a publish resolves a leftover in staging before it does anything else") {
    RetireFixture f("start_publish");
    REQUIRE(f.publish(f.first));
    write_text_file(f.ws / "instruments/morph/morph.blueprint.toml", "caliper_blueprint = 4\n# my morph\n");
    const auto edited = folder_bytes(f.ws / "instruments/morph");
    stage_morph(f);
    REQUIRE(f.publish(f.first));  // the same bundle, so nothing leaves
    CHECK(folder_bytes(f.ws / "instruments/morph") == edited);
    CHECK(staging_clear(f));
}

#ifndef _WIN32
TEST_CASE("demo update: a changed folder that cannot move back stays whole in staging, with its entries, and is never deleted") {
    RetireFixture f("delete_staged_stuck");
    REQUIRE(f.publish(f.first));
    write_text_file(f.ws / "instruments/morph/morph.blueprint.toml", "caliper_blueprint = 4\n# my morph\n");
    stage_morph(f);
    const auto staged = f.ws / "instruments/.staging/caliper-removing-morph";
    const auto edited = folder_bytes(staged);
    const auto listed = bundled_list(f.ws);
    for (int round = 0; round < 2; ++round) {
        f.notes.clear();
        fs::permissions(f.ws / "instruments", fs::perms::owner_read | fs::perms::owner_exec, fs::perm_options::replace);
        const bool published = f.publish(f.second);
        fs::permissions(f.ws / "instruments", fs::perms::owner_all, fs::perm_options::replace);
        REQUIRE(published);
        CHECK(folder_bytes(staged) == edited);
        CHECK(removed_ids(f.ws).empty());
        REQUIRE(f.notes.size() == 1);
        CHECK(f.notes[0].first == "demo delete failed");
        const auto after = bundled_list(f.ws);
        for (const auto& [name, digest] : listed)
            if (name.rfind("instruments/morph/", 0) == 0) CHECK(after.at(name) == digest);
    }
}

TEST_CASE("demo update: a link in the staging path cannot redirect the delete") {
    RetireFixture f("delete_staged_link");
    REQUIRE(f.publish(f.first));
    const auto elsewhere = f.tmp.path / "elsewhere";
    fs::create_directories(elsewhere);
    fs::rename(f.ws / "instruments/morph", elsewhere / "caliper-removing-morph");
    const auto outside = folder_bytes(elsewhere);
    fs::create_directory_symlink(elsewhere, f.ws / "instruments/.staging");
    REQUIRE(f.publish(f.second));
    CHECK(folder_bytes(elsewhere) == outside);
}
#endif

TEST_CASE("demo update: the removed list drops an id when its folder exists again or the bundle has it again") {
    RetireFixture f("delete_self_clean");
    REQUIRE(f.publish(f.first));
    REQUIRE(f.publish(f.second));
    REQUIRE(removed_ids(f.ws) == std::set<std::string>{"morph"});
    // The person creates an instrument of that id again.
    write_text_file(f.ws / "instruments/morph/morph.caliper.toml", "[instrument]\nname = \"Mine\"\n");
    REQUIRE(f.publish(f.second));
    CHECK(removed_ids(f.ws).empty());
    CHECK(fs::exists(f.ws / "instruments/morph/morph.caliper.toml"));
    // The bundle gets it back after another deletion.
    fs::remove_all(f.ws / "instruments/morph");
    f.notes.clear();
    REQUIRE(f.publish(f.first));
    CHECK(removed_ids(f.ws).empty());
    REQUIRE(f.publish(f.second));
    CHECK(removed_ids(f.ws) == std::set<std::string>{"morph"});
}

TEST_CASE("demo update: the real Decision Boundary returns after a build that removed it, and an edited copy stays the person's") {
    const fs::path repo_mnist = fs::path(CALIPER_TEST_SOURCE_ROOT) / "examples" / "mnist";
    REQUIRE(fs::exists(repo_mnist / "instruments/decision_boundary/decision_boundary.blueprint.toml"));
    for (const bool edited : {false, true}) {
        TempDir tmp(edited ? "decision_boundary_return_edited" : "decision_boundary_return");
        // The build that removed Decision Boundary: the bundle of this repository without its instrument and its pieces.
        const fs::path without = tmp.path / "without-decision-boundary";
        fs::copy(repo_mnist, without, fs::copy_options::recursive);
        fs::remove_all(without / "instruments/decision_boundary");
        std::vector<fs::path> morph_pieces;
        for (const auto& entry : fs::directory_iterator(without / "pieces"))
            if (entry.path().filename().string().rfind("morph_", 0) == 0) morph_pieces.push_back(entry.path());
        for (const auto& piece : morph_pieces) fs::remove_all(piece);
        BuiltInDemo demo;
        demo.id = "mnist";
        const fs::path demos_root = tmp.path / "demos";
        const fs::path ws = demos_root / demo.id / "workspace";
        std::vector<std::pair<std::string, std::string>> notes;
        auto publish = [&](const fs::path& bundle) {
            demo.source_dir = bundle.string();
            std::string err;
            const bool done = materialize_demo_workspace(
                demo, demos_root.string(), nullptr, &err, [](const std::string&) {},
                [&](const std::string& event, const std::string& detail) { notes.emplace_back(event, detail); });
            INFO(err);
            return done;
        };
        // The person's build before the cut has Decision Boundary, then the removing build, then this build.
        REQUIRE(publish(repo_mnist));
        REQUIRE(fs::exists(ws / "instruments/decision_boundary/decision_boundary.blueprint.toml"));
        if (edited)
            write_text_file(ws / "instruments/decision_boundary/decision_boundary.blueprint.toml",
                            "caliper_blueprint = 4\n# my decision boundary\n");
        const auto edited_bytes =
            edited ? folder_bytes(ws / "instruments/decision_boundary") : std::map<std::string, std::string>{};
        REQUIRE(publish(without));
        if (edited) {
            CHECK(folder_bytes(ws / "instruments/decision_boundary") == edited_bytes);
            CHECK(removed_ids(ws).empty());
        } else {
            CHECK_FALSE(fs::exists(ws / "instruments/decision_boundary"));
            CHECK(removed_ids(ws).count("decision_boundary") == 1u);
        }
        notes.clear();
        REQUIRE(publish(repo_mnist));
        // Decision Boundary is not in the removed list any more, and a later update does not delete it.
        CHECK_FALSE(removed_ids(ws).count("decision_boundary"));
        REQUIRE(publish(repo_mnist));
        CHECK_FALSE(removed_ids(ws).count("decision_boundary"));
        for (const auto& note : notes) CHECK(note.first != "demo instrument deleted");
        if (edited) {
            CHECK(folder_bytes(ws / "instruments/decision_boundary") == edited_bytes);
        } else {
            CHECK(read_text_file(ws / "instruments/decision_boundary/decision_boundary.blueprint.toml") ==
                  read_text_file(repo_mnist / "instruments/decision_boundary/decision_boundary.blueprint.toml"));
            CHECK(lists_folder(bundled_list(ws), "instruments/decision_boundary"));
            for (const char* piece : {"morph_boundary_stage", "morph_digit_selector"})
                CHECK(fs::exists(ws / "pieces" / piece));
        }
    }
}

TEST_CASE("demo update: an instrument skipped for an edit keeps its list entries and updates again once the edit is undone") {
    RetireFixture f("skipped_entries");
    REQUIRE(f.publish(f.first));
    const auto blueprint = f.ws / "instruments/keep/keep.blueprint.toml";
    const auto original = read_text_file(blueprint);
    const auto listed = bundled_list(f.ws);
    write_text_file(blueprint, "caliper_blueprint = 4\n# my keep\n");
    REQUIRE(f.publish(f.second));
    CHECK(f.skipped == std::vector<std::string>{"instruments/keep"});
    const auto kept = bundled_list(f.ws);
    for (const char* name : {"instruments/keep/keep.caliper.toml", "instruments/keep/keep.blueprint.toml"})
        CHECK(kept.at(name) == listed.at(name));
    write_text_file(blueprint, original);
    write_text_file(f.second / "instruments/keep/keep.blueprint.toml", "caliper_blueprint = 4\n# keep, version 2\n");
    f.skipped.clear();
    REQUIRE(f.publish(f.second));
    CHECK(f.skipped.empty());
    CHECK(read_text_file(blueprint) == "caliper_blueprint = 4\n# keep, version 2\n");
}

TEST_CASE("demo update: a file that holds the new bundled bytes already completes an interrupted update") {
    RetireFixture f("interrupted_update");
    REQUIRE(f.publish(f.first));
    const std::string updated = "caliper_blueprint = 4\n# keep, version 2\n";
    write_text_file(f.second / "instruments/keep/keep.blueprint.toml", updated);
    write_text_file(f.second / "instruments/keep/keep.caliper.toml", "[instrument]\nname = \"Keep 2\"\n");
    // An update that stopped after its first copy: one new file, and the list of the first bundle.
    write_text_file(f.ws / "instruments/keep/keep.blueprint.toml", updated);
    REQUIRE(f.publish(f.second));
    CHECK(f.skipped.empty());
    CHECK(read_text_file(f.ws / "instruments/keep/keep.caliper.toml") == "[instrument]\nname = \"Keep 2\"\n");
    check_bundled_digest(f.ws, "instruments/keep/keep.blueprint.toml");
}

TEST_CASE("demo update: a warm materialize skips unchanged file rewrites and updates only modified bundled files") {
    struct FileStamp {
        fs::file_time_type mtime{};
#ifndef _WIN32
        ino_t inode = 0;
#endif
    };
    auto read_stamp = [](const fs::path& p) {
        std::error_code ec;
        FileStamp s;
        s.mtime = fs::last_write_time(p, ec);
        REQUIRE_FALSE(ec);
#ifndef _WIN32
        struct stat st{};
        REQUIRE(::lstat(p.c_str(), &st) == 0);
        s.inode = st.st_ino;
#endif
        return s;
    };
    auto backdate = [](const fs::path& p) {
        std::error_code ec;
        const auto t = fs::last_write_time(p, ec);
        REQUIRE_FALSE(ec);
        fs::last_write_time(p, t - std::chrono::seconds(60), ec);
        REQUIRE_FALSE(ec);
    };
    auto check_same_stamp = [](const FileStamp& a, const FileStamp& b) {
        CHECK(a.mtime == b.mtime);
#ifndef _WIN32
        CHECK(a.inode == b.inode);
#endif
    };
    auto check_changed_stamp = [](const FileStamp& a, const FileStamp& b) {
        CHECK(a.mtime != b.mtime);
#ifndef _WIN32
        CHECK(a.inode != b.inode);
#endif
    };

    TempDir tmp("warm_skip_unchanged");
    const fs::path src = tmp.path / "bundle";
    const fs::path demos_root = tmp.path / "demos";
    write_text_file(src / "demo.toml",
                    "caliper_demo = 1\nid = \"warm_skip\"\ntitle = \"Warm Skip\"\n[run]\nscript = \"run.py\"\n");
    write_text_file(src / "run.py", "print('v1')\n");
    write_text_file(src / "instruments/keep/keep.caliper.toml",
                    "[instrument]\nid = 'test.keep'\nname = 'Keep'\nversion = '1.0.0'\n"
                    "kind = 'blueprint'\nblueprint = 'keep.blueprint.toml'\n");
    write_text_file(src / "instruments/keep/keep.blueprint.toml",
                    "caliper_blueprint = 4\n[instrument]\ntitle = 'Keep v1'\n");
    write_text_file(src / "instruments/other/other.caliper.toml",
                    "[instrument]\nid = 'test.other'\nname = 'Other'\nversion = '1.0.0'\n"
                    "kind = 'blueprint'\nblueprint = 'other.blueprint.toml'\n");
    write_text_file(src / "instruments/other/other.blueprint.toml",
                    "caliper_blueprint = 4\n[instrument]\ntitle = 'Other v1'\n");
    write_text_file(src / "pieces/p/1/piece.toml", "name = 'p'\nversion = 1\n");

    BuiltInDemo demo;
    demo.id = "warm_skip";
    demo.source_dir = src.string();
    demo.run_script = "run.py";
    const fs::path ws = demos_root / demo.id / "workspace";
    const std::vector<std::string> tracked_files = {
        "demo.toml",
        "run.py",
        "instruments/keep/keep.caliper.toml",
        "instruments/keep/keep.blueprint.toml",
        "instruments/other/other.caliper.toml",
        "instruments/other/other.blueprint.toml",
        "pieces/p/1/piece.toml",
        ".caliper-bundled-files.json",
    };

    std::vector<std::string> skipped;
    Notes notes;
    auto run_publish = [&] {
        skipped.clear();
        notes.clear();
        std::string err;
        const bool ok = materialize_demo_workspace(
            demo, demos_root.string(), nullptr, &err, [&](const std::string& p) { skipped.push_back(p); },
            [&](const std::string& ev, const std::string& det) { notes.emplace_back(ev, det); });
        INFO(err);
        return ok;
    };

    // 1. Cold publish writes all bundled files and the manifest.
    REQUIRE(run_publish());
    CHECK(skipped.empty());
    CHECK(notes.empty());

    // 2. Second warm publish on an unchanged workspace preserves every inode and mtime, including the manifest.
    std::map<std::string, FileStamp> before_warm;
    for (const auto& rel : tracked_files) {
        backdate(ws / rel);
        before_warm[rel] = read_stamp(ws / rel);
    }
    REQUIRE(run_publish());
    CHECK(skipped.empty());
    CHECK(notes.empty());
    for (const auto& rel : tracked_files) {
        CAPTURE(rel);
        check_same_stamp(before_warm.at(rel), read_stamp(ws / rel));
    }

    // 3. Modifying one bundled blueprint and editing a user file updates only that blueprint and the manifest.
    const std::string local_demo = "# local user edit\n";
    write_text_file(ws / "demo.toml", local_demo);
    backdate(ws / "demo.toml");
    const std::string keep_v2 = "caliper_blueprint = 4\n[instrument]\ntitle = 'Keep v2'\n";
    write_text_file(src / "instruments/keep/keep.blueprint.toml", keep_v2);

    std::map<std::string, FileStamp> before_update;
    for (const auto& rel : tracked_files) before_update[rel] = read_stamp(ws / rel);

    REQUIRE(run_publish());
    CHECK(skipped == std::vector<std::string>{"demo.toml"});
    CHECK(notes.empty());
    CHECK(read_text_file(ws / "demo.toml") == local_demo);
    CHECK(read_text_file(ws / "instruments/keep/keep.blueprint.toml") == keep_v2);
    check_bundled_digest(ws, "instruments/keep/keep.blueprint.toml");

    for (const auto& rel : tracked_files) {
        CAPTURE(rel);
        const auto after = read_stamp(ws / rel);
        if (rel == "instruments/keep/keep.blueprint.toml" || rel == ".caliper-bundled-files.json") {
            check_changed_stamp(before_update.at(rel), after);
        } else {
            check_same_stamp(before_update.at(rel), after);
        }
    }

    if (caliper_host::blueprint_runtime_available()) {
        const auto list = bundled_list(ws);
        const std::string prefix = caliper_workspace::kRefreshedPrefix;
        const std::string suffix = "/instruments/keep/keep.blueprint.toml";
        const std::string v2_digest = caliper_host::sha256_hex(keep_v2.data(), keep_v2.size());
        bool found_refresh = false;
        for (const auto& [name, digest] : list) {
            if (name.rfind(prefix, 0) == 0 && name.size() > suffix.size() &&
                name.compare(name.size() - suffix.size(), suffix.size(), suffix) == 0) {
                CHECK(digest == v2_digest);
                found_refresh = true;
            }
        }
        CHECK(found_refresh);
    }

    // 4. Another warm publish with the skipped user file and refresh provenance rewrites nothing.
    backdate(ws / "instruments/keep/keep.blueprint.toml");
    backdate(ws / ".caliper-bundled-files.json");
    std::map<std::string, FileStamp> before_warm_again;
    for (const auto& rel : tracked_files) before_warm_again[rel] = read_stamp(ws / rel);

    REQUIRE(run_publish());
    CHECK(skipped == std::vector<std::string>{"demo.toml"});
    CHECK(notes.empty());
    for (const auto& rel : tracked_files) {
        CAPTURE(rel);
        check_same_stamp(before_warm_again.at(rel), read_stamp(ws / rel));
    }
}

TEST_CASE("demo workspace: materialize_demo_workspace skips symbolic links inside demo source") {
    TempDir tmp("materialize_symlink");
    const fs::path& root = tmp.path;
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
}

TEST_CASE("demo workspace: materialize_demo_workspace refuses symlinked source and destination directories") {
    TempDir tmp("materialize_symlink_refusal");
    const fs::path& root = tmp.path;
    const fs::path src = root / "examples" / "symdest";
    write_text_file(src / "demo.toml",
                    "caliper_demo = 1\n"
                    "id = \"symdest\"\n"
                    "title = \"SymDest\"\n"
                    "[run]\n"
                    "script = \"sub/run.py\"\n");
    write_text_file(src / "sub" / "run.py", "print('hi')\n");
    write_text_file(src / "instruments" / "g" / "g.caliper.toml", "[instrument]\nid = \"local.g\"\nname = \"G\"\n");
    write_text_file(src / "pieces" / "p" / "1" / "piece.toml", "name = \"p\"\n");

    const std::vector<BuiltInDemo> demos = discover_builtin_demos((root / "examples").string());
    REQUIRE(demos.size() == 1);
    const BuiltInDemo& demo = demos[0];

    // (a) Symlinked demo.source_dir is refused.
    {
        const fs::path src_link = root / "src_link";
        std::error_code sym_ec;
        fs::create_directory_symlink(src, src_link, sym_ec);
        if (!sym_ec) {
            BuiltInDemo linked_demo = demo;
            linked_demo.source_dir = src_link.string();
            std::string ws_out;
            std::string err;
            CHECK_FALSE(materialize_demo_workspace(linked_demo, (root / "demos_src_link").string(), &ws_out, &err));
            CHECK(err.find("symbolic link") != std::string::npos);
        }
    }

    // (b) Symlinked <demos_root>/<id> is refused and outside target stays untouched.
    {
        const fs::path demos_root = root / "demos_id_link";
        const fs::path outside = root / "outside_id";
        fs::create_directories(demos_root);
        fs::create_directories(outside);
        std::error_code sym_ec;
        fs::create_directory_symlink(outside, demos_root / "symdest", sym_ec);
        if (!sym_ec) {
            std::string ws_out;
            std::string err;
            CHECK_FALSE(materialize_demo_workspace(demo, demos_root.string(), &ws_out, &err));
            CHECK(err.find("symbolic link") != std::string::npos);
            CHECK_FALSE(fs::exists(outside / "workspace"));
        }
    }

    // (c) Symlinked <demos_root>/<id>/workspace is refused and outside target stays untouched.
    {
        const fs::path demos_root = root / "demos_ws_link";
        const fs::path outside = root / "outside_ws";
        fs::create_directories(demos_root / "symdest");
        fs::create_directories(outside);
        std::error_code sym_ec;
        fs::create_directory_symlink(outside, demos_root / "symdest" / "workspace", sym_ec);
        if (!sym_ec) {
            std::string ws_out;
            std::string err;
            CHECK_FALSE(materialize_demo_workspace(demo, demos_root.string(), &ws_out, &err));
            CHECK(err.find("symbolic link") != std::string::npos);
            CHECK_FALSE(fs::exists(outside / "demo.toml"));
        }
    }

    // (d) Symlinked <workspace>/instruments is refused and outside target stays untouched.
    {
        const fs::path demos_root = root / "demos_inst_link";
        const fs::path outside = root / "outside_inst";
        fs::create_directories(demos_root / "symdest" / "workspace");
        fs::create_directories(outside);
        std::error_code sym_ec;
        fs::create_directory_symlink(outside, demos_root / "symdest" / "workspace" / "instruments", sym_ec);
        if (!sym_ec) {
            std::string ws_out;
            std::string err;
            CHECK_FALSE(materialize_demo_workspace(demo, demos_root.string(), &ws_out, &err));
            CHECK(err.find("symbolic link") != std::string::npos);
            CHECK_FALSE(fs::exists(outside / "g"));
        }
    }

    // (e) Symlinked intermediate parent directory of demo.run_script in destination is refused.
    {
        const fs::path demos_root = root / "demos_sub_link";
        const fs::path outside = root / "outside_sub";
        fs::create_directories(demos_root / "symdest" / "workspace");
        fs::create_directories(outside);
        std::error_code sym_ec;
        fs::create_directory_symlink(outside, demos_root / "symdest" / "workspace" / "sub", sym_ec);
        if (!sym_ec) {
            std::string ws_out;
            std::string err;
            CHECK_FALSE(materialize_demo_workspace(demo, demos_root.string(), &ws_out, &err));
            CHECK(err.find("symbolic link") != std::string::npos);
            CHECK_FALSE(fs::exists(outside / "run.py"));
        }
    }

    // (f) Symlinked intermediate parent directory of demo.run_script in source is refused.
    {
        const fs::path bad_src = root / "examples_bad" / "symrun";
        const fs::path outside_sub = root / "outside_src_sub";
        write_text_file(bad_src / "demo.toml",
                        "caliper_demo = 1\nid = \"symrun\"\ntitle = \"SymRun\"\n[run]\nscript = \"sub/run.py\"\n");
        write_text_file(outside_sub / "run.py", "print('escape')\n");
        std::error_code sym_ec;
        fs::create_directory_symlink(outside_sub, bad_src / "sub", sym_ec);
        if (!sym_ec) {
            const std::vector<BuiltInDemo> bad_demos = discover_builtin_demos((root / "examples_bad").string());
            REQUIRE(bad_demos.size() == 1);
            std::string ws_out;
            std::string err;
            CHECK_FALSE(materialize_demo_workspace(bad_demos[0], (root / "demos_bad_src_sub").string(), &ws_out, &err));
            CHECK(err.find("symbolic link") != std::string::npos);
        }
    }
}

TEST_CASE("demo workspace: re-materializes cleanly over 0444 read-only files and copies generic .ipynb") {
    TempDir tmp("materialize_readonly");
    const fs::path& root = tmp.path;
    const fs::path src = root / "examples" / "ro";
    write_text_file(src / "demo.toml",
                    "caliper_demo = 1\nid = \"ro\"\ntitle = \"ReadOnly\"\n[run]\nscript = \"entry.py\"\n");
    write_text_file(src / "entry.py", "print('v1')\n");
    write_text_file(src / "explore.ipynb", "{\"cells\":[]}\n");
    write_text_file(src / "instruments" / "g" / "g.caliper.toml", "[instrument]\nid = \"local.g\"\nname = \"G\"\n");
    write_text_file(src / "pieces" / "p" / "1" / "piece.toml", "name = \"p\"\n");

    const std::vector<fs::path> src_files = {
        src / "demo.toml",
        src / "entry.py",
        src / "explore.ipynb",
        src / "instruments" / "g" / "g.caliper.toml",
        src / "pieces" / "p" / "1" / "piece.toml",
    };
    for (const fs::path& f : src_files) set_readonly_0444(f);

    const std::vector<BuiltInDemo> demos = discover_builtin_demos((root / "examples").string());
    REQUIRE(demos.size() == 1);

    const fs::path demos_root = root / "demos";
    std::string ws1;
    std::string err;
    REQUIRE(materialize_demo_workspace(demos[0], demos_root.string(), &ws1, &err));
    CHECK(err.empty());

    const fs::path ws(ws1);
    require_regular_non_symlink(ws / "demo.toml");
    require_regular_non_symlink(ws / "entry.py");
    require_regular_non_symlink(ws / "explore.ipynb");
    require_regular_non_symlink(ws / "instruments" / "g" / "g.caliper.toml");
    require_regular_non_symlink(ws / "pieces" / "p" / "1" / "piece.toml");

    // Materialized copies must have owner_write set even when bundle sources are 0444.
    for (const fs::path& dst : {ws / "demo.toml", ws / "entry.py", ws / "explore.ipynb",
                                ws / "instruments" / "g" / "g.caliper.toml",
                                ws / "pieces" / "p" / "1" / "piece.toml"}) {
        std::error_code ec;
        const fs::perms p = fs::symlink_status(dst, ec).permissions();
        REQUIRE_FALSE(ec);
        CHECK((p & fs::perms::owner_write) != fs::perms::none);
    }

    // Even if destination files are explicitly locked 0444, a second materialization succeeds.
    for (const fs::path& dst : {ws / "demo.toml", ws / "entry.py", ws / "explore.ipynb",
                                ws / "instruments" / "g" / "g.caliper.toml",
                                ws / "pieces" / "p" / "1" / "piece.toml"}) {
        set_readonly_0444(dst);
    }

    std::string ws2;
    REQUIRE(materialize_demo_workspace(demos[0], demos_root.string(), &ws2, &err));
    CHECK(err.empty());
    CHECK(ws2 == ws1);
    CHECK(read_text_file(ws / "explore.ipynb") == "{\"cells\":[]}\n");
}

TEST_CASE("demo workspace: unsafe run_script paths with backslashes or control characters are rejected") {
    TempDir tmp("unsafe_relpath");
    const fs::path& root = tmp.path;
    const fs::path src = root / "examples" / "unsafe";
    write_text_file(src / "demo.toml",
                    "caliper_demo = 1\nid = \"unsafe\"\ntitle = \"Unsafe\"\n[run]\nscript = \"sub\\\\run.py\"\n");

    const std::vector<BuiltInDemo> demos = discover_builtin_demos((root / "examples").string());
    REQUIRE(demos.size() == 1);
    CHECK(demos[0].run_script.empty());

    BuiltInDemo bad = demos[0];
    bad.run_script = "sub\\run.py";
    std::string ws_out;
    std::string err;
    CHECK_FALSE(materialize_demo_workspace(bad, (root / "demos").string(), &ws_out, &err));
    CHECK(err.find("safe relative path") != std::string::npos);

    bad.run_script = "sub/\x01run.py";
    err.clear();
    CHECK_FALSE(materialize_demo_workspace(bad, (root / "demos").string(), &ws_out, &err));
    CHECK(err.find("safe relative path") != std::string::npos);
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
    // The demos are in the rail's Demos section.
    {
        float section[4] = {};
        REQUIRE(landing.item_rect("section:demos", section));
        ui.click_center(section, draw);
    }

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
    // The demos are in the rail's Demos section.
    {
        float section[4] = {};
        REQUIRE(landing.item_rect("section:demos", section));
        ui.click_center(section, draw);
    }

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

TEST_CASE("installed demos: receipts produce Projects rows and instrument search paths") {
    TempDir root("installed");
    caliper_host::DemoSpec spec;
    spec.id = "external-demo";
    spec.kind = "external";
    spec.title = "External Demo";
    spec.commit = "current-pin";
    spec.default_instrument = "model";
    caliper_host::DemoRunSpec run;
    run.id = "capture";
    run.script = "scripts/capture.py";
    run.instruments = {"model"};
    spec.runs = {run};
    auto demos = caliper_host::discover_external_demos(root.path.string(), {spec});
    REQUIRE(demos.size() == 1);
    CHECK(demos[0].status == "Not installed");
    CHECK_FALSE(demos[0].launchable);
    const auto demo_dir = root.path / spec.id;
    write_text_file(demo_dir / "demo.json", R"({"id":"external-demo","installed_commit":"current-pin","models_downloaded":false,"accepted_licenses":[]})");
#ifdef _WIN32
    write_text_file(demo_dir / "venv/Scripts/python.exe", "");
#else
    write_text_file(demo_dir / "venv/bin/python", "");
#endif
    write_text_file(demo_dir / "env.sh", "export HF_HOME='/models/hf'\nexport TORCH_HOME='/models/torch'\n");
    write_text_file(demo_dir / "repo/scripts/capture.py", "print('capture')\n");
    write_text_file(demo_dir / "repo/instruments/model/model.caliper.toml",
        "[instrument]\nid = 'test.external-model'\nname = 'Model'\nversion = '1.0.0'\nkind = 'blueprint'\ntag = 'Demo'\nblueprint = 'model.blueprint.toml'\n");
    write_text_file(demo_dir / "repo/instruments/model/model.blueprint.toml", "caliper_blueprint = 4\n");
    demos = caliper_host::discover_external_demos(root.path.string(), {spec});
    REQUIRE(demos.size() == 1);
    CHECK(demos[0].status == "Needs model download");
    CHECK(demos[0].launchable);
    CHECK(demos[0].environment[0] == std::make_pair(std::string("HF_HOME"), std::string("/models/hf")));
    CHECK(demos[0].part_names == std::vector<std::string>{"Model"});
    auto dirs = caliper_host::installed_demo_instrument_dirs(demos);
    REQUIRE(dirs.size() == 1);
    caliper_host::InstrumentLoader loader({}, (root.path / "data").string());
    CHECK(loader.scan(dirs) == 1);
    REQUIRE(loader.count() == 1);
    CHECK(loader.at(0).manifest.tag == "Demo");

    std::string workspace, error;
    REQUIRE_MESSAGE(materialize_demo_workspace(demos[0], (root.path / "workspaces").string(), &workspace, &error), error);
    check_bundled_digest(workspace, "instruments/model/model.caliper.toml");
    CHECK(fs::exists(fs::path(workspace) / "scripts/capture.py"));
    HeadlessLandingUi ui;
    LandingScreen landing;
    LandingScreen::Context context;
    LandingScreen::DemoEntry entry;
    entry.demo = demos[0];
    context.demos = {entry};
    std::vector<std::string> launches;
    context.launch_demo = [&](const auto& id) { launches.push_back(id); };
    auto draw = [&] { landing.draw(context); };
    for (int i = 0; i < 3; ++i) ui.frame(draw);
    // The demos are in the rail's Demos section.
    {
        float section[4] = {};
        REQUIRE(landing.item_rect("section:demos", section));
        ui.click_center(section, draw);
    }
    CHECK(landing.demo_rows() == std::vector<std::string>{spec.id});
    float rect[4] = {};
    REQUIRE(landing.item_rect("demo:" + spec.id, rect));
    ui.double_click_center(rect, draw);
    CHECK(launches == std::vector<std::string>{spec.id});
    write_text_file(demo_dir / "demo.json", R"({"id":"external-demo","installed_commit":"current-pin","models_downloaded":true,"accepted_licenses":[]})");
    CHECK(caliper_host::discover_external_demos(root.path.string(), {spec})[0].status == "Ready");
    // A receipt from the old pin cannot launch, and Projects exposes the update action.
    write_text_file(demo_dir / "demo.json", R"({"id":"external-demo","installed_commit":"old-pin","models_downloaded":true})");
    context.demos[0].demo = caliper_host::discover_external_demos(root.path.string(), {spec})[0];
    CHECK(context.demos[0].demo.status == "Update required");
    CHECK_FALSE(context.demos[0].demo.launchable);
    std::vector<std::string> updates;
    context.update_demo = [&](const auto& id) { updates.push_back(id); };
    ui.frame(draw);
    REQUIRE(landing.item_rect("demo:" + spec.id, rect));
    ui.double_click_center(rect, draw);
    CHECK(launches.size() == 1);
    REQUIRE(landing.item_rect("inspector:primary", rect));
    ui.click_center(rect, draw);
    CHECK(updates == std::vector<std::string>{spec.id});
    write_text_file(demo_dir / "demo.json", R"({"id":"external-demo","installed_commit":"current-pin","models_downloaded":true})");
    fs::remove(demo_dir / "repo/instruments/model/model.blueprint.toml");
    CHECK(caliper_host::discover_external_demos(root.path.string(), {spec})[0].status == "Update required");
    write_text_file(demo_dir / "repo/instruments/model/model.blueprint.toml", "caliper_blueprint = 4\n");
    fs::remove(demo_dir / "repo/scripts/capture.py");
    CHECK(caliper_host::discover_external_demos(root.path.string(), {spec})[0].status == "Update required");
    write_text_file(demo_dir / "repo/scripts/capture.py", "print('capture')\n");
    write_text_file(demo_dir / "repo/instruments/model/model.blueprint.toml",
        "caliper_blueprint = 4\n[[program]]\nid = 'model'\npiece = {from = 'workspace', name = 'stage', version = 1}\n");
    CHECK(caliper_host::discover_external_demos(root.path.string(), {spec})[0].status == "Update required");
    write_text_file(demo_dir / "repo/pieces/stage/1/piece.toml", "name = 'stage'\nversion = 1\n[ui]\nframe_ms = 16\n");
    CHECK(caliper_host::discover_external_demos(root.path.string(), {spec})[0].status == "Update required");
    write_text_file(demo_dir / "repo/pieces/stage/1/ui.luau", "return {}\n");
    CHECK(caliper_host::discover_external_demos(root.path.string(), {spec})[0].status == "Ready");
    write_text_file(demo_dir / "env.sh", "export HF_HOME=$(touch unsafe)\nexport TORCH_HOME='/models/torch'\n");
    CHECK_FALSE(caliper_host::discover_external_demos(root.path.string(), {spec})[0].launchable);
    CHECK(caliper_host::discover_external_demos(root.path.string(), {spec})[0].status == "Update required");
    fs::remove(demos[0].python);
    CHECK(caliper_host::discover_external_demos(root.path.string(), {spec})[0].status == "Update required");
}
