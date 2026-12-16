// Unit and offline integration tests for Demo Manager (`caliper demo`,
// src/host/cli_demo.h, src/host/cli_demo.cpp, and demo parsing in src/host/host_cli.h).
#include <doctest/doctest.h>

#include "cli_demo.h"
#include "cli_setup.h"
#include "env_gen.h"
#include "host_cli.h"
#include "net/json.h"
#include "test_proc.h"
#include "test_temp.h"

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#ifndef _WIN32
#include <unistd.h>
#endif

namespace fs = std::filesystem;
using namespace caliper_host;
using Command = CommandLine::Command;

namespace {

struct TempDir {
    fs::path path;
    explicit TempDir(const std::string& name)
        : path(caliper_test::unique_temp_path("caliper-demo-" + name)) {
        fs::create_directories(path);
    }
    ~TempDir() {
        std::error_code ec;
        fs::remove_all(path, ec);
    }
    std::string str(const std::string& sub) const { return (path / sub).string(); }
};

CommandLine parse(std::vector<const char*> args) {
    args.insert(args.begin(), "caliper");
    return parse_command_line(static_cast<int>(args.size()), args.data());
}

struct RunResult {
    int code = -1;
    std::string out;
    std::string err;
};

RunResult run_cli(const std::vector<const char*>& args, const CliContext& ctx) {
    const CommandLine cl = parse(args);
    REQUIRE_MESSAGE(cl.error.empty(), cl.error);
    std::ostringstream out, err;
    RunResult r;
    r.code = run_subcommand(cl, ctx, out, err);
    r.out = out.str();
    r.err = err.str();
    return r;
}

void write_text(const fs::path& p, const std::string& text) {
    fs::create_directories(p.parent_path());
    std::ofstream f(p, std::ios::binary | std::ios::trunc);
    REQUIRE(f.good());
    f << text;
}

std::string slurp(const fs::path& p) {
    std::ifstream f(p, std::ios::binary);
    std::ostringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

std::string trim_copy(const std::string& s) {
    size_t start = 0;
    while (start < s.size() && (s[start] == ' ' || s[start] == '\t' || s[start] == '\r' || s[start] == '\n')) {
        ++start;
    }
    size_t end = s.size();
    while (end > start && (s[end - 1] == ' ' || s[end - 1] == '\t' || s[end - 1] == '\r' || s[end - 1] == '\n')) {
        --end;
    }
    return s.substr(start, end - start);
}

#ifndef _WIN32

struct ScopedEnvVar {
    std::string name;
    bool had_value = false;
    std::string prev_value;

    explicit ScopedEnvVar(const char* key) : name(key) {
        if (const char* v = std::getenv(key)) {
            had_value = true;
            prev_value = v;
        }
    }
    void unset() { ::unsetenv(name.c_str()); }
    void set(const std::string& v) { ::setenv(name.c_str(), v.c_str(), 1); }
    ~ScopedEnvVar() {
        if (had_value) {
            ::setenv(name.c_str(), prev_value.c_str(), 1);
        } else {
            ::unsetenv(name.c_str());
        }
    }
};

bool is_exec_file(const fs::path& p) {
    std::error_code ec;
    return fs::is_regular_file(p, ec) && ::access(p.c_str(), X_OK) == 0;
}

std::string find_tool(const char* name, const std::vector<const char*>& fallbacks) {
    if (const char* path_env = std::getenv("PATH"); path_env && *path_env) {
        const std::string path(path_env);
        size_t at = 0;
        while (at <= path.size()) {
            size_t end = path.find(':', at);
            if (end == std::string::npos) end = path.size();
            const std::string dir = path.substr(at, end - at);
            if (!dir.empty()) {
                const fs::path cand = fs::path(dir) / name;
                if (is_exec_file(cand)) return cand.string();
            }
            if (end == path.size()) break;
            at = end + 1;
        }
    }
    for (const char* fb : fallbacks) {
        if (is_exec_file(fs::path(fb))) return fb;
    }
    return {};
}

std::string run_tool_checked(const std::string& exe,
                             const std::vector<std::string>& args,
                             const std::vector<std::string>& env_add = {}) {
    Proc p;
    REQUIRE_MESSAGE(p.start(exe, args, env_add), "failed to start " << exe);
    const int rc = p.wait();
    REQUIRE_MESSAGE(rc == 0, exe << " failed (exit " << rc << "):\n" << p.text);
    return p.text;
}

void build_pure_python_wheel(const std::string& python_exe,
                             const fs::path& wheel_path,
                             const std::string& pkg_name,
                             const std::string& version,
                             const std::string& init_code) {
    fs::create_directories(wheel_path.parent_path());
    static const char kMakeWheelPy[] =
        "import pathlib, sys, zipfile\n"
        "path = pathlib.Path(sys.argv[1])\n"
        "name, ver, code = sys.argv[2], sys.argv[3], sys.argv[4]\n"
        "dist_info = f'{name}-{ver}.dist-info'\n"
        "with zipfile.ZipFile(path, 'w') as zf:\n"
        "    zf.writestr(f'{name}/__init__.py', code)\n"
        "    zf.writestr(f'{dist_info}/METADATA', f'Metadata-Version: 2.1\\nName: {name}\\nVersion: {ver}\\n')\n"
        "    zf.writestr(f'{dist_info}/WHEEL', 'Wheel-Version: 1.0\\nGenerator: caliper-test\\nRoot-Is-Purelib: true\\nTag: py3-none-any\\n')\n"
        "    zf.writestr(f'{dist_info}/RECORD', '')\n";
    run_tool_checked(python_exe, {"-c", kMakeWheelPy, wheel_path.string(), pkg_name, version, init_code});
}

struct DemoFixture {
    TempDir tmp;
    fs::path repo_dir;
    fs::path runtime_dir;
    fs::path catalog_path;
    std::string git_exe;
    std::string uv_exe;
    std::string python_exe;
    std::string commit_a;

    explicit DemoFixture(const std::string& name)
        : tmp(name),
          repo_dir(tmp.path / "fixture-repo"),
          runtime_dir(tmp.path / "runtime"),
          catalog_path(tmp.path / "catalog.json") {
        git_exe = find_tool("git", {"/usr/bin/git", "/opt/homebrew/bin/git", "/usr/local/bin/git"});
        uv_exe = find_tool("uv", {"/opt/homebrew/bin/uv", "/usr/local/bin/uv"});
        python_exe = find_tool("python3", {"/opt/homebrew/bin/python3", "/usr/bin/python3", "/usr/local/bin/python3"});
        REQUIRE_MESSAGE(!git_exe.empty(), "git is required for offline demo tests");
        REQUIRE_MESSAGE(!uv_exe.empty(), "uv is required for offline demo tests");
        REQUIRE_MESSAGE(!python_exe.empty(), "python3 is required for offline demo tests");

        fs::create_directories(repo_dir);
        fs::create_directories(runtime_dir / "bin");
        fs::create_directories(runtime_dir / "wheels");

        // Place uv in <runtime_dir>/bin/uv and create an offline managed venv using local python3.
        fs::create_symlink(uv_exe, runtime_dir / "bin" / "uv");
        run_tool_checked(
            uv_exe,
            {"venv", "--python", python_exe, (runtime_dir / "venv").string()},
            {"UV_OFFLINE=1", "UV_PYTHON_INSTALL_DIR=" + (runtime_dir / "python").string()});

        // Build tiny pure-Python caliper wheel in <runtime_dir>/wheels/.
        build_pure_python_wheel(
            python_exe,
            runtime_dir / "wheels" / "caliper-0.1.0-py3-none-any.whl",
            "caliper",
            "0.1.0",
            "VALUE = 'caliper-fixture'\n");

        // Initialize local fixture git repository with commit A.
        const std::vector<std::string> git_env = {
            "GIT_CONFIG_NOSYSTEM=1",
            "GIT_AUTHOR_NAME=Caliper Test",
            "GIT_AUTHOR_EMAIL=test@caliper.invalid",
            "GIT_COMMITTER_NAME=Caliper Test",
            "GIT_COMMITTER_EMAIL=test@caliper.invalid",
        };
        run_tool_checked(git_exe, {"init", repo_dir.string()}, git_env);
        run_tool_checked(git_exe, {"-C", repo_dir.string(), "config", "commit.gpgsign", "false"}, git_env);
        run_tool_checked(git_exe, {"-C", repo_dir.string(), "config", "user.name", "Caliper Test"}, git_env);
        run_tool_checked(git_exe, {"-C", repo_dir.string(), "config", "user.email", "test@caliper.invalid"}, git_env);

        build_pure_python_wheel(
            python_exe,
            repo_dir / "dist" / "fixture_demo-0.1.0-py3-none-any.whl",
            "fixture_demo",
            "0.1.0",
            "VERSION = 'A'\n");
        write_text(repo_dir / "weights" / "model.bin", "weights-v1\n");

        run_tool_checked(git_exe, {"-C", repo_dir.string(), "add", "-A"}, git_env);
        run_tool_checked(git_exe, {"-C", repo_dir.string(), "commit", "-m", "Commit A"}, git_env);
        commit_a = trim_copy(run_tool_checked(git_exe, {"-C", repo_dir.string(), "rev-parse", "HEAD"}, git_env));
        REQUIRE(commit_a.size() == 40);

        write_catalog(commit_a, "dist/fixture_demo-0.1.0-py3-none-any.whl", "0.6.0");
    }

    std::string make_commit(const std::string& version,
                            const std::string& wheel_file,
                            const std::string& version_code,
                            const std::string& weights_content,
                            const std::string& message) {
        const std::vector<std::string> git_env = {
            "GIT_CONFIG_NOSYSTEM=1",
            "GIT_AUTHOR_NAME=Caliper Test",
            "GIT_AUTHOR_EMAIL=test@caliper.invalid",
            "GIT_COMMITTER_NAME=Caliper Test",
            "GIT_COMMITTER_EMAIL=test@caliper.invalid",
        };
        build_pure_python_wheel(
            python_exe,
            repo_dir / wheel_file,
            "fixture_demo",
            version,
            "VERSION = '" + version_code + "'\n");
        write_text(repo_dir / "weights" / "model.bin", weights_content);
        run_tool_checked(git_exe, {"-C", repo_dir.string(), "add", "-A"}, git_env);
        run_tool_checked(git_exe, {"-C", repo_dir.string(), "commit", "-m", message}, git_env);
        const std::string sha =
            trim_copy(run_tool_checked(git_exe, {"-C", repo_dir.string(), "rev-parse", "HEAD"}, git_env));
        REQUIRE(sha.size() == 40);
        return sha;
    }

    void write_catalog(const std::string& commit,
                       const std::string& wheel_rel,
                       const std::string& caliper_min,
                       const std::string& download_kind = "file") {
        using caliper_net::Json;
        Json mnist_dl = Json::object();
        mnist_dl.set("id", "mnist-dataset");
        mnist_dl.set("title", "MNIST Dataset");
        mnist_dl.set("kind", "torchvision");
        mnist_dl.set("source_repo", "torchvision.datasets.MNIST");
        mnist_dl.set("approximate_bytes", static_cast<std::uint64_t>(67000000ULL));
        mnist_dl.set("estimate", false);
        mnist_dl.set("size_source", "measured");
        mnist_dl.set("license", "CC-BY-SA-3.0");
        mnist_dl.set("gated", false);

        Json mnist = Json::object();
        mnist.set("id", "mnist");
        mnist.set("example_id", "ai.caliperapp.mnist");
        mnist.set("title", "MNIST Training");
        mnist.set("kind", "built in");
        mnist.set("summary", "Built-in MNIST training demo.");
        mnist.set("bundled_path", "examples/mnist");
        mnist.set("repository", "");
        mnist.set("commit", "");
        mnist.set("caliper_min", "0.6.0");
        mnist.set("python_version", "3.12");
        mnist.set("license", "Apache-2.0");
        mnist.set("install_args", Json::array());
        Json mnist_feats = Json::array();
        mnist_feats.push("examples");
        mnist.set("python_features", std::move(mnist_feats));
        Json mnist_dls = Json::array();
        mnist_dls.push(std::move(mnist_dl));
        mnist.set("downloads", std::move(mnist_dls));

        Json ext_dl = Json::object();
        if (download_kind == "diffusers") {
            ext_dl.set("id", "sd-v1-5-fp16");
            ext_dl.set("title", "Stable Diffusion 1.5 (fp16)");
            ext_dl.set("kind", "diffusers");
            ext_dl.set("source_repo", "stable-diffusion-v1-5/stable-diffusion-v1-5");
            ext_dl.set("approximate_bytes", static_cast<std::uint64_t>(2743164928ULL));
            ext_dl.set("estimate", false);
            ext_dl.set("size_source", "measured");
            ext_dl.set("license", "CreativeML OpenRAIL-M");
            ext_dl.set("gated", false);
        } else {
            ext_dl.set("id", "model.bin");
            ext_dl.set("title", "Fixture Weights");
            ext_dl.set("kind", download_kind);
            ext_dl.set("source_repo", "weights/model.bin");
            ext_dl.set("approximate_bytes", static_cast<std::uint64_t>(11ULL));
            ext_dl.set("estimate", false);
            ext_dl.set("size_source", "measured");
            ext_dl.set("license", "Custom-Weights-1.0");
            ext_dl.set("gated", false);
        }

        Json ext = Json::object();
        ext.set("id", "fixture-demo");
        ext.set("example_id", "ai.caliperapp.fixture-demo");
        ext.set("title", "Fixture Demo");
        ext.set("kind", "external");
        ext.set("summary", "Offline local git fixture demo.");
        ext.set("bundled_path", "");
        ext.set("repository", repo_dir.string());
        ext.set("commit", commit);
        ext.set("caliper_min", caliper_min);
        ext.set("python_version", "3.12");
        ext.set("license", "MIT");
        Json args = Json::array();
        args.push(wheel_rel);
        ext.set("install_args", std::move(args));
        ext.set("python_features", Json::array());
        Json ext_dls = Json::array();
        ext_dls.push(std::move(ext_dl));
        ext.set("downloads", std::move(ext_dls));

        Json demos = Json::array();
        demos.push(std::move(mnist));
        demos.push(std::move(ext));

        Json root = Json::object();
        root.set("schema_version", static_cast<std::int64_t>(1));
        root.set("demos", std::move(demos));
        write_text(catalog_path, root.dump() + "\n");
    }

    CliContext make_ctx(std::istream* input = nullptr, bool is_tty = false) const {
        CliContext ctx;
        ctx.caps = HostCaps{4, "0.6.0", {}, "", ""};
        ctx.setup_runtime_dir = runtime_dir.string();
        ctx.demo_catalog_path = catalog_path.string();
        ctx.input = input;
        ctx.input_is_tty = is_tty;
        return ctx;
    }
};

const caliper_net::Json* find_demo_json(const caliper_net::Json& root, const std::string& id) {
    const caliper_net::Json* demos = root.find("demos");
    if (!demos || !demos->is_array()) return nullptr;
    for (const caliper_net::Json& d : demos->items()) {
        if (const caliper_net::Json* did = d.find("id"); did && did->is_string() && did->as_string() == id) {
            return &d;
        }
    }
    return nullptr;
}

#endif  // _WIN32

}  // namespace

TEST_CASE("cli demo: installed instrument launch metadata comes from the registry") {
    std::vector<caliper_host::DemoSpec> catalog;
    std::string error;
    REQUIRE_MESSAGE(caliper_host::load_demo_catalog(&catalog, nullptr, &error), error);
    const auto* sd = caliper_host::find_demo_by_id(catalog, "stable-diffusion");
    REQUIRE(sd);
    CHECK(sd->default_instrument == "unet");
    REQUIRE(sd->runs.size() == 2);
    CHECK(sd->runs[0].instruments == std::vector<std::string>{"unet", "word_attribution"});
    CHECK(sd->runs[0].script == "scripts/capture.py");
    CHECK(sd->runs[0].args == std::vector<std::string>{"--with-daam", "--no-export"});
    CHECK(sd->runs[1].id == "finetune-1");
    CHECK(sd->runs[1].args == std::vector<std::string>{"--steps", "200", "--sample-every", "50"});
    for (const auto& demo : catalog) {
        for (const auto& run : demo.runs) {
            CHECK(run.fork_id.empty());
            CHECK(run.fork_step == 0);
            CHECK(run.fork_params_json == "{}");
        }
    }
    const auto* circuit = caliper_host::find_demo_by_id(catalog, "circuit-trace");
    REQUIRE(circuit);
    CHECK(circuit->runs.empty());
    CHECK_FALSE(circuit->launch_unavailable.empty());
}

TEST_CASE("cli demo: parses demo subcommands, flags, errors, usage, and Windows refusal") {
    const auto bare = parse({"demo"});
    CHECK(bare.error.empty());
    CHECK(bare.command == Command::Demo);
    CHECK(bare.operands.empty());
    CHECK_FALSE(bare.demo_json);
    CHECK_FALSE(bare.demo_accept_license);
    CHECK_FALSE(bare.demo_no_models);

    const auto listed = parse({"demo", "list", "--json"});
    CHECK(listed.error.empty());
    CHECK(listed.command == Command::Demo);
    CHECK(listed.operands == std::vector<std::string>{"list"});
    CHECK(listed.demo_json);

    const auto bare_json = parse({"demo", "--json"});
    CHECK(bare_json.error.empty());
    CHECK(bare_json.command == Command::Demo);
    CHECK(bare_json.demo_json);

    const auto inst = parse({"demo", "install", "circuit-trace", "--accept-license", "--no-models", "--json"});
    CHECK(inst.error.empty());
    CHECK(inst.command == Command::Demo);
    CHECK(inst.operands == std::vector<std::string>{"install", "circuit-trace"});
    CHECK(inst.demo_accept_license);
    CHECK(inst.demo_no_models);
    CHECK(inst.demo_json);

    const auto upd_all = parse({"demo", "update"});
    CHECK(upd_all.error.empty());
    CHECK(upd_all.operands == std::vector<std::string>{"update"});

    const auto upd_one = parse({"demo", "update", "circuit-trace", "--accept-license"});
    CHECK(upd_one.error.empty());
    CHECK(upd_one.operands == std::vector<std::string>{"update", "circuit-trace"});
    CHECK(upd_one.demo_accept_license);

    const auto rem = parse({"demo", "remove", "circuit-trace", "--json"});
    CHECK(rem.error.empty());
    CHECK(rem.operands == std::vector<std::string>{"remove", "circuit-trace"});
    CHECK(rem.demo_json);

    CHECK(parse({"demo", "--help"}).command == Command::Help);

    CHECK(parse({"demo", "bogus"}).error ==
          "unknown demo action: bogus (expected list, install, update or remove)");
    CHECK(parse({"demo", "list", "extra"}).error == "demo list takes no operands");
    CHECK(parse({"demo", "install"}).error == "demo install takes one demo id");
    CHECK(parse({"demo", "install", "a", "b"}).error == "demo install takes one demo id");
    CHECK(parse({"demo", "update", "a", "b"}).error == "demo update takes at most one demo id");
    CHECK(parse({"demo", "remove"}).error == "demo remove takes one demo id");
    CHECK(parse({"demo", "remove", "a", "b"}).error == "demo remove takes one demo id");

    CHECK(parse({"demo", "list", "--accept-license"}).error ==
          "--accept-license applies only to demo install and demo update");
    CHECK(parse({"demo", "list", "--no-models"}).error ==
          "--no-models applies only to demo install and demo update");
    CHECK(parse({"demo", "remove", "x", "--accept-license"}).error ==
          "--accept-license applies only to demo install and demo update");
    CHECK(parse({"demo", "remove", "x", "--no-models"}).error ==
          "--no-models applies only to demo install and demo update");

    CHECK(parse({"demo", "--accept-license=1"}).error == "--accept-license takes no value");
    CHECK(parse({"demo", "--no-models=1"}).error == "--no-models takes no value");
    CHECK(parse({"info", "--accept-license"}).error == "--accept-license applies only to demo");
    CHECK(parse({"info", "--no-models"}).error == "--no-models applies only to demo");
    CHECK(parse({"info", "--json"}).error == "--json applies only to setup and demo");
    CHECK(parse({"demo", "--instruments", "/x"}).error ==
          "--instruments applies only to starting the app, dev, list and shot");
    CHECK(parse({"demo", "--workspace", "/w"}).error ==
          "--workspace applies only to starting the app, dev, shot and list");
    CHECK(parse({"demo", "--api"}).error == "--api applies only to starting the app, dev and shot");

    CHECK(std::string(usage_text()).find("caliper demo [list | install <id> | update [<id>] | remove <id>]") !=
          std::string::npos);

    const char* win_msg = windows_unavailable(bare);
    REQUIRE(win_msg != nullptr);
    CHECK(std::string(win_msg) == "caliper demo");
    CHECK(std::string(windows_unavailable(inst)) == "caliper demo");
}

TEST_CASE("cli demo: format_demo_size and catalog loading priority") {
    CHECK(format_demo_size(0, false) == "0 B");
    CHECK(format_demo_size(0, true) == "0 B");
    CHECK(format_demo_size(512, false) == "512 B");
    CHECK(format_demo_size(1500, false) == "1.5 KB");
    CHECK(format_demo_size(67000000ULL, false) == "67 MB");
    CHECK(format_demo_size(14500000000ULL, true) == "~14.5 GB");
    CHECK(format_demo_size(2000000000ULL, true) == "~2 GB");
    CHECK(format_demo_size(999999999ULL, false) == "1 GB");

    TempDir t("catalog-loader");
    std::vector<DemoSpec> demos;
    std::string source;
    std::string err;

#ifndef _WIN32
    ScopedEnvVar env_cat(caliper_env::kDemoCatalog);
    env_cat.unset();
#endif

    // 4. Compiled-in fallback when no override, env, or resource demos.json exists.
    REQUIRE_MESSAGE(load_demo_catalog(&demos, &source, &err, "", t.str("no-res")), err);
    CHECK(source == "built-in");
    REQUIRE(demos.size() == 3);
    REQUIRE(find_demo_by_id(demos, "mnist") != nullptr);
    REQUIRE(find_demo_by_id(demos, "ai.caliperapp.mnist") != nullptr);
    CHECK(find_demo_by_id(demos, "ai.caliperapp.mnist")->id == "mnist");
    REQUIRE(find_demo_by_id(demos, "circuit-trace") != nullptr);
    REQUIRE(find_demo_by_id(demos, "ai.caliperapp.circuit-trace") != nullptr);
    CHECK(find_demo_by_id(demos, "ai.caliperapp.circuit-trace")->id == "circuit-trace");
    REQUIRE(find_demo_by_id(demos, "stable-diffusion") != nullptr);
    REQUIRE(find_demo_by_id(demos, "ai.caliperapp.stable-diffusion") != nullptr);
    CHECK(find_demo_by_id(demos, "ai.caliperapp.stable-diffusion")->id == "stable-diffusion");
    CHECK(find_demo_by_id(demos, "nonexistent") == nullptr);

    // 3. <resources_dir>/demos.json overrides compiled-in catalog.
    const fs::path res_dir = t.path / "res";
    write_text(
        res_dir / "demos.json",
        "{\"schema_version\":1,\"demos\":[{\"id\":\"res-demo\",\"title\":\"Res Demo\",\"kind\":\"built in\"}]}");
    REQUIRE_MESSAGE(load_demo_catalog(&demos, &source, &err, "", res_dir.string()), err);
    CHECK(source == (res_dir / "demos.json").string());
    REQUIRE(demos.size() == 1);
    CHECK(demos[0].id == "res-demo");

#ifndef _WIN32
    // 2. CALIPER_DEMO_CATALOG overrides resources demos.json.
    const fs::path env_json = t.path / "env_demos.json";
    write_text(
        env_json,
        "{\"schema_version\":1,\"demos\":[{\"id\":\"env-demo\",\"title\":\"Env Demo\",\"kind\":\"built in\"}]}");
    env_cat.set(env_json.string());
    REQUIRE_MESSAGE(load_demo_catalog(&demos, &source, &err, "", res_dir.string()), err);
    CHECK(source == env_json.string());
    REQUIRE(demos.size() == 1);
    CHECK(demos[0].id == "env-demo");
#endif

    // 1. Explicit override path overrides CALIPER_DEMO_CATALOG.
    const fs::path explicit_json = t.path / "explicit_demos.json";
    write_text(
        explicit_json,
        "{\"schema_version\":1,\"demos\":[{\"id\":\"explicit-demo\",\"title\":\"Explicit Demo\",\"kind\":\"built in\"}]}");
    REQUIRE_MESSAGE(load_demo_catalog(&demos, &source, &err, explicit_json.string(), res_dir.string()), err);
    CHECK(source == explicit_json.string());
    REQUIRE(demos.size() == 1);
    CHECK(demos[0].id == "explicit-demo");

    // Invalid catalog fails cleanly.
    const fs::path bad_json = t.path / "bad.json";
    write_text(bad_json, "{\"schema_version\":2,\"demos\":[]}");
    CHECK_FALSE(load_demo_catalog(&demos, &source, &err, bad_json.string(), ""));
    CHECK(err.find("schema_version 1") != std::string::npos);
}

#ifndef _WIN32

TEST_CASE("cli demo: offline install, license gating, pin checks, update, and clean removal") {
    ScopedEnvVar uv_offline("UV_OFFLINE");
    uv_offline.set("1");
    ScopedEnvVar git_nosys("GIT_CONFIG_NOSYSTEM");
    git_nosys.set("1");
    ScopedEnvVar env_cat(caliper_env::kDemoCatalog);
    env_cat.unset();

    DemoFixture fx("offline-lifecycle");

    // 1. List (text + JSON) shows built-in mnist and not-installed fixture-demo.
    {
        const CliContext ctx = fx.make_ctx();
        const RunResult r_text = run_cli({"demo", "list"}, ctx);
        CHECK(r_text.code == 0);
        CHECK(r_text.err.empty());
        CHECK(r_text.out.find("mnist") != std::string::npos);
        CHECK(r_text.out.find("built in") != std::string::npos);
        CHECK(r_text.out.find("fixture-demo") != std::string::npos);
        CHECK(r_text.out.find("not installed") != std::string::npos);

        const RunResult r_json = run_cli({"demo", "list", "--json"}, ctx);
        CHECK(r_json.code == 0);
        CHECK(r_json.err.empty());
        caliper_net::Json j;
        std::string parse_err;
        REQUIRE_MESSAGE(caliper_net::Json::parse(r_json.out.data(), r_json.out.size(), &j, &parse_err), parse_err);
        CHECK(j.find("demos_dir")->as_string() == (fx.runtime_dir / "demos").string());
        const caliper_net::Json* m = find_demo_json(j, "mnist");
        const caliper_net::Json* d = find_demo_json(j, "fixture-demo");
        REQUIRE(m != nullptr);
        REQUIRE(d != nullptr);
        CHECK(m->find("status")->as_string() == "built in");
        CHECK(d->find("status")->as_string() == "not installed");
        CHECK(d->find("pinned_commit")->as_string() == fx.commit_a);
        CHECK(d->find("installed_commit")->as_string().empty());

        // Built-in and unknown demo refusals.
        const RunResult r_builtin = run_cli({"demo", "install", "mnist", "--accept-license"}, ctx);
        CHECK(r_builtin.code == 1);
        CHECK(r_builtin.err ==
              "caliper: demo 'mnist' is built into Caliper App; run 'caliper setup examples' for its Python dependencies\n");
        CHECK(run_cli({"demo", "remove", "mnist"}, ctx).code == 1);
        CHECK(run_cli({"demo", "update", "mnist"}, ctx).code == 1);
        CHECK(run_cli({"demo", "install", "unknown-demo", "--accept-license"}, ctx).code == 1);
        CHECK(run_cli({"demo", "remove", "fixture-demo"}, ctx).code == 1);
        CHECK(run_cli({"demo", "update", "fixture-demo"}, ctx).code == 1);
    }

    // 2. License refusal: non-TTY without --accept-license and interactive TTY answering "n".
    {
        const CliContext non_tty = fx.make_ctx(nullptr, false);
        const RunResult r_nontty = run_cli({"demo", "install", "fixture-demo"}, non_tty);
        CHECK(r_nontty.code == 1);
        CHECK(r_nontty.err.find("requires license acceptance (MIT, Custom-Weights-1.0)") != std::string::npos);
        CHECK(r_nontty.err.find("--accept-license") != std::string::npos);
        CHECK_FALSE(fs::exists(fx.runtime_dir / "demos"));

        std::istringstream no_in("n\n");
        const CliContext tty_no = fx.make_ctx(&no_in, true);
        const RunResult r_no = run_cli({"demo", "install", "fixture-demo"}, tty_no);
        CHECK(r_no.code == 1);
        CHECK(r_no.out == "Accept license (MIT, Custom-Weights-1.0) for Fixture Demo? [y/N]: ");
        CHECK(r_no.err.find("license not accepted") != std::string::npos);
        CHECK_FALSE(fs::exists(fx.runtime_dir / "demos"));
    }

    // 3. Pin mismatch: nonexistent commit and caliper_min > host version both fail with zero leftovers.
    {
        fx.write_catalog("deadbeefdeadbeefdeadbeefdeadbeefdeadbeef",
                         "dist/fixture_demo-0.1.0-py3-none-any.whl",
                         "0.6.0");
        const CliContext ctx = fx.make_ctx();
        const RunResult r_bad_commit = run_cli({"demo", "install", "fixture-demo", "--accept-license"}, ctx);
        CHECK(r_bad_commit.code == 1);
        CHECK(r_bad_commit.err.find("commit pin mismatch") != std::string::npos);
        CHECK_FALSE(fs::exists(fx.runtime_dir / "demos"));

        fx.write_catalog(fx.commit_a, "dist/fixture_demo-0.1.0-py3-none-any.whl", "99.0.0");
        const RunResult r_bad_ver = run_cli({"demo", "install", "fixture-demo", "--accept-license"}, ctx);
        CHECK(r_bad_ver.code == 1);
        CHECK(r_bad_ver.err.find("requires host compatibility version 99.0.0") != std::string::npos);
        CHECK_FALSE(fs::exists(fx.runtime_dir / "demos"));

        // Restore valid commit A catalog.
        fx.write_catalog(fx.commit_a, "dist/fixture_demo-0.1.0-py3-none-any.whl", "0.6.0");
    }

    // 4a. Install via interactive "y" (matching by example_id!).
    const fs::path demo_dir = fx.runtime_dir / "demos" / "fixture-demo";
    {
        std::istringstream yes_in("y\n");
        const CliContext ctx = fx.make_ctx(&yes_in, true);
        const RunResult r_inst = run_cli({"demo", "install", "ai.caliperapp.fixture-demo"}, ctx);
        REQUIRE_MESSAGE(r_inst.code == 0, "stderr:\n" << r_inst.err << "\nstdout:\n" << r_inst.out);
        CHECK(r_inst.out.find("Accept license (MIT, Custom-Weights-1.0) for Fixture Demo? [y/N]: ") !=
              std::string::npos);

        // The install compiled bytecode (uv does not by default). This check runs before any import below,
        // because an import by python without PYTHONDONTWRITEBYTECODE would write the files itself.
        {
            std::error_code ec;
            std::size_t pyc_count = 0;
            for (const fs::path& pkg : {std::string("fixture_demo"), std::string("caliper")}) {
                for (fs::recursive_directory_iterator it(demo_dir / "venv" / "lib", ec), end; !ec && it != end;
                     it.increment(ec)) {
                    if (it->path().extension() == ".pyc" && it->path().string().find("/site-packages/" + pkg.string() + "/") != std::string::npos)
                        ++pyc_count;
                }
            }
            CHECK_MESSAGE(pyc_count >= 2, "installed demo packages have no compiled bytecode");
        }

        // Verify repo commit, venv imports, copied model file, env.sh, and demo.json.
        const std::string py_out = trim_copy(run_tool_checked(
            (demo_dir / "venv" / "bin" / "python").string(),
            {"-c", "import caliper, fixture_demo; print(caliper.VALUE + ':' + fixture_demo.VERSION)"}));
        CHECK(py_out == "caliper-fixture:A");
        CHECK(slurp(demo_dir / "models" / "model.bin") == "weights-v1\n");

        const std::string env_sh = slurp(demo_dir / "env.sh");
        CHECK(env_sh.find("HF_HOME='" + (demo_dir / "models" / "hf").string() + "'") != std::string::npos);
        CHECK(env_sh.find("TORCH_HOME='" + (demo_dir / "models" / "torch").string() + "'") != std::string::npos);
        CHECK(env_sh.find("VIRTUAL_ENV='" + (demo_dir / "venv").string() + "'") != std::string::npos);

        caliper_net::Json receipt;
        std::string perr;
        const std::string receipt_raw = slurp(demo_dir / "demo.json");
        REQUIRE_MESSAGE(caliper_net::Json::parse(receipt_raw.data(), receipt_raw.size(), &receipt, &perr), perr);
        CHECK(receipt.find("id")->as_string() == "fixture-demo");
        CHECK(receipt.find("installed_commit")->as_string() == fx.commit_a);
        CHECK(receipt.find("pinned_commit")->as_string() == fx.commit_a);
        CHECK(receipt.find("models_downloaded")->as_bool());
        CHECK(receipt.find("hf_home")->as_string() == (demo_dir / "models" / "hf").string());
        CHECK(receipt.find("torch_home")->as_string() == (demo_dir / "models" / "torch").string());

        // demo list --json reports "installed".
        const RunResult r_list = run_cli({"demo", "list", "--json"}, ctx);
        REQUIRE(r_list.code == 0);
        caliper_net::Json lj;
        REQUIRE_MESSAGE(caliper_net::Json::parse(r_list.out.data(), r_list.out.size(), &lj, &perr), perr);
        const caliper_net::Json* d = find_demo_json(lj, "fixture-demo");
        REQUIRE(d != nullptr);
        CHECK(d->find("status")->as_string() == "installed");
        CHECK(d->find("installed_commit")->as_string() == fx.commit_a);
        CHECK(d->find("pinned_commit")->as_string() == fx.commit_a);
        CHECK(d->find("models_downloaded")->as_bool());
    }

    // 4b. Test --no-models install (after clean remove).
    {
        const CliContext ctx = fx.make_ctx();
        REQUIRE(run_cli({"demo", "remove", "fixture-demo"}, ctx).code == 0);
        CHECK_FALSE(fs::exists(fx.runtime_dir / "demos"));

        const RunResult r_nomod =
            run_cli({"demo", "install", "fixture-demo", "--accept-license", "--no-models", "--json"}, ctx);
        REQUIRE_MESSAGE(r_nomod.code == 0, r_nomod.err);
        CHECK_FALSE(fs::exists(demo_dir / "models" / "model.bin"));

        caliper_net::Json j;
        std::string perr;
        REQUIRE_MESSAGE(caliper_net::Json::parse(r_nomod.out.data(), r_nomod.out.size(), &j, &perr), perr);
        CHECK(j.find("status")->as_string() == "installed");
        CHECK_FALSE(j.find("models_downloaded")->as_bool());

        const RunResult r_list = run_cli({"demo", "list", "--json"}, ctx);
        REQUIRE(r_list.code == 0);
        caliper_net::Json lj;
        REQUIRE_MESSAGE(caliper_net::Json::parse(r_list.out.data(), r_list.out.size(), &lj, &perr), perr);
        const caliper_net::Json* d = find_demo_json(lj, "fixture-demo");
        REQUIRE(d != nullptr);
        CHECK(d->find("status")->as_string() == "installed");
        CHECK_FALSE(d->find("models_downloaded")->as_bool());
    }

    // 5. Commit B -> "update available", then `caliper demo update` moves to B and syncs venv + models.
    {
        const CliContext ctx = fx.make_ctx();
        REQUIRE(run_cli({"demo", "remove", "fixture-demo"}, ctx).code == 0);
        REQUIRE(run_cli({"demo", "install", "fixture-demo", "--accept-license"}, ctx).code == 0);
        CHECK(slurp(demo_dir / "models" / "model.bin") == "weights-v1\n");

        const std::string commit_b = fx.make_commit(
            "0.2.0", "dist/fixture_demo-0.2.0-py3-none-any.whl", "B", "weights-v2\n", "Commit B");
        REQUIRE(commit_b != fx.commit_a);
        fx.write_catalog(commit_b, "dist/fixture_demo-0.2.0-py3-none-any.whl", "0.6.0");

        // demo list --json reports "update available" with installed_commit == A, pinned_commit == B.
        const RunResult r_avail = run_cli({"demo", "list", "--json"}, ctx);
        REQUIRE(r_avail.code == 0);
        caliper_net::Json aj;
        std::string perr;
        REQUIRE_MESSAGE(caliper_net::Json::parse(r_avail.out.data(), r_avail.out.size(), &aj, &perr), perr);
        const caliper_net::Json* d_avail = find_demo_json(aj, "fixture-demo");
        REQUIRE(d_avail != nullptr);
        CHECK(d_avail->find("status")->as_string() == "update available");
        CHECK(d_avail->find("installed_commit")->as_string() == fx.commit_a);
        CHECK(d_avail->find("pinned_commit")->as_string() == commit_b);

        // Run update (no --accept-license needed since license was already accepted at install).
        const RunResult r_upd = run_cli({"demo", "update", "fixture-demo"}, ctx);
        REQUIRE_MESSAGE(r_upd.code == 0, "stderr:\n" << r_upd.err << "\nstdout:\n" << r_upd.out);

        const std::string py_out_b = trim_copy(run_tool_checked(
            (demo_dir / "venv" / "bin" / "python").string(),
            {"-c", "import caliper, fixture_demo; print(caliper.VALUE + ':' + fixture_demo.VERSION)"}));
        CHECK(py_out_b == "caliper-fixture:B");
        CHECK(slurp(demo_dir / "models" / "model.bin") == "weights-v2\n");

        const RunResult r_after = run_cli({"demo", "list", "--json"}, ctx);
        REQUIRE(r_after.code == 0);
        caliper_net::Json bj;
        REQUIRE_MESSAGE(caliper_net::Json::parse(r_after.out.data(), r_after.out.size(), &bj, &perr), perr);
        const caliper_net::Json* d_after = find_demo_json(bj, "fixture-demo");
        REQUIRE(d_after != nullptr);
        CHECK(d_after->find("status")->as_string() == "installed");
        CHECK(d_after->find("installed_commit")->as_string() == commit_b);
        CHECK(d_after->find("pinned_commit")->as_string() == commit_b);
        CHECK(d_after->find("models_downloaded")->as_bool());

        // `caliper demo update` (no id) when all demos are up to date exits 0.
        const RunResult r_noop = run_cli({"demo", "update"}, ctx);
        CHECK(r_noop.code == 0);
        CHECK(r_noop.out.find("up to date") != std::string::npos);

        // Commit C updated via bare `caliper demo update --json`.
        const std::string commit_c = fx.make_commit(
            "0.3.0", "dist/fixture_demo-0.3.0-py3-none-any.whl", "C", "weights-v3\n", "Commit C");
        fx.write_catalog(commit_c, "dist/fixture_demo-0.3.0-py3-none-any.whl", "0.6.0");
        const RunResult r_upd_all = run_cli({"demo", "update", "--json"}, ctx);
        REQUIRE_MESSAGE(r_upd_all.code == 0, r_upd_all.err);
        caliper_net::Json uj;
        REQUIRE_MESSAGE(caliper_net::Json::parse(r_upd_all.out.data(), r_upd_all.out.size(), &uj, &perr), perr);
        REQUIRE(uj.find("updated") != nullptr);
        REQUIRE(uj.find("updated")->size() == 1);
        CHECK(uj.find("updated")->at(0).find("installed_commit")->as_string() == commit_c);
    }

    // 6. Remove leaves zero files or directories behind under <runtime_dir>/demos.
    {
        const CliContext ctx = fx.make_ctx();
        const RunResult r_rm = run_cli({"demo", "remove", "fixture-demo"}, ctx);
        CHECK(r_rm.code == 0);
        CHECK(r_rm.err.empty());
        CHECK_FALSE(fs::exists(demo_dir));
        CHECK_FALSE(fs::exists(fx.runtime_dir / "demos"));

        const RunResult r_rm2 = run_cli({"demo", "remove", "fixture-demo"}, ctx);
        CHECK(r_rm2.code == 1);
        CHECK(r_rm2.err == "caliper: demo 'fixture-demo' is not installed\n");
    }
}

TEST_CASE("cli demo: diffusers download defers to first run and preserves models_downloaded across update") {
    ScopedEnvVar uv_offline("UV_OFFLINE");
    uv_offline.set("1");
    ScopedEnvVar git_nosys("GIT_CONFIG_NOSYSTEM");
    git_nosys.set("1");
    ScopedEnvVar env_cat(caliper_env::kDemoCatalog);
    env_cat.unset();

    DemoFixture fx("offline-diffusers");
    fx.write_catalog(fx.commit_a, "dist/fixture_demo-0.1.0-py3-none-any.whl", "0.6.0", "diffusers");
    const fs::path demo_dir = fx.runtime_dir / "demos" / "fixture-demo";
    const CliContext ctx = fx.make_ctx();

    // 1. Install WITHOUT --no-models succeeds, skips eager download, and writes models_downloaded=false.
    {
        const RunResult r_inst = run_cli({"demo", "install", "fixture-demo", "--accept-license", "--json"}, ctx);
        REQUIRE_MESSAGE(r_inst.code == 0, "stderr:\n" << r_inst.err << "\nstdout:\n" << r_inst.out);
        CHECK(r_inst.err.empty());

        caliper_net::Json j;
        std::string perr;
        REQUIRE_MESSAGE(caliper_net::Json::parse(r_inst.out.data(), r_inst.out.size(), &j, &perr), perr);
        CHECK(j.find("status")->as_string() == "installed");
        CHECK(j.find("installed_commit")->as_string() == fx.commit_a);
        CHECK_FALSE(j.find("models_downloaded")->as_bool());

        caliper_net::Json receipt;
        const std::string receipt_raw = slurp(demo_dir / "demo.json");
        REQUIRE_MESSAGE(caliper_net::Json::parse(receipt_raw.data(), receipt_raw.size(), &receipt, &perr), perr);
        CHECK_FALSE(receipt.find("models_downloaded")->as_bool());
        CHECK(fs::is_directory(demo_dir / "models" / "hf"));
        CHECK(fs::is_empty(demo_dir / "models" / "hf"));
        CHECK(fs::is_directory(demo_dir / "models" / "torch"));
        CHECK(fs::is_empty(demo_dir / "models" / "torch"));

        const std::string py_out = trim_copy(run_tool_checked(
            (demo_dir / "venv" / "bin" / "python").string(),
            {"-c", "import caliper, fixture_demo; print(caliper.VALUE + ':' + fixture_demo.VERSION)"}));
        CHECK(py_out == "caliper-fixture:A");
    }

    // 2. Update before first run keeps models_downloaded=false.
    const std::string commit_b = fx.make_commit(
        "0.2.0", "dist/fixture_demo-0.2.0-py3-none-any.whl", "B", "weights-v2\n", "Commit B");
    fx.write_catalog(commit_b, "dist/fixture_demo-0.2.0-py3-none-any.whl", "0.6.0", "diffusers");
    {
        const RunResult r_upd = run_cli({"demo", "update", "fixture-demo", "--json"}, ctx);
        REQUIRE_MESSAGE(r_upd.code == 0, "stderr:\n" << r_upd.err << "\nstdout:\n" << r_upd.out);

        caliper_net::Json j;
        std::string perr;
        REQUIRE_MESSAGE(caliper_net::Json::parse(r_upd.out.data(), r_upd.out.size(), &j, &perr), perr);
        CHECK(j.find("installed_commit")->as_string() == commit_b);
        CHECK_FALSE(j.find("models_downloaded")->as_bool());
    }

    // 3. Simulate first-run completion marking models_downloaded=true in demo.json, then update to commit C.
    {
        caliper_net::Json receipt;
        std::string perr;
        const std::string receipt_raw = slurp(demo_dir / "demo.json");
        REQUIRE_MESSAGE(caliper_net::Json::parse(receipt_raw.data(), receipt_raw.size(), &receipt, &perr), perr);
        receipt.set("models_downloaded", true);
        write_text(demo_dir / "demo.json", receipt.dump() + "\n");

        const std::string commit_c = fx.make_commit(
            "0.3.0", "dist/fixture_demo-0.3.0-py3-none-any.whl", "C", "weights-v3\n", "Commit C");
        fx.write_catalog(commit_c, "dist/fixture_demo-0.3.0-py3-none-any.whl", "0.6.0", "diffusers");

        const RunResult r_upd = run_cli({"demo", "update", "fixture-demo", "--json"}, ctx);
        REQUIRE_MESSAGE(r_upd.code == 0, "stderr:\n" << r_upd.err << "\nstdout:\n" << r_upd.out);

        caliper_net::Json j;
        REQUIRE_MESSAGE(caliper_net::Json::parse(r_upd.out.data(), r_upd.out.size(), &j, &perr), perr);
        CHECK(j.find("installed_commit")->as_string() == commit_c);
        CHECK(j.find("models_downloaded")->as_bool());

        caliper_net::Json updated_receipt;
        const std::string updated_raw = slurp(demo_dir / "demo.json");
        REQUIRE_MESSAGE(
            caliper_net::Json::parse(updated_raw.data(), updated_raw.size(), &updated_receipt, &perr), perr);
        CHECK(updated_receipt.find("models_downloaded")->as_bool());

        const RunResult r_list = run_cli({"demo", "list", "--json"}, ctx);
        REQUIRE(r_list.code == 0);
        caliper_net::Json lj;
        REQUIRE_MESSAGE(caliper_net::Json::parse(r_list.out.data(), r_list.out.size(), &lj, &perr), perr);
        const caliper_net::Json* d = find_demo_json(lj, "fixture-demo");
        REQUIRE(d != nullptr);
        CHECK(d->find("status")->as_string() == "installed");
        CHECK(d->find("installed_commit")->as_string() == commit_c);
        CHECK(d->find("models_downloaded")->as_bool());
    }

    // 4. Remove leaves zero files behind.
    {
        const RunResult r_rm = run_cli({"demo", "remove", "fixture-demo"}, ctx);
        CHECK(r_rm.code == 0);
        CHECK(r_rm.err.empty());
        CHECK_FALSE(fs::exists(demo_dir));
        CHECK_FALSE(fs::exists(fx.runtime_dir / "demos"));
    }

    // 5. Unknown download kind still fails install cleanly with zero files left behind.
    {
        fx.write_catalog(fx.commit_a, "dist/fixture_demo-0.1.0-py3-none-any.whl", "0.6.0", "s3");
        const RunResult r_bad = run_cli({"demo", "install", "fixture-demo", "--accept-license"}, ctx);
        CHECK(r_bad.code == 1);
        CHECK(r_bad.err.find("unsupported download kind 's3'") != std::string::npos);
        CHECK_FALSE(fs::exists(fx.runtime_dir / "demos"));
    }
}

TEST_CASE("cli demo: caliper demo runs as a process with offline local fixture") {
    const char* exe = std::getenv(caliper_env::kTestCaliperExe);
    if (!exe || !*exe) {
        MESSAGE("CALIPER_TEST_CALIPER_EXE is not set: run the ctest entry caliper_cli_demo");
        return;
    }

    DemoFixture fx("subprocess");
    const std::vector<std::string> base_env = {
        std::string(caliper_env::kDataDir) + "=" + fx.runtime_dir.string(),
        std::string(caliper_env::kDemoCatalog) + "=" + fx.catalog_path.string(),
        "UV_OFFLINE=1",
        "GIT_CONFIG_NOSYSTEM=1",
    };

    auto run_caliper = [&](const std::vector<std::string>& args) {
        int out_fds[2] = {-1, -1};
        int err_fds[2] = {-1, -1};
        REQUIRE(::pipe(out_fds) == 0);
        REQUIRE(::pipe(err_fds) == 0);

        posix_spawn_file_actions_t fa;
        REQUIRE(::posix_spawn_file_actions_init(&fa) == 0);
        REQUIRE(::posix_spawn_file_actions_addopen(&fa, STDIN_FILENO, "/dev/null", O_RDONLY, 0) == 0);
        REQUIRE(::posix_spawn_file_actions_adddup2(&fa, out_fds[1], STDOUT_FILENO) == 0);
        REQUIRE(::posix_spawn_file_actions_adddup2(&fa, err_fds[1], STDERR_FILENO) == 0);
        REQUIRE(::posix_spawn_file_actions_addclose(&fa, out_fds[0]) == 0);
        REQUIRE(::posix_spawn_file_actions_addclose(&fa, err_fds[0]) == 0);

        std::vector<std::string> argv_s = {exe};
        argv_s.insert(argv_s.end(), args.begin(), args.end());
        std::vector<char*> argv;
        for (auto& a : argv_s) argv.push_back(a.data());
        argv.push_back(nullptr);

        std::vector<std::string> env_s;
        auto name_of = [](const std::string& kv) { return kv.substr(0, kv.find('=')); };
        for (char** e = environ; *e; ++e) {
            const std::string kv(*e);
            bool replaced = false;
            for (const auto& a : base_env) {
                if (name_of(a) == name_of(kv)) replaced = true;
            }
            if (!replaced) env_s.push_back(kv);
        }
        env_s.insert(env_s.end(), base_env.begin(), base_env.end());
        std::vector<char*> envp;
        for (auto& e : env_s) envp.push_back(e.data());
        envp.push_back(nullptr);

        pid_t pid = -1;
        const int spawn_rc = ::posix_spawn(&pid, exe, &fa, nullptr, argv.data(), envp.data());
        ::posix_spawn_file_actions_destroy(&fa);
        ::close(out_fds[1]);
        ::close(err_fds[1]);
        REQUIRE(spawn_rc == 0);

        ::fcntl(out_fds[0], F_SETFL, ::fcntl(out_fds[0], F_GETFL) | O_NONBLOCK);
        ::fcntl(err_fds[0], F_SETFL, ::fcntl(err_fds[0], F_GETFL) | O_NONBLOCK);

        RunResult r;
        // Reads both pipes until both close, or until the child exited: a process that it started
        // can keep a pipe open after the exit.
        int status = 0;
        bool reaped = false;
        while ((out_fds[0] >= 0 || err_fds[0] >= 0) && !reaped) {
            reaped = ::waitpid(pid, &status, WNOHANG) == pid;
            struct pollfd pfds[2]{};
            int i_out = -1;
            int i_err = -1;
            nfds_t nfd = 0;
            if (out_fds[0] >= 0) {
                i_out = static_cast<int>(nfd);
                pfds[nfd++] = {out_fds[0], POLLIN, 0};
            }
            if (err_fds[0] >= 0) {
                i_err = static_cast<int>(nfd);
                pfds[nfd++] = {err_fds[0], POLLIN, 0};
            }
            if (::poll(pfds, nfd, reaped ? 0 : 25) <= 0) continue;   // a poll slice
            auto drain = [](int& fd, std::string& dst) {
                char buf[4096];
                for (;;) {
                    const ssize_t n = ::read(fd, buf, sizeof(buf));
                    if (n > 0) {
                        dst.append(buf, static_cast<size_t>(n));
                    } else if (n == 0) {
                        ::close(fd);
                        fd = -1;
                        return;
                    } else {
                        return;
                    }
                }
            };
            if (i_out >= 0 && (pfds[i_out].revents & (POLLIN | POLLHUP | POLLERR))) drain(out_fds[0], r.out);
            if (i_err >= 0 && (pfds[i_err].revents & (POLLIN | POLLHUP | POLLERR))) drain(err_fds[0], r.err);
        }
        if (out_fds[0] >= 0) ::close(out_fds[0]);
        if (err_fds[0] >= 0) ::close(err_fds[0]);
        if (!reaped) ::waitpid(pid, &status, 0);
        r.code = WIFEXITED(status) ? WEXITSTATUS(status) : -1;
        return r;
    };

    // 1. list --json shows not installed.
    {
        const RunResult r = run_caliper({"demo", "list", "--json"});
        REQUIRE_MESSAGE(r.code == 0, r.err << "\n" << r.out);
        CHECK(r.err.empty());
        caliper_net::Json j;
        std::string perr;
        REQUIRE_MESSAGE(caliper_net::Json::parse(r.out.data(), r.out.size(), &j, &perr), perr << "\noutput:\n" << r.out);
        const caliper_net::Json* d = find_demo_json(j, "fixture-demo");
        REQUIRE(d != nullptr);
        CHECK(d->find("status")->as_string() == "not installed");
    }

    // 2. Non-TTY license refusal leaves zero files behind.
    {
        const RunResult r = run_caliper({"demo", "install", "fixture-demo"});
        CHECK(r.code == 1);
        CHECK(r.out.empty());
        CHECK(r.err.find("requires license acceptance") != std::string::npos);
        CHECK_FALSE(fs::exists(fx.runtime_dir / "demos"));
    }

    // 3. Install with --accept-license --json succeeds and installs wheels + models.
    const fs::path demo_dir = fx.runtime_dir / "demos" / "fixture-demo";
    {
        const RunResult r = run_caliper({"demo", "install", "fixture-demo", "--accept-license", "--json"});
        REQUIRE_MESSAGE(r.code == 0, r.err << "\n" << r.out);
        CHECK(r.err.empty());
        caliper_net::Json j;
        std::string perr;
        REQUIRE_MESSAGE(caliper_net::Json::parse(r.out.data(), r.out.size(), &j, &perr), perr << "\noutput:\n" << r.out);
        CHECK(j.find("status")->as_string() == "installed");
        CHECK(j.find("installed_commit")->as_string() == fx.commit_a);
        CHECK(j.find("models_downloaded")->as_bool());
        CHECK(slurp(demo_dir / "models" / "model.bin") == "weights-v1\n");
    }

    // 4. Commit B triggers "update available", and `caliper demo update` updates to commit B.
    const std::string commit_b = fx.make_commit(
        "0.2.0", "dist/fixture_demo-0.2.0-py3-none-any.whl", "B", "weights-v2\n", "Commit B");
    fx.write_catalog(commit_b, "dist/fixture_demo-0.2.0-py3-none-any.whl", "0.6.0");
    {
        const RunResult r = run_caliper({"demo", "list", "--json"});
        REQUIRE_MESSAGE(r.code == 0, r.err << "\n" << r.out);
        CHECK(r.err.empty());
        caliper_net::Json j;
        std::string perr;
        REQUIRE_MESSAGE(caliper_net::Json::parse(r.out.data(), r.out.size(), &j, &perr), perr);
        const caliper_net::Json* d = find_demo_json(j, "fixture-demo");
        REQUIRE(d != nullptr);
        CHECK(d->find("status")->as_string() == "update available");
        CHECK(d->find("installed_commit")->as_string() == fx.commit_a);
        CHECK(d->find("pinned_commit")->as_string() == commit_b);
    }
    {
        const RunResult r = run_caliper({"demo", "update", "fixture-demo"});
        REQUIRE_MESSAGE(r.code == 0, r.err << "\n" << r.out);
        const std::string py_out = trim_copy(run_tool_checked(
            (demo_dir / "venv" / "bin" / "python").string(),
            {"-c", "import caliper, fixture_demo; print(caliper.VALUE + ':' + fixture_demo.VERSION)"}));
        CHECK(py_out == "caliper-fixture:B");
        CHECK(slurp(demo_dir / "models" / "model.bin") == "weights-v2\n");
    }

    // 5. Remove exits 0 and removes <runtime_dir>/demos completely.
    {
        const RunResult r = run_caliper({"demo", "remove", "fixture-demo"});
        REQUIRE_MESSAGE(r.code == 0, r.err << "\n" << r.out);
        CHECK_FALSE(fs::exists(demo_dir));
        CHECK_FALSE(fs::exists(fx.runtime_dir / "demos"));
    }
}

#endif  // _WIN32
