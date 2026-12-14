// Unit tests for `caliper setup` (src/host/cli_setup.h, src/host/cli_setup.cpp,
// and setup parsing in src/host/host_cli.h).
#include <doctest/doctest.h>

#include "../app_paths.h"
#include "cli_setup.h"
#include "host_cli.h"
#include "net/json.h"
#include "test_temp.h"

#include <algorithm>
#include <cstdio>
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
        : path(caliper_test::unique_temp_path("caliper-setup-" + name)) {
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

void write_text(const fs::path& p, const std::string& text, bool executable = false) {
    fs::create_directories(p.parent_path());
    {
        std::ofstream f(p, std::ios::binary | std::ios::trunc);
        REQUIRE(f.good());
        f << text;
    }
    if (executable) {
        fs::permissions(p, fs::perms::owner_all);
    }
}

std::vector<std::string> read_lines(const fs::path& p) {
    std::vector<std::string> lines;
    std::ifstream f(p);
    std::string line;
    while (std::getline(f, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        lines.push_back(line);
    }
    return lines;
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
#endif

}  // namespace

TEST_CASE("cli setup: parses setup subcommand, flags, operands and errors") {
    const auto bare = parse({"setup"});
    CHECK(bare.error.empty());
    CHECK(bare.command == Command::Setup);
    CHECK_FALSE(bare.setup_list);
    CHECK_FALSE(bare.setup_python);
    CHECK_FALSE(bare.setup_json);
    CHECK(bare.operands.empty());

    const auto listed = parse({"setup", "--list"});
    CHECK(listed.error.empty());
    CHECK(listed.command == Command::Setup);
    CHECK(listed.setup_list);
    CHECK_FALSE(listed.setup_json);
    CHECK_FALSE(listed.setup_python);

    const auto as_json = parse({"setup", "--json"});
    CHECK(as_json.error.empty());
    CHECK(as_json.command == Command::Setup);
    CHECK(as_json.setup_json);

    const auto list_json = parse({"setup", "--list", "--json"});
    CHECK(list_json.error.empty());
    CHECK(list_json.command == Command::Setup);
    CHECK(list_json.setup_list);
    CHECK(list_json.setup_json);

    const auto py = parse({"setup", "--python"});
    CHECK(py.error.empty());
    CHECK(py.command == Command::Setup);
    CHECK(py.setup_python);

    const auto feats = parse({"setup", "torch", "interp"});
    CHECK(feats.error.empty());
    CHECK(feats.command == Command::Setup);
    CHECK(feats.operands == std::vector<std::string>{"torch", "interp"});

    const auto all_feats = parse({"setup", "torch", "examples", "interp", "notebook"});
    CHECK(all_feats.error.empty());
    CHECK(all_feats.operands.size() == 4);

    CHECK(parse({"setup", "--help"}).command == Command::Help);

    CHECK(parse({"setup", "bogus"}).error ==
          "unknown feature: bogus (expected torch, examples, interp or notebook)");
    CHECK(parse({"setup", "torch", "unknown"}).error ==
          "unknown feature: unknown (expected torch, examples, interp or notebook)");

    CHECK_FALSE(parse({"setup", "--python", "torch"}).error.empty());
    CHECK_FALSE(parse({"setup", "--python", "--list"}).error.empty());
    CHECK_FALSE(parse({"setup", "--python", "--json"}).error.empty());
    CHECK_FALSE(parse({"setup", "--list", "torch"}).error.empty());
    CHECK_FALSE(parse({"setup", "--json", "torch"}).error.empty());

    CHECK(parse({"setup", "--list=1"}).error == "--list takes no value");
    CHECK(parse({"setup", "--python=1"}).error == "--python takes no value");
    CHECK(parse({"setup", "--json=1"}).error == "--json takes no value");

    CHECK(parse({"info", "--list"}).error == "--list applies only to setup");
    CHECK(parse({"info", "--python"}).error == "--python applies only to setup");
    CHECK(parse({"info", "--json"}).error == "--json applies only to setup and demo");

    CHECK(parse({"setup", "--instruments", "/x"}).error ==
          "--instruments applies only to starting the app, dev, list and shot");
    CHECK(parse({"setup", "--workspace", "/w"}).error ==
          "--workspace applies only to starting the app, dev, shot and list");
    CHECK(parse({"setup", "--api"}).error == "--api applies only to starting the app, dev and shot");

    CHECK(std::string(usage_text()).find("caliper setup [<feature>...] [--list] [--python] [--json]\n") !=
          std::string::npos);

    const char* win_msg = windows_unavailable(bare);
    REQUIRE(win_msg != nullptr);
    CHECK(std::string(win_msg) == "caliper setup");
    CHECK(std::string(windows_unavailable(py)) == "caliper setup");
    CHECK(std::string(windows_unavailable(feats)) == "caliper setup");
}

TEST_CASE("cli setup: feature catalog lists torch, examples, interp and notebook") {
    const auto& features = setup_features();
    REQUIRE(features.size() == 4);

    CHECK(features[0].id == "torch");
    CHECK(features[0].title == "PyTorch");
    CHECK(features[0].probe_modules == std::vector<std::string>{"torch"});
    CHECK(features[0].pip_requirements == std::vector<std::string>{"torch>=2.15.0"});
    CHECK(features[0].uninstall_packages == std::vector<std::string>{"torch"});

    CHECK(features[1].id == "examples");
    CHECK(features[1].title == "Examples");
    CHECK(features[1].probe_modules == std::vector<std::string>{"torch", "torchvision", "caliper.finish"});
    CHECK(features[1].pip_requirements == std::vector<std::string>{"torch>=2.15.0", "torchvision"});
    CHECK(features[1].uninstall_packages == std::vector<std::string>{"torch", "torchvision"});

    CHECK(features[2].id == "interp");
    CHECK(features[2].title == "Interpretability");
    CHECK(features[2].probe_modules ==
          std::vector<std::string>{"torch", "transformers", "transformer_lens", "sae_lens", "nnsight",
                                   "circuit_tracer"});
    CHECK(features[2].pip_requirements.size() == 9);
    CHECK(features[2].pip_requirements.front() == "torch>=2.15.0");
    CHECK(std::find(features[2].pip_requirements.begin(), features[2].pip_requirements.end(), "sae-lens==6.56.5") !=
          features[2].pip_requirements.end());
    CHECK(features[2].pip_requirements.back().rfind("circuit-tracer @ git+https://", 0) == 0);
    CHECK(features[2].uninstall_packages ==
          std::vector<std::string>{"torch", "safetensors", "psutil", "datasets", "transformers",
                                   "transformer-lens", "sae-lens", "nnsight", "circuit-tracer"});

    CHECK(features[3].id == "notebook");
    CHECK(features[3].title == "Notebook Widgets");
    CHECK(features[3].probe_modules == std::vector<std::string>{"anywidget"});
    CHECK(features[3].pip_requirements == std::vector<std::string>{"anywidget"});
    CHECK(features[3].uninstall_packages == std::vector<std::string>{"anywidget"});
}

TEST_CASE("cli setup: build_feature_install_argv handles bundled wheels and raw requirements") {
    SetupEnvironmentState state;
    state.uv_exe = "/runtime/bin/uv";
    state.python_exe = "/runtime/venv/bin/python";
    state.bundled_wheel = "/runtime/wheels/caliper-0.1.0-py3-none-any.whl";

    const auto with_wheel = build_feature_install_argv(state, {"torch", "interp"});
    CHECK(with_wheel ==
          std::vector<std::string>{"/runtime/bin/uv", "pip", "install", "--python", "/runtime/venv/bin/python",
                                   "--compile-bytecode",
                                   "--reinstall-package", "caliper",
                                   "/runtime/wheels/caliper-0.1.0-py3-none-any.whl[torch,interp]"});

    const auto dedup_wheel = build_feature_install_argv(state, {"torch", "torch", "interp"});
    CHECK(dedup_wheel == with_wheel);

    state.bundled_wheel.clear();
    const auto without_wheel = build_feature_install_argv(state, {"torch", "examples"});
    CHECK(without_wheel ==
          std::vector<std::string>{"/runtime/bin/uv", "pip", "install", "--python", "/runtime/venv/bin/python",
                                   "--compile-bytecode",
                                   "torch>=2.15.0", "torchvision"});

    const auto notebook_only = build_feature_install_argv(state, {"notebook"});
    CHECK(notebook_only ==
          std::vector<std::string>{"/runtime/bin/uv", "pip", "install", "--python", "/runtime/venv/bin/python",
                                   "--compile-bytecode",
                                   "anywidget"});

    CHECK(build_feature_install_argv(state, {}).empty());
}

TEST_CASE("cli setup: find_setup_uv and find_bundled_wheel resolve files in order") {
    TempDir t("discovery");
#ifdef _WIN32
    const char* uv_name = "uv.exe";
    const std::string sep = ";";
#else
    const char* uv_name = "uv";
    const std::string sep = ":";
#endif
    write_text(t.path / "path_a" / uv_name, "#!/bin/sh\n", false);
    write_text(t.path / "path_b" / uv_name, "#!/bin/sh\n", true);
    const std::string path_env = t.str("missing") + sep + t.str("path_a") + sep + t.str("path_b");

#ifndef _WIN32
    CHECK(find_setup_uv(t.str("runtime"), path_env.c_str()) == (t.path / "path_b" / uv_name).string());
#endif
    write_text(t.path / "runtime" / "bin" / uv_name, "#!/bin/sh\n", true);
    CHECK(find_setup_uv(t.str("runtime"), path_env.c_str()) ==
          (t.path / "runtime" / "bin" / uv_name).string());
    CHECK(find_setup_uv(t.str("empty"), nullptr).empty());

    write_text(t.path / "runtime" / "wheels" / "caliper-0.1.0-py3-none-any.whl", "w1");
    write_text(t.path / "runtime" / "wheels" / "caliper-0.2.0-py3-none-any.whl", "w2");
    write_text(t.path / "runtime" / "wheels" / "other-9.9.9-py3-none-any.whl", "ignore");
    fs::create_directories(t.path / "runtime" / "wheels" / "caliper-9.9.9-dir.whl");
    CHECK(find_bundled_wheel("", t.str("runtime")) ==
          (t.path / "runtime" / "wheels" / "caliper-0.2.0-py3-none-any.whl").string());

    write_text(t.path / "resources" / "python" / "caliper-0.3.0-py3-none-any.whl", "w3");
    CHECK(find_bundled_wheel(t.str("resources"), t.str("runtime")) ==
          (t.path / "resources" / "python" / "caliper-0.3.0-py3-none-any.whl").string());
    CHECK(find_bundled_wheel(t.str("missing_res"), t.str("missing_rt")).empty());
}

TEST_CASE("cli setup: find_bundled_installer, install command builders, and change summaries") {
    TempDir t("installer");
    CHECK(find_bundled_installer("").empty());
    CHECK(find_bundled_installer(t.str("missing")).empty());

    fs::create_directories(t.path / "dir_case" / "install.sh");
    CHECK(find_bundled_installer(t.str("dir_case")).empty());

    write_text(t.path / "nonexec" / "install.sh", "#!/bin/sh\nexit 0\n", false);
#ifndef _WIN32
    CHECK(find_bundled_installer(t.str("nonexec")).empty());
#endif

    const fs::path ok_installer = t.path / "res" / "install.sh";
    write_text(ok_installer, "#!/bin/sh\nexit 0\n", true);
    CHECK(find_bundled_installer(t.str("res")) == ok_installer.string());

    SetupEnvironmentState empty;
    CHECK(build_cli_install_argv(empty).empty());
    CHECK(build_runtime_install_argv(empty).empty());
    CHECK(cli_setup_change_summary(empty) ==
          "Links ~/.local/bin/caliper to this app and adds ~/.local/bin to PATH in ~/.zprofile.");
    CHECK(runtime_setup_change_summary(empty) ==
          "Creates a Python 3.12 environment in ~/Library/Application Support/Caliper/venv with Caliper Py and "
          "Caliper AI.");

    SetupEnvironmentState st;
    st.installer_script = ok_installer.string();
    st.home_dir = "/sample/home";
    st.cli_link_path = "/sample/home/.local/bin/caliper";
    st.profile_path = "/sample/home/.zprofile";
    st.runtime_dir = "/sample/home/Library/Application Support/Caliper";

    CHECK(build_cli_install_argv(st) ==
          std::vector<std::string>{"/bin/sh", ok_installer.string(), "--cli-only"});
    CHECK(build_runtime_install_argv(st) ==
          std::vector<std::string>{"/bin/sh", ok_installer.string(), "--runtime-only"});
    CHECK(cli_setup_change_summary(st) ==
          "Links ~/.local/bin/caliper to this app and adds ~/.local/bin to PATH in ~/.zprofile.");
    CHECK(runtime_setup_change_summary(st) ==
          "Creates a Python 3.12 environment in ~/Library/Application Support/Caliper/venv with Caliper Py and "
          "Caliper AI.");

    // Trailing slash on home_dir still shortens to ~, while sibling prefixes stay intact.
    st.home_dir = "/sample/home/";
    CHECK(cli_setup_change_summary(st) ==
          "Links ~/.local/bin/caliper to this app and adds ~/.local/bin to PATH in ~/.zprofile.");
    st.cli_link_path = "/sample/home2/.local/bin/caliper";
    CHECK(cli_setup_change_summary(st) ==
          "Links /sample/home2/.local/bin/caliper to this app and adds /sample/home2/.local/bin to PATH in "
          "~/.zprofile.");

    SetupEnvironmentState win_st;
    win_st.home_dir = "C:\\Users\\Alice";
    win_st.runtime_dir = "C:\\Users\\Alice\\AppData\\Roaming\\Caliper";
    CHECK(runtime_setup_change_summary(win_st) ==
          "Creates a Python 3.12 environment in ~\\AppData\\Roaming\\Caliper\\venv with Caliper Py and "
          "Caliper AI.");
}

TEST_CASE("cli setup: --remove parsing and build_feature_remove_argv preserve shared packages") {
    const auto rm_ex = parse({"setup", "--remove", "examples"});
    CHECK(rm_ex.error.empty());
    CHECK(rm_ex.command == Command::Setup);
    CHECK(rm_ex.setup_remove);
    CHECK(rm_ex.operands == std::vector<std::string>{"examples"});

    const auto rm_multi = parse({"setup", "--remove", "examples", "notebook"});
    CHECK(rm_multi.error.empty());
    CHECK(rm_multi.setup_remove);
    CHECK(rm_multi.operands == std::vector<std::string>{"examples", "notebook"});

    CHECK(parse({"setup", "--remove"}).error == "setup --remove needs at least one feature");
    CHECK(parse({"setup", "--remove", "--list", "examples"}).error ==
          "--remove cannot be combined with --list, --python or --json");
    CHECK(parse({"setup", "--remove", "--python", "examples"}).error ==
          "--remove cannot be combined with --list, --python or --json");
    CHECK(parse({"setup", "--remove", "--json", "examples"}).error ==
          "--remove cannot be combined with --list, --python or --json");
    CHECK(parse({"setup", "--remove", "bogus"}).error ==
          "unknown feature: bogus (expected torch, examples, interp or notebook)");
    CHECK(parse({"setup", "--remove=1"}).error == "--remove takes no value");
    CHECK(parse({"info", "--remove"}).error == "--remove applies only to setup");
    CHECK(std::string(usage_text()).find("caliper setup --remove <feature>...\n") != std::string::npos);
    CHECK(std::string(windows_unavailable(rm_ex)) == "caliper setup");

    SetupEnvironmentState state;
    state.uv_exe = "/runtime/bin/uv";
    state.python_exe = "/runtime/venv/bin/python";
    state.features = {
        {"torch", "PyTorch", "", true},
        {"examples", "Examples", "", true},
        {"interp", "Interpretability", "", false},
        {"notebook", "Notebook Widgets", "", true},
    };

    // Removing examples keeps torch because torch is installed.
    CHECK(build_feature_remove_argv(state, {"examples"}) ==
          std::vector<std::string>{"/runtime/bin/uv", "pip", "uninstall", "--python", "/runtime/venv/bin/python",
                                   "torchvision"});

    // Removing torch also removes all packages of torch-dependent features (examples and interp).
    CHECK(build_feature_remove_argv(state, {"torch"}) ==
          std::vector<std::string>{"/runtime/bin/uv", "pip", "uninstall", "--python", "/runtime/venv/bin/python",
                                   "torch", "torchvision", "safetensors", "psutil", "datasets", "transformers",
                                   "transformer-lens", "sae-lens", "nnsight", "circuit-tracer"});

    // Removing notebook only removes anywidget.
    CHECK(build_feature_remove_argv(state, {"notebook"}) ==
          std::vector<std::string>{"/runtime/bin/uv", "pip", "uninstall", "--python", "/runtime/venv/bin/python",
                                   "anywidget"});

    // Removing interp while torch is installed keeps torch and removes interp's other packages.
    state.features[2].installed = true;
    CHECK(build_feature_remove_argv(state, {"interp"}) ==
          std::vector<std::string>{"/runtime/bin/uv", "pip", "uninstall", "--python", "/runtime/venv/bin/python",
                                   "safetensors", "psutil", "datasets", "transformers", "transformer-lens",
                                   "sae-lens", "nnsight", "circuit-tracer"});

    CHECK(build_feature_remove_argv(state, {}).empty());
}

#ifndef _WIN32

TEST_CASE("cli setup: probe_setup_environment detects CLI symlink states and overrides") {
    TempDir t("cli-link");
    const fs::path rt = t.path / "rt";
    const fs::path home = t.path / "home";
    const fs::path installer = t.path / "Resources" / "install.sh";
    const fs::path nonexec_installer = t.path / "Resources" / "install-nonexec.sh";
    const fs::path cli_link = home / ".local" / "bin" / "caliper";
    const fs::path real_bin = t.path / "app" / "caliper";

    fs::create_directories(rt);
    fs::create_directories(cli_link.parent_path());
    write_text(installer, "#!/bin/sh\nexit 0\n", true);
    write_text(nonexec_installer, "#!/bin/sh\nexit 0\n", false);

    // Missing CLI link -> has_cli == false.
    const SetupEnvironmentState s_missing =
        probe_setup_environment(rt.string(), installer.string(), home.string());
    CHECK(s_missing.installer_script == installer.string());
    CHECK(s_missing.home_dir == home.string());
    CHECK(s_missing.cli_link_path == cli_link.string());
    CHECK(s_missing.profile_path == (home / ".zprofile").string());
    CHECK_FALSE(s_missing.has_cli);
    CHECK_FALSE(s_missing.has_python);

    // Non-executable installer override is rejected.
    const SetupEnvironmentState s_nonexec =
        probe_setup_environment(rt.string(), nonexec_installer.string(), home.string());
    CHECK(s_nonexec.installer_script.empty());

    // Broken symlink -> has_cli == false.
    fs::create_symlink(t.path / "does-not-exist", cli_link);
    const SetupEnvironmentState s_broken =
        probe_setup_environment(rt.string(), installer.string(), home.string());
    CHECK_FALSE(s_broken.has_cli);

    // Valid symlink to an executable binary -> has_cli == true.
    write_text(real_bin, "#!/bin/sh\nexit 0\n", true);
    fs::remove(cli_link);
    fs::create_symlink(real_bin, cli_link);
    const SetupEnvironmentState s_valid =
        probe_setup_environment(rt.string(), installer.string(), home.string());
    CHECK(s_valid.has_cli);
    CHECK(s_valid.cli_link_path == cli_link.string());
}

TEST_CASE("cli setup: probe_setup_environment and run_setup report probed modules and paths") {
    TempDir t("probe");
    const fs::path py = t.path / "venv" / "bin" / "python";
    const fs::path uv = t.path / "bin" / "uv";
    const fs::path wheel = t.path / "wheels" / "caliper-0.1.0-py3-none-any.whl";

    write_text(
        py,
        "#!/bin/sh\n"
        "printf '{\"caliper\":true,\"caliper.agent\":true,\"torch\":true,\"torchvision\":false,"
        "\"transformers\":false,\"transformer_lens\":false,\"sae_lens\":false,\"nnsight\":false,"
        "\"circuit_tracer\":false,\"anywidget\":true}\\n'\n",
        true);
    write_text(uv, "#!/bin/sh\nexit 0\n", true);
    write_text(wheel, "wheel bytes");

    const SetupEnvironmentState state = probe_setup_environment(t.path.string());
    CHECK(state.runtime_dir == t.path.string());
    CHECK(state.has_python);
    CHECK(state.python_exe == py.string());
    CHECK(state.uv_exe == uv.string());
    CHECK(state.bundled_wheel == wheel.string());
    CHECK(state.has_caliper);
    CHECK(state.has_agent);
    REQUIRE(state.features.size() == 4);
    CHECK(state.features[0].id == "torch");
    CHECK(state.features[0].installed);
    CHECK(state.features[1].id == "examples");
    CHECK_FALSE(state.features[1].installed);
    CHECK(state.features[2].id == "interp");
    CHECK_FALSE(state.features[2].installed);
    CHECK(state.features[3].id == "notebook");
    CHECK(state.features[3].installed);

    CliContext ctx;
    ctx.setup_runtime_dir = t.path.string();

    const RunResult r_py = run_cli({"setup", "--python"}, ctx);
    CHECK(r_py.code == 0);
    CHECK(r_py.out == py.string() + "\n");
    CHECK(r_py.err.empty());

    const RunResult r_list = run_cli({"setup", "--list"}, ctx);
    CHECK(r_list.code == 0);
    CHECK(r_list.err.empty());
    CHECK(r_list.out.find("runtime") != std::string::npos);
    CHECK(r_list.out.find(t.path.string()) != std::string::npos);
    CHECK(r_list.out.find("python") != std::string::npos);
    CHECK(r_list.out.find(py.string()) != std::string::npos);
    CHECK(r_list.out.find("agent") != std::string::npos);
    CHECK(r_list.out.find("torch") != std::string::npos);
    CHECK(r_list.out.find("examples") != std::string::npos);
    CHECK(r_list.out.find("interp") != std::string::npos);
    CHECK(r_list.out.find("notebook") != std::string::npos);
    CHECK(r_list.out.find("installed") != std::string::npos);
    CHECK(r_list.out.find("not installed") != std::string::npos);

    const RunResult r_json = run_cli({"setup", "--json"}, ctx);
    CHECK(r_json.code == 0);
    CHECK(r_json.err.empty());
    caliper_net::Json j;
    std::string parse_err;
    REQUIRE_MESSAGE(caliper_net::Json::parse(r_json.out.data(), r_json.out.size(), &j, &parse_err), parse_err);
    REQUIRE(j.is_object());
    CHECK(j.find("runtime_dir")->as_string() == t.path.string());
    CHECK(j.find("python")->as_string() == py.string());
    CHECK(j.find("uv")->as_string() == uv.string());
    CHECK(j.find("caliper")->as_bool());
    CHECK(j.find("agent")->as_bool());
    const caliper_net::Json* feats = j.find("features");
    REQUIRE(feats != nullptr);
    REQUIRE(feats->size() == 4);
    CHECK(feats->at(0).find("id")->as_string() == "torch");
    CHECK(feats->at(0).find("installed")->as_bool());
    CHECK(feats->at(1).find("id")->as_string() == "examples");
    CHECK_FALSE(feats->at(1).find("installed")->as_bool());
    CHECK(feats->at(2).find("id")->as_string() == "interp");
    CHECK_FALSE(feats->at(2).find("installed")->as_bool());
    CHECK(feats->at(3).find("id")->as_string() == "notebook");
    CHECK(feats->at(3).find("installed")->as_bool());

    // Missing runtime reports not-found cleanly.
    TempDir empty("probe-empty");
    const SetupEnvironmentState missing = probe_setup_environment(empty.path.string());
    CHECK_FALSE(missing.has_python);
    CHECK_FALSE(missing.has_caliper);
    CHECK_FALSE(missing.has_agent);
    REQUIRE(missing.features.size() == 4);
    for (const auto& f : missing.features) CHECK_FALSE(f.installed);

    CliContext missing_ctx;
    missing_ctx.setup_runtime_dir = empty.path.string();
    const RunResult r_missing_py = run_cli({"setup", "--python"}, missing_ctx);
    CHECK(r_missing_py.code == 1);
    CHECK(r_missing_py.out.empty());
    CHECK(r_missing_py.err.find("private Python environment not found") != std::string::npos);
}

TEST_CASE("cli setup: run_setup installs notebook via mock uv with UV_PYTHON_INSTALL_DIR") {
    TempDir t("install");
    const fs::path py = t.path / "venv" / "bin" / "python";
    const fs::path uv = t.path / "bin" / "uv";
    const fs::path log_file = t.path / "uv_invocations.txt";

    write_text(py, "#!/bin/sh\nprintf '{}'\n", true);
    write_text(
        uv,
        "#!/bin/sh\n"
        "log=\"" + log_file.string() + "\"\n"
        "printf 'UV_PYTHON_INSTALL_DIR=%s\\n' \"$UV_PYTHON_INSTALL_DIR\" > \"$log\"\n"
        "for a in \"$@\"; do\n"
        "  printf 'ARG=%s\\n' \"$a\" >> \"$log\"\n"
        "done\n"
        "printf 'mock-uv-stdout\\n'\n"
        "printf 'mock-uv-stderr\\n' >&2\n"
        "exit 0\n",
        true);

    ScopedEnvVar uv_py_dir("UV_PYTHON_INSTALL_DIR");
    uv_py_dir.unset();

    CliContext ctx;
    ctx.setup_runtime_dir = t.path.string();

    // Without a bundled wheel: passes deduplicated requirement ("anywidget").
    const RunResult r_raw = run_cli({"setup", "notebook"}, ctx);
    CHECK(r_raw.code == 0);
    CHECK(r_raw.out.find("mock-uv-stdout") != std::string::npos);
    CHECK(r_raw.err.find("mock-uv-stderr") != std::string::npos);
    const auto lines_raw = read_lines(log_file);
    CHECK(lines_raw ==
          std::vector<std::string>{
              "UV_PYTHON_INSTALL_DIR=" + (t.path / "python").string(),
              "ARG=pip",
              "ARG=install",
              "ARG=--python",
              "ARG=" + py.string(),
              "ARG=--compile-bytecode",
              "ARG=anywidget",
          });

    // With a bundled wheel: passes <wheel>[notebook].
    const fs::path wheel = t.path / "wheels" / "caliper-0.1.0-py3-none-any.whl";
    write_text(wheel, "wheel bytes");
    const RunResult r_wheel = run_cli({"setup", "notebook"}, ctx);
    CHECK(r_wheel.code == 0);
    const auto lines_wheel = read_lines(log_file);
    CHECK(lines_wheel ==
          std::vector<std::string>{
              "UV_PYTHON_INSTALL_DIR=" + (t.path / "python").string(),
              "ARG=pip",
              "ARG=install",
              "ARG=--python",
              "ARG=" + py.string(),
              "ARG=--compile-bytecode",
              "ARG=--reinstall-package",
              "ARG=caliper",
              "ARG=" + wheel.string() + "[notebook]",
          });

    // When UV_PYTHON_INSTALL_DIR is already set in parent env, preserve it.
    uv_py_dir.set("/custom/uv-python-dir");
    const RunResult r_env = run_cli({"setup", "notebook"}, ctx);
    CHECK(r_env.code == 0);
    const auto lines_env = read_lines(log_file);
    REQUIRE(!lines_env.empty());
    CHECK(lines_env[0] == "UV_PYTHON_INSTALL_DIR=/custom/uv-python-dir");

    // Validation errors when Python or uv is absent.
    SetupEnvironmentState missing_py;
    std::ostringstream out1, err1;
    CHECK(install_setup_features(missing_py, {"notebook"}, out1, err1) == 1);
    CHECK(err1.str() == "caliper: private Python environment not found; run the install script first\n");

    SetupEnvironmentState missing_uv;
    missing_uv.has_python = true;
    missing_uv.python_exe = py.string();
    std::ostringstream out2, err2;
    CHECK(install_setup_features(missing_uv, {"notebook"}, out2, err2) == 1);
    CHECK(err2.str() == "caliper: uv was not found in the runtime folder or on PATH\n");
}

TEST_CASE("cli setup: run_setup --remove probes installed features and invokes uv pip uninstall") {
    TempDir t("remove");
    const fs::path py = t.path / "venv" / "bin" / "python";
    const fs::path uv = t.path / "bin" / "uv";
    const fs::path log_file = t.path / "uv_uninstall.txt";

    write_text(
        py,
        "#!/bin/sh\n"
        "printf '{\"caliper\":true,\"caliper.agent\":true,\"torch\":true,\"torchvision\":true,"
        "\"transformers\":false,\"transformer_lens\":false,\"sae_lens\":false,\"nnsight\":false,"
        "\"circuit_tracer\":false,\"anywidget\":true}\\n'\n",
        true);
    write_text(
        uv,
        "#!/bin/sh\n"
        "log=\"" + log_file.string() + "\"\n"
        "rm -f \"$log\"\n"
        "for a in \"$@\"; do\n"
        "  printf '%s\\n' \"$a\" >> \"$log\"\n"
        "done\n"
        "exit 0\n",
        true);

    CliContext ctx;
    ctx.setup_runtime_dir = t.path.string();

    const RunResult r_ex = run_cli({"setup", "--remove", "examples"}, ctx);
    CHECK(r_ex.code == 0);
    CHECK(r_ex.err.empty());
    CHECK(read_lines(log_file) ==
          std::vector<std::string>{"pip", "uninstall", "--python", py.string(), "torchvision"});

    const RunResult r_torch = run_cli({"setup", "--remove", "torch"}, ctx);
    CHECK(r_torch.code == 0);
    CHECK(r_torch.err.empty());
    CHECK(read_lines(log_file) ==
          std::vector<std::string>{"pip", "uninstall", "--python", py.string(), "torch", "torchvision",
                                   "safetensors", "psutil", "datasets", "transformers", "transformer-lens",
                                   "sae-lens", "nnsight", "circuit-tracer"});

    // Non-zero exit from uv fails with clear diagnostic.
    write_text(uv, "#!/bin/sh\necho 'boom' >&2\nexit 7\n", true);
    const RunResult r_fail = run_cli({"setup", "--remove", "notebook"}, ctx);
    CHECK(r_fail.code == 1);
    CHECK(r_fail.err.find("uv pip uninstall failed with exit status 7") != std::string::npos);

    // Missing Python / uv / unknown feature errors.
    SetupEnvironmentState missing_py;
    std::ostringstream out1, err1;
    CHECK(remove_setup_features(missing_py, {"notebook"}, out1, err1) == 1);
    CHECK(err1.str() == "caliper: private Python environment not found; run the install script first\n");

    SetupEnvironmentState missing_uv;
    missing_uv.has_python = true;
    missing_uv.python_exe = py.string();
    std::ostringstream out2, err2;
    CHECK(remove_setup_features(missing_uv, {"notebook"}, out2, err2) == 1);
    CHECK(err2.str() == "caliper: uv was not found in the runtime folder or on PATH\n");

    SetupEnvironmentState bad_feat = missing_uv;
    bad_feat.uv_exe = uv.string();
    std::ostringstream out3, err3;
    CHECK(remove_setup_features(bad_feat, {"nope"}, out3, err3) == 1);
    CHECK(err3.str().find("unknown feature: nope") != std::string::npos);
}

namespace {

bool feature_installed(const SetupEnvironmentState& st, const std::string& id) {
    for (const SetupFeatureStatus& f : st.features) {
        if (f.id == id) return f.installed;
    }
    return false;
}

std::string find_system_python3() {
    auto is_exec = [](const fs::path& p) {
        std::error_code ec;
        return fs::is_regular_file(p, ec) && !ec && ::access(p.c_str(), X_OK) == 0;
    };
    if (const char* path_env = std::getenv("PATH"); path_env && *path_env) {
        const std::string path_str(path_env);
        size_t pos = 0;
        while (pos <= path_str.size()) {
            size_t end = path_str.find(':', pos);
            if (end == std::string::npos) end = path_str.size();
            const std::string dir = path_str.substr(pos, end - pos);
            if (!dir.empty()) {
                const fs::path cand = fs::path(dir) / "python3";
                if (is_exec(cand)) return cand.string();
            }
            if (end == path_str.size()) break;
            pos = end + 1;
        }
    }
    for (const char* fallback : {"/opt/homebrew/bin/python3", "/usr/bin/python3", "/usr/local/bin/python3"}) {
        if (is_exec(fallback)) return fallback;
    }
    return {};
}

std::string shell_single_quote(const std::string& s) {
    std::string out = "'";
    for (char c : s) {
        if (c == '\'') {
            out += "'\\''";
        } else {
            out.push_back(c);
        }
    }
    out.push_back('\'');
    return out;
}

bool query_python_info(const std::string& python3, std::string* real_exe, std::string* major_minor) {
    if (python3.empty()) return false;
    const std::string cmd = shell_single_quote(python3) +
                            " -c 'import os, sys; "
                            "print(os.path.realpath(getattr(sys, \"_base_executable\", sys.executable))); "
                            "print(f\"{sys.version_info[0]}.{sys.version_info[1]}\")'";
    FILE* pipe = ::popen(cmd.c_str(), "r");
    if (!pipe) return false;
    std::string out;
    char buf[512];
    while (std::fgets(buf, sizeof(buf), pipe) != nullptr) {
        out += buf;
    }
    const int rc = ::pclose(pipe);
    if (rc != 0) return false;
    std::istringstream iss(out);
    if (!std::getline(iss, *real_exe) || !std::getline(iss, *major_minor)) return false;
    if (!real_exe->empty() && real_exe->back() == '\r') real_exe->pop_back();
    if (!major_minor->empty() && major_minor->back() == '\r') major_minor->pop_back();
    return !real_exe->empty() && !major_minor->empty();
}

fs::path find_repo_caliper_init() {
    auto search_up = [](fs::path dir) -> fs::path {
        for (int depth = 0; depth < 6 && !dir.empty(); ++depth) {
            const fs::path cand = dir / "python" / "caliper" / "__init__.py";
            std::error_code ec;
            if (fs::is_regular_file(cand, ec) && !ec) return cand;
            if (!dir.has_parent_path() || dir.parent_path() == dir) break;
            dir = dir.parent_path();
        }
        return {};
    };
    const fs::path file_path(__FILE__);
    if (file_path.is_absolute()) {
        const fs::path cand = file_path.parent_path().parent_path() / "python" / "caliper" / "__init__.py";
        std::error_code ec;
        if (fs::is_regular_file(cand, ec) && !ec) return cand;
    }
    if (const fs::path p = search_up(fs::current_path()); !p.empty()) return p;
    const std::string exe_dir = caliper::executable_dir();
    if (!exe_dir.empty()) {
        if (const fs::path p = search_up(fs::path(exe_dir)); !p.empty()) return p;
    }
    return {};
}

}  // namespace

TEST_CASE("cli setup: fast isolated venv probe reads site-packages without spawning python") {
    ScopedEnvVar pyvenv_launcher("__PYVENV_LAUNCHER__");
    pyvenv_launcher.unset();

    TempDir t("fast-venv");
    const fs::path sentinel = t.path / "python_spawned.txt";
    const fs::path base_py = t.path / "python" / "bin" / "python3.12";
    const fs::path venv_dir = t.path / "venv";
    const fs::path venv_py = venv_dir / "bin" / "python";
    const fs::path site_packages = venv_dir / "lib" / "python3.12" / "site-packages";

    // Base interpreter writes a sentinel and fails if ever invoked.
    write_text(base_py, "#!/bin/sh\necho spawned > \"" + sentinel.string() + "\"\nexit 99\n", true);
    fs::create_directories(venv_py.parent_path());
    fs::create_symlink(fs::path("../../python/bin/python3.12"), venv_py);

    write_text(venv_dir / "pyvenv.cfg",
               "home = /nonexistent/base/bin\n"
               "implementation = CPython\n"
               "uv = 0.13.1\n"
               "version_info = 3.12\n"
               "include-system-site-packages = false\n");

    // Standard setuptools distutils-precedence.pth, _virtualenv.pth, and comment-only .pth stay on Tier 1.
    write_text(site_packages / "distutils-precedence.pth",
               "import os; var = 'SETUPTOOLS_USE_DISTUTILS'; "
               "enabled = os.environ.get(var, 'local') == 'local'; "
               "enabled and __import__('_distutils_hack').add_shim(); \n");
    write_text(site_packages / "_virtualenv.pth", "# virtualenv shim\nimport _virtualenv\n");
    write_text(site_packages / "empty_comments.pth", "# just a comment\n\n");

    // Mirror real caliper/__init__.py structure: module __getattr__, indented sys.modules.get, and def finish().
    write_text(site_packages / "caliper" / "__init__.py",
               "\"\"\"Caliper package docstring.\"\"\"\n"
               "__version__ = '0.1.0'\n"
               "def __getattr__(name):\n"
               "    raise AttributeError(name)\n"
               "def remove(name: str) -> bool:\n"
               "    sc = sys.modules.get(__name__ + '._scene')\n"
               "    return sc is not None\n"
               "def finish() -> None:\n"
               "    pass\n");
    write_text(site_packages / "caliper" / "agent" / "__init__.py", "");
    write_text(site_packages / "torch" / "__init__.py", "");
    write_text(site_packages / "torchvision.py", "");
    write_text(site_packages / "anywidget.abi3.so", "fake-so");

    const SetupEnvironmentState st = probe_setup_environment(t.path.string());
    CHECK(st.has_python);
    CHECK(st.python_exe == venv_py.string());
    CHECK(st.has_caliper);
    CHECK(st.has_agent);
    CHECK(feature_installed(st, "torch"));
    CHECK(feature_installed(st, "examples"));
    CHECK_FALSE(feature_installed(st, "interp"));
    CHECK(feature_installed(st, "notebook"));
    CHECK_FALSE(fs::exists(sentinel));

#ifdef __APPLE__
    // Exact host macOS CPython tag matches in Tier 1 without spawning Python.
    fs::remove(site_packages / "anywidget.abi3.so");
    write_text(site_packages / "anywidget.cpython-312-darwin.so", "fake-so");
    const SetupEnvironmentState st_darwin_so = probe_setup_environment(t.path.string());
    CHECK(feature_installed(st_darwin_so, "notebook"));
    CHECK_FALSE(fs::exists(sentinel));
#endif

    // Real repository python/caliper/__init__.py must resolve caliper.finish on Tier 1 without spawning Python.
    const fs::path repo_caliper_init = find_repo_caliper_init();
    REQUIRE_MESSAGE(!repo_caliper_init.empty(), "python/caliper/__init__.py not found");
    fs::copy_file(repo_caliper_init, site_packages / "caliper" / "__init__.py",
                  fs::copy_options::overwrite_existing);
    const SetupEnvironmentState st_real_init = probe_setup_environment(t.path.string());
    CHECK(st_real_init.has_caliper);
    CHECK(st_real_init.has_agent);
    CHECK(feature_installed(st_real_init, "examples"));
    CHECK_FALSE(fs::exists(sentinel));

    // Annotated assignment with a value defines finish at top level on Tier 1.
    write_text(site_packages / "caliper" / "__init__.py",
               "finish: object = lambda: None\n");
    const SetupEnvironmentState st_ann = probe_setup_environment(t.path.string());
    CHECK(feature_installed(st_ann, "examples"));
    CHECK_FALSE(fs::exists(sentinel));

    // Absent def finish() (even when mentioned inside a triple-quoted docstring) reports examples=false without spawn.
    write_text(site_packages / "caliper" / "__init__.py",
               "\"\"\"\n"
               "def finish():\n"
               "    pass\n"
               "\"\"\"\n"
               "__version__ = '0.1.0'\n");
    const SetupEnvironmentState st_no_finish = probe_setup_environment(t.path.string());
    CHECK(st_no_finish.has_caliper);
    CHECK(st_no_finish.has_agent);
    CHECK(feature_installed(st_no_finish, "torch"));
    CHECK_FALSE(feature_installed(st_no_finish, "examples"));
    CHECK_FALSE(feature_installed(st_no_finish, "interp"));
    CHECK(feature_installed(st_no_finish, "notebook"));
    CHECK_FALSE(fs::exists(sentinel));

    // Exact-case matching: wrong-case Torch and caliper/Agent do not match even on case-insensitive APFS.
    {
        TempDir tc("fast-venv-case");
        const fs::path tc_sentinel = tc.path / "python_spawned.txt";
        const fs::path tc_base = tc.path / "python" / "bin" / "python3.12";
        const fs::path tc_venv = tc.path / "venv";
        const fs::path tc_py = tc_venv / "bin" / "python";
        const fs::path tc_sp = tc_venv / "lib" / "python3.12" / "site-packages";

        write_text(tc_base, "#!/bin/sh\necho spawned > \"" + tc_sentinel.string() + "\"\nexit 99\n", true);
        fs::create_directories(tc_py.parent_path());
        fs::create_symlink(fs::path("../../python/bin/python3.12"), tc_py);
        write_text(tc_venv / "pyvenv.cfg",
                   "home = /nonexistent/base/bin\n"
                   "include-system-site-packages = false\n");
        write_text(tc_sp / "caliper" / "__init__.py", "def finish():\n    pass\n");
        write_text(tc_sp / "caliper" / "Agent" / "__init__.py", "");
        write_text(tc_sp / "Torch" / "__init__.py", "");
        write_text(tc_sp / "Anywidget.so", "fake-so");

        const SetupEnvironmentState st_case = probe_setup_environment(tc.path.string());
        CHECK(st_case.has_caliper);
        CHECK_FALSE(st_case.has_agent);
        CHECK_FALSE(feature_installed(st_case, "torch"));
        CHECK_FALSE(feature_installed(st_case, "examples"));
        CHECK_FALSE(feature_installed(st_case, "notebook"));
        CHECK_FALSE(fs::exists(tc_sentinel));
    }
}

TEST_CASE("cli setup: isolated venv probe falls back to python on pth, config, abi, pyc, and lexical edge cases") {
    ScopedEnvVar pyvenv_launcher("__PYVENV_LAUNCHER__");
    pyvenv_launcher.unset();

    const std::string fallback_json =
        "{\"caliper\":true,\"caliper.agent\":false,\"torch\":true,\"torchvision\":true,"
        "\"caliper.finish\":true,\"transformers\":true,\"transformer_lens\":true,"
        "\"sae_lens\":true,\"nnsight\":true,\"circuit_tracer\":true,\"anywidget\":false}";

    auto make_venv = [&](TempDir& t, const std::string& pyvenv_cfg, const fs::path& sentinel) -> fs::path {
        const fs::path venv_dir = t.path / "venv";
        const fs::path venv_py = venv_dir / "bin" / "python";
        const fs::path sp = venv_dir / "lib" / "python3.12" / "site-packages";
        write_text(venv_py,
                   "#!/bin/sh\n"
                   "echo fallback > \"" + sentinel.string() + "\"\n"
                   "printf '%s\\n' '" + fallback_json + "'\n",
                   true);
        write_text(venv_dir / "pyvenv.cfg", pyvenv_cfg);
        write_text(sp / "caliper" / "__init__.py", "def finish():\n    pass\n");
        write_text(sp / "caliper" / "agent" / "__init__.py", "");
        write_text(sp / "torch" / "__init__.py", "");
        write_text(sp / "torchvision" / "__init__.py", "");
        return sp;
    };

    const std::string iso_cfg =
        "home = /base/bin\nversion_info = 3.12\ninclude-system-site-packages = false\n";

    // Omitted include-system-site-packages defaults to true in CPython Lib/site.py and must fall back to Tier 2.
    {
        TempDir t("fallback-omitted-sys");
        const fs::path sentinel = t.path / "fallback.txt";
        make_venv(t, "home = /base/bin\n", sentinel);

        const SetupEnvironmentState st = probe_setup_environment(t.path.string());
        CHECK(fs::exists(sentinel));
        CHECK(feature_installed(st, "interp"));
    }

    // bin/pyvenv.cfg takes precedence over venv/pyvenv.cfg in CPython and must fall back to Tier 2.
    {
        TempDir t("fallback-bin-cfg");
        const fs::path sentinel = t.path / "fallback.txt";
        make_venv(t, iso_cfg, sentinel);
        write_text(t.path / "venv" / "bin" / "pyvenv.cfg",
                   "home = /base/bin\ninclude-system-site-packages = true\n");

        const SetupEnvironmentState st = probe_setup_environment(t.path.string());
        CHECK(fs::exists(sentinel));
        CHECK(feature_installed(st, "interp"));
    }

    // Mismatched version_info in pyvenv.cfg vs lib/python3.12 must fall back to Tier 2.
    {
        TempDir t("fallback-version-mismatch");
        const fs::path sentinel = t.path / "fallback.txt";
        make_venv(t, "home = /base/bin\nversion_info = 3.11\ninclude-system-site-packages = false\n", sentinel);

        const SetupEnvironmentState st = probe_setup_environment(t.path.string());
        CHECK(fs::exists(sentinel));
        CHECK(feature_installed(st, "interp"));
    }

#ifdef __APPLE__
    // Non-empty __PYVENV_LAUNCHER__ on macOS alters CPython site resolution and must fall back to Tier 2.
    {
        TempDir t("fallback-launcher");
        const fs::path sentinel = t.path / "fallback.txt";
        make_venv(t, iso_cfg, sentinel);
        ScopedEnvVar launcher("__PYVENV_LAUNCHER__");
        launcher.set("/usr/bin/python3");

        const SetupEnvironmentState st = probe_setup_environment(t.path.string());
        CHECK(fs::exists(sentinel));
        CHECK(feature_installed(st, "interp"));
    }
#endif

    // Active PEP 660 .pth hook must fail closed to Tier 2 even when EVERY probed module exists locally.
    {
        TempDir t("fallback-pth-all-present");
        const fs::path sentinel = t.path / "fallback.txt";
        const fs::path sp = make_venv(t, iso_cfg, sentinel);
        write_text(sp / "transformers" / "__init__.py", "");
        write_text(sp / "transformer_lens" / "__init__.py", "");
        write_text(sp / "sae_lens" / "__init__.py", "");
        write_text(sp / "nnsight" / "__init__.py", "");
        write_text(sp / "circuit_tracer" / "__init__.py", "");
        write_text(sp / "anywidget" / "__init__.py", "");
        write_text(sp / "__editable__.caliper-0.1.0.pth", "import __editable___caliper_0_1_0_finder\n");

        const SetupEnvironmentState st = probe_setup_environment(t.path.string());
        CHECK(fs::exists(sentinel));
        CHECK_FALSE(st.has_agent);
        CHECK_FALSE(feature_installed(st, "notebook"));
    }

    // Literal ".pth" file is loaded by site.addsitedir and must fall back to Tier 2.
    {
        TempDir t("fallback-literal-pth");
        const fs::path sentinel = t.path / "fallback.txt";
        const fs::path sp = make_venv(t, iso_cfg, sentinel);
        write_text(sp / ".pth", "/extra/site\n");

        const SetupEnvironmentState st = probe_setup_environment(t.path.string());
        CHECK(fs::exists(sentinel));
    }

    // Modified distutils-precedence.pth must fall back to Tier 2.
    {
        TempDir t("fallback-modified-distutils-pth");
        const fs::path sentinel = t.path / "fallback.txt";
        const fs::path sp = make_venv(t, iso_cfg, sentinel);
        write_text(sp / "distutils-precedence.pth",
                   "import os; var = 'SETUPTOOLS_USE_DISTUTILS'; "
                   "enabled = os.environ.get(var, 'local') == 'local'; "
                   "enabled and __import__('_distutils_hack').add_shim(); "
                   "__import__('custom_hook').install()\n");

        const SetupEnvironmentState st = probe_setup_environment(t.path.string());
        CHECK(fs::exists(sentinel));
    }

    // sitecustomize package directory, .pyc, and usercustomize.so must all fail closed to Tier 2.
    {
        TempDir t("fallback-sitecustomize-dir");
        const fs::path sentinel = t.path / "fallback.txt";
        const fs::path sp = make_venv(t, iso_cfg, sentinel);
        write_text(sp / "sitecustomize" / "__init__.py", "");

        const SetupEnvironmentState st = probe_setup_environment(t.path.string());
        CHECK(fs::exists(sentinel));
        CHECK_FALSE(st.has_agent);
    }
    {
        TempDir t("fallback-sitecustomize-pyc");
        const fs::path sentinel = t.path / "fallback.txt";
        const fs::path sp = make_venv(t, iso_cfg, sentinel);
        write_text(sp / "sitecustomize.pyc", "fake-pyc");

        const SetupEnvironmentState st = probe_setup_environment(t.path.string());
        CHECK(fs::exists(sentinel));
    }
    {
        TempDir t("fallback-usercustomize-so");
        const fs::path sentinel = t.path / "fallback.txt";
        const fs::path sp = make_venv(t, iso_cfg, sentinel);
        write_text(sp / "usercustomize.so", "fake-so");

        const SetupEnvironmentState st = probe_setup_environment(t.path.string());
        CHECK(fs::exists(sentinel));
    }

    // Mismatched or arbitrary .so ABI tags must fall back to Tier 2 rather than returning Present.
    {
        TempDir t("fallback-bad-abi-so");
        const fs::path sentinel = t.path / "fallback.txt";
        const fs::path sp = make_venv(t, iso_cfg, sentinel);
        write_text(sp / "anywidget.cpython-311-darwin.so", "fake-so");

        const SetupEnvironmentState st = probe_setup_environment(t.path.string());
        CHECK(fs::exists(sentinel));
        CHECK_FALSE(feature_installed(st, "notebook"));
    }
    {
        TempDir t("fallback-old-so");
        const fs::path sentinel = t.path / "fallback.txt";
        const fs::path sp = make_venv(t, iso_cfg, sentinel);
        fs::remove_all(sp / "torch");
        write_text(sp / "torch.old.so", "fake-so");

        const SetupEnvironmentState st = probe_setup_environment(t.path.string());
        CHECK(fs::exists(sentinel));
    }

    // Sourceless .pyc files (direct, __pycache__, and __init__.pyc) must fall back to Tier 2.
    {
        TempDir t("fallback-sourceless-pyc");
        const fs::path sentinel = t.path / "fallback.txt";
        const fs::path sp = make_venv(t, iso_cfg, sentinel);
        write_text(sp / "anywidget.pyc", "fake-pyc");

        const SetupEnvironmentState st = probe_setup_environment(t.path.string());
        CHECK(fs::exists(sentinel));
    }
    {
        TempDir t("fallback-pycache-pyc");
        const fs::path sentinel = t.path / "fallback.txt";
        const fs::path sp = make_venv(t, iso_cfg, sentinel);
        write_text(sp / "__pycache__" / "anywidget.cpython-312.pyc", "fake-pyc");

        const SetupEnvironmentState st = probe_setup_environment(t.path.string());
        CHECK(fs::exists(sentinel));
    }
    {
        TempDir t("fallback-init-pyc");
        const fs::path sentinel = t.path / "fallback.txt";
        const fs::path sp = make_venv(t, iso_cfg, sentinel);
        fs::remove(sp / "torch" / "__init__.py");
        write_text(sp / "torch" / "__init__.pyc", "fake-pyc");

        const SetupEnvironmentState st = probe_setup_environment(t.path.string());
        CHECK(fs::exists(sentinel));
    }
    {
        TempDir t("fallback-init-wrong-case");
        const fs::path sentinel = t.path / "fallback.txt";
        const fs::path sp = make_venv(t, iso_cfg, sentinel);
        fs::remove(sp / "torch" / "__init__.py");
        write_text(sp / "torch" / "__INIT__.py", "");

        const SetupEnvironmentState st = probe_setup_environment(t.path.string());
        CHECK(fs::exists(sentinel));
    }
    {
        TempDir t("fallback-submod-pyc");
        const fs::path sentinel = t.path / "fallback.txt";
        const fs::path sp = make_venv(t, iso_cfg, sentinel);
        fs::remove_all(sp / "caliper" / "agent");
        write_text(sp / "caliper" / "agent.pyc", "fake-pyc");

        const SetupEnvironmentState st = probe_setup_environment(t.path.string());
        CHECK(fs::exists(sentinel));
    }

    // include-system-site-packages = true skips Tier 1 and runs run_probe_python.
    {
        TempDir t("fallback-sys");
        const fs::path sentinel = t.path / "fallback.txt";
        make_venv(t, "home = /base/bin\ninclude-system-site-packages = true\n", sentinel);

        const SetupEnvironmentState st = probe_setup_environment(t.path.string());
        CHECK(fs::exists(sentinel));
        CHECK(st.has_caliper);
        CHECK_FALSE(st.has_agent);
        CHECK(feature_installed(st, "interp"));
    }

    // Lexical scanner edge cases must fall back to Tier 2 instead of false positives or false negatives.
    const std::vector<std::pair<std::string, std::string>> lexical_fallback_cases = {
        {"reexport", "from ._internal import finish\n"},
        {"kwarg-in-call", "configure(\nfinish=True\n)\n"},
        {"backslash-if", "if False: \\\nfinish = 1\n"},
        {"backslash-def", "def _helper(): \\\nfinish = 1\n"},
        {"bare-ann", "finish: int\n"},
        {"del-tuple-multiline", "def finish():\n    pass\ndel (\n    finish,\n    other\n)\n"},
        {"del-backslash", "def finish():\n    pass\ndel \\\n    finish\n"},
        {"unclosed-bracket", "def finish():\n    pass\ndef broken(\n"},
        {"star-import-multiline", "from ._impl import \\\n    *\n"},
        {"sys-modules-replace", "import sys\ndef finish():\n    pass\nsys.modules[__name__] = object()\n"},
        {"sys-modules-absent", "import sys\nsys.modules[__name__] = object()\n"},
        {"delattr-top-level", "import sys\ndef finish():\n    pass\ndelattr(sys.modules[__name__], 'finish')\n"},
    };
    for (const auto& [label, init_src] : lexical_fallback_cases) {
        CAPTURE(label);
        TempDir t("fallback-lex-" + label);
        const fs::path sentinel = t.path / "fallback.txt";
        const fs::path sp = make_venv(t, iso_cfg, sentinel);
        write_text(sp / "caliper" / "__init__.py", init_src);

        const SetupEnvironmentState st = probe_setup_environment(t.path.string());
        CHECK(fs::exists(sentinel));
        CHECK(feature_installed(st, "interp"));
    }

    // Multiple lib/python*/site-packages directories fall back to run_probe_python.
    {
        TempDir t("fallback-multi-sp");
        const fs::path sentinel = t.path / "fallback.txt";
        make_venv(t, iso_cfg, sentinel);
        fs::create_directories(t.path / "venv" / "lib" / "python3.11" / "site-packages");

        const SetupEnvironmentState st = probe_setup_environment(t.path.string());
        CHECK(fs::exists(sentinel));
        CHECK(feature_installed(st, "interp"));
    }
}

TEST_CASE("cli setup: broken base-interpreter symlink and non-executable python fail cleanly") {
    // Broken symlink to a missing base interpreter: has_python must be false.
    {
        TempDir t("broken-symlink");
        const fs::path venv_dir = t.path / "venv";
        const fs::path venv_py = venv_dir / "bin" / "python";
        const fs::path sp = venv_dir / "lib" / "python3.12" / "site-packages";

        fs::create_directories(venv_py.parent_path());
        fs::create_symlink(fs::path("../../python/bin/missing-python3.12"), venv_py);
        write_text(venv_dir / "pyvenv.cfg", "home = /missing/bin\ninclude-system-site-packages = false\n");
        write_text(sp / "caliper" / "__init__.py", "def finish():\n    pass\n");
        write_text(sp / "caliper" / "agent" / "__init__.py", "");
        write_text(sp / "torch" / "__init__.py", "");
        write_text(sp / "torchvision" / "__init__.py", "");

        const SetupEnvironmentState st = probe_setup_environment(t.path.string());
        CHECK_FALSE(st.has_python);
        CHECK(st.python_exe.empty());
        CHECK_FALSE(st.has_caliper);
        CHECK_FALSE(st.has_agent);
        for (const auto& f : st.features) CHECK_FALSE(f.installed);
    }

    // Non-executable python binary inside an isolated venv must not report installed packages.
    {
        TempDir t("nonexec-python");
        const fs::path venv_dir = t.path / "venv";
        const fs::path venv_py = venv_dir / "bin" / "python";
        const fs::path sp = venv_dir / "lib" / "python3.12" / "site-packages";

        write_text(venv_py, "#!/bin/sh\nexit 0\n", false);
        write_text(venv_dir / "pyvenv.cfg", "home = /base/bin\ninclude-system-site-packages = false\n");
        write_text(sp / "caliper" / "__init__.py", "def finish():\n    pass\n");
        write_text(sp / "caliper" / "agent" / "__init__.py", "");
        write_text(sp / "torch" / "__init__.py", "");
        write_text(sp / "torchvision" / "__init__.py", "");

        const SetupEnvironmentState st = probe_setup_environment(t.path.string());
        CHECK_FALSE(st.has_caliper);
        CHECK_FALSE(st.has_agent);
        for (const auto& f : st.features) CHECK_FALSE(f.installed);
    }
}

TEST_CASE("cli setup: Tier 2 python probe avoids importing caliper and handles encoding, del, and case") {
    const std::string py3 = find_system_python3();
    REQUIRE_MESSAGE(!py3.empty(), "python3 is required for Tier 2 probe tests");
    std::string real_exe;
    std::string ver;
    REQUIRE(query_python_info(py3, &real_exe, &ver));

    TempDir t("tier2-real-py");
    const fs::path venv_dir = t.path / "venv";
    const fs::path venv_py = venv_dir / "bin" / "python";
    const fs::path sp = venv_dir / "lib" / ("python" + ver) / "site-packages";
    const fs::path imported_flag = t.path / "caliper_was_imported.txt";

    fs::create_directories(venv_py.parent_path());
    fs::create_symlink(fs::path(real_exe), venv_py);
    write_text(venv_dir / "pyvenv.cfg",
               "home = " + fs::path(real_exe).parent_path().string() + "\n"
               "include-system-site-packages = false\n");
    // A custom .pth file forces Tier 2 while keeping the venv isolated.
    write_text(sp / "force_tier2.pth", (t.path / "nonexistent-extra-site").string() + "\n");
    write_text(sp / "caliper" / "__init__.py",
               "with open(r\"" + imported_flag.string() + "\", \"w\") as _f:\n"
               "    _f.write(\"imported\")\n"
               "def finish() -> None:\n"
               "    pass\n");
    write_text(sp / "caliper" / "agent" / "__init__.py", "");
    write_text(sp / "torch" / "__init__.py", "");
    write_text(sp / "torchvision" / "__init__.py", "");

    const SetupEnvironmentState st_static = probe_setup_environment(t.path.string());
    CHECK(st_static.has_python);
    CHECK(st_static.has_caliper);
    CHECK(st_static.has_agent);
    CHECK(feature_installed(st_static, "torch"));
    CHECK(feature_installed(st_static, "examples"));
    CHECK_FALSE(feature_installed(st_static, "interp"));
    CHECK_FALSE(feature_installed(st_static, "notebook"));
    CHECK_FALSE(fs::exists(imported_flag));

    // UTF-8 BOM parses natively via binary ast.parse without importing caliper.
    write_text(sp / "caliper" / "__init__.py",
               "\xef\xbb\xbf"
               "with open(r\"" + imported_flag.string() + "\", \"w\") as _f:\n"
               "    _f.write(\"imported\")\n"
               "def finish() -> None:\n"
               "    pass\n");
    const SetupEnvironmentState st_bom = probe_setup_environment(t.path.string());
    CHECK(feature_installed(st_bom, "examples"));
    CHECK_FALSE(fs::exists(imported_flag));

    // PEP 263 Latin-1 identifier finish\xe9 must not collapse to finish in Tier 2.
    write_text(sp / "caliper" / "__init__.py",
               "# -*- coding: latin-1 -*-\n"
               "finish\xe9 = 1\n");
    const SetupEnvironmentState st_latin1 = probe_setup_environment(t.path.string());
    CHECK(st_latin1.has_caliper);
    CHECK_FALSE(feature_installed(st_latin1, "examples"));

    // Tuple and list del statements must prevent static false positives in Tier 2.
    write_text(sp / "caliper" / "__init__.py",
               "other = 1\n"
               "def finish():\n"
               "    pass\n"
               "del (finish, other)\n");
    const SetupEnvironmentState st_del_tuple = probe_setup_environment(t.path.string());
    CHECK_FALSE(feature_installed(st_del_tuple, "examples"));

    write_text(sp / "caliper" / "__init__.py",
               "other = 1\n"
               "def finish():\n"
               "    pass\n"
               "del [finish, other]\n");
    const SetupEnvironmentState st_del_list = probe_setup_environment(t.path.string());
    CHECK_FALSE(feature_installed(st_del_list, "examples"));

    // Exact-case submodule check in Tier 2 rejects wrong-case caliper/Agent even on APFS.
    fs::remove_all(sp / "caliper" / "agent");
    write_text(sp / "caliper" / "Agent" / "__init__.py", "");
    write_text(sp / "caliper" / "__init__.py", "def finish():\n    pass\n");
    const SetupEnvironmentState st_case_t2 = probe_setup_environment(t.path.string());
    CHECK(st_case_t2.has_caliper);
    CHECK_FALSE(st_case_t2.has_agent);
    CHECK(feature_installed(st_case_t2, "examples"));

    // Restore lowercase agent and verify dynamic __getattr__ export still resolves via Tier 2 import fallback.
    fs::remove_all(sp / "caliper" / "Agent");
    write_text(sp / "caliper" / "agent" / "__init__.py", "");
    std::error_code rm_ec;
    fs::remove(imported_flag, rm_ec);
    write_text(sp / "caliper" / "__init__.py",
               "with open(r\"" + imported_flag.string() + "\", \"w\") as _f:\n"
               "    _f.write(\"imported\")\n"
               "def __getattr__(name):\n"
               "    if name == \"finish\":\n"
               "        return lambda: None\n"
               "    raise AttributeError(name)\n");
    const SetupEnvironmentState st_dynamic = probe_setup_environment(t.path.string());
    CHECK(st_dynamic.has_caliper);
    CHECK(st_dynamic.has_agent);
    CHECK(feature_installed(st_dynamic, "examples"));
    CHECK(fs::exists(imported_flag));
}

#endif  // _WIN32
