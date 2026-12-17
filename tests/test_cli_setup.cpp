// Unit tests for `caliper setup` (src/host/cli_setup.h, src/host/cli_setup.cpp,
// and setup parsing in src/host/host_cli.h).
#include <doctest/doctest.h>

#include "cli_setup.h"
#include "host_cli.h"
#include "net/json.h"
#include "test_temp.h"

#include <algorithm>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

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

#ifdef __linux__
TEST_CASE("cli setup: probe_setup_environment finds the CLI of a Linux package prefix") {
    // scripts/install_linux_package.sh --prefix: the app is also the CLI, with no link in ~/.local/bin.
    TempDir t("linux-prefix");
    const fs::path prefix = t.path / "opt" / "caliper";
    const fs::path installer = prefix / "share" / "caliper" / "install.sh";
    const fs::path app = prefix / "bin" / "caliper";
    const fs::path home = t.path / "home";
    fs::create_directories(home);
    write_text(installer, "#!/bin/sh\nexit 0\n", true);
    write_text(app, "#!/bin/sh\nexit 0\n", true);

    const SetupEnvironmentState state =
        probe_setup_environment((t.path / "rt").string(), installer.string(), home.string());
    CHECK(state.cli_link_path == app.string());
    CHECK(state.has_cli);
}
#endif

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

#endif  // _WIN32
