#pragma once
// ============================================================================
// cli_setup.h: platform-neutral feature catalog and managed Python environment
// setup shared by `caliper setup` and the app settings surface.
// ============================================================================
#include <ostream>
#include <string>
#include <vector>

namespace caliper_host {

struct CommandLine;
struct CliContext;

struct SetupFeatureSpec {
    std::string id;
    std::string title;
    std::string summary;
    std::vector<std::string> probe_modules;
    std::vector<std::string> pip_requirements;
    std::vector<std::string> uninstall_packages;
};

struct SetupFeatureStatus {
    std::string id;
    std::string title;
    std::string summary;
    bool installed = false;
};

struct SetupEnvironmentState {
    std::string runtime_dir;
    std::string python_exe;
    std::string uv_exe;
    std::string bundled_wheel;
    std::string installer_script;
    std::string home_dir;
    std::string cli_link_path;
    std::string profile_path;
    bool has_cli = false;
    bool has_python = false;
    bool has_caliper = false;
    bool has_agent = false;
    std::vector<SetupFeatureStatus> features;
};

// Optional Python feature catalog (matching pyproject.toml extras).
const std::vector<SetupFeatureSpec>& setup_features();

// Locates the uv binary: <runtime_dir>/bin/uv (uv.exe on Windows) first, then
// PATH (`path_env`). Returns "" when not found.
std::string find_setup_uv(const std::string& runtime_dir, const char* path_env);

// Searches <resources_dir>/python/caliper-*.whl (when resources_dir is
// non-empty) and <runtime_dir>/wheels/caliper-*.whl, returning the
// lexicographically highest regular file wheel path, or "" if none exists.
std::string find_bundled_wheel(const std::string& resources_dir, const std::string& runtime_dir);

// Returns <resources_dir>/install.sh when it exists as an executable regular
// file, or "" otherwise.
std::string find_bundled_installer(const std::string& resources_dir);

// Discovers the managed runtime directory, Python executable, uv binary,
// bundled wheel, bundled installer, CLI symlink, and installed features.
SetupEnvironmentState probe_setup_environment(const std::string& override_runtime_dir = {},
                                              const std::string& override_installer_script = {},
                                              const std::string& override_home_dir = {});

// Builds the argument vector to run the bundled installer for the CLI link or
// the private Python runtime; returns empty when no installer is available.
std::vector<std::string> build_cli_install_argv(const SetupEnvironmentState& state);
std::vector<std::string> build_runtime_install_argv(const SetupEnvironmentState& state);

// Plain-English summaries of the changes each setup step makes, shortening
// `state.home_dir` prefixes to `~`.
std::string cli_setup_change_summary(const SetupEnvironmentState& state);
std::string runtime_setup_change_summary(const SetupEnvironmentState& state);

// Builds the `uv pip install --python <python_exe> ...` argument vector for
// the requested feature IDs.
std::vector<std::string> build_feature_install_argv(const SetupEnvironmentState& state,
                                                    const std::vector<std::string>& feature_ids);

// Installs the requested feature IDs into the managed Python environment,
// streaming output to `out` and diagnostics to `err`. Returns 0 on success.
int install_setup_features(const SetupEnvironmentState& state,
                           const std::vector<std::string>& feature_ids,
                           std::ostream& out,
                           std::ostream& err);

// Builds the `uv pip uninstall --python <python_exe> ...` argument vector for
// the requested feature IDs, preserving packages required by other installed
// features in `state`. When `torch` is removed, torch-dependent packages of
// `examples` and `interp` are also included.
std::vector<std::string> build_feature_remove_argv(const SetupEnvironmentState& state,
                                                   const std::vector<std::string>& remove_ids);

// Removes the requested feature IDs from the managed Python environment,
// streaming output to `out` and diagnostics to `err`. Returns 0 on success.
int remove_setup_features(const SetupEnvironmentState& state,
                          const std::vector<std::string>& feature_ids,
                          std::ostream& out,
                          std::ostream& err);

// Entry point for `caliper setup`.
int run_setup(const CommandLine& cl, const CliContext& ctx, std::ostream& out, std::ostream& err);

}  // namespace caliper_host
