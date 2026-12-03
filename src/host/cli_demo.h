#pragma once
// ============================================================================
// cli_demo.h: Demo Manager catalog loader, local install/update/remove engine,
// and `caliper demo` CLI entry point, shared with the app settings surface.
// ============================================================================
#include <atomic>
#include <cstdint>
#include <functional>
#include <istream>
#include <ostream>
#include <string>
#include <vector>

namespace caliper_host {

struct CommandLine;
struct CliContext;
struct SetupEnvironmentState;

struct DemoDownloadSpec {
    std::string id;
    std::string title;
    std::string kind;          // "huggingface", "file", "torchvision", etc.
    std::string source_repo;   // Hugging Face repo id or repo-relative path
    std::uint64_t approximate_bytes = 0;
    bool estimate = false;
    std::string size_source;
    std::string license;
    bool gated = false;
};

struct DemoRunSpec {
    std::string id;
    std::vector<std::string> instruments;
    std::string script;
    std::vector<std::string> args;
    std::string params_json = "{}";
    std::string fork_id;
    std::uint64_t fork_step = 0;
    std::string fork_params_json = "{}";
};

struct DemoSpec {
    std::string id;
    std::string example_id;
    std::string title;
    std::string kind;          // "built in" or "external"
    std::string summary;
    std::string bundled_path;
    std::string repository;
    std::string commit;
    std::string caliper_min;
    std::string python_version;
    std::string license;
    std::vector<std::string> install_args;
    std::vector<std::string> python_features;
    std::vector<DemoDownloadSpec> downloads;
    std::string default_instrument;
    std::string launch_unavailable;
    std::vector<DemoRunSpec> runs;
};

enum class DemoInstallStatus {
    BuiltIn,
    NotInstalled,
    Installed,
    UpdateAvailable,
};

const char* demo_status_word(DemoInstallStatus status);

struct DemoStatus {
    DemoSpec spec;
    DemoInstallStatus status = DemoInstallStatus::NotInstalled;
    std::string demo_dir;
    std::string installed_commit;
    std::uint64_t total_download_bytes = 0;
    bool any_size_estimate = false;
    std::vector<std::string> combined_licenses;
    bool features_installed = false;
    bool models_downloaded = false;
};

struct DemoCatalogState {
    std::string runtime_dir;
    std::string demos_dir;
    std::string catalog_source;
    std::vector<DemoStatus> demos;
};

// Loads the demo catalog in priority order:
//   1. `override_catalog_path` when non-empty
//   2. CALIPER_DEMO_CATALOG environment variable when non-empty
//   3. <resources_dir>/demos.json when it exists as a regular file
//   4. Compiled-in caliper_demos::kDemos
// Returns true on success. On error, populates `*error` (when non-null) and returns false.
bool load_demo_catalog(std::vector<DemoSpec>* out,
                       std::string* source_out = nullptr,
                       std::string* error = nullptr,
                       const std::string& override_catalog_path = {},
                       const std::string& override_resources_dir = {});

// Matches a demo by either `demo.id` or `demo.example_id`.
const DemoSpec* find_demo_by_id(const std::vector<DemoSpec>& catalog,
                                const std::string& id_or_example_id);

// Formats a download size for display (for example: "0 B", "67 MB", "~14.5 GB").
std::string format_demo_size(std::uint64_t bytes, bool estimate);

// Probes local installation status under <runtime_dir>/demos/<id>/ and combines
// with optional Python feature installation state.
DemoCatalogState probe_demos(const std::string& override_runtime_dir = {},
                             const std::string& override_catalog_path = {},
                             const SetupEnvironmentState* probed_setup = nullptr,
                             std::string* error = nullptr);

struct DemoInstallOptions {
    bool accept_license = false;
    bool no_models = false;
    bool json_output = false;
    std::string override_runtime_dir;
    std::string override_catalog_path;
    std::string exe_dir;
    std::string host_version;        // empty defaults to kHostVersionStr
    std::istream* input = nullptr;
    bool input_is_tty = false;
    // Optional async cancellation & live progress hooks (used by the Settings UI).
    const std::atomic<bool>* cancel = nullptr;
    std::function<void(std::int64_t)> on_child_pid;
    std::function<void(const std::string&)> on_progress;
};

// Installs an external demo into <runtime_dir>/demos/<id>/. Returns 0 on success.
int install_demo(const std::string& id_or_example_id,
                 const DemoInstallOptions& opts,
                 std::ostream& out,
                 std::ostream& err);

// Updates one external demo when `optional_id_or_example_id` is non-empty, or all
// installed demos with an available update when empty. Returns 0 on success.
int update_demos(const std::string& optional_id_or_example_id,
                 const DemoInstallOptions& opts,
                 std::ostream& out,
                 std::ostream& err);

// Removes an installed external demo from <runtime_dir>/demos/<id>/. Returns 0 on success.
int remove_demo(const std::string& id_or_example_id,
                const DemoInstallOptions& opts,
                std::ostream& out,
                std::ostream& err);

// Entry point for `caliper demo`.
int run_demo(const CommandLine& cl, const CliContext& ctx, std::ostream& out, std::ostream& err);

}  // namespace caliper_host
