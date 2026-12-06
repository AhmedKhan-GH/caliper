#pragma once
// ============================================================================
// demo_workspace.h: data-driven discovery and writable workspace
// materialization for built-in demos shipped under examples/<id>/demo.toml.
// ============================================================================
#include <functional>
#include <string>
#include <utility>
#include <vector>
#include "cli_demo.h"

namespace caliper_host {

struct BuiltInDemo {
    std::string id;
    std::string title;
    std::string summary;
    std::string default_instrument;
    std::string source_dir;
    std::vector<std::string> python_features;
    std::string run_script;
    std::vector<std::string> run_args;
    // Display names read from <source_dir>/instruments/*/*.caliper.toml
    // ([instrument].name), with default_instrument ordered first.
    std::vector<std::string> part_names;
    std::vector<std::string> part_ids;   // Workspace folder IDs in the same project order.
    // External installations use the same workspace and launch path.
    std::string demo_dir;
    std::string python;
    std::vector<std::pair<std::string, std::string>> environment;
    std::vector<DemoRunSpec> runs;
    std::string status;
    std::string launch_note;
    bool launchable = true;
    bool update_required = false;
};

// True when `id` is a non-empty path-safe identifier of at most 64 ASCII
// characters in [a-z0-9_-].
bool is_valid_demo_id(const std::string& id);

// The instrument that a launch without a named instrument opens: default_instrument when the demo has a folder
// of that name, else the first instrument in tab order (an edited demo.toml may still name an instrument that an
// update renamed or removed), else default_instrument unchanged when the demo lists no instrument.
std::string demo_start_instrument(const BuiltInDemo& demo);

// Scans <examples_root>/*/demo.toml (validating caliper_demo == 1 and safe id),
// reads instrument names from <source_dir>/instruments/*/*.caliper.toml, and
// returns built-in demos sorted by title (then id). Skips symlinks and invalid
// manifests cleanly.
std::vector<BuiltInDemo> discover_builtin_demos(const std::string& examples_root);

// Reads receipts and environment files without Python or Git subprocesses.
// Includes unavailable catalog entries for the Projects status display.
std::vector<BuiltInDemo> discover_external_demos(const std::string& demos_root,
                                                const std::vector<DemoSpec>& catalog);
std::vector<std::string> installed_demo_instrument_dirs(const std::vector<BuiltInDemo>& demos);

// Materializes `demo` into <demos_root>/<demo.id>/workspace by copying bundled
// regular files (demo.toml, demo.run_script, sibling .py and .ipynb files,
// instruments/, pieces/) while skipping source symlinks, refusing symlinked
// destinations or traversal, and ignoring build/cache artifacts.
// Without a previous list, installs all bundled files and records their digests.
// Later updates replace an existing file only if its digest matches the list or it
// holds the new bundled bytes already (left by an update that stopped early).
// Reports the relative path of each skipped file, piece version or instrument.
// An unchanged instrument that left the bundle is deleted, and `on_note` reports it, as it
// reports a changed one that stays in place.
bool materialize_demo_workspace(const BuiltInDemo& demo,
                                const std::string& demos_root,
                                std::string* workspace_out,
                                std::string* err = nullptr,
                                const std::function<void(const std::string&)>& on_skip = {},
                                const std::function<void(const std::string&, const std::string&)>& on_note = {});

}  // namespace caliper_host
