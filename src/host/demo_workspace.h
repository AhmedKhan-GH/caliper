#pragma once
// ============================================================================
// demo_workspace.h: data-driven discovery and writable workspace
// materialization for built-in demos shipped under examples/<id>/demo.toml.
// ============================================================================
#include <string>
#include <vector>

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
};

// True when `id` is a non-empty path-safe identifier of at most 64 ASCII
// characters in [a-z0-9_-].
bool is_valid_demo_id(const std::string& id);

// Scans <examples_root>/*/demo.toml (validating caliper_demo == 1 and safe id),
// reads instrument names from <source_dir>/instruments/*/*.caliper.toml, and
// returns built-in demos sorted by title (then id). Skips symlinks and invalid
// manifests cleanly.
std::vector<BuiltInDemo> discover_builtin_demos(const std::string& examples_root);

// Materializes `demo` into <demos_root>/<demo.id>/workspace by copying bundled
// regular files (demo.toml, demo.run_script, sibling .py and .ipynb files,
// instruments/, pieces/) while skipping source symlinks, refusing symlinked
// destinations or traversal, and ignoring build/cache artifacts.
// Overwrites bundled files so updates propagate cleanly while preserving any
// extra user-created files in the workspace.
bool materialize_demo_workspace(const BuiltInDemo& demo,
                                const std::string& demos_root,
                                std::string* workspace_out,
                                std::string* err = nullptr);

}  // namespace caliper_host
