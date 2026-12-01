#pragma once

#include <string>

// ============================================================================
// Cross-platform app-data directory lookup.
//
// Returns the canonical user-data directory for Caliper on the current OS,
// creating it on first use. Use this instead of the working directory for
// settings, caches, and small persistent state files.
//
//   macOS   : ~/Library/Application Support/Caliper/
//   Linux   : $XDG_DATA_HOME/caliper/  (fallback: ~/.local/share/caliper/)
//   Windows : %APPDATA%/Caliper/
//
// CALIPER_DATA_DIR, when set and not empty, replaces that folder for the whole
// process (it is read once, at the first lookup), and an embedder's
// set_app_data_dir_override() replaces both.
//
// THE GUARD. A test or hidden run never uses the person's own folder: in such
// a run, a lookup that would resolve to the OS folder above, because neither
// CALIPER_DATA_DIR nor an override names another, prints one line on standard
// error and ends the process with exit code 1 before anything is created or
// opened there. A run is a test or hidden run when
//   - app_data_guard() was called: the app with --hidden (main.cpp) and the
//     test binaries (tests/test_run_marker.cpp);
//   - CALIPER_HIDDEN is 1, or any CALIPER_TEST_* variable is set and not
//     empty: the input driver, the tests' hooks, and CALIPER_TEST_RUN=1, which
//     ctest sets for every entry (CaliperOfflineTests.cmake).
// A data folder given explicitly, even the OS folder itself, is used as given.
// A visible app, `caliper shot` (which keeps its stores in a temporary folder
// unless CALIPER_DATA_DIR is set) and an embedder's core are not guarded runs
// by themselves.
// ============================================================================

namespace caliper {

// Absolute path to the Caliper app-data directory. Always trailing-slash free.
// The directory is created if missing.
const std::string& app_data_dir();

// Convenience: returns app_data_dir() / filename.
std::string app_data_path(const std::string& filename);

// The app-data folder app_data_dir() returns, without creating it: for code
// that only reads, such as the read-only subcommands of the command line.
std::string app_data_location();

// Override the app-data root (embed CaliperCoreDesc.data_dir routing).
// While set, app_data_dir()/app_data_path() resolve UNDER `dir` (created if
// missing) instead of the OS default, so an embedder's metrics/artifacts/
// instrument-data land under its own per-project root. Pass "" to restore the
// default (CALIPER_DATA_DIR, else the OS folder). NOT used by the caliper exe
// (it never overrides). Set once on the create thread before
// the stores open; not intended for concurrent mutation.
void set_app_data_dir_override(const std::string& dir);

// Marks this process as a test or hidden run (THE GUARD above). `what` names
// it in the refusal and must outlive the process (a string literal). Call it
// before the first lookup; the hidden app calls it as it starts.
void app_data_guard(const char* what);

// Why this process is a test or hidden run, "" when it is not.
std::string app_data_guard_reason();

// The folder that holds the running executable, "" when the OS cannot say.
std::string executable_dir();

// The folder that holds the instruments shipped with the app: Contents/PlugIns
// inside a macOS .app bundle when present, otherwise instruments/ beside the
// executable; "" when the executable's folder is unknown.
std::string shipped_instruments_dir();

// The user instruments folder: CALIPER_USER_INSTRUMENTS_DIR when it is set and not
// empty, otherwise instruments/ under the app-data folder. Creates nothing.
std::string user_instruments_dir();

// The builder's default workspace: workspace/ under the app-data folder, so
// CALIPER_DATA_DIR moves it too. --workspace and CALIPER_WORKSPACE choose
// another (host_cli.h, workspace_choice). Creates nothing.
std::string default_workspace_dir();

// The bundle Resources folder when running inside a macOS .app bundle
// (Contents/MacOS -> Contents/Resources), "" otherwise.
std::string bundle_resources_dir();

// The folder holding shipped built-in demos (each in <sub >/demo.toml):
// Contents/Resources/examples inside a macOS .app bundle when present;
// outside a bundle, walks up at most three parent directories from
// executable_dir() looking for examples/ containing at least one <sub >/demo.toml.
// Returns "" when none is found.
std::string shipped_examples_dir();

// The root folder where built-in demos materialize their writable workspaces:
// demos/ under the app-data folder (so CALIPER_DATA_DIR moves it too, matching
// default_workspace_dir()). Creates nothing.
std::string demo_workspaces_root();

// The directory holding Caliper's private Python environment (venv/ and
// bin/uv), without creating anything: checks the app-data folder first when
// allowed by the guard, then bundle-relative and executable-relative
// share/caliper folders, and falls back to the app-data folder (or "" in a
// guarded run with no CALIPER_DATA_DIR).
std::string managed_runtime_dir();

// Path to the Python executable inside managed_runtime_dir()/venv
// (venv/bin/python on POSIX, venv/Scripts/python.exe on Windows) when it
// exists as a regular file, without resolving symlinks so pyvenv.cfg keeps
// working; "" otherwise.
std::string managed_python_executable();

} // namespace caliper
