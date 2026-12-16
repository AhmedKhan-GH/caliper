#pragma once
// ============================================================================
// The platform's folder chooser, for the start screen's Open Project and New
// Project's Browse (pages/landing_screen.h). On macOS it is NSOpenPanel for one
// folder, shown as a sheet on the app's window. On Linux it uses the desktop
// FileChooser portal when enabled. The app draws frames while the chooser is open.
// On the main thread between frames, `done` receives the folder path or an
// empty string for cancel or failure. If the Linux portal is unavailable, the
// chooser calls `unavailable` in place of `done` when the request supplies it.
// The landing screen uses the in-app dialog when a native chooser is unavailable.
//
// A hidden app and a test never show a native panel. native_folder_chooser()
// takes `hidden`, and with it returns a chooser that holds the request and
// shows nothing; the hidden input driver's `landing choose` answers it
// (LandingScreen::choose_folder). A test of the start screen passes its own
// chooser in LandingScreen::Context.
// ============================================================================

#include <functional>
#include <string>

struct GLFWwindow;

namespace caliper_host {

struct FolderRequest {
    std::string prompt;        // the chooser's button: "Open" for Open Project, "Choose" for a location
    std::string start;         // the folder it shows first; "" leaves the choice to the platform
    bool can_create = false;   // New Folder in the chooser, for New Project's location
    std::function<void()> unavailable = {};
};

// Answers once on the main thread, except when hidden.
using FolderChooser =
    std::function<void(const FolderRequest& request, std::function<void(const std::string& folder)> done)>;

#if defined(__APPLE__) || defined(CALIPER_HAVE_LINUX_PORTALS)
FolderChooser native_folder_chooser(GLFWwindow* window, bool hidden);
#else
static inline FolderChooser native_folder_chooser(GLFWwindow*, bool) { return nullptr; }
#endif

#ifdef __APPLE__
// Show in Finder: a Finder window with the folder selected, as JetBrains' Show
// in Finder and NSWorkspace's file viewer do. The app never calls it when hidden.
void reveal_in_finder(const std::string& folder);
#elif defined(CALIPER_HAVE_LINUX_PORTALS)
void poll_folder_picker_events();
void reveal_in_file_manager(const std::string& folder, std::function<void(bool)> done);
#endif

}  // namespace caliper_host
