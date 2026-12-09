#pragma once
// ============================================================================
// The platform's folder chooser, for the start screen's Open Project and New
// Project's Browse (pages/landing_screen.h). On macOS it is NSOpenPanel for one
// folder, shown as a sheet on the app's window, as VS Code attaches its open
// dialog to its window (Electron's dialog.showOpenDialog with a window). The
// app keeps drawing frames while the sheet is open, and the answer comes back
// on the main thread, between two frames, through `done`: the folder's path,
// or "" for Cancel. The other platforms have no native chooser here, and the
// start screen draws its in-app folder dialog there.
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
};

// Takes one request; `done` answers it later, once, on the main thread.
using FolderChooser =
    std::function<void(const FolderRequest& request, std::function<void(const std::string& folder)> done)>;

#ifdef __APPLE__
// The chooser for the app's window (folder_picker_mac.mm): an NSOpenPanel sheet
// on `window`, or with `hidden` a chooser that shows nothing.
FolderChooser native_folder_chooser(GLFWwindow* window, bool hidden);
// Show in Finder: a Finder window with the folder selected, as JetBrains' Show
// in Finder and NSWorkspace's file viewer do. The app never calls it when hidden.
void reveal_in_finder(const std::string& folder);
#else
inline FolderChooser native_folder_chooser(GLFWwindow*, bool) { return nullptr; }
#endif

}  // namespace caliper_host
