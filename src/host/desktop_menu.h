#pragma once

#include <functional>
#include <memory>

struct GLFWwindow;

namespace caliper_host {

// Extends the visible macOS application's existing AppKit menu bar.
class DesktopMenu {
public:
    enum class Action { settings, open_project, new_instrument, attach_session,
                        live_page, undo, redo, command, save, close, find,
                        zoom_in, zoom_out, zoom_reset };
    using Enabled = std::function<bool(Action)>;

    DesktopMenu(GLFWwindow* window, Enabled enabled);
    ~DesktopMenu();

    // After polling native events and before ImGui::NewFrame().
    void dispatch();

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace caliper_host
