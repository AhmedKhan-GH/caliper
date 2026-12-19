#include "pages/workspace_restore.h"
#include "pages/recent_projects.h"
#include "stderr_line.h"

#include <chrono>
#include <cstdint>
#include <filesystem>

#include "builder/app_hooks.h"

#if CALIPER_WITH_BUILDER
#include "api/command_gateway.h"
#include "builder/save_prompt.h"
#include "builder/workspace_files.h"
#include "demo_workspace.h"
#include <caliper_builder/blueprint/blueprint.h>
#include <iostream>
#endif

namespace caliper_host {

// Only the app remembers the demo workspace. An explicit workspace takes precedence.
std::string landing_workspace(const CommandLine& cl) {
    const auto options = app_session_options(cl);
#if CALIPER_WITH_BUILDER
    if (options.chosen || cl.command != CommandLine::Command::Run) return options.workspace;
    const std::filesystem::path root(caliper::demo_workspaces_root());
    std::string id;
    if (!caliper_workspace::read_regular(root, "last-demo", caliper_builder::blueprint::limits::kIdChars, id) &&
        is_valid_demo_id(id)) {
        const auto folder = std::filesystem::path(id) / "workspace";
        // A removed demo falls back to the default workspace. Ignore symlinks.
        if (!caliper_workspace::read_regular(root, folder / "session/state.json",
                [](std::FILE*, std::uintmax_t) { return std::error_code{}; }))
            return (root / folder).string();
    }
#endif
    return options.workspace;
}

LastDemo last_demo(const std::string& demo_root) {
    LastDemo last;
#if CALIPER_WITH_BUILDER
    const std::filesystem::path root(demo_root);
    std::string id;
    if (caliper_workspace::read_regular(root, "last-demo", caliper_builder::blueprint::limits::kIdChars, id) ||
        !is_valid_demo_id(id))
        return last;
    const auto folder = std::filesystem::path(id) / "workspace";
    // A removed demo does not reopen. Symlinks are ignored, as in landing_workspace().
    if (caliper_workspace::read_regular(root, folder / "session/state.json",
                                        [](std::FILE*, std::uintmax_t) { return std::error_code{}; }))
        return last;
    std::error_code ec;
    const auto written = std::filesystem::last_write_time(root / "last-demo", ec);
    if (ec) return last;
    // The file's age on its own clock, taken from the system clock's now:
    // C++17 has no conversion between the two clocks.
    const auto age = std::filesystem::file_time_type::clock::now() - written;
    const auto at = std::chrono::system_clock::now() - std::chrono::duration_cast<std::chrono::system_clock::duration>(age);
    last.id = id;
    last.opened_unix_ms = std::chrono::duration_cast<std::chrono::milliseconds>(at.time_since_epoch()).count();
#else
    (void)demo_root;
#endif
    return last;
}

#if CALIPER_WITH_BUILDER
void remember_demo_workspace(const std::string& id) {
    if (auto ec = caliper_workspace::write_regular(caliper::demo_workspaces_root(), "last-demo", id))
        caliper_host::StderrLine() << "[session] Could not remember the demo workspace: " << ec.message();
}

// On a switch, check the document in each workspace before leaving or replacing it.
void request_demo_workspace(SavePrompt& prompt, const std::string& current, const BuiltInDemo& demo,
                            std::function<void()> launch) {
    const auto target = std::filesystem::path(caliper::demo_workspaces_root()) / demo.id / "workspace";
    std::error_code ec;
    if (!std::filesystem::equivalent(current, target, ec))
        prompt.ask("open " + demo.title, std::move(launch));
    else if (!prompt.waiting())
        launch();
}

void open_demo_document(SavePrompt& prompt, const BuiltInDemo& demo, const std::string& requested,
                        DemoNavigation navigation, std::function<std::string()> resume) {
    const auto part = requested.empty() ? demo_start_instrument(demo) : requested;
    prompt.ask("open " + demo.title, [navigation, part] {
        navigation.pending_document = part;
        navigation.source = {"ui"};
        navigation.pending_mnist_script_open = navigation.mnist_script_launch;
        navigation.opening = true;
        navigation.pending_run = part;
        navigation.pending_mnist_script_run = navigation.mnist_script_launch;
    }, part, [navigation, resume = std::move(resume), fallback = demo_start_instrument(demo)] {
        const std::string id = resume();
        navigation.pending_run = id.empty() ? fallback : id;
        navigation.pending_mnist_script_run = navigation.mnist_script_launch;
    }, requested.empty());
}

#endif

}  // namespace caliper_host
