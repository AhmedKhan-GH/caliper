#include "pages/workspace_restore.h"

#include "builder/app_hooks.h"

#if CALIPER_WITH_BUILDER
#include "builder/workspace_files.h"
#include "demo_workspace.h"
#include "builder/save_prompt.h"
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

#if CALIPER_WITH_BUILDER
void remember_demo_workspace(const std::string& id) {
    if (auto ec = caliper_workspace::write_regular(caliper::demo_workspaces_root(), "last-demo", id))
        std::cerr << "[session] Could not remember the demo workspace: " << ec.message() << '\n';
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
                               std::function<void(const std::string&)> open, std::function<void()> resume) {
    const auto part = requested.empty() ? demo.default_instrument : requested;
    prompt.ask("open " + demo.title, [open, part] { open(part); }, part, std::move(resume), requested.empty());
}

#endif

}  // namespace caliper_host
