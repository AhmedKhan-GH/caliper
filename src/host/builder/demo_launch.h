#pragma once

#include "demo_workspace.h"
#include <caliper_builder/session/runner_commands.h>
#include <caliper_builder/blueprint/blueprint.h>
#include <map>
#include <set>
#include <vector>

namespace caliper_host {

// Validates workspace pieces, chooses unused run ids, and updates the
// instruments' run bindings. capture holds the live compute programs of
// every instrument that shares a run, for capture before a view opens.
bool prepare_demo_launch(BuiltInDemo& demo, const std::string& workspace,
                         caliper_builder::blueprint::Blueprint* capture, std::string* error);

// The run of a launch of the built-in demo. The app starts the demo's run itself, with no card and no
// panel, only when all of these hold:
//   - `by_person`: the launch is the person's own action, not an agent's or the API's;
//   - the demo is built in (an installed demo starts no run here);
//   - the workspace copy of the run script has the same bytes as the app's own copy (shipped_run_script_unchanged);
//   - no run of the demo is live (starting, running or paused).
// The start passes RunStartRequest::shipped, with the script and the arguments of the app's demo.toml. A run that
// ended (finished, exited, failed or stopped) does not stop a new start, and the earlier run keeps its folder
// and its entry in the run list. A changed, missing or linked script starts nothing and raises nothing;
// demo_script_changed() tells the pages to say so. A refused start sets `error`. Always true: the launch is
// settled in the call. `started_id` names only a newly created child. `selected_id` names
// the run this launch uses, including an existing compatible run.
bool start_demo_run(const BuiltInDemo& demo, const std::string& workspace,
                    caliper_builder::ModelRunner& runner, bool by_person, std::string* error = nullptr,
                    std::string* started_id = nullptr, std::string* selected_id = nullptr);

// True when the built-in demo's run script in `workspace` is a regular file inside it with the same bytes
// as the app's own copy of the script. A missing, linked or edited script is the person's own.
bool shipped_run_script_unchanged(const BuiltInDemo& demo, const std::string& workspace);

// Whether the demo's workspace exists and its run script is not the shipped one (changed, missing or linked).
// It reads the two files again only when the size, the time or the kind of one of them changed since the
// last call for the same demo, so a page may ask in every frame.
class DemoScriptCheck {
public:
    bool changed(const BuiltInDemo& demo, const std::string& workspace);
    // The note for the pages while no run is attached, "" otherwise: kDemoScriptChangedNotice when the built-in
    // demo's script was changed, and kInstalledDemoNotice with the script's path for an installed demo that has a
    // run. A run that the person starts with Python and the app attaches to clears it.
    std::string notice(const BuiltInDemo& demo, const std::string& workspace, bool run_attached);
    // The title of that note as a page notice.
    static std::string notice_title(const BuiltInDemo& demo);

private:
    struct Entry {
        std::string key;
        bool changed = false;
    };
    std::map<std::string, Entry> cache_;
};

// True when the built-in demo has an ended run (finished, failed, stopped or exited), no live run,
// and its unchanged shipped script can be started again from the instrument page.
bool can_run_demo_again(const BuiltInDemo& demo, const std::string& workspace,
                        const std::vector<caliper_builder::RunEntry>& runs,
                        DemoScriptCheck& script_check);

// What the start screen and the instrument say when the script was changed.
inline constexpr char kDemoScriptChangedNotice[] =
    "The demo script was changed. Caliper App starts only the shipped script. "
    "Run your script with Python, and Caliper App attaches to it.";

// What they say for an installed demo, which Launch never starts. The notice adds the path of the demo's script.
inline constexpr char kInstalledDemoNotice[] =
    "Caliper App starts only the shipped MNIST demo. Run this demo's script with Python, "
    "and Caliper App attaches to it.";

// Starts only forks whose schedule appeared in an approved parent card.
// Each schedule gets one attempt. Returns an error for Activity, if any.
std::string advance_demo_forks(const BuiltInDemo& demo, caliper_builder::ModelRunner& runner,
                               std::set<std::string>& attempted);

}  // namespace caliper_host
