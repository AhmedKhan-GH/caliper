#pragma once

#include <functional>
#include <string>

namespace caliper_api { struct CommandSource; }

namespace caliper_host {

struct CommandLine;
struct BuiltInDemo;
class SavePrompt;

std::string landing_workspace(const CommandLine& cl);

// The last demo that the app opened, from the last-demo file of the demos'
// folder, with the file's time as when it opened; none when its workspace is
// gone (launch_choice, recent_projects.h).
struct LastDemo;
LastDemo last_demo(const std::string& demo_root);
#if CALIPER_WITH_BUILDER
void remember_demo_workspace(const std::string& id);
void request_demo_workspace(SavePrompt& prompt, const std::string& current, const BuiltInDemo& demo,
                            std::function<void()> launch);
struct DemoNavigation {
    std::string& pending_document;
    caliper_api::CommandSource& source;
    bool& pending_mnist_script_open;
    bool& opening;
    std::string& pending_run;
    bool& pending_mnist_script_run;
    bool mnist_script_launch;
};

void open_demo_document(SavePrompt& prompt, const BuiltInDemo& demo, const std::string& requested,
                        DemoNavigation navigation, std::function<std::string()> resume);
#endif

}  // namespace caliper_host
