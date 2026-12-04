#pragma once

#include <functional>
#include <string>

namespace caliper_api { struct CommandSource; }

namespace caliper_host {

struct CommandLine;
struct BuiltInDemo;
class SavePrompt;

std::string landing_workspace(const CommandLine& cl);
#if CALIPER_WITH_BUILDER
void remember_demo_workspace(const std::string& id);
void request_demo_workspace(SavePrompt& prompt, const std::string& current, const BuiltInDemo& demo,
                            const std::string& instrument, std::string& pending_demo, std::string& pending_instrument);
struct DemoNavigation {
    std::string& pending_document;
    caliper_api::CommandSource& source;
    bool& opening;
    std::string& pending_run;
};

void open_demo_document(SavePrompt& prompt, const BuiltInDemo& demo, const std::string& requested,
                        DemoNavigation navigation, std::function<std::string()> resume);
#endif

}  // namespace caliper_host
