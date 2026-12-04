#pragma once

#include <functional>
#include <string>

namespace caliper_host {

struct CommandLine;
struct BuiltInDemo;
class SavePrompt;

std::string landing_workspace(const CommandLine& cl);
#if CALIPER_WITH_BUILDER
void remember_demo_workspace(const std::string& id);
void request_demo_workspace(SavePrompt& prompt, const std::string& current, const BuiltInDemo& demo,
                            std::function<void()> launch);
void open_demo_document(SavePrompt& prompt, const BuiltInDemo& demo, const std::string& requested,
                        std::function<void(const std::string&)> open, std::function<void()> resume);
#endif

}  // namespace caliper_host
