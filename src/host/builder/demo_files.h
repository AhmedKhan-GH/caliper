#pragma once

#include <filesystem>
#include <functional>
#include <set>
#include <string>

namespace caliper_host {

// Reports what an update did with an instrument that left the bundle. The event is a short log label,
// and the detail is a path relative to the workspace.
using DemoFileNote = std::function<void(const std::string& event, const std::string& detail)>;

// Copies `files` from `source` into `workspace` under `demos_root` and records each digest in the bundled
// file list. An update replaces a file only when it still has its listed digest or holds the new bundled bytes
// already (left by an update that stopped early); any other content skips its group. An instrument that
// the old list names and the new bundle does not have moves to .caliper-retired/instruments/ when its folder
// is unchanged, and stays in place as the person's instrument when it is not. Without a list, nothing retires.
bool publish_demo_files(const std::filesystem::path& source, const std::filesystem::path& demos_root,
                        const std::filesystem::path& workspace, const std::set<std::filesystem::path>& files,
                        const std::set<std::filesystem::path>& folders, std::string* error,
                        const std::function<void(const std::string&)>& on_skip, const DemoFileNote& on_note = {});

}  // namespace caliper_host
