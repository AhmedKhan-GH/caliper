#pragma once

#include <filesystem>
#include <functional>
#include <set>
#include <string>

namespace caliper_host {

bool publish_demo_files(const std::filesystem::path& source, const std::filesystem::path& demos_root,
                        const std::filesystem::path& workspace, const std::set<std::filesystem::path>& files,
                        const std::set<std::filesystem::path>& folders, std::string* error,
                        const std::function<void(const std::string&)>& on_skip);

}  // namespace caliper_host
