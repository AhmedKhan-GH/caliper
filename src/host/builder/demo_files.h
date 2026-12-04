#pragma once

#include <filesystem>
#include <set>
#include <string>

namespace caliper_host {

bool publish_demo_files(const std::filesystem::path& source, const std::filesystem::path& demos_root,
                        const std::filesystem::path& workspace, const std::set<std::filesystem::path>& files,
                        const std::set<std::filesystem::path>& folders, std::string* error);

}  // namespace caliper_host
