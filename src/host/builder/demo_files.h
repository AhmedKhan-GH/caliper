#pragma once

#include <filesystem>
#include <string>

namespace caliper_host {

bool publish_demo_files(const std::filesystem::path& stage, const std::filesystem::path& workspace, std::string* error);

}  // namespace caliper_host
