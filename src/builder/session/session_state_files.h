#pragma once

#include <nlohmann/json.hpp>

#include <filesystem>

namespace caliper_builder::session_detail {

// The manifest is the commit point. All referenced blobs exist before its rename.
void publish_state(const std::filesystem::path& folder, nlohmann::json manifest);
nlohmann::json load_state(const std::filesystem::path& folder);
void quarantine_state(const std::filesystem::path& folder);

}  // namespace caliper_builder::session_detail
