#pragma once

#include <nlohmann/json.hpp>

#include <cstddef>
#include <filesystem>
#include <functional>
#include <string>

namespace caliper_builder::session_detail {

// Estimate for the manifest plus expanded texts: history, preview edits, and blueprint snapshots.
constexpr std::size_t kSessionStateBytes = std::size_t(256) << 20;

// Estimate for JSON values, containers and keys in a workspace checkpoint.
constexpr std::size_t kSessionStateNodes = 1 << 20;

// The manifest is the commit point. All referenced blobs exist before its rename.
void publish_state(const std::filesystem::path& folder, nlohmann::json manifest,
                   const std::function<void()>& before_rename = {});
nlohmann::json load_state(const std::filesystem::path& folder, std::string& cleanup_error);
void quarantine_state(const std::filesystem::path& folder);

}  // namespace caliper_builder::session_detail
