#pragma once

#include <caliper_builder/error.h>

#include <cstdint>
#include <map>
#include <set>
#include <string>
#include <utility>

namespace caliper_builder {

using PieceUsage = std::map<std::pair<std::string, std::uint32_t>, std::set<std::string>>;

// Read workspace pins from the saved blueprint named by each instrument manifest.
Error saved_piece_usage(const std::string& workspace, PieceUsage& usage);

}  // namespace caliper_builder
