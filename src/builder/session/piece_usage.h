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

// The largest depth that the saved blueprint of any instrument manifest
// requests for each live catalog id (requested_depths() in history.h), for the
// raw rings of the step history (rule G3). An instrument that cannot be read
// requests nothing; the first such problem is returned.
Error saved_history_depths(const std::string& workspace, std::map<std::string, std::int64_t>& depths,
                           bool scope_evaluations = false);

}  // namespace caliper_builder
