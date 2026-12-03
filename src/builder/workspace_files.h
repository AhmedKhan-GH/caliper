#pragma once

#include <cstddef>
#include <filesystem>
#include <random>
#include <string>

namespace caliper_workspace {

inline constexpr char kBundledFiles[] = ".caliper-bundled-files.json";
// Estimate for the compact path/digest map of a demo with thousands of files.
inline constexpr std::size_t kBundledFilesBytes = 2 * 1024 * 1024;

// Keep incomplete files private until a rename publishes them on the same volume.
class StagingDirectory {
public:
    explicit StagingDirectory(const std::filesystem::path& parent, std::error_code& ec) {
        std::random_device random;
        do {
            auto candidate = parent / (".caliper-tmp-" + std::to_string(random()));
            if (std::filesystem::create_directory(candidate, ec)) {
                path = std::move(candidate);
                return;
            }
        } while (!ec);
    }
    StagingDirectory(const StagingDirectory&) = delete;
    StagingDirectory& operator=(const StagingDirectory&) = delete;
    ~StagingDirectory() {
        std::error_code ignored;
        if (!path.empty()) std::filesystem::remove_all(path, ignored);
    }

    std::filesystem::path path;
};

}  // namespace caliper_workspace
