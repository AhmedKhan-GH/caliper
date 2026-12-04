#pragma once

#include <cstddef>
#include <filesystem>
#include <random>
#include <system_error>
#include <utility>
#include <string>

namespace caliper_workspace {

inline constexpr char kBundledFiles[] = ".caliper-bundled-files.json";
// Estimate for the compact path/digest map of a demo with thousands of files.
inline constexpr std::size_t kBundledFilesBytes = 2 * 1024 * 1024;

// Serializes file publication and recovery across processes. The system releases
// the lock when the process closes the handle or exits.
class WorkspaceLock {
public:
    WorkspaceLock(const std::filesystem::path& workspace, std::error_code& ec);
    ~WorkspaceLock();
    WorkspaceLock(const WorkspaceLock&) = delete;
    WorkspaceLock& operator=(const WorkspaceLock&) = delete;
private:
#ifdef _WIN32
    void* handle_ = nullptr;
#else
    int fd_ = -1;
#endif
};

void rename_exclusive(const std::filesystem::path& from, const std::filesystem::path& to, std::error_code& ec);

// Opens only regular files under root. Each directory stays pinned while its child opens.
std::error_code read_regular(const std::filesystem::path& root, const std::filesystem::path& relative,
                             std::size_t limit, std::string& text);

std::error_code write_regular(const std::filesystem::path& root, const std::filesystem::path& relative,
                              const std::string& text);

inline constexpr char kDemoRefresh[] = ".caliper-demo-refresh";
void recover_demo_refresh(const std::filesystem::path& workspace, std::error_code& ec);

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
