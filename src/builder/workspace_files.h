#pragma once

#include <cstddef>
#include <filesystem>
#include <cstdio>
#include <functional>
#include <system_error>
#include <utility>
#include <string>

namespace caliper_workspace {

inline constexpr char kBundledFiles[] = ".caliper-bundled-files.json";
// Estimate for the compact path/digest map of a demo with thousands of files.
inline constexpr std::size_t kBundledFilesBytes = 2 * 1024 * 1024;
// A member of the list named kRemovedPrefix + <instrument id> says that an update deleted that instrument from a
// demo workspace. Its value is the SHA-256 of the id, so that the member has the shape of every other entry
// (a relative path and a digest) and older readers accept it. A saved session reads it to tell that deletion from
// a person's own deletion outside Caliper.
inline constexpr char kRemovedPrefix[] = ".caliper-removed/";
// This entry stays under the reserved bundled list name. The path suffix is the previous canonical
// TOML digest followed by the relative blueprint path. The value is the raw digest of the current file.
inline constexpr char kRefreshedPrefix[] = ".caliper-bundled-files.json/refresh/";
bool valid_bundled_file(const std::string& name, const std::string& digest);

// Serializes workspace file changes across processes. The system releases
// the lock when the process closes the handle or exits.
class WorkspaceLock {
public:
    WorkspaceLock(const std::filesystem::path& workspace, std::error_code& ec,
                  const std::filesystem::path& relative = {}, bool wait = true);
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

std::error_code ensure_directory(const std::filesystem::path& root, const std::filesystem::path& relative);
using StreamCopy = std::function<bool(std::FILE*, std::FILE*, std::uintmax_t)>;
std::error_code copy_regular(const std::filesystem::path& source_root, const std::filesystem::path& from,
                             const std::filesystem::path& dest_root, const std::filesystem::path& to,
                             const StreamCopy& copy);
std::error_code move_directory(const std::filesystem::path& root, const std::filesystem::path& from,
                               const std::filesystem::path& to);
// Deletes one regular file, or one empty directory, below root. Each directory of the path stays pinned, and a link
// or another kind of entry is refused, so that a link in the path cannot redirect the delete.
std::error_code remove_regular(const std::filesystem::path& root, const std::filesystem::path& relative);
std::error_code remove_empty_directory(const std::filesystem::path& root, const std::filesystem::path& relative);
inline constexpr char kStageFiles[] = "files";
std::error_code make_stage(const std::filesystem::path& root, std::filesystem::path& stage);
std::error_code discard_stage(const std::filesystem::path& root, const std::filesystem::path& stage);
std::error_code clean_instrument_staging(const std::filesystem::path& root);

// Opens only regular files under root. Each directory stays pinned while its child opens.
using StreamRead = std::function<std::error_code(std::FILE*, std::uintmax_t)>;
std::error_code read_regular(const std::filesystem::path& root, const std::filesystem::path& relative,
                             const StreamRead& read);
std::error_code read_regular(const std::filesystem::path& root, const std::filesystem::path& relative,
                             std::size_t limit, std::string& text);

std::error_code write_regular(const std::filesystem::path& root, const std::filesystem::path& relative,
                              const std::string& text);

}  // namespace caliper_workspace
