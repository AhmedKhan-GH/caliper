#include "workspace_files.h"

#include <array>
#include <cerrno>
#include <cstdio>
#include <vector>

#ifdef _WIN32
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <unistd.h>
#ifdef __APPLE__
#include <stdio.h>
#elif defined(__linux__)
#include <linux/fs.h>
#include <sys/syscall.h>
#endif
#endif

namespace caliper_workspace {
namespace fs = std::filesystem;

WorkspaceLock::WorkspaceLock(const fs::path& workspace, std::error_code& ec) {
    ec.clear();
    const auto path = workspace / ".caliper-files.lock";
#ifdef _WIN32
    HANDLE h = CreateFileW(path.c_str(), GENERIC_READ | GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE,
                           nullptr, OPEN_ALWAYS, FILE_FLAG_OPEN_REPARSE_POINT, nullptr);
    if (h != INVALID_HANDLE_VALUE) {
        BY_HANDLE_FILE_INFORMATION info{};
        OVERLAPPED region{};
        if (GetFileInformationByHandle(h, &info) && !(info.dwFileAttributes & FILE_ATTRIBUTE_REPARSE_POINT) &&
            LockFileEx(h, LOCKFILE_EXCLUSIVE_LOCK, 0, 1, 0, &region)) {
            handle_ = h;
            return;
        }
        CloseHandle(h);
    }
    ec = std::make_error_code(std::errc::permission_denied);
#else
    fd_ = ::open(path.c_str(), O_RDWR | O_CREAT | O_NOFOLLOW | O_CLOEXEC | O_NONBLOCK, 0600);
    if (fd_ < 0) { ec.assign(errno, std::generic_category()); return; }
    struct stat info{};
    if (::fstat(fd_, &info) || !S_ISREG(info.st_mode)) { ec = std::make_error_code(std::errc::invalid_argument); return; }
    int result;
    do { result = ::flock(fd_, LOCK_EX); } while (result < 0 && errno == EINTR);
    if (result < 0) ec.assign(errno, std::generic_category());
#endif
}
WorkspaceLock::~WorkspaceLock() {
#ifdef _WIN32
    if (handle_) CloseHandle(handle_);
#else
    if (fd_ >= 0) ::close(fd_);
#endif
}

void rename_exclusive(const fs::path& from, const fs::path& to, std::error_code& ec) {
    ec.clear();
#ifdef _WIN32
    if (!MoveFileExW(from.c_str(), to.c_str(), 0)) ec.assign(GetLastError(), std::system_category());
#elif defined(__APPLE__)
    if (::renamex_np(from.c_str(), to.c_str(), RENAME_EXCL)) ec.assign(errno, std::generic_category());
#elif defined(__linux__) && defined(SYS_renameat2)
    if (::syscall(SYS_renameat2, AT_FDCWD, from.c_str(), AT_FDCWD, to.c_str(), RENAME_NOREPLACE))
        ec.assign(errno, std::generic_category());
#else
    ec = std::make_error_code(std::errc::operation_not_supported);
#endif
}

namespace {
#ifdef _WIN32
std::error_code last_error() { return {static_cast<int>(GetLastError()), std::system_category()}; }
struct FileHandle {
    HANDLE value = INVALID_HANDLE_VALUE;
    ~FileHandle() { if (value != INVALID_HANDLE_VALUE) CloseHandle(value); }
};
#else
std::error_code last_error() { return {errno, std::generic_category()}; }
struct FileHandle {
    int value = -1;
    ~FileHandle() { if (value >= 0) ::close(value); }
};
#endif

// Anchor operations to a directory handle. On Windows, open each ancestor
// without FILE_SHARE_DELETE to keep the path stable until all handles close.
struct ParentDirectory {
#ifdef _WIN32
    fs::path path;
    std::vector<HANDLE> ancestors;
    ~ParentDirectory() { for (auto h : ancestors) CloseHandle(h); }
#else
    FileHandle dir;
#endif
    std::error_code open(const fs::path& root, const fs::path& relative, bool create) {
        if (relative.empty() || relative.has_root_path()) return std::make_error_code(std::errc::invalid_argument);
        for (const auto& part : relative)
            if (part == "." || part == ".." || part.empty()) return std::make_error_code(std::errc::invalid_argument);
        const auto parent = relative.parent_path();
#ifdef _WIN32
        path = root;
        auto part = parent.begin();
        for (;;) {
            HANDLE h = CreateFileW(path.c_str(), FILE_READ_ATTRIBUTES, FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr,
                                   OPEN_EXISTING, FILE_FLAG_OPEN_REPARSE_POINT | FILE_FLAG_BACKUP_SEMANTICS, nullptr);
            if (h == INVALID_HANDLE_VALUE) return last_error();
            ancestors.push_back(h);
            BY_HANDLE_FILE_INFORMATION info{};
            if (!GetFileInformationByHandle(h, &info)) return last_error();
            if ((info.dwFileAttributes & FILE_ATTRIBUTE_REPARSE_POINT) || !(info.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY))
                return std::make_error_code(std::errc::not_a_directory);
            if (part == parent.end()) break;
            path /= *part++;
            if (create && !CreateDirectoryW(path.c_str(), nullptr) && GetLastError() != ERROR_ALREADY_EXISTS)
                return last_error();
        }
#else
        constexpr int flags = O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC;
        dir.value = ::open(root.c_str(), flags);
        if (dir.value < 0) return last_error();
        for (const auto& part : parent) {
            if (create && ::mkdirat(dir.value, part.c_str(), 0777) && errno != EEXIST) return last_error();
            int child = ::openat(dir.value, part.c_str(), flags);
            if (child < 0) return last_error();
            ::close(dir.value);
            dir.value = child;
        }
#endif
        return {};
    }
};
}  // namespace

std::error_code read_regular(const fs::path& root, const fs::path& relative, std::size_t limit, std::string& text) {
    ParentDirectory parent;
    if (auto ec = parent.open(root, relative, false)) return ec;
    const auto name = relative.filename();
    std::array<char, 8192> buffer;
    std::string result;
    FileHandle file;
#ifdef _WIN32
    file.value = CreateFileW((parent.path / name).c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr,
                             OPEN_EXISTING, FILE_FLAG_OPEN_REPARSE_POINT, nullptr);
    if (file.value == INVALID_HANDLE_VALUE) return last_error();
    BY_HANDLE_FILE_INFORMATION info{};
    if (!GetFileInformationByHandle(file.value, &info)) return last_error();
    if ((info.dwFileAttributes & (FILE_ATTRIBUTE_DIRECTORY | FILE_ATTRIBUTE_REPARSE_POINT)) ||
        GetFileType(file.value) != FILE_TYPE_DISK) return std::make_error_code(std::errc::invalid_argument);
#else
    file.value = ::openat(parent.dir.value, name.c_str(), O_RDONLY | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK);
    if (file.value < 0) return last_error();
    struct stat info{};
    if (::fstat(file.value, &info) || !S_ISREG(info.st_mode)) return std::make_error_code(std::errc::invalid_argument);
#endif
    for (;;) {
#ifdef _WIN32
        DWORD n;
        if (!ReadFile(file.value, buffer.data(), static_cast<DWORD>(buffer.size()), &n, nullptr))
            return {static_cast<int>(GetLastError()), std::system_category()};
#else
        const auto n = ::read(file.value, buffer.data(), buffer.size());
        if (n < 0 && errno == EINTR) continue;
        if (n < 0) return {errno, std::generic_category()};
#endif
        if (!n) break;
        if (static_cast<std::size_t>(n) > limit - result.size()) return std::make_error_code(std::errc::file_too_large);
        result.append(buffer.data(), static_cast<std::size_t>(n));
    }
    text = std::move(result);
    return {};
}

// The caller holds the workspace lock. Create the temporary file exclusively,
// then publish it relative to the same pinned parent as the destination.
std::error_code write_regular(const fs::path& root, const fs::path& relative, const std::string& text) {
    ParentDirectory parent;
    if (auto ec = parent.open(root, relative, true)) return ec;
    const auto name = relative.filename();
    const fs::path temp = ".caliper-file-" + std::to_string(std::random_device{}());
    std::error_code ec;
#ifdef _WIN32
    const auto target = parent.path / name;
    const auto tmp = parent.path / temp;
    const DWORD attr = GetFileAttributesW(target.c_str());
    if (attr != INVALID_FILE_ATTRIBUTES && (attr & (FILE_ATTRIBUTE_REPARSE_POINT | FILE_ATTRIBUTE_DIRECTORY)))
        return std::make_error_code(std::errc::invalid_argument);
    HANDLE h = CreateFileW(tmp.c_str(), GENERIC_WRITE, 0, nullptr, CREATE_NEW, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (h == INVALID_HANDLE_VALUE) return last_error();
    DWORD n = 0;
    if (!WriteFile(h, text.data(), static_cast<DWORD>(text.size()), &n, nullptr) || n != text.size())
        ec = std::make_error_code(std::errc::io_error);
    if (!CloseHandle(h) && !ec) ec = last_error();
    if (!ec && !MoveFileExW(tmp.c_str(), target.c_str(), MOVEFILE_REPLACE_EXISTING)) ec = last_error();
    if (ec) DeleteFileW(tmp.c_str());
#else
    const int dir = parent.dir.value;
    struct stat status{};
    if (::fstatat(dir, name.c_str(), &status, AT_SYMLINK_NOFOLLOW) == 0) {
        if (!S_ISREG(status.st_mode)) return std::make_error_code(std::errc::invalid_argument);
    } else if (errno != ENOENT) return last_error();
    const int fd = ::openat(dir, temp.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0666);
    if (fd < 0) return last_error();
    for (std::size_t pos = 0; pos < text.size();) {
        const auto n = ::write(fd, text.data() + pos, text.size() - pos);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) { ec = std::make_error_code(std::errc::io_error); break; }
        pos += static_cast<std::size_t>(n);
    }
    if (::close(fd) && !ec) ec = last_error();
    if (!ec && ::renameat(dir, temp.c_str(), dir, name.c_str())) ec = last_error();
    if (ec) ::unlinkat(dir, temp.c_str(), 0);
#endif
    return ec;
}

// Backups are consumed by atomic renames. A second recovery can continue after
// any restored file. Restore the index last, then retire the rollback directory.
void recover_demo_refresh(const fs::path& workspace, std::error_code& ec) {
    const auto journal = workspace / kDemoRefresh;
    const auto state = fs::symlink_status(journal, ec);
    if (state.type() == fs::file_type::not_found) { ec.clear(); return; }
    if (ec) return;
    if (!fs::is_directory(state)) { ec = std::make_error_code(std::errc::not_a_directory); return; }
    if (!fs::is_directory(fs::symlink_status(journal / "incoming", ec))) {
        if (!ec) ec = std::make_error_code(std::errc::not_a_directory);
        return;
    }
    auto restore = [&](const fs::path& file, const fs::path& rel, bool existed) {
        const auto pending = fs::symlink_status(journal / "incoming" / rel, ec);
        if (pending.type() != fs::file_type::not_found) return;
        ec.clear();
        fs::path parent = workspace;
        for (const auto& part : rel.parent_path()) {
            parent /= part;
            if (!fs::is_directory(fs::symlink_status(parent, ec))) {
                if (!ec) ec = std::make_error_code(std::errc::not_a_directory);
                return;
            }
        }
        const auto dest = workspace / rel;
        const auto status = fs::symlink_status(dest, ec);
        if (status.type() == fs::file_type::not_found) ec.clear();
        else if (!ec && !fs::is_regular_file(status)) ec = std::make_error_code(std::errc::invalid_argument);
        if (ec) return;
#ifdef _WIN32
        if (fs::exists(status)) fs::permissions(dest, fs::perms::owner_write, fs::perm_options::add, ec);
        if (ec) return;
#endif
        if (existed) fs::rename(file, dest, ec);
        else fs::remove(dest, ec);
    };
    fs::path index;
    bool had_index = false;
    for (const bool existed : {false, true}) {
        const auto base = journal / (existed ? "old" : "absent");
        if (!fs::is_directory(fs::symlink_status(base, ec))) {
            if (!ec) ec = std::make_error_code(std::errc::not_a_directory);
            return;
        }
        // Finish enumeration before moving any backups out of the directory.
        std::vector<fs::path> files;
        std::size_t path_bytes = 0;
        for (fs::recursive_directory_iterator it(base, ec), end; !ec && it != end; it.increment(ec)) {
            const auto status = it->symlink_status(ec);
            if (ec) return;
            if (fs::is_directory(status)) continue;
            const auto rel = it->path().lexically_relative(base);
            if (!fs::is_regular_file(status) || *rel.begin() == kDemoRefresh || *rel.begin() == ".caliper-files.lock") {
                ec = std::make_error_code(std::errc::invalid_argument);
                return;
            }
            if (rel == kBundledFiles) { index = it->path(); had_index = existed; }
            else {
                const auto bytes = rel.generic_u8string().size();
                if (bytes > kBundledFilesBytes - path_bytes) { ec = std::make_error_code(std::errc::file_too_large); return; }
                path_bytes += bytes;
                files.push_back(rel);
            }
        }
        if (ec) return;
        for (const auto& rel : files) {
            restore(base / rel, rel, existed);
            if (ec) return;
        }
    }
    if (!index.empty()) restore(index, kBundledFiles, had_index);
    if (ec) return;
    StagingDirectory trash(workspace, ec);
    if (!ec) rename_exclusive(journal, trash.path / "retired", ec);
}
}  // namespace caliper_workspace
