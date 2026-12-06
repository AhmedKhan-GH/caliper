#include "workspace_files.h"

#include <algorithm>
#include <array>
#include <cerrno>
#include <cstdio>
#include <memory>
#include <random>
#include <vector>

#ifdef _WIN32
#include <windows.h>
#include <fcntl.h>
#include <io.h>
#else
#include <dirent.h>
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

bool valid_bundled_file(const std::string& name, const std::string& digest) {
    if (digest.size() != 64 || digest.find_first_not_of("0123456789abcdef") != std::string::npos) return false;
    if (name.empty() || name.find('\\') != std::string::npos || name.find('\0') != std::string::npos) return false;
    const auto rel = fs::u8path(name);
    if (rel.has_root_path()) return false;
    for (const auto& part : rel)
        if (part.empty() || part == "." || part == "..") return false;
    return true;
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

WorkspaceLock::WorkspaceLock(const fs::path& workspace, std::error_code& ec, const fs::path& relative, bool wait) {
    ParentDirectory parent;
    ec = parent.open(workspace, relative / ".caliper-files.lock", false);
    if (ec) return;
#ifdef _WIN32
    HANDLE h = CreateFileW((parent.path / ".caliper-files.lock").c_str(), GENERIC_READ | GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE,
                           nullptr, OPEN_ALWAYS, FILE_FLAG_OPEN_REPARSE_POINT, nullptr);
    if (h != INVALID_HANDLE_VALUE) {
        BY_HANDLE_FILE_INFORMATION info{};
        OVERLAPPED region{};
        if (GetFileInformationByHandle(h, &info) && !(info.dwFileAttributes & FILE_ATTRIBUTE_REPARSE_POINT) &&
            LockFileEx(h, LOCKFILE_EXCLUSIVE_LOCK | (wait ? 0 : LOCKFILE_FAIL_IMMEDIATELY), 0, 1, 0, &region)) {
            handle_ = h;
            return;
        }
        const auto error = GetLastError();
        CloseHandle(h);
        if (error == ERROR_LOCK_VIOLATION) {
            ec = std::make_error_code(std::errc::resource_unavailable_try_again);
            return;
        }
    }
    ec = std::make_error_code(std::errc::permission_denied);
#else
    fd_ = ::openat(parent.dir.value, ".caliper-files.lock", O_RDWR | O_CREAT | O_NOFOLLOW | O_CLOEXEC | O_NONBLOCK, 0600);
    if (fd_ < 0) { ec.assign(errno, std::generic_category()); return; }
    struct stat info{};
    if (::fstat(fd_, &info) || !S_ISREG(info.st_mode)) { ec = std::make_error_code(std::errc::invalid_argument); return; }
    int result;
    do { result = ::flock(fd_, LOCK_EX | (wait ? 0 : LOCK_NB)); } while (result < 0 && errno == EINTR);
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

namespace {
std::error_code open_regular(const fs::path& root, const fs::path& relative, FileHandle& file, std::uintmax_t& size) {
    ParentDirectory parent;
    if (auto ec = parent.open(root, relative, false)) return ec;
    const auto name = relative.filename();
#ifdef _WIN32
    file.value = CreateFileW((parent.path / name).c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr,
                             OPEN_EXISTING, FILE_FLAG_OPEN_REPARSE_POINT, nullptr);
    if (file.value == INVALID_HANDLE_VALUE) return last_error();
    BY_HANDLE_FILE_INFORMATION info{};
    if (!GetFileInformationByHandle(file.value, &info)) return last_error();
    if ((info.dwFileAttributes & (FILE_ATTRIBUTE_DIRECTORY | FILE_ATTRIBUTE_REPARSE_POINT)) ||
        GetFileType(file.value) != FILE_TYPE_DISK) return std::make_error_code(std::errc::invalid_argument);
    size = (static_cast<std::uintmax_t>(info.nFileSizeHigh) << 32) | info.nFileSizeLow;
#else
    file.value = ::openat(parent.dir.value, name.c_str(), O_RDONLY | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK);
    if (file.value < 0) return last_error();
    struct stat info{};
    if (::fstat(file.value, &info) || !S_ISREG(info.st_mode)) return std::make_error_code(std::errc::invalid_argument);
    size = info.st_size;
#endif
    return {};
}

// On success the stream owns the descriptor.
FILE* file_stream(FileHandle& file, const char* mode) {
#ifdef _WIN32
    const int fd = _open_osfhandle(reinterpret_cast<intptr_t>(file.value), _O_BINARY | (*mode == 'r' ? _O_RDONLY : _O_WRONLY));
    if (fd < 0) return nullptr;
    file.value = INVALID_HANDLE_VALUE;
    FILE* stream = _fdopen(fd, mode);
    if (!stream) _close(fd);
    return stream;
#else
    FILE* stream = fdopen(file.value, mode);
    if (stream) file.value = -1;
    return stream;
#endif
}
} // namespace

std::error_code ensure_directory(const fs::path& root, const fs::path& relative) {
    ParentDirectory parent;
    return parent.open(root, relative / "entry", true);
}

std::error_code read_regular(const fs::path& root, const fs::path& relative, std::size_t limit, std::string& text) {
    FileHandle file;
    std::uintmax_t size;
    if (auto ec = open_regular(root, relative, file, size)) return ec;
    if (size > limit) return std::make_error_code(std::errc::file_too_large);
    std::array<char, 8192> buffer;
    std::string result;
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
namespace {
#ifdef _WIN32
std::error_code make_writable(const fs::path& path) {
    FileHandle target;
    target.value = CreateFileW(path.c_str(), FILE_READ_ATTRIBUTES | FILE_WRITE_ATTRIBUTES,
        FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr, OPEN_EXISTING, FILE_FLAG_OPEN_REPARSE_POINT, nullptr);
    FILE_BASIC_INFO info{};
    if (target.value == INVALID_HANDLE_VALUE ||
        !GetFileInformationByHandleEx(target.value, FileBasicInfo, &info, sizeof(info))) return last_error();
    if (info.FileAttributes & (FILE_ATTRIBUTE_DIRECTORY | FILE_ATTRIBUTE_REPARSE_POINT))
        return std::make_error_code(std::errc::invalid_argument);
    if (info.FileAttributes & FILE_ATTRIBUTE_READONLY) {
        info.FileAttributes &= ~FILE_ATTRIBUTE_READONLY;
        if (!info.FileAttributes) info.FileAttributes = FILE_ATTRIBUTE_NORMAL;
        if (!SetFileInformationByHandle(target.value, FileBasicInfo, &info, sizeof(info))) return last_error();
    }
    return {};
}
#endif

using Writer = std::function<bool(FILE*)>;

std::error_code write_atomic(const fs::path& root, const fs::path& relative, const Writer& write) {
    ParentDirectory parent;
    if (auto ec = parent.open(root, relative, true)) return ec;
    const auto name = relative.filename();
    const fs::path temp = ".caliper-file-" + std::to_string(std::random_device{}());
    FileHandle file;
#ifdef _WIN32
    const auto target = parent.path / name;
    const auto tmp = parent.path / temp;
    DWORD attr = GetFileAttributesW(target.c_str());
    if (attr != INVALID_FILE_ATTRIBUTES && (attr & (FILE_ATTRIBUTE_REPARSE_POINT | FILE_ATTRIBUTE_DIRECTORY)))
        return std::make_error_code(std::errc::invalid_argument);
    file.value = CreateFileW(tmp.c_str(), GENERIC_WRITE, 0, nullptr, CREATE_NEW, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (file.value == INVALID_HANDLE_VALUE) return last_error();
#else
    const int dir = parent.dir.value;
    struct stat status{};
    if (::fstatat(dir, name.c_str(), &status, AT_SYMLINK_NOFOLLOW) == 0) {
        if (!S_ISREG(status.st_mode)) return std::make_error_code(std::errc::invalid_argument);
    } else if (errno != ENOENT) return last_error();
    file.value = ::openat(dir, temp.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0666);
    if (file.value < 0) return last_error();
#endif
    std::error_code ec;
    FILE* out = file_stream(file, "wb");
    if (!out) ec = std::make_error_code(std::errc::io_error);
    else {
        const bool ok = write(out);
        if (std::fclose(out) || !ok) ec = std::make_error_code(std::errc::io_error);
    }
#ifdef _WIN32
    if (!ec && attr != INVALID_FILE_ATTRIBUTES && (attr & FILE_ATTRIBUTE_READONLY))
        ec = make_writable(target);
    if (!ec && !MoveFileExW(tmp.c_str(), target.c_str(), MOVEFILE_REPLACE_EXISTING)) ec = last_error();
    if (ec) DeleteFileW(tmp.c_str());
#else
    if (!ec && ::renameat(dir, temp.c_str(), dir, name.c_str())) ec = last_error();
    if (ec) ::unlinkat(dir, temp.c_str(), 0);
#endif
    return ec;
}
} // namespace

std::error_code write_regular(const fs::path& root, const fs::path& relative, const std::string& text) {
    return write_atomic(root, relative, [&](FILE* out) { return std::fwrite(text.data(), 1, text.size(), out) == text.size(); });
}

std::error_code read_regular(const fs::path& root, const fs::path& relative, const StreamRead& read) {
    FileHandle file;
    std::uintmax_t size;
    if (auto ec = open_regular(root, relative, file, size)) return ec;
    std::unique_ptr<FILE, decltype(&std::fclose)> in(file_stream(file, "rb"), &std::fclose);
    if (!in) return std::make_error_code(std::errc::io_error);
    return read(in.get(), size);
}

std::error_code copy_regular(const fs::path& source_root, const fs::path& from, const fs::path& dest_root,
                             const fs::path& to, const StreamCopy& copy) {
    return read_regular(source_root, from, [&](FILE* in, std::uintmax_t size) {
        return write_atomic(dest_root, to, [&](FILE* out) { return copy(in, out, size); });
    });
}

namespace {

std::error_code directory_names(const ParentDirectory& parent, std::vector<fs::path>& names) {
#ifdef _WIN32
    std::error_code ec;
    for (fs::directory_iterator it(parent.path, ec), end; !ec && it != end; it.increment(ec))
        names.push_back(it->path().filename());
    return ec;
#else
    FileHandle fd;
    fd.value = ::openat(parent.dir.value, ".", O_RDONLY | O_DIRECTORY | O_CLOEXEC);
    if (fd.value < 0) return last_error();
    DIR* stream = ::fdopendir(fd.value);
    if (!stream) return last_error();
    fd.value = -1; // closed by closedir
    errno = 0;
    while (auto* entry = ::readdir(stream)) {
        const fs::path name(entry->d_name);
        if (name != "." && name != "..") names.push_back(name);
        errno = 0;
    }
    auto ec = errno ? last_error() : std::error_code{};
    ::closedir(stream);
    return ec;
#endif
}

constexpr char marker_name[] = ".caliper-owner";
constexpr char marker_text[] = "Caliper instrument staging\n";
constexpr char stage_prefix[] = "caliper-";
bool stage_name(const fs::path& path) {
    const auto name = path.filename().u8string();
    constexpr auto prefix_size = sizeof(stage_prefix) - 1;
    if (name.size() != prefix_size + 32 || !std::equal(stage_prefix, stage_prefix + prefix_size, name.begin())) return false;
    return std::all_of(name.begin() + prefix_size, name.end(), [](auto c) {
        return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f');
    });
}
} // namespace

std::error_code make_stage(const fs::path& root, fs::path& stage) {
    std::random_device random;
    std::string name = stage_prefix;
    for (int i = 0; i < 4; ++i) {
        const auto value = static_cast<std::uint32_t>(random());
        for (int shift = 28; shift >= 0; shift -= 4)
            name += "0123456789abcdef"[(value >> shift) & 15];
    }
    stage = fs::path("instruments") / ".staging" / name;
    ParentDirectory parent;
    if (auto ec = parent.open(root, stage, true)) return ec;
#ifdef _WIN32
    if (!CreateDirectoryW((parent.path / name).c_str(), nullptr)) return last_error();
#else
    if (::mkdirat(parent.dir.value, name.c_str(), 0700)) return last_error();
#endif
    return write_regular(root, stage / marker_name, marker_text);
}

std::error_code move_directory(const fs::path& root, const fs::path& from, const fs::path& to) {
    ParentDirectory source, dest;
    if (auto ec = source.open(root, from, false)) return ec;
    if (auto ec = dest.open(root, to, false)) return ec;
    const auto a = from.filename(), b = to.filename();
#ifdef _WIN32
    const auto file = source.path / a;
    DWORD attr = GetFileAttributesW(file.c_str());
    if (attr == INVALID_FILE_ATTRIBUTES) return last_error();
    if ((attr & FILE_ATTRIBUTE_REPARSE_POINT) || !(attr & FILE_ATTRIBUTE_DIRECTORY))
        return std::make_error_code(std::errc::not_a_directory);
    if (!MoveFileExW(file.c_str(), (dest.path / b).c_str(), 0)) return last_error();
#else
    struct stat info{};
    if (::fstatat(source.dir.value, a.c_str(), &info, AT_SYMLINK_NOFOLLOW)) return last_error();
    if (!S_ISDIR(info.st_mode)) return std::make_error_code(std::errc::not_a_directory);
#ifdef __APPLE__
    if (::renameatx_np(source.dir.value, a.c_str(), dest.dir.value, b.c_str(), RENAME_EXCL)) return last_error();
#elif defined(__linux__) && defined(SYS_renameat2)
    if (::syscall(SYS_renameat2, source.dir.value, a.c_str(), dest.dir.value, b.c_str(), RENAME_NOREPLACE)) return last_error();
#else
    return std::make_error_code(std::errc::operation_not_supported);
#endif
#endif
    return {};
}

static std::error_code remove_entry(const fs::path& root, const fs::path& relative, bool directory) {
    ParentDirectory parent;
    if (auto ec = parent.open(root, relative, false)) return ec;
    const auto name = relative.filename();
#ifdef _WIN32
    const auto path = parent.path / name;
    DWORD attr = GetFileAttributesW(path.c_str());
    if (attr == INVALID_FILE_ATTRIBUTES) return last_error();
    if ((attr & FILE_ATTRIBUTE_REPARSE_POINT) || bool(attr & FILE_ATTRIBUTE_DIRECTORY) != directory)
        return std::make_error_code(std::errc::invalid_argument);
    if (directory) return RemoveDirectoryW(path.c_str()) ? std::error_code{} : last_error();
    if ((attr & FILE_ATTRIBUTE_READONLY)) {
        if (auto ec = make_writable(path)) return ec;
    }
    return DeleteFileW(path.c_str()) ? std::error_code{} : last_error();
#else
    struct stat info{};
    if (::fstatat(parent.dir.value, name.c_str(), &info, AT_SYMLINK_NOFOLLOW)) return last_error();
    if (directory ? !S_ISDIR(info.st_mode) : !S_ISREG(info.st_mode)) return std::make_error_code(std::errc::invalid_argument);
    if (::unlinkat(parent.dir.value, name.c_str(), directory ? AT_REMOVEDIR : 0)) return last_error();
    return {};
#endif
}

std::error_code remove_regular(const fs::path& root, const fs::path& relative) { return remove_entry(root, relative, false); }
std::error_code remove_empty_directory(const fs::path& root, const fs::path& relative) { return remove_entry(root, relative, true); }

static std::error_code discard_directory(const fs::path& root, const fs::path& stage, bool marker_only) {
    ParentDirectory parent;
    if (auto ec = parent.open(root, stage, false)) return ec;
    {
        ParentDirectory dir;
        if (auto ec = dir.open(root, stage / "entry", false)) return ec;
        std::vector<fs::path> names;
        if (auto ec = directory_names(dir, names)) return ec;
        // Each private folder contains at most the saved pair, including any incomplete temporary write.
        if ((marker_only && names != std::vector<fs::path>{marker_name}) || names.size() > 2) return std::make_error_code(std::errc::directory_not_empty);
        for (const auto& name : names) {
#ifdef _WIN32
            const auto path = dir.path / name;
            DWORD attr = GetFileAttributesW(path.c_str());
            if (attr == INVALID_FILE_ATTRIBUTES) return last_error();
            if (attr & (FILE_ATTRIBUTE_REPARSE_POINT | FILE_ATTRIBUTE_DIRECTORY))
                return std::make_error_code(std::errc::invalid_argument);
#else
            struct stat info{};
            if (::fstatat(dir.dir.value, name.c_str(), &info, AT_SYMLINK_NOFOLLOW)) return last_error();
            if (!S_ISREG(info.st_mode)) return std::make_error_code(std::errc::invalid_argument);
#endif
        }
        for (const auto& name : names) {
#ifdef _WIN32
            const auto path = dir.path / name;
            if (GetFileAttributesW(path.c_str()) & FILE_ATTRIBUTE_READONLY) {
                if (auto ec = make_writable(path)) return ec;
            }
            if (!DeleteFileW(path.c_str())) return last_error();
#else
            if (::unlinkat(dir.dir.value, name.c_str(), 0)) return last_error();
#endif
        }
    }
#ifdef _WIN32
    if (!RemoveDirectoryW((parent.path / stage.filename()).c_str())) return last_error();
#else
    if (::unlinkat(parent.dir.value, stage.filename().c_str(), AT_REMOVEDIR)) return last_error();
#endif
    return {};
}

std::error_code discard_stage(const fs::path& root, const fs::path& stage) {
    if (stage.parent_path() != fs::path("instruments") / ".staging" || !stage_name(stage))
        return std::make_error_code(std::errc::invalid_argument);
    std::string marker;
    if (read_regular(root, stage / marker_name, sizeof(marker_text) - 1, marker) || marker != marker_text)
        return {};  // An entry without our regular marker belongs to the user.
    auto ec = discard_directory(root, stage / kStageFiles, false);
    if (ec && ec != std::errc::no_such_file_or_directory) return ec;
    return discard_directory(root, stage, true);
}

std::error_code clean_instrument_staging(const fs::path& root) {
    const auto staging = fs::path("instruments") / ".staging";
    std::error_code ec;
    // A catalog scan of an unopened workspace must not create the workspace.
    ParentDirectory dir;
    ec = dir.open(root, staging / "entry", false);
    if (ec == std::errc::no_such_file_or_directory) return {};
    if (ec) return ec;
    WorkspaceLock lock(root, ec);
    if (ec) return ec;
    std::vector<fs::path> names;
    if (auto error = directory_names(dir, names)) return error;
    for (const auto& name : names) {
        if (stage_name(name)) {
            if (auto error = discard_stage(root, staging / name)) return error;
        }
    }
    return {};
}
}  // namespace caliper_workspace
