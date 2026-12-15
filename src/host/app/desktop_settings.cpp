#include "app/desktop_settings.h"

#include "builder/workspace_files.h"
#include "net/json.h"

#include <cerrno>
#include <cmath>
#include <random>
#include <string_view>

#ifdef _WIN32
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#ifdef __APPLE__
#include <stdio.h>
#elif defined(__linux__)
#include <linux/fs.h>
#include <sys/syscall.h>
#endif
#endif

namespace caliper_host {
namespace fs = std::filesystem;
using caliper_net::Json;

namespace {
constexpr char kSettings[] = "settings.json";
constexpr char kLegacy[] = "desktop-zoom.json";
constexpr char kMigrated[] = ".desktop-zoom-migrated";
constexpr char kSize[] = "interface_size";
constexpr char kWriteError[] = "Check write access for settings.json.";
constexpr std::size_t kMaxBytes = 64 << 10;

// Check the numeric tokens of an already validated JSON document. The shared
// parser can round a large integer, overflow to infinity, or underflow to zero.
bool numbers_round_trip(std::string_view text) {
    for (std::size_t i = 0; i < text.size(); ++i) {
        if (text[i] == '"') {
            while (text[++i] != '"') {
                if (text[i] == '\\') ++i;
            }
        } else if (text[i] == '-' || (text[i] >= '0' && text[i] <= '9')) {
            const auto end = text.find_first_not_of("0123456789.eE+-", i);
            const auto token = text.substr(i, end - i);
            Json value;
            if (!Json::parse(token.data(), token.size(), &value, nullptr)) return false;
            if (!value.is_int()) {
                if (value.is_integer_token() || !std::isfinite(value.as_double())) return false;
                const auto mantissa = token.substr(0, token.find_first_of("eE"));
                if (value.as_double() == 0 && mantissa.find_first_of("123456789") != mantissa.npos)
                    return false;
            }
            i += token.size() - 1;
        }
    }
    return true;
}

// Stage only new files, so an interruption during the write leaves the
// destination absent. Publish the complete file without replacing a peer's.
struct StagedSettings {
    fs::path dir;
    explicit StagedSettings(const fs::path& folder) {
        const auto candidate = folder / (".settings-write-" + std::to_string(std::random_device{}()));
        std::error_code ec;
        if (fs::create_directory(candidate, ec)) dir = candidate;
    }
    ~StagedSettings() {
        if (dir.empty()) return;
        std::error_code ec;
        fs::remove(dir / kSettings, ec);
        fs::remove(dir, ec);
    }

    bool publish(const fs::path& path, const std::string& text) const {
        if (dir.empty() || caliper_workspace::write_regular(dir.parent_path(), dir.filename() / kSettings, text))
            return false;
        const auto file = dir / kSettings;
#ifdef _WIN32
        return MoveFileExW(file.c_str(), path.c_str(), 0);
#elif defined(__APPLE__)
        return ::renamex_np(file.c_str(), path.c_str(), RENAME_EXCL) == 0;
#elif defined(__linux__) && defined(SYS_renameat2)
        return ::syscall(SYS_renameat2, AT_FDCWD, file.c_str(), AT_FDCWD, path.c_str(), RENAME_NOREPLACE) == 0;
#else
        return false;
#endif
    }
};
}  // namespace

struct DesktopSettings::File {
    std::error_code error;
#ifdef _WIN32
    HANDLE handle;
    File(const fs::path& path, bool write)
        : handle(CreateFileW(path.c_str(), write ? GENERIC_READ | GENERIC_WRITE : GENERIC_READ,
                            FILE_SHARE_READ | FILE_SHARE_DELETE | (write ? 0 : FILE_SHARE_WRITE),
                            nullptr, OPEN_EXISTING, FILE_FLAG_OPEN_REPARSE_POINT, nullptr)) {
        if (handle == INVALID_HANDLE_VALUE) error = {static_cast<int>(GetLastError()), std::system_category()};
    }
    ~File() { if (handle != INVALID_HANDLE_VALUE) CloseHandle(handle); }

    Revision revision() const {
        if (error) return {error};
        BY_HANDLE_FILE_INFORMATION info{};
        FILE_BASIC_INFO basic{};
        if (!GetFileInformationByHandle(handle, &info) ||
            !GetFileInformationByHandleEx(handle, FileBasicInfo, &basic, sizeof(basic)))
            return {{static_cast<int>(GetLastError()), std::system_category()}};
        if ((info.dwFileAttributes & (FILE_ATTRIBUTE_DIRECTORY | FILE_ATTRIBUTE_REPARSE_POINT)) ||
            GetFileType(handle) != FILE_TYPE_DISK || info.nNumberOfLinks != 1)
            return {std::make_error_code(std::errc::invalid_argument)};
        return {{}, {info.dwVolumeSerialNumber, info.nFileIndexHigh, info.nFileIndexLow,
                     info.nFileSizeHigh, info.nFileSizeLow, uint64_t(basic.LastWriteTime.QuadPart),
                     uint64_t(basic.ChangeTime.QuadPart)}};
    }

    std::ptrdiff_t read(std::string& buffer) const {
        DWORD size;
        if (!ReadFile(handle, buffer.data(), static_cast<DWORD>(buffer.size()), &size, nullptr)) return -1;
        return size;
    }

    bool write(const std::string& text, std::size_t previous_size) const {
        DWORD size;
        return SetFilePointerEx(handle, LARGE_INTEGER{}, nullptr, FILE_BEGIN) &&
               WriteFile(handle, text.data(), static_cast<DWORD>(text.size()), &size, nullptr) &&
               size == text.size() && (text.size() >= previous_size || SetEndOfFile(handle));
    }
#else
    int fd;
    explicit File(const fs::path& path)
        : fd(::open(path.c_str(), O_RDWR | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC)) {
        if (fd < 0) error = {errno, std::generic_category()};
    }
    ~File() { if (fd >= 0) ::close(fd); }

    static Revision revision(const struct stat& info) {
        if (!S_ISREG(info.st_mode) || info.st_nlink != 1)
            return {std::make_error_code(std::errc::invalid_argument)};
#ifdef __APPLE__
        const auto& modified = info.st_mtimespec;
        const auto& changed = info.st_ctimespec;
#else
        const auto& modified = info.st_mtim;
        const auto& changed = info.st_ctim;
#endif
        return {{}, {uint64_t(info.st_dev), uint64_t(info.st_ino), uint64_t(info.st_size),
                     uint64_t(modified.tv_sec), uint64_t(modified.tv_nsec),
                     uint64_t(changed.tv_sec), uint64_t(changed.tv_nsec)}};
    }

    Revision revision() const {
        if (error) return {error};
        struct stat info{};
        if (::fstat(fd, &info) != 0) return {{errno, std::generic_category()}};
        return revision(info);
    }

    std::ptrdiff_t read(std::string& buffer) const { return ::read(fd, buffer.data(), buffer.size()); }

    bool write(const std::string& text, std::size_t previous_size) const {
        return ::pwrite(fd, text.data(), text.size(), 0) == static_cast<std::ptrdiff_t>(text.size()) &&
               (text.size() >= previous_size || ::ftruncate(fd, static_cast<off_t>(text.size())) == 0);
    }
#endif
};

DesktopSettings::Revision DesktopSettings::inspect(const fs::path& path) {
    // Use identity and change time as well as size and modification time.
#ifdef _WIN32
    return File(path, false).revision();
#else
    struct stat info{};
    if (::lstat(path.c_str(), &info) != 0) return {{errno, std::generic_category()}};
    return File::revision(info);
#endif
}

void DesktopSettings::start(const fs::path& folder) {
    std::error_code ec;
    folder_ = fs::weakly_canonical(folder, ec);
    if (ec) folder_ = folder;
    path_ = folder_ / kSettings;
    load(inspect(path_));
    if (!revision_.missing()) return;

    const auto marker = fs::symlink_status(folder_ / kMigrated, ec);
    if (marker.type() != fs::file_type::not_found) return;
    std::string text;
    Json old;
    int64_t steps;
    if (caliper_workspace::read_regular(folder_, kLegacy, kMaxBytes, text) ||
        !Json::parse(text.data(), text.size(), &old, nullptr) || !old.is_object()) return;
    const auto* size = old.find("half_steps");
    if (!size || !size->get_i64(&steps) || steps < zoom_.minimum || steps > zoom_.maximum) return;
    sternbild::DesktopZoom migrated{static_cast<int>(steps)};
    write(Json::object_of({{kSize, migrated.percent()}}), true);
}

void DesktopSettings::refresh() {
    const auto current = inspect(path_);
    if (retry_read_ || !(current == revision_)) load(current);
}

void DesktopSettings::load(const Revision& revision) {
    revision_ = revision;
    zoom_ = {};
    note_.clear();
    text_.clear();
    retry_read_ = false;
    readable_ = revision.missing();
    if (readable_) return;

    const auto error = revision.error ? revision.error
                                      : caliper_workspace::read_regular(folder_, kSettings, kMaxBytes, text_);
    if (error || !(inspect(path_) == revision)) {
        retry_read_ = !revision.error && error != std::errc::file_too_large;
        note_ = error == std::errc::file_too_large ? "Reduce the size of settings.json."
                                                 : "Check read access for settings.json.";
        return;
    }

    Json object;
    if (!Json::parse(text_.data(), text_.size(), &object, nullptr) || !object.is_object()) {
        note_ = "Fix the JSON object in settings.json.";
        return;
    }
    if (!numbers_round_trip(text_)) {
        note_ = "Fix out-of-range numbers in settings.json.";
        return;
    }
    if (const auto* size = object.find(kSize)) {
        int64_t percent;
        if (size->get_i64(&percent)) {
            for (int step = zoom_.minimum; step <= zoom_.maximum; ++step) {
                const sternbild::DesktopZoom choice{step};
                if (choice.percent() == percent) {
                    zoom_ = choice;
                    readable_ = true;
                    return;
                }
            }
        }
        note_ = "Fix interface_size in settings.json.";
        return;
    }
    readable_ = true;
}

void DesktopSettings::set_zoom(sternbild::DesktopZoom zoom) {
    if (!readable_ || zoom.half_steps == zoom_.half_steps) return;
    Json object = Json::object();
    if (!revision_.missing() && !Json::parse(text_.data(), text_.size(), &object, nullptr)) return;
    object.set(kSize, zoom.percent());
    write(object, false);
}

void DesktopSettings::write(const Json& object, bool migrate) {
    const std::string output = object.dump() + '\n';
    if (output.size() > kMaxBytes) {
        note_ = "Reduce the size of settings.json.";
        return;
    }
    const auto current = inspect(path_);
    if (!(current == revision_)) {
        load(current);
        return;
    }

    bool failed = false;
    if (current.missing()) {
        if (StagedSettings(folder_).publish(path_, output)) {
            if (migrate) {
                std::error_code ec;
                fs::create_directory(folder_ / kMigrated, ec);
                failed = bool(ec);
            }
        } else {
            failed = inspect(path_).missing();
        }
    } else {
        // Read and write through the same handle. If the path changes after
        // these checks, this handle cannot write into the replacement.
#ifdef _WIN32
        const File file(path_, true);
#else
        const File file(path_);
#endif
        const auto opened = file.revision();
        if (opened.error) {
            failed = inspect(path_) == current;
        } else if (opened == current) {
            std::string contents(text_.size() + 1, '\0');
            const auto count = file.read(contents);
            if (file.revision() == opened && inspect(path_) == opened) {
                failed = count < 0;
                if (count == static_cast<std::ptrdiff_t>(text_.size()) &&
                    std::string_view(contents.data(), text_.size()) == text_)
                    failed = !file.write(output, text_.size());
            }
        }
    }
    load(inspect(path_));
    if (failed && note_.empty()) note_ = kWriteError;
}

}  // namespace caliper_host
