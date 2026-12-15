#include "app/desktop_settings.h"

#include "builder/workspace_files.h"
#include "net/json.h"

#include <cerrno>
#include <random>

#ifdef _WIN32
#include <windows.h>
#else
#include <sys/stat.h>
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

// Create a new staging directory beside the destination. Removal only touches
// the file and the directory this write created.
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
};
}  // namespace

DesktopSettings::Revision DesktopSettings::inspect(const fs::path& path) {
    // A replacement can have the same size and modification time. Include
    // file identity and change time to catch that and permission changes.
#ifdef _WIN32
    HANDLE file = CreateFileW(path.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                              nullptr, OPEN_EXISTING, FILE_FLAG_OPEN_REPARSE_POINT, nullptr);
    if (file == INVALID_HANDLE_VALUE) return {{static_cast<int>(GetLastError()), std::system_category()}};
    BY_HANDLE_FILE_INFORMATION info{};
    FILE_BASIC_INFO basic{};
    const bool ok = GetFileInformationByHandle(file, &info) &&
                    GetFileInformationByHandleEx(file, FileBasicInfo, &basic, sizeof(basic));
    const auto error = GetLastError();
    CloseHandle(file);
    if (!ok) return {{static_cast<int>(error), std::system_category()}};
    if (info.dwFileAttributes & (FILE_ATTRIBUTE_DIRECTORY | FILE_ATTRIBUTE_REPARSE_POINT))
        return {std::make_error_code(std::errc::invalid_argument)};
    return {{}, {info.dwVolumeSerialNumber, info.nFileIndexHigh, info.nFileIndexLow,
                 info.nFileSizeHigh, info.nFileSizeLow, uint64_t(basic.LastWriteTime.QuadPart),
                 uint64_t(basic.ChangeTime.QuadPart)}};
#else
    struct stat info{};
    if (::lstat(path.c_str(), &info) != 0) return {{errno, std::generic_category()}};
    if (!S_ISREG(info.st_mode)) return {std::make_error_code(std::errc::invalid_argument)};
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
    const StagedSettings stage(folder_);
    if (stage.dir.empty() ||
        caliper_workspace::write_regular(folder_, stage.dir.filename() / kSettings, output)) {
        note_ = kWriteError;
        return;
    }

    // Recheck both the contents and the revision just before publication.
    // A concurrent disk edit takes precedence over a stale UI choice.
    std::error_code ec;
    const fs::path marker = folder_ / kMigrated;
    if (migrate && !fs::create_directory(marker, ec)) {
        note_ = kWriteError;
        return;
    }
    const auto current = inspect(path_);
    std::string contents;
    if (!(current == revision_) ||
        (!current.missing() && (caliper_workspace::read_regular(folder_, kSettings, kMaxBytes, contents) ||
                                contents != text_ || !(inspect(path_) == current)))) {
        if (migrate) fs::remove(marker, ec);
        load(inspect(path_));
        return;
    }

    const auto staged = stage.dir / kSettings;
    if (current.missing()) {
        // Publish a new file without replacing a file that appeared after the check.
        fs::create_hard_link(staged, path_, ec);
    } else {
        fs::rename(staged, path_, ec);
    }
    if (ec) {
        std::error_code ignored;
        if (migrate) fs::remove(marker, ignored);
        load(inspect(path_));
        if (note_.empty()) note_ = kWriteError;
        return;
    }
    load(inspect(path_));
}

}  // namespace caliper_host
