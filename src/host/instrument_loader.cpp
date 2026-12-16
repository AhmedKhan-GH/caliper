#include "instrument_loader.h"
#include "../builder/workspace_files.h"
#include "crash_guard.h"
#include "../caliper_codes.gen.h"
#include "job_system.h"
#include <toml++/toml.hpp>
#include <algorithm>
#include <atomic>
#include <mutex>
#include <cctype>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <istream>
#include <iterator>
#include <map>
#include <memory>
// With the builder, the full validation of a kind = "blueprint" instrument's blueprint
// (check_blueprint) uses the blueprint library through instrument_blueprint.h; the build defines
// CALIPER_HOST_BLUEPRINT_RUNTIME for this library only then (CMakeLists.txt).
#ifdef CALIPER_HOST_BLUEPRINT_RUNTIME
#include "instrument_blueprint.h"
#endif

#ifdef _WIN32
  #ifndef WIN32_LEAN_AND_MEAN
    #define WIN32_LEAN_AND_MEAN
  #endif
  #ifndef NOMINMAX
    #define NOMINMAX   // windows.h's min and max macros break std::min and std::max
  #endif
  #include <windows.h>
#else
  #include <dlfcn.h>
  #include <cerrno>
  #include <fcntl.h>
  #include <sys/file.h>
  #include <unistd.h>
#endif

namespace fs = std::filesystem;

namespace caliper_host {
namespace {

void* lib_open(const char* path) {
#ifdef _WIN32
    return (void*)LoadLibraryA(path);
#else
    return dlopen(path, RTLD_NOW | RTLD_LOCAL);
#endif
}
void lib_close(void* h) {
#ifdef _WIN32
    FreeLibrary((HMODULE)h);
#else
    dlclose(h);
#endif
}
void* lib_sym(void* h, const char* name) {
#ifdef _WIN32
    return (void*)GetProcAddress((HMODULE)h, name);
#else
    return dlsym(h, name);
#endif
}
std::string lib_error() {
#ifdef _WIN32
    char buf[256] = {};
    FormatMessageA(FORMAT_MESSAGE_FROM_SYSTEM, nullptr, GetLastError(),
                   0, buf, sizeof(buf), nullptr);
    return buf;
#else
    const char* e = dlerror();
    return e ? e : "unknown dlopen error";
#endif
}

#ifdef _WIN32
  constexpr const char* kExt = ".dll";
  constexpr const char* kPrefix = "";
#elif __APPLE__
  constexpr const char* kExt = ".dylib";
  constexpr const char* kPrefix = "lib";
#else
  constexpr const char* kExt = ".so";
  constexpr const char* kPrefix = "lib";
#endif

constexpr const char* kManifestSuffix = ".caliper.toml";

// <stem>.caliper.toml -> sibling (lib)?<stem>.<ext>, or "".
std::string find_binary(const fs::path& dir, const std::string& stem) {
    for (const std::string& name : {stem + kExt, kPrefix + stem + kExt}) {
        std::error_code ec;
        if (fs::is_regular_file(dir / name, ec)) return (dir / name).string();
    }
    return {};
}

long process_id() {
#ifdef _WIN32
    return (long)GetCurrentProcessId();
#else
    return (long)getpid();
#endif
}

// Serializes every stamp reader and writer in this process before taking the
// cross-process lock file.
std::mutex& stamp_mutex() {
    static std::mutex m;
    return m;
}

// A shared or exclusive lock on <data_dir>/.caliper-data.lock, held until
// destruction. The OS drops it when the process ends, so a crash never leaves
// the folder locked. The lock file stays in the folder: removing it while
// another process waits on it would let a third one take a second lock.
class StampLock {
public:
    enum class Mode { Shared, Exclusive };

    StampLock(const fs::path& dir, Mode mode) {
        const fs::path lock_path = dir / ".caliper-data.lock";
#ifdef _WIN32
        const std::wstring wpath = lock_path.wstring();
        constexpr DWORD kShare =
            FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE;
        h_ = CreateFileW(wpath.c_str(), GENERIC_READ | GENERIC_WRITE, kShare,
                         nullptr, OPEN_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
        if (h_ == INVALID_HANDLE_VALUE && mode == Mode::Shared) {
            // Read-only folder: open an existing lock file read-only so a
            // shared LockFileEx lock can still synchronize with writers.
            h_ = CreateFileW(wpath.c_str(), GENERIC_READ, kShare,
                             nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
        }
        if (h_ != INVALID_HANDLE_VALUE) {
            OVERLAPPED ov{};
            const DWORD flags = mode == Mode::Exclusive ? LOCKFILE_EXCLUSIVE_LOCK : 0;
            locked_ = LockFileEx(h_, flags, 0, 1, 0, &ov) != 0;
        }
#else
        const std::string path = lock_path.string();
        fd_ = ::open(path.c_str(), O_RDWR | O_CREAT | O_CLOEXEC, 0644);
        if (fd_ < 0 && mode == Mode::Shared && (errno == EACCES || errno == EROFS)) {
            fd_ = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
        }
        if (fd_ >= 0) {
            const int op = mode == Mode::Exclusive ? LOCK_EX : LOCK_SH;
            int rc;
            do rc = ::flock(fd_, op); while (rc != 0 && errno == EINTR);
            locked_ = rc == 0;
        }
#endif
    }
    ~StampLock() {
#ifdef _WIN32
        if (h_ != INVALID_HANDLE_VALUE) {
            if (locked_) {
                OVERLAPPED ov{};
                UnlockFileEx(h_, 0, 1, 0, &ov);
            }
            CloseHandle(h_);
        }
#else
        if (fd_ >= 0) {
            if (locked_) ::flock(fd_, LOCK_UN);
            ::close(fd_);
        }
#endif
    }
    StampLock(const StampLock&) = delete;
    StampLock& operator=(const StampLock&) = delete;
    bool locked() const { return locked_; }

private:
#ifdef _WIN32
    HANDLE h_ = INVALID_HANDLE_VALUE;
#else
    int fd_ = -1;
#endif
    bool locked_ = false;
};

uint32_t parse_stamp_table(const toml::table& t) {
    const auto* n = t["schema"].as_integer();
    if (!n || n->get() < 1 || n->get() > INT32_MAX) return 0;
    return (uint32_t)n->get();
}

// Reads and parses the stamp file. Callers must hold stamp_mutex() and
// StampLock. On Windows, opens the file with FILE_SHARE_DELETE and closes the
// handle before parsing so a concurrent writer on a non-locking filesystem is
// never blocked by std::ifstream's default share mode.
uint32_t read_data_schema_stamp_locked(const fs::path& stamp) {
    std::error_code ec;
    if (!fs::is_regular_file(stamp, ec)) return 0;
#ifdef _WIN32
    const std::wstring wpath = stamp.wstring();
    HANDLE h = CreateFileW(
        wpath.c_str(), GENERIC_READ,
        FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
        nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (h == INVALID_HANDLE_VALUE) return 0;
    std::string text;
    constexpr size_t kMaxStampBytes = 64 * 1024;
    char buf[1024];
    bool ok = false;
    for (;;) {
        DWORD got = 0;
        if (ReadFile(h, buf, (DWORD)sizeof(buf), &got, nullptr) == 0) break;
        if (got == 0) {
            ok = true;
            break;
        }
        if (text.size() + got > kMaxStampBytes) break;
        text.append(buf, got);
    }
    CloseHandle(h);
    if (!ok) return 0;
    try {
        return parse_stamp_table(toml::parse(text));
    } catch (...) {
        return 0;
    }
#else
    try {
        return parse_stamp_table(toml::parse_file(stamp.string()));
    } catch (...) {
        return 0;
    }
#endif
}

#ifdef _WIN32
std::wstring full_win_path(const fs::path& p) {
    const std::wstring raw = p.wstring();
    const DWORD needed = GetFullPathNameW(raw.c_str(), 0, nullptr, nullptr);
    if (needed == 0) return raw;
    std::wstring out(needed, L'\0');
    const DWORD written = GetFullPathNameW(raw.c_str(), needed, out.data(), nullptr);
    if (written == 0 || written >= needed) return raw;
    out.resize(written);
    return out;
}
#endif

// Writes `body` to `tmp`, flushes it, and atomically replaces `stamp` with it.
// Removes `tmp` on failure.
bool write_and_replace_stamp(const fs::path& tmp, const fs::path& stamp,
                             const std::string& body) {
#ifdef _WIN32
    const std::wstring tmp_w = tmp.wstring();
    const std::wstring stamp_w = stamp.wstring();
    // Open with DELETE so the handle can rename itself in place without a
    // close-then-reopen window, and share all modes including DELETE.
    HANDLE h = CreateFileW(
        tmp_w.c_str(),
        GENERIC_WRITE | DELETE,
        FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
        nullptr,
        CREATE_ALWAYS,
        FILE_ATTRIBUTE_NORMAL,
        nullptr);
    if (h == INVALID_HANDLE_VALUE) return false;

    const char* p = body.data();
    size_t remaining = body.size();
    while (remaining > 0) {
        DWORD written = 0;
        if (WriteFile(h, p, (DWORD)remaining, &written, nullptr) == 0 || written == 0) {
            CloseHandle(h);
            DeleteFileW(tmp_w.c_str());
            return false;
        }
        p += written;
        remaining -= written;
    }
    if (FlushFileBuffers(h) == 0) {
        CloseHandle(h);
        DeleteFileW(tmp_w.c_str());
        return false;
    }

    // Prefer FileRenameInfoEx with POSIX semantics (Windows 10 1607+ NTFS).
    // It replaces an existing target atomically even when another handle holds
    // the target open with FILE_SHARE_DELETE, leaving no temporary files behind.
    bool fallback_move = true;
#if defined(FILE_RENAME_FLAG_POSIX_SEMANTICS) && defined(FILE_RENAME_FLAG_REPLACE_IF_EXISTS)
    {
        const std::wstring dst_full = full_win_path(stamp);
        const size_t name_bytes = dst_full.size() * sizeof(wchar_t);
        const size_t buf_bytes =
            offsetof(FILE_RENAME_INFO, FileName) + name_bytes + sizeof(wchar_t);
        std::unique_ptr<unsigned char[]> buf(new unsigned char[buf_bytes]());
        auto* info = reinterpret_cast<FILE_RENAME_INFO*>(buf.get());
        info->Flags = FILE_RENAME_FLAG_REPLACE_IF_EXISTS | FILE_RENAME_FLAG_POSIX_SEMANTICS;
        info->RootDirectory = nullptr;
        info->FileNameLength = (DWORD)name_bytes;
        std::memcpy(info->FileName, dst_full.data(), name_bytes);

        if (SetFileInformationByHandle(h, FileRenameInfoEx, info, (DWORD)buf_bytes) != 0) {
            CloseHandle(h);
            return true;
        }
        const DWORD err = GetLastError();
        // Fall back to MoveFileExW only when the volume or OS does not support
        // FileRenameInfoEx. Other errors are real failures.
        fallback_move = (err == ERROR_INVALID_PARAMETER ||
                         err == ERROR_NOT_SUPPORTED ||
                         err == ERROR_INVALID_FUNCTION);
    }
#endif
    CloseHandle(h);
    if (fallback_move) {
        if (MoveFileExW(tmp_w.c_str(), stamp_w.c_str(),
                        MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH) != 0) {
            return true;
        }
    }
    DeleteFileW(tmp_w.c_str());
    return false;
#else
    std::error_code ec;
    {
        std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
        if (!out) return false;
        out.write(body.data(), (std::streamsize)body.size());
        out.flush();
        if (!out) {
            out.close();
            fs::remove(tmp, ec);
            return false;
        }
    }
    fs::rename(tmp, stamp, ec);   // replaces the old stamp in one step
    if (ec) {
        fs::remove(tmp, ec);
        return false;
    }
    return true;
#endif
}

} // namespace

uint32_t read_data_schema_stamp(const std::string& data_dir) {
    const fs::path dir(data_dir);
    std::lock_guard<std::mutex> guard(stamp_mutex());
    std::error_code ec;
    if (!fs::is_directory(dir, ec)) return 0;
    StampLock lock(dir, StampLock::Mode::Shared);
    return read_data_schema_stamp_locked(dir / kDataStampName);
}

bool raise_data_schema_stamp(const std::string& data_dir, uint32_t schema) {
    if (schema == 0) return true;
    const fs::path dir(data_dir);
    const fs::path stamp = dir / kDataStampName;
    // Two processes (or threads) raising the stamp at once would each read
    // the old value and the later rename would win, possibly with the lower
    // schema. Readers and writers also serialize under the same locks so a
    // reader never holds the stamp open across a replacement on Windows. Each
    // write goes through a temporary file of its own (process id and a
    // counter), and the stamp is read back after the rename in case the lock
    // is not honoured, as on some network file systems.
    std::lock_guard<std::mutex> guard(stamp_mutex());
    std::error_code ec;
    fs::create_directories(dir, ec);
    StampLock lock(dir, StampLock::Mode::Exclusive);
    const std::string body =
        "# Written by the Caliper host. The highest data schema that has\n"
        "# opened this folder; an instrument with a lower schema is refused.\n"
        "schema = " + std::to_string(schema) + "\n";
    static std::atomic<unsigned> counter{0};
    for (int attempt = 0; attempt < 8; attempt++) {
        if (read_data_schema_stamp_locked(stamp) >= schema) return true;
        const fs::path tmp =
            dir / (std::string(kDataStampName) + "." +
                   std::to_string(process_id()) + "." +
                   std::to_string(counter.fetch_add(1)) + ".tmp");
        if (!write_and_replace_stamp(tmp, stamp, body)) return false;
    }
    return read_data_schema_stamp_locked(stamp) >= schema;
}

std::vector<std::string> split_instrument_path(const std::string& value) {
    std::vector<std::string> out;
    size_t start = 0;
    while (start <= value.size()) {
        size_t end = value.find(kInstrumentPathSeparator, start);
        if (end == std::string::npos) end = value.size();
        if (end > start) out.push_back(value.substr(start, end - start));
        start = end + 1;
    }
    return out;
}

namespace {
bool is_manifest_name(const std::string& fname) {
    const std::string suffix = kManifestSuffix;
    return fname.size() > suffix.size() &&
           fname.compare(fname.size() - suffix.size(), suffix.size(), suffix) == 0;
}

// True when `dir` directly holds a regular file named <stem>.caliper.toml.
bool holds_manifest(const fs::path& dir) {
    std::error_code ec;
    for (fs::directory_iterator it(dir, ec), end; !ec && it != end; it.increment(ec))
        if (is_manifest_name(it->path().filename().string()) &&
            it->is_regular_file(ec))
            return true;
    return false;
}
} // namespace

std::string resolve_instrument_folder(const std::string& dir) {
    std::error_code ec;
    if (dir.empty() || !fs::is_directory(dir, ec) || holds_manifest(dir)) return dir;
    const fs::path sub = fs::path(dir) / "instruments";
    if (fs::is_directory(sub, ec) && holds_manifest(sub)) return sub.string();
    return dir;
}

namespace {
// `d` absolute against the current directory, normalised, without a
// trailing separator: "dir/" and "dir" are one folder.
fs::path absolute_folder(const std::string& d) {
    std::error_code ec;
    fs::path p = fs::absolute(fs::path(d), ec);
    if (ec) p = fs::path(d);
    p = p.lexically_normal();
    if (p.has_relative_path() && p.filename().empty()) p = p.parent_path();
    return p;
}
// A key under which two spellings of one folder, a link included, compare
// equal.
fs::path folder_key(const fs::path& p) {
    std::error_code ec;
    fs::path key = fs::weakly_canonical(p, ec);
    return ec ? p : key;
}
} // namespace

std::string workspace_instruments_dir(const std::string& workspace_dir) {
    return workspace_dir.empty() ? std::string()
                                 : (fs::path(workspace_dir) / "instruments").string();
}

std::vector<std::string> instrument_search_dirs(
    const std::vector<std::string>& command_line_dirs, const char* instrument_path_env,
    const std::string& user_dir, const std::string& shipped_dir,
    const std::string& workspace_dir) {
    std::vector<std::string> wanted = command_line_dirs;
    if (instrument_path_env)
        for (auto& d : split_instrument_path(instrument_path_env)) wanted.push_back(d);
    const size_t development = wanted.size();
    wanted.push_back(workspace_instruments_dir(workspace_dir));
    wanted.push_back(user_dir);
    wanted.push_back(shipped_dir);

    std::vector<std::string> out;
    std::vector<fs::path> seen;
    for (size_t i = 0; i < wanted.size(); i++) {
        const std::string& d = wanted[i];
        if (d.empty()) continue;
        fs::path p = absolute_folder(d);
        if (i < development) p = fs::path(resolve_instrument_folder(p.string()));
        const fs::path key = folder_key(p);
        if (std::find(seen.begin(), seen.end(), key) != seen.end()) continue;
        seen.push_back(key);
        out.push_back(p.string());
    }
    return out;
}

const char* instrument_status_word(InstrumentStatus s) {
    switch (s) {
        case InstrumentStatus::Ready:       return "READY";
        case InstrumentStatus::Active:      return "ACTIVE";
        case InstrumentStatus::Closing:     return "CLOSING";
        case InstrumentStatus::Refused:     return "REFUSED";
        case InstrumentStatus::Failed:      return "FAILED";
        case InstrumentStatus::Quarantined: return "QUARANTINED";
        case InstrumentStatus::Shadowed:    return "SHADOWED";
    }
    return "UNKNOWN";
}

std::string shadowed_reason(const std::string& winner_version,
                            const std::string& winner_folder) {
    return "Version " + winner_version + " in " + winner_folder +
           " is used instead.";
}

// ---- blueprint-based instruments -----------------------------------------------

#ifdef CALIPER_HOST_BLUEPRINT_RUNTIME
bool blueprint_runtime_available() { return true; }
int64_t blueprint_min_format_version() { return blueprint_runtime_min_format_version(); }
int64_t blueprint_format_version() { return blueprint_runtime_format_version(); }
#else
bool blueprint_runtime_available() { return false; }
int64_t blueprint_min_format_version() { return -1; }
int64_t blueprint_format_version() { return -1; }
#endif

std::string no_blueprint_runtime_reason() {
    return "Requires the blueprint runtime, which this build of Caliper does not have.";
}

std::string blueprint_version_reason(int64_t blueprint_version, int64_t host_version) {
    return "Written in blueprint format " + std::to_string(blueprint_version) +
           "; this host reads blueprint format " + std::to_string(host_version) +
           (blueprint_version > host_version ? " — update Caliper to open it." : ".");
}

std::string workspace_library_reason() {
    return "A workspace holds blueprint-based instruments only; a library instrument is "
           "installed in the user instruments folder.";
}

std::string blueprint_file_problem(const std::string& blueprint_path,
                              const std::string& manifest_file) {
    const fs::path p(blueprint_path);
    const std::string name = p.filename().string();
    std::error_code ec;
    const fs::file_status st = fs::symlink_status(p, ec);
    if (ec || !fs::exists(st)) return "blueprint file " + name + " not found next to " + manifest_file;
    // A plain file name cannot leave the folder; a link could, so none is
    // followed, wherever it points.
    if (fs::is_symlink(st))
        return "blueprint file " + name + " is a symbolic link; an instrument's blueprint is a "
               "regular file in its folder";
    if (!fs::is_regular_file(st)) return "blueprint file " + name + " is not a regular file";
    const std::uintmax_t size = fs::file_size(p, ec);
    if (ec) return "blueprint file " + name + " could not be read";
    if (size > kMaxBlueprintFileBytes) return "blueprint file " + name + " is larger than 512 KiB";
    return {};
}

bool read_blueprint_version_line(std::istream& in, int64_t& version, std::string& why) {
    auto blank = [](char c) { return c == ' ' || c == '\t' || c == '\r'; };
    std::string line;
    std::uintmax_t consumed = 0;
    bool first = true;
    while (consumed <= kMaxBlueprintFileBytes && std::getline(in, line)) {
        consumed += line.size() + 1;
        size_t i = 0;
        if (first && line.compare(0, 3, "\xEF\xBB\xBF") == 0) i = 3;   // a UTF-8 byte order mark
        first = false;
        while (i < line.size() && blank(line[i])) i++;
        if (i == line.size() || line[i] == '#') continue;
        if (line[i] == '[') break;   // a table header: top-level keys come before it
        // The key, bare or quoted; "caliper_blueprint" has no escapes.
        std::string key;
        if (line[i] == '"' || line[i] == '\'') {
            const char q = line[i];
            const size_t end = line.find(q, i + 1);
            if (end == std::string::npos) continue;
            key = line.substr(i + 1, end - i - 1);
            i = end + 1;
        } else {
            const size_t start = i;
            while (i < line.size() &&
                   (std::isalnum((unsigned char)line[i]) || line[i] == '_' || line[i] == '-'))
                i++;
            key = line.substr(start, i - start);
        }
        while (i < line.size() && blank(line[i])) i++;
        if (key != "caliper_blueprint" || i == line.size() || line[i] != '=') continue;
        i++;
        while (i < line.size() && blank(line[i])) i++;
        // A TOML decimal integer: a sign, then digits with single underscores
        // between them.
        bool negative = false;
        if (i < line.size() && (line[i] == '+' || line[i] == '-')) negative = line[i++] == '-';
        int64_t value = 0;
        int digits = 0;
        bool ok = i < line.size() && std::isdigit((unsigned char)line[i]);
        while (ok && i < line.size()) {
            const char c = line[i];
            if (std::isdigit((unsigned char)c)) {
                if (++digits > 18) { ok = false; break; }
                value = value * 10 + (c - '0');
                i++;
            } else if (c == '_' && i + 1 < line.size() &&
                       std::isdigit((unsigned char)line[i + 1])) {
                i++;
            } else {
                break;
            }
        }
        while (ok && i < line.size() && blank(line[i])) i++;
        if (!ok || (i < line.size() && line[i] != '#')) {
            why = "has a caliper_blueprint that is not a decimal integer";
            return false;
        }
        version = negative ? -value : value;
        return true;
    }
    why = "has no line caliper_blueprint = <version> before its first table";
    return false;
}

std::string format_blueprint_diagnostic(const std::string& file, const BlueprintDiagnostic& d,
                                   bool severity) {
    std::string s = file;
    if (d.line > 0) {
        s += ":" + std::to_string(d.line);
        if (d.column > 0) s += ":" + std::to_string(d.column);
    }
    s += ": ";
    if (severity) s += d.error ? "error " : "warning ";
    s += d.code + ": " + d.message;
    if (d.line <= 0 && !d.path.empty()) s += " (at " + d.path + ")";
    return s;
}

namespace {
// The longest chain of TOML key segments joined by dots, outside strings and
// comments, in parts. toml++ bounds the nesting of inline arrays and tables
// but not of dotted keys, whose every part is a nested table that it builds
// and frees recursively; the blueprint library makes the same check before it
// parses a blueprint (src/builder/blueprint/toml_form.cpp). A float has one dot, so a
// longer chain is always a key.
size_t longest_dotted_key(const std::string& s) {
    auto bare = [](char c) {
        return std::isalnum((unsigned char)c) || c == '_' || c == '-';
    };
    size_t best = 0, chain = 0;
    bool after_segment = false;
    size_t i = 0;
    while (i < s.size()) {
        const char c = s[i];
        if (c == '#') {
            while (i < s.size() && s[i] != '\n') i++;
            chain = 0;
            after_segment = false;
        } else if (c == '"' || c == '\'') {
            const std::string triple(3, c);
            const bool multi = s.compare(i, 3, triple) == 0;
            i += multi ? 3 : 1;
            while (i < s.size()) {
                if (c == '"' && s[i] == '\\') { i += 2; continue; }
                if (multi ? s.compare(i, 3, triple) == 0 : (s[i] == c || s[i] == '\n')) {
                    i += multi ? 3 : 1;
                    break;
                }
                i++;
            }
            after_segment = true;
        } else if (c == ' ' || c == '\t') {
            i++;
        } else if (c == '.') {
            chain = after_segment ? chain + 1 : 0;
            best = std::max(best, chain);
            after_segment = false;
            i++;
        } else if (bare(c)) {
            while (i < s.size() && bare(s[i])) i++;
            after_segment = true;
        } else {
            chain = 0;
            after_segment = false;
            i++;
        }
    }
    return best + 1;
}

ManifestResult manifest_failure(std::string why) {
    ManifestResult r;
    r.error = std::move(why);
    return r;
}

// A manifest that may be data from anyone (in a subfolder, or in the
// workspace's folder): at most kMaxBlueprintManifestBytes, with no dotted key of
// more than 32 parts, before toml++ parses it.
ManifestResult read_bounded_manifest(const fs::path& path, const fs::path& root) {
    std::string text;
    const auto ec = caliper_workspace::read_regular(root, path.lexically_relative(root), kMaxBlueprintManifestBytes, text);
    if (ec == std::errc::file_too_large) return manifest_failure("manifest is larger than 64 KiB");
    if (ec) return manifest_failure("manifest unreadable: " + path.string());
    if (longest_dotted_key(text) > 32)
        return manifest_failure("manifest has a dotted key of more than 32 parts");
    return parse_manifest_text(text);
}
} // namespace

InstrumentLoader::InstrumentLoader(HostCaps caps, std::string data_root)
    : caps_(std::move(caps)), data_root_(std::move(data_root)) {}

void InstrumentLoader::set_workspace(const std::string& workspace_dir) {
    workspace_dir_ = workspace_dir;
    workspace_prepared_ = workspace_dir.empty() || !caliper_workspace::clean_instrument_staging(workspace_dir);
    workspace_key_ = workspace_dir.empty()
                         ? std::string()
                         : folder_key(absolute_folder(workspace_instruments_dir(workspace_dir))).string();
}

bool InstrumentLoader::is_workspace_folder(const std::string& dir) const {
    return !workspace_key_.empty() && folder_key(absolute_folder(dir)).string() == workspace_key_;
}

void InstrumentLoader::blueprint_listing_checks(InstrumentEntry& a) const {
    const fs::path manifest(a.manifest_path);
    // instrument.blueprint is a plain file name (the parser checked), so this is a
    // file directly in the instrument's folder.
    const fs::path blueprint = manifest.parent_path() / a.manifest.blueprint;
    auto failed = [&](std::string why) {
        a.status = InstrumentStatus::Failed;
        a.status_text = std::move(why);
    };
    if (std::string why = blueprint_file_problem(blueprint.string(), manifest.filename().string());
        !why.empty())
        return failed(std::move(why));
    std::ifstream in(blueprint, std::ios::binary);
    int64_t version = 0;
    std::string why;
    if (!in) return failed("blueprint file " + a.manifest.blueprint + " could not be read");
    if (!read_blueprint_version_line(in, version, why))
        return failed("blueprint file " + a.manifest.blueprint + " " + why);
    a.blueprint_path = blueprint.string();

    // Of the checks before dlopen, only min_host applies to a kind = "blueprint"
    // instrument (the parser refused the keys of the others). negotiate() gives
    // its text; the epoch it compares first is the host's own here, since a
    // kind = "blueprint" instrument has none.
    InstrumentManifest m = a.manifest;
    m.abi_epoch = caps_.abi_epoch;
    if (auto n = negotiate(m, caps_); !n.ok) {
        a.status = InstrumentStatus::Refused;
        a.status_text = n.reason;
    } else if (!blueprint_runtime_available()) {
        a.status = InstrumentStatus::Refused;
        a.status_text = no_blueprint_runtime_reason();
    } else if (version < blueprint_min_format_version() || version > blueprint_format_version()) {
        a.status = InstrumentStatus::Refused;
        a.status_text = blueprint_version_reason(version, blueprint_format_version());
    } else {
        a.status = InstrumentStatus::Ready;
    }
}

int InstrumentLoader::scan(const std::vector<std::string>& dirs) {
    int added = 0;
    for (const std::string& d : dirs) added += scan(d);
    return added;
}

int InstrumentLoader::scan(const std::string& dir) {
    const int rank = next_rank_++;
    if (is_workspace_folder(dir)) {
        workspace_rank_ = rank;
        if (!workspace_prepared_) return 0;
    }
    return scan_at(dir, rank);
}

bool InstrumentLoader::scan_selected(const fs::path& manifest) {
    if (!entries_.empty() || !is_manifest_name(manifest.filename().string())) return false;
    add_manifest(fs::absolute(manifest).lexically_normal(), next_rank_++, false, false, true);
    return !entries_.empty();
}

int InstrumentLoader::rescan_workspace(int* library_index) {
    if (workspace_key_.empty()) return 0;
    if (!workspace_prepared_) {
        workspace_prepared_ = !caliper_workspace::clean_instrument_staging(workspace_dir_);
        if (!workspace_prepared_) return -1;
    }
    const InstrumentEntry* library = nullptr;
    if (library_index && *library_index >= 0 && *library_index < count() && !in_workspace(*library_index))
        library = &at(*library_index);
    entries_.erase(std::remove_if(entries_.begin(), entries_.end(),
                                  [&](const auto& entry) { return entry->search_rank == workspace_rank_; }),
                   entries_.end());
    if (workspace_rank_ < 0) workspace_rank_ = next_rank_++;
    const int added = scan_at(workspace_instruments_dir(workspace_dir_), workspace_rank_);
    // scan_at() chooses copies again only when the folder exists.
    resolve_duplicates();
    if (library_index && library) {
        const auto it = std::find_if(entries_.begin(), entries_.end(), [&](const auto& entry) { return entry.get() == library; });
        *library_index = static_cast<int>(it - entries_.begin());
    }
    return added;
}

int InstrumentLoader::scan_at(const std::string& dir, int rank) {
    std::error_code ec;
    if (!fs::is_directory(dir, ec)) return 0;
    const bool workspace = is_workspace_folder(dir);

    int added = 0;
    std::vector<fs::path> subfolders;
    for (const auto& e : fs::directory_iterator(dir, ec)) {
        const std::string fname = e.path().filename().string();
        std::error_code fec;
        if (e.is_regular_file(fec)) {
            if (is_manifest_name(fname)) added += add_manifest(e.path(), rank, false, workspace);
        } else if (!fname.empty() && fname[0] != '.' && !e.is_symlink(fec) &&
                   e.is_directory(fec) && subfolders.size() < kMaxBlueprintSubfolders) {
            subfolders.push_back(e.path());
        }
    }
    // Blueprint-based instruments are folders: one level down, a manifest of kind "blueprint".
    size_t read_below = 0;
    for (const fs::path& sub : subfolders) {
        std::error_code sec;
        for (fs::directory_iterator it(sub, sec), end;
             !sec && it != end && read_below < kMaxBlueprintSubfolders; it.increment(sec)) {
            std::error_code fec;
            if (!is_manifest_name(it->path().filename().string()) || !it->is_regular_file(fec))
                continue;
            read_below++;
            added += add_manifest(it->path(), rank, true, workspace);
        }
    }
    resolve_duplicates();
    // By name; copies of one instrument newest first, then in search order.
    std::sort(entries_.begin(), entries_.end(),
              [](const auto& a, const auto& b) {
                  if (a->manifest.name != b->manifest.name)
                      return a->manifest.name < b->manifest.name;
                  if (int c = semver_cmp(a->manifest.version, b->manifest.version))
                      return c > 0;
                  return a->search_rank < b->search_rank;
              });
    return added;
}

int InstrumentLoader::add_manifest(const fs::path& path, int rank, bool in_subfolder,
                                   bool in_workspace, bool bounded) {
    const std::string fname = path.filename().string();
    // A manifest beside its library is read as it always was; one that may
    // be data from anyone is read with bounds first.
    const ManifestResult parsed = bounded || in_subfolder || in_workspace
                                      ? read_bounded_manifest(fs::absolute(path).lexically_normal(),
                                              fs::absolute(in_workspace ? fs::path(workspace_dir_) : path.parent_path()).lexically_normal())
                                      : parse_manifest_file(path.string());
    // Library instruments are flat: outside the workspace a subfolder adds
    // kind = "blueprint" instruments only, and anything else in it is not looked at, as before.
    if (in_subfolder && !in_workspace && parsed.manifest.kind != InstrumentKind::Blueprint) return 0;

    InstrumentEntry entry;
    entry.folder = path.parent_path().string();
    entry.manifest_path = path.string();
    entry.search_rank = rank;
    if (!parsed.ok) {
        entry.manifest.name = fname;
        entry.manifest.kind = parsed.manifest.kind;
        entry.status = InstrumentStatus::Failed;
        entry.status_text = parsed.error;
        entries_.push_back(std::make_unique<InstrumentEntry>(std::move(entry)));
        return 1;
    }
    entry.manifest = parsed.manifest;
    // The id becomes a path under the data root. The parser already
    // refuses ids outside [a-z0-9.-]; this re-check is the boundary's own
    // guarantee, independent of where the manifest came from.
    if (!is_valid_instrument_id(entry.manifest.id)) {
        entry.manifest.name = fname;
        entry.status = InstrumentStatus::Failed;
        entry.status_text = "instrument id is not path-safe: " + entry.manifest.id;
        entries_.push_back(std::make_unique<InstrumentEntry>(std::move(entry)));
        return 1;
    }
    if (entry.manifest.kind == InstrumentKind::Blueprint) {
        // No library, no data folder: nothing of it is ever mapped or called.
        blueprint_listing_checks(entry);
        entries_.push_back(std::make_unique<InstrumentEntry>(std::move(entry)));
        return 1;
    }
    if (in_workspace) {
        entry.status = InstrumentStatus::Refused;
        entry.status_text = workspace_library_reason();
        entries_.push_back(std::make_unique<InstrumentEntry>(std::move(entry)));
        return 1;
    }
    entry.data_dir = data_root_ + "/" + entry.manifest.id;

    const std::string stem =
        fname.substr(0, fname.size() - std::string(kManifestSuffix).size());
    entry.dylib_path = find_binary(path.parent_path(), stem);
    const uint32_t stored = entry.manifest.data_schema
                                ? read_data_schema_stamp(entry.data_dir)
                                : 0;
    if (entry.dylib_path.empty()) {
        entry.status = InstrumentStatus::Failed;
        entry.status_text = "instrument binary not found next to " + fname;
    } else if (auto n = negotiate(entry.manifest, caps_, stored); !n.ok) {
        entry.status = InstrumentStatus::Refused;
        entry.status_text = n.reason;
        if (process_factory_ && n.missing_service) {
            entry.refusal_code = caliper_codes::kAppInstrumentProcessService;
            entry.status_text = entry.refusal_code + ": " + n.reason;
        }
    } else {
        entry.status = InstrumentStatus::Ready;
    }
    entries_.push_back(std::make_unique<InstrumentEntry>(std::move(entry)));
    return 1;
}

// Recomputed from scratch after every scan: a Shadowed copy passed every
// check, so it is a candidate again until the comparison says otherwise.
void InstrumentLoader::resolve_duplicates() {
    for (const auto& a : entries_)
        if (a->status == InstrumentStatus::Shadowed) {
            a->status = InstrumentStatus::Ready;
            a->status_text.clear();
        }
    // The chosen copy of each id: the highest version among the Ready
    // copies; among equal versions the one found first (then, within one
    // folder, the first library path, so the choice never depends on the
    // order the folder lists its files in).
    // A kind = "blueprint" instrument's file is its blueprint; a library instrument's, its library.
    auto location = [](const InstrumentEntry& a) -> const std::string& {
        return a.manifest.kind == InstrumentKind::Blueprint ? a.blueprint_path : a.dylib_path;
    };
    // Keep the ID with a running library until teardown or child exit.
    auto in_use = [](const InstrumentEntry& entry) {
        return entry.status == InstrumentStatus::Active || entry.process != nullptr;
    };
    auto better = [&](const InstrumentEntry& a, const InstrumentEntry& b) {
        if (in_use(a) != in_use(b)) return in_use(a);
        if (int c = semver_cmp(a.manifest.version, b.manifest.version)) return c > 0;
        if (a.search_rank != b.search_rank) return a.search_rank < b.search_rank;
        return location(a) < location(b);
    };
    std::map<std::string, const InstrumentEntry*> chosen;
    for (const auto& entry : entries_) {
        const auto& a = *entry;
        if (a.status != InstrumentStatus::Ready && !in_use(a)) continue;
        auto [it, inserted] = chosen.emplace(a.manifest.id, &a);
        if (!inserted && better(a, *it->second)) it->second = &a;
    }
    for (const auto& entry : entries_) {
        auto& a = *entry;
        if (a.status != InstrumentStatus::Ready) continue;
        const InstrumentEntry* best = chosen[a.manifest.id];
        if (best == &a) continue;
        a.status = InstrumentStatus::Shadowed;
        a.status_text = shadowed_reason(best->manifest.version, best->folder);
    }
}

std::string InstrumentLoader::saved_id(const InstrumentEntry& entry) const {
    if (workspace_rank_ < 0 || entry.search_rank != workspace_rank_ ||
        entry.manifest.kind != InstrumentKind::Blueprint) return {};
    const std::filesystem::path folder(entry.folder);
    const auto id = folder.filename().string();
    return std::filesystem::path(entry.manifest_path) == folder / (id + ".caliper.toml") ? id : std::string{};
}

int InstrumentLoader::find(const std::string& id) const {
    int fallback = -1;
    for (int i = 0; i < count(); i++) {
        const InstrumentEntry& a = at(i);
        if (a.manifest.id != id) continue;
        if (a.status == InstrumentStatus::Ready || a.status == InstrumentStatus::Active || a.process) return i;
        if (fallback < 0 && a.status != InstrumentStatus::Shadowed) fallback = i;
    }
    return fallback;
}

bool InstrumentLoader::open_and_check(InstrumentEntry& a) {
    auto fail = [&](std::string why) {
        a.status = InstrumentStatus::Failed;
        a.status_text = std::move(why);
        return false;
    };

    // The stamp may have been raised since scan() (another copy of the
    // instrument, or another process using the same data folder): checked again
    // before the library is opened.
    if (a.manifest.data_schema != 0) {
        const uint32_t stored = read_data_schema_stamp(a.data_dir);
        if (a.manifest.data_schema < stored) {
            a.status = InstrumentStatus::Refused;
            a.status_text = data_schema_reason(stored, a.manifest.data_schema);
            return false;
        }
    }

    if (!a.handle) {
        a.handle = lib_open(a.dylib_path.c_str());
        if (!a.handle) return fail("load failed: " + lib_error());
        auto get_desc = (const CaliperInstrumentDescriptor* (*)(void))
            lib_sym(a.handle, CALIPER_DESCRIPTOR_SYMBOL);
        if (!get_desc)
            return fail(std::string("missing export ") + CALIPER_DESCRIPTOR_SYMBOL);
        a.desc = get_desc();
    }

    // Descriptor sanity: the binary must agree with its manifest (§14).
    const auto* d = a.desc;
    if (!d || d->struct_size < sizeof(CaliperInstrumentDescriptor))
        return fail("descriptor missing or truncated");
    if (d->abi_epoch != caps_.abi_epoch)
        return fail("descriptor ABI epoch disagrees with manifest");
    if (!d->id || a.manifest.id != d->id)
        return fail("descriptor id disagrees with manifest");
    if (!d->version || a.manifest.version != d->version)
        return fail("descriptor version disagrees with manifest");
    if (!d->api.create || !d->api.destroy || !d->api.initialize ||
        !d->api.frame || !d->api.cleanup)
        return fail("descriptor function table incomplete");

    // The descriptor's required_services is the binary's own declaration —
    // the source of truth. negotiate() checked the MANIFEST's list before
    // dlopen (the fast path); a manifest that under-declares must not let an
    // instrument run against a host missing a service it will call. Same card
    // text as the manifest refusal. The image stays mapped like every other
    // post-dlopen failure (close_all never dlcloses).
    if (d->required_services)
        for (const char* const* s = d->required_services; *s; ++s)
            if ((service_check_ && !service_check_(*s)) || !caps_.services.count(*s)) {
                a.status = InstrumentStatus::Refused;
                a.status_text = missing_service_reason(*s);
                return false;
            }
    return true;
}

bool InstrumentLoader::check_blueprint(int idx, std::vector<BlueprintDiagnostic>* diagnostics) {
    if (diagnostics) diagnostics->clear();
    if (idx < 0 || idx >= count()) return false;
    InstrumentEntry& a = at(idx);
    if (a.manifest.kind != InstrumentKind::Blueprint || a.blueprint_path.empty() ||
        (a.status != InstrumentStatus::Ready && a.status != InstrumentStatus::Shadowed))
        return false;
#ifdef CALIPER_HOST_BLUEPRINT_RUNTIME
    BlueprintFile file = read_blueprint_file(a.blueprint_path);
    if (diagnostics) *diagnostics = file.diagnostics;
    if (!file.ok) {
        a.status = InstrumentStatus::Failed;
        a.status_text = file.reason;
        return false;
    }
    return true;
#else
    return false;   // never reached: without the runtime a kind = "blueprint" instrument is Refused
#endif
}

bool InstrumentLoader::has_closing_catalog_entry(const InstrumentEntry& entry) const {
    return std::any_of(closing_catalog_entries_.begin(), closing_catalog_entries_.end(),
                       [&](const auto& closing) { return closing->manifest.id == entry.manifest.id; });
}

bool InstrumentLoader::launch(int idx, CaliperHost host_proto) {
    if (idx < 0 || idx >= count()) return false;
    InstrumentEntry& a = at(idx);
    if (a.manifest.kind == InstrumentKind::Blueprint) {
        // Data, not code: nothing is opened or called. The app opens the
        // page of a valid blueprint itself; this call only says it did not.
        if (a.status != InstrumentStatus::Ready || !check_blueprint(idx)) return false;
        a.status_text = kBlueprintPageUnavailable;
        return false;
    }
    if (has_closing_catalog_entry(a)) {
        a.status_text = "The previous instrument process is still closing.";
        return false;
    }
    if (a.process_fault && restartable(idx)) return restart(idx, host_proto);
    if (a.status == InstrumentStatus::Active) teardown(idx);
    if (a.status != InstrumentStatus::Ready) return false;
    if (process_factory_) {
        a.process = process_factory_(a);
        if (!a.process) {
            a.status = InstrumentStatus::Failed;
            a.status_text = "Could not create an instrument process.";
            return false;
        }
        if (a.status != InstrumentStatus::Ready) return false;
        a.status = InstrumentStatus::Active;
        a.status_text.clear();
        return true;
    }
    if (!open_and_check(a)) return false;
    const auto* d = a.desc;

    auto fail = [&](std::string why) {
        a.status = InstrumentStatus::Failed;
        a.status_text = std::move(why);
        return false;
    };

    std::error_code ec;
    fs::create_directories(a.data_dir, ec);
    // The stamp is raised before any instrument code can touch the folder: the
    // instrument migrates its data in initialize(), so data that a failed
    // initialize() left half-migrated is still marked.
    if (!raise_data_schema_stamp(a.data_dir, a.manifest.data_schema))
        return fail("could not record the data schema in " +
                    (fs::path(a.data_dir) / kDataStampName).string());
    a.host = host_proto;
    a.host.instrument_data_dir = a.data_dir.c_str();

    // Jobs submitted from here on (initialize() may start one) are this
    // instance's: a fault in one quarantines it (quarantine_if_job_faulted).
    a.jobs = std::make_shared<JobOwner>();
    JobOwnerScope jobs_scope(a.jobs);

    void* instance = nullptr;
    auto cr = guarded_call([&] { instance = d->api.create(); });
    if (!cr.ok) {
        quarantine(a, "crashed in create(): " + cr.fault, cr.kind, nullptr, false);
        return false;
    }
    if (!instance) return fail("create() returned null");

    bool init_ok = false;
    auto ir = guarded_call([&] {
        init_ok = d->api.initialize(instance, &a.host);
    });
    if (!ir.ok) {
        quarantine(a, "crashed in initialize(): " + ir.fault, ir.kind, instance,
                   false);
        return false;
    }
    if (!init_ok) {
        guarded_call([&] { d->api.destroy(instance); });
        return fail("initialize() returned false");
    }

    a.instance = instance;
    a.status = InstrumentStatus::Active;
    a.status_text.clear();
    return true;
}

bool InstrumentLoader::probe(int idx) {
    if (idx < 0 || idx >= count()) return false;
    InstrumentEntry& a = at(idx);
    if (a.manifest.kind == InstrumentKind::Blueprint) return check_blueprint(idx);
    if (a.status != InstrumentStatus::Ready && a.status != InstrumentStatus::Shadowed)
        return false;
    if (!open_and_check(a)) return false;
    const auto* d = a.desc;
    a.jobs = std::make_shared<JobOwner>();
    JobOwnerScope jobs_scope(a.jobs);
    void* instance = nullptr;
    auto cr = guarded_call([&] { instance = d->api.create(); });
    if (!cr.ok) {
        quarantine(a, "crashed in create(): " + cr.fault, cr.kind, nullptr, false);
        return false;
    }
    if (!instance) {
        a.status = InstrumentStatus::Failed;
        a.status_text = "create() returned null";
        return false;
    }
    auto de = guarded_call([&] { d->api.destroy(instance); });
    if (!de.ok) {
        quarantine(a, "crashed during teardown: " + de.fault, de.kind, nullptr, false);
        return false;
    }
    return true;
}

void InstrumentLoader::quarantine(InstrumentEntry& a, const std::string& why,
                                  FaultKind kind, void* instance, bool initialized) {
    a.status = InstrumentStatus::Quarantined;
    a.status_text = why;
    a.fault_kind = kind;
    a.instance = nullptr;   // never called again, whatever the kind
    const bool keep = kind == FaultKind::Exception && instance != nullptr;
    a.stale_instance = keep ? instance : nullptr;
    a.stale_initialized = keep && initialized;
}

// A guarded job the instance submitted faulted on its worker. The job ran its
// code on the instance's state, so the instance is quarantined exactly as for
// the same fault in frame(): a signal abandons it (never called again, no
// cleanup/destroy, §15), an exception keeps it for restart(). Checked here, on
// the loader's thread, before each call into the instance; the worker only
// flagged it (JobOwner). The job's GuardResult stayed on its worker and only
// its text reached the owner, so the kind is read back from the text
// (fault_kind_of, which errs toward Signal).
bool InstrumentLoader::quarantine_if_job_faulted(InstrumentEntry& a) {
    if (!a.jobs || !a.jobs->faulted()) return false;
    const std::string fault = a.jobs->fault();
    quarantine(a, "crashed in " + fault, fault_kind_of(fault), a.instance, true);
    return true;
}

bool InstrumentLoader::stop_process(const std::string& id) {
    for (auto& closing : closing_catalog_entries_) {
        if (closing->manifest.id == id && closing->process->stop(*closing)) return true;
    }
    const int index = find(id);
    if (index < 0) return false;
    auto& entry = at(index);
    return entry.process && entry.process->stop(entry);
}

void InstrumentLoader::poll_processes() {
    closing_catalog_entries_.erase(std::remove_if(closing_catalog_entries_.begin(), closing_catalog_entries_.end(),
        [](const auto& entry) { return entry->process->reaped(); }), closing_catalog_entries_.end());
    if (!process_factory_) return;
    bool released = false;
    for (const auto& item : entries_) {
        auto& entry = *item;
        if (!entry.process) continue;
        entry.process->poll(entry);
        if (entry.status != InstrumentStatus::Active && entry.status != InstrumentStatus::Closing) {
            entry.process->close_page();
            if (entry.process->reaped()) {
                entry.process.reset();
                released = true;
            }
        }
    }
    if (released) resolve_duplicates();
}

std::vector<const InstrumentEntry*> InstrumentLoader::pending_processes() const {
    std::vector<const InstrumentEntry*> pending;
    for (const auto& entry : closing_catalog_entries_)
        if (entry->process) pending.push_back(entry.get());
    for (const auto& entry : entries_)
        if (entry->process) pending.push_back(entry.get());
    return pending;
}

bool InstrumentLoader::close_processes_for_quit() {
    poll_processes();
    bool closing = !closing_catalog_entries_.empty();
    for (int i = 0; i < count(); ++i) {
        if (!at(i).process) continue;
        teardown(i);
        closing |= at(i).process != nullptr;
    }
    return closing;
}

bool InstrumentLoader::frame(int idx, const CaliperFrameInfo& info) {
    if (idx < 0 || idx >= count()) return false;
    InstrumentEntry& a = at(idx);
    if (a.process) {
        a.process->poll(a);
        if (a.status == InstrumentStatus::Active) a.process->draw(a, info);
        return a.status == InstrumentStatus::Active;
    }
    if (a.status != InstrumentStatus::Active || !a.instance) return false;
    if (quarantine_if_job_faulted(a)) return false;

    JobOwnerScope jobs_scope(a.jobs);
    auto r = guarded_call([&] { a.desc->api.frame(a.instance, &info); });
    if (!r.ok) {
        // Memory is suspect after a signal: abandon the instance, never call
        // cleanup/destroy/dlclose on it (§15 honesty). An exception unwound
        // cleanly, so its instance is kept, uncalled, for restart().
        quarantine(a, "crashed in frame(): " + r.fault, r.kind, a.instance, true);
        return false;
    }
    return true;
}

void InstrumentLoader::teardown(int idx) {
    if (idx < 0 || idx >= count()) return;
    InstrumentEntry& a = at(idx);
    if (a.process) {
        if (a.status == InstrumentStatus::Active) {
            a.process->close_page();
            a.status = InstrumentStatus::Closing;
            a.status_text = "Waiting for instrument cleanup.";
        } else if (a.status != InstrumentStatus::Closing) {
            a.process->close_page();
        }
        return;
    }
    if (a.status != InstrumentStatus::Active || !a.instance) return;
    if (quarantine_if_job_faulted(a)) return;

    JobOwnerScope jobs_scope(a.jobs);
    void* const instance = a.instance;
    auto cl = guarded_call([&] { a.desc->api.cleanup(instance); });
    if (!cl.ok) {
        // destroy() is still owed after a throw from cleanup(): restart()
        // pays it. A signal abandons the instance as usual.
        quarantine(a, "crashed during teardown: " + cl.fault, cl.kind, instance,
                   false);
        return;
    }
    auto de = guarded_call([&] { a.desc->api.destroy(instance); });
    a.instance = nullptr;
    if (!de.ok) {
        quarantine(a, "crashed during teardown: " + de.fault, de.kind, nullptr,
                   false);
        return;
    }
    a.status = InstrumentStatus::Ready;
    resolve_duplicates();
}

bool InstrumentLoader::restartable(int idx) const {
    if (idx < 0 || idx >= count()) return false;
    const InstrumentEntry& a = at(idx);
    return a.status == InstrumentStatus::Quarantined &&
           ((a.process_fault && (!a.process || a.process->reaped())) || a.fault_kind == FaultKind::Exception);
}

bool InstrumentLoader::restart(int idx, CaliperHost host_proto) {
    if (!restartable(idx)) return false;
    InstrumentEntry& a = at(idx);

    a.process.reset();
    a.process_fault = false;
    a.refusal_code.clear();

    // Unload: release the old instance as teardown() would have, had the
    // exception not stopped it — cleanup() only if initialize() had
    // succeeded (as launch() does for an initialize() that returns false),
    // then destroy(), both guarded. Its jobs were joined when the host went
    // Home after the quarantine (main.cpp).
    if (void* const old = a.stale_instance) {
        const bool initialized = a.stale_initialized;
        a.stale_instance = nullptr;
        a.stale_initialized = false;
        JobOwnerScope jobs_scope(a.jobs);
        GuardResult r;
        bool cleaned = !initialized;
        if (initialized) {
            r = guarded_call([&] { a.desc->api.cleanup(old); });
            cleaned = r.ok;
        }
        if (cleaned) r = guarded_call([&] { a.desc->api.destroy(old); });
        if (!r.ok) {
            // Quarantined again with the new reason. After a throw from
            // cleanup() the old instance still awaits destroy(), so a later
            // restart() tries that; after destroy() nothing is left.
            quarantine(a, "crashed while restarting: " + r.fault, r.kind,
                       cleaned ? nullptr : old, false);
            return false;
        }
    }

    a.status = InstrumentStatus::Ready;
    a.status_text.clear();
    a.fault_kind = FaultKind::None;
    return launch(idx, host_proto);
}

void InstrumentLoader::close_all() {
    for (int i = 0; i < count(); i++) teardown(i);
    for (auto& entry : entries_) {
        auto& a = *entry;
        // In-process libraries stay mapped across catalog changes and shutdown.
        // dlclose runs the image's static destructors, and
        // heavyweight instrument deps (libtorch above all) are not unload-safe —
        // their global thread pools and allocator state can abort in malloc
        // at teardown. Same policy every mature plugin host converges on.
        // (Quarantined images were already exempt: running destructors in a
        // corrupted image is worse still. A stale instance kept for restart()
        // is left with its image.)
        a.handle = nullptr;
        a.desc = nullptr;
        if (a.process && !a.process->reaped()) closing_catalog_entries_.push_back(std::move(entry));
    }
    next_rank_ = 0;
    workspace_rank_ = -1;
    entries_.clear();
}

} // namespace caliper_host
