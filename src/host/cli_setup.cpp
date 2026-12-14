// cli_setup.cpp: platform-neutral feature catalog and setup driver for
// `caliper setup` and the app settings surface.
#include "cli_setup.h"

#include "../app_paths.h"
#include "host_cli.h"
#include "net/json.h"

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <set>
#include <string>
#include <string_view>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>

#ifndef _WIN32
#include <fcntl.h>
#include <poll.h>
#include <signal.h>
#include <spawn.h>
#include <sys/wait.h>
#include <unistd.h>
#ifdef __APPLE__
#include <crt_externs.h>
#include <limits.h>
#include <sys/attr.h>
#else
extern char** environ;
#endif
#endif

namespace caliper_host {

namespace fs = std::filesystem;

namespace {

constexpr int kProbeTimeoutMs = 10000;
constexpr size_t kMaxProbeOutputBytes = 256u * 1024u;

const SetupFeatureSpec* find_feature_by_id(const std::string& id) {
    for (const SetupFeatureSpec& f : setup_features()) {
        if (f.id == id) return &f;
    }
    return nullptr;
}

bool is_program(const fs::path& p) {
    std::error_code ec;
    if (!fs::is_regular_file(p, ec)) return false;
#ifdef _WIN32
    return true;
#else
    return ::access(p.c_str(), X_OK) == 0;
#endif
}

bool is_caliper_wheel_name(const std::string& name) {
    static const std::string kPrefix = "caliper-";
    static const std::string kSuffix = ".whl";
    return name.size() > kPrefix.size() + kSuffix.size() &&
           name.rfind(kPrefix, 0) == 0 &&
           name.compare(name.size() - kSuffix.size(), kSuffix.size(), kSuffix) == 0;
}

std::string shorten_home_path(const std::string& path, const std::string& home_dir) {
    if (path.empty() || home_dir.empty()) return path;
    std::string home = home_dir;
    while (home.size() > 1 && (home.back() == '/' || home.back() == '\\')) {
        home.pop_back();
    }
    if (home.empty() || home == "/" || home == "\\") return path;
    if (path == home) return "~";
    if (path.size() > home.size() && path.compare(0, home.size(), home) == 0 &&
        (path[home.size()] == '/' || path[home.size()] == '\\')) {
        return "~" + path.substr(home.size());
    }
    return path;
}

SetupEnvironmentState resolve_setup_state(const std::string& override_runtime_dir,
                                          const std::string& override_installer_script = {},
                                          const std::string& override_home_dir = {}) {
    SetupEnvironmentState state;
    for (const SetupFeatureSpec& f : setup_features()) {
        SetupFeatureStatus st;
        st.id = f.id;
        st.title = f.title;
        st.summary = f.summary;
        st.installed = false;
        state.features.push_back(std::move(st));
    }

    if (!override_runtime_dir.empty()) {
        state.runtime_dir = override_runtime_dir;
#ifdef _WIN32
        const fs::path py = fs::path(state.runtime_dir) / "venv" / "Scripts" / "python.exe";
#else
        const fs::path py = fs::path(state.runtime_dir) / "venv" / "bin" / "python";
#endif
        std::error_code ec;
        if (fs::is_regular_file(py, ec)) {
            state.python_exe = py.string();
            state.has_python = true;
        }
    } else {
        state.runtime_dir = caliper::managed_runtime_dir();
        state.python_exe = caliper::managed_python_executable();
        state.has_python = !state.python_exe.empty();
    }

    state.uv_exe = find_setup_uv(state.runtime_dir, std::getenv("PATH"));
    state.bundled_wheel = find_bundled_wheel(caliper::bundle_resources_dir(), state.runtime_dir);

    if (!override_installer_script.empty()) {
        if (is_program(fs::path(override_installer_script))) {
            state.installer_script = override_installer_script;
        }
    } else {
        state.installer_script = find_bundled_installer(caliper::bundle_resources_dir());
    }

    if (!override_home_dir.empty()) {
        state.home_dir = override_home_dir;
    } else {
#ifdef _WIN32
        const char* home = std::getenv("USERPROFILE");
#else
        const char* home = std::getenv("HOME");
#endif
        if (home && *home) state.home_dir = home;
    }

#ifdef __APPLE__
    if (override_home_dir.empty()) {
        const std::string exe = caliper::executable_dir();
        if (!exe.empty()) {
            const fs::path exe_path(exe);
            if (exe_path.filename() == "MacOS" && exe_path.parent_path().filename() == "Contents") {
                const fs::path app_dir = exe_path.parent_path().parent_path();
                const fs::path app_parent = app_dir.parent_path();
                if (app_parent.filename() == "Applications") {
                    const fs::path prefix = app_parent.parent_path();
                    if (!prefix.empty() && prefix != prefix.root_path()) {
                        const fs::path prefix_cli = (prefix / "bin" / "caliper").lexically_normal();
                        const fs::path prefix_venv = (prefix / "share" / "caliper" / "venv").lexically_normal();
                        std::error_code ec1;
                        std::error_code ec2;
                        if (fs::exists(prefix_cli, ec1) || fs::is_directory(prefix_venv, ec2)) {
                            state.cli_link_path = prefix_cli.string();
                        }
                    }
                }
            }
        }
    }
#endif
    if (state.cli_link_path.empty() && !state.home_dir.empty()) {
        state.cli_link_path = (fs::path(state.home_dir) / ".local" / "bin" / "caliper").string();
    }
    if (!state.home_dir.empty()) {
        state.profile_path = (fs::path(state.home_dir) / ".zprofile").string();
    }
    state.has_cli = !state.cli_link_path.empty() && is_program(fs::path(state.cli_link_path));

    return state;
}

#ifndef _WIN32

struct ScopedFd {
    int fd = -1;

    explicit ScopedFd(int f = -1) : fd(f) {}
    ~ScopedFd() { reset(); }

    ScopedFd(const ScopedFd&) = delete;
    ScopedFd& operator=(const ScopedFd&) = delete;

    void reset(int next = -1) {
        if (fd >= 0) {
            ::close(fd);
        }
        fd = next;
    }
};

char** current_environ() {
#ifdef __APPLE__
    return *_NSGetEnviron();
#else
    return environ;
#endif
}

bool set_cloexec(int fd) {
    return fd >= 0 && ::fcntl(fd, F_SETFD, FD_CLOEXEC) == 0;
}

bool set_nonblock(int fd) {
    if (fd < 0) return false;
    const int flags = ::fcntl(fd, F_GETFL, 0);
    return flags >= 0 && ::fcntl(fd, F_SETFL, flags | O_NONBLOCK) == 0;
}

bool move_above_stdio(ScopedFd& fd) {
    if (fd.fd < 0 || fd.fd >= 3) return true;
    const int duped = ::fcntl(fd.fd, F_DUPFD_CLOEXEC, 3);
    if (duped < 0) return false;
    fd.reset(duped);
    return true;
}

void kill_and_reap(pid_t pid) {
    if (pid <= 0) return;
    ::kill(-pid, SIGKILL);
    int status = 0;
    while (::waitpid(pid, &status, 0) < 0 && errno == EINTR) {
    }
}

enum class ProbePresence {
    Present,
    Absent,
    Uncertain,
};

std::string trim_ascii(const std::string& s) {
    size_t start = 0;
    while (start < s.size() && (s[start] == ' ' || s[start] == '\t' || s[start] == '\r' || s[start] == '\n')) {
        ++start;
    }
    size_t end = s.size();
    while (end > start && (s[end - 1] == ' ' || s[end - 1] == '\t' || s[end - 1] == '\r' || s[end - 1] == '\n')) {
        --end;
    }
    return s.substr(start, end - start);
}

bool is_ascii_alpha(char c) {
    return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z');
}

bool is_ascii_digit(char c) {
    return c >= '0' && c <= '9';
}

std::string lower_ascii(std::string s) {
    for (char& c : s) {
        if (c >= 'A' && c <= 'Z') {
            c = static_cast<char>(c - 'A' + 'a');
        }
    }
    return s;
}

bool is_ident_start(char c) {
    return is_ascii_alpha(c) || c == '_';
}

bool is_ident_char(char c) {
    return is_ascii_alpha(c) || is_ascii_digit(c) || c == '_';
}

bool is_valid_py_ident(const std::string& s) {
    if (s.empty() || !is_ident_start(s[0])) return false;
    for (size_t i = 1; i < s.size(); ++i) {
        if (!is_ident_char(s[i])) return false;
    }
    return true;
}

bool parse_major_minor(const std::string& s,
                       bool exact_end,
                       std::string* out_major_minor,
                       std::string* out_tag_xy) {
    size_t i = 0;
    while (i < s.size() && is_ascii_digit(s[i])) ++i;
    if (i == 0 || i >= s.size() || s[i] != '.') return false;
    const size_t dot = i;
    ++i;
    const size_t minor_start = i;
    while (i < s.size() && is_ascii_digit(s[i])) ++i;
    if (i == minor_start) return false;
    if (exact_end) {
        if (i != s.size()) return false;
    } else if (i < s.size() && s[i] != '.') {
        return false;
    }
    if (out_major_minor) *out_major_minor = s.substr(0, i);
    if (out_tag_xy) *out_tag_xy = s.substr(0, dot) + s.substr(minor_start, i - minor_start);
    return true;
}

bool read_bounded_file(const fs::path& p, size_t max_bytes, std::string* out) {
    out->clear();
    std::ifstream in(p, std::ios::binary);
    if (!in) return false;
    char buf[8192];
    while (in) {
        in.read(buf, sizeof(buf));
        const std::streamsize got = in.gcount();
        if (got > 0) {
            if (out->size() + static_cast<size_t>(got) > max_bytes) {
                out->clear();
                return false;
            }
            out->append(buf, static_cast<size_t>(got));
        }
    }
    if (in.bad()) {
        out->clear();
        return false;
    }
    return true;
}

bool parse_isolated_pyvenv_cfg(const fs::path& cfg_path, std::string* out_major_minor) {
    out_major_minor->clear();
    std::string text;
    if (!read_bounded_file(cfg_path, 64u * 1024u, &text)) return false;

    bool has_marker = false;
    bool has_include_system = false;
    bool include_system_is_false = false;
    std::string major_minor;

    size_t pos = 0;
    while (pos < text.size()) {
        size_t nl = text.find('\n', pos);
        if (nl == std::string::npos) nl = text.size();
        const std::string line = trim_ascii(text.substr(pos, nl - pos));
        if (!line.empty() && line[0] != '#') {
            const size_t eq = line.find('=');
            if (eq != std::string::npos) {
                const std::string key = lower_ascii(trim_ascii(line.substr(0, eq)));
                const std::string val = trim_ascii(line.substr(eq + 1));
                if ((key == "home" || key == "uv") && !val.empty()) {
                    has_marker = true;
                } else if (key == "include-system-site-packages") {
                    has_include_system = true;
                    include_system_is_false = (lower_ascii(val) == "false");
                } else if ((key == "version" || key == "version_info") && !val.empty()) {
                    std::string parsed_mm;
                    if (!parse_major_minor(val, false, &parsed_mm, nullptr)) return false;
                    if (!major_minor.empty() && major_minor != parsed_mm) return false;
                    major_minor = std::move(parsed_mm);
                }
            }
        }
        pos = (nl == text.size()) ? text.size() : (nl + 1);
    }
    // CPython Lib/site.py defaults system_site = "true" when include-system-site-packages is omitted.
    if (!(has_marker && has_include_system && include_system_is_false)) return false;
    *out_major_minor = std::move(major_minor);
    return true;
}

bool is_real_fs_error(fs::file_status st, const std::error_code& ec) {
    return ec && st.type() != fs::file_type::not_found;
}

bool find_single_venv_site_packages(const fs::path& venv_dir,
                                    const std::string& expected_major_minor,
                                    fs::path* out_sp,
                                    std::string* out_py_tag_xy) {
    out_sp->clear();
    out_py_tag_xy->clear();
    const fs::path lib_dir = venv_dir / "lib";
    std::error_code ec;
    const fs::file_status lib_st = fs::status(lib_dir, ec);
    if (is_real_fs_error(lib_st, ec) || lib_st.type() != fs::file_type::directory) return false;

    // On multi-lib Linux hosts, fall back if lib64 is a distinct directory rather than a symlink to lib.
    const fs::path lib64_dir = venv_dir / "lib64";
    std::error_code ec64;
    const fs::file_status st64 = fs::symlink_status(lib64_dir, ec64);
    if (is_real_fs_error(st64, ec64)) return false;
    if (st64.type() != fs::file_type::not_found) {
        std::error_code eq_ec;
        if (!fs::equivalent(lib64_dir, lib_dir, eq_ec) || eq_ec) return false;
    }

    fs::path found;
    std::string found_dir_name;
    int match_count = 0;
    fs::directory_iterator it(lib_dir, ec);
    if (ec) return false;
    for (const fs::directory_iterator end; !ec && it != end; it.increment(ec)) {
        const fs::path entry_path = it->path();
        const std::string name = entry_path.filename().string();
        if (name.size() <= 6 || name.rfind("python", 0) != 0) continue;
        const fs::path sp = entry_path / "site-packages";
        std::error_code spec;
        const fs::file_status sp_st = fs::status(sp, spec);
        if (is_real_fs_error(sp_st, spec)) return false;
        if (sp_st.type() == fs::file_type::directory) {
            found = sp;
            found_dir_name = name;
            ++match_count;
            if (match_count > 1) return false;
        }
    }
    if (ec || match_count != 1) return false;

    std::string dir_major_minor;
    std::string py_tag_xy;
    if (!parse_major_minor(found_dir_name.substr(6), true, &dir_major_minor, &py_tag_xy)) {
        return false;
    }
    if (!expected_major_minor.empty() && dir_major_minor != expected_major_minor) {
        return false;
    }
    *out_sp = std::move(found);
    *out_py_tag_xy = std::move(py_tag_xy);
    return true;
}

enum class SoMatchKind {
    None,
    Exact,
    Uncertain,
};

SoMatchKind classify_so_filename(const std::string& fname,
                                 const std::string& py_tag_xy,
                                 std::string* out_stem) {
    out_stem->clear();
    if (fname.size() <= 3 || fname.compare(fname.size() - 3, 3, ".so") != 0) {
        return SoMatchKind::None;
    }
    const size_t dot = fname.find('.');
    if (dot == std::string::npos || dot == 0) {
        return SoMatchKind::None;
    }
    const std::string stem = fname.substr(0, dot);
    if (!is_valid_py_ident(stem)) {
        return SoMatchKind::None;
    }
    *out_stem = stem;
    const std::string suffix = fname.substr(dot);
    if (suffix == ".so" || suffix == ".abi3.so") {
        return SoMatchKind::Exact;
    }
#ifdef __APPLE__
    if (!py_tag_xy.empty() && suffix == ".cpython-" + py_tag_xy + "-darwin.so") {
        return SoMatchKind::Exact;
    }
#else
    (void)py_tag_xy;
#endif
    return SoMatchKind::Uncertain;
}

bool is_site_customize_entry(const std::string& fname) {
    return fname == "sitecustomize" || fname == "usercustomize" ||
           fname.rfind("sitecustomize.", 0) == 0 || fname.rfind("usercustomize.", 0) == 0;
}

bool is_benign_pth_file(const fs::path& p, const std::string& fname, bool* saw_distutils_shim) {
    std::string text;
    if (!read_bounded_file(p, 8u * 1024u, &text)) return false;

    std::vector<std::string> active_lines;
    size_t pos = 0;
    while (pos < text.size()) {
        size_t nl = text.find('\n', pos);
        if (nl == std::string::npos) nl = text.size();
        const std::string line = trim_ascii(text.substr(pos, nl - pos));
        if (!line.empty() && line[0] != '#') {
            active_lines.push_back(line);
        }
        pos = (nl == text.size()) ? text.size() : (nl + 1);
    }
    if (active_lines.empty()) return true;
    if (active_lines.size() == 1) {
        const std::string& line = active_lines[0];
        static constexpr const char* kDistutilsPthWithSemi =
            "import os; var = 'SETUPTOOLS_USE_DISTUTILS'; "
            "enabled = os.environ.get(var, 'local') == 'local'; "
            "enabled and __import__('_distutils_hack').add_shim();";
        static constexpr const char* kDistutilsPthNoSemi =
            "import os; var = 'SETUPTOOLS_USE_DISTUTILS'; "
            "enabled = os.environ.get(var, 'local') == 'local'; "
            "enabled and __import__('_distutils_hack').add_shim()";
        if (fname == "distutils-precedence.pth" &&
            (line == kDistutilsPthWithSemi || line == kDistutilsPthNoSemi)) {
            *saw_distutils_shim = true;
            return true;
        }
        if (fname == "_virtualenv.pth" && line == "import _virtualenv") {
            *saw_distutils_shim = true;
            return true;
        }
    }
    return false;
}

struct DirListing {
    std::set<std::string> entries;
    std::map<std::string, std::vector<std::string>> so_by_stem;
};

void index_so_candidate(const std::string& fname, DirListing* listing) {
    if (fname.size() <= 3 || fname.compare(fname.size() - 3, 3, ".so") != 0) return;
    const size_t dot = fname.find('.');
    if (dot == std::string::npos || dot == 0) return;
    const std::string stem = fname.substr(0, dot);
    if (!is_valid_py_ident(stem)) return;
    listing->so_by_stem[stem].push_back(fname);
}

const DirListing* list_dir_cached(const fs::path& dir,
                                  std::map<fs::path, DirListing>* cache,
                                  bool* io_error) {
    *io_error = false;
    auto found = cache->find(dir);
    if (found != cache->end()) return &found->second;

    DirListing listing;
    std::error_code ec;
    fs::directory_iterator it(dir, ec);
    if (ec) {
        *io_error = true;
        return nullptr;
    }
    for (const fs::directory_iterator end; !ec && it != end; it.increment(ec)) {
        const std::string fname = it->path().filename().string();
        listing.entries.insert(fname);
        index_so_candidate(fname, &listing);
    }
    if (ec) {
        *io_error = true;
        return nullptr;
    }
    auto inserted = cache->emplace(dir, std::move(listing));
    return &inserted.first->second;
}

bool dir_has_exact_regular_file(const fs::path& dir,
                                const DirListing& listing,
                                const std::string& name,
                                bool* io_error) {
    *io_error = false;
    if (listing.entries.count(name) == 0) return false;
    std::error_code ec;
    const fs::file_status st = fs::status(dir / name, ec);
    if (is_real_fs_error(st, ec)) {
        *io_error = true;
        return false;
    }
    return st.type() == fs::file_type::regular;
}

bool dir_has_exact_directory(const fs::path& dir,
                             const DirListing& listing,
                             const std::string& name,
                             bool* io_error) {
    *io_error = false;
    if (listing.entries.count(name) == 0) return false;
    std::error_code ec;
    const fs::file_status st = fs::status(dir / name, ec);
    if (is_real_fs_error(st, ec)) {
        *io_error = true;
        return false;
    }
    return st.type() == fs::file_type::directory;
}

ProbePresence dir_check_so_module(const fs::path& dir,
                                  const DirListing& listing,
                                  const std::string& mod_name,
                                  const std::string& py_tag_xy) {
    const auto it = listing.so_by_stem.find(mod_name);
    if (it == listing.so_by_stem.end()) return ProbePresence::Absent;

    bool saw_exact = false;
    bool saw_uncertain = false;
    for (const std::string& fname : it->second) {
        std::error_code ec;
        const fs::file_status st = fs::status(dir / fname, ec);
        if (is_real_fs_error(st, ec)) return ProbePresence::Uncertain;
        if (st.type() != fs::file_type::regular) continue;
        std::string stem;
        const SoMatchKind kind = classify_so_filename(fname, py_tag_xy, &stem);
        if (kind == SoMatchKind::Exact) {
            saw_exact = true;
        } else if (kind == SoMatchKind::Uncertain) {
            saw_uncertain = true;
        }
    }
    if (saw_exact) return ProbePresence::Present;
    if (saw_uncertain) return ProbePresence::Uncertain;
    return ProbePresence::Absent;
}

bool dir_has_pycache_pyc(const fs::path& dir,
                         const DirListing& listing,
                         const std::string& mod_name,
                         std::map<fs::path, DirListing>* dir_cache,
                         bool* io_error) {
    *io_error = false;
    if (listing.entries.count("__pycache__") == 0) return false;
    const fs::path pycache_dir = dir / "__pycache__";
    const DirListing* pc = nullptr;
    const auto cached = dir_cache->find(pycache_dir);
    if (cached != dir_cache->end()) {
        pc = &cached->second;
    } else {
        if (!dir_has_exact_directory(dir, listing, "__pycache__", io_error)) {
            return false;
        }
        pc = list_dir_cached(pycache_dir, dir_cache, io_error);
        if (!pc) return false;
    }
    const std::string prefix = mod_name + ".";
    for (const std::string& entry : pc->entries) {
        if (entry.size() > prefix.size() + 4 &&
            entry.compare(0, prefix.size(), prefix) == 0 &&
            entry.compare(entry.size() - 4, 4, ".pyc") == 0) {
            bool file_io_err = false;
            if (dir_has_exact_regular_file(pycache_dir, *pc, entry, &file_io_err)) {
                return true;
            }
            if (file_io_err) {
                *io_error = true;
                return false;
            }
        }
    }
    return false;
}

bool is_py_string_prefix(std::string_view tok) {
    if (tok.empty() || tok.size() > 2) return false;
    auto lc = [](char c) -> char {
        return (c >= 'A' && c <= 'Z') ? static_cast<char>(c - 'A' + 'a') : c;
    };
    const char a = lc(tok[0]);
    if (tok.size() == 1) {
        return a == 'r' || a == 'u' || a == 'b' || a == 'f';
    }
    const char b = lc(tok[1]);
    return (a == 'r' && (b == 'b' || b == 'f')) ||
           ((a == 'b' || a == 'f') && b == 'r');
}

bool is_mutating_dynamic_token(std::string_view tok) {
    return tok == "globals" || tok == "locals" || tok == "vars" ||
           tok == "exec" || tok == "eval" || tok == "setattr" ||
           tok == "delattr" || tok == "import_module" || tok == "__import__" ||
           tok == "modules" || tok == "__dict__";
}

bool dir_has_exact_regular_file_scan(const fs::path& dir,
                                     std::string_view target_name,
                                     bool* io_error) {
    *io_error = false;
#ifdef __APPLE__
    const fs::path full_path = dir / fs::path(target_name);
    struct attrlist al{};
    al.bitmapcount = ATTR_BIT_MAP_COUNT;
    al.commonattr = ATTR_CMN_NAME;
    struct NameAttrBuf {
        uint32_t length;
        attrreference_t name_ref;
        char name_buf[NAME_MAX + 1];
    } buf{};
    if (::getattrlist(full_path.c_str(), &al, &buf, sizeof(buf), FSOPT_NOFOLLOW) == 0) {
        const size_t ref_off = offsetof(NameAttrBuf, name_ref);
        if (buf.name_ref.attr_dataoffset >= 0 &&
            buf.name_ref.attr_length > 0 &&
            ref_off + static_cast<size_t>(buf.name_ref.attr_dataoffset) + buf.name_ref.attr_length <= sizeof(buf)) {
            const char* name_ptr = reinterpret_cast<const char*>(&buf.name_ref) + buf.name_ref.attr_dataoffset;
            const size_t actual_len = ::strnlen(name_ptr, buf.name_ref.attr_length);
            if (std::string_view(name_ptr, actual_len) != target_name) {
                return false;
            }
            std::error_code ec;
            const fs::file_status st = fs::status(full_path, ec);
            if (is_real_fs_error(st, ec)) {
                *io_error = true;
                return false;
            }
            return st.type() == fs::file_type::regular;
        }
    } else {
        if (errno == ENOENT || errno == ENOTDIR) return false;
        if (errno != ENOTSUP && errno != EOPNOTSUPP && errno != EINVAL) {
            *io_error = true;
            return false;
        }
    }
#endif
    std::error_code ec;
    fs::directory_iterator it(dir, ec);
    if (ec) {
        *io_error = true;
        return false;
    }
    bool found_entry = false;
    for (const fs::directory_iterator end; !ec && it != end; it.increment(ec)) {
        if (it->path().filename().native() == target_name) {
            found_entry = true;
            break;
        }
    }
    if (ec) {
        *io_error = true;
        return false;
    }
    if (!found_entry) return false;
    const fs::file_status st = fs::status(dir / fs::path(target_name), ec);
    if (is_real_fs_error(st, ec)) {
        *io_error = true;
        return false;
    }
    return st.type() == fs::file_type::regular;
}

ProbePresence probe_py_file_top_level_attr(const fs::path& init_py,
                                           const std::string& attr,
                                           std::map<fs::path, std::string>* file_cache) {
    auto it = file_cache->find(init_py);
    if (it == file_cache->end()) {
        std::string content;
        if (!read_bounded_file(init_py, 1024u * 1024u, &content)) {
            return ProbePresence::Uncertain;
        }
        it = file_cache->emplace(init_py, std::move(content)).first;
    }
    const std::string& text = it->second;

    // Defer BOM, NUL bytes, and PEP 263 coding cookies to Tier 2 ast.parse(bytes).
    if (text.size() >= 3 &&
        static_cast<unsigned char>(text[0]) == 0xEF &&
        static_cast<unsigned char>(text[1]) == 0xBB &&
        static_cast<unsigned char>(text[2]) == 0xBF) {
        return ProbePresence::Uncertain;
    }
    if (text.size() >= 2 &&
        ((static_cast<unsigned char>(text[0]) == 0xFF && static_cast<unsigned char>(text[1]) == 0xFE) ||
         (static_cast<unsigned char>(text[0]) == 0xFE && static_cast<unsigned char>(text[1]) == 0xFF))) {
        return ProbePresence::Uncertain;
    }
    if (text.find('\0') != std::string::npos) {
        return ProbePresence::Uncertain;
    }
    {
        const std::string_view text_view(text);
        size_t line_pos = 0;
        for (int line_no = 0; line_no < 2 && line_pos < text_view.size(); ++line_no) {
            size_t nl = text_view.find('\n', line_pos);
            if (nl == std::string_view::npos) nl = text_view.size();
            const std::string_view l = text_view.substr(line_pos, nl - line_pos);
            const size_t hash = l.find('#');
            if (hash != std::string_view::npos) {
                const std::string_view comment = l.substr(hash);
                if (comment.find("coding:") != std::string_view::npos ||
                    comment.find("coding=") != std::string_view::npos) {
                    return ProbePresence::Uncertain;
                }
            }
            line_pos = (nl == text_view.size()) ? text_view.size() : (nl + 1);
        }
    }

    enum class TopStmtMatch {
        None,
        Start,
        SawAsync,
        SawDef,
        SawDefAttr,
        SawClass,
        SawClassAttr,
        SawAttr,
        SawAttrColon,
    };

    char quote_char = 0;
    bool triple_quoted = false;
    std::vector<char> bracket_stack;

    bool at_physical_line_start = true;
    size_t current_line_indent = 0;
    bool line_continued = false;

    bool stmt_active = false;
    bool in_top_level_def_body = false;
    bool current_stmt_is_top_level_def = false;
    bool past_def_colon = false;
    bool had_inline_def_body = false;

    TopStmtMatch top_match = TopStmtMatch::None;
    bool in_del_stmt = false;
    std::string_view prev_ident;

    bool defined_top_level = false;
    bool saw_del_attr = false;
    bool saw_attr_token = false;
    bool saw_any_dynamic = false;
    bool saw_exec_level_mutating_dynamic = false;

    auto begin_token_in_stmt = [&]() {
        const bool was_continued = line_continued;
        line_continued = false;
        at_physical_line_start = false;
        if (!stmt_active) {
            stmt_active = true;
            in_del_stmt = false;
            prev_ident = {};
            current_stmt_is_top_level_def = false;
            past_def_colon = false;
            had_inline_def_body = false;
            if (!was_continued && current_line_indent == 0) {
                in_top_level_def_body = false;
                top_match = TopStmtMatch::Start;
            } else {
                top_match = TopStmtMatch::None;
            }
        } else if (current_stmt_is_top_level_def && past_def_colon) {
            had_inline_def_body = true;
        }
    };

    auto finish_logical_stmt = [&]() -> bool {
        if (!stmt_active) return true;
        if (current_stmt_is_top_level_def) {
            if (!past_def_colon) return false;
            in_top_level_def_body = !had_inline_def_body;
        }
        stmt_active = false;
        current_stmt_is_top_level_def = false;
        past_def_colon = false;
        had_inline_def_body = false;
        top_match = TopStmtMatch::None;
        in_del_stmt = false;
        prev_ident = {};
        return true;
    };

    auto enter_string = [&](size_t& idx, char q) {
        if (idx + 2 < text.size() && text[idx + 1] == q && text[idx + 2] == q) {
            quote_char = q;
            triple_quoted = true;
            idx += 3;
        } else {
            quote_char = q;
            triple_quoted = false;
            idx += 1;
        }
        if (top_match != TopStmtMatch::SawAttrColon) {
            top_match = TopStmtMatch::None;
        }
        prev_ident = {};
    };

    size_t i = 0;
    while (i < text.size()) {
        const char c = text[i];

        if (quote_char != 0) {
            if (c == '\\') {
                if (i + 1 >= text.size()) return ProbePresence::Uncertain;
                if (text[i + 1] == '\r' && i + 2 < text.size() && text[i + 2] == '\n') {
                    i += 3;
                } else {
                    i += 2;
                }
                continue;
            }
            if (triple_quoted) {
                if (c == quote_char && i + 2 < text.size() &&
                    text[i + 1] == quote_char && text[i + 2] == quote_char) {
                    quote_char = 0;
                    triple_quoted = false;
                    i += 3;
                    continue;
                }
                ++i;
                continue;
            }
            if (c == '\n' || c == '\r') {
                return ProbePresence::Uncertain;
            }
            if (c == quote_char) {
                quote_char = 0;
                ++i;
                continue;
            }
            ++i;
            continue;
        }

        if (c == ' ' || c == '\t') {
            if (at_physical_line_start) {
                ++current_line_indent;
            }
            ++i;
            continue;
        }
        if (c == '\r') {
            ++i;
            continue;
        }
        if (c == '\n') {
            if (line_continued) return ProbePresence::Uncertain;
            if (bracket_stack.empty()) {
                if (!finish_logical_stmt()) return ProbePresence::Uncertain;
            }
            at_physical_line_start = true;
            current_line_indent = 0;
            ++i;
            continue;
        }
        if (c == '#') {
            if (line_continued) return ProbePresence::Uncertain;
            while (i < text.size() && text[i] != '\n') ++i;
            continue;
        }
        if (c == '\\') {
            size_t next = i + 1;
            if (next < text.size() && text[next] == '\r') ++next;
            if (next < text.size() && text[next] == '\n') {
                line_continued = true;
                at_physical_line_start = true;
                if (stmt_active) current_line_indent = 0;
                i = next + 1;
                continue;
            }
            return ProbePresence::Uncertain;
        }
        if (static_cast<unsigned char>(c) >= 0x80) {
            return ProbePresence::Uncertain;
        }
        if (c == '"' || c == '\'') {
            begin_token_in_stmt();
            enter_string(i, c);
            continue;
        }
        if (is_ident_start(c)) {
            begin_token_in_stmt();
            const size_t start = i;
            while (i < text.size() && is_ident_char(text[i])) ++i;
            const std::string_view tok(text.data() + start, i - start);

            if (i < text.size() && (text[i] == '"' || text[i] == '\'') && is_py_string_prefix(tok)) {
                enter_string(i, text[i]);
                continue;
            }

            if (tok == "del") {
                in_del_stmt = true;
            } else if (tok == attr) {
                saw_attr_token = true;
                if (in_del_stmt) saw_del_attr = true;
            }

            if (tok == "__getattr__") {
                saw_any_dynamic = true;
            } else if (is_mutating_dynamic_token(tok)) {
                saw_any_dynamic = true;
                if (!(in_top_level_def_body || past_def_colon)) {
                    saw_exec_level_mutating_dynamic = true;
                }
            }

            if (bracket_stack.empty()) {
                switch (top_match) {
                    case TopStmtMatch::Start:
                        if (tok == "async") {
                            top_match = TopStmtMatch::SawAsync;
                        } else if (tok == "def") {
                            top_match = TopStmtMatch::SawDef;
                            current_stmt_is_top_level_def = true;
                        } else if (tok == "class") {
                            top_match = TopStmtMatch::SawClass;
                        } else if (tok == attr) {
                            top_match = TopStmtMatch::SawAttr;
                        } else {
                            top_match = TopStmtMatch::None;
                        }
                        break;
                    case TopStmtMatch::SawAsync:
                        if (tok == "def") {
                            top_match = TopStmtMatch::SawDef;
                            current_stmt_is_top_level_def = true;
                        } else {
                            top_match = TopStmtMatch::None;
                        }
                        break;
                    case TopStmtMatch::SawDef:
                        top_match = (tok == attr) ? TopStmtMatch::SawDefAttr : TopStmtMatch::None;
                        break;
                    case TopStmtMatch::SawClass:
                        top_match = (tok == attr) ? TopStmtMatch::SawClassAttr : TopStmtMatch::None;
                        break;
                    case TopStmtMatch::SawAttrColon:
                        break;
                    case TopStmtMatch::None:
                    case TopStmtMatch::SawDefAttr:
                    case TopStmtMatch::SawClassAttr:
                    case TopStmtMatch::SawAttr:
                        top_match = TopStmtMatch::None;
                        break;
                }
            }
            prev_ident = tok;
            continue;
        }
        if (c == '(' || c == '[' || c == '{') {
            begin_token_in_stmt();
            if (c == '(' && bracket_stack.empty()) {
                if (top_match == TopStmtMatch::SawDefAttr || top_match == TopStmtMatch::SawClassAttr) {
                    defined_top_level = true;
                    top_match = TopStmtMatch::None;
                } else if (top_match != TopStmtMatch::SawAttrColon) {
                    top_match = TopStmtMatch::None;
                }
            } else if (top_match != TopStmtMatch::SawAttrColon) {
                top_match = TopStmtMatch::None;
            }
            bracket_stack.push_back(c);
            prev_ident = {};
            ++i;
            continue;
        }
        if (c == ')' || c == ']' || c == '}') {
            begin_token_in_stmt();
            const char expected = (c == ')') ? '(' : (c == ']' ? '[' : '{');
            if (bracket_stack.empty() || bracket_stack.back() != expected) {
                return ProbePresence::Uncertain;
            }
            bracket_stack.pop_back();
            if (top_match != TopStmtMatch::SawAttrColon) {
                top_match = TopStmtMatch::None;
            }
            prev_ident = {};
            ++i;
            continue;
        }
        if (c == ';') {
            begin_token_in_stmt();
            if (bracket_stack.empty()) {
                top_match = TopStmtMatch::None;
                in_del_stmt = false;
            }
            prev_ident = {};
            ++i;
            continue;
        }
        if (c == '*') {
            begin_token_in_stmt();
            if (prev_ident == "import") {
                saw_any_dynamic = true;
            }
            if (top_match != TopStmtMatch::SawAttrColon) {
                top_match = TopStmtMatch::None;
            }
            prev_ident = {};
            if (i + 1 < text.size() && text[i + 1] == '*') {
                i += 2;
                if (i < text.size() && text[i] == '=') ++i;
            } else if (i + 1 < text.size() && text[i + 1] == '=') {
                i += 2;
            } else {
                ++i;
            }
            continue;
        }
        if (c == ':') {
            begin_token_in_stmt();
            if (i + 1 < text.size() && text[i + 1] == '=') {
                if (top_match != TopStmtMatch::SawAttrColon) {
                    top_match = TopStmtMatch::None;
                }
                prev_ident = {};
                i += 2;
                continue;
            }
            if (bracket_stack.empty()) {
                if (current_stmt_is_top_level_def && !past_def_colon) {
                    past_def_colon = true;
                }
                if (top_match == TopStmtMatch::SawClassAttr) {
                    defined_top_level = true;
                    top_match = TopStmtMatch::None;
                } else if (top_match == TopStmtMatch::SawAttr) {
                    top_match = TopStmtMatch::SawAttrColon;
                } else if (top_match != TopStmtMatch::SawAttrColon) {
                    top_match = TopStmtMatch::None;
                }
            }
            prev_ident = {};
            ++i;
            continue;
        }
        if (c == '=') {
            begin_token_in_stmt();
            if (i + 1 < text.size() && text[i + 1] == '=') {
                if (top_match != TopStmtMatch::SawAttrColon) {
                    top_match = TopStmtMatch::None;
                }
                prev_ident = {};
                i += 2;
                continue;
            }
            if (bracket_stack.empty() &&
                (top_match == TopStmtMatch::SawAttr || top_match == TopStmtMatch::SawAttrColon)) {
                defined_top_level = true;
                top_match = TopStmtMatch::None;
            } else if (top_match != TopStmtMatch::SawAttrColon) {
                top_match = TopStmtMatch::None;
            }
            prev_ident = {};
            ++i;
            continue;
        }
        if (c == '!' || c == '<' || c == '>' || c == '+' || c == '-' ||
            c == '/' || c == '%' || c == '&' || c == '|' || c == '^' || c == '@') {
            begin_token_in_stmt();
            if (top_match != TopStmtMatch::SawAttrColon) {
                top_match = TopStmtMatch::None;
            }
            prev_ident = {};
            if ((c == '<' || c == '>' || c == '/') && i + 1 < text.size() && text[i + 1] == c) {
                i += 2;
                if (i < text.size() && text[i] == '=') ++i;
            } else if (i + 1 < text.size() && text[i + 1] == '=') {
                i += 2;
            } else {
                ++i;
            }
            continue;
        }

        begin_token_in_stmt();
        if (top_match != TopStmtMatch::SawAttrColon) {
            top_match = TopStmtMatch::None;
        }
        prev_ident = {};
        ++i;
    }

    if (quote_char != 0 || !bracket_stack.empty() || line_continued) {
        return ProbePresence::Uncertain;
    }
    if (!finish_logical_stmt()) {
        return ProbePresence::Uncertain;
    }
    if (defined_top_level && !saw_del_attr && !saw_exec_level_mutating_dynamic) {
        return ProbePresence::Present;
    }
    if (!defined_top_level && !saw_attr_token && !saw_any_dynamic) {
        return ProbePresence::Absent;
    }
    return ProbePresence::Uncertain;
}

bool probe_isolated_venv_modules(const std::string& python_exe,
                                 const std::vector<std::string>& modules,
                                 std::map<std::string, bool>* out) {
    out->clear();
    if (python_exe.empty()) return false;

#ifdef __APPLE__
    if (const char* launcher = std::getenv("__PYVENV_LAUNCHER__"); launcher && *launcher) {
        return false;
    }
#endif

    const fs::path py_path = fs::path(python_exe).lexically_normal();
    if (!is_program(py_path)) return false;

    const std::string py_name = py_path.filename().string();
    if (py_name.rfind("python", 0) != 0) return false;

    const fs::path bin_dir = py_path.parent_path();
    if (bin_dir.filename() != "bin") return false;

    const fs::path venv_dir = bin_dir.parent_path();
    if (venv_dir.empty()) return false;

    // CPython Lib/site.py checks bin/pyvenv.cfg before venv/pyvenv.cfg.
    const fs::path bin_cfg_path = bin_dir / "pyvenv.cfg";
    std::error_code bin_cfg_ec;
    const fs::file_status bin_cfg_st = fs::symlink_status(bin_cfg_path, bin_cfg_ec);
    if (is_real_fs_error(bin_cfg_st, bin_cfg_ec) || bin_cfg_st.type() != fs::file_type::not_found) {
        return false;
    }

    const fs::path cfg_path = venv_dir / "pyvenv.cfg";
    std::error_code ec;
    const fs::file_status cfg_st = fs::status(cfg_path, ec);
    if (is_real_fs_error(cfg_st, ec) || cfg_st.type() != fs::file_type::regular) return false;

    std::string cfg_major_minor;
    if (!parse_isolated_pyvenv_cfg(cfg_path, &cfg_major_minor)) return false;

    fs::path site_packages;
    std::string py_tag_xy;
    if (!find_single_venv_site_packages(venv_dir, cfg_major_minor, &site_packages, &py_tag_xy)) {
        return false;
    }

    bool saw_distutils_shim = false;
    DirListing sp_listing;

    fs::directory_iterator sp_it(site_packages, ec);
    if (ec) return false;
    for (const fs::directory_iterator end; !ec && sp_it != end; sp_it.increment(ec)) {
        const fs::path p = sp_it->path();
        const std::string fname = p.filename().string();
        if (is_site_customize_entry(fname)) {
            return false;
        }
        if (fname.size() >= 9 && fname.compare(fname.size() - 9, 9, ".egg-link") == 0) {
            return false;
        }
        if (fname.size() >= 4 && fname.compare(fname.size() - 4, 4, ".pth") == 0) {
            std::error_code fec;
            const fs::file_status fst = fs::status(p, fec);
            if (is_real_fs_error(fst, fec) || fst.type() != fs::file_type::regular) {
                return false;
            }
            if (!is_benign_pth_file(p, fname, &saw_distutils_shim)) {
                return false;
            }
            continue;
        }
        sp_listing.entries.insert(fname);
        index_so_candidate(fname, &sp_listing);
    }
    if (ec) return false;

    std::map<fs::path, DirListing> dir_cache;
    dir_cache.emplace(site_packages, std::move(sp_listing));

    std::map<fs::path, std::string> init_file_cache;
    std::map<std::string, bool> results;

    auto dir_has_exact_init_py = [&](const fs::path& pkg_dir, bool cache_listing, bool* io_err) -> bool {
        const auto cached = dir_cache.find(pkg_dir);
        if (cached != dir_cache.end()) {
            return dir_has_exact_regular_file(pkg_dir, cached->second, "__init__.py", io_err);
        }
        if (cache_listing) {
            const DirListing* pkg_listing = list_dir_cached(pkg_dir, &dir_cache, io_err);
            if (!pkg_listing || *io_err) return false;
            return dir_has_exact_regular_file(pkg_dir, *pkg_listing, "__init__.py", io_err);
        }
        return dir_has_exact_regular_file_scan(pkg_dir, "__init__.py", io_err);
    };

    auto check_module = [&](const std::string& mod) -> ProbePresence {
        if (saw_distutils_shim &&
            (mod == "distutils" || mod.rfind("distutils.", 0) == 0 ||
             mod == "pip" || mod.rfind("pip.", 0) == 0)) {
            return ProbePresence::Uncertain;
        }

        std::vector<std::string> parts;
        size_t pos = 0;
        while (pos <= mod.size()) {
            size_t dot = mod.find('.', pos);
            if (dot == std::string::npos) dot = mod.size();
            std::string seg = mod.substr(pos, dot - pos);
            if (!is_valid_py_ident(seg)) return ProbePresence::Uncertain;
            parts.push_back(std::move(seg));
            if (dot == mod.size()) break;
            pos = dot + 1;
        }
        if (parts.empty()) return ProbePresence::Uncertain;

        auto check_leaf_in_dir = [&](const fs::path& dir,
                                     const DirListing& listing,
                                     const std::string& leaf,
                                     bool allow_attr_scan) -> ProbePresence {
            bool io_err = false;
            if (dir_has_exact_directory(dir, listing, leaf, &io_err)) {
                if (dir_has_exact_init_py(dir / leaf, false, &io_err)) {
                    return ProbePresence::Present;
                }
                // Covers I/O errors, sourceless __init__.pyc packages, and PEP 420 namespace packages.
                return ProbePresence::Uncertain;
            }
            if (io_err) return ProbePresence::Uncertain;

            if (dir_has_exact_regular_file(dir, listing, leaf + ".py", &io_err)) {
                return ProbePresence::Present;
            }
            if (io_err) return ProbePresence::Uncertain;

            const ProbePresence so_presence = dir_check_so_module(dir, listing, leaf, py_tag_xy);
            if (so_presence != ProbePresence::Absent) {
                return so_presence;
            }

            if (dir_has_exact_regular_file(dir, listing, leaf + ".pyc", &io_err) || io_err) {
                return ProbePresence::Uncertain;
            }
            if (dir_has_pycache_pyc(dir, listing, leaf, &dir_cache, &io_err) || io_err) {
                return ProbePresence::Uncertain;
            }

            if (allow_attr_scan) {
                return probe_py_file_top_level_attr(dir / "__init__.py", leaf, &init_file_cache);
            }
            return ProbePresence::Absent;
        };

        const DirListing& root_listing = dir_cache.at(site_packages);
        if (parts.size() == 1) {
            return check_leaf_in_dir(site_packages, root_listing, parts[0], false);
        }

        fs::path dir = site_packages;
        const DirListing* listing = &root_listing;
        for (size_t i = 0; i + 1 < parts.size(); ++i) {
            const std::string& seg = parts[i];
            bool io_err = false;
            if (dir_has_exact_directory(dir, *listing, seg, &io_err)) {
                const fs::path sub_dir = dir / seg;
                if (dir_has_exact_init_py(sub_dir, true, &io_err)) {
                    dir = sub_dir;
                    listing = &dir_cache.at(dir);
                    continue;
                }
                // Covers I/O errors, sourceless __init__.pyc packages, and PEP 420 namespace packages.
                return ProbePresence::Uncertain;
            }
            if (io_err) return ProbePresence::Uncertain;

            if (dir_has_exact_regular_file(dir, *listing, seg + ".py", &io_err) || io_err) {
                return ProbePresence::Uncertain;
            }
            if (dir_check_so_module(dir, *listing, seg, py_tag_xy) != ProbePresence::Absent) {
                return ProbePresence::Uncertain;
            }
            if (dir_has_exact_regular_file(dir, *listing, seg + ".pyc", &io_err) || io_err) {
                return ProbePresence::Uncertain;
            }
            if (dir_has_pycache_pyc(dir, *listing, seg, &dir_cache, &io_err) || io_err) {
                return ProbePresence::Uncertain;
            }
            return ProbePresence::Absent;
        }

        return check_leaf_in_dir(dir, *listing, parts.back(), true);
    };

    for (const std::string& mod : modules) {
        const ProbePresence presence = check_module(mod);
        if (presence == ProbePresence::Uncertain) return false;
        results[mod] = (presence == ProbePresence::Present);
    }

    *out = std::move(results);
    return true;
}

bool run_probe_python(const std::string& python_exe,
                      const std::vector<std::string>& modules,
                      std::string* output) {
    output->clear();

    static const char kProbeCode[] =
        "import importlib.machinery, importlib.util, json, os, sys\n"
        "_ast_cache = {}\n"
        "_dir_cache = {}\n"
        "def _dir_entries(d):\n"
        "    e = _dir_cache.get(d)\n"
        "    if e is None:\n"
        "        try:\n"
        "            e = set(os.listdir(d))\n"
        "        except OSError:\n"
        "            e = set()\n"
        "        _dir_cache[d] = e\n"
        "    return e\n"
        "def _has_attr_static(origin, attr):\n"
        "    if not origin or not origin.endswith('.py') or not os.path.isfile(origin):\n"
        "        return False\n"
        "    if os.path.getsize(origin) > 1048576:\n"
        "        return False\n"
        "    import ast\n"
        "    tree = _ast_cache.get(origin)\n"
        "    if tree is None:\n"
        "        with open(origin, 'rb') as f:\n"
        "            tree = ast.parse(f.read(), filename=origin)\n"
        "        _ast_cache[origin] = tree\n"
        "    found = False\n"
        "    for node in tree.body:\n"
        "        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and node.name == attr:\n"
        "            found = True\n"
        "        elif isinstance(node, ast.Assign):\n"
        "            for t in node.targets:\n"
        "                if isinstance(t, ast.Name) and t.id == attr:\n"
        "                    found = True\n"
        "        elif isinstance(node, ast.AnnAssign) and node.value is not None and isinstance(node.target, ast.Name) and node.target.id == attr:\n"
        "            found = True\n"
        "    if not found:\n"
        "        return False\n"
        "    for node in ast.walk(tree):\n"
        "        if isinstance(node, ast.Delete):\n"
        "            if any(isinstance(n, ast.Name) and n.id == attr for n in ast.walk(node)):\n"
        "                return False\n"
        "    return True\n"
        "def _has_dotted_static(m):\n"
        "    parts = m.split('.')\n"
        "    if not all(parts):\n"
        "        return None\n"
        "    spec = importlib.util.find_spec(parts[0])\n"
        "    if spec is None:\n"
        "        return False\n"
        "    locs = spec.submodule_search_locations\n"
        "    origin = spec.origin\n"
        "    for sub in parts[1:-1]:\n"
        "        if not locs:\n"
        "            return None\n"
        "        nxt = None\n"
        "        for d in locs:\n"
        "            if sub in _dir_entries(d):\n"
        "                sub_dir = os.path.join(d, sub)\n"
        "                if '__init__.py' in _dir_entries(sub_dir):\n"
        "                    p = os.path.join(sub_dir, '__init__.py')\n"
        "                    if os.path.isfile(p):\n"
        "                        nxt = (sub_dir, p)\n"
        "                        break\n"
        "        if nxt is None:\n"
        "            return None\n"
        "        locs, origin = [nxt[0]], nxt[1]\n"
        "    leaf = parts[-1]\n"
        "    if locs:\n"
        "        for d in locs:\n"
        "            entries = _dir_entries(d)\n"
        "            if leaf in entries:\n"
        "                sub_dir = os.path.join(d, leaf)\n"
        "                if '__init__.py' in _dir_entries(sub_dir) and os.path.isfile(os.path.join(sub_dir, '__init__.py')):\n"
        "                    return True\n"
        "            if (leaf + '.py') in entries and os.path.isfile(os.path.join(d, leaf + '.py')):\n"
        "                return True\n"
        "            for suf in importlib.machinery.EXTENSION_SUFFIXES:\n"
        "                if (leaf + suf) in entries and os.path.isfile(os.path.join(d, leaf + suf)):\n"
        "                    return True\n"
        "    if _has_attr_static(origin, leaf):\n"
        "        return True\n"
        "    return None\n"
        "def _has(m):\n"
        "    if '.' in m:\n"
        "        try:\n"
        "            r = _has_dotted_static(m)\n"
        "            if r is not None:\n"
        "                return r\n"
        "        except Exception:\n"
        "            pass\n"
        "    try:\n"
        "        if importlib.util.find_spec(m) is not None: return True\n"
        "    except Exception:\n"
        "        pass\n"
        "    try:\n"
        "        parent, attr = m.rsplit('.', 1)\n"
        "        return hasattr(importlib.import_module(parent), attr)\n"
        "    except Exception:\n"
        "        return False\n"
        "print(json.dumps({m: _has(m) for m in sys.argv[1:]}))\n";

    std::vector<std::string> args;
    args.reserve(4 + modules.size());
    args.push_back(python_exe);
    args.push_back("-I");
    args.push_back("-c");
    args.push_back(kProbeCode);
    for (const std::string& m : modules) args.push_back(m);

    std::vector<char*> argv;
    argv.reserve(args.size() + 1);
    for (std::string& a : args) argv.push_back(a.data());
    argv.push_back(nullptr);

    int pipe_fds[2] = {-1, -1};
    if (::pipe(pipe_fds) != 0) return false;
    ScopedFd read_fd(pipe_fds[0]);
    ScopedFd write_fd(pipe_fds[1]);
    if (!set_cloexec(read_fd.fd) || !set_cloexec(write_fd.fd) ||
        !move_above_stdio(write_fd) || !set_nonblock(read_fd.fd)) {
        return false;
    }

    posix_spawn_file_actions_t actions;
    if (::posix_spawn_file_actions_init(&actions) != 0) return false;
    struct ActionsGuard {
        posix_spawn_file_actions_t* ptr;
        ~ActionsGuard() { ::posix_spawn_file_actions_destroy(ptr); }
    } actions_guard{&actions};

    if (::posix_spawn_file_actions_adddup2(&actions, write_fd.fd, STDOUT_FILENO) != 0 ||
        ::posix_spawn_file_actions_addopen(&actions, STDIN_FILENO, "/dev/null", O_RDONLY, 0) != 0 ||
        ::posix_spawn_file_actions_addopen(&actions, STDERR_FILENO, "/dev/null", O_WRONLY, 0) != 0) {
        return false;
    }

    posix_spawnattr_t attr;
    if (::posix_spawnattr_init(&attr) != 0) return false;
    struct AttrGuard {
        posix_spawnattr_t* ptr;
        ~AttrGuard() { ::posix_spawnattr_destroy(ptr); }
    } attr_guard{&attr};

    short flags = POSIX_SPAWN_SETPGROUP;
#ifdef POSIX_SPAWN_CLOEXEC_DEFAULT
    flags |= POSIX_SPAWN_CLOEXEC_DEFAULT;
#endif
    if (::posix_spawnattr_setflags(&attr, flags) != 0 ||
        ::posix_spawnattr_setpgroup(&attr, 0) != 0) {
        return false;
    }

    char* empty_env[] = {nullptr};
    char** raw_env = current_environ();
    char** envp = raw_env ? raw_env : empty_env;

    pid_t pid = 0;
    const int spawn_rc = ::posix_spawn(&pid, python_exe.c_str(), &actions, &attr, argv.data(), envp);
    write_fd.reset();
    if (spawn_rc != 0) return false;

    using Clock = std::chrono::steady_clock;
    const auto deadline = Clock::now() + std::chrono::milliseconds(kProbeTimeoutMs);

    bool eof = false;
    bool failed = false;
    while (!eof) {
        const auto now = Clock::now();
        if (now >= deadline) {
            failed = true;
            break;
        }
        const auto remaining_ms =
            std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now).count();
        int wait_ms = 1;
        if (remaining_ms >= static_cast<long long>(std::numeric_limits<int>::max())) {
            wait_ms = std::numeric_limits<int>::max();
        } else if (remaining_ms > 0) {
            wait_ms = static_cast<int>(remaining_ms);
        }

        struct pollfd pfd{};
        pfd.fd = read_fd.fd;
        pfd.events = POLLIN;
        const int prc = ::poll(&pfd, 1, wait_ms);
        if (prc < 0) {
            if (errno == EINTR) continue;
            failed = true;
            break;
        }
        if (prc == 0) continue;

        if (pfd.revents & (POLLIN | POLLHUP | POLLERR | POLLNVAL)) {
            for (;;) {
                char buf[4096];
                const ssize_t n = ::read(read_fd.fd, buf, sizeof(buf));
                if (n > 0) {
                    const size_t chunk = static_cast<size_t>(n);
                    if (output->size() + chunk > kMaxProbeOutputBytes) {
                        failed = true;
                        break;
                    }
                    output->append(buf, chunk);
                    continue;
                }
                if (n == 0) {
                    eof = true;
                    break;
                }
                if (errno == EINTR) continue;
                if (errno == EAGAIN || errno == EWOULDBLOCK) break;
                failed = true;
                break;
            }
            if (failed) break;
        }
    }

    read_fd.reset();
    if (failed) {
        kill_and_reap(pid);
        output->clear();
        return false;
    }

    int status = 0;
    bool reaped = false;
    for (;;) {
        const pid_t w = ::waitpid(pid, &status, WNOHANG);
        if (w == pid) {
            reaped = true;
            break;
        }
        if (w < 0) {
            if (errno == EINTR) continue;
            output->clear();
            return false;
        }
        if (Clock::now() >= deadline) break;
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
    if (!reaped) {
        kill_and_reap(pid);
        output->clear();
        return false;
    }
    return WIFEXITED(status) && WEXITSTATUS(status) == 0;
}

bool parse_probe_json(const std::string& raw, caliper_net::Json* out) {
    std::string parse_err;
    if (caliper_net::Json::parse(raw.data(), raw.size(), out, &parse_err) && out->is_object()) {
        return true;
    }
    // Fall back to the last non-empty line in case a module emitted startup output.
    size_t end = raw.size();
    while (end > 0 && (raw[end - 1] == '\n' || raw[end - 1] == '\r' || raw[end - 1] == ' ' ||
                       raw[end - 1] == '\t')) {
        --end;
    }
    if (end == 0) return false;
    const size_t nl = raw.rfind('\n', end - 1);
    const size_t start = (nl == std::string::npos) ? 0 : (nl + 1);
    return caliper_net::Json::parse(raw.data() + start, end - start, out, &parse_err) &&
           out->is_object();
}

int run_streaming_uv(const std::vector<std::string>& args,
                     const std::string& runtime_dir,
                     const char* action_label,
                     std::ostream& out,
                     std::ostream& err) {
    if (args.empty()) return 1;

    std::vector<std::string> copy = args;
    std::vector<char*> argv;
    argv.reserve(copy.size() + 1);
    for (std::string& a : copy) argv.push_back(a.data());
    argv.push_back(nullptr);

    std::vector<std::string> env_storage;
    bool has_uv_python_dir = false;
    if (char** raw_env = current_environ()) {
        for (char** e = raw_env; *e; ++e) {
            std::string entry(*e);
            if (entry.rfind("UV_PYTHON_INSTALL_DIR=", 0) == 0) {
                if (entry.size() > std::strlen("UV_PYTHON_INSTALL_DIR=")) {
                    has_uv_python_dir = true;
                    env_storage.push_back(std::move(entry));
                }
                continue;
            }
            env_storage.push_back(std::move(entry));
        }
    }
    if (!has_uv_python_dir && !runtime_dir.empty()) {
        env_storage.push_back("UV_PYTHON_INSTALL_DIR=" + (fs::path(runtime_dir) / "python").string());
    }
    std::vector<char*> envp;
    envp.reserve(env_storage.size() + 1);
    for (std::string& e : env_storage) envp.push_back(e.data());
    envp.push_back(nullptr);

    int out_fds[2] = {-1, -1};
    int err_fds[2] = {-1, -1};
    if (::pipe(out_fds) != 0) {
        err << "caliper: pipe failed: " << std::strerror(errno) << "\n";
        return 1;
    }
    ScopedFd out_read(out_fds[0]);
    ScopedFd out_write(out_fds[1]);
    if (::pipe(err_fds) != 0) {
        err << "caliper: pipe failed: " << std::strerror(errno) << "\n";
        return 1;
    }
    ScopedFd err_read(err_fds[0]);
    ScopedFd err_write(err_fds[1]);

    if (!set_cloexec(out_read.fd) || !set_cloexec(out_write.fd) ||
        !set_cloexec(err_read.fd) || !set_cloexec(err_write.fd) ||
        !move_above_stdio(out_write) || !move_above_stdio(err_write) ||
        !set_nonblock(out_read.fd) || !set_nonblock(err_read.fd)) {
        err << "caliper: failed to configure pipes for uv\n";
        return 1;
    }

    posix_spawn_file_actions_t actions;
    if (::posix_spawn_file_actions_init(&actions) != 0) {
        err << "caliper: failed to initialize process actions for uv\n";
        return 1;
    }
    struct ActionsGuard {
        posix_spawn_file_actions_t* ptr;
        ~ActionsGuard() { ::posix_spawn_file_actions_destroy(ptr); }
    } actions_guard{&actions};

    if (::posix_spawn_file_actions_adddup2(&actions, out_write.fd, STDOUT_FILENO) != 0 ||
        ::posix_spawn_file_actions_adddup2(&actions, err_write.fd, STDERR_FILENO) != 0 ||
        ::posix_spawn_file_actions_addopen(&actions, STDIN_FILENO, "/dev/null", O_RDONLY, 0) != 0) {
        err << "caliper: failed to attach stdio for uv\n";
        return 1;
    }

    pid_t pid = 0;
    const int spawn_rc = ::posix_spawn(&pid, argv[0], &actions, nullptr, argv.data(), envp.data());
    out_write.reset();
    err_write.reset();
    if (spawn_rc != 0) {
        err << "caliper: could not run " << args[0] << ": " << std::strerror(spawn_rc) << "\n";
        return 1;
    }

    auto drain_fd = [](ScopedFd& sfd, std::ostream& dst) {
        char buf[4096];
        for (;;) {
            const ssize_t n = ::read(sfd.fd, buf, sizeof(buf));
            if (n > 0) {
                dst.write(buf, n);
                dst.flush();
                continue;
            }
            if (n == 0) {
                sfd.reset();
                return;
            }
            if (errno == EINTR) continue;
            if (errno == EAGAIN || errno == EWOULDBLOCK) return;
            sfd.reset();
            return;
        }
    };

    while (out_read.fd >= 0 || err_read.fd >= 0) {
        struct pollfd pfds[2]{};
        int idx_out = -1;
        int idx_err = -1;
        nfds_t count = 0;
        if (out_read.fd >= 0) {
            idx_out = static_cast<int>(count);
            pfds[count].fd = out_read.fd;
            pfds[count].events = POLLIN;
            ++count;
        }
        if (err_read.fd >= 0) {
            idx_err = static_cast<int>(count);
            pfds[count].fd = err_read.fd;
            pfds[count].events = POLLIN;
            ++count;
        }
        const int prc = ::poll(pfds, count, -1);
        if (prc < 0) {
            if (errno == EINTR) continue;
            break;
        }
        if (idx_out >= 0 && (pfds[idx_out].revents & (POLLIN | POLLHUP | POLLERR | POLLNVAL))) {
            drain_fd(out_read, out);
        }
        if (idx_err >= 0 && (pfds[idx_err].revents & (POLLIN | POLLHUP | POLLERR | POLLNVAL))) {
            drain_fd(err_read, err);
        }
    }

    out_read.reset();
    err_read.reset();

    int status = 0;
    while (::waitpid(pid, &status, 0) < 0 && errno == EINTR) {
    }
    if (WIFEXITED(status) && WEXITSTATUS(status) == 0) return 0;
    if (WIFEXITED(status)) {
        err << "caliper: " << action_label << " failed with exit status " << WEXITSTATUS(status) << "\n";
    } else if (WIFSIGNALED(status)) {
        err << "caliper: " << action_label << " terminated by signal " << WTERMSIG(status) << "\n";
    } else {
        err << "caliper: " << action_label << " failed\n";
    }
    return 1;
}

#endif  // _WIN32

std::string pad_right(const std::string& s, size_t width) {
    return s + std::string(width > s.size() ? width - s.size() : 0, ' ');
}

}  // namespace

const std::vector<SetupFeatureSpec>& setup_features() {
    static const std::vector<SetupFeatureSpec> kFeatures = {
        {
            "torch",
            "PyTorch",
            "PyTorch tensor streaming and model hooks",
            {"torch"},
            {"torch>=2.15.0"},
            {"torch"},
        },
        {
            "examples",
            "Examples",
            "PyTorch and torchvision for shipped training examples",
            {"torch", "torchvision", "caliper.finish"},
            {"torch>=2.15.0", "torchvision"},
            {"torch", "torchvision"},
        },
        {
            "interp",
            "Interpretability",
            "TransformerLens, SAELens, nnsight, and circuit-tracer",
            {"torch", "transformers", "transformer_lens", "sae_lens", "nnsight", "circuit_tracer"},
            {
                "torch>=2.15.0",
                "safetensors",
                "psutil",
                "datasets",
                "transformers>=5.24.1,<5.25.0",
                "transformer-lens==3.9.0",
                "sae-lens==6.56.5",
                "nnsight==0.8.4",
                "circuit-tracer @ git+https://github.com/decoderesearch/circuit-tracer.git@82996f144b3371ae858ea5713590d004c218f0c2",
            },
            {
                "torch",
                "safetensors",
                "psutil",
                "datasets",
                "transformers",
                "transformer-lens",
                "sae-lens",
                "nnsight",
                "circuit-tracer",
            },
        },
        {
            "notebook",
            "Notebook Widgets",
            "Interactive Jupyter and notebook widgets",
            {"anywidget"},
            {"anywidget"},
            {"anywidget"},
        },
    };
    return kFeatures;
}

std::string find_setup_uv(const std::string& runtime_dir, const char* path_env) {
#ifdef _WIN32
    const char sep = ';';
    const char* name = "uv.exe";
#else
    const char sep = ':';
    const char* name = "uv";
#endif
    if (!runtime_dir.empty()) {
        const fs::path bundled = fs::path(runtime_dir) / "bin" / name;
        if (is_program(bundled)) return bundled.string();
    }
    if (!path_env || !*path_env) return {};
    const std::string path(path_env);
    size_t at = 0;
    while (at <= path.size()) {
        size_t end = path.find(sep, at);
        if (end == std::string::npos) end = path.size();
        const std::string dir = path.substr(at, end - at);
        if (!dir.empty()) {
            const fs::path candidate = fs::path(dir) / name;
            if (is_program(candidate)) return candidate.string();
        }
        if (end == path.size()) break;
        at = end + 1;
    }
    return {};
}

std::string find_bundled_wheel(const std::string& resources_dir, const std::string& runtime_dir) {
    std::vector<fs::path> search_dirs;
    if (!resources_dir.empty()) search_dirs.push_back(fs::path(resources_dir) / "python");
    if (!runtime_dir.empty()) search_dirs.push_back(fs::path(runtime_dir) / "wheels");

    std::string best_name;
    std::string best_path;
    for (const fs::path& dir : search_dirs) {
        std::error_code ec;
        if (!fs::is_directory(dir, ec)) continue;
        fs::directory_iterator it(dir, ec);
        for (const fs::directory_iterator end; !ec && it != end; it.increment(ec)) {
            std::error_code fec;
            const fs::path p = it->path();
            if (!fs::is_regular_file(p, fec) || fec) continue;
            const std::string fname = p.filename().string();
            if (!is_caliper_wheel_name(fname)) continue;
            if (best_path.empty() || fname > best_name) {
                best_name = fname;
                best_path = p.string();
            }
        }
    }
    return best_path;
}

std::string find_bundled_installer(const std::string& resources_dir) {
    if (resources_dir.empty()) return {};
    const fs::path candidate = fs::path(resources_dir) / "install.sh";
    return is_program(candidate) ? candidate.string() : std::string();
}

SetupEnvironmentState probe_setup_environment(const std::string& override_runtime_dir,
                                              const std::string& override_installer_script,
                                              const std::string& override_home_dir) {
    SetupEnvironmentState state =
        resolve_setup_state(override_runtime_dir, override_installer_script, override_home_dir);
#ifndef _WIN32
    if (!state.has_python) return state;

    std::vector<std::string> modules;
    std::set<std::string> seen;
    auto add_mod = [&](const std::string& m) {
        if (seen.insert(m).second) modules.push_back(m);
    };
    add_mod("caliper");
    add_mod("caliper.agent");
    for (const SetupFeatureSpec& f : setup_features()) {
        for (const std::string& m : f.probe_modules) add_mod(m);
    }

    std::map<std::string, bool> probed;
    if (!probe_isolated_venv_modules(state.python_exe, modules, &probed)) {
        std::string raw;
        if (!run_probe_python(state.python_exe, modules, &raw)) return state;

        caliper_net::Json parsed;
        if (!parse_probe_json(raw, &parsed)) return state;

        for (const std::string& m : modules) {
            const caliper_net::Json* v = parsed.find(m);
            probed[m] = (v && v->is_bool() && v->as_bool());
        }
    }

    auto has_mod = [&](const std::string& m) -> bool {
        const auto it = probed.find(m);
        return it != probed.end() && it->second;
    };
    state.has_caliper = has_mod("caliper");
    state.has_agent = has_mod("caliper.agent");

    const auto& catalog = setup_features();
    for (size_t i = 0; i < catalog.size() && i < state.features.size(); ++i) {
        bool installed = !catalog[i].probe_modules.empty();
        for (const std::string& m : catalog[i].probe_modules) {
            if (!has_mod(m)) {
                installed = false;
                break;
            }
        }
        state.features[i].installed = installed;
    }
#endif
    return state;
}

std::vector<std::string> build_cli_install_argv(const SetupEnvironmentState& state) {
    if (state.installer_script.empty()) return {};
    return {"/bin/sh", state.installer_script, "--cli-only"};
}

std::vector<std::string> build_runtime_install_argv(const SetupEnvironmentState& state) {
    if (state.installer_script.empty()) return {};
    return {"/bin/sh", state.installer_script, "--runtime-only"};
}

std::string cli_setup_change_summary(const SetupEnvironmentState& state) {
    const std::string link = state.cli_link_path.empty()
                                 ? std::string("~/.local/bin/caliper")
                                 : shorten_home_path(state.cli_link_path, state.home_dir);
    const std::string bin_dir =
        state.cli_link_path.empty()
            ? std::string("~/.local/bin")
            : shorten_home_path(fs::path(state.cli_link_path).parent_path().string(), state.home_dir);
    const std::string profile = state.profile_path.empty()
                                    ? std::string("~/.zprofile")
                                    : shorten_home_path(state.profile_path, state.home_dir);
    return "Links " + link + " to this app and adds " + bin_dir + " to PATH in " + profile + ".";
}

std::string runtime_setup_change_summary(const SetupEnvironmentState& state) {
    std::string venv_dir;
    if (state.runtime_dir.empty()) {
        venv_dir = "~/Library/Application Support/Caliper/venv";
    } else {
        std::string base = state.runtime_dir;
        while (base.size() > 1 && (base.back() == '/' || base.back() == '\\')) {
            base.pop_back();
        }
        const char sep = (base.find('\\') != std::string::npos && base.find('/') == std::string::npos) ? '\\' : '/';
        venv_dir = shorten_home_path(base + sep + "venv", state.home_dir);
    }
    return "Creates a Python 3.12 environment in " + venv_dir + " with Caliper Py and Caliper AI.";
}

std::vector<std::string> build_feature_install_argv(const SetupEnvironmentState& state,
                                                    const std::vector<std::string>& feature_ids) {
    std::vector<std::string> unique_ids;
    std::set<std::string> seen_ids;
    for (const std::string& id : feature_ids) {
        if (find_feature_by_id(id) && seen_ids.insert(id).second) {
            unique_ids.push_back(id);
        }
    }
    if (unique_ids.empty()) return {};

    std::vector<std::string> argv = {state.uv_exe, "pip", "install", "--python", state.python_exe,
                                     "--compile-bytecode"};
    if (!state.bundled_wheel.empty()) {
        std::string extras;
        for (size_t i = 0; i < unique_ids.size(); ++i) {
            if (i > 0) extras.push_back(',');
            extras += unique_ids[i];
        }
        argv.push_back("--reinstall-package");
        argv.push_back("caliper");
        argv.push_back(state.bundled_wheel + "[" + extras + "]");
        return argv;
    }

    std::set<std::string> seen_reqs;
    for (const std::string& id : unique_ids) {
        const SetupFeatureSpec* f = find_feature_by_id(id);
        if (!f) continue;
        for (const std::string& req : f->pip_requirements) {
            if (seen_reqs.insert(req).second) {
                argv.push_back(req);
            }
        }
    }
    return argv;
}

int install_setup_features(const SetupEnvironmentState& state,
                           const std::vector<std::string>& feature_ids,
                           std::ostream& out,
                           std::ostream& err) {
#ifdef _WIN32
    (void)state;
    (void)feature_ids;
    (void)out;
    err << "caliper: " << windows_unavailable_message("caliper setup") << "\n";
    return 1;
#else
    if (!state.has_python || state.python_exe.empty()) {
        err << "caliper: private Python environment not found; run the install script first\n";
        return 1;
    }
    if (state.uv_exe.empty()) {
        err << "caliper: uv was not found in the runtime folder or on PATH\n";
        return 1;
    }
    if (feature_ids.empty()) {
        err << "caliper: no features requested\n";
        return 1;
    }
    for (const std::string& id : feature_ids) {
        if (!find_feature_by_id(id)) {
            err << "caliper: unknown feature: " << id
                << " (expected torch, examples, interp or notebook)\n";
            return 1;
        }
    }
    const std::vector<std::string> argv = build_feature_install_argv(state, feature_ids);
    if (argv.empty()) {
        err << "caliper: no features requested\n";
        return 1;
    }
    return run_streaming_uv(argv, state.runtime_dir, "uv pip install", out, err);
#endif
}

std::vector<std::string> build_feature_remove_argv(const SetupEnvironmentState& state,
                                                   const std::vector<std::string>& remove_ids) {
    std::vector<std::string> unique_ids;
    std::set<std::string> remove_set;
    for (const std::string& id : remove_ids) {
        if (find_feature_by_id(id) && remove_set.insert(id).second) {
            unique_ids.push_back(id);
        }
    }
    if (unique_ids.empty()) return {};

    const bool removing_torch = remove_set.count("torch") > 0;

    std::vector<std::string> candidates;
    std::set<std::string> seen_candidates;
    auto add_candidate = [&](const std::string& pkg) {
        if (seen_candidates.insert(pkg).second) {
            candidates.push_back(pkg);
        }
    };
    for (const std::string& id : unique_ids) {
        const SetupFeatureSpec* f = find_feature_by_id(id);
        if (!f) continue;
        for (const std::string& pkg : f->uninstall_packages) {
            add_candidate(pkg);
        }
    }
    if (removing_torch) {
        // Removing torch also removes all packages of torch-dependent features (examples and interp).
        for (const char* dep_id : {"examples", "interp"}) {
            if (const SetupFeatureSpec* df = find_feature_by_id(dep_id)) {
                for (const std::string& pkg : df->uninstall_packages) {
                    add_candidate(pkg);
                }
            }
        }
    }

    std::set<std::string> keep;
    for (const SetupFeatureStatus& st : state.features) {
        if (!st.installed) continue;
        if (remove_set.count(st.id) > 0) continue;
        if (removing_torch && (st.id == "examples" || st.id == "interp")) {
            continue;
        }
        const SetupFeatureSpec* f = find_feature_by_id(st.id);
        if (!f) continue;
        for (const std::string& pkg : f->uninstall_packages) {
            keep.insert(pkg);
        }
    }

    std::vector<std::string> to_remove;
    for (const std::string& pkg : candidates) {
        if (keep.count(pkg) == 0) {
            to_remove.push_back(pkg);
        }
    }
    if (to_remove.empty()) return {};

    std::vector<std::string> argv = {state.uv_exe, "pip", "uninstall", "--python", state.python_exe};
    for (const std::string& pkg : to_remove) {
        argv.push_back(pkg);
    }
    return argv;
}

int remove_setup_features(const SetupEnvironmentState& state,
                          const std::vector<std::string>& feature_ids,
                          std::ostream& out,
                          std::ostream& err) {
#ifdef _WIN32
    (void)state;
    (void)feature_ids;
    (void)out;
    err << "caliper: " << windows_unavailable_message("caliper setup") << "\n";
    return 1;
#else
    if (!state.has_python || state.python_exe.empty()) {
        err << "caliper: private Python environment not found; run the install script first\n";
        return 1;
    }
    if (state.uv_exe.empty()) {
        err << "caliper: uv was not found in the runtime folder or on PATH\n";
        return 1;
    }
    if (feature_ids.empty()) {
        err << "caliper: no features requested\n";
        return 1;
    }
    for (const std::string& id : feature_ids) {
        if (!find_feature_by_id(id)) {
            err << "caliper: unknown feature: " << id
                << " (expected torch, examples, interp or notebook)\n";
            return 1;
        }
    }
    const std::vector<std::string> argv = build_feature_remove_argv(state, feature_ids);
    if (argv.empty()) {
        out << "caliper: no packages to remove; requested packages are still needed by other installed features\n";
        return 0;
    }
    return run_streaming_uv(argv, state.runtime_dir, "uv pip uninstall", out, err);
#endif
}

int run_setup(const CommandLine& cl, const CliContext& ctx, std::ostream& out, std::ostream& err) {
    if (cl.setup_remove) {
        const SetupEnvironmentState state = probe_setup_environment(ctx.setup_runtime_dir);
        return remove_setup_features(state, cl.operands, out, err);
    }
    if (cl.setup_python) {
        const SetupEnvironmentState state = resolve_setup_state(ctx.setup_runtime_dir);
        if (state.has_python) {
            out << state.python_exe << "\n";
            return 0;
        }
        err << "caliper: private Python environment not found; run the install script first\n";
        return 1;
    }

    if (cl.operands.empty() || cl.setup_list) {
        const SetupEnvironmentState state = probe_setup_environment(ctx.setup_runtime_dir);
        if (cl.setup_json) {
            using caliper_net::Json;
            Json j = Json::object();
            j.set("runtime_dir", state.runtime_dir);
            j.set("python", state.python_exe);
            j.set("uv", state.uv_exe);
            j.set("caliper", state.has_caliper);
            j.set("agent", state.has_agent);
            Json feats = Json::array();
            for (const SetupFeatureStatus& f : state.features) {
                Json item = Json::object();
                item.set("id", f.id);
                item.set("title", f.title);
                item.set("installed", f.installed);
                item.set("summary", f.summary);
                feats.push(std::move(item));
            }
            j.set("features", std::move(feats));
            out << j.dump() << "\n";
            return 0;
        }

        out << "runtime   " << (state.runtime_dir.empty() ? "not found" : state.runtime_dir) << "\n";
        out << "python    " << (state.has_python ? state.python_exe : "not installed") << "\n";
        out << "caliper   " << (state.has_caliper ? "installed" : "not installed") << "\n";
        out << "agent     " << (state.has_agent ? "installed" : "not installed") << "\n";
        out << "uv        " << (state.uv_exe.empty() ? "not found" : state.uv_exe) << "\n";
        out << "\nfeatures:\n";
        size_t id_w = 0;
        for (const SetupFeatureStatus& f : state.features) {
            id_w = std::max(id_w, f.id.size());
        }
        const size_t status_w = std::strlen("not installed");
        for (const SetupFeatureStatus& f : state.features) {
            out << "  " << pad_right(f.id, id_w) << "  "
                << pad_right(f.installed ? "installed" : "not installed", status_w) << "  "
                << f.summary << "\n";
        }
        return 0;
    }

    const SetupEnvironmentState state = resolve_setup_state(ctx.setup_runtime_dir);
    return install_setup_features(state, cl.operands, out, err);
}

}  // namespace caliper_host
