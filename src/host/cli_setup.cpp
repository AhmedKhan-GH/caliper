// cli_setup.cpp: platform-neutral feature catalog and setup driver for
// `caliper setup` and the app settings surface.
#include "cli_setup.h"

#include "../app_paths.h"
#include "host_cli.h"
#include "net/json.h"

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <set>
#include <string>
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

std::string lower_ascii(std::string s) {
    for (char& c : s) {
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    }
    return s;
}

bool is_ident_start(char c) {
    return std::isalpha(static_cast<unsigned char>(c)) || c == '_';
}

bool is_ident_char(char c) {
    return std::isalnum(static_cast<unsigned char>(c)) || c == '_';
}

bool is_valid_py_ident(const std::string& s) {
    if (s.empty() || !is_ident_start(s[0])) return false;
    for (size_t i = 1; i < s.size(); ++i) {
        if (!is_ident_char(s[i])) return false;
    }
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

bool parse_isolated_pyvenv_cfg(const fs::path& cfg_path) {
    std::string text;
    if (!read_bounded_file(cfg_path, 64u * 1024u, &text)) return false;

    bool has_marker = false;
    bool has_include_system = false;
    bool include_system_is_false = true;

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
                }
            }
        }
        pos = (nl == text.size()) ? text.size() : (nl + 1);
    }
    return has_marker && (!has_include_system || include_system_is_false);
}

bool find_single_venv_site_packages(const fs::path& venv_dir, fs::path* out) {
    out->clear();
    const fs::path lib_dir = venv_dir / "lib";
    std::error_code ec;
    if (!fs::is_directory(lib_dir, ec) || ec) return false;

    // On multi-lib Linux hosts, fall back if lib64 is a distinct directory rather than a symlink to lib.
    const fs::path lib64_dir = venv_dir / "lib64";
    std::error_code ec64;
    if (fs::exists(lib64_dir, ec64) && !ec64) {
        std::error_code eq_ec;
        if (!fs::equivalent(lib64_dir, lib_dir, eq_ec) || eq_ec) return false;
    }

    fs::path found;
    int match_count = 0;
    fs::directory_iterator it(lib_dir, ec);
    if (ec) return false;
    for (const fs::directory_iterator end; !ec && it != end; it.increment(ec)) {
        const fs::path entry_path = it->path();
        const std::string name = entry_path.filename().string();
        if (name.size() <= 6 || name.rfind("python", 0) != 0) continue;
        const fs::path sp = entry_path / "site-packages";
        std::error_code spec;
        if (fs::is_directory(sp, spec) && !spec) {
            found = sp;
            ++match_count;
            if (match_count > 1) return false;
        }
    }
    if (ec || match_count != 1) return false;
    *out = std::move(found);
    return true;
}

std::string extract_so_module_stem(const std::string& fname) {
    if (fname.size() <= 3 || fname.compare(fname.size() - 3, 3, ".so") != 0) return {};
    const size_t dot = fname.find('.');
    if (dot == std::string::npos || dot == 0) return {};
    const std::string suffix = fname.substr(dot);
    if (suffix != ".so") {
        if (suffix.size() <= 4 || suffix.find('.', 1) != suffix.size() - 3) return {};
    }
    const std::string stem = fname.substr(0, dot);
    return is_valid_py_ident(stem) ? stem : std::string();
}

bool dir_has_so_module(const fs::path& dir, const std::string& mod_name, bool* io_error) {
    *io_error = false;
    std::error_code ec;
    fs::directory_iterator it(dir, ec);
    if (ec) {
        *io_error = true;
        return false;
    }
    for (const fs::directory_iterator end; !ec && it != end; it.increment(ec)) {
        const fs::path p = it->path();
        const std::string stem = extract_so_module_stem(p.filename().string());
        if (stem != mod_name) continue;
        std::error_code fec;
        if (fs::is_regular_file(p, fec) && !fec) return true;
    }
    if (ec) *io_error = true;
    return false;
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
        if (fname == "distutils-precedence.pth" &&
            line.rfind("import os;", 0) == 0 &&
            line.find("_distutils_hack") != std::string::npos &&
            line.find("add_shim()") != std::string::npos &&
            line.find("sys.") == std::string::npos &&
            line.find("meta_path") == std::string::npos) {
            *saw_distutils_shim = true;
            return true;
        }
        if (fname == "_virtualenv.pth" && line == "import _virtualenv") {
            return true;
        }
    }
    return false;
}

bool matches_top_level_def_or_assign(const std::string& line, const std::string& attr) {
    if (line.empty() || line[0] == ' ' || line[0] == '\t' || line[0] == '#') return false;

    auto skip_ws = [&](size_t i) -> size_t {
        while (i < line.size() && (line[i] == ' ' || line[i] == '\t')) ++i;
        return i;
    };

    size_t i = 0;
    if (line.compare(0, 5, "async") == 0 && line.size() > 5 && (line[5] == ' ' || line[5] == '\t')) {
        i = skip_ws(5);
        if (line.compare(i, 3, "def") != 0 || i + 3 >= line.size() || (line[i + 3] != ' ' && line[i + 3] != '\t')) {
            return false;
        }
        i = skip_ws(i + 3);
        if (line.compare(i, attr.size(), attr) != 0) return false;
        i = skip_ws(i + attr.size());
        return i < line.size() && line[i] == '(';
    }
    if (line.compare(0, 3, "def") == 0 && line.size() > 3 && (line[3] == ' ' || line[3] == '\t')) {
        i = skip_ws(3);
        if (line.compare(i, attr.size(), attr) != 0) return false;
        i = skip_ws(i + attr.size());
        return i < line.size() && line[i] == '(';
    }
    if (line.compare(0, 5, "class") == 0 && line.size() > 5 && (line[5] == ' ' || line[5] == '\t')) {
        i = skip_ws(5);
        if (line.compare(i, attr.size(), attr) != 0) return false;
        i = skip_ws(i + attr.size());
        return i < line.size() && (line[i] == '(' || line[i] == ':');
    }
    if (line.compare(0, attr.size(), attr) == 0 &&
        (line.size() == attr.size() || !is_ident_char(line[attr.size()]))) {
        i = skip_ws(attr.size());
        if (i < line.size() && line[i] == '=' && (i + 1 >= line.size() || line[i + 1] != '=')) {
            return true;
        }
    }
    return false;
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

    char triple_quote = 0;
    bool defined_top_level = false;
    bool saw_del_attr = false;
    bool saw_attr_token = false;
    bool saw_dynamic = false;
    bool uncertain_syntax = false;

    size_t pos = 0;
    while (pos < text.size()) {
        size_t nl = text.find('\n', pos);
        if (nl == std::string::npos) nl = text.size();
        size_t line_end = nl;
        if (line_end > pos && text[line_end - 1] == '\r') --line_end;
        const std::string line = text.substr(pos, line_end - pos);
        pos = (nl == text.size()) ? text.size() : (nl + 1);

        if (triple_quote == 0 && matches_top_level_def_or_assign(line, attr)) {
            defined_top_level = true;
        }

        std::string prev_ident;
        bool in_del_stmt = false;
        size_t i = 0;
        while (i < line.size()) {
            if (triple_quote != 0) {
                if (line[i] == '\\') {
                    if (i + 1 >= line.size()) break;
                    i += 2;
                    continue;
                }
                if (line[i] == triple_quote && i + 2 < line.size() &&
                    line[i + 1] == triple_quote && line[i + 2] == triple_quote) {
                    triple_quote = 0;
                    i += 3;
                    prev_ident.clear();
                    continue;
                }
                ++i;
                continue;
            }

            const char c = line[i];
            if (c == '#') break;
            if (c == '"' || c == '\'') {
                prev_ident.clear();
                if (i + 2 < line.size() && line[i + 1] == c && line[i + 2] == c) {
                    triple_quote = c;
                    i += 3;
                    continue;
                }
                ++i;
                bool closed = false;
                while (i < line.size()) {
                    if (line[i] == '\\') {
                        if (i + 1 >= line.size()) {
                            uncertain_syntax = true;
                            break;
                        }
                        i += 2;
                        continue;
                    }
                    if (line[i] == c) {
                        closed = true;
                        ++i;
                        break;
                    }
                    ++i;
                }
                if (!closed) {
                    uncertain_syntax = true;
                    break;
                }
                continue;
            }
            if (is_ident_start(c)) {
                const size_t start = i;
                while (i < line.size() && is_ident_char(line[i])) ++i;
                const std::string tok = line.substr(start, i - start);
                if (tok == "del") {
                    in_del_stmt = true;
                } else if (tok == attr) {
                    saw_attr_token = true;
                    if (in_del_stmt) saw_del_attr = true;
                }
                if (tok == "__getattr__" || tok == "setattr" || tok == "globals" ||
                    tok == "locals" || tok == "vars" || tok == "exec" || tok == "eval" ||
                    tok == "__dict__") {
                    saw_dynamic = true;
                }
                prev_ident = tok;
                continue;
            }
            if (c == '*') {
                if (prev_ident == "import") saw_dynamic = true;
                prev_ident.clear();
                ++i;
                continue;
            }
            if (c == ';') {
                in_del_stmt = false;
                prev_ident.clear();
                ++i;
                continue;
            }
            if (c == ' ' || c == '\t') {
                ++i;
                continue;
            }
            prev_ident.clear();
            ++i;
        }
    }

    if (triple_quote != 0 || uncertain_syntax) return ProbePresence::Uncertain;
    if (defined_top_level && !saw_del_attr) return ProbePresence::Present;
    if (!saw_attr_token && !saw_dynamic) return ProbePresence::Absent;
    return ProbePresence::Uncertain;
}

bool probe_isolated_venv_modules(const std::string& python_exe,
                                 const std::vector<std::string>& modules,
                                 std::map<std::string, bool>* out) {
    out->clear();
    if (python_exe.empty()) return false;

    const fs::path py_path = fs::path(python_exe).lexically_normal();
    if (!is_program(py_path)) return false;

    const std::string py_name = py_path.filename().string();
    if (py_name.rfind("python", 0) != 0) return false;

    const fs::path bin_dir = py_path.parent_path();
    if (bin_dir.filename() != "bin") return false;

    const fs::path venv_dir = bin_dir.parent_path();
    if (venv_dir.empty()) return false;

    const fs::path cfg_path = venv_dir / "pyvenv.cfg";
    std::error_code ec;
    if (!fs::is_regular_file(cfg_path, ec) || ec) return false;
    if (!parse_isolated_pyvenv_cfg(cfg_path)) return false;

    fs::path site_packages;
    if (!find_single_venv_site_packages(venv_dir, &site_packages)) return false;

    bool has_active_pth = false;
    bool saw_distutils_shim = false;
    std::set<std::string> top_level_so_modules;

    fs::directory_iterator sp_it(site_packages, ec);
    if (ec) return false;
    for (const fs::directory_iterator end; !ec && sp_it != end; sp_it.increment(ec)) {
        const fs::path p = sp_it->path();
        const std::string fname = p.filename().string();
        if (fname == "sitecustomize.py" || fname == "usercustomize.py") {
            has_active_pth = true;
            continue;
        }
        if (fname.size() > 9 && fname.compare(fname.size() - 9, 9, ".egg-link") == 0) {
            has_active_pth = true;
            continue;
        }
        if (fname.size() > 4 && fname.compare(fname.size() - 4, 4, ".pth") == 0) {
            std::error_code fec;
            if (fs::is_regular_file(p, fec) && !fec) {
                if (!is_benign_pth_file(p, fname, &saw_distutils_shim)) {
                    has_active_pth = true;
                }
            } else {
                has_active_pth = true;
            }
            continue;
        }
        const std::string stem = extract_so_module_stem(fname);
        if (!stem.empty()) {
            std::error_code fec;
            if (fs::is_regular_file(p, fec) && !fec) {
                top_level_so_modules.insert(stem);
            }
        }
    }
    if (ec) return false;

    std::map<fs::path, std::string> init_file_cache;
    std::map<std::string, bool> results;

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

        if (parts.size() == 1) {
            const std::string& name = parts[0];
            std::error_code fec;
            if (fs::is_regular_file(site_packages / name / "__init__.py", fec) && !fec) {
                return ProbePresence::Present;
            }
            fec.clear();
            if (fs::is_regular_file(site_packages / (name + ".py"), fec) && !fec) {
                return ProbePresence::Present;
            }
            if (top_level_so_modules.count(name) > 0) {
                return ProbePresence::Present;
            }
            fec.clear();
            if (fs::is_directory(site_packages / name, fec) && !fec) {
                return ProbePresence::Uncertain;
            }
            return ProbePresence::Absent;
        }

        fs::path dir = site_packages;
        for (size_t i = 0; i + 1 < parts.size(); ++i) {
            const std::string& seg = parts[i];
            const fs::path sub_dir = dir / seg;
            std::error_code fec;
            if (fs::is_regular_file(sub_dir / "__init__.py", fec) && !fec) {
                dir = sub_dir;
                continue;
            }
            fec.clear();
            if (fs::is_directory(sub_dir, fec) && !fec) return ProbePresence::Uncertain;
            fec.clear();
            if (fs::is_regular_file(dir / (seg + ".py"), fec) && !fec) return ProbePresence::Uncertain;
            if (i == 0) {
                if (top_level_so_modules.count(seg) > 0) return ProbePresence::Uncertain;
            } else {
                bool io_err = false;
                if (dir_has_so_module(dir, seg, &io_err) || io_err) return ProbePresence::Uncertain;
            }
            return ProbePresence::Absent;
        }

        const std::string& leaf = parts.back();
        std::error_code fec;
        if (fs::is_regular_file(dir / leaf / "__init__.py", fec) && !fec) {
            return ProbePresence::Present;
        }
        fec.clear();
        if (fs::is_regular_file(dir / (leaf + ".py"), fec) && !fec) {
            return ProbePresence::Present;
        }
        bool io_err = false;
        if (dir_has_so_module(dir, leaf, &io_err)) return ProbePresence::Present;
        if (io_err) return ProbePresence::Uncertain;
        fec.clear();
        if (fs::is_directory(dir / leaf, fec) && !fec) return ProbePresence::Uncertain;

        return probe_py_file_top_level_attr(dir / "__init__.py", leaf, &init_file_cache);
    };

    for (const std::string& mod : modules) {
        const ProbePresence presence = check_module(mod);
        if (presence == ProbePresence::Uncertain) return false;
        if (presence == ProbePresence::Absent) {
            if (has_active_pth) return false;
            results[mod] = false;
        } else {
            results[mod] = true;
        }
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
        "def _has_attr_static(origin, attr):\n"
        "    if not origin or not origin.endswith('.py') or not os.path.isfile(origin):\n"
        "        return False\n"
        "    if os.path.getsize(origin) > 1048576:\n"
        "        return False\n"
        "    import ast\n"
        "    tree = _ast_cache.get(origin)\n"
        "    if tree is None:\n"
        "        with open(origin, 'r', encoding='utf-8', errors='ignore') as f:\n"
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
        "            for t in node.targets:\n"
        "                if isinstance(t, ast.Name) and t.id == attr:\n"
        "                    return False\n"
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
        "            p = os.path.join(d, sub, '__init__.py')\n"
        "            if os.path.isfile(p):\n"
        "                nxt = (os.path.join(d, sub), p)\n"
        "                break\n"
        "        if nxt is None:\n"
        "            return None\n"
        "        locs, origin = [nxt[0]], nxt[1]\n"
        "    leaf = parts[-1]\n"
        "    if locs:\n"
        "        for d in locs:\n"
        "            if os.path.isfile(os.path.join(d, leaf, '__init__.py')) or os.path.isfile(os.path.join(d, leaf + '.py')):\n"
        "                return True\n"
        "            for suf in importlib.machinery.EXTENSION_SUFFIXES:\n"
        "                if os.path.isfile(os.path.join(d, leaf + suf)):\n"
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
