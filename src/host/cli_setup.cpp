// cli_setup.cpp: platform-neutral feature catalog and setup driver for
// `caliper setup` and the app settings surface.
#include "cli_setup.h"

#include "../app_paths.h"
#include "host_cli.h"
#include "net/json.h"

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <limits>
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
#ifdef __linux__
    // scripts/install_linux_package.sh puts install.sh in <prefix>/share/caliper and the app, which
    // is also the CLI, in <prefix>/bin. The running package found its installer there.
    if (!state.installer_script.empty()) {
        const fs::path resources = fs::path(state.installer_script).parent_path();
        if (resources.filename() == "caliper" && resources.parent_path().filename() == "share") {
            state.cli_link_path = (resources.parent_path().parent_path() / "bin" / "caliper").string();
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

bool run_probe_python(const std::string& python_exe,
                      const std::vector<std::string>& modules,
                      std::string* output) {
    output->clear();

    static const char kProbeCode[] =
        "import importlib.util, json, sys\n"
        "def _has(m):\n"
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

    std::string raw;
    if (!run_probe_python(state.python_exe, modules, &raw)) return state;

    caliper_net::Json parsed;
    if (!parse_probe_json(raw, &parsed)) return state;

    auto has_mod = [&](const std::string& m) -> bool {
        const caliper_net::Json* v = parsed.find(m);
        return v && v->is_bool() && v->as_bool();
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
