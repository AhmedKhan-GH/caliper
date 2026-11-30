// login_shell_env.cpp: imports the user's login-shell environment on macOS
// when Caliper App starts with a minimal GUI environment (Finder, Dock, or
// launchd). On non-Apple platforms every entry point is a no-op.

#include "login_shell_env.h"
#include "env_gen.h"

#ifndef __APPLE__

namespace caliper_host {

bool should_load_login_shell_env() {
    return false;
}

LoginShellResult load_login_shell_environment(const LoginShellOptions&) {
    return LoginShellResult{};
}

}  // namespace caliper_host

#else

#include <crt_externs.h>
#include <fcntl.h>
#include <poll.h>
#include <pwd.h>
#include <signal.h>
#include <spawn.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>

#include <cctype>
#include <cerrno>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_set>
#include <vector>

namespace caliper_host {

namespace {

constexpr size_t kMaxOutputBytes = 1024u * 1024u;

constexpr char kShellCommand[] =
    "printf '__CALIPER_ENV_BEGIN__\\0'; /usr/bin/env -0; printf '__CALIPER_ENV_END__\\0'";

constexpr char kBeginSentinelRaw[] = "__CALIPER_ENV_BEGIN__";
constexpr char kEndSentinelRaw[] = "__CALIPER_ENV_END__";

// Include the trailing NUL byte emitted by printf '...\0'.
constexpr std::string_view kBeginSentinel(kBeginSentinelRaw, sizeof(kBeginSentinelRaw));
constexpr std::string_view kEndSentinel(kEndSentinelRaw, sizeof(kEndSentinelRaw));

constexpr std::string_view kSkippedKeys[] = {
    "_",
    "PWD",
    "OLDPWD",
    "SHLVL",
    "TERM",
    "TERM_PROGRAM",
    "TERM_PROGRAM_VERSION",
    "TERM_SESSION_ID",
    "TMPDIR",
    "__CFBundleIdentifier",
    "__CF_USER_TEXT_ENCODING",
    "XPC_FLAGS",
    "XPC_SERVICE_NAME",
    "SECURITYSESSIONID",
    "SSH_TTY",
};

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

std::string normalize_ascii_lower(const char* raw) {
    if (!raw) {
        return {};
    }
    std::string_view sv(raw);
    while (!sv.empty() && std::isspace(static_cast<unsigned char>(sv.front()))) {
        sv.remove_prefix(1);
    }
    while (!sv.empty() && std::isspace(static_cast<unsigned char>(sv.back()))) {
        sv.remove_suffix(1);
    }
    std::string out;
    out.reserve(sv.size());
    for (char c : sv) {
        out.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(c))));
    }
    return out;
}

bool is_unset_or_empty(const char* name) {
    const char* value = std::getenv(name);
    return value == nullptr || value[0] == '\0';
}

bool is_executable_absolute_path(const char* path) {
    if (path == nullptr || path[0] != '/') {
        return false;
    }
    if (::access(path, X_OK) != 0) {
        return false;
    }
    struct stat st{};
    return ::stat(path, &st) == 0 && S_ISREG(st.st_mode);
}

std::string resolve_login_shell(const std::string& shell_override) {
    if (!shell_override.empty()) {
        return shell_override;
    }
    if (const char* env_shell = std::getenv("SHELL");
        is_executable_absolute_path(env_shell)) {
        return env_shell;
    }

    size_t buf_size = 4096;
    if (const long sys_max = ::sysconf(_SC_GETPW_R_SIZE_MAX); sys_max > 0) {
        buf_size = static_cast<size_t>(sys_max);
    }
    for (int attempt = 0; attempt < 4; ++attempt) {
        std::vector<char> pw_buf(buf_size);
        struct passwd pwd{};
        struct passwd* pwd_res = nullptr;
        const int rc = ::getpwuid_r(::getuid(), &pwd, pw_buf.data(), pw_buf.size(), &pwd_res);
        if (rc == 0) {
            if (pwd_res != nullptr && is_executable_absolute_path(pwd_res->pw_shell)) {
                return pwd_res->pw_shell;
            }
            break;
        }
        if (rc != ERANGE) {
            break;
        }
        buf_size *= 2;
    }

    return "/bin/zsh";
}

std::string_view shell_basename(std::string_view path) {
    while (path.size() > 1 && path.back() == '/') {
        path.remove_suffix(1);
    }
    const size_t slash = path.rfind('/');
    return (slash == std::string_view::npos) ? path : path.substr(slash + 1);
}

bool is_valid_env_key(std::string_view key) {
    if (key.empty()) {
        return false;
    }
    const auto is_start = [](unsigned char c) {
        return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || c == '_';
    };
    const auto is_body = [&](unsigned char c) {
        return is_start(c) || (c >= '0' && c <= '9');
    };
    if (!is_start(static_cast<unsigned char>(key[0]))) {
        return false;
    }
    for (size_t i = 1; i < key.size(); ++i) {
        if (!is_body(static_cast<unsigned char>(key[i]))) {
            return false;
        }
    }
    return true;
}

bool is_skipped_key(std::string_view key) {
    for (std::string_view skipped : kSkippedKeys) {
        if (key == skipped) {
            return true;
        }
    }
    return false;
}

std::string merge_path(std::string_view shell_path, std::string_view existing_path) {
    std::vector<std::string_view> segments;
    std::unordered_set<std::string_view> seen;

    auto add_segments = [&](std::string_view path_list) {
        size_t pos = 0;
        while (pos <= path_list.size()) {
            const size_t colon = path_list.find(':', pos);
            const std::string_view seg = (colon == std::string_view::npos)
                                             ? path_list.substr(pos)
                                             : path_list.substr(pos, colon - pos);
            if (!seg.empty() && seen.insert(seg).second) {
                segments.push_back(seg);
            }
            if (colon == std::string_view::npos) {
                break;
            }
            pos = colon + 1;
        }
    };

    add_segments(shell_path);
    add_segments(existing_path);

    std::string merged;
    for (size_t i = 0; i < segments.size(); ++i) {
        if (i > 0) {
            merged.push_back(':');
        }
        merged.append(segments[i]);
    }
    return merged;
}

void kill_and_reap(pid_t pid) {
    if (pid <= 0) {
        return;
    }
    ::kill(-pid, SIGKILL);
    int status = 0;
    while (::waitpid(pid, &status, 0) < 0 && errno == EINTR) {
    }
}

}  // namespace

bool should_load_login_shell_env() {
    const std::string mode = normalize_ascii_lower(std::getenv(caliper_env::kLoginShell));
    if (mode == "0" || mode == "false" || mode == "off" || mode == "no") {
        return false;
    }
    if (mode == "1" || mode == "true" || mode == "on" || mode == "yes") {
        return true;
    }
    return is_unset_or_empty("SHLVL") && is_unset_or_empty("TERM");
}

LoginShellResult load_login_shell_environment(const LoginShellOptions& opts) {
    if (!opts.force && !should_load_login_shell_env()) {
        return LoginShellResult{};
    }

    LoginShellResult res;
    res.ran = true;

    const std::string shell = resolve_login_shell(opts.shell_override);
    res.shell = shell;

    std::vector<std::string> args;
    args.push_back(shell);
    const std::string_view base = shell_basename(shell);
    if (base != "csh" && base != "tcsh") {
        args.push_back("-l");
    }
    args.push_back("-c");
    args.push_back(kShellCommand);

    std::vector<char*> argv;
    argv.reserve(args.size() + 1);
    for (auto& arg : args) {
        argv.push_back(arg.data());
    }
    argv.push_back(nullptr);

    int pipe_fds[2] = {-1, -1};
    if (::pipe(pipe_fds) != 0) {
        res.error = std::string("pipe failed: ") + std::strerror(errno);
        return res;
    }
    ScopedFd read_fd(pipe_fds[0]);
    ScopedFd write_fd(pipe_fds[1]);

    ::fcntl(read_fd.fd, F_SETFD, FD_CLOEXEC);
    ::fcntl(write_fd.fd, F_SETFD, FD_CLOEXEC);

    const int rd_flags = ::fcntl(read_fd.fd, F_GETFL, 0);
    if (rd_flags < 0 || ::fcntl(read_fd.fd, F_SETFL, rd_flags | O_NONBLOCK) != 0) {
        res.error = std::string("fcntl(O_NONBLOCK) failed: ") + std::strerror(errno);
        return res;
    }

    posix_spawn_file_actions_t actions;
    if (const int rc = ::posix_spawn_file_actions_init(&actions); rc != 0) {
        res.error = std::string("posix_spawn_file_actions_init failed: ") + std::strerror(rc);
        return res;
    }
    struct ActionsGuard {
        posix_spawn_file_actions_t* ptr;
        ~ActionsGuard() { ::posix_spawn_file_actions_destroy(ptr); }
    } actions_guard{&actions};

    // Duplicate the pipe write end onto stdout before opening /dev/null on
    // stdin and stderr so closed-stdio parent states cannot clobber write_fd.
    if (const int rc = ::posix_spawn_file_actions_adddup2(&actions, write_fd.fd, STDOUT_FILENO);
        rc != 0) {
        res.error = std::string("posix_spawn_file_actions_adddup2 failed: ") + std::strerror(rc);
        return res;
    }
    if (const int rc =
            ::posix_spawn_file_actions_addopen(&actions, STDIN_FILENO, "/dev/null", O_RDONLY, 0);
        rc != 0) {
        res.error = std::string("posix_spawn_file_actions_addopen(stdin) failed: ") +
                    std::strerror(rc);
        return res;
    }
    if (const int rc =
            ::posix_spawn_file_actions_addopen(&actions, STDERR_FILENO, "/dev/null", O_WRONLY, 0);
        rc != 0) {
        res.error = std::string("posix_spawn_file_actions_addopen(stderr) failed: ") +
                    std::strerror(rc);
        return res;
    }

    posix_spawnattr_t attr;
    if (const int rc = ::posix_spawnattr_init(&attr); rc != 0) {
        res.error = std::string("posix_spawnattr_init failed: ") + std::strerror(rc);
        return res;
    }
    struct AttrGuard {
        posix_spawnattr_t* ptr;
        ~AttrGuard() { ::posix_spawnattr_destroy(ptr); }
    } attr_guard{&attr};

    short spawn_flags = POSIX_SPAWN_SETPGROUP | POSIX_SPAWN_SETSIGMASK | POSIX_SPAWN_SETSIGDEF;
#ifdef POSIX_SPAWN_CLOEXEC_DEFAULT
    spawn_flags |= POSIX_SPAWN_CLOEXEC_DEFAULT;
#endif
    if (const int rc = ::posix_spawnattr_setflags(&attr, spawn_flags); rc != 0) {
        res.error = std::string("posix_spawnattr_setflags failed: ") + std::strerror(rc);
        return res;
    }
    if (const int rc = ::posix_spawnattr_setpgroup(&attr, 0); rc != 0) {
        res.error = std::string("posix_spawnattr_setpgroup failed: ") + std::strerror(rc);
        return res;
    }

    sigset_t empty_set;
    sigemptyset(&empty_set);
    if (const int rc = ::posix_spawnattr_setsigmask(&attr, &empty_set); rc != 0) {
        res.error = std::string("posix_spawnattr_setsigmask failed: ") + std::strerror(rc);
        return res;
    }

    sigset_t default_sigs;
    sigemptyset(&default_sigs);
    for (int sig : {SIGPIPE, SIGINT, SIGTERM, SIGHUP, SIGQUIT, SIGCHLD}) {
        sigaddset(&default_sigs, sig);
    }
    if (const int rc = ::posix_spawnattr_setsigdefault(&attr, &default_sigs); rc != 0) {
        res.error = std::string("posix_spawnattr_setsigdefault failed: ") + std::strerror(rc);
        return res;
    }

    char* empty_env[] = {nullptr};
    char** raw_env = *_NSGetEnviron();
    char** envp = raw_env ? raw_env : empty_env;

    pid_t pid = 0;
    const int spawn_rc = ::posix_spawn(&pid, shell.c_str(), &actions, &attr, argv.data(), envp);
    write_fd.reset();
    if (spawn_rc != 0) {
        res.error = std::string("posix_spawn failed for ") + shell + ": " + std::strerror(spawn_rc);
        return res;
    }

    using Clock = std::chrono::steady_clock;
    const int effective_timeout_ms =
        (opts.timeout_ms > 0) ? opts.timeout_ms : kLoginShellTimeoutMs;
    const auto deadline = Clock::now() + std::chrono::milliseconds(effective_timeout_ms);

    std::string output;
    bool eof = false;
    bool timed_out = false;
    bool overflowed = false;
    std::string read_error;

    while (!eof) {
        const auto now = Clock::now();
        if (now >= deadline) {
            timed_out = true;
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
            if (errno == EINTR) {
                continue;
            }
            read_error = std::string("poll failed: ") + std::strerror(errno);
            break;
        }
        if (prc == 0) {
            continue;
        }

        if (pfd.revents & (POLLIN | POLLHUP | POLLERR | POLLNVAL)) {
            for (;;) {
                char buf[8192];
                const ssize_t n = ::read(read_fd.fd, buf, sizeof(buf));
                if (n > 0) {
                    const size_t chunk = static_cast<size_t>(n);
                    if (output.size() + chunk > kMaxOutputBytes) {
                        overflowed = true;
                        break;
                    }
                    output.append(buf, chunk);
                    continue;
                }
                if (n == 0) {
                    eof = true;
                    break;
                }
                if (errno == EINTR) {
                    continue;
                }
                if (errno == EAGAIN || errno == EWOULDBLOCK) {
                    break;
                }
                read_error = std::string("read failed: ") + std::strerror(errno);
                break;
            }
            if (overflowed || !read_error.empty()) {
                break;
            }
        }
    }

    if (timed_out) {
        kill_and_reap(pid);
        read_fd.reset();
        res.timed_out = true;
        res.error = "login shell timed out";
        return res;
    }

    if (overflowed || !read_error.empty()) {
        kill_and_reap(pid);
        read_fd.reset();
        res.error = overflowed ? "login shell output exceeded 1 MiB limit" : read_error;
        return res;
    }

    read_fd.reset();

    int status = 0;
    bool reaped = false;
    for (;;) {
        const pid_t w = ::waitpid(pid, &status, WNOHANG);
        if (w == pid) {
            reaped = true;
            break;
        }
        if (w < 0) {
            if (errno == EINTR) {
                continue;
            }
            res.error = std::string("waitpid failed: ") + std::strerror(errno);
            return res;
        }
        if (Clock::now() >= deadline) {
            break;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }

    if (!reaped) {
        kill_and_reap(pid);
        res.timed_out = true;
        res.error = "login shell timed out";
        return res;
    }

    if (!WIFEXITED(status) || WEXITSTATUS(status) != 0) {
        if (WIFEXITED(status)) {
            res.error = "login shell exited with status " + std::to_string(WEXITSTATUS(status));
        } else if (WIFSIGNALED(status)) {
            res.error = "login shell terminated by signal " + std::to_string(WTERMSIG(status));
        } else {
            res.error = "login shell did not exit normally";
        }
        return res;
    }

    const std::string_view out_view(output);
    const size_t begin_pos = out_view.find(kBeginSentinel);
    if (begin_pos == std::string_view::npos) {
        res.error = "login shell output missing begin sentinel";
        return res;
    }
    const size_t payload_start = begin_pos + kBeginSentinel.size();
    const size_t end_pos = out_view.rfind(kEndSentinel);
    if (end_pos == std::string_view::npos || end_pos < payload_start) {
        res.error = "login shell output missing end sentinel";
        return res;
    }

    const std::string_view payload = out_view.substr(payload_start, end_pos - payload_start);
    size_t pos = 0;
    while (pos < payload.size()) {
        const size_t nul = payload.find('\0', pos);
        const std::string_view entry = (nul == std::string_view::npos)
                                           ? payload.substr(pos)
                                           : payload.substr(pos, nul - pos);
        pos = (nul == std::string_view::npos) ? payload.size() : (nul + 1);
        if (entry.empty()) {
            continue;
        }
        const size_t eq = entry.find('=');
        if (eq == std::string_view::npos || eq == 0) {
            continue;
        }
        const std::string_view key = entry.substr(0, eq);
        const std::string_view val = entry.substr(eq + 1);

        if (!is_valid_env_key(key) || is_skipped_key(key)) {
            continue;
        }

        if (key == "PATH") {
            const char* existing_raw = std::getenv("PATH");
            const std::string existing_path =
                existing_raw ? std::string(existing_raw) : std::string();
            const std::string merged = merge_path(val, existing_path);
            if (!merged.empty() && ::setenv("PATH", merged.c_str(), 1) == 0) {
                ++res.applied_count;
            }
            continue;
        }

        const std::string key_str(key);
        if (key_str.size() >= 8 && key_str.compare(0, 8, "CALIPER_") == 0 &&
            std::getenv(key_str.c_str()) != nullptr) {
            continue;
        }

        if (std::getenv(key_str.c_str()) == nullptr) {
            const std::string val_str(val);
            if (::setenv(key_str.c_str(), val_str.c_str(), 0) == 0) {
                ++res.applied_count;
            }
        }
    }

    res.ok = true;
    return res;
}

}  // namespace caliper_host

#endif  // __APPLE__
