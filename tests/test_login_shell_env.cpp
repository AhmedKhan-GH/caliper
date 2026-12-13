// Unit tests for caliper_host login-shell environment loading.
#include <doctest/doctest.h>

#include "env_gen.h"
#include "login_shell_env.h"
#include "test_wait.h"

#ifndef __APPLE__

TEST_CASE("login_shell_env: defaults and non-Apple no-op") {
    CHECK(caliper_host::kLoginShellTimeoutMs == 2000);
    CHECK(caliper_host::LoginShellOptions{}.timeout_ms == caliper_host::kLoginShellTimeoutMs);
    CHECK_FALSE(caliper_host::should_load_login_shell_env());
    const auto res = caliper_host::load_login_shell_environment();
    CHECK_FALSE(res.ran);
    CHECK_FALSE(res.ok);
    CHECK_FALSE(res.timed_out);
    CHECK(res.applied_count == 0);
}

#else

#include "test_temp.h"

#include <crt_externs.h>
#include <signal.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_set>
#include <utility>
#include <vector>

using namespace caliper_host;

namespace {

// Snapshots the entire process environment and restores it on scope exit so
// login-shell imports never leak into other test suites.
class EnvRestorer {
public:
    EnvRestorer() {
        if (char** env = *_NSGetEnviron()) {
            for (char** p = env; *p != nullptr; ++p) {
                const std::string_view entry(*p);
                const size_t eq = entry.find('=');
                if (eq != std::string_view::npos && eq > 0) {
                    saved_.emplace_back(entry.substr(0, eq), entry.substr(eq + 1));
                }
            }
        }
    }

    ~EnvRestorer() {
        std::vector<std::string> current_keys;
        if (char** env = *_NSGetEnviron()) {
            for (char** p = env; *p != nullptr; ++p) {
                const std::string_view entry(*p);
                const size_t eq = entry.find('=');
                if (eq != std::string_view::npos && eq > 0) {
                    current_keys.emplace_back(entry.substr(0, eq));
                }
            }
        }
        std::unordered_set<std::string> saved_keys;
        saved_keys.reserve(saved_.size());
        for (const auto& kv : saved_) {
            saved_keys.insert(kv.first);
        }
        for (const auto& k : current_keys) {
            if (saved_keys.find(k) == saved_keys.end()) {
                ::unsetenv(k.c_str());
            }
        }
        for (const auto& kv : saved_) {
            ::setenv(kv.first.c_str(), kv.second.c_str(), 1);
        }
    }

    EnvRestorer(const EnvRestorer&) = delete;
    EnvRestorer& operator=(const EnvRestorer&) = delete;

private:
    std::vector<std::pair<std::string, std::string>> saved_;
};

class TempDir {
public:
    explicit TempDir(const std::string& prefix)
        : path_(caliper_test::unique_temp_path(prefix)) {
        std::error_code ec;
        std::filesystem::remove_all(path_, ec);
        std::filesystem::create_directories(path_);
    }

    ~TempDir() {
        std::error_code ec;
        std::filesystem::remove_all(path_, ec);
    }

    TempDir(const TempDir&) = delete;
    TempDir& operator=(const TempDir&) = delete;

    const std::filesystem::path& path() const { return path_; }

private:
    std::filesystem::path path_;
};

std::string shell_single_quote(const std::string& raw) {
    std::string out;
    out.reserve(raw.size() + 2);
    out.push_back('\'');
    for (char c : raw) {
        if (c == '\'') {
            out.append("'\\''");
        } else {
            out.push_back(c);
        }
    }
    out.push_back('\'');
    return out;
}

std::vector<std::string> split_colon(std::string_view value) {
    std::vector<std::string> parts;
    size_t pos = 0;
    while (pos <= value.size()) {
        const size_t colon = value.find(':', pos);
        const std::string_view seg = (colon == std::string_view::npos)
                                         ? value.substr(pos)
                                         : value.substr(pos, colon - pos);
        parts.emplace_back(seg);
        if (colon == std::string_view::npos) {
            break;
        }
        pos = colon + 1;
    }
    return parts;
}

pid_t read_pid_file(const std::filesystem::path& file) {
    std::ifstream in(file);
    long long value = 0;
    if (!(in >> value) || value <= 0) {
        return -1;
    }
    return static_cast<pid_t>(value);
}

bool wait_until_dead(pid_t target, int max_wait_ms) {
    using Clock = std::chrono::steady_clock;
    const auto deadline = Clock::now() + std::chrono::milliseconds(max_wait_ms);
    for (;;) {
        if (::kill(target, 0) == -1 && errno == ESRCH) {
            return true;
        }
        if (Clock::now() >= deadline) {
            return false;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
}

void write_executable_script(const std::filesystem::path& path, const std::string& contents) {
    {
        std::ofstream out(path, std::ios::binary | std::ios::trunc);
        REQUIRE(out.good());
        out << contents;
    }
    REQUIRE(::chmod(path.c_str(), 0700) == 0);
}

}  // namespace

TEST_CASE("login_shell_env: should_load_login_shell_env detection and overrides") {
    EnvRestorer env_guard;

    CHECK(kLoginShellTimeoutMs == 2000);
    CHECK(LoginShellOptions{}.timeout_ms == kLoginShellTimeoutMs);

    ::unsetenv(caliper_env::kLoginShell);
    ::unsetenv("SHLVL");
    ::unsetenv("TERM");

    SUBCASE("minimal environment enables login-shell import") {
        CHECK(should_load_login_shell_env());

        ::setenv("SHLVL", "", 1);
        ::setenv("TERM", "", 1);
        CHECK(should_load_login_shell_env());

        ::setenv(caliper_env::kLoginShell, "auto", 1);
        CHECK(should_load_login_shell_env());
    }

    SUBCASE("terminal environment disables login-shell import") {
        ::setenv("SHLVL", "1", 1);
        CHECK_FALSE(should_load_login_shell_env());

        ::unsetenv("SHLVL");
        ::setenv("TERM", "xterm-256color", 1);
        CHECK_FALSE(should_load_login_shell_env());

        ::setenv("SHLVL", "1", 1);
        CHECK_FALSE(should_load_login_shell_env());

        const auto skipped = load_login_shell_environment();
        CHECK_FALSE(skipped.ran);
        CHECK_FALSE(skipped.ok);
        CHECK_FALSE(skipped.timed_out);
        CHECK(skipped.applied_count == 0);
    }

    SUBCASE("explicit enable overrides terminal environment") {
        ::setenv("SHLVL", "1", 1);
        ::setenv("TERM", "xterm-256color", 1);

        for (const char* truthy : {"1", "true", "TRUE", "on", "yes"}) {
            CAPTURE(truthy);
            ::setenv(caliper_env::kLoginShell, truthy, 1);
            CHECK(should_load_login_shell_env());
        }
    }

    SUBCASE("explicit disable overrides minimal environment") {
        for (const char* falsy : {"0", "false", "FALSE", "off", "no"}) {
            CAPTURE(falsy);
            ::setenv(caliper_env::kLoginShell, falsy, 1);
            CHECK_FALSE(should_load_login_shell_env());
        }
    }
}

TEST_CASE("login_shell_env: imports zsh login-shell profile, merges PATH, ignores banner") {
    TempDir tmp("caliper-login-shell-zsh");
    EnvRestorer env_guard;

    const std::string custom_bin = (tmp.path() / "custom-agent-bin").string();
    const std::string initial_extra = (tmp.path() / "initial-extra-bin").string();

    {
        std::ofstream zprofile(tmp.path() / ".zprofile", std::ios::binary | std::ios::trunc);
        REQUIRE(zprofile.good());
        zprofile << "printf 'welcome banner\\n'\n";
        zprofile << "export PATH=" << shell_single_quote(custom_bin) << ":\"$PATH\"\n";
        zprofile << "export TEST_ZPROFILE_VAR='from_zprofile'\n";
        zprofile << "export PRESET_VAR='from_zprofile'\n";
        zprofile << "export " << caliper_env::kWorkspace << "='/from/zprofile'\n";
    }

    ::unsetenv(caliper_env::kLoginShell);
    ::unsetenv("SHLVL");
    ::unsetenv("TERM");
    ::unsetenv("ZDOTDIR");
    ::unsetenv("TEST_ZPROFILE_VAR");

    ::setenv("HOME", tmp.path().c_str(), 1);
    ::setenv("SHELL", "/bin/zsh", 1);
    const std::string initial_path = "/usr/bin:" + initial_extra;
    ::setenv("PATH", initial_path.c_str(), 1);
    ::setenv("PRESET_VAR", "caller_wins", 1);
    ::setenv(caliper_env::kWorkspace, "/caller/workspace", 1);

    const LoginShellResult res = load_login_shell_environment();
    CHECK(res.ran);
    CHECK(res.ok);
    CHECK_FALSE(res.timed_out);
    CHECK(res.error.empty());
    CHECK(res.shell == "/bin/zsh");
    CHECK(res.applied_count >= 2);

    const char* merged_path = std::getenv("PATH");
    REQUIRE(merged_path != nullptr);
    const std::vector<std::string> segments = split_colon(merged_path);
    REQUIRE_FALSE(segments.empty());
    CHECK(segments.front() == custom_bin);
    CHECK(std::find(segments.begin(), segments.end(), "/usr/bin") != segments.end());
    CHECK(std::find(segments.begin(), segments.end(), initial_extra) != segments.end());

    const char* imported = std::getenv("TEST_ZPROFILE_VAR");
    REQUIRE(imported != nullptr);
    CHECK(std::string(imported) == "from_zprofile");

    const char* preset = std::getenv("PRESET_VAR");
    REQUIRE(preset != nullptr);
    CHECK(std::string(preset) == "caller_wins");

    const char* workspace = std::getenv(caliper_env::kWorkspace);
    REQUIRE(workspace != nullptr);
    CHECK(std::string(workspace) == "/caller/workspace");

    // Transient session variables must not be imported into the process.
    CHECK(std::getenv("SHLVL") == nullptr);
    CHECK(std::getenv("TERM") == nullptr);
}

namespace {
void check_login_shell_timeout(bool measure) {
    TempDir tmp("caliper-login-shell-hang");
    EnvRestorer env_guard;

    const std::filesystem::path script_path = tmp.path() / "hang_shell.sh";
    const std::filesystem::path shell_pid_file = tmp.path() / "shell.pid";
    const std::filesystem::path sleep_pid_file = tmp.path() / "sleep.pid";

    std::string script;
    script += "#!/bin/sh\n";
    script += "printf '%s\\n' \"$$\" > " + shell_single_quote(shell_pid_file.string()) + "\n";
    script += "/bin/sleep 30 &\n";
    script += "sp=$!\n";
    script += "printf '%s\\n' \"$sp\" > " + shell_single_quote(sleep_pid_file.string()) + "\n";
    script += "wait \"$sp\"\n";
    write_executable_script(script_path, script);

    ::setenv("PRESET_HANG_VAR", "keep_me", 1);

    LoginShellOptions opts;
    opts.timeout_ms = 250;
    opts.shell_override = script_path.string();
    opts.force = true;

    const auto start = std::chrono::steady_clock::now();
    const LoginShellResult res = load_login_shell_environment(opts);
    const auto elapsed_ms =
        std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now() - start)
            .count();

    // The nightly bound uses the default product timeout, kLoginShellTimeoutMs (2,000 ms).
    if (measure) CHECK(elapsed_ms < kLoginShellTimeoutMs);
    CHECK(res.ran);
    CHECK_FALSE(res.ok);
    CHECK(res.timed_out);
    CHECK(res.applied_count == 0);
    CHECK(res.shell == script_path.string());
    CHECK(res.error == "login shell timed out");

    const char* preset = std::getenv("PRESET_HANG_VAR");
    REQUIRE(preset != nullptr);
    CHECK(std::string(preset) == "keep_me");

    const pid_t shell_pid = read_pid_file(shell_pid_file);
    const pid_t sleep_pid = read_pid_file(sleep_pid_file);
    REQUIRE(shell_pid > 0);
    REQUIRE(sleep_pid > 0);

    const bool shell_dead = wait_until_dead(shell_pid, 10000);
    const bool group_dead = wait_until_dead(-shell_pid, 10000);
    const bool child_dead = wait_until_dead(sleep_pid, 10000);

    // Defensive cleanup in case a failure leaves an orphan process behind.
    if (!group_dead) {
        ::kill(-shell_pid, SIGKILL);
    }
    if (!child_dead) {
        ::kill(sleep_pid, SIGKILL);
    }

    CHECK(shell_dead);
    CHECK(group_dead);
    CHECK(child_dead);
}
}  // namespace

TEST_CASE("login_shell_env: hang guard kills process group and leaves environment untouched") {
    check_login_shell_timeout(false);
}

TEST_CASE("login_shell_env: timeout returns within the default product deadline" * doctest::test_suite("nightly")) {
    check_login_shell_timeout(true);
}

TEST_CASE("login_shell_env: handles errors, PATH append merge, and key filtering") {
    TempDir tmp("caliper-login-shell-edge");
    EnvRestorer env_guard;

    SUBCASE("non-zero exit status returns failure without applying variables") {
        const std::filesystem::path script_path = tmp.path() / "fail_shell.sh";
        write_executable_script(script_path, "#!/bin/sh\nexit 1\n");

        LoginShellOptions opts;
        opts.shell_override = script_path.string();
        opts.force = true;

        const LoginShellResult res = load_login_shell_environment(opts);
        CHECK(res.ran);
        CHECK_FALSE(res.ok);
        CHECK_FALSE(res.timed_out);
        CHECK(res.applied_count == 0);
        CHECK_FALSE(res.error.empty());
    }

    SUBCASE("missing sentinels returns failure") {
        const std::filesystem::path script_path = tmp.path() / "no_sentinel.sh";
        write_executable_script(script_path, "#!/bin/sh\necho 'plain output'\n");

        LoginShellOptions opts;
        opts.shell_override = script_path.string();
        opts.force = true;

        const LoginShellResult res = load_login_shell_environment(opts);
        CHECK(res.ran);
        CHECK_FALSE(res.ok);
        CHECK_FALSE(res.timed_out);
        CHECK(res.applied_count == 0);
        CHECK_FALSE(res.error.empty());
    }

    SUBCASE("replaces PATH front while appending missing caller segments and filtering keys") {
        const std::filesystem::path script_path = tmp.path() / "mock_shell.sh";
        const std::string shell_only = (tmp.path() / "shell-only-bin").string();
        const std::string caller_only = (tmp.path() / "caller-only-bin").string();

        std::string script;
        script += "#!/bin/sh\n";
        script += "printf '__CALIPER_ENV_BEGIN__\\0'\n";
        script += "printf 'PATH=%s\\0' " + shell_single_quote(shell_only) + "\n";
        script += "printf 'TEST_EQ_VAL=alpha=beta\\0'\n";
        script += "printf 'SHLVL=99\\0'\n";
        script += "printf '123INVALID=bad\\0'\n";
        script += "printf '__CALIPER_ENV_END__\\0'\n";
        write_executable_script(script_path, script);

        ::unsetenv("SHLVL");
        ::unsetenv("TEST_EQ_VAL");
        const std::string caller_path = "/usr/bin:" + caller_only;
        ::setenv("PATH", caller_path.c_str(), 1);

        LoginShellOptions opts;
        opts.shell_override = script_path.string();
        opts.force = true;

        const LoginShellResult res = load_login_shell_environment(opts);
        CHECK(res.ran);
        CHECK(res.ok);
        CHECK_FALSE(res.timed_out);
        CHECK(res.applied_count == 2);

        const char* merged_path = std::getenv("PATH");
        REQUIRE(merged_path != nullptr);
        CHECK(std::string(merged_path) == shell_only + ":/usr/bin:" + caller_only);

        const char* eq_val = std::getenv("TEST_EQ_VAL");
        REQUIRE(eq_val != nullptr);
        CHECK(std::string(eq_val) == "alpha=beta");

        CHECK(std::getenv("SHLVL") == nullptr);
        CHECK(std::getenv("123INVALID") == nullptr);
    }
}

#endif  // __APPLE__
