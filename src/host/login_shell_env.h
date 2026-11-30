#pragma once
// ============================================================================
// login_shell_env.h: imports the user's login-shell environment at startup
// when Caliper App starts outside an interactive terminal (macOS Finder,
// Dock, or launchd).
// ============================================================================

#include <string>

namespace caliper_host {

inline constexpr int kLoginShellTimeoutMs = 2000;

struct LoginShellResult {
    bool ran = false;
    bool ok = false;
    bool timed_out = false;
    int applied_count = 0;
    std::string shell;
    std::string error;
};

struct LoginShellOptions {
    int timeout_ms = kLoginShellTimeoutMs;
    std::string shell_override;
    bool force = false;
};

bool should_load_login_shell_env();

LoginShellResult load_login_shell_environment(const LoginShellOptions& opts = {});

}  // namespace caliper_host
