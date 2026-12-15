// Windows console companion launcher (`caliper.com`).
//
// Because Windows PATHEXT places .COM before .EXE, `caliper` in cmd.exe and
// PowerShell invokes `caliper.com` synchronously with inherited standard I/O
// handles. This launcher locates the sibling `caliper.exe`, rewrites argv[0]
// to the quoted `caliper.exe` path while preserving all trailing arguments
// verbatim, waits for `caliper.exe` to exit, and returns its exit code.

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

#include <cstdio>
#include <cwchar>
#include <string>
#include <vector>

namespace {

BOOL WINAPI ignore_console_ctrl(DWORD ctrl_type) {
    // Let the child `caliper.exe` receive Ctrl+C / Ctrl+Break and perform its
    // own shutdown before this launcher exits with the child's exit code.
    return (ctrl_type == CTRL_C_EVENT || ctrl_type == CTRL_BREAK_EVENT) ? TRUE : FALSE;
}

bool query_module_path(std::wstring& out) {
    std::vector<wchar_t> buffer(MAX_PATH);
    for (;;) {
        const DWORD written = GetModuleFileNameW(nullptr, buffer.data(), static_cast<DWORD>(buffer.size()));
        if (written == 0) {
            return false;
        }
        if (written < buffer.size()) {
            out.assign(buffer.data(), written);
            return true;
        }
        if (buffer.size() >= 32768u) {
            return false;
        }
        buffer.resize(buffer.size() * 2u);
    }
}

const wchar_t* skip_argv0(const wchar_t* cmdline) {
    if (!cmdline) {
        return L"";
    }
    const wchar_t* p = cmdline;
    while (*p == L' ' || *p == L'\t') {
        ++p;
    }
    bool in_quotes = false;
    while (*p != L'\0') {
        if (*p == L'"') {
            in_quotes = !in_quotes;
            ++p;
            continue;
        }
        if (!in_quotes && (*p == L' ' || *p == L'\t')) {
            break;
        }
        ++p;
    }
    return p;
}

}  // namespace

int main() {
    std::wstring self_path;
    if (!query_module_path(self_path)) {
        std::fprintf(stderr, "caliper.com: failed to resolve launcher path (Win32 error %lu)\n",
                     static_cast<unsigned long>(GetLastError()));
        return 127;
    }

    const std::size_t sep = self_path.find_last_of(L"\\/");
    std::wstring exe_path = (sep == std::wstring::npos) ? std::wstring() : self_path.substr(0, sep + 1);
    exe_path += L"caliper";
    exe_path += L".exe";

    const wchar_t* rest = skip_argv0(GetCommandLineW());

    std::wstring child_cmdline;
    child_cmdline.reserve(exe_path.size() + 4 + std::wcslen(rest));
    child_cmdline.push_back(L'"');
    child_cmdline.append(exe_path);
    child_cmdline.push_back(L'"');
    if (*rest != L'\0') {
        if (*rest != L' ' && *rest != L'\t') {
            child_cmdline.push_back(L' ');
        }
        child_cmdline.append(rest);
    }

    std::vector<wchar_t> mutable_cmdline(child_cmdline.begin(), child_cmdline.end());
    mutable_cmdline.push_back(L'\0');

    STARTUPINFOW si{};
    si.cb = sizeof(si);
    PROCESS_INFORMATION pi{};

    SetConsoleCtrlHandler(ignore_console_ctrl, TRUE);

    const BOOL ok = CreateProcessW(
        exe_path.c_str(),
        mutable_cmdline.data(),
        nullptr,
        nullptr,
        TRUE,
        0,
        nullptr,
        nullptr,
        &si,
        &pi);
    if (!ok) {
        const DWORD err = GetLastError();
        std::fprintf(stderr, "caliper.com: failed to launch caliper.exe (Win32 error %lu)\n",
                     static_cast<unsigned long>(err));
        return 127;
    }

    CloseHandle(pi.hThread);
    const DWORD wait_rc = WaitForSingleObject(pi.hProcess, INFINITE);
    DWORD exit_code = 1;
    if (wait_rc == WAIT_OBJECT_0) {
        if (!GetExitCodeProcess(pi.hProcess, &exit_code)) {
            exit_code = 1;
        }
    }
    CloseHandle(pi.hProcess);
    return static_cast<int>(exit_code);
}
